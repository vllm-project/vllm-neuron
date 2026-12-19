# SPDX-License-Identifier: Apache-2.0
"""Opt-in decode optimizations for the Mistral contrib model.

Every option is off by default and turned on with an environment variable, so
the default model is the unchanged BF16 path.

``MISTRAL_FUSE_DECODE_NORMS=1``
    Decode runs the pre-attention RMSNorm inside the attention megakernel and
    the pre-MLP RMSNorm inside the MLP kernel, instead of as separate ops.

``MISTRAL_FP8_MLP=1``
    The MLP (gate, up, down) is stored as FP8 e4m3 with one scale per output
    channel, quantized at load from the BF16 checkpoint. No FP8 checkpoint and
    no calibration are needed. Decode multiplies the BF16 activation by the FP8
    weights (nkilib ``mlp`` TKG, ``QuantizationType.ROW``). Prefill quantizes
    the activation per token (``rmsnorm_quant`` ROW) and runs the ROW prefill
    kernel. Attention, embedding and LM head stay BF16.
    ``MISTRAL_FP8_MLP_CTE=0`` makes prefill dequantize the weights to BF16
    instead of running the FP8 prefill kernel.

Decode MLP column tiling is turned off above 7,168 intermediate per rank (TP=1
at Mistral-7B), where nkilib's TKG kernel with column tiling fails validation
(``NCC_INKI016 Stack out of memory``). The FP8 ROW decode MLP keeps it up to
8,192 (Mistral-Small-24B at TP=4), where the untiled ROW kernel is numerically
wrong at decode batch 32-64.

The nkilib prefill MLP kernel (``mlp_cte_basic``) sizes its token tile from
``calc_peak_footprint``, which leaves out the ROW gate/up weight scales. At an
intermediate size of 3,584 per rank (Mistral-7B, TP=4) and 2,048+ tokens it
then overflows SBUF. :func:`patch_nkilib_cte_row_scale_footprint` adds the
scales to the model. It is applied only when ``MISTRAL_FP8_MLP=1`` and is
skipped on an nkilib that already counts them.
"""

from __future__ import annotations

import functools
import os

import torch

# nkilib's MLP decode / prefill split (TKG_BS_SEQLEN_THRESHOLD). Above it the
# prefill kernel needs a ROW-quantized [T, H+4] input.
FP8_MLP_TKG_MAX_T = 96

# nkilib mlp_tkg with column tiling fails validation above this intermediate
# size per rank (Mistral-7B at TP=1: 14,336). 7,168 (TP=2) compiles.
MLP_TKG_COLUMN_TILING_MAX_I = 7168
# The FP8 ROW decode MLP keeps column tiling up to 8,192 per rank
# (Mistral-Small-24B at TP=4). Without tiling the ROW kernel at 8,192 moves
# decode logprobs by 0.2-0.8 nats at decode batch 32-64.
MLP_TKG_FP8_COLUMN_TILING_MAX_I = 8192


def fuse_decode_norms() -> bool:
    """Return whether decode runs both RMSNorms inside the kernels.

    Example:
        >>> fuse_decode_norms()  # doctest: +SKIP
        False
    """
    return os.environ.get("MISTRAL_FUSE_DECODE_NORMS") == "1"


def fp8_mlp() -> bool:
    """Return whether the MLP stores FP8 ROW weights (``MISTRAL_FP8_MLP=1``).

    Example:
        >>> fp8_mlp()  # doctest: +SKIP
        False
    """
    return os.environ.get("MISTRAL_FP8_MLP") == "1"


def fp8_mlp_cte() -> bool:
    """Return whether FP8 prefill runs the ROW prefill kernel (default) or dequantizes.

    Example:
        >>> fp8_mlp_cte()  # doctest: +SKIP
        True
    """
    return os.environ.get("MISTRAL_FP8_MLP_CTE", "1") != "0"


def decode_column_tiling(
    intermediate_size_per_rank: int, fp8: bool = False
) -> bool | None:
    """The ``column_tiling`` argument for the decode MLP kernel.

    Returns False above :data:`MLP_TKG_COLUMN_TILING_MAX_I` (BF16) or
    :data:`MLP_TKG_FP8_COLUMN_TILING_MAX_I` (FP8 ROW), else None (keep the
    plugin default, which tiles).

    Example:
        >>> decode_column_tiling(14336), decode_column_tiling(3584)
        (False, None)
        >>> decode_column_tiling(8192), decode_column_tiling(8192, fp8=True)
        (False, None)
    """
    limit = MLP_TKG_FP8_COLUMN_TILING_MAX_I if fp8 else MLP_TKG_COLUMN_TILING_MAX_I
    return False if intermediate_size_per_rank > limit else None


def quantize_per_output_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[K, N]`` weight per output channel (column) to FP8.

    Args:
        w: ``[K, N]`` weight, contraction dimension first.

    Returns:
        ``(q, scale)``: ``q`` is float8_e4m3fn ``[K, N]`` with ``|q| <=
        FP8_CLAMP_MAX`` (240 on Trn2, 448 on Trn3),
        and ``scale`` is fp32 ``[128, N]`` (one row per partition, the layout
        the nkilib kernel reads) with ``w ~= q * scale[0]``. An all-zero column
        gets the smallest scale, so its FP8 values are 0.

    Example:
        >>> q, scale = quantize_per_output_channel(torch.randn(8, 4))
        >>> tuple(q.shape), tuple(scale.shape)
        ((8, 4), (128, 4))
    """
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    wf = w.to(torch.float32)
    scale = (wf.abs().amax(dim=0, keepdim=True) / FP8_CLAMP_MAX).clamp(min=1e-12)
    q = (wf / scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(torch.float8_e4m3fn)
    return q, scale.expand(128, scale.shape[1]).contiguous()


def dequantize(
    w: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Return ``w * scale[0]`` in ``dtype`` (CPU and BF16-prefill fallback).

    Example:
        >>> q, s = quantize_per_output_channel(torch.ones(2, 3))
        >>> dequantize(q, s, torch.float32).shape
        torch.Size([2, 3])
    """
    return (w.to(torch.float32) * scale[0:1].to(torch.float32)).to(dtype)


def fp8_loader(loader, part: str):
    """Wrap a BF16 ``[K, N]`` weight loader to return the FP8 weight or its scale.

    Args:
        loader: The BF16 sharding loader of the parameter.
        part: ``"weight"`` for the FP8 values, ``"scale"`` for the scales. Both
            run the same deterministic quantization.

    Example:
        >>> from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader
        >>> fp8_loader(SafetensorsWeightLoader(), "scale")  # doctest: +SKIP
    """
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    base = loader.transform or (lambda slices, rank: slices[0][:])

    def transform(slices, rank):
        q, scale = quantize_per_output_channel(base(slices, rank))
        return q if part == "weight" else scale

    return SafetensorsWeightLoader(transform=transform)


def patch_nkilib_cte_row_scale_footprint() -> None:
    """Count the ROW gate/up weight scales in nkilib's prefill-MLP tile-size model.

    Skipped when the installed nkilib already counts them
    (``calc_row_weight_scales_footprint``) and idempotent. ``functools.wraps``
    keeps the original reachable through ``__wrapped__``, which the NKI compile
    cache uses to recognize the helper on a warm restore.

    Example:
        >>> patch_nkilib_cte_row_scale_footprint()  # doctest: +SKIP
    """
    import nki.language as nl
    from nkilib.core.mlp.mlp_cte.basic import mlp_cte_basic_tile_info as tile_info

    if hasattr(tile_info, "calc_row_weight_scales_footprint"):
        return
    if getattr(tile_info.calc_peak_footprint, "_counts_row_scales", False):
        return
    original = tile_info.calc_peak_footprint

    @functools.wraps(original)
    def calc_peak_footprint(mlp_params, constants, *args, **kwargs):
        footprint = original(mlp_params, constants, *args, **kwargs)
        if mlp_params.quant_params.is_logical_quant_row():
            scale_count = 1 if mlp_params.skip_gate_proj else 2
            footprint += scale_count * tile_info.footprint_B(
                (nl.tile_size.pmax, mlp_params.intermediate_size), nl.float32
            )
        return footprint

    calc_peak_footprint._counts_row_scales = True
    tile_info.calc_peak_footprint = calc_peak_footprint


@functools.lru_cache(maxsize=None)
def _wrapped_nkilib_mlp(lnc: int):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.core.mlp.mlp import mlp as nkilib_mlp

    return wrap_nki(nkilib_mlp)[lnc]


def fp8_row_mlp(
    x: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    is_prefill: bool,
    ln_w: torch.Tensor | None,
    eps: float,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """FP8 ROW MLP on the (gathered) ``[T, H]`` activation.

    ``x`` is the raw residual and ``ln_w`` the pre-MLP RMSNorm weight (the norm
    runs in the kernel), or ``x`` is already normalized and ``ln_w`` is None.

    - Decode, any T: nkilib TKG kernel with ROW weights and the BF16 activation
      (``ComputationMode.DECODE``; nkilib's own choice would move T > 96 to the
      prefill kernel, which needs a quantized input).
    - Prefill, T > 96: ``rmsnorm_quant`` ROW (per-token FP8 activation), then
      the ROW prefill kernel; with ``MISTRAL_FP8_MLP_CTE=0`` the BF16 MLP on
      dequantized weights.
    - CPU / no kernel: the BF16 MLP on dequantized weights.

    Returns:
        ``[T, H]`` in ``output_dtype``.
    """
    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import (
        ActFnType,
        ComputationMode,
        DtypeMode,
        NormType,
        QuantizationType,
    )
    from vllm_neuron.utils.hardware_config import get_logical_nc_config
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    gate_w, up_w, down_w = weights
    gate_s, up_s, down_s = scales
    T, H = x.shape
    use_cte = is_prefill and T > FP8_MLP_TKG_MAX_T
    if not can_run_kernel(x) or (use_cte and not fp8_mlp_cte()):
        if ln_w is not None:
            xf = x.to(torch.float32)
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            x = (xf * ln_w.view(1, -1).to(torch.float32)).to(x.dtype)
        return NF.mlp(
            x,
            dequantize(gate_w, gate_s, x.dtype),
            dequantize(up_w, up_s, x.dtype),
            dequantize(down_w, down_s, x.dtype),
        )

    if use_cte:
        if ln_w is None:
            raise ValueError("FP8 MLP prefill needs the raw residual and ln_w")
        hidden = NF.rmsnorm_quant(
            x, ln_w.view(1, -1), None, eps=eps, quantization_type=QuantizationType.ROW
        )
        norm_type, norm_w, mode = NormType.NO_NORM, None, ComputationMode.AUTO
        column_tiling = True
    else:
        hidden = x
        norm_type = NormType.RMS_NORM if ln_w is not None else NormType.NO_NORM
        norm_w, mode = (
            (ln_w.view(1, -1) if ln_w is not None else None),
            ComputationMode.DECODE,
        )
        column_tiling = decode_column_tiling(gate_w.shape[1], fp8=True) is None

    out = _wrapped_nkilib_mlp(get_logical_nc_config())(
        hidden_tensor=hidden.unsqueeze(0),
        gate_proj_weights_tensor=gate_w,
        up_proj_weights_tensor=up_w,
        down_proj_weights_tensor=down_w,
        normalization_weights_tensor=norm_w,
        activation_fn=ActFnType.SiLU,
        normalization_type=norm_type,
        quantization_type=QuantizationType.ROW,
        gate_w_scale=gate_s,
        up_w_scale=up_s,
        down_w_scale=down_s,
        # The kernel takes the dtype by name, as the plugin's FP8 models pass it.
        output_dtype=str(output_dtype).removeprefix("torch."),
        store_output_in_sbuf=False,
        eps=eps,
        use_tkg_gate_up_proj_column_tiling=column_tiling,
        use_tkg_down_proj_column_tiling=column_tiling,
        use_tkg_down_proj_optimized_layout=False,
        mode=mode,
        force_cte_mode=False,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.squeeze(0)
