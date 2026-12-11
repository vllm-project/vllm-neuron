# SPDX-License-Identifier: Apache-2.0
"""FP8 ROW MLP and quantize-only calls for the optimized Muse-Glimmer path.

The model needs three things that ``vllm_neuron.functional.mlp`` /
``rmsnorm_quant`` on a released vllm-neuron may not expose:

* ``rmsnorm_quant`` with ``NormType.NO_NORM`` (quantize only), used to quantize
  the SP rows before the all-gather and to feed the ROW CTE MLP kernel;
* ``mlp`` with an explicit ``computation_mode`` (``DECODE`` for 97-128-row
  decode batches);
* a CPU fallback for ROW FP8 weights that applies the per-channel scales.

Each function uses the vllm-neuron API when that API already does the right
thing, and otherwise calls the same nkilib kernels directly (``wrap_nki``),
so the model runs on the released plugin without a core change. The CPU
fallbacks dequantize to fp32, the same way the NKI kernels read the scales.
"""

from __future__ import annotations

import inspect
import math

import torch
from nkilib.core.mlp.mlp import mlp as _nkilib_mlp
from nkilib.core.utils.common_types import (
    ActFnType,
    NormType,
    QuantizationType,
)

import vllm_neuron.functional as NF
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

_ROW_SCALE_BYTES = 4  # ROW-packed activation: [T, H + 4], trailing fp32 dequant scale
_FP8_E4M3FN_MAX = 448.0
_PSUM_BANKS = 8
_I_TILE = 512

# Wrapped once at import, not lazily: torch.compile guards on module globals, so a
# global that changes after the first trace forces a recompile of every graph.
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki  # noqa: E402

from vllm_neuron.functional.rmsnorm_quant import (  # noqa: E402
    _torch_compatible_rmsnorm_quant_kernel,
)

_WRAPPED_MLP = wrap_nki(_nkilib_mlp)
_WRAPPED_RMSNORM_QUANT = wrap_nki(_torch_compatible_rmsnorm_quant_kernel)


def _mlp_kernel():
    return _WRAPPED_MLP


def _api_has(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# quantize only (ROW)
# ---------------------------------------------------------------------------


def _torch_row_quant(x: torch.Tensor) -> torch.Tensor:
    """[T, H] -> [T, H + 4] fp8: per-row absmax quant, fp32 dequant scale in the tail.

    Same arithmetic as vllm-neuron's ROW ``rmsnorm_quant`` CPU reference
    (multiply by the reciprocal scale), so the bytes match it exactly.
    """
    xf = x.to(torch.float32)
    dq = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / _FP8_E4M3FN_MAX, min=1e-12)
    q = (
        (xf * (1.0 / dq))
        .clamp(-_FP8_E4M3FN_MAX, _FP8_E4M3FN_MAX)
        .to(torch.float8_e4m3fn)
    )
    scale = dq.view(torch.uint8).reshape(*x.shape[:-1], _ROW_SCALE_BYTES)
    return torch.cat([q.view(torch.uint8), scale], dim=-1).view(torch.float8_e4m3fn)


def row_quant(x: torch.Tensor) -> torch.Tensor:
    """Quantize ``x`` [T, H] per row to ROW-packed fp8 [T, H + 4] (no norm)."""
    ones = torch.ones((1, x.shape[-1]), dtype=x.dtype, device=x.device)
    if _api_has(NF.rmsnorm_quant, "norm_type"):
        return NF.rmsnorm_quant(
            x,
            ones,
            None,
            quantization_type=QuantizationType.ROW,
            norm_type=NormType.NO_NORM,
        )
    if not can_run_kernel(x):
        return _torch_row_quant(x)
    out = _WRAPPED_RMSNORM_QUANT[get_logical_nc_config()](
        hidden=x.unsqueeze(0),
        ln_w=ones,
        input_dequant_scale=None,
        norm_type=NormType.NO_NORM,
        quantization_type=QuantizationType.ROW,
        eps=1e-6,
        lower_bound=0.0,
    )
    return out.squeeze(0)


# ---------------------------------------------------------------------------
# ROW FP8 MLP
# ---------------------------------------------------------------------------


def _unpack_row(x: torch.Tensor, H: int) -> torch.Tensor:
    if x.shape[-1] != H + _ROW_SCALE_BYTES:
        return x.to(torch.float32)
    u = x.view(torch.uint8)
    data = u[..., :H].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    return data * u[..., H:].contiguous().view(torch.float32)


def _torch_row_mlp(
    x,
    gate_w,
    up_w,
    down_w,
    gate_s,
    up_s,
    down_s,
    ln_w=None,
    eps=1e-6,
    norm_type=NormType.NO_NORM,
    fused_add_tensor=None,
    store_fused_add_result=False,
    output_dtype=torch.bfloat16,
):
    H = down_w.shape[-1]
    xf = _unpack_row(x, H)
    fused = None
    if fused_add_tensor is not None:
        xf = xf + fused_add_tensor.to(torch.float32)
        fused = xf
    if norm_type == NormType.RMS_NORM:
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        if ln_w is not None:
            xf = xf * ln_w.to(torch.float32).reshape(-1)

    def dq(w, s):
        return w.to(torch.float32) * s[0:1].to(torch.float32)

    g = xf @ dq(gate_w, gate_s)
    u = xf @ dq(up_w, up_s)
    out = (torch.nn.functional.silu(g) * u) @ dq(down_w, down_s)
    dt = (
        output_dtype
        if isinstance(output_dtype, torch.dtype)
        else getattr(torch, str(output_dtype))
    )
    out = out.to(dt)
    if store_fused_add_result:
        return out, fused.to(dt)
    return out


def _cte_psum_ok(T: int, inter: int) -> bool:
    """nkilib's ROW CTE MLP I-shards whenever I > 4096 (mlp_cte_sharding), so its
    per-core intermediate tile count is I / lnc there, not I."""
    lnc = get_logical_nc_config()
    eff = inter // lnc if inter > 4096 else inter
    return math.ceil(eff / _I_TILE) <= _PSUM_BANKS


def row_mlp(
    x,
    gate_w,
    up_w,
    down_w,
    gate_s,
    up_s,
    down_s,
    *,
    output_dtype,
    computation_mode=None,
    ln_w=None,
    eps=1e-6,
    norm_type=NormType.NO_NORM,
    fused_add_tensor=None,
    store_fused_add_result=False,
):
    """FP8 ROW MLP (gate/up/down with per-channel weight scales).

    ``x`` is a bf16 [T, H] activation (the kernel quantizes it, TKG) or a ROW-packed
    fp8 [T, H + 4] activation from :func:`row_quant` (CTE).
    """
    if not can_run_kernel(x):
        return _torch_row_mlp(
            x,
            gate_w,
            up_w,
            down_w,
            gate_s,
            up_s,
            down_s,
            ln_w=ln_w,
            eps=eps,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=store_fused_add_result,
            output_dtype=output_dtype,
        )
    H = down_w.shape[-1]
    T = x.shape[0]
    packed = x.shape[-1] == H + _ROW_SCALE_BYTES
    api_ok = (
        not packed and computation_mode is None and _api_has(NF.mlp, "gate_w_scale")
    )
    if api_ok and _cte_psum_ok(T, gate_w.shape[-1]):
        return NF.mlp(
            x,
            gate_w,
            up_w,
            down_w,
            quantization_type=QuantizationType.ROW,
            gate_w_scale=gate_s,
            up_w_scale=up_s,
            down_w_scale=down_s,
            output_dtype=output_dtype,
            ln_w=ln_w,
            eps=eps,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=store_fused_add_result,
        )
    from nkilib.core.utils.common_types import ComputationMode, DtypeMode

    if norm_type != NormType.NO_NORM and ln_w is None:
        ln_w = torch.ones((1, H), dtype=torch.bfloat16, device=x.device)
    result = _mlp_kernel()[get_logical_nc_config()](
        hidden_tensor=x.unsqueeze(0),
        gate_proj_weights_tensor=gate_w,
        up_proj_weights_tensor=up_w,
        down_proj_weights_tensor=down_w,
        normalization_weights_tensor=ln_w,
        gate_proj_bias_tensor=None,
        up_proj_bias_tensor=None,
        down_proj_bias_tensor=None,
        normalization_bias_tensor=None,
        fused_add_tensor=None
        if fused_add_tensor is None
        else fused_add_tensor.unsqueeze(0),
        store_fused_add_result=store_fused_add_result,
        activation_fn=ActFnType.SiLU,
        normalization_type=norm_type,
        quantization_type=QuantizationType.ROW,
        gate_w_scale=gate_s,
        up_w_scale=up_s,
        down_w_scale=down_s,
        gate_up_in_scale=None,
        down_in_scale=None,
        quant_clipping_bound=0.0,
        output_dtype=output_dtype,
        store_output_in_sbuf=False,
        eps=eps,
        skip_gate_proj=False,
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
        use_tkg_down_proj_optimized_layout=False,
        mode=computation_mode or ComputationMode.AUTO,
        force_cte_mode=False,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        if store_fused_add_result and len(result) == 2:
            return result[0].squeeze(0), result[1].squeeze(0)
        return result[0].squeeze(0)
    return result.squeeze(0)
