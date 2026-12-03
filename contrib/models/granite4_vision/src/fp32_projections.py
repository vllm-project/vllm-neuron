# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP32-output output projection and MLP, adapted from ``vllm_neuron/functional/attention/o_proj.py`` and ``vllm_neuron/functional/mlp.py`` (v0.32.0.1.3.0).

The text decoder keeps the FP32 result of each row-parallel projection through
the tensor-parallel reduction and rounds it to BF16 one time, after the sum
(see ``Granite4VisionTextAttention`` and ``Granite4VisionTextMLP`` in
``model.py``). An unsharded BF16 matmul also accumulates in FP32 and rounds
once; rounding each rank's partial sum to BF16 before the reduction would add
one rounding for each rank. The matmul operands stay BF16.

The shipped functions do not give that result:

- ``vllm_neuron.functional.o_proj`` calls the output projection kernel with
  ``output_dtype=None``, so the output has the dtype of the attention input
  (BF16).
- ``vllm_neuron.functional.mlp`` lets the nkilib kernel choose between its CTE
  and TKG paths by the token count, and a decode step (a few tokens) takes
  TKG. TKG cannot give an FP32 output from BF16 weights.

This module calls the same nkilib kernels for the one unquantized, bias-free
call that the decoder makes, and asks them for an FP32 output. It does not copy
the quantized, normed, fused-add or LoRA routes of the shared functions. The
torch fallbacks (CPU mode, or a shape that a kernel cannot run) calculate the
projection in FP32, as the kernels accumulate it.
"""

import torch
from nkilib.core.output_projection.output_projection_cte import (
    output_projection_cte,
)
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    NormType,
    OProjAttentionLayout,
    QuantizationType,
)
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.functional.attention.o_proj import (
    _can_use_kernel as _o_proj_kernel_can_run,
)
from vllm_neuron.functional.mlp import _cte_i_tiles_fit, wrapped_mlp
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The hidden dim of the nkilib MLP kernel is tiled by 128 partitions.
_PARTITION_SIZE = 128

_wrapped_output_projection = wrap_nki(output_projection_cte)


def o_proj_fp32_out(active: Tensor, weight: Tensor) -> Tensor:
    """Project a BNdS attention output and return the FP32 result.

    Computes ``active @ weight`` with ``active`` in the ``[B, N, D, S]``
    (BNdS) layout of ``vllm_neuron.functional.flash_attention`` with
    ``tp_out=True``.

    The kernel path gives the kernel an FP32 attention input and asks for an
    FP32 output. The float kernel stores its FP32 PSUM result in an SBUF tile
    of the attention dtype, so a BF16 attention would round the result to BF16
    before the FP32 store. The BNdS load casts the attention to the weight
    dtype, so the matmul inputs stay BF16.

    Args:
        active: The attention output, shape [B, N, D, S].
        weight: The output projection weight of this rank, shape [N * D, H].

    Returns:
        The FP32 projection of this rank, shape [B, S, H]. Under TP it is the
        partial sum that the caller reduces.

    Example:
        >>> attn = torch.randn(1, 2, 128, 16, dtype=torch.bfloat16)
        >>> w = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> o_proj_fp32_out(attn, w).dtype
        torch.float32
    """
    if active.dim() != 4:
        raise ValueError(
            f"o_proj_fp32_out takes a 4D BNdS attention output. The input has "
            f"shape {tuple(active.shape)}."
        )
    if _o_proj_kernel_can_run(
        active, weight, QuantizationType.NONE, OProjAttentionLayout.BNdS
    ):
        return _wrapped_output_projection[get_logical_nc_config()](
            attention=active.to(torch.float32),
            weight=weight,
            bias=None,
            quantization_type=QuantizationType.NONE,
            input_scales=None,
            weight_scales=None,
            # A dtype name: an NKI kernel argument does not take a torch.dtype.
            output_dtype="float32",
            dtype_mode=DtypeMode.NON_OCP,
            compact_weight_scales=False,
            attention_layout=OProjAttentionLayout.BNdS,
        )

    B, N, D, S = active.shape
    x = active.permute(0, 3, 1, 2).reshape(B, S, N * D)
    return x.to(torch.float32) @ weight.to(torch.float32)


def can_use_mlp_cte_kernel(hidden: Tensor, gate_w: Tensor) -> bool:
    """Whether the nkilib CTE MLP kernel can run this unquantized, bias-free call.

    The checks are those of ``_can_use_kernel`` in
    ``vllm_neuron/functional/mlp.py`` for a call that routes to CTE: the
    kernels can run on the device of ``hidden``, the hidden dim is a multiple
    of 128, and the intermediate-dim tiles fit the PSUM banks at the active
    LNC degree.

    Args:
        hidden: The activation, shape [T, H].
        gate_w: The gate projection weight of this rank, shape [H, I].

    Returns:
        True if the kernel can run the call, False for the torch fallback.

    Example:
        >>> # A CPU tensor in CPU mode, outside the NKI simulator.
        >>> x = torch.zeros(4, 2048, dtype=torch.bfloat16)
        >>> can_use_mlp_cte_kernel(x, torch.zeros(2048, 256, dtype=torch.bfloat16))
        False
    """
    if not can_run_kernel(hidden):
        return False
    num_tokens, hidden_size = hidden.shape
    if hidden_size % _PARTITION_SIZE != 0:
        return False
    intermediate_size = gate_w.shape[1]
    return _cte_i_tiles_fit(
        num_tokens, hidden_size, intermediate_size, False, get_logical_nc_config()
    )


def _torch_mlp_fp32_out(
    hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor
) -> Tensor:
    """Return ``(silu(hidden @ gate_w) * (hidden @ up_w)) @ down_w`` in FP32."""
    gate = hidden @ gate_w
    up = hidden @ up_w
    activated = torch.nn.functional.silu(gate) * up
    # Keep the FP32 sum. Do not round it to the activation dtype.
    return activated.to(torch.float32) @ down_w.to(torch.float32)


def mlp_fp32_out(
    hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor
) -> Tensor:
    """Run ``down(silu(gate(x)) * up(x))`` and return the FP32 result.

    The call selects the CTE kernel at every token count, so a decode step
    also gets an FP32 output. CTE shards the tokens across the LNC cores, so
    the kernel path pads the token dim with zero rows to a multiple of the LNC
    degree and drops the pad rows from the output.

    Args:
        hidden: The normalized activation in BF16, shape [T, H].
        gate_w: The gate projection weight of this rank, shape [H, I].
        up_w: The up projection weight of this rank, shape [H, I].
        down_w: The down projection weight of this rank, shape [I, H].

    Returns:
        The FP32 MLP output of this rank, shape [T, H]. Under TP it is the
        partial sum that the caller reduces.

    Example:
        >>> x = torch.randn(4, 256, dtype=torch.bfloat16)
        >>> w = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> mlp_fp32_out(x, w, w, w.T.contiguous()).dtype
        torch.float32
    """
    if not can_use_mlp_cte_kernel(hidden, gate_w):
        return _torch_mlp_fp32_out(hidden, gate_w, up_w, down_w)

    num_tokens = hidden.shape[0]
    lnc = get_logical_nc_config()
    num_pad_tokens = -num_tokens % lnc
    if num_pad_tokens:
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, num_pad_tokens))

    result = wrapped_mlp[lnc](
        hidden_tensor=hidden.unsqueeze(0),
        gate_proj_weights_tensor=gate_w,
        up_proj_weights_tensor=up_w,
        down_proj_weights_tensor=down_w,
        normalization_weights_tensor=None,
        gate_proj_bias_tensor=None,
        up_proj_bias_tensor=None,
        down_proj_bias_tensor=None,
        normalization_bias_tensor=None,
        fused_add_tensor=None,
        store_fused_add_result=False,
        activation_fn=ActFnType.SiLU,
        normalization_type=NormType.NO_NORM,
        quantization_type=QuantizationType.NONE,
        gate_w_scale=None,
        up_w_scale=None,
        down_w_scale=None,
        gate_up_in_scale=None,
        down_in_scale=None,
        quant_clipping_bound=0.0,
        # A dtype name: an NKI kernel argument does not take a torch.dtype.
        output_dtype="float32",
        store_output_in_sbuf=False,
        eps=1e-6,
        skip_gate_proj=False,
        use_tkg_gate_up_proj_column_tiling=False,
        use_tkg_down_proj_column_tiling=False,
        use_tkg_down_proj_optimized_layout=False,
        gate_clamp_upper_limit=None,
        gate_clamp_lower_limit=None,
        up_clamp_upper_limit=None,
        up_clamp_lower_limit=None,
        # force_cte_mode selects the CTE kernel at every token count (nkilib
        # is_mlp_tkg).
        mode=ComputationMode.AUTO,
        force_cte_mode=True,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        result = result[0]
    return result.squeeze(0)[:num_tokens]
