# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""SiLU-gated MLP on the nkilib prefill (CTE) kernel, with a float32 output.

Adapted from ``mlp`` in ``vllm_neuron/functional/mlp.py`` of vLLM Neuron
0.32.0.1.3.0: the same nkilib kernel call, cut down to the one form that this
model uses (no norm, no bias, no quantization, bf16 weights), and sent to the
CTE kernel at every token count.

``NF.mlp`` selects the decode (TKG) kernel for a small token count. The TKG
kernel loads the activation in the output dtype, so a float32 output with bf16
weights fails its matmul dtype check. The CTE kernel gives a float32 output
with bf16 weights at any token count. It splits the tokens across the LNC
cores, so this function pads the token count to a multiple of the LNC degree
and removes the pad rows from the output.

When the kernel cannot run (CPU without the NKI simulator, the NKI kernels
disabled, or a shape outside the kernel limits), the function computes the
same MLP with torch in float32.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.mlp.mlp import mlp as nkilib_mlp
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    NormType,
    QuantizationType,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

__all__ = ["mlp_f32_out"]

_wrapped_mlp = wrap_nki(nkilib_mlp)

# The CTE kernel tiling limits, as in vllm_neuron/functional/mlp.py.
_NUM_HW_PSUM_BANKS = 8
_SRC_PROJ_INT_DIM_TILE_SIZE = 512
_MIN_H_FOR_I_SHARDING = 7168
_MIN_I_FOR_I_SHARDING = 1024
_MAX_T_FOR_I_SHARDING = 256


def num_pad_rows(num_tokens: int, lnc_degree: int) -> int:
    """Return the pad rows that make ``num_tokens`` a multiple of ``lnc_degree``.

    Example:
        >>> num_pad_rows(3, 2)
        1
        >>> num_pad_rows(4, 2)
        0
    """
    return -num_tokens % lnc_degree


def cte_i_tiles_fit(T: int, H: int, inter: int, lnc_degree: int) -> bool:
    """Report if the CTE intermediate tiles fit the PSUM banks.

    CTE shards the intermediate dimension ``inter`` across the LNC cores only
    when ``H``, ``inter`` and ``T`` are in the I-sharding range (the call has
    no bias). Then each core holds ``inter // lnc_degree``.

    Example:
        >>> cte_i_tiles_fit(1024, 3584, 4096, 1)
        True
        >>> cte_i_tiles_fit(1024, 3584, 4736, 1)
        False
    """
    can_shard_on_i = (
        H >= _MIN_H_FOR_I_SHARDING
        and inter >= _MIN_I_FOR_I_SHARDING
        and T <= _MAX_T_FOR_I_SHARDING
    )
    effective_i = inter // lnc_degree if can_shard_on_i else inter
    return math.ceil(effective_i / _SRC_PROJ_INT_DIM_TILE_SIZE) <= _NUM_HW_PSUM_BANKS


def _can_use_kernel(hidden: Tensor, gate_w: Tensor) -> bool:
    """Report if the CTE kernel can run this call."""
    if not can_run_kernel(hidden):
        return False
    if hidden.dim() != 2 or gate_w.dim() != 2:
        return False
    if hidden.dtype != torch.bfloat16 or gate_w.dtype != torch.bfloat16:
        return False
    T, H = hidden.shape
    if H % 128 != 0:
        return False
    lnc_degree = get_logical_nc_config()
    T_padded = T + num_pad_rows(T, lnc_degree)
    return cte_i_tiles_fit(T_padded, H, gate_w.shape[1], lnc_degree)


def _torch_impl(hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor) -> Tensor:
    """Compute ``(silu(x @ gate_w) * (x @ up_w)) @ down_w`` in float32."""
    x = hidden.to(torch.float32)
    gate = x @ gate_w.to(torch.float32)
    up = x @ up_w.to(torch.float32)
    return (F.silu(gate) * up) @ down_w.to(torch.float32)


def mlp_f32_out(hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor) -> Tensor:
    """Run the SiLU-gated MLP and return a float32 result.

    Args:
        hidden: ``[T, H]`` bf16 activation, already normalized.
        gate_w: ``[H, I]`` bf16 gate projection.
        up_w: ``[H, I]`` bf16 up projection.
        down_w: ``[I, H]`` bf16 down projection.

    Returns:
        ``[T, H]`` float32 tensor.

    Example:
        >>> import torch
        >>> x = torch.randn(4, 256, dtype=torch.bfloat16)
        >>> g = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> u = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> d = torch.randn(512, 256, dtype=torch.bfloat16)
        >>> mlp_f32_out(x, g, u, d).dtype
        torch.float32
    """
    if not _can_use_kernel(hidden, gate_w):
        return _torch_impl(hidden, gate_w, up_w, down_w)

    T = hidden.shape[0]
    pad = num_pad_rows(T, get_logical_nc_config())
    # The kernel expects [B, S, H].
    hidden_3d = hidden.unsqueeze(0)
    if pad:
        hidden_3d = F.pad(hidden_3d, (0, 0, 0, pad))

    result = _wrapped_mlp[get_logical_nc_config()](
        hidden_tensor=hidden_3d,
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
        # Give the dtype as a string. The NKI tracer refuses a torch.dtype.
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
        # PREFILL selects the CTE kernel at any token count.
        mode=ComputationMode.PREFILL,
        force_cte_mode=False,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        result = result[0]
    out = result.squeeze(0)
    if pad:
        out = out[:T]
    return out
