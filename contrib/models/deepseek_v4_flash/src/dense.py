# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Dense projections and the shared expert of DeepSeek-V4-Flash.

- ``project`` computes ``x @ weight`` with ``NF.qkv_proj`` in the ``BSD``
  layout with no norm, so the kernel is a plain projection kernel. The
  attention uses it for ``wq_a``, ``wq_b``, ``wkv``, the compressor ``wkv``
  and ``wgate``, each group of ``wo_a``, and ``wo_b``. On the CPU,
  ``NF.qkv_proj`` computes the same product in torch.
- ``shared_expert`` computes ``silu(min(gate, limit)) * clamp(up, -limit,
  limit)`` and the down projection. Only the TKG mode of the nkilib MLP kernel
  applies the gate and up clamps, so the function calls the kernel in
  ``DECODE`` mode (TKG at any token count, in tiles of ``BS_TILE_SIZE``) for
  the prefill and the decode token counts. The kernel call is adapted from
  ``mlp()`` in ``vllm_neuron/functional/mlp.py`` of vLLM Neuron 0.32.0.1.3.0,
  which picks ``AUTO`` mode for this call, and the CTE mode of ``AUTO``
  rejects the clamps. The torch path applies the clamps before the
  activation, as the kernel does.

The weights use the kernel layout ``[in, out]``. The loaders transpose them
one time at load, so the graph does not transpose a weight.
"""

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    NormType,
    QKVOutputLayout,
    QuantizationType,
)

import vllm_neuron.functional as NF

# Import the names from the module path. The package attribute
# ``vllm_neuron.functional.mlp`` is the ``mlp`` function, not the module.
from vllm_neuron.functional.mlp import _can_use_kernel as _can_use_mlp_kernel
from vllm_neuron.functional.mlp import _tkg_runs_shape, wrapped_mlp
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel


def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``x @ weight`` for ``x [T, K]`` and ``weight [K, N]``.

    Example:
        >>> y = project(torch.randn(3, 8), torch.randn(8, 4))
        >>> y.shape
        torch.Size([3, 4])
    """
    out = NF.qkv_proj(x.unsqueeze(0), weight, output_layout=QKVOutputLayout.BSD)
    return out.squeeze(0)


def shared_expert_uses_kernel(x: torch.Tensor, gate_w: torch.Tensor) -> bool:
    """Return True if ``shared_expert`` calls the nkilib TKG kernel for ``x``.

    Example:
        >>> shared_expert_uses_kernel(torch.zeros(4, 128), torch.zeros(128, 128))
        False
    """
    if not can_run_kernel(x):
        return False
    if not _tkg_runs_shape(x.shape[0], x.shape[1]):
        return False
    return _can_use_mlp_kernel(
        x, gate_w, None, None, None, QuantizationType.NONE, ComputationMode.DECODE
    )


def shared_expert(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Return the clamped SwiGLU expert output ``[T, H]`` for ``x [T, H]``.

    ``gate_w`` and ``up_w`` are ``[H, I]``, and ``down_w`` is ``[I, H]``.

    Example:
        >>> h, i = 8, 4
        >>> y = shared_expert(torch.randn(3, h), torch.randn(h, i),
        ...                   torch.randn(h, i), torch.randn(i, h), 10.0)
        >>> y.shape
        torch.Size([3, 8])
    """
    if not shared_expert_uses_kernel(x, gate_w):
        gate = (x @ gate_w).clamp(max=limit)
        up = (x @ up_w).clamp(min=-limit, max=limit)
        return (F.silu(gate) * up) @ down_w
    result = wrapped_mlp[get_logical_nc_config()](
        hidden_tensor=x.unsqueeze(0),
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
        output_dtype=None,
        store_output_in_sbuf=False,
        eps=1e-6,
        skip_gate_proj=False,
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
        use_tkg_down_proj_optimized_layout=False,
        gate_clamp_upper_limit=limit,
        gate_clamp_lower_limit=None,
        up_clamp_upper_limit=limit,
        up_clamp_lower_limit=-limit,
        mode=ComputationMode.DECODE,
        force_cte_mode=False,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        result = result[0]
    return result.squeeze(0)
