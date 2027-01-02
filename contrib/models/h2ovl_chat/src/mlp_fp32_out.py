# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""SwiGLU MLP with an fp32 down-projection output, adapted from ``vllm_neuron/functional/mlp.py``.

At TP > 1 each rank holds a partial down projection, and the TP reduce adds the
partials. A BF16 partial adds one rounding on each rank before the sum. The
text MLP of this model therefore keeps each partial in fp32, reduces in fp32,
and casts the sum to BF16 once (see ``H2OVLTextMLP`` in ``model.py``).

``vllm_neuron.functional.mlp.mlp`` of vLLM Neuron 0.32.0.1.3.0 cannot give that
output: it passes ``output_dtype`` to the nkilib kernel as a ``torch.dtype``,
where the kernel takes an NKI dtype name, and its decode (TKG) path loads the
input in ``output_dtype``, so an fp32 output with a BF16 input fails in the
matmul. This file has the part of ``mlp`` that this model needs, for the one
call that it makes (BF16 input, no norm, no bias, no quantization, SiLU):

* On Neuron, the prefill (CTE) kernel at every token count, with the fp32 NKI
  output dtype. The CTE kernel splits the token rows across the logical cores
  when it does not split the intermediate dimension, so the token count must
  divide by the core count: the function adds zero rows for that, and removes
  the extra output rows after the call.
* Otherwise (CPU mode, or a shape that the kernel does not take), the torch
  path, which multiplies the down projection in fp32.
"""

from __future__ import annotations

import nki.language as nl
import torch
import torch.nn.functional as F
from libtorch_neuronx_lite.nki.nki_dtype import torch_to_nki_dtype
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    NormType,
    QuantizationType,
)
from torch import Tensor

from vllm_neuron.functional.mlp import _cte_i_tiles_fit, wrapped_mlp
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

#: The output dtype of the down projection.
OUTPUT_DTYPE = torch.float32


def _drop_pad_rows(out: Tensor, pad_rows: int) -> Tensor:
    """Remove the zero token rows that ``mlp_fp32_out`` adds before the kernel.

    Return a contiguous tensor, so that a caller can run an in-place collective
    on the result.

    Example:
        >>> _drop_pad_rows(torch.zeros(4, 8), 1).shape
        torch.Size([3, 8])
    """
    if pad_rows == 0:
        return out
    return out[: out.shape[0] - pad_rows].contiguous()


def _can_use_cte_kernel(hidden: Tensor, gate_w: Tensor) -> bool:
    """Whether the nkilib CTE kernel can run this call.

    The kernel needs a Neuron tensor outside CPU mode, a hidden size that is a
    multiple of 128, and intermediate-dimension tiles that fit the PSUM banks
    at the active LNC degree (the CTE check of ``vllm_neuron.functional.mlp``).

    Example:
        >>> _can_use_cte_kernel(torch.zeros(4, 256), torch.zeros(256, 512))
        False
    """
    if not can_run_kernel(hidden):
        return False
    T, H = hidden.shape
    if H % 128 != 0:
        return False
    return _cte_i_tiles_fit(T, H, gate_w.shape[1], False, get_logical_nc_config())


def _torch_mlp_fp32_out(
    hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor
) -> Tensor:
    """Torch path: ``silu(x @ gate) * (x @ up)``, then the down projection in fp32.

    The kernel accumulates in fp32 and writes fp32, so the down projection
    multiplies the same values in fp32 here.

    Example:
        >>> out = _torch_mlp_fp32_out(
        ...     torch.randn(3, 8), torch.randn(8, 16), torch.randn(8, 16),
        ...     torch.randn(16, 8),
        ... )
        >>> out.dtype
        torch.float32
    """
    activated = F.silu(hidden @ gate_w) * (hidden @ up_w)
    return activated.to(OUTPUT_DTYPE) @ down_w.to(OUTPUT_DTYPE)


def mlp_fp32_out(
    hidden: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor
) -> Tensor:
    """SwiGLU MLP whose down projection gives an fp32 ``[T, H]`` output.

    Args:
        hidden: ``[T, H]`` BF16 input.
        gate_w: ``[H, I]`` gate projection weight.
        up_w: ``[H, I]`` up projection weight.
        down_w: ``[I, H]`` down projection weight.

    Returns:
        ``[T, H]`` fp32 output (the partial sum of this rank at TP > 1).

    Example:
        >>> out = mlp_fp32_out(
        ...     torch.randn(3, 8), torch.randn(8, 16), torch.randn(8, 16),
        ...     torch.randn(16, 8),
        ... )
        >>> out.shape, out.dtype
        (torch.Size([3, 8]), torch.float32)
    """
    if not _can_use_cte_kernel(hidden, gate_w):
        return _torch_mlp_fp32_out(hidden, gate_w, up_w, down_w)

    T, _ = hidden.shape
    lnc = get_logical_nc_config()
    pad_rows = (-T) % lnc
    if pad_rows:
        hidden = F.pad(hidden, (0, 0, 0, pad_rows))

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
        output_dtype=getattr(nl, torch_to_nki_dtype(OUTPUT_DTYPE)),
        store_output_in_sbuf=False,
        eps=1e-6,
        skip_gate_proj=False,
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
        use_tkg_down_proj_optimized_layout=False,
        gate_clamp_upper_limit=None,
        gate_clamp_lower_limit=None,
        up_clamp_upper_limit=None,
        up_clamp_lower_limit=None,
        mode=ComputationMode.AUTO,
        force_cte_mode=True,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(result, (tuple, list)):
        result = result[0]
    return _drop_pad_rows(result.squeeze(0), pad_rows)
