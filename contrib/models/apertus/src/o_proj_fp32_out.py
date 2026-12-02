# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode output projection with an FP32 output.

Computes ``active @ weight`` for one tensor-parallel rank and returns the FP32
partial sum. The caller reduces the partial sums across the ranks in FP32 and
casts to the model dtype one time. The model calls it after
``NF.attention_decode`` with ``W_out=None``.

``NF.o_proj`` and the output projection of ``NF.attention_decode`` write the
result in the dtype of the attention input, so a BF16 partial sum adds one
more BF16 rounding of each output element before the TP reduction.

The main path is the NKI kernel in ``kernels/fp32_out_projection.py``. The
torch fallback applies on the CPU (unless the NKI simulator is on), when the
NKI kernels are disabled, and for a shape or dtype that is outside the kernel
envelope.
"""

import torch
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.fp32_out_projection import _MAX_K
from .kernels.fp32_out_projection import (
    fp32_out_projection as _fp32_out_projection_kernel,
)

__all__ = ["o_proj_fp32_out"]


def kernel_refusal_reason(active: Tensor, weight: Tensor) -> str:
    """Return the reason that the kernel cannot run, or ``""`` if it can run.

    The first check is ``can_run_kernel``, so ``VLLM_NEURON_DISABLE_NKI_KERNELS``
    disables this kernel. The kernel takes its launch grid from the process LNC
    degree, so it also runs where only LNC-1 kernels are allowed.

    Args:
        active: ``[B, N, D, S]`` attention output.
        weight: ``[N * D, H]`` output projection shard.

    Returns:
        An empty string when the kernel can run. Otherwise a short reason.

    Example:
        >>> import torch
        >>> a = torch.zeros(1, 2, 128, 1, dtype=torch.bfloat16)
        >>> w = torch.zeros(256, 128, dtype=torch.bfloat16)
        >>> kernel_refusal_reason(a, w)  # doctest: +SKIP
        'kernels-unavailable'
    """
    if not can_run_kernel(active, is_lnc1_kernel=True):
        return "kernels-unavailable"
    if active.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return "dtype"
    if active.dim() != 4 or weight.dim() != 2:
        return "rank"
    _, n_size, d_size, _ = active.shape
    k_size, h_size = weight.shape
    if n_size * d_size != k_size:
        return "shape-mismatch"
    if k_size > _MAX_K:
        return "contraction-size"
    if h_size % get_logical_nc_config() != 0:
        return "hidden-size"
    return ""


def o_proj_fp32_out(active: Tensor, weight: Tensor) -> Tensor:
    """Project the decode attention output of one rank. Return an FP32 result.

    Args:
        active: ``[B, N, D, S]`` attention output, the layout that
            ``NF.attention_decode`` returns with ``W_out=None``.
        weight: ``[N * D, H]`` output projection shard.

    Returns:
        FP32 ``[B * S, H]`` partial sum. Row ``b * S + s`` holds batch ``b``
        and decode position ``s``. The caller does the TP reduction.

    Example:
        >>> import torch
        >>> a = torch.randn(1, 2, 128, 1, dtype=torch.bfloat16)
        >>> w = torch.randn(256, 128, dtype=torch.bfloat16)
        >>> o_proj_fp32_out(a, w).dtype
        torch.float32
    """
    b_size, n_size, d_size, s_size = active.shape
    t_size = b_size * s_size

    # [B, N, D, S] -> [N, D, B, S] -> [K, T]. The contraction axis comes first,
    # so the kernel loads it on the partitions without a transpose.
    x_t = active.permute(1, 2, 0, 3).reshape(n_size * d_size, t_size)
    if kernel_refusal_reason(active, weight):
        return _torch_impl(x_t, weight)

    # wrap_nki(...)[N] selects the LNC grid. The grid must match the LNC of the
    # graph, else neuronx-cc rejects the kernel.
    result = wrap_nki(_fp32_out_projection_kernel)[get_logical_nc_config()](
        x_t=x_t.contiguous(),
        w=weight,
    )
    return result[0] if isinstance(result, (tuple, list)) else result


def _torch_impl(x_t: Tensor, weight: Tensor) -> Tensor:
    """Torch fallback. Return the FP32 ``[T, H]`` result of ``x_t.T @ weight``.

    Args:
        x_t: ``[K, T]`` attention output.
        weight: ``[K, H]`` output projection shard.

    Returns:
        FP32 ``[T, H]`` partial sum.

    Example:
        >>> import torch
        >>> _torch_impl(torch.ones(4, 2), torch.ones(4, 3)).shape
        torch.Size([2, 3])
    """
    return torch.matmul(x_t.float().t(), weight.float())
