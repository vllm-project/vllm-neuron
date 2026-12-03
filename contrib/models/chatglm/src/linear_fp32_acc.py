# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode linear projection with FP32 accumulation and one rounding.

This module wraps the NKI kernel in ``kernels/linear_fp32_acc_tkg.py``. The
kernel computes ``((x @ w) + bias) * scale`` in FP32 and casts the result one
time. The ChatGLM decode path uses it for the QKV projection (FP32 bias add,
softmax scale on the Q columns) and for the output projection (FP32 partial
for the tensor-parallel all-reduce). When the kernel cannot run (for example
in CPU mode), a torch path with the same numerics runs instead.
"""

import torch
from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.linear_fp32_acc_tkg import (
    MAX_K,
    P_MAX,
    linear_fp32_acc_tkg,
    linear_fp32_acc_tkg_torch_ref,
)

__all__ = ["linear_fp32_acc"]


def _can_use_kernel(x: Tensor, w: Tensor, bias: Tensor | None, lnc: int) -> bool:
    """Return True if the kernel supports these inputs.

    Args:
        x: ``[M, K]`` activation.
        w: ``[K, N]`` weight.
        bias: Optional ``[N]`` or ``[1, N]`` bias.
        lnc: Launch grid size.

    Returns:
        True if the kernel can run, else False.

    Example:
        >>> import torch
        >>> _can_use_kernel(torch.zeros(1, 128), torch.zeros(128, 4), None, 1)
        False
    """
    if not can_run_kernel(x):
        return False
    if x.dim() != 2 or w.dim() != 2:
        return False
    m, k = x.shape
    k_w, n = w.shape
    if k != k_w or m > P_MAX or k % P_MAX != 0 or k > MAX_K:
        return False
    if n % lnc != 0:
        return False
    if x.dtype != w.dtype or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if bias is not None and bias.numel() != n:
        return False
    return True


def linear_fp32_acc(
    x: Tensor,
    w: Tensor,
    bias: Tensor | None = None,
    scale_cols: int = 0,
    col_scale: float = 1.0,
    fp32_out: bool = False,
) -> Tensor:
    """Compute ``((x @ w) + bias) * scale`` with FP32 accumulation and one cast.

    The function runs the NKI kernel when the inputs are supported. Otherwise
    it runs a torch path with the same numerics.

    Args:
        x: ``[M, K]`` decode activation (bf16 or fp16). M is a maximum of 128.
        w: ``[K, N]`` weight with the same dtype as ``x``.
        bias: Optional ``[N]`` or ``[1, N]`` bias. The function adds it in FP32.
        scale_cols: Number of leading output columns that ``col_scale``
            multiplies. Use 0 to scale no column.
        col_scale: FP32 scale for the columns ``[0, scale_cols)``. The function
            applies it after the bias.
        fp32_out: Return FP32. Otherwise the result has the dtype of ``x``.

    Returns:
        ``[M, N]`` result.

    Example:
        >>> import torch
        >>> x = torch.ones(1, 128, dtype=torch.bfloat16)
        >>> w = torch.ones(128, 4, dtype=torch.bfloat16)
        >>> linear_fp32_acc(x, w, fp32_out=True).dtype
        torch.float32
    """
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    n = w.shape[-1]
    bias_2d = None if bias is None else bias.reshape(1, n)
    lnc = get_logical_nc_config()

    if not _can_use_kernel(x, w, bias, lnc):
        return linear_fp32_acc_tkg_torch_ref(
            x=x,
            w=w,
            bias=bias_2d,
            scale_cols=scale_cols,
            col_scale=col_scale,
            fp32_out=fp32_out,
        )["out"]

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    # The traced grid matches the LNC of the compile.
    result = wrap_nki(linear_fp32_acc_tkg)[lnc](
        x=x.contiguous(),
        w=w,
        bias=bias_2d,
        scale_cols=scale_cols,
        col_scale=float(col_scale),
        fp32_out=fp32_out,
    )
    return result[0] if isinstance(result, (tuple, list)) else result
