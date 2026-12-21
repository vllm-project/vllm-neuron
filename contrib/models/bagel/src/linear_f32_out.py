# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Dense projection with a float32 output, for TP partial sums.

Wraps the ``linear_f32_out`` kernel of ``kernels/linear_f32_out.py``. The
kernel accumulates in float32 PSUM and writes the float32 sum. The model uses
it for a row-parallel projection before a float32 TP reduction, so that no
bf16 rounding occurs before the reduction, and for the LM head, so that each
logit keeps its float32 value.

The nkilib output projection kernels cannot do this. ``NF.o_proj`` stores its
result in the attention dtype before the DMA, also with a float32
``output_dtype``, and the decode attention block (``NF.attention_decode``) has
no output dtype option.

When the kernel cannot run (CPU without the NKI simulator, or the NKI kernels
disabled), the function uses a float32 torch matmul with the same math.
"""

import torch

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.linear_f32_out import MAX_K
from .kernels.linear_f32_out import linear_f32_out as _linear_f32_out_kernel

__all__ = ["linear_f32_out"]

_KERNEL_DTYPES = (torch.bfloat16, torch.float16)


def _can_use_kernel(x_t: torch.Tensor, weight: torch.Tensor) -> bool:
    """Report if the kernel can run for these inputs.

    The kernel tiles T, K and H itself, with partial tiles. Only the global
    kernel switch, the rank, the dtype and the SBUF limit on K gate it. The
    kernel takes its launch grid from the process LNC degree, so it also runs
    where only LNC-1 kernels are allowed.
    """
    if not can_run_kernel(x_t, is_lnc1_kernel=True):
        return False
    if x_t.dim() != 2 or weight.dim() != 2:
        return False
    if x_t.shape[0] != weight.shape[0]:
        return False
    if x_t.dtype not in _KERNEL_DTYPES or weight.dtype != x_t.dtype:
        return False
    if x_t.shape[0] > MAX_K:
        return False
    return x_t.shape[1] > 0 and weight.shape[1] > 0


def _torch_impl(x_t: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute the same float32 result as the kernel."""
    return x_t.to(torch.float32).t() @ weight.to(torch.float32)


def linear_f32_out(x_t: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``x_t.T @ weight`` and return a float32 result.

    Args:
        x_t: ``[K, T]`` activation with K first. For an attention output in
            the ``[N, D, T]`` layout (``tp_out=True``), pass
            ``attn.reshape(N * D, T)``.
        weight: ``[K, H]`` weight, with the same dtype as ``x_t``.

    Returns:
        ``[T, H]`` float32 tensor.

    Raises:
        ValueError: If ``x_t`` and ``weight`` are not 2D, or if their K
            dimensions are not equal.

    Example:
        >>> import torch
        >>> attn = torch.randn(7, 128, 16, dtype=torch.bfloat16)
        >>> weight = torch.randn(896, 3584, dtype=torch.bfloat16)
        >>> out = linear_f32_out(attn.reshape(896, 16), weight)
        >>> out.dtype, tuple(out.shape)
        (torch.float32, (16, 3584))
    """
    # Check the contract on both paths, so that a bad input fails the same way
    # on the CPU fallback and on the device.
    if x_t.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            f"x_t {tuple(x_t.shape)} and weight {tuple(weight.shape)} are not 2D. "
            "Give x_t as [K, T] and weight as [K, H]."
        )
    if x_t.shape[0] != weight.shape[0]:
        raise ValueError(
            f"K of x_t ({x_t.shape[0]}) is not equal to K of weight "
            f"({weight.shape[0]}). Give x_t as [K, T], not [T, K]."
        )

    if not _can_use_kernel(x_t, weight):
        return _torch_impl(x_t, weight)

    # wrap_nki(...)[N] selects the LNC degree (grid size). The kernel splits
    # H across the cores. The grid must match the configured LNC.
    out = wrap_nki(_linear_f32_out_kernel)[get_logical_nc_config()](
        x_t=x_t.contiguous(),
        weight=weight,
    )
    return out[0] if isinstance(out, (list, tuple)) else out
