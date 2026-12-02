# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Attention output projection with an fp32 partial (NKI kernel and PyTorch path).

vLLM Neuron 0.32.0.1.3.0 has no output projection that keeps the fp32 partial
of a rank (``NF.o_proj`` rounds it to the attention dtype). Mellum needs that
partial for its fp32 tensor-parallel sum (see ``MellumAttention``), so this
module calls the ``o_proj_fp32_partial`` kernel in ``kernels/`` on Neuron and an
fp32 PyTorch matmul elsewhere.
"""

import torch
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.o_proj_fp32_partial import o_proj_fp32_partial

P_MAX = 128
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def can_use_o_proj_fp32_kernel(attention: Tensor, weight: Tensor) -> bool:
    """Return True if :func:`o_proj_fp32` can use the NKI kernel.

    The predicate is False when NKI kernels are disabled, when the tensors are
    on the CPU without the NKI simulator, or when a shape or dtype constraint
    of ``o_proj_fp32_partial`` fails.

    Args:
        attention: ``[N, D, T]`` attention output.
        weight: ``[N * D, H]`` o_proj weight shard.

    Returns:
        True if the kernel path applies.

    Example:
        >>> import torch
        >>> a = torch.zeros(2, 128, 4, dtype=torch.bfloat16)
        >>> w = torch.zeros(256, 2304, dtype=torch.bfloat16)
        >>> can_use_o_proj_fp32_kernel(a, w)  # False on the CPU
        False
    """
    if not can_run_kernel(attention):
        return False

    if attention.dim() != 3 or weight.dim() != 2:
        return False

    num_heads, head_dim, _ = attention.shape
    nd_size, hidden = weight.shape

    if num_heads * head_dim != nd_size:
        return False

    if head_dim > P_MAX:
        return False

    # The LNC programs of the kernel shard H.
    if hidden % get_logical_nc_config() != 0:
        return False

    if attention.dtype != weight.dtype or attention.dtype not in _SUPPORTED_DTYPES:
        return False

    return True


def _torch_o_proj_fp32_impl(attention: Tensor, weight: Tensor) -> Tensor:
    """Compute the fp32 o_proj partial in PyTorch.

    Args:
        attention: ``[N, D, T]`` attention output.
        weight: ``[N * D, H]`` o_proj weight shard.

    Returns:
        fp32 ``[T, H]`` result.

    Example:
        >>> import torch
        >>> a = torch.ones(2, 4, 3, dtype=torch.bfloat16)
        >>> w = torch.ones(8, 5, dtype=torch.bfloat16)
        >>> out = _torch_o_proj_fp32_impl(a, w)
        >>> out.dtype, tuple(out.shape), out[0, 0].item()
        (torch.float32, (3, 5), 8.0)
    """
    num_heads, head_dim, num_tokens = attention.shape
    flat = attention.permute(2, 0, 1).reshape(num_tokens, num_heads * head_dim)
    return torch.matmul(flat.float(), weight.float())


def o_proj_fp32(attention: Tensor, weight: Tensor) -> Tensor:
    """Project the attention output of one rank, and give an fp32 partial.

    Select the ``o_proj_fp32_partial`` NKI kernel when
    :func:`can_use_o_proj_fp32_kernel` is True. Otherwise use a PyTorch
    fp32 matmul. Both paths accumulate in fp32 and keep the result in fp32,
    so the caller can sum the partials across the ranks before it rounds.

    Computes: ``out = attention.permute(2, 0, 1).reshape(T, N * D) @ weight``

    Dimensions:
        N: number of attention heads of this rank.
        D: head dimension.
        T: number of tokens.
        H: hidden size.

    Args:
        attention: bf16 or fp16 ``[N, D, T]`` attention output. This is the
            layout of ``flash_attention(tp_out=True)``.
        weight: ``[N * D, H]`` o_proj weight shard of the same dtype.

    Returns:
        fp32 ``[T, H]`` partial.

    Constraints (the PyTorch path applies if a constraint fails):
        - D must be at most 128.
        - H must divide by the LNC degree.
        - The dtypes must be equal, and bf16 or fp16.

    Example:
        >>> import torch
        >>> a = torch.ones(2, 128, 4, dtype=torch.bfloat16)
        >>> w = torch.ones(256, 2304, dtype=torch.bfloat16)
        >>> out = o_proj_fp32(a, w)
        >>> out.dtype, tuple(out.shape)
        (torch.float32, (4, 2304))
    """
    if can_use_o_proj_fp32_kernel(attention, weight):
        return wrap_nki(o_proj_fp32_partial)[get_logical_nc_config()](
            attention=attention,
            weight=weight,
        )

    return _torch_o_proj_fp32_impl(attention, weight)
