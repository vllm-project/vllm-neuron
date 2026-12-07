# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""O projection with a torch fallback for an fp32 input and a bf16 weight.

The fallback is adapted from ``_torch_o_proj_impl`` in
``vllm_neuron/functional/attention/o_proj.py``. HyperCLOVAX gives the O
projection an fp32 input in prefill, so that the TP reduce-scatter adds the
partial sums in fp32 (see ``HyperCLOVAXAttention.forward_prefill`` in
``model.py``). The NKI kernel accepts that input: it casts the input to the
weight dtype, accumulates in fp32 and writes the output in the input dtype.
The plugin's torch fallback multiplies the two tensors as they are, and torch
does not multiply an fp32 tensor by a bf16 tensor. ``o_proj`` below therefore
calls the plugin's ``NF.o_proj`` whenever that call works (the kernel can run,
or the two dtypes are the same), and otherwise runs the fallback here, which
does what the kernel does.
"""

import torch

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.o_proj import _can_use_kernel


def torch_o_proj_mixed_dtype(
    active: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Compute the O projection of ``active`` [B, N, D, S] with ``weight`` [N*D, H].

    Cast ``active`` to the weight dtype, multiply in fp32, and return [B, S, H]
    in the dtype of ``active``, as the NKI kernel does.

    Example:
        >>> active = torch.randn(1, 6, 128, 16)  # fp32
        >>> weight = torch.randn(768, 256).to(torch.bfloat16)
        >>> torch_o_proj_mixed_dtype(active, weight).dtype
        torch.float32
    """
    B, N, D, S = active.shape
    x = active.to(weight.dtype).float().permute(0, 3, 1, 2).reshape(B, S, N * D)
    return (x @ weight.float()).to(active.dtype)


def o_proj(active: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return the O projection [B, S, H] of ``active`` [B, N, D, S], without bias.

    Use the plugin's ``NF.o_proj`` when the NKI kernel can run or when the
    dtypes agree. Use :func:`torch_o_proj_mixed_dtype` otherwise.
    """
    if active.dtype == weight.dtype or _can_use_kernel(active, weight):
        return NF.o_proj(active, weight, None)
    return torch_o_proj_mixed_dtype(active, weight)
