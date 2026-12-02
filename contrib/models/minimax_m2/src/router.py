# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP32 sigmoid router with a selection-only correction bias and top-8 selection.

This file holds the router wrapper that MiniMax-M2 needs. vLLM Neuron
0.32.0.1.3.0 ships no router with this contract, so the folder carries its
own NKI kernel (:mod:`.kernels.sigmoid_bias_topk_router`) and this wrapper.

The router computes ``scores = sigmoid(hidden @ W.T)`` in float32. It adds the
correction bias to the scores only to select the top-k experts. The routing
weights are the unbiased scores of the selected experts, divided by their sum.

The routers that the plugin ships (``NF.router`` and ``NF.moe_block_tkg``)
take a projection bias that they add to the router logits, so the bias changes
both the selection and the weights. That does not agree with this contract.
When the kernel cannot run, this module uses a torch path with the same math.
"""

from typing import Tuple

import torch
import torch.nn.functional as F

from vllm_neuron.utils.neuron_utils import can_run_kernel

#: The kernel uses max8, so it supports exactly 8 selected experts.
_KERNEL_TOP_K = 8
_PARTITIONS = 128
_MAX_EXPERTS = 512


def _can_use_nki_sigmoid_bias_router(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> bool:
    """Report if the NKI router kernel supports these inputs.

    Example:
        >>> _can_use_nki_sigmoid_bias_router(
        ...     torch.zeros(4, 128), torch.zeros(128, 128), torch.zeros(128), 8
        ... )
        False
    """
    if not can_run_kernel(hidden):
        return False
    if hidden.dim() != 2 or hidden.dtype not in (torch.bfloat16, torch.float32):
        return False
    if gate_weight.dtype != torch.float32 or correction_bias.dtype != torch.float32:
        return False
    num_experts, hidden_size = gate_weight.shape
    return (
        top_k == _KERNEL_TOP_K
        and hidden.shape[1] == hidden_size
        and hidden_size % _PARTITIONS == 0
        and num_experts % _PARTITIONS == 0
        and num_experts <= _MAX_EXPERTS
        and correction_bias.numel() == num_experts
    )


def _torch_impl(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the router in torch with the same math as the kernel."""
    logits = F.linear(hidden.to(gate_weight.dtype), gate_weight)
    scores = torch.sigmoid(logits.float())
    choice = scores + correction_bias.float()
    _, top_idx = torch.topk(choice, top_k, dim=-1)
    top_w = scores.gather(1, top_idx)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    dense = torch.zeros_like(scores)
    return dense.scatter(1, top_idx, top_w), top_idx.to(torch.int32)


def sigmoid_bias_topk_router(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the dense routing weights and the selected expert indices.

    The NKI kernel runs when ``_can_use_nki_sigmoid_bias_router`` is true.
    Otherwise the torch path runs. Both paths compute in float32.

    Args:
        hidden: ``[T, H]`` hidden states, bfloat16 or float32.
        gate_weight: ``[E, H]`` float32 router weight.
        correction_bias: ``[E]`` or ``[1, E]`` float32 selection bias.
        top_k: The number of experts that each token selects.

    Returns:
        ``(affinities, top_index)``. ``affinities`` is a float32 ``[T, E]``
        tensor with 0 for each expert that a token did not select.
        ``top_index`` is an int32 ``[T, top_k]`` tensor, in the order of
        descending biased score.

    Example:
        >>> h = torch.randn(3, 128)
        >>> w = torch.randn(16, 128)
        >>> aff, idx = sigmoid_bias_topk_router(h, w, torch.zeros(16), 8)
        >>> tuple(aff.shape), tuple(idx.shape)
        ((3, 16), (3, 8))
    """
    if not _can_use_nki_sigmoid_bias_router(
        hidden, gate_weight, correction_bias, top_k
    ):
        return _torch_impl(hidden, gate_weight, correction_bias, top_k)

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .kernels import sigmoid_bias_topk_router as _router_kernel

    # The launch grid must match the LNC of the graph, else neuronx-cc rejects
    # the kernel (NCC_ENKI003). The kernel shards the token tiles itself.
    affinities, top_index = wrap_nki(_router_kernel)[get_logical_nc_config()](
        hidden=hidden,
        gate_weight=gate_weight,
        correction_bias=correction_bias.reshape(1, -1),
    )
    return affinities, top_index
