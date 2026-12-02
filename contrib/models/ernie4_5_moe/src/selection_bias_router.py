# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Softmax MoE router with a selection-only bias and FP32 router weight precision.

This router is different from ``NF.router``. ``NF.router`` adds its bias to the
logits, and it multiplies a router weight in the dtype of the hidden states.
This router adds the bias to the softmax probabilities for the top-k selection
only. The returned weights are the unbiased probabilities of the selected
experts, divided by their sum. The ERNIE 4.5 MoE router
(``Ernie4_5_MoeSparseMoeBlock``) uses this algorithm. The NKI kernel is in
``kernels/ernie45_router_topk.py``.

The router weight is FP32 in the checkpoint. Pass it as ``num_parts`` parts
with exact BF16 values (see ``split_router_weight_parts``). The kernel
multiplies BF16 values exactly and accumulates in FP32, so the logits keep the
FP32 precision.
"""

import torch
from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.ernie45_router_topk import (
    PSUM_F_MAX,
    TOPK_MAX,
    ernie45_router_topk,
    ernie45_router_topk_torch_ref,
)

_P_MAX = 128


def split_router_weight_parts(weight: Tensor, num_parts: int) -> Tensor:
    """Split an FP32 [E, H] router weight into the kernel layout [H, num_parts * E].

    Part 0 is the BF16 rounding of the weight. Each next part is the BF16
    rounding of the remaining error. Column ``p * E + e`` holds part ``p`` of
    expert ``e``. Run this function at load time, not in the forward.

    Args:
        weight: [E, H] router weight.
        num_parts: Number of BF16 parts. Use 3 to keep the FP32 precision.

    Returns:
        [H, num_parts * E] BF16 tensor.

    Example:
        >>> w = torch.randn(8, 128)
        >>> parts = split_router_weight_parts(w, 3)
        >>> parts.shape
        torch.Size([128, 24])
        >>> torch.equal(parts.double().reshape(128, 3, 8).sum(1).t(), w.double())
        True
    """
    rest = weight.to(torch.float32)
    parts = []
    for _ in range(num_parts):
        part = rest.to(torch.bfloat16)
        parts.append(part)
        rest = rest - part.to(torch.float32)
    return torch.cat(parts, dim=0).t().contiguous()


def selection_bias_router_kernel_check(
    hidden_states: Tensor,
    router_weight_parts: Tensor,
    selection_bias: Tensor,
    top_k: int,
    num_parts: int,
) -> tuple[bool, str]:
    """Return the kernel eligibility of ``selection_bias_router`` and the reason.

    The first check is ``can_run_kernel``, so that
    ``VLLM_NEURON_DISABLE_NKI_KERNELS`` disables this kernel.

    Example:
        >>> ok, reason = selection_bias_router_kernel_check(
        ...     torch.zeros(4, 128, dtype=torch.bfloat16),
        ...     torch.zeros(128, 24, dtype=torch.bfloat16), torch.zeros(8), 2, 3)
        >>> reason
        'nki_disabled_or_cpu'
    """
    if not can_run_kernel(hidden_states):
        return False, "nki_disabled_or_cpu"
    if hidden_states.dim() != 2 or hidden_states.dtype != torch.bfloat16:
        return False, "hidden_states_not_2d_bf16"
    if router_weight_parts.dim() != 2 or router_weight_parts.dtype != torch.bfloat16:
        return False, "router_weight_parts_not_2d_bf16"
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens < 1:
        return False, "no_tokens"
    if hidden_size % _P_MAX != 0 or router_weight_parts.shape[0] != hidden_size:
        return False, "hidden_size_layout"
    total_columns = router_weight_parts.shape[1]
    if num_parts < 1 or total_columns % num_parts != 0:
        return False, "num_parts_layout"
    num_experts = total_columns // num_parts
    if num_experts < TOPK_MAX or total_columns > PSUM_F_MAX:
        return False, "num_experts_range"
    if selection_bias.numel() != num_experts:
        return False, "selection_bias_shape"
    if not 1 <= top_k <= TOPK_MAX:
        return False, "top_k_range"
    return True, "eligible"


def _can_use_selection_bias_router_kernel(
    hidden_states: Tensor,
    router_weight_parts: Tensor,
    selection_bias: Tensor,
    top_k: int,
    num_parts: int,
) -> bool:
    """Return True if the NKI kernel can run ``selection_bias_router``.

    Example:
        >>> _can_use_selection_bias_router_kernel(
        ...     torch.zeros(4, 128, dtype=torch.bfloat16),
        ...     torch.zeros(128, 24, dtype=torch.bfloat16), torch.zeros(8), 2, 3)
        False
    """
    if not can_run_kernel(hidden_states):
        return False
    return selection_bias_router_kernel_check(
        hidden_states, router_weight_parts, selection_bias, top_k, num_parts
    )[0]


def selection_bias_router(
    hidden_states: Tensor,
    router_weight_parts: Tensor,
    selection_bias: Tensor,
    top_k: int,
    norm_min: float,
    num_parts: int,
    return_logits: bool = False,
) -> tuple[Tensor, ...]:
    """Route tokens with a softmax router and a selection-only bias.

    Algorithm (all in FP32)::

        logits = hidden_states @ W.T
        probs = softmax(logits)
        expert_index = topk(probs + selection_bias, top_k)
        weights = probs[expert_index] / max(sum(probs[expert_index]), norm_min)

    The NKI kernel runs when ``_can_use_selection_bias_router_kernel`` is
    True. Else a torch implementation with the same algorithm runs.

    Args:
        hidden_states: [T, H] BF16 hidden states.
        router_weight_parts: [H, num_parts * E] BF16 parts from
            ``split_router_weight_parts``.
        selection_bias: [E] or [1, E] bias for the selection.
        top_k: Number of selected experts.
        norm_min: Lower limit of the sum of the selected probabilities.
        num_parts: Number of weight parts.
        return_logits: Also return the [T, E] FP32 logits.

    Returns:
        expert_affinities: [T, E] FP32 weights, zero for the experts that are
            not selected.
        expert_index: [T, top_k] int32 indices of the selected experts.
        router_logits: [T, E] FP32 logits, only when ``return_logits`` is True.

    Example:
        >>> h = torch.randn(4, 128).to(torch.bfloat16)
        >>> w = split_router_weight_parts(torch.randn(8, 128), 3)
        >>> aff, idx = selection_bias_router(h, w, torch.zeros(8), 2, 1e-12, 3)
        >>> aff.shape, idx.shape
        (torch.Size([4, 8]), torch.Size([4, 2]))
    """
    num_experts = router_weight_parts.shape[1] // num_parts
    bias_row = selection_bias.reshape(1, num_experts).to(torch.float32)
    if _can_use_selection_bias_router_kernel(
        hidden_states, router_weight_parts, selection_bias, top_k, num_parts
    ):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        # Launch at the process LNC degree. The traced grid must match the
        # LNC of the graph, else the compiler rejects the kernel.
        router_logits, expert_affinities, expert_index = wrap_nki(ernie45_router_topk)[
            get_logical_nc_config()
        ](
            x=hidden_states,
            w=router_weight_parts,
            bias=bias_row,
            top_k=top_k,
            norm_min=norm_min,
            num_parts=num_parts,
        )
    else:
        out = ernie45_router_topk_torch_ref(
            hidden_states, router_weight_parts, bias_row, top_k, norm_min, num_parts
        )
        router_logits = out["router_logits"]
        expert_affinities = out["expert_affinities"]
        expert_index = out["expert_index"]
    if return_logits:
        return expert_affinities, expert_index, router_logits
    return expert_affinities, expert_index
