# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MoE router dispatch with the NKI ``router_topk`` kernel enabled.

Adapted from ``router`` and ``_can_use_kernel`` in
``vllm_neuron/functional/moe/router.py``. There ``_can_use_kernel`` returns
False before it checks the kernel constraints (an open compile issue on
Trn3), so ``NF.router`` always takes its PyTorch path. This copy checks the
same constraints and calls the plugin's kernel implementation when they
hold. It keeps the PyTorch path for every other case. This model is tested
on Trn2 only.
"""

from typing import Callable

import torch
from torch import Tensor

from vllm_neuron.functional.moe.router import (
    RouterComputationOrder,
    _nki_router_impl,
    _torch_router_impl,
    _validate_router_inputs,
)
from vllm_neuron.utils.neuron_utils import can_run_kernel


def can_use_router_kernel(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str | Callable,
    router_computation_order: RouterComputationOrder,
) -> bool:
    """Return True when the router_topk kernel can run.

    The constraints are those of ``_can_use_kernel`` in the plugin router,
    for a router without bias and without RMSNorm: K <= 8, E <= 512,
    H % 128 == 0, T <= 128 or (T <= 2048 and T % 128 == 0), a "softmax" or
    "sigmoid" activation, and a kernel-supported computation order.

    Example:
        >>> can_use_router_kernel(  # CPU tensors
        ...     torch.zeros(4, 128), torch.zeros(128, 8), 2, "softmax",
        ...     RouterComputationOrder.PRENORM_LINEAR_TOPK_ACT_SCATTER,
        ... )
        False
    """
    if not can_run_kernel(hidden_states):
        return False
    T, H = hidden_states.shape
    E = router_weights.shape[1]
    if top_k > 8 or E > 512 or H % 128 != 0:
        return False
    if T > 128 and (T > 2048 or T % 128 != 0):
        return False
    if not isinstance(activation, str) or activation not in ("softmax", "sigmoid"):
        return False
    return (
        router_computation_order
        != RouterComputationOrder.PRENORM_LINEAR_TOPK_SCATTER_ACT
    )


def router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str,
    computation_dtype: torch.dtype,
    router_computation_order: RouterComputationOrder,
) -> Tensor:
    """Return the dense [T, E] expert affinities. 0 marks a skipped expert.

    Args:
        hidden_states: [T, H] router input.
        router_weights: [H, E] router weight.
        top_k: Experts for each token.
        activation: ``"softmax"`` or ``"sigmoid"``.
        computation_dtype: The dtype of the logits and the affinities.
        router_computation_order: The order of the activation, the top-k and
            the renormalization.

    Example:
        >>> affinities = router(  # doctest: +SKIP
        ...     x, w, 8, "softmax", torch.float32,
        ...     RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        ... )
    """
    _validate_router_inputs(
        hidden_states,
        router_weights,
        top_k,
        None,
        None,
        computation_dtype,
        router_computation_order,
        False,
    )
    use_kernel = can_use_router_kernel(
        hidden_states, router_weights, top_k, activation, router_computation_order
    )
    hidden_states = hidden_states.to(computation_dtype)
    if use_kernel:
        affinities, _ = _nki_router_impl(
            hidden_states=hidden_states,
            router_weights=router_weights,
            top_k=top_k,
            router_bias=None,
            activation=activation,
            computation_dtype=computation_dtype,
            router_computation_order=router_computation_order,
            skip_store_router_logits=True,
            shard_on_tokens=None,
            x_hbm_layout=1,
            x_sb_layout=None,
            use_column_tiling=None,
            use_indirect_dma_scatter=None,
            use_PE_broadcast_w_bias=None,
        )
        return affinities
    affinities, _ = _torch_router_impl(
        hidden_states=hidden_states,
        router_weights=router_weights,
        top_k=top_k,
        router_bias=None,
        activation=activation,
        gamma=None,
        eps=1e-6,
        computation_dtype=computation_dtype,
        router_computation_order=router_computation_order,
    )
    return affinities
