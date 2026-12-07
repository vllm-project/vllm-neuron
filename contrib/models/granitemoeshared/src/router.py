# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill router of GraniteMoeShared, adapted from ``vllm_neuron/functional/moe/router.py``.

GraniteMoeShared routes with a linear layer, a top-k over the logits and a
softmax over the top-k values: the ``PRENORM_LINEAR_TOPK_ACT_SCATTER`` order of
the shared router, without a norm and without a bias. At vLLM Neuron
0.32.0.1.3.0 the kernel gate of the shared router (``_can_use_kernel``) returns
False for every input, so ``NF.router`` always runs its PyTorch path. This file
keeps the kernel constraints of that gate without the early return, and calls
the shared ``router_topk`` kernel wrapper (``_nki_router_impl``) when they
hold. The gate also refuses Trn3, where the shared router has the kernel off
because of a compile issue. Otherwise it calls ``NF.router``, which runs the
PyTorch path with the same math.

Both paths compute the router logits in FP32 and return FP32 affinities.
"""

import torch
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.router import (
    RouterComputationOrder,
    _nki_router_impl,
)
from vllm_neuron.utils.neuron_utils import can_run_kernel

# Kernel limits of router_topk (the constraints of _can_use_kernel in the
# shared router).
_KERNEL_MAX_TOP_K = 8
_KERNEL_MAX_EXPERTS = 512
_KERNEL_PARTITION = 128
_KERNEL_MAX_TOKENS = 2048


# get_platform_target() is not traceable under fullgraph=True. Fold the result
# to a constant off the graph.
@torch._dynamo.assume_constant_result
def _is_trn3_platform() -> bool:
    from libtorch_neuronx_lite.compile.platform import get_platform_target

    try:
        return get_platform_target().startswith("trn3")
    except RuntimeError:
        # No platform override and no Neuron runtime (a bare CPU run).
        return False


def can_use_router_kernel(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> bool:
    """Return True if the ``router_topk`` NKI kernel can route these inputs.

    The kernel needs a Neuron device (or the NKI simulator in CPU mode) and is
    not used on Trn3. It also needs ``top_k <= 8``, at most 512 experts, a
    hidden size that divides by 128, and ``T <= 128`` or ``T <= 2048`` with
    ``T % 128 == 0``.

    Args:
        hidden_states: Router input ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.

    Example:
        >>> # CPU mode without the NKI simulator: the kernel cannot run.
        >>> can_use_router_kernel(torch.zeros(128, 1536), torch.zeros(1536, 62), 6)
        False
    """
    if not can_run_kernel(hidden_states):
        return False
    if _is_trn3_platform():
        return False
    T, H = hidden_states.shape
    E = router_weights.shape[1]
    if top_k > _KERNEL_MAX_TOP_K or E > _KERNEL_MAX_EXPERTS:
        return False
    if H % _KERNEL_PARTITION != 0:
        return False
    if T > _KERNEL_PARTITION and (T > _KERNEL_MAX_TOKENS or T % _KERNEL_PARTITION != 0):
        return False
    return True


def topk_softmax_router(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> Tensor:
    """Return the dense expert affinities ``[T, E]`` of the GraniteMoeShared router.

    The math is Linear -> top-k on the logits -> softmax over the top-k values
    -> scatter, in FP32. The other experts get zero.

    Args:
        hidden_states: Normalized hidden states ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.

    Returns:
        ``[T, E]`` FP32 affinities. Each row has ``top_k`` nonzero values that
        add up to 1.

    Example:
        >>> h = torch.randn(4, 128)
        >>> w = torch.randn(128, 16)
        >>> a = topk_softmax_router(h, w, top_k=2)
        >>> a.shape, int((a[0] != 0).sum())
        (torch.Size([4, 16]), 2)
    """
    if can_use_router_kernel(hidden_states, router_weights, top_k):
        # The kernel needs the same dtype for x and w, so both are cast to the
        # FP32 computation dtype, as the PyTorch path computes.
        expert_affinities, _ = _nki_router_impl(
            hidden_states=hidden_states.to(torch.float32).contiguous(),
            router_weights=router_weights.to(torch.float32).contiguous(),
            top_k=top_k,
            router_bias=None,
            activation="softmax",
            computation_dtype=torch.float32,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_TOPK_ACT_SCATTER,
            skip_store_router_logits=True,
            shard_on_tokens=None,
            x_hbm_layout=1,  # [T, H]
            x_sb_layout=None,
            use_column_tiling=None,
            use_indirect_dma_scatter=None,
            use_PE_broadcast_w_bias=None,
        )
        return expert_affinities
    return NF.router(
        hidden_states=hidden_states,
        router_weights=router_weights,
        top_k=top_k,
        router_bias=None,
        activation="softmax",
        computation_dtype=torch.float32,
    )
