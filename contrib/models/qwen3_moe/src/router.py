# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3-MoE prefill router, adapted from ``vllm_neuron/functional/moe/router.py`` of vLLM Neuron 0.32.0.1.3.0.

Qwen3-MoE routes each token with a softmax over all experts, the top-k of the
softmax values and an L1 renormalization of those k values
(``norm_topk_prob=True``). That is the ``PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER``
order of the shared router, and the only order that this file keeps.

At 0.32.0.1.3.0 the shared ``NF.router`` keeps its ``router_topk`` kernel path
off for every caller (a compile issue on Trn3), so it always runs the PyTorch
path. This file keeps two parts of the shared router:

* the ``router_topk`` NKI kernel call with ``router_pre_norm=True`` and
  ``norm_topk_prob=True``, admitted on Trn2 only. The kernel needs one dtype
  for the hidden states and the router weight. Both are BF16 here, and the
  kernel accumulates their products in FP32 (the products of two BF16 values
  are exact in FP32), then computes the softmax, the top-k and the
  renormalization in FP32. The kernel loads the weight with a row-major DMA,
  so the weight is made contiguous first. The launch grid and the token
  sharding follow the process LNC degree, as in the shared router.
* a PyTorch path with the same math, used when the kernel cannot run (CPU
  mode, other platforms, or shapes outside the kernel limits).
"""

import nki
import torch
import torch.nn.functional as F
from libtorch_neuronx_lite.compile.platform import get_platform_target
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.router_topk.router_topk import router_topk
from nkilib.core.utils.common_types import RouterActFnType
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

router_topk_jit = nki.jit(router_topk)

# The router kernel has an open compile issue on Trn3. Admit it on Trn2 only.
# Every platform target of that family starts with this prefix.
_ROUTER_KERNEL_PLATFORM_PREFIX = "trn2"

# Kernel limits of router_topk (see _can_use_kernel in the shared router).
_KERNEL_MAX_TOP_K = 8
_KERNEL_MAX_EXPERTS = 512
_KERNEL_PARTITION = 128
_KERNEL_MAX_TOKENS = 2048


# Fold the platform check to a constant. get_platform_target() can call the NRT
# through a ScriptClass, and Dynamo cannot trace that call.
@torch._dynamo.assume_constant_result
def _is_router_kernel_platform() -> bool:
    try:
        target = get_platform_target()
    except Exception:
        # No platform is detectable. Keep the PyTorch path.
        return False
    return target.startswith(_ROUTER_KERNEL_PLATFORM_PREFIX)


def can_use_router_kernel(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> bool:
    """Return True if the ``router_topk`` NKI kernel can route these inputs.

    Args:
        hidden_states: ``[T, H]`` hidden states.
        router_weights: ``[H, E]`` router weight.
        top_k: Number of experts per token.

    Returns:
        True when the kernel can run on this device and platform and the shapes
        are inside the kernel limits: ``top_k <= 8``, ``E <= 512``,
        ``H % 128 == 0``, and ``T <= 128`` or (``T <= 2048`` and
        ``T % 128 == 0``).

    Example:
        >>> can_use_router_kernel(torch.zeros(128, 2048), torch.zeros(2048, 128), 8)
        False
    """
    # The launch grid follows the process LNC degree, so the kernel can run at
    # LNC 1.
    if not can_run_kernel(hidden_states, is_lnc1_kernel=True):
        return False
    if not _is_router_kernel_platform():
        return False
    num_tokens, hidden = hidden_states.shape
    num_experts = router_weights.shape[1]
    if (
        top_k > _KERNEL_MAX_TOP_K
        or num_experts > _KERNEL_MAX_EXPERTS
        or hidden % _KERNEL_PARTITION != 0
    ):
        return False
    if num_tokens > _KERNEL_PARTITION and (
        num_tokens > _KERNEL_MAX_TOKENS or num_tokens % _KERNEL_PARTITION != 0
    ):
        return False
    return True


def softmax_topk_renorm_router(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> Tensor:
    """Route each token: Linear -> softmax over all experts -> top-k -> renorm.

    Args:
        hidden_states: ``[T, H]`` hidden states (BF16).
        router_weights: ``[H, E]`` router weight (BF16), for example the
            transpose of the HF ``[E, H]`` gate weight.
        top_k: Number of experts per token.

    Returns:
        ``[T, E]`` FP32 expert affinities. Each row holds the ``top_k``
        renormalized routing weights at their expert columns and zeros
        elsewhere.

    Example:
        >>> h = torch.randn(4, 256, dtype=torch.bfloat16)
        >>> w = torch.randn(256, 8, dtype=torch.bfloat16)
        >>> affinities = softmax_topk_renorm_router(h, w, 2)
        >>> affinities.shape, bool(affinities.sum(dim=-1).allclose(torch.ones(4)))
        (torch.Size([4, 8]), True)
    """
    if hidden_states.dim() != 2 or router_weights.dim() != 2:
        raise ValueError(
            f"Expected [T, H] hidden states and an [H, E] router weight, got "
            f"{tuple(hidden_states.shape)} and {tuple(router_weights.shape)}."
        )
    if hidden_states.shape[1] != router_weights.shape[0]:
        raise ValueError(
            f"The hidden size of the hidden states ({hidden_states.shape[1]}) is "
            f"not the hidden size of the router weight ({router_weights.shape[0]})."
        )
    if not 0 < top_k <= router_weights.shape[1]:
        raise ValueError(
            f"top_k ({top_k}) must be between 1 and the expert count "
            f"({router_weights.shape[1]})."
        )
    if can_use_router_kernel(hidden_states, router_weights, top_k):
        return _nki_router(hidden_states, router_weights, top_k)
    return _torch_router(hidden_states, router_weights, top_k)


def _torch_router(hidden_states: Tensor, router_weights: Tensor, top_k: int) -> Tensor:
    """PyTorch path: FP32 Linear -> softmax -> top-k -> L1 renorm -> scatter."""
    num_tokens = hidden_states.shape[0]
    num_experts = router_weights.shape[1]
    router_logits = F.linear(
        hidden_states.to(torch.float32), router_weights.T.to(torch.float32)
    )  # [T, E]
    router_probs = F.softmax(router_logits, dim=-1)
    top_probs, top_indices = torch.topk(router_probs, top_k, dim=-1)
    top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
    affinities = torch.zeros(
        num_tokens, num_experts, dtype=torch.float32, device=hidden_states.device
    )
    affinities.scatter_(1, top_indices, top_probs)
    return affinities


def _nki_router(hidden_states: Tensor, router_weights: Tensor, top_k: int) -> Tensor:
    """``router_topk`` kernel with ``router_pre_norm=True`` and renormalization."""
    num_tokens = hidden_states.shape[0]
    num_experts = router_weights.shape[1]
    device = hidden_states.device

    # The kernel needs one dtype for x and w. Keep a common input dtype.
    # Otherwise cast both to FP32.
    if hidden_states.dtype != router_weights.dtype:
        hidden_states = hidden_states.to(torch.float32)
        router_weights = router_weights.to(torch.float32)
    # The kernel loads w with a row-major DMA. A transposed view is not row-major.
    router_weights = router_weights.contiguous()

    lnc = get_logical_nc_config()
    # Shard the tokens over the cores of the logical core at a high token
    # count. The kernel asserts more than 1 core for this sharding, so LNC 1
    # keeps it off.
    shard_on_tokens = num_tokens >= _KERNEL_PARTITION and lnc > 1

    router_logits = torch.zeros(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    expert_affinities = torch.zeros(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    expert_index = torch.zeros(num_tokens, top_k, dtype=torch.int32, device=device)

    router_topk_nki = wrap_nki(router_topk_jit)
    router_logits, expert_index, expert_affinities = router_topk_nki[lnc](
        x=hidden_states,
        w=router_weights,
        w_bias=None,
        router_logits=router_logits,
        expert_affinities=expert_affinities,
        expert_index=expert_index,
        act_fn=RouterActFnType.SOFTMAX,
        k=top_k,
        x_hbm_layout=1,  # [T, H]
        x_sb_layout=0,
        router_pre_norm=True,
        norm_topk_prob=True,
        use_indirect_dma_scatter=True,
        use_column_tiling=False,
        shard_on_tokens=shard_on_tokens,
        skip_store_router_logits=True,
        skip_store_expert_index=True,
        use_PE_broadcast_w_bias=False,
    )
    return expert_affinities
