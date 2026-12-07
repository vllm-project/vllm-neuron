# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OLMoE prefill router, adapted from ``vllm_neuron/functional/moe/router.py``.

OLMoE routes with a softmax over all experts, then takes the top-k
probabilities and does not renormalize them (``norm_topk_prob=False``). The
shared ``NF.router`` has no computation order for this case, and at vLLM
Neuron 0.32.0.1.3.0 its NKI path is turned off for every order. This file keeps
the parts of the shared router that OLMoE needs:

* the ``router_topk`` NKI kernel call with ``router_pre_norm=True`` and
  ``norm_topk_prob=False``, followed by a scatter of the top-k values, and
* a PyTorch path with the same math, used when the kernel cannot run (CPU
  mode, Trn3, or shapes outside the kernel limits).

The kernel computes the router logits in FP32 when the input and the weight
are FP32. The top-8 choice over 64 experts is sensitive to BF16 rounding of the
logits, so the model keeps the router in FP32.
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

# Kernel limits of router_topk (see _can_use_kernel in the shared router).
_KERNEL_MAX_TOP_K = 8
_KERNEL_MAX_EXPERTS = 512
_KERNEL_PARTITION = 128
_KERNEL_MAX_TOKENS = 2048


# get_platform_target() falls back to a torch ScriptClass that Dynamo cannot
# trace under fullgraph=True. Fold the result to a constant off the graph.
@torch._dynamo.assume_constant_result
def _is_trn3_platform() -> bool:
    return get_platform_target().startswith("trn3")


def can_use_router_kernel(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> bool:
    """Return True if the ``router_topk`` NKI kernel can route these inputs.

    The kernel needs a Neuron device (or the NKI simulator in CPU mode) and
    does not compile on Trn3. It also needs ``top_k <= 8``, at most 512
    experts, a hidden size that divides by 128, and ``T <= 128`` or
    ``T <= 2048`` with ``T % 128 == 0``.

    Args:
        hidden_states: Router input ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.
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


def softmax_topk_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    computation_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the dense expert affinities ``[T, E]`` of the OLMoE router.

    The math is Linear -> softmax over all experts -> top-k -> scatter. The
    selected values are not renormalized, and the other experts get zero.

    Args:
        hidden_states: Normalized hidden states ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.
        computation_dtype: Dtype of the router logits and of the result.

    Returns:
        ``[T, E]`` affinities in ``computation_dtype``. Each row has ``top_k``
        nonzero values.

    Example:
        >>> h = torch.randn(4, 128)
        >>> w = torch.randn(128, 16)
        >>> a = softmax_topk_router(h, w, top_k=2)
        >>> a.shape, int((a[0] != 0).sum())
        (torch.Size([4, 16]), 2)
    """
    if hidden_states.dim() != 2 or router_weights.dim() != 2:
        raise ValueError(
            f"Expected hidden_states [T, H] and router_weights [H, E], got "
            f"{tuple(hidden_states.shape)} and {tuple(router_weights.shape)}."
        )
    if hidden_states.shape[1] != router_weights.shape[0]:
        raise ValueError(
            f"Hidden size mismatch: hidden_states has {hidden_states.shape[1]}, "
            f"router_weights has {router_weights.shape[0]}."
        )
    if not 1 <= top_k <= router_weights.shape[1]:
        raise ValueError(
            f"top_k must be between 1 and {router_weights.shape[1]}, got {top_k}."
        )

    use_kernel = can_use_router_kernel(hidden_states, router_weights, top_k)
    hidden_states = hidden_states.to(computation_dtype)
    if use_kernel:
        return _nki_router(hidden_states, router_weights, top_k, computation_dtype)
    return _torch_router(hidden_states, router_weights, top_k, computation_dtype)


def _torch_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    computation_dtype: torch.dtype,
) -> Tensor:
    """PyTorch path: Linear -> softmax over all experts -> top-k -> scatter."""
    T = hidden_states.shape[0]
    E = router_weights.shape[1]
    router_logits = F.linear(
        hidden_states.to(computation_dtype), router_weights.T.to(computation_dtype)
    )  # [T, E]
    router_probs = F.softmax(router_logits, dim=-1)
    top_probs, top_index = torch.topk(router_probs, top_k, dim=-1)  # [T, top_k]
    expert_affinities = torch.zeros(
        T, E, device=hidden_states.device, dtype=computation_dtype
    )
    expert_affinities.scatter_(1, top_index, top_probs)
    return expert_affinities


def _nki_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    computation_dtype: torch.dtype,
) -> Tensor:
    """``router_topk`` kernel: softmax over all experts, top-k, no renormalization.

    With ``router_pre_norm=True`` and ``norm_topk_prob=False``, the kernel
    stores the softmax of all experts ``[T, E]`` in ``expert_affinities`` and
    the selected expert ids in ``expert_index``. The scatter of the top-k
    values occurs after the kernel.
    """
    T, _ = hidden_states.shape
    E = router_weights.shape[1]
    device = hidden_states.device

    # The kernel asserts more than 1 core for token sharding, so LNC 1 keeps
    # it off.
    lnc = get_logical_nc_config()
    shard_on_tokens = T >= _KERNEL_PARTITION and lnc > 1

    router_logits = torch.zeros(T, E, dtype=computation_dtype, device=device)
    expert_affinities = torch.zeros(T, E, dtype=computation_dtype, device=device)
    expert_index = torch.zeros(T, top_k, dtype=torch.int32, device=device)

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
        norm_topk_prob=False,
        use_indirect_dma_scatter=True,
        use_column_tiling=False,
        shard_on_tokens=shard_on_tokens,
        skip_store_router_logits=True,
        skip_store_expert_index=False,
        use_PE_broadcast_w_bias=False,
    )

    # Keep the softmax values of the top-k experts. Set the other values to zero.
    top_index = expert_index.to(torch.int64)
    top_values = torch.gather(expert_affinities, 1, top_index)
    return torch.zeros_like(expert_affinities).scatter(1, top_index, top_values)
