# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Router of GraniteMoe, adapted from ``vllm_neuron/functional/moe/router.py``.

GraniteMoe routes with a linear layer, a top-k over the logits and a softmax
over the top-k values: the ``PRENORM_LINEAR_TOPK_ACT_SCATTER`` order of the
shared router, without a norm and without a bias. The decode expert kernel
(``NF.moe_tkg``) needs the indices of the selected experts as well as the dense
affinities. ``NF.router`` returns the affinities only, and at vLLM Neuron
0.32.0.1.3.0 its kernel gate (``_can_use_kernel``) returns False for every
input. This file therefore keeps two functions of the shared router:

- ``_nki_router_topk``: ``_nki_router_impl`` with the expert-index store of the
  ``router_topk`` kernel turned on, so that the kernel writes the top-k
  indices and no second top-k is needed.
- ``_torch_router_topk``: ``_torch_router_impl_prenorm_linear_topk_act_scatter``,
  which also returns the top-k indices.

``can_use_router_kernel`` keeps the kernel constraints of ``_can_use_kernel``
without the early return, and refuses Trn3, where the shared router has the
kernel off because of a compile issue.

Both paths compute the router logits, the top-k and the softmax in FP32.
"""

import nki
import torch
import torch.nn.functional as F
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.router_topk.router_topk import router_topk
from nkilib.core.utils.common_types import RouterActFnType
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

_router_topk_jit = nki.jit(router_topk)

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
        >>> can_use_router_kernel(torch.zeros(128, 1024), torch.zeros(1024, 32), 8)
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


def _nki_router_topk(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> tuple[Tensor, Tensor]:
    """Run the ``router_topk`` kernel and keep the expert indices.

    The kernel arguments are the defaults of ``_nki_router_impl`` for a
    ``[T, H]`` input, softmax after the top-k and no bias. The kernel shards
    the tokens across the two cores of an LNC 2 core when ``T >= 128``.

    Args:
        hidden_states: FP32 router input ``[T, H]``.
        router_weights: FP32 router weight ``[H, E]``.
        top_k: Number of experts for each token.

    Returns:
        ``(expert_affinities [T, E] FP32, expert_index [T, top_k] int32)``.
    """
    T = hidden_states.shape[0]
    E = router_weights.shape[1]
    device = hidden_states.device
    lnc = get_logical_nc_config()

    router_logits = torch.zeros(T, E, dtype=torch.float32, device=device)
    expert_affinities = torch.zeros(T, E, dtype=torch.float32, device=device)
    expert_index = torch.zeros(T, top_k, dtype=torch.int32, device=device)

    kernel = wrap_nki(_router_topk_jit)
    _, expert_index, expert_affinities = kernel[lnc](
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
        router_pre_norm=False,  # top-k, then softmax
        norm_topk_prob=False,
        use_indirect_dma_scatter=True,
        use_column_tiling=False,
        # The kernel asserts more than 1 core for token sharding.
        shard_on_tokens=T >= 128 and lnc > 1,
        skip_store_router_logits=True,
        skip_store_expert_index=False,
        use_PE_broadcast_w_bias=False,
    )
    return expert_affinities, expert_index


def _torch_router_topk(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> tuple[Tensor, Tensor]:
    """PyTorch path: Linear -> top-k -> softmax -> scatter, in FP32.

    Returns:
        ``(expert_affinities [T, E] FP32, expert_index [T, top_k] int32)``.
    """
    T = hidden_states.shape[0]
    E = router_weights.shape[1]
    router_logits = F.linear(hidden_states, router_weights.T)  # [T, E]
    top_values, top_index = torch.topk(router_logits, top_k, dim=-1)
    top_probs = torch.softmax(top_values, dim=-1)
    expert_affinities = torch.zeros(
        T, E, dtype=torch.float32, device=hidden_states.device
    )
    expert_affinities.scatter_(1, top_index, top_probs)
    return expert_affinities, top_index.to(torch.int32)


def topk_softmax_router(
    hidden_states: Tensor, router_weights: Tensor, top_k: int
) -> tuple[Tensor, Tensor]:
    """Return the expert affinities and the expert indices of GraniteMoe.

    The math is Linear -> top-k on the logits -> softmax over the top-k values
    -> scatter, in FP32. The other experts get zero. The kernel needs the same
    dtype for the input and the weight, so both are cast to FP32.

    Args:
        hidden_states: Normalized hidden states ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.

    Returns:
        ``(expert_affinities, expert_index)``: ``[T, E]`` FP32 affinities with
        ``top_k`` nonzero values in each row that add up to 1, and the
        ``[T, top_k]`` int32 indices of those experts.

    Example:
        >>> h = torch.randn(4, 128)
        >>> w = torch.randn(128, 16)
        >>> a, idx = topk_softmax_router(h, w, top_k=2)
        >>> a.shape, idx.shape, int((a[0] != 0).sum())
        (torch.Size([4, 16]), torch.Size([4, 2]), 2)
    """
    hidden_states = hidden_states.to(torch.float32).contiguous()
    router_weights = router_weights.to(torch.float32).contiguous()
    if can_use_router_kernel(hidden_states, router_weights, top_k):
        return _nki_router_topk(hidden_states, router_weights, top_k)
    return _torch_router_topk(hidden_states, router_weights, top_k)
