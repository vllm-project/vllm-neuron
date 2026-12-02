# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2-MoE router, adapted from ``vllm_neuron/functional/moe/router.py`` of vLLM Neuron 0.32.0.1.3.0.

The model routes with the activation-first order of the shared router:
Linear -> activation over all experts -> top-k -> optional L1 renormalization
-> scatter. It uses this order in two places:

* The routed experts: a softmax over all 60 experts, then the top-4 values.
  Qwen1.5-MoE-A2.7B does not renormalize them (``norm_topk_prob=False``).
* The shared expert gate: a sigmoid of a projection to one column, which is
  the same order with one expert and top-1.

At 0.32.0.1.3.0, ``NF.router`` always renormalizes the top-k values in this
order, and its ``router_topk`` kernel path is turned off for every order. This
file keeps the part of the shared router that the model uses, with a
``normalize_topk`` switch:

* the ``router_topk`` NKI kernel call with ``router_pre_norm=True`` and
  ``norm_topk_prob=normalize_topk``, followed by a scatter of the top-k values
  when the kernel does not renormalize, and
* a PyTorch path with the same math, used when the kernel cannot run (CPU
  mode, Trn3, or shapes outside the kernel limits).

The kernel needs at least 8 experts in this order. For the shared expert gate
(one expert, top-1, sigmoid, no renormalization), zero padding of the weight
to 8 experts cannot change the result, so the kernel path pads the weight and
drops the padded columns.
"""

from typing import Optional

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

# The router kernel does not compile on Trn3 yet. Every platform target of
# that family starts with this prefix.
_ROUTER_KERNEL_BLOCKED_PLATFORM_PREFIX = "trn3"

# On the activation-first path, the router kernel needs a minimum of this
# number of experts.
_ROUTER_KERNEL_MIN_EXPERTS = 8

# Kernel limits of router_topk (see _can_use_kernel in the shared router).
_KERNEL_MAX_TOP_K = 8
_KERNEL_MAX_EXPERTS = 512
_KERNEL_PARTITION = 128
_KERNEL_MAX_TOKENS = 2048

_ACTIVATIONS = ("softmax", "sigmoid")


# Fold the platform check to a constant. get_platform_target() can call the NRT
# through a ScriptClass, and Dynamo cannot trace that call.
@torch._dynamo.assume_constant_result
def _is_router_kernel_blocked_platform() -> bool:
    return get_platform_target().startswith(_ROUTER_KERNEL_BLOCKED_PLATFORM_PREFIX)


def can_use_router_kernel(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str,
    normalize_topk: bool,
    computation_dtype: torch.dtype,
) -> bool:
    """Return True if the ``router_topk`` NKI kernel can route these inputs.

    The kernel needs a Neuron device (or the NKI simulator in CPU mode) and
    does not compile on Trn3. It needs the same dtype for the input and the
    weight, ``top_k <= 8``, at most 512 experts, a hidden size that divides by
    128, and ``T <= 128`` or ``T <= 2048`` with ``T % 128 == 0``. Fewer than 8
    experts are allowed only when zero padding is exact (see
    :func:`_can_pad_router_experts`).

    Args:
        hidden_states: Router input ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.
        activation: ``"softmax"`` or ``"sigmoid"``.
        normalize_topk: L1 renormalization of the top-k values.
        computation_dtype: Dtype of the router computation.

    Example:
        >>> can_use_router_kernel(torch.randn(4, 128), torch.randn(128, 16), 2,
        ...                       "softmax", False, torch.float32)
        False
    """
    if not can_run_kernel(hidden_states):
        return False
    if _is_router_kernel_blocked_platform():
        return False
    # The kernel requires the same dtype for x and w.
    if computation_dtype != router_weights.dtype:
        return False
    if activation not in _ACTIVATIONS:
        return False
    T, H = hidden_states.shape
    E = router_weights.shape[1]
    if top_k > _KERNEL_MAX_TOP_K or E > _KERNEL_MAX_EXPERTS:
        return False
    if H % _KERNEL_PARTITION != 0:
        return False
    if T > _KERNEL_PARTITION and (T > _KERNEL_MAX_TOKENS or T % _KERNEL_PARTITION != 0):
        return False
    # The kernel cannot compile with fewer than 8 experts on this path. Pad
    # only when the padding cannot change the result.
    if E < _ROUTER_KERNEL_MIN_EXPERTS and not _can_pad_router_experts(
        activation, top_k, E, normalize_topk
    ):
        return False
    return True


def _can_pad_router_experts(
    activation: str, top_k: int, num_experts: int, normalize_topk: bool
) -> bool:
    """Return True if zero padding of the experts keeps the router result.

    Padding is exact for an elementwise activation (sigmoid) that selects all
    experts without renormalization. A padded expert then cannot change the
    value of a real expert, and the kernel path removes the padded columns.

    Example:
        >>> _can_pad_router_experts("sigmoid", top_k=1, num_experts=1, normalize_topk=False)
        True
        >>> _can_pad_router_experts("softmax", top_k=1, num_experts=1, normalize_topk=False)
        False
    """
    return activation == "sigmoid" and top_k == num_experts and normalize_topk is False


def act_topk_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str = "softmax",
    computation_dtype: torch.dtype = torch.bfloat16,
    normalize_topk: bool = True,
) -> Tensor:
    """Return the dense expert affinities ``[T, E]`` of the activation-first router.

    The math is Linear -> activation over all experts -> top-k -> L1
    renormalization of the top-k values (when ``normalize_topk``) -> scatter.
    The other experts get zero. The linear runs in ``computation_dtype``. The
    activation, the top-k and the renormalization run in FP32, as in the NKI
    kernel, and the result goes to ``computation_dtype`` once, before the
    scatter.

    Args:
        hidden_states: Normalized hidden states ``[T, H]``.
        router_weights: Router weight ``[H, E]``.
        top_k: Number of experts for each token.
        activation: ``"softmax"`` or ``"sigmoid"``.
        computation_dtype: Dtype of the router logits and of the result.
        normalize_topk: L1 renormalization of the top-k values.

    Returns:
        ``[T, E]`` affinities in ``computation_dtype``. Each row has ``top_k``
        nonzero values.

    Example:
        >>> h = torch.randn(4, 128)
        >>> w = torch.randn(128, 16)
        >>> a = act_topk_router(h, w, top_k=2, computation_dtype=torch.float32)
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
    if activation not in _ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}. Use 'softmax' or 'sigmoid'."
        )

    use_kernel = can_use_router_kernel(
        hidden_states,
        router_weights,
        top_k,
        activation,
        normalize_topk,
        computation_dtype,
    )
    hidden_states = hidden_states.to(computation_dtype)
    if use_kernel:
        return _nki_router(
            hidden_states,
            router_weights,
            top_k,
            activation,
            computation_dtype,
            normalize_topk,
        )
    return _torch_router(
        hidden_states,
        router_weights,
        top_k,
        activation,
        computation_dtype,
        normalize_topk,
    )


def _apply_activation(activation: str, x: Tensor) -> Tensor:
    if activation == "softmax":
        return F.softmax(x, dim=-1)
    return torch.sigmoid(x)


def _torch_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str,
    computation_dtype: torch.dtype,
    normalize_topk: bool,
) -> Tensor:
    """PyTorch path: Linear -> activation -> top-k -> optional renorm -> scatter."""
    T = hidden_states.shape[0]
    E = router_weights.shape[1]
    router_logits = F.linear(
        hidden_states.to(computation_dtype), router_weights.T.to(computation_dtype)
    )  # [T, E]
    router_probs = _apply_activation(activation, router_logits.float())  # [T, E]
    top_probs, top_index = torch.topk(router_probs, top_k, dim=-1)  # [T, top_k]
    if normalize_topk:
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
    top_probs = top_probs.to(computation_dtype)
    expert_affinities = torch.zeros(
        T, E, device=hidden_states.device, dtype=computation_dtype
    )
    expert_affinities.scatter_(1, top_index, top_probs)
    return expert_affinities


def _nki_router(
    hidden_states: Tensor,
    router_weights: Tensor,
    top_k: int,
    activation: str,
    computation_dtype: torch.dtype,
    normalize_topk: bool,
    shard_on_tokens: Optional[bool] = None,
) -> Tensor:
    """``router_topk`` kernel with ``router_pre_norm=True``.

    With ``norm_topk_prob=True``, the kernel scatters the renormalized top-k
    values. With ``norm_topk_prob=False``, it stores the activation of every
    expert in ``expert_affinities`` and the selected expert ids in
    ``expert_index``. This function then keeps the top-k values and sets the
    other experts to zero.
    """
    T, _ = hidden_states.shape
    E = router_weights.shape[1]
    device = hidden_states.device

    lnc = get_logical_nc_config()
    if shard_on_tokens is None:
        # Shard the tokens across the cores at a high token count. The kernel
        # shards only when the grid has more than one program.
        shard_on_tokens = T >= _KERNEL_PARTITION and lnc > 1

    # The kernel scatters the top-k affinities only when it renormalizes them.
    scatter_topk = not normalize_topk and top_k < E

    # The kernel needs a minimum of 8 experts. can_use_router_kernel admits a
    # smaller count only when zero padding is exact.
    pad_experts = E < _ROUTER_KERNEL_MIN_EXPERTS
    if pad_experts:
        router_weights = F.pad(router_weights, (0, _ROUTER_KERNEL_MIN_EXPERTS - E))
    kernel_num_experts = router_weights.shape[1]

    router_logits = torch.zeros(
        T, kernel_num_experts, dtype=computation_dtype, device=device
    )
    expert_affinities = torch.zeros(
        T, kernel_num_experts, dtype=computation_dtype, device=device
    )
    expert_index = torch.zeros(T, top_k, dtype=torch.int32, device=device)

    act_fn = (
        RouterActFnType.SOFTMAX if activation == "softmax" else RouterActFnType.SIGMOID
    )
    router_topk_nki = wrap_nki(router_topk_jit)
    router_logits, expert_index, expert_affinities = router_topk_nki[lnc](
        x=hidden_states,
        w=router_weights,
        w_bias=None,
        router_logits=router_logits,
        expert_affinities=expert_affinities,
        expert_index=expert_index,
        act_fn=act_fn,
        k=top_k,
        x_hbm_layout=1,  # [T, H]
        x_sb_layout=0,
        router_pre_norm=True,
        norm_topk_prob=normalize_topk,
        use_indirect_dma_scatter=True,
        use_column_tiling=False,
        shard_on_tokens=shard_on_tokens,
        skip_store_router_logits=True,
        skip_store_expert_index=not scatter_topk,
        use_PE_broadcast_w_bias=False,
    )

    if scatter_topk:
        top_index = expert_index.to(torch.int64)
        expert_affinities = torch.zeros_like(expert_affinities).scatter(
            1, top_index, expert_affinities.gather(1, top_index)
        )
    if pad_experts:
        expert_affinities = expert_affinities[:, :E]
    return expert_affinities
