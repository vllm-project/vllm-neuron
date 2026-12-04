# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sigmoid ``noaux_tc`` router with a selection-only correction bias.

:func:`router_noaux_tc` runs the NKI kernel in ``kernels/noaux_tc_router.py``
on a Neuron device. It uses a torch implementation of the same operation on
CPU, or when the kernel cannot take the shape. ``vllm_neuron.functional.router``
adds its bias to the logits, so it cannot give this selection.
"""

import torch
from torch import Tensor

from vllm_neuron import envs
from vllm_neuron.utils.neuron_utils import can_run_kernel

_P_MAX = 128
_E_MIN = 8
_E_MAX = 512
_TOPK_MAX = 8
_W_SBUF_BYTES_MAX = 96 * 1024
_RENORM_EPS = 1e-20

__all__ = ["can_use_noaux_tc_kernel", "router_noaux_tc"]


def router_noaux_tc(
    hidden_states: Tensor,
    router_weight_t: Tensor,
    correction_bias: Tensor,
    top_k: int,
    routed_scaling_factor: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Select the top-k experts with sigmoid scores and a selection-only bias.

    The function computes ``scores = sigmoid(hidden_states @ router_weight_t)``
    in fp32. It selects the ``top_k`` experts with the largest
    ``scores + correction_bias``. The weight of a selected expert is its score
    divided by the sum of the selected scores, multiplied by
    ``routed_scaling_factor``. The bias does not change the weights.

    Args:
        hidden_states: ``[T, H]`` router input. The function casts it to fp32.
        router_weight_t: fp32 ``[H, E]`` router weight. This is the transpose of
            the checkpoint layout. Transpose it once at load time.
        correction_bias: fp32 ``[E]`` selection-only bias.
        top_k: Number of experts for each token.
        routed_scaling_factor: Multiplier of the normalized weights.

    Returns:
        A tuple ``(affinities, expert_index)``:
            - affinities: fp32 ``[T, E]``. The weight of each selected expert,
              and zero for the other experts.
            - expert_index: int32 ``[T, top_k]``. The selected expert ids.

    Example:
        >>> x = torch.randn(4, 128)
        >>> w = torch.randn(128, 16)
        >>> aff, idx = router_noaux_tc(x, w, torch.zeros(16), top_k=2)
        >>> aff.shape, idx.shape
        (torch.Size([4, 16]), torch.Size([4, 2]))
    """
    if can_use_noaux_tc_kernel(hidden_states, router_weight_t, correction_bias, top_k):
        return _router_noaux_tc_nki(
            hidden_states,
            router_weight_t,
            correction_bias,
            top_k,
            routed_scaling_factor,
        )
    return router_noaux_tc_torch(
        hidden_states, router_weight_t, correction_bias, top_k, routed_scaling_factor
    )


def can_use_noaux_tc_kernel(
    hidden_states: Tensor,
    router_weight_t: Tensor,
    correction_bias: Tensor,
    top_k: int,
) -> bool:
    """Return True when the ``noaux_tc_router`` NKI kernel can take the shape.

    The kernel needs ``H % 128 == 0``, ``8 <= E <= 512``, ``1 <= top_k <= 8``,
    a ``[E]`` bias, and a router weight that fits in SBUF
    (``H / 128 * E * 4 <= 96 KiB``).

    Example:
        >>> can_use_noaux_tc_kernel(
        ...     torch.zeros(4, 4096), torch.zeros(4096, 256), torch.zeros(256), 8
        ... )  # False on CPU
        False
    """
    if not can_run_kernel(hidden_states):
        return False
    if hidden_states.ndim != 2 or router_weight_t.ndim != 2:
        return False
    hidden, num_experts = router_weight_t.shape
    if hidden_states.shape[1] != hidden or hidden % _P_MAX != 0:
        return False
    if not (_E_MIN <= num_experts <= _E_MAX) or not (1 <= top_k <= _TOPK_MAX):
        return False
    if tuple(correction_bias.shape) != (num_experts,):
        return False
    return (hidden // _P_MAX) * num_experts * 4 <= _W_SBUF_BYTES_MAX


def _router_noaux_tc_nki(
    hidden_states: Tensor,
    router_weight_t: Tensor,
    correction_bias: Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[Tensor, Tensor]:
    """Run the ``noaux_tc_router`` NKI kernel.

    The kernel takes an ``[H, T]`` input, so this function transposes the
    input in the graph.
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .kernels.noaux_tc_router import noaux_tc_router

    # The grid must match the runtime LNC degree, else output shards stay unwritten.
    grid = 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()
    affinities, expert_index = wrap_nki(noaux_tc_router)[grid](
        x_t=hidden_states.float().t().contiguous(),
        router_w=router_weight_t.float(),
        correction_bias=correction_bias.float().reshape(1, -1),
        top_k=top_k,
        routed_scaling_factor=float(routed_scaling_factor),
    )
    return affinities, expert_index


def router_noaux_tc_torch(
    hidden_states: Tensor,
    router_weight_t: Tensor,
    correction_bias: Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[Tensor, Tensor]:
    """Torch implementation of :func:`router_noaux_tc`.

    Example:
        >>> aff, idx = router_noaux_tc_torch(
        ...     torch.randn(4, 128), torch.randn(128, 16), torch.zeros(16), 2, 1.0
        ... )
    """
    logits = hidden_states.float() @ router_weight_t.float()
    scores = logits.sigmoid()
    choice = scores + correction_bias.float().unsqueeze(0)
    _, index = torch.topk(choice, k=top_k, dim=-1, sorted=True)
    weights = scores.gather(1, index)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _RENORM_EPS)
    weights = weights * routed_scaling_factor
    affinities = torch.zeros_like(scores).scatter(1, index, weights)
    return affinities, index.to(torch.int32)
