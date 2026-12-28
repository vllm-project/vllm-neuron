# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sigmoid router with a selection bias, on the nkilib ``deepseek_v3_router``.

The router adds the bias to the sigmoid scores to select the top-k experts.
It weights the selected experts with the scores that have no bias, normalizes
the weights over the selected experts, and multiplies them by a scale.
``NF.router`` adds the bias before the activation, so it cannot express this
routing.

The kernel is the installed nkilib ``deepseek_v3_router``. The kernel cannot
take ``n_group`` 1, because ``_select_top_groups`` runs ``max8`` on the
[T, n_group] group scores, and ``max8`` needs a minimum of 8 columns. For a
request with no group limit, the wrapper gives the kernel 8 groups and keeps
all 8 groups. This gives the same result (see ``_kernel_groups``).
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.deepseek_v32.deepseek_v3_router import (
    MAX8_WIDTH,
    P_MAX,
    RouterOutputs,
    deepseek_v3_router,
    deepseek_v3_router_torch_ref,
)
from torch import Tensor

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# Largest expert count of the kernel (see ``get_deepseek_v3_router_shape``).
MAX_EXPERTS = 512


def selection_bias_router(
    hidden_states: Tensor,
    router_weight: Tensor,
    selection_bias: Tensor,
    top_k: int,
    scaling_factor: float,
    n_group: int = 1,
    topk_group: int = 1,
) -> tuple[Tensor, Tensor]:
    """Route the tokens with sigmoid scores and a selection bias.

    The kernel takes a maximum of 128 tokens in each call. This function
    divides a larger batch into blocks of 128 tokens. The matmul and all the
    routing math run in fp32.

    Args:
        hidden_states: [T, H] input.
        router_weight: [E, H] fp32 router weight.
        selection_bias: [E] or [1, E] fp32 bias. It changes the selection
            only.
        top_k: Experts for each token. The maximum is 8.
        scaling_factor: Scale of the normalized weights.
        n_group: Expert groups for group-limited routing. 1 gives no limit.
        topk_group: Groups that each token keeps.

    Returns:
        A tuple of the dense affinities [T, E] in fp32 (the scaled weights of
        the selected experts, and zero for the other experts) and the expert
        indices [T, top_k].

    Example:
        >>> affinities, expert_idx = selection_bias_router(
        ...     x, router_weight, router_bias, top_k=8, scaling_factor=3.0
        ... )
    """
    bias = selection_bias.reshape(1, -1).float()
    kernel_groups = _kernel_groups(router_weight.shape[0], n_group, topk_group)
    if not _can_use_kernel(
        hidden_states, router_weight, bias, top_k, n_group, topk_group
    ):
        out = deepseek_v3_router_torch_ref(
            hidden_states,
            router_weight,
            bias,
            n_group,
            topk_group,
            top_k,
            scaling_factor,
            outputs=RouterOutputs.DENSE_AND_TOPK,
        )
        return out["output_0"], out["output_2"]

    # Give the kernel an fp32 input. The kernel matmul needs fp32 operands,
    # and the conversion from bf16 is exact.
    x = hidden_states.float()
    kernel_n_group, kernel_topk_group = kernel_groups
    kernel = wrap_nki(deepseek_v3_router)[_kernel_grid()]
    dense_parts, idx_parts = [], []
    for start in range(0, x.shape[0], P_MAX):
        dense, _, idx = kernel(
            normed=x[start : start + P_MAX].contiguous(),
            router_weight=router_weight,
            e_score_correction_bias=bias,
            n_group=kernel_n_group,
            topk_group=kernel_topk_group,
            top_k=top_k,
            routed_scaling_factor=float(scaling_factor),
            outputs=RouterOutputs.DENSE_AND_TOPK,
        )
        dense_parts.append(dense)
        idx_parts.append(idx)
    if len(dense_parts) == 1:
        return dense_parts[0], idx_parts[0]
    return torch.cat(dense_parts, dim=0), torch.cat(idx_parts, dim=0)


def _kernel_grid() -> int:
    """Return the launch grid of the kernel: the LNC degree of the process.

    neuronx-cc rejects a kernel grid that is different from its LNC degree
    (``NCC_EVRF066``). The kernel has no program sharding, so each logical
    core computes all the tokens and stores the same values. CPU mode uses
    grid 1.

    Example:
        >>> _kernel_grid()
        2
    """
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


def _kernel_groups(
    num_experts: int, n_group: int, topk_group: int
) -> tuple[int, int] | None:
    """Return the group arguments for the kernel, or None if none apply.

    The kernel needs exactly ``MAX8_WIDTH`` groups. ``max8`` on the group
    scores needs a minimum of 8 columns, and the shape check permits a
    maximum of 8 groups.

    A request with ``topk_group == n_group`` keeps every group, so it has no
    group limit. Give the kernel 8 groups and keep all 8 groups for this
    request. ``max8`` then returns the 8 group scores, and ``nc_find_index8``
    returns 8 different group indices. Each expert gets a keep count of 1 and
    a penalty of zero, so the expert selection does not change.

    Example:
        >>> _kernel_groups(288, 1, 1)
        (8, 8)
        >>> _kernel_groups(256, 8, 4)
        (8, 4)
        >>> _kernel_groups(256, 4, 2) is None
        True
    """
    if not 0 < topk_group <= n_group:
        return None
    if topk_group == n_group and num_experts % MAX8_WIDTH == 0:
        return MAX8_WIDTH, MAX8_WIDTH
    if n_group == MAX8_WIDTH and num_experts % n_group == 0:
        return n_group, topk_group
    return None


def _can_use_kernel(
    hidden_states: Tensor,
    router_weight: Tensor,
    selection_bias: Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
) -> bool:
    """Return True if the ``deepseek_v3_router`` kernel supports the inputs.

    The token count has no limit here, because ``selection_bias_router``
    divides the batch into blocks of 128 tokens.

    Example:
        >>> _can_use_kernel(x, router_weight, bias, 8, 1, 1)
        True
    """
    if not can_run_kernel(hidden_states):
        return False
    if hidden_states.ndim != 2 or router_weight.ndim != 2:
        return False
    num_experts, hidden = router_weight.shape
    if hidden_states.shape[1] != hidden or hidden % P_MAX:
        return False
    if router_weight.dtype != torch.float32:
        return False
    if num_experts > MAX_EXPERTS or selection_bias.shape[-1] != num_experts:
        return False
    if not 0 < top_k <= MAX8_WIDTH:
        return False
    if _kernel_groups(num_experts, n_group, topk_group) is None:
        return False
    return hidden_states.shape[0] > 0
