# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open Mixture of Experts
=============================

>>> PARALLELISM: EP <<<
- Each rank holds ``n_routed_experts / ep_degree`` full experts (no TP shard of
  the intermediate dim). The EP degree must equal the TP size.
- The router and the shared expert replicate on each rank.
- Prefill: router on the SP slice -> all-gather -> blockwise MoE kernel ->
  reduce-scatter back to the SP slice.
- Decode: router on all tokens -> local experts -> all-reduce.

<-- MODEL-SPECIFIC:
- Sigmoid router in float32. The selection uses ``score + e_score_correction_bias``.
  The weight uses the score without the bias.
- Top-k weights normalize to a sum of 1, then multiply by the scaling factor.
- One shared expert (SiLU gated MLP) adds to the routed output.
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_ep_degree,
    get_neuron_ep_group,
    get_neuron_ep_rank,
    get_neuron_ep_tp_group,
)
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import SolarOpenConfig
from .weight_loaders import (
    expert_down_loader,
    expert_gate_up_loader,
    float32_loader,
    transposed_loader,
)

MOE_BLOCK_SIZE = 256


def route_tokens(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Return dense [T, E] float32 expert weights. Unselected experts get 0.

    This is the HF ``SolarOpenMoE.route_tokens_to_experts`` math with
    ``n_group == 1``.
    """
    logits = F.linear(hidden_states.float(), router_weight.float())
    scores = torch.sigmoid(logits)
    choice = scores + correction_bias.float().unsqueeze(0)
    top_idx = torch.topk(choice, k=top_k, dim=-1, sorted=False).indices
    top_weights = scores.gather(1, top_idx)
    if norm_topk_prob:
        top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-20)
    top_weights = top_weights * routed_scaling_factor
    return torch.zeros_like(scores).scatter(1, top_idx, top_weights)


class SolarOpenMoE(nn.Module):
    """Routed experts with EP, plus a replicated shared expert."""

    def __init__(self, config: SolarOpenConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self._setup_expert_parallel(config)

        dtype = config.torch_dtype
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        shared = config.shared_intermediate_size
        self.hidden_size = hidden
        self.intermediate_size = inter
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor

        # >>> PARALLELISM: Router replicates on each rank (not EP sharded) <<<
        experts = self.total_num_experts
        self.router_weight = nn.Parameter(
            torch.empty(experts, hidden, dtype=torch.float32)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(experts, dtype=torch.float32)
        )
        # >>> PARALLELISM: Local experts only. Layout [E_local, H, 2, I] <<<
        local = self.num_local_experts
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(local, hidden, 2, inter, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(local, inter, hidden, dtype=dtype)
        )
        # >>> PARALLELISM: Shared expert replicates on each rank <<<
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(hidden, shared, dtype=dtype)
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(hidden, shared, dtype=dtype)
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(shared, hidden, dtype=dtype)
        )
        self._setup_weight_loaders()

    def _setup_expert_parallel(self, config: SolarOpenConfig) -> None:
        """>>> PARALLELISM: Read the EP degree and the local expert range. <<<"""
        self.total_num_experts = config.n_routed_experts
        self.ep_degree = get_neuron_ep_degree()
        if self.world_size > 1 and self.ep_degree != self.world_size:
            raise ValueError(
                f"Solar-Open needs an EP degree equal to the TP size "
                f"({self.world_size}). The EP degree is {self.ep_degree}. "
                "Enable expert parallelism (--enable-expert-parallel)."
            )
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"n_routed_experts ({self.total_num_experts}) does not divide by "
                f"the EP degree ({self.ep_degree}). Select a different TP size."
            )
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.ep_rank = get_neuron_ep_rank()
        self.ep_tp_group = (
            get_neuron_ep_tp_group() if self.ep_degree > 1 else self.tp_group
        )
        first = self.ep_rank * self.num_local_experts
        self.local_expert_range = range(first, first + self.num_local_experts)

    def _setup_weight_loaders(self) -> None:
        set_weight_loader(self.router_weight, float32_loader())
        set_weight_loader(self.e_score_correction_bias, float32_loader())
        set_weight_loader(
            self.gate_up_proj_weight, expert_gate_up_loader(self.num_local_experts)
        )
        set_weight_loader(
            self.down_proj_weight, expert_down_loader(self.num_local_experts)
        )
        for param in (
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
        ):
            set_weight_loader(param, transposed_loader())

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, is_decode: bool
    ) -> torch.Tensor:
        """Return routed + shared expert output in the input token layout."""
        if is_decode:
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def _route(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return route_tokens(
            hidden_states,
            self.router_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )

    def _shared_expert(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return NF.mlp(
            hidden_states,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
        )

    def _local_affinities(self, affinities: torch.Tensor) -> torch.Tensor:
        """>>> PARALLELISM: Keep the columns of the local experts. <<<

        The offset comes from the EP group rank tensor, so that all ranks
        trace one graph (SPMD).
        """
        if self.ep_degree <= 1:
            return affinities
        ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
        local_idx = (
            torch.arange(
                self.num_local_experts, device=affinities.device, dtype=torch.int32
            )
            + ep_rank * self.num_local_experts
        )
        return NF.get_local_expert_affinities(affinities, local_idx)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Prefill: blockwise MoE kernel over the full sequence."""
        shared = self._shared_expert(hidden_states)
        affinities = self._route(hidden_states)
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            affinities = self.tp_group.all_gather(affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_idx = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_idx <= last_real_idx

        masked, token_position_to_id, block_to_expert, conditions = (
            NF.build_blockwise_mapping(
                expert_affinities=self._local_affinities(affinities),
                num_local_experts=self.num_local_experts,
                num_experts_per_token=self.top_k,
                block_size=MOE_BLOCK_SIZE,
                moe_group=self.ep_tp_group,
                tp_degree=1,
                padding_mask=padding_mask,
            )
        )
        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=MOE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        # >>> PARALLELISM: Sum the expert partials and return to SP <<<
        if self.world_size > 1:
            routed = self.tp_group.reduce_scatter(routed, dim=0)
        return routed.to(shared.dtype) + shared

    def _dense_local_experts(
        self, hidden_states: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Run all local experts on all tokens. Weight each output by affinity.

        A decode step has few tokens, so this reads each local expert once.
        """
        experts, tokens = self.num_local_experts, hidden_states.shape[0]
        gate_up = self.gate_up_proj_weight.reshape(
            experts, self.hidden_size, 2 * self.intermediate_size
        )
        x = hidden_states.unsqueeze(0).expand(experts, tokens, self.hidden_size)
        gate, up = torch.bmm(x, gate_up).chunk(2, dim=-1)  # [E, T, I] each
        down = torch.bmm(F.silu(gate) * up, self.down_proj_weight)  # [E, T, H]
        weights = affinities.transpose(0, 1).unsqueeze(-1)  # [E, T, 1]
        return (down.float() * weights).sum(dim=0).to(hidden_states.dtype)

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: local experts on all tokens, then an all-reduce."""
        shared = self._shared_expert(hidden_states)
        affinities = self._local_affinities(self._route(hidden_states))
        routed = self._dense_local_experts(hidden_states, affinities)
        if self.world_size > 1:
            routed = self.tp_group.all_reduce(routed)
        return routed + shared
