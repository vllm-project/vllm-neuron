# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.5-Flash dense MLP, shared expert, and routed MoE.

>>> PARALLELISM <<<
- The dense MLP and the shared expert shard the intermediate dimension over
  the `tp_sub` ranks of an EP row. Each EP row holds a copy, so the down
  weight is scaled by 1 / ep_degree at load.
- The routed experts shard over the EP rows (18 local experts at EP 16), and
  the expert intermediate dimension shards over `tp_sub`.
- All partial outputs add up across the world group. The MoE layer adds the
  shared and routed partial outputs first, then does one world reduction.

<-- MODEL-SPECIFIC
- Router: sigmoid scores, selection-only bias, top-8, scale 3.0.
- SwiGLU clamp: silu(gate).clamp(max=L) and up.clamp(-L, L) on some layers.

Kernels: prefill uses NF.moe_cte. Decode uses NF.moe_tkg in all-expert mode.
The torch expert path runs only when can_run_kernel() is false.
"""

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import Step3p5Config
from .layers import ParallelLayout, clamped_swiglu, silu_inverse, step3p5_router
from .weights import (
    expert_down_loader,
    expert_gate_up_loader,
    scaled_row_loader,
    sub_sharded_rows_loader,
)

MOE_BLOCK_SIZE = 256


def can_use_moe_tkg(hidden: torch.Tensor, down_weight: torch.Tensor) -> bool:
    """Return True if the decode experts can run in the moe_tkg NKI kernel.

    The kernel needs a Neuron device (or the NKI simulator) and bf16 weights.

    Example:
        >>> can_use_moe_tkg(torch.zeros(4, 128), torch.zeros(2, 64, 128))
        False
    """
    if not can_run_kernel(hidden):
        return False
    return down_weight.dtype == torch.bfloat16


class Step3p5MLP(nn.Module):
    """SwiGLU MLP. Returns the partial output of this rank (no reduction)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        limit: float,
        layout: ParallelLayout,
        dtype: torch.dtype,
    ):
        super().__init__()
        if intermediate_size % layout.tp_sub:
            raise ValueError(
                f"MLP size {intermediate_size} is not divisible by the TP "
                f"sub-group size {layout.tp_sub}. Change ep_degree."
            )
        self.limit = limit
        shard = intermediate_size // layout.tp_sub
        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden_size, shard, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(torch.empty(hidden_size, shard, dtype=dtype))
        self.down_proj_weight = nn.Parameter(
            torch.empty(shard, hidden_size, dtype=dtype)
        )
        rows = sub_sharded_rows_loader(shard, layout.tp_sub)
        set_weight_loader(self.gate_proj_weight, rows)
        set_weight_loader(self.up_proj_weight, rows)
        set_weight_loader(self.down_proj_weight, scaled_row_loader(shard, layout))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Use torch for all shapes, because NF.mlp has no post-activation
        # clamp. A limit of 0 gives no clamp.
        act = clamped_swiglu(
            hidden @ self.gate_proj_weight, hidden @ self.up_proj_weight, self.limit
        )
        return act @ self.down_proj_weight


class Step3p5DenseBlock(Step3p5MLP):
    """Dense MLP (layers 0-2) with the SP and world collectives."""

    def __init__(self, config: Step3p5Config, layout: ParallelLayout):
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            0.0,
            layout,
            config.torch_dtype,
        )
        self.tp_group = get_tp_group()
        self.layout = layout

    def forward(self, hidden: torch.Tensor, positions, is_decode: bool):
        if is_decode:
            return self.tp_group.all_reduce(super().forward(hidden))
        if self.layout.world > 1:
            hidden = self.tp_group.all_gather(hidden, dim=0)
        out = super().forward(hidden)
        if self.layout.world > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out


class Step3p5MoE(nn.Module):
    """Routed experts plus one shared expert."""

    def __init__(self, config: Step3p5Config, layer_idx: int, layout: ParallelLayout):
        super().__init__()
        self.tp_group = get_tp_group()
        self.layout = layout
        rank = self.tp_group.rank_in_group
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.scaling_factor = config.moe_router_scaling_factor
        if self.num_experts % layout.ep_degree:
            raise ValueError(
                f"{self.num_experts} experts are not divisible by ep_degree "
                f"{layout.ep_degree}. Set ep_degree to a divisor of the expert count."
            )
        if config.moe_intermediate_size % layout.tp_sub:
            raise ValueError(
                f"Expert size {config.moe_intermediate_size} is not divisible by "
                f"the TP sub-group size {layout.tp_sub}. Change ep_degree."
            )
        self.num_local_experts = self.num_experts // layout.ep_degree
        self.shard = config.moe_intermediate_size // layout.tp_sub
        dtype = config.torch_dtype

        # <-- MODEL-SPECIFIC: The kernel clamps the gate before silu.
        limit = config.swiglu_limits[layer_idx]
        self.limit = limit
        self.gate_upper = silu_inverse(limit) if limit > 0 else None
        self.up_upper = limit if limit > 0 else None
        self.up_lower = -limit if limit > 0 else None

        # The router stays in fp32, as need_fp32_gate of the checkpoint sets.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32)
        )
        self.router_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts, self.hidden_size, 2 * self.shard, dtype=dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts, self.shard, self.hidden_size, dtype=dtype
            )
        )
        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_loader(self.num_experts, self.shard, layout, rank),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_loader(self.num_experts, self.shard, layout, rank),
        )
        self.shared = Step3p5MLP(
            config.hidden_size,
            config.share_expert_dim,
            config.swiglu_limits_shared[layer_idx],
            layout,
            dtype,
        )

    def _local_affinities(self, affinities: torch.Tensor) -> torch.Tensor:
        if self.layout.ep_degree == 1:
            return affinities
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        # SPMD: the EP rank comes from a stamped tensor, so all ranks trace one
        # graph.
        ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
        local = (
            torch.arange(
                self.num_local_experts, device=affinities.device, dtype=torch.int32
            )
            + ep_rank * self.num_local_experts
        )
        return NF.get_local_expert_affinities(affinities, local)

    def routed(
        self,
        hidden: torch.Tensor,
        affinities: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run the local experts on hidden [T, H]. Return the partial output."""
        local_aff = self._local_affinities(affinities)
        if padding_mask is not None:
            # Set the pad rows to 0 before the mapping. The mapping makes the
            # expert mask from (affinity != 0) before it applies padding_mask.
            # A NaN pad row then selects all experts and can overflow the
            # block capacity. A multiply keeps NaN, so use torch.where.
            local_aff = torch.where(
                padding_mask[:, None], local_aff, torch.zeros_like(local_aff)
            )
        # The sub ranks of an EP row hold the same experts and tokens, so each
        # rank builds the full mapping (tp_degree=1). The weight shape gives the
        # I shard.
        aff_masked, token_to_id, block_to_expert, conditions = (
            NF.build_blockwise_mapping(
                expert_affinities=local_aff,
                num_local_experts=self.num_local_experts,
                num_experts_per_token=self.top_k,
                block_size=MOE_BLOCK_SIZE,
                moe_group=self.tp_group,
                tp_degree=1,
                padding_mask=padding_mask,
            )
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden,
            expert_affinities_masked=aff_masked,
            gate_up_proj_weight=self.gate_up_proj_weight.reshape(
                self.num_local_experts, self.hidden_size, 2, self.shard
            ),
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=MOE_BLOCK_SIZE,
            token_position_to_id=token_to_id.to(torch.int32),
            block_to_expert=block_to_expert.to(torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            gate_clamp_upper_limit=self.gate_upper,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.up_upper,
            up_clamp_lower_limit=self.up_lower,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _route(self, hidden: torch.Tensor, return_indices: bool = False):
        return step3p5_router(
            hidden,
            self.router_weight,
            self.router_bias,
            self.top_k,
            self.scaling_factor,
            return_indices=return_indices,
        )

    def _ep_rank_id(self, device: torch.device) -> torch.Tensor:
        """Return the EP rank as an int32 [1, 1] runtime tensor (SPMD)."""
        if self.layout.ep_degree <= 1:
            return torch.zeros((1, 1), dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def forward(self, hidden: torch.Tensor, positions, is_decode: bool):
        if is_decode:
            return self.forward_decode(hidden)
        # >>> PARALLELISM: route the SP chunk, then gather tokens and scores <<<
        affinities = self._route(hidden)
        if self.layout.world > 1:
            hidden = self.tp_group.all_gather(hidden, dim=0)
            affinities = self.tp_group.all_gather(affinities, dim=0)
        last_real = torch.argmax(positions)
        token_idx = torch.arange(positions.shape[0], device=positions.device)
        padding_mask = token_idx <= last_real
        out = self.routed(hidden, affinities, padding_mask)
        out = out + self.shared(hidden)
        if self.layout.world > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out

    def routed_tkg(
        self,
        hidden: torch.Tensor,
        affinities: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Run the local experts on hidden [T, H] in the moe_tkg kernel.

        All-expert mode runs each local expert on each token. The global
        affinities [T, E] are 0 for an expert that the router did not select,
        and the kernel takes the local slice at rank_id * E_L. The kernel
        clamps the gate before silu, so it gets silu_inverse(limit).
        Return the partial output.
        """
        return NF.moe_tkg(
            hidden_input=hidden,
            expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                self.num_local_experts, self.hidden_size, 2, self.shard
            ),
            expert_down_weights=self.down_proj_weight,
            # The kernel broadcasts the affinities with a matmul in the
            # hidden dtype, so give them in that dtype.
            expert_affinities=affinities.to(hidden.dtype),
            expert_index=indices,
            is_all_expert=True,
            rank_id=self._ep_rank_id(hidden.device),
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
            gate_clamp_upper_limit=self.gate_upper,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.up_upper,
            up_clamp_lower_limit=self.up_lower,
        )

    def routed_dense(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Run all local experts on hidden [T, H] in torch.

        Only the CPU path without the NKI simulator uses this function.
        Return the partial output. The affinities are 0 for an expert that
        the router did not select, so that expert adds nothing.
        """
        local_aff = self._local_affinities(affinities)
        gate_up = torch.matmul(hidden.unsqueeze(0), self.gate_up_proj_weight)
        act = clamped_swiglu(
            gate_up[..., : self.shard], gate_up[..., self.shard :], self.limit
        )
        expert_out = torch.matmul(act, self.down_proj_weight)
        weights = local_aff.float().transpose(0, 1).unsqueeze(-1)
        return (expert_out.float() * weights).sum(dim=0).to(hidden.dtype)

    def forward_decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """Run the local experts, add the shared expert, then all-reduce.

        The experts run in the moe_tkg kernel. moe_cte is not used here,
        because it needs a full block of 256 rows.
        """
        affinities, indices = self._route(hidden, return_indices=True)
        if can_use_moe_tkg(hidden, self.down_proj_weight):
            out = self.routed_tkg(hidden, affinities, indices)
        else:
            out = self.routed_dense(hidden, affinities)
        out = out + self.shared(hidden)
        return self.tp_group.all_reduce(out)
