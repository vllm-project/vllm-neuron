# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo-V2 MLP and MoE blocks for the Neuron native backend.

Layer 0 uses a dense SwiGLU MLP. The other layers use a MoE block with 256
routed experts, top-8 routing, and no shared expert.

The MoE block uses expert parallelism over the tensor-parallel group. Each
rank holds ``n_routed_experts / tp_size`` full experts and computes them for
all tokens. Every rank computes the same router result. Each rank multiplies
its expert outputs by the routing weights of its experts. An all-reduce then
adds the partial outputs of all ranks.

The blocks use these NF APIs:

- Dense MLP: ``NF.mlp`` (mlp kernel).
- MoE prefill: ``NF.build_blockwise_mapping`` and ``NF.moe_cte``
  (shard_on_block kernel).
- MoE decode: ``NF.moe_tkg`` (all-expert kernel). If that kernel is not
  eligible, decode uses the ``NF.moe_cte`` path, because ``NF.moe_tkg`` has no
  torch fallback.

The router stays in torch and computes in fp32, as the ``MiMoV2MoEGate`` of
the checkpoint's ``modeling_mimo_v2.py`` does: ``NF.router`` has no bias that changes the selection only, and
MiMo-V2 needs this bias.
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.moe_tkg import _can_use_kernel as _can_use_moe_tkg

from .config import MiMoV2Config

# Tokens in one block of the blockwise MoE kernel.
MOE_BLOCK_SIZE = 256


class _UnshardedExpertGroup:
    """The ``moe_group`` argument of ``NF.build_blockwise_mapping``.

    Each rank computes its own full experts, so the mapping uses
    ``tp_degree=1``. The mapping then reads the rank tensor of the group, but
    it does not use the value and it calls no collective. Dynamo cannot trace
    the construction of a ``types.SimpleNamespace``, and a graph break then
    splits the prefill graph. So the module makes one object at import time.
    """

    rank_in_group_tensor = None


_UNSHARDED_EXPERT_GROUP = _UnshardedExpertGroup()


def route_tokens(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the dense routing weights and the selected expert ids.

    This is the ``MiMoV2MoEGate`` of the checkpoint's remote code with one
    expert group:
    the logits are ``hidden_states @ gate_weight.T`` in fp32, the router
    selects the top-k experts by ``sigmoid(logits) + correction_bias``, and
    the weights come from the sigmoid scores without the bias.

    Returns:
        ``([T, E]`` fp32 dense weights, ``[T, top_k]`` int64 expert ids``)``.

    Example:
        >>> w, idx = route_tokens(x, gate_w, bias, 8, True, 1.0)
        >>> idx.shape
        torch.Size([2, 8])
    """
    logits = F.linear(hidden_states.float(), gate_weight.float())
    scores = logits.sigmoid()
    choice = scores + correction_bias.float()
    idx = torch.topk(choice, k=top_k, dim=-1).indices
    weights = scores.gather(1, idx)
    if norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return torch.zeros_like(scores).scatter(1, idx, weights), idx


def _padding_mask(positions: torch.Tensor | None, t: int) -> torch.Tensor | None:
    # True marks a real token. The bucket pads the tokens after the last
    # real position.
    if positions is None:
        return None
    last = torch.argmax(positions)
    return torch.arange(t, device=positions.device) <= last


class MiMoV2MLP(nn.Module):
    """Dense SwiGLU MLP with the intermediate dimension sharded over TP.

    The weights use the ``NF.mlp`` layout: ``gate`` and ``up`` are
    ``[H, I_r]``, and ``down`` is ``[I_r, H]``.

    Example:
        >>> mlp = MiMoV2MLP(cfg, tp_size=64)
    """

    def __init__(
        self,
        config: MiMoV2Config,
        tp_size: int = 1,
        tp_group=None,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.inter_per_rank = config.intermediate_size // tp_size
        h, dt = config.hidden_size, config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(h, self.inter_per_rank, dtype=dt), requires_grad=False
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(h, self.inter_per_rank, dtype=dt), requires_grad=False
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.inter_per_rank, h, dtype=dt), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        rank: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        """Compute the MLP and add the partial results of all ranks.

        Example:
            >>> mlp(x).shape == x.shape
            True
        """
        out = NF.mlp(
            x, self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight
        )
        if self.tp_group is not None and self.tp_size > 1:
            out = self.tp_group.all_reduce(out)
        return out


class MiMoV2MoE(nn.Module):
    """Sigmoid-routed MoE block with the experts sharded over the TP group.

    The expert weights use the NF layout: ``gate_up_proj`` is
    ``[E_L, H, 2, I]`` with the gate first, and ``down_proj`` is
    ``[E_L, I, H]``. The router weight has the model dtype, as in the
    remote code of the checkpoint, and the correction bias is fp32.

    Example:
        >>> moe = MiMoV2MoE(cfg, tp_size=64)
        >>> moe.experts_per_rank
        4
    """

    def __init__(
        self,
        config: MiMoV2Config,
        tp_size: int = 1,
        tp_group=None,
        layer_idx: int = 1,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.dtype = config.torch_dtype
        self.n_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.experts_per_rank = self.n_experts // tp_size
        self.hidden_size = config.hidden_size
        self.inter = config.moe_intermediate_size
        h, i, e = self.hidden_size, self.inter, self.experts_per_rank
        self.gate_weight = nn.Parameter(
            torch.empty(self.n_experts, h, dtype=self.dtype), requires_grad=False
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(self.n_experts, dtype=torch.float32), requires_grad=False
        )
        self.gate_up_proj = nn.Parameter(
            torch.empty(e, h, 2, i, dtype=self.dtype), requires_grad=False
        )
        self.down_proj = nn.Parameter(
            torch.empty(e, i, h, dtype=self.dtype), requires_grad=False
        )

    def expert_range(self, rank: int) -> tuple[int, int]:
        """Return the global expert ids ``[start, end)`` of one rank.

        Example:
            >>> moe.expert_range(2)
            (8, 12)
        """
        return rank * self.experts_per_rank, (rank + 1) * self.experts_per_rank

    def _rank_tensor(self, x: torch.Tensor, rank: torch.Tensor | None):
        if rank is None:
            if self.tp_size > 1:
                raise ValueError(
                    "The MoE block needs the rank tensor when tp_size > 1. "
                    "Pass the rank tensor to the model forward."
                )
            return torch.zeros((), dtype=torch.int32, device=x.device)
        return rank.to(device=x.device, dtype=torch.int32).reshape(())

    def _experts_blockwise(self, x, affinities, rank, positions):
        # affinities: [T, E] fp32 global routing weights.
        e_l = self.experts_per_rank
        local = torch.arange(e_l, device=x.device, dtype=torch.int32) + rank * e_l
        local_aff = NF.get_local_expert_affinities(affinities, local).to(x.dtype)
        masked, token_position_to_id, block_to_expert, conditions = (
            NF.build_blockwise_mapping(
                expert_affinities=local_aff,
                num_local_experts=e_l,
                num_experts_per_token=self.top_k,
                block_size=MOE_BLOCK_SIZE,
                moe_group=_UNSHARDED_EXPERT_GROUP,
                tp_degree=1,
                padding_mask=_padding_mask(positions, x.shape[0]),
            )
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=x,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.gate_up_proj,
            down_proj_weight=self.down_proj,
            activation_function=ActFnType.SiLU,
            block_size=MOE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _experts_all_expert(self, x, affinities, idx, rank):
        # The kernel computes all local experts for all tokens. It slices the
        # global affinities to the experts of rank_id. A zero affinity gives
        # no output, so the kernel needs no mask of the unselected experts.
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.gate_up_proj,
            expert_down_weights=self.down_proj,
            expert_affinities=affinities.to(x.dtype),
            expert_index=idx.to(torch.int32),
            is_all_expert=True,
            rank_id=rank.reshape(1, 1),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
        )

    def forward(
        self,
        x: torch.Tensor,
        rank: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        """Route the tokens, compute the local experts, and reduce over TP.

        ``rank`` is the TP rank as a tensor. The selection of the local
        experts uses this tensor, so that all ranks trace one graph.
        ``positions`` gives the padding mask of a prefill bucket.

        Example:
            >>> moe(x, rank=torch.tensor(0)).shape == x.shape
            True
        """
        affinities, idx = route_tokens(
            x,
            self.gate_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )
        rank_t = self._rank_tensor(x, rank)
        if not is_prefill and _can_use_moe_tkg(x, self.down_proj):
            out = self._experts_all_expert(x, affinities, idx, rank_t)
        else:
            # The padding mask applies to a prefill bucket only. In a decode
            # step each row is one sequence, and the rows can have the same
            # position. The mask would then remove all rows after the first.
            mask_positions = positions if is_prefill else None
            out = self._experts_blockwise(x, affinities, rank_t, mask_positions)
        if self.tp_group is not None and self.tp_size > 1:
            out = self.tp_group.all_reduce(out)
        return out
