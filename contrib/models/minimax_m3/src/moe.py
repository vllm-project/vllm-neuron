# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M3 MLP and MoE
======================

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep for another model.
  # <-- MODEL-SPECIFIC: ...    MiniMax-M3-specific. Change for another model.

PARALLELISM SHARDING:
  Dense MLP and shared expert: intermediate dim sharded across TP. The
  clamped SwiGLU MLP kernel of this folder runs the MLP in both phases (see
  ``clamped_swiglu_mlp.py`` and MiniMaxM3MLP).
  Routed experts: expert parallel inside the TP group. Rank r holds the
  experts [r * E_local, (r + 1) * E_local). Each rank computes its local
  experts for all tokens. The TP collective then adds the expert outputs.
  Prefill uses the blockwise NF.moe_cte kernel. Decode uses the all-expert
  NF.moe_tkg kernel. Both kernels apply the clamped SwiGLU of the model.
  The router is replicated. Its fp32 checkpoint weight is held as three exact
  bf16 parts, and the logits and the bias are fp32 (see MiniMaxM3Router).
  The MLP kernel gives an fp32 partial. Each rank adds its routed expert
  output to the shared expert partial in fp32, and the TP collective adds the
  partials of the ranks in fp32 and rounds the sum one time to bf16 (see
  ``layers.tp_sum_fp32``).
"""

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.moe_tkg import (
    _can_use_kernel as _can_use_moe_tkg_kernel,
)
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .clamped_swiglu_mlp import clamped_swiglu_mlp
from .config import MiniMaxM3Config
from .layers import tp_sum_fp32

# The largest decode token count that the bf16 moe_tkg kernel supports.
_MOE_TKG_MAX_TOKENS = 128
# Token block size of the blockwise prefill MoE kernel.
_MOE_CTE_BLOCK_SIZE = 256


def swiglu_oai(
    gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: Clamped SwiGLU with the (up + 1) term."""
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1.0) * (gate * torch.sigmoid(gate * alpha))


def _gate_up_expert_loader() -> SafetensorsWeightLoader:
    """Load the local w1 (gate) and w3 (up) experts as one [E_L, H, 2, I] tensor.

    The mapping lists the w1 slices of the local experts, then the w3 slices.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        n = len(slices) // 2
        gate = torch.stack([s[:].T for s in slices[:n]], dim=0)
        up = torch.stack([s[:].T for s in slices[n:]], dim=0)
        return torch.stack([gate, up], dim=2)

    return SafetensorsWeightLoader(transform=transform)


def _down_expert_loader() -> SafetensorsWeightLoader:
    """Load the local w2 (down) experts as one [E_L, I, H] tensor."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: torch.stack([s[:].T for s in slices], dim=0)
    )


class MiniMaxM3MLP(nn.Module):
    """Gated MLP with TP intermediate sharding. Used for dense and shared MLPs.

    The caller does the SP all-gather and the TP collective.
    """

    def __init__(self, config: MiniMaxM3Config, intermediate_size: int):
        super().__init__()
        world = get_tp_group().world_size
        if intermediate_size % world != 0:
            raise ValueError(
                f"The TP size {world} does not divide the MLP intermediate "
                f"size {intermediate_size}. Use a TP size that divides it."
            )
        if config.swiglu_alpha != 1.702 or config.swiglu_beta != 1.0:
            raise ValueError(
                f"The SwiGLU alpha {config.swiglu_alpha} and beta "
                f"{config.swiglu_beta} are not supported. The clamped SwiGLU "
                "MLP kernel uses alpha 1.702 and beta 1.0."
            )
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit
        inter = intermediate_size // world
        dtype = config.torch_dtype
        h = config.hidden_size
        self.gate_proj_weight = nn.Parameter(torch.empty(h, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, h, dtype=dtype))
        col = sharding_weight_loader(1, inter, world, is_storage_transposed=True)
        row = sharding_weight_loader(0, inter, world, is_storage_transposed=True)
        set_weight_loader(self.gate_proj_weight, col)
        set_weight_loader(self.up_proj_weight, col)
        set_weight_loader(self.down_proj_weight, row)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the clamped SwiGLU MLP. Return the fp32 partial output of this rank.

        The kernel computes the clamps and the activation in fp32 and gives
        the fp32 PSUM value of the down projection. The caller adds the
        partials of the ranks in fp32 in the TP collective and rounds the sum
        to the activation dtype.

        Args:
            x: [T, H] in bf16.
        """
        # <-- MODEL-SPECIFIC: (clamp(up, -L, L) + 1) * swish(min(gate, L)),
        # with swish(g) = g * sigmoid(1.702 * g).
        out = clamped_swiglu_mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            self.limit,
            self.limit,
        )
        return out.float()


def split_fp32(w: torch.Tensor) -> torch.Tensor:
    """Split an fp32 tensor into three bf16 parts. Return them stacked on dim 0.

    The fp32 sum (part[0] + part[1]) + part[2] gives the original value
    exactly for each value in the normal fp32 range.

    Example:
        >>> w = torch.randn(4, 8)
        >>> p = split_fp32(w).float()
        >>> torch.equal((p[0] + p[1]) + p[2], w)
        True
    """
    w = w.float()
    hi = w.to(torch.bfloat16)
    rest = w - hi.float()
    mid = rest.to(torch.bfloat16)
    lo = (rest - mid.float()).to(torch.bfloat16)
    return torch.stack([hi, mid, lo], dim=0)


def _split_router_loader() -> SafetensorsWeightLoader:
    """Split the fp32 checkpoint router weight on the host at load time."""
    return SafetensorsWeightLoader(transform=lambda s, rank: split_fp32(s[0][:]))


class MiniMaxM3Router(nn.Module):
    """<-- MODEL-SPECIFIC: Sigmoid router with a score correction bias.

    The checkpoint keeps the router weight and the correction bias in fp32.
    The loader splits the fp32 weight on the host into three bf16 parts
    (weight_split, [3, E, H]). Their fp32 sum (part 0 + part 1) + part 2 is the
    fp32 weight exactly. The logits are the fp32 sum of three bf16 x bf16
    matmuls, and each product of a bf16 input and a bf16 part is exact in
    fp32, so the logits follow the fp32 checkpoint weight and do not depend on
    the precision of an fp32 matmul on the device. The correction bias stays
    in fp32 and is added for the expert selection only.
    """

    def __init__(self, config: MiniMaxM3Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.weight_split = nn.Parameter(
            torch.empty(3, self.num_experts, config.hidden_size, dtype=torch.bfloat16)
        )
        set_weight_loader(self.weight_split, _split_router_loader())
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )

    def full_weight(self) -> torch.Tensor:
        """Return the fp32 router weight [E, H] that the parts give exactly."""
        parts = self.weight_split.float()
        return (parts[0] + parts[1]) + parts[2]

    def split_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fp32 router logits [T, E] with exact products.

        Only the fp32 sum of the three partial logits adds rounding.
        """
        parts = self.weight_split.reshape(-1, self.hidden_size).float()  # [3E, H]
        x32 = x.to(torch.bfloat16).float()
        out = torch.matmul(x32, parts.T).reshape(-1, 3, self.num_experts)
        return (out[:, 0] + out[:, 1]) + out[:, 2]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense routing weights [T, E] in fp32 and the indices.

        An expert that is not in the top-k of a token has the weight 0. The
        indices [T, K] are int32, in the selection order.

        The selection uses k argmax steps with a one-hot mask instead of
        torch.topk, which lowers to a sort. k is small (4), so the loop adds
        few graph nodes. A tie picks the lowest expert index.
        """
        logits = self.split_logits(x)
        scores = torch.sigmoid(logits)
        choice = scores + self.e_score_correction_bias
        experts = torch.arange(self.num_experts, device=x.device, dtype=torch.int32)
        selected = torch.zeros_like(scores, dtype=torch.bool)
        indices = []
        for _ in range(self.top_k):
            idx = torch.argmax(choice, dim=-1, keepdim=True).to(torch.int32)
            indices.append(idx)
            hit = experts.unsqueeze(0) == idx
            selected = selected | hit
            choice = torch.where(hit, torch.full_like(choice, -1e30), choice)
        top_w = torch.where(selected, scores, torch.zeros_like(scores))
        weights = top_w / top_w.sum(dim=-1, keepdim=True)
        return weights, torch.cat(indices, dim=-1)


class MiniMaxM3LocalExperts(nn.Module):
    """The routed experts that this rank holds.

    >>> PARALLELISM: EP inside the TP group <<<

    The weights use the fused NF kernel layout:
    gate_up_proj_weight [E_L, H, 2, I] and down_proj_weight [E_L, I, H].

    <-- MODEL-SPECIFIC: The kernels compute act(gate + b_gate) * (up + b_up).
    The model computes (clamp(up, -L, L) + 1) * swish(clamp(gate, max=L)).
    Thus b_gate = 0, b_up = 1, and the up clamp is [-L + 1, L + 1], as in
    GPT-OSS. The ActFnType.Swish kernel activation is gate * sigmoid(1.702
    gate), which is the activation of the model.
    """

    def __init__(self, config: MiniMaxM3Config):
        super().__init__()
        world = get_tp_group().world_size
        if config.num_local_experts % world != 0:
            raise ValueError(
                f"The TP size {world} does not divide the "
                f"{config.num_local_experts} experts. Use a TP size that "
                "divides the expert count."
            )
        if config.swiglu_alpha != 1.702 or config.swiglu_beta != 1.0:
            raise ValueError(
                f"The SwiGLU alpha {config.swiglu_alpha} and beta "
                f"{config.swiglu_beta} are not supported. The Swish MoE kernels "
                "use alpha 1.702 and beta 1.0."
            )
        self.num_experts_per_rank = config.num_local_experts // world
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        n, h = self.num_experts_per_rank, config.hidden_size
        i = config.intermediate_size
        dtype = config.torch_dtype
        self.dtype = dtype
        self.tp_group = get_tp_group()
        self.gate_up_proj_weight = nn.Parameter(torch.empty(n, h, 2, i, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(n, i, h, dtype=dtype))
        set_weight_loader(self.gate_up_proj_weight, _gate_up_expert_loader())
        set_weight_loader(self.down_proj_weight, _down_expert_loader())

    def local_expert_ids(self, rank: int) -> list[int]:
        """Return the global expert IDs that the rank holds."""
        start = rank * self.num_experts_per_rank
        return list(range(start, start + self.num_experts_per_rank))

    def _biases(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the gate/up bias [E_L, 2, I] (0 and 1) and the down bias [E_L, H].

        The model builds on the meta device, so make these constants in forward.
        """
        n, i = self.num_experts_per_rank, self.intermediate_size
        gate_up = torch.stack(
            (
                torch.zeros(n, i, dtype=self.dtype, device=device),
                torch.ones(n, i, dtype=self.dtype, device=device),
            ),
            dim=1,
        )
        down = torch.zeros(n, self.hidden_size, dtype=self.dtype, device=device)
        return gate_up, down

    def _local_index(self, rank: torch.Tensor, device: torch.device) -> torch.Tensor:
        # >>> PARALLELISM: SPMD-safe local expert IDs from the rank tensor <<<
        return (
            torch.arange(self.num_experts_per_rank, device=device, dtype=torch.int32)
            + rank.to(torch.int32).reshape(-1)[0] * self.num_experts_per_rank
        )

    def forward_reference(
        self, x: torch.Tensor, affinities: torch.Tensor, rank: torch.Tensor
    ) -> torch.Tensor:
        """Compute the local experts in torch. Return [T, H] in bf16.

        This path runs only when the moe_tkg kernel cannot run: in CPU mode,
        and for a decode step with more than 128 tokens.

        Args:
            x: [T, H] in bf16.
            affinities: [T, E] dense affinities in fp32, with the routed scale.
            rank: TP rank tensor.
        """
        weights = torch.index_select(
            affinities, 1, self._local_index(rank, x.device)
        )  # [T, n]
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in range(self.num_experts_per_rank):
            gate = torch.matmul(x, self.gate_up_proj_weight[e, :, 0, :])
            up = torch.matmul(x, self.gate_up_proj_weight[e, :, 1, :])
            act = swiglu_oai(gate, up, self.alpha, self.limit)
            y = torch.matmul(act, self.down_proj_weight[e])
            out = out + (y * weights[:, e : e + 1]).to(x.dtype).float()
        return out.to(x.dtype)

    def forward_prefill(
        self,
        x: torch.Tensor,
        affinities: torch.Tensor,
        positions: torch.Tensor | None,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        """Run the blockwise NF.moe_cte kernel on all tokens. Return [T, H].

        Args:
            x: [T, H] in bf16. All tokens of the TP group.
            affinities: [T, E] dense affinities in fp32, with the routed scale.
            positions: [T] positions, for the padding mask.
            rank: TP rank tensor.
        """
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_idx = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_idx <= last_real_idx
        local = NF.get_local_expert_affinities(
            affinities, self._local_index(rank, x.device)
        )
        (
            affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=local,
            num_local_experts=self.num_experts_per_rank,
            num_experts_per_token=self.top_k,
            block_size=_MOE_CTE_BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=1,
            padding_mask=padding_mask,
        )
        gate_up_bias, down_bias = self._biases(x.device)
        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=x,
            expert_affinities_masked=affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            gate_and_up_proj_bias=gate_up_bias,
            down_proj_bias=down_bias.unsqueeze(1),
            # <-- MODEL-SPECIFIC: clamped SwiGLU with the (up + 1) term
            activation_function=ActFnType.Swish,
            block_size=_MOE_CTE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            gate_clamp_upper_limit=self.limit,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.limit + 1,
            up_clamp_lower_limit=-self.limit + 1,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        # >>> PARALLELISM: EP rows that the kernel does not write <<<
        # With EP, most tokens select no expert of this rank: at TP 64 each
        # rank holds 2 of the 128 experts, and a token with 4 distinct experts
        # misses both with probability (124 * 123) / (128 * 127), about 94%.
        # Such a token has no block, and skip_token makes the kernel skip it,
        # so the kernel does not write its output row. The reference output
        # of such a row is 0. Write 0 to each row that has no local expert.
        # The predicate is the expert mask of build_blockwise_mapping.
        has_block = (local != 0).any(dim=-1)
        if padding_mask is not None:
            has_block = has_block & padding_mask
        return torch.where(has_block[:, None], routed, torch.zeros_like(routed))

    def forward_decode(
        self,
        x: torch.Tensor,
        affinities: torch.Tensor,
        indices: torch.Tensor,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        """Run the all-expert NF.moe_tkg kernel. Return [T, H].

        Args:
            x: [T, H] in bf16.
            affinities: [T, E] dense affinities in fp32, with the routed scale.
            indices: [T, K] int32 selected experts.
            rank: TP rank tensor.
        """
        use_kernel = (
            _can_use_moe_tkg_kernel(x, self.down_proj_weight)
            and x.shape[0] <= _MOE_TKG_MAX_TOKENS
        )
        if not use_kernel:
            return self.forward_reference(x, affinities, rank)
        gate_up_bias, down_bias = self._biases(x.device)
        # The dense affinities are 0 for each expert that a token does not
        # select. Thus the kernel does not have to mask the experts again.
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            expert_affinities=affinities.to(x.dtype),
            expert_index=indices.to(torch.int32),
            is_all_expert=True,
            rank_id=rank.reshape(1, 1).to(torch.int32),
            expert_gate_up_bias=gate_up_bias,
            expert_down_bias=down_bias,
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            # <-- MODEL-SPECIFIC: clamped SwiGLU with the (up + 1) term
            activation_fn=ActFnType.Swish,
            # None gives the hidden_input dtype (bf16). The kernel needs an
            # nki dtype here, and it rejects a torch dtype.
            output_dtype=None,
            gate_clamp_upper_limit=self.limit,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.limit + 1,
            up_clamp_lower_limit=-self.limit + 1,
        )


class MiniMaxM3SparseMoeBlock(nn.Module):
    """<-- MODEL-SPECIFIC: routed experts * scale + shared expert.

    The routed scale is folded into the expert affinities. The block returns
    the fp32 partial of this rank: its routed experts plus its shard of the
    shared expert. The caller adds the partials of the ranks in fp32.
    """

    def __init__(self, config: MiniMaxM3Config):
        super().__init__()
        self.gate = MiniMaxM3Router(config)
        self.experts = MiniMaxM3LocalExperts(config)
        self.shared_experts = MiniMaxM3MLP(config, config.shared_intermediate_size)
        self.routed_scaling_factor = config.routed_scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        is_prefill: bool,
        positions: torch.Tensor | None,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        weights, indices = self.gate(x)
        # The kernels scale each expert output by its affinity. Thus fold the
        # routed scale into the affinities.
        affinities = weights * self.routed_scaling_factor
        x = x.to(self.experts.dtype)
        if is_prefill:
            routed = self.experts.forward_prefill(x, affinities, positions, rank)
        else:
            routed = self.experts.forward_decode(x, affinities, indices, rank)
        return routed.float() + self.shared_experts(x)


class MiniMaxM3FeedForward(nn.Module):
    """Dense MLP or MoE block, with the SP and TP collectives.

    >>> PARALLELISM: Prefill all-gathers the SP input and reduce-scatters the
    output. Decode all-reduces the output. Both collectives add the fp32
    partials and round the sum one time to bf16. <<<
    """

    def __init__(self, config: MiniMaxM3Config, layer_idx: int):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.is_moe = config.moe_layers[layer_idx]
        if self.is_moe:
            self.block_sparse_moe = MiniMaxM3SparseMoeBlock(config)
        else:
            self.mlp = MiniMaxM3MLP(config, config.dense_intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        is_prefill: bool,
        rank: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the layer output.

        Args:
            x: [T_local, H] in prefill (SP layout) or [T, H] in decode.
            is_prefill: True for the prefill phase.
            rank: TP rank tensor.
            positions: [T] positions of all tokens. The prefill MoE uses them
                for the padding mask. None means that all tokens are real.
        """
        if is_prefill and self.world_size > 1:
            x = self.tp_group.all_gather(x, dim=0)
        if self.is_moe:
            out = self.block_sparse_moe(x, is_prefill, positions, rank)
        else:
            out = self.mlp(x)
        if self.world_size > 1:
            return tp_sum_fp32(self.tp_group, out, is_prefill, x.dtype)
        return out.to(x.dtype)
