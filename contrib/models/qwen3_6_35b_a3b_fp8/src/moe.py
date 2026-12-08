# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sparse MoE block for Qwen3.6 MoE.

<-- MODEL-SPECIFIC:
- Router: fp32 weight and fp32 logits, softmax, top-8, renormalize.
- 256 SiLU-gated experts with intermediate size 512.
- One shared expert, scaled by sigmoid(shared_expert_gate(x)).

>>> PARALLELISM: EP over the TP group <<<
- Rank r holds the experts [r * E / TP, (r + 1) * E / TP).
- Each rank runs its local experts on all tokens. The combine weight of an
  expert is 0 for a token that did not select it, so the result is exact.
- Each rank holds the full shared expert (intermediate size 512). Prefill
  runs it on the SP slice of the rank. Decode runs it on all tokens. The
  module adds its output after the TP collective, so the collective does not
  add it more than one time.

Kernels:
- Prefill uses ``NF.build_blockwise_mapping`` and ``NF.moe_cte``
  (shard_on_block). Only the selected experts of a token run. The plugin
  runs this kernel at LNC 2 only; at LNC 1 the predicate is False and the
  module takes the PyTorch path.
- Decode uses ``NF.moe_tkg`` in all-expert mode. The kernel runs the local
  experts on all tokens and scales each output by the dense affinity.
- The shared expert uses ``NF.mlp`` (the nkilib mlp kernel) in both phases.
- The router uses the nkilib ``router_topk`` kernel through ``router.py`` in
  both phases. The input and the weight are fp32. The kernel accumulates the
  [T, 256] logits in fp32, and calculates the softmax, the top-8 and the
  renormalization in fp32. It gives the dense fp32 [T, 256] affinities, and
  the expert kernels use them directly.
- The shared expert gate also uses the router_topk kernel, with one expert
  and top-1. The top-1 of one logit is that logit, so the kernel gives
  sigmoid(x @ w) for each token. The input and the weight stay bf16.
- The PyTorch path runs when a kernel predicate is False, for example on CPU.
- Prefill: shared expert on the SP slice, all-gather (SP) -> routed block ->
  reduce-scatter, then add the shared expert.
- Decode: shared expert, routed block -> all-reduce, then add the shared
  expert.
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.moe_cte import (
    MoECTEImplementation,
    _can_use_moe_cte_kernel,
)
from vllm_neuron.functional.moe.moe_tkg import (
    _can_use_kernel as _can_use_moe_tkg_kernel,
)
from vllm_neuron.functional.moe.router import RouterComputationOrder
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import Qwen36MoeConfig
from .router import can_use_router_kernel, router
from .weights import (
    col_range_loader,
    experts_gate_up_loader,
    experts_loader,
    row_ranges_loader,
)

# Tokens in each block of the prefill kernel. It must be a multiple of 128.
BLOCK_SIZE = 256

# Softmax over all experts, then top-k and L1 renormalization (HF order).
ROUTER_ORDER = RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER
# Top-k of the logits, then the activation. With one expert and top-1, this
# is the activation of the one logit.
GATE_ORDER = RouterComputationOrder.PRENORM_LINEAR_TOPK_ACT_SCATTER


def local_expert_ids(num_experts: int, tp: int, rank: int) -> list[int]:
    """Return the expert ids that a TP rank holds.

    Example:
        >>> local_expert_ids(256, 16, 1)[:3]
        [16, 17, 18]
    """
    per_rank = num_experts // tp
    return list(range(rank * per_rank, (rank + 1) * per_rank))


def route(
    x: torch.Tensor, router_weight: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the top-k expert ids and fp32 weights for each token.

    Compute the router logits in fp32. A bf16 logit can change the top-8
    selection of a token that is near a selection boundary.

    Example:
        >>> top_i, top_v = route(x, router_weight, 8)  # doctest: +SKIP
    """
    logits = x.float() @ router_weight.float()
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    top_v, top_i = torch.topk(probs, top_k, dim=-1)
    top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    return top_i, top_v.to(logits.dtype)


def can_route_with_kernel(
    x: torch.Tensor, router_weight: torch.Tensor, top_k: int
) -> bool:
    """Return True if ``route_kernel`` can run for ``x``."""
    return can_use_router_kernel(x, router_weight, top_k, "softmax", ROUTER_ORDER)


def route_kernel(
    x: torch.Tensor, router_weight: torch.Tensor, top_k: int
) -> torch.Tensor:
    """Return the dense fp32 [T, E] affinities from the router kernel.

    The kernel uses the fp32 input and the fp32 weight. It calculates the
    softmax, the top-k and the renormalization in fp32. The affinity of an
    expert that a token did not select is 0. The values are the ``top_v`` of
    ``route``, at the ``top_i`` positions.
    """
    return router(
        x.float(),
        router_weight.float(),
        top_k,
        activation="softmax",
        computation_dtype=torch.float32,
        router_computation_order=ROUTER_ORDER,
    )


def shared_expert_gate(x: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
    """Return sigmoid(x @ gate_weight) [T, 1].

    The kernel path uses the router_topk kernel with one expert and top-1.
    The kernel accumulates the logit in fp32 and calculates the sigmoid in
    fp32. The result has the dtype of ``x``, as in the PyTorch path.
    """
    if can_use_router_kernel(x, gate_weight, 1, "sigmoid", GATE_ORDER):
        return router(
            x,
            gate_weight.to(x.dtype),
            1,
            activation="sigmoid",
            computation_dtype=x.dtype,
            router_computation_order=GATE_ORDER,
        )
    return torch.sigmoid(x @ gate_weight)


class Qwen36SparseMoe(nn.Module):
    def __init__(self, config: Qwen36MoeConfig):
        super().__init__()
        self.dtype = config.torch_dtype
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        tp = self.world_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        if self.num_experts % tp != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) is not divisible by TP "
                f"({tp}). Use a TP degree that divides it."
            )
        self.local_ids = local_expert_ids(self.num_experts, tp, self.rank)
        el = len(self.local_ids)
        h, i = config.hidden_size, config.moe_intermediate_size
        si = config.shared_expert_intermediate_size
        self.shared_size = si

        def param(*shape):
            return nn.Parameter(torch.empty(*shape, dtype=self.dtype))

        self.router_weight = nn.Parameter(
            torch.empty(h, self.num_experts, dtype=torch.float32)
        )
        # [E_local, H, 2, I]. Index 0 of dim 2 is the gate projection.
        self.experts_gate_up_weight = param(el, h, 2, i)
        self.experts_down_weight = param(el, i, h)
        # The full shared expert. Each rank holds the same copy.
        self.shared_gate_weight = param(h, si)
        self.shared_up_weight = param(h, si)
        self.shared_down_weight = param(si, h)
        self.shared_expert_gate_weight = param(h, 1)
        self.set_checkpoint_format(config.fp8_block_size is not None)

    def set_checkpoint_format(self, fp8: bool) -> None:
        """Set the weight loaders for an FP8 block-scale or a BF16 checkpoint."""
        self.num_mats = 2 if fp8 else 1
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        dt, si, nm = self.dtype, self.shared_size, self.num_mats

        def all_rows(rank):
            return [(0, self.num_experts)]

        def one_row(rank):
            return [(0, 1)]

        def ids(rank):
            return self.local_ids

        def shared_rows(rank):
            return [(0, si)]

        def shared_cols(rank):
            return (0, si)

        loaders = {
            self.router_weight: row_ranges_loader(all_rows, torch.float32),
            self.experts_gate_up_weight: experts_gate_up_loader(ids, nm, dt),
            self.experts_down_weight: experts_loader(ids, nm, dt),
            self.shared_gate_weight: row_ranges_loader(shared_rows, dt),
            self.shared_up_weight: row_ranges_loader(shared_rows, dt),
            self.shared_down_weight: col_range_loader(shared_cols, dt),
            self.shared_expert_gate_weight: row_ranges_loader(one_row, dt),
        }
        for p, loader in loaders.items():
            set_weight_loader(p, loader)

    def _local_combine(self, top_i, top_v) -> torch.Tensor:
        """Return [N, E_local] combine weights. 0 marks a skipped expert."""
        n = top_i.shape[0]
        full = torch.zeros(n, self.num_experts, dtype=top_v.dtype, device=top_v.device)
        full = full.scatter(1, top_i, top_v)
        start = self.local_ids[0]
        return full[:, start : start + len(self.local_ids)]

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fp32 shared expert output for the tokens in ``x``.

        ``NF.mlp`` computes SiLU(x @ gate) * (x @ up) @ down.
        """
        x = x.to(self.dtype)
        shared = NF.mlp(
            x,
            self.shared_gate_weight,
            self.shared_up_weight,
            self.shared_down_weight,
        )
        gate = shared_expert_gate(x, self.shared_expert_gate_weight)
        return (gate * shared).float()

    def _routed_torch(self, x, top_i, top_v) -> torch.Tensor:
        combine = self._local_combine(top_i, top_v)
        xe = x.unsqueeze(0).expand(len(self.local_ids), -1, -1)
        gate = torch.bmm(xe, self.experts_gate_up_weight[:, :, 0])
        up = torch.bmm(xe, self.experts_gate_up_weight[:, :, 1])
        y = torch.bmm(F.silu(gate) * up, self.experts_down_weight)
        weights = combine.transpose(0, 1).unsqueeze(-1).float()
        # Use torch.where for the skipped experts. A skipped expert can give
        # an inf for a token, and inf * 0 is NaN.
        routed = y.float() * weights
        routed = torch.where(weights > 0, routed, torch.zeros_like(routed))
        return routed.sum(dim=0)

    def _dense_affinities(self, top_i, top_v) -> torch.Tensor:
        """Return the fp32 [N, E] affinities. 0 marks a skipped expert."""
        n = top_i.shape[0]
        full = torch.zeros(
            n, self.num_experts, dtype=torch.float32, device=top_v.device
        )
        return full.scatter(1, top_i, top_v.float())

    def _routed_prefill_kernel(self, x, dense) -> torch.Tensor:
        el = len(self.local_ids)
        # SPMD: read the rank as a tensor, so that all ranks trace one graph.
        rank = self.tp_group.rank_in_group_tensor.to(torch.int32)
        local_ids = torch.arange(el, device=x.device, dtype=torch.int32) + rank * el
        local = NF.get_local_expert_affinities(dense, local_ids)
        # Each rank holds whole experts, so the kernel needs no TP collective.
        # A padded token runs as a real token. The caller discards its row.
        masked, token_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
            expert_affinities=local,
            num_local_experts=el,
            num_experts_per_token=self.top_k,
            block_size=BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=1,
            padding_mask=None,
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=x,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.experts_gate_up_weight,
            down_proj_weight=self.experts_down_weight,
            activation_function=ActFnType.SiLU,
            block_size=BLOCK_SIZE,
            token_position_to_id=token_to_id.to(torch.int32),
            block_to_expert=block_to_expert.to(torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _routed_decode_kernel(self, x, dense, top_i) -> torch.Tensor:
        rank = self.tp_group.rank_in_group_tensor.to(torch.int32).reshape(1, 1)
        # The kernel slices the affinities of the local experts with rank_id.
        # A skipped expert has affinity 0.
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.experts_gate_up_weight,
            expert_down_weights=self.experts_down_weight,
            expert_affinities=dense,
            expert_index=top_i.to(torch.int32),
            is_all_expert=True,
            rank_id=rank,
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
            output_dtype=None,
            is_all_expert_dynamic=False,
        )

    def _use_expert_kernel(self, x, is_decode) -> bool:
        """Return True when the expert kernel of the phase can run."""
        if is_decode:
            return _can_use_moe_tkg_kernel(x, self.experts_down_weight)
        return _can_use_moe_cte_kernel(
            MoECTEImplementation.shard_on_block,
            x,
            self.experts_gate_up_weight,
            None,
            None,
        )

    def block(self, x: torch.Tensor, is_decode: bool = False) -> torch.Tensor:
        """Return this rank's fp32 partial routed output for the tokens in ``x``.

        The router uses ``x`` in its own dtype (fp32 in the model). The
        experts use a copy of ``x`` in the model dtype. The result does not
        include the shared expert. See ``forward``.
        """
        # dense: the fp32 [N, E] affinities. 0 marks a skipped expert.
        if can_route_with_kernel(x, self.router_weight, self.top_k):
            dense = route_kernel(x, self.router_weight, self.top_k)
            # The expert ids of the selected (non-zero) affinities.
            top_v, top_i = torch.topk(dense, self.top_k, dim=-1)
        else:
            top_i, top_v = route(x, self.router_weight, self.top_k)
            dense = None
        x = x.to(self.dtype)
        use_kernel = self._use_expert_kernel(x, is_decode)
        if use_kernel and dense is None:
            dense = self._dense_affinities(top_i, top_v)
        if not use_kernel:
            routed = self._routed_torch(x, top_i, top_v)
        elif is_decode:
            routed = self._routed_decode_kernel(x, dense, top_i).float()
        else:
            routed = self._routed_prefill_kernel(x, dense).float()
        # Give an fp32 partial. The TP collective then adds the ranks in fp32.
        return routed

    def forward(self, hidden_states: torch.Tensor, is_decode: bool) -> torch.Tensor:
        # The shared expert runs on the local tokens: the SP slice in prefill
        # and all tokens in decode. Each rank gets the full result, so add it
        # after the collective.
        shared = self._shared(hidden_states)
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        out = self.block(hidden_states, is_decode)
        if self.world_size > 1:
            if is_decode:
                out = self.tp_group.all_reduce(out)
            else:
                out = self.tp_group.reduce_scatter(out, dim=0)
        return out + shared
