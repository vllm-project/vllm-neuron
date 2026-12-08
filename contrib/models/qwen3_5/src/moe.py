# SPDX-License-Identifier: Apache-2.0
"""Sparse MoE block of the ``qwen3_5_moe`` checkpoints.

``num_experts`` routed experts (softmax over all experts, top-k, renormalise)
plus one shared expert scaled by ``sigmoid(shared_expert_gate(x))``. The
routed experts run on the plugin's MoE functions: ``NF.router``,
``NF.build_blockwise_mapping`` and ``NF.moe_cte`` in prefill, the fused
``NF.moe_block_tkg`` in decode (``NF.moe_tkg`` when top-k is above the fused
router's limit of 8). The shared expert cannot ride in the kernels because of
its sigmoid gate, so it runs in torch and adds to the same partial sum.

The block takes the residual *before* ``post_attention_layernorm`` and is
given the norm module, because the decode kernel fuses the norm.
"""

from __future__ import annotations

import logging
import os

import nki.language as nl
import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    RouterActFnType,
)
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.router import RouterComputationOrder
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_tensor_dim_loader,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import Qwen3_5TextConfig

logger = logging.getLogger(__name__)

# Tokens per expert block in prefill: the smallest size ``moe_cte`` accepts. With
# 256 experts the ``E - 1`` padding blocks dominate the block count, so a larger
# block only adds padding.
BLOCK_SIZE = 128
# Above this fraction of local experts touched per step, decode loads every local
# expert instead of only the selected ones.
SELECTIVE_LOADING_THRESHOLD = 1.0
# The router fused into ``moe_block_tkg`` supports top-k <= 8.
MAX_KERNEL_TOP_K = 8
FP8 = torch.float8_e4m3fn
# Decode through ``kernels/moe_tkg_hits*.py`` (only the local experts that were
# routed to) for batches up to the batch kernel's token tile.
HITS_MAX_TOKENS = 128
# Prefill runs every local expert over every token below this many local experts.
DENSE_PREFILL_MAX_LOCAL_EXPERTS = 8
# Decode through ``kernels/moe_decode_fused.py`` (norm + router + hit experts + shared
# expert in one kernel) for FP8 experts up to this many tokens.
FUSED_MAX_TOKENS = 16


def _pack_first_permutation(keep: torch.Tensor) -> torch.Tensor:
    """One-hot permutation ``P[..., i, j]`` moving the ``keep`` entries first, in order.

    Built from prefix sums (matmuls with a triangular matrix), not a sort:
    ``torch.topk`` / ``argsort`` lower to a sort, which neuronx-cc rejects on
    trn2 (NCC_EVRF029). Copied from ``contrib/models/mimo_v2_5``.
    """
    n = keep.shape[-1]
    k = keep.to(torch.float32)
    upper = torch.triu(torch.ones(n, n, dtype=torch.float32, device=keep.device))
    kept_before = k @ upper - k
    dropped_before = (1 - k) @ upper - (1 - k)
    total_kept = k.sum(dim=-1, keepdim=True)
    pos = torch.where(keep, kept_before, total_kept + dropped_before)
    target = torch.arange(n, dtype=torch.float32, device=keep.device)
    return (pos.unsqueeze(-1) == target).to(torch.float32)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    """FP8 -> uint8 view, so CPU slicing and copies never touch FP8 kernels."""
    return t.view(torch.uint8) if t.dtype == FP8 else t


def _expert_gate_up_loader(
    intermediate_size: int,
    shard_size: int,
    num_shards: int,
    dtype: torch.dtype = torch.bfloat16,
) -> SafetensorsWeightLoader:
    """HF ``[E, 2I, H]`` -> this rank's ``[E_local, H, 2, I/tp_degree]``.

    The checkpoint stores one fused ``gate_up_proj`` per expert as an ordinary
    linear weight, and ``modeling_qwen3_5_moe`` splits its *output* with
    ``chunk(2, dim=-1)``. So the first ``I`` rows are gate and the next ``I`` are
    up -- contiguous halves, not interleaved the way gpt-oss's checkpoint has
    them. Getting that backwards swaps ``silu(gate) * up`` for
    ``silu(up) * gate``, which is wrong but perfectly stable-looking.

    The kernels want ``[E, H, 2, I_tp]`` with 0 = gate and 1 = up. Written into a
    preallocated buffer one half at a time: the transposed source is 128 MiB per
    half per layer, and materialising the permutation of the whole thing instead
    doubles a peak that four ranks pay simultaneously.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        (source,) = slices
        num_experts, two_i, hidden = source.get_shape()
        if two_i != 2 * intermediate_size:
            raise ValueError(
                f"gate_up_proj has {two_i} rows, expected 2 x {intermediate_size}"
            )
        start = (rank % num_shards) * shard_size

        work = torch.uint8 if dtype == FP8 else dtype
        out = torch.empty((num_experts, hidden, 2, shard_size), dtype=work)
        # Row-slices of each expert's matrix, so each read is
        # ``shard_size * hidden`` contiguous elements rather than a strided walk.
        gate = _bytes(source[:, start : start + shard_size, :])
        out[:, :, 0, :] = gate.transpose(1, 2).to(work)
        del gate
        up = _bytes(
            source[:, intermediate_size + start : intermediate_size + start + shard_size, :]
        )
        out[:, :, 1, :] = up.transpose(1, 2).to(work)
        return out.view(FP8) if dtype == FP8 else out

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_loader(
    shard_size: int,
    num_shards: int,
    dtype: torch.dtype = torch.bfloat16,
    chunk_experts: int = 32,
) -> SafetensorsWeightLoader:
    """HF ``[E, H, I]`` -> this rank's ``[E_local, I/tp_degree, H]``.

    Sharded on ``I``, which is the *last* checkpoint dimension: slicing it
    directly would turn one read into ``E * H`` reads of ``shard_size`` elements
    each. Read whole experts in groups instead and slice in memory -- a group of
    32 is 64 MiB, so the peak stays a fraction of the 128 MiB output.

    ``num_experts`` is taken from the source shape, so wrapping this in
    ``expert_parallel_tensor_dim_loader`` (which narrows the source to the local
    expert range) composes without changes here.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        (source,) = slices
        num_experts, hidden, _ = source.get_shape()
        start = (rank % num_shards) * shard_size

        work = torch.uint8 if dtype == FP8 else dtype
        out = torch.empty((num_experts, shard_size, hidden), dtype=work)
        for first in range(0, num_experts, chunk_experts):
            last = min(first + chunk_experts, num_experts)
            group = _bytes(source[first:last])
            out[first:last] = group[:, :, start : start + shard_size].transpose(1, 2).to(work)
        return out.view(FP8) if dtype == FP8 else out

    return SafetensorsWeightLoader(transform=transform)


def _expert_gate_up_scale_loader(
    intermediate_size: int, shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Per-row FP8 scales ``[E, 2I]`` (gate rows, then up rows) -> ``[E_local, 2, I/tp_degree]``."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        (source,) = slices
        start = (rank % num_shards) * shard_size
        gate = source[:, start : start + shard_size]
        up = source[:, intermediate_size + start : intermediate_size + start + shard_size]
        return torch.stack([gate, up], dim=1).float()

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_scale_loader() -> SafetensorsWeightLoader:
    """Per-row FP8 scales of down ``[E, H]``: one per output row, so not sharded on I."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        (source,) = slices
        return source[:].float()

    return SafetensorsWeightLoader(transform=transform)


class Qwen3_5SparseMoeBlock(nn.Module):
    """Routed experts plus a gated shared expert, TP- or EP-sharded.

    TP (the default): every rank holds every expert and shards the expert
    width ``world_size`` ways. EP (``enable_expert_parallel``): each rank holds
    ``1/ep_degree`` of the experts and shards their width over the
    ``tp_degree = world_size / ep_degree`` ranks of its partition. The fused
    decode kernel needs ``moe_intermediate_size / tp_degree`` to be a multiple
    of 128, so wide worlds (397B-A17B) need EP; pick the smallest ``ep_degree``
    that meets it, because prefill work grows with ``ep_degree``. Either way
    each rank produces a partial sum that the TP group reduces.
    """

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        moe = config.moe
        if moe is None:
            raise ValueError("Qwen3_5SparseMoeBlock needs config.moe")
        if not moe.norm_topk_prob:
            raise NotImplementedError("norm_topk_prob=False is not implemented.")

        self.dtype = config.torch_dtype
        self.eps = config.rms_norm_eps
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        self.num_experts = moe.num_experts
        self.top_k = moe.num_experts_per_tok
        self.intermediate_size = moe.moe_intermediate_size

        # TP or EP; see the class docstring for which checkpoint wants which.
        # The groups come from the plugin's own parallel state rather than being
        # derived here, because ``ep_tp_group`` is the sub-group the blockwise
        # mapping coordinates over and only the plugin knows how it was built.
        from vllm.config import get_current_vllm_config

        # ``get_current_vllm_config`` raises outside an engine context -- which
        # the offline compile probes and the CPU checks are. EP is off there, and
        # off is the default, so degrade to TP rather than making an engine
        # context a precondition for building this module.
        try:
            parallel_config = get_current_vllm_config().parallel_config
            ep_enabled = bool(parallel_config.enable_expert_parallel)
            dp_size = int(parallel_config.data_parallel_size)
        except (AssertionError, RuntimeError):
            ep_enabled, dp_size = False, 1

        if ep_enabled:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            self.ep_degree = get_neuron_ep_degree()
            self.ep_rank = get_neuron_ep_rank()
            self.ep_tp_group = get_neuron_ep_tp_group()
            self.tp_degree = self.ep_tp_group.world_size
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.world_size

        # This block reduces over the TP group only, so EP across DP replicas would
        # silently drop off-replica tokens.
        if self.ep_degree > 1 and dp_size > 1:
            raise NotImplementedError(
                "Qwen3.5 expert parallelism across data-parallel replicas is "
                "not implemented; keep expert parallelism inside one tensor-"
                "parallel group."
            )
        if self.num_experts % self.ep_degree:
            raise ValueError(
                f"num_experts={self.num_experts} must be divisible by "
                f"ep_degree={self.ep_degree}"
            )
        # Linear placement, matching ``gpt_oss``: EP rank k owns experts
        # ``[k * num_local_experts, (k + 1) * num_local_experts)``.
        self.num_local_experts = self.num_experts // self.ep_degree

        if self.hidden_size % 256:
            raise NotImplementedError(
                f"hidden_size={self.hidden_size} must be a multiple of 256 for "
                f"the fused decode MoE kernel."
            )
        if self.intermediate_size % self.tp_degree:
            raise ValueError(
                f"moe_intermediate_size={self.intermediate_size} must be "
                f"divisible by tp_degree={self.tp_degree}"
            )
        self.inter_per_rank = self.intermediate_size // self.tp_degree
        if self.inter_per_rank % 128:
            raise NotImplementedError(
                f"moe_intermediate_size/tp_degree = {self.inter_per_rank} must "
                f"be a multiple of 128 for the fused decode MoE kernel (and of "
                f"16 for the prefill one). Either reduce "
                f"tensor_parallel_size, or pass enable_expert_parallel=True so "
                f"that tp_degree = tensor_parallel_size / ep_degree is smaller. "
                f"This is the constraint that makes EP mandatory for 397B-A17B."
            )
        shared = moe.shared_expert_intermediate_size
        if shared % self.world_size:
            raise ValueError(
                f"shared_expert_intermediate_size={shared} must be divisible by "
                f"tp_size={self.world_size}"
            )
        self.shared_per_rank = shared // self.world_size

        h, i_r = self.hidden_size, self.inter_per_rank

        # Routed experts, in the layout both kernels want. Only this rank's
        # experts under EP; all of them under TP. A converted FP8 checkpoint
        # (``convert_checkpoint.py``) gives FP8 weights with one FP32 scale per
        # output row (W8A16 in the kernels).
        self.fp8 = moe.fp8_experts
        w_dtype = FP8 if self.fp8 else self.dtype
        self.experts_gate_up_weight = nn.Parameter(
            torch.empty(self.num_local_experts, h, 2, i_r, dtype=w_dtype), requires_grad=False
        )
        self.experts_down_weight = nn.Parameter(
            torch.empty(self.num_local_experts, i_r, h, dtype=w_dtype), requires_grad=False
        )
        gate_up_loader = _expert_gate_up_loader(
            intermediate_size=self.intermediate_size,
            shard_size=i_r,
            num_shards=self.tp_degree,
            dtype=w_dtype,
        )
        down_loader = _expert_down_loader(
            shard_size=i_r, num_shards=self.tp_degree, dtype=w_dtype
        )
        loaders = {"gate_up": gate_up_loader, "down": down_loader}
        if self.fp8:
            self.experts_gate_up_scale = nn.Parameter(
                torch.empty(self.num_local_experts, 2, i_r, dtype=torch.float32),
                requires_grad=False,
            )
            self.experts_down_scale = nn.Parameter(
                torch.empty(self.num_local_experts, h, dtype=torch.float32),
                requires_grad=False,
            )
            loaders["gate_up_scale"] = _expert_gate_up_scale_loader(
                self.intermediate_size, i_r, self.tp_degree
            )
            loaders["down_scale"] = _expert_down_scale_loader()
        if self.ep_degree > 1:
            local_experts = list(
                range(
                    self.ep_rank * self.num_local_experts,
                    (self.ep_rank + 1) * self.num_local_experts,
                )
            )
            # Narrows the source to this rank's expert range *before* the
            # transform above runs, so the other ranks' experts are never read
            # off disk. Both transforms take the expert count from the source
            # shape, so they compose unchanged.
            # The loader is handed the *global* TP rank, but under EP the
            # intermediate-dimension shard index is this rank's position inside
            # its own EP partition. Outermost, so it overrides the rank the
            # wrapper passes down.
            ep_tp_rank = self.ep_tp_group.rank_in_group
            loaders = {
                k: with_rank_override(
                    expert_parallel_tensor_dim_loader(local_experts, v), rank=ep_tp_rank
                )
                for k, v in loaders.items()
            }
        set_weight_loader(self.experts_gate_up_weight, loaders["gate_up"])
        set_weight_loader(self.experts_down_weight, loaders["down"])
        if self.fp8:
            set_weight_loader(self.experts_gate_up_scale, loaders["gate_up_scale"])
            set_weight_loader(self.experts_down_scale, loaders["down_scale"])

        # Router. Replicated and **global** -- every rank scores every expert,
        # even under EP: the decode kernel computes the full router itself and
        # uses ``rank_id`` to work out which slice of those logits it owns, and
        # prefill slices the affinities down with ``get_local_expert_affinities``
        # after the router runs. It is 1 MiB. Stored in the checkpoint's
        # ``[E, H]`` orientation so the load is an identity; both kernels take
        # ``[H, E]``, hence the ``.T`` below, which the compiler folds into a
        # constant.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, h, dtype=self.dtype)
        )

        # The fused decode kernel's router copy: ``[H, E]`` with this rank's experts in
        # the first ``num_local_experts`` columns (top-k does not care about the order),
        # so the kernel takes the local affinities as a static slice. 4 MiB per layer.
        self.fused_decode = (
            self.fp8
            and os.environ.get("QWEN3_5_DECODE_FUSED", "1") != "0"
            and shared % (2 * self.world_size) == 0
            and self.top_k <= 16
        )
        if self.fused_decode:
            self.router_local_first_weight = nn.Parameter(
                torch.empty(h, self.num_experts, dtype=self.dtype), requires_grad=False
            )
            first = self.ep_rank * self.num_local_experts
            dtype = self.dtype

            def rotate(slices: list, rank: int) -> torch.Tensor:
                (source,) = slices
                w = source[:]
                return torch.cat([w[first:], w[:first]]).t().contiguous().to(dtype)

            set_weight_loader(
                self.router_local_first_weight, SafetensorsWeightLoader(transform=rotate)
            )

        # Shared expert: an ordinary SwiGLU MLP, sharded like the dense one.
        s_r = self.shared_per_rank
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(h, s_r, dtype=self.dtype)
        )
        self.shared_up_proj_weight = nn.Parameter(torch.empty(h, s_r, dtype=self.dtype))
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(s_r, h, dtype=self.dtype)
        )
        for param in (self.shared_gate_proj_weight, self.shared_up_proj_weight):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=1,
                    shard_size=s_r,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
            )
        set_weight_loader(
            self.shared_down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=s_r,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        # The scalar gate on the shared branch. Replicated, ``[1, H]`` as stored.
        self.shared_expert_gate_weight = nn.Parameter(
            torch.empty(1, h, dtype=self.dtype)
        )

    # ── helpers ──────────────────────────────────────────────────────────

    def _ep_rank_tensor(self, device) -> torch.Tensor:
        """This rank's EP partition index as a traced int32 ``[1]`` tensor.

        SPMD: ``self.ep_rank`` is a Python int, and anything built from it in
        the graph (a slice bound, ``torch.tensor([[ep_rank]])``) is baked in as a
        constant, so every rank traces a different graph and the native route
        compiles each one separately: 64 NEFFs per bucket at TP=64 instead of
        one. The EP group's stamped ``rank_in_group_tensor`` is a graph input
        instead. ``self.ep_rank`` stays for host-side weight loading.
        """
        if self.ep_degree <= 1:
            return torch.zeros(1, dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_ep_group,
            try_get_rank_in_group_tensor,
        )

        stamped = try_get_rank_in_group_tensor(get_neuron_ep_group())
        if stamped is None:
            # Direct (non-SPMD) entry points, e.g. CPU component tests.
            return torch.tensor([self.ep_rank], dtype=torch.int32, device=device)
        return stamped.reshape(1).to(torch.int32)

    def _local_expert_indices(self, device) -> torch.Tensor:
        """``[E_local]`` int32: this rank's global expert ids, from the traced EP rank."""
        return (
            torch.arange(self.num_local_experts, device=device, dtype=torch.int32)
            + self._ep_rank_tensor(device) * self.num_local_experts
        )

    def _shared_expert(self, normed: torch.Tensor) -> torch.Tensor:
        """``sigmoid(gate(x)) * SwiGLU(x)``, as this rank's partial sum over I.

        The gate is computed from the replicated weight, so it is identical on
        every rank; scaling each rank's partial ``down`` output by the same
        scalar and then reducing gives the same answer as scaling the reduced
        sum, and saves having to reduce twice.
        """
        out = (
            F.silu(normed @ self.shared_gate_proj_weight)
            * (normed @ self.shared_up_proj_weight)
        ) @ self.shared_down_proj_weight
        gate = normed @ self.shared_expert_gate_weight.transpose(0, 1)  # [T, 1]
        return out * torch.sigmoid(gate.float()).to(out.dtype)

    def _combine(self, out: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """Reduce this rank's partial sum over the intermediate dimension."""
        if self.world_size == 1:
            return out
        if is_prefill:
            return self.tp_group.reduce_scatter(out, dim=0).contiguous()
        return self.tp_group.all_reduce(out)

    # ── phases ───────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        norm: nn.Module,
        positions: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``hidden_states`` is the residual *before* ``norm``.

        ``norm`` is the layer's ``post_attention_layernorm``: this module needs
        both the normalised activations (for the shared expert, and for the
        prefill kernel which does not fuse a norm) and the raw weight (for the
        decode kernel, which does). Passing the module rather than duplicating
        the parameter keeps one copy in the checkpoint mapping.
        """
        hidden_states = hidden_states.to(self.dtype)
        if is_prefill:
            return self.forward_prefill(hidden_states, norm, positions, rank)
        # ``1 + weight`` because ``Qwen3_5RMSNorm`` is zero-centred, and fp32
        # because that is the dtype the kernel is handed elsewhere in the plugin.
        gamma = (1.0 + norm.weight.float()).unsqueeze(0)
        return self.forward_decode(hidden_states, norm, gamma, rank)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        norm: nn.Module,
        positions: torch.Tensor | None,
        rank: torch.Tensor | None,
    ) -> torch.Tensor:
        normed = norm(hidden_states)

        # Router on the sequence-parallel shard, before the gather: it is a
        # [T/tp, H] x [H, 256] matmul either way, and gathering [T, 256] scores
        # is cheaper than gathering first.
        expert_affinities = NF.router(
            hidden_states=normed,
            router_weights=self.router_weight.T,
            top_k=self.top_k,
            router_bias=None,
            activation="softmax",
            computation_dtype=torch.float32,
            # softmax over all 256 -> top-8 -> L1 renormalise, which is what
            # ``Qwen3_5MoeTopKRouter`` does. The default order (top-k first)
            # would give different weights.
            router_computation_order=(
                RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER
            ),
        )

        gathered = self.world_size > 1
        if gathered:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)

        if self.ep_degree > 1:
            # ``build_blockwise_mapping`` wants ``[T, E_local]``, so drop the
            # columns for experts this rank does not hold. Their affinities are
            # not lost -- the rank that owns them contributes those terms, and
            # the combine below sums across ranks.
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, self._local_expert_indices(expert_affinities.device)
            )

        if self.num_local_experts <= DENSE_PREFILL_MAX_LOCAL_EXPERTS:
            out = self._experts_dense(normed, expert_affinities)
            out = out + self._shared_expert(normed)
            return self._combine(out, is_prefill=True)

        # Padding tokens still route somewhere, and blocks that hold nothing but
        # padding are skipped at runtime via ``conditions`` -- worth having,
        # because only a third of the block slots are real to begin with. The
        # mask is only sound while a prefill carries one monotonic sequence,
        # which is the same assumption the causal mask in ``Qwen3_5Attention``
        # already makes.
        padding_mask = None
        if positions is not None and positions.dim() == 1:
            if positions.shape[0] == normed.shape[0]:
                last_real = torch.argmax(positions)
                token_ids = torch.arange(positions.shape[0], device=positions.device)
                padding_mask = token_ids <= last_real

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.top_k,
            block_size=BLOCK_SIZE,
            # The TP sub-group inside this rank's EP partition: the full
            # tp_group under pure TP, a single-rank group under pure EP.
            moe_group=self.ep_tp_group,
            # Under TP every rank holds every expert and shards I, so the block
            # *construction* is what gets split across ranks (and merged with a
            # max-reduce), not the expert set. Under pure EP this is 1 and each
            # rank builds blocks for its own experts alone.
            tp_degree=self.tp_degree,
            # This rank's position in ``moe_group`` is read from the group's
            # stamped SPMD rank tensor, so every rank shares one graph.
            padding_mask=padding_mask,
        )

        gate_up_w, down_w = self.experts_gate_up_weight, self.experts_down_weight
        if self.fp8:
            # Prefill runs the BF16 kernel on this rank's experts dequantized in the
            # graph; FP8 row scales in ``moe_cte`` gave wrong output.
            gate_up_w = (
                gate_up_w.to(torch.float32) * self.experts_gate_up_scale.unsqueeze(1)
            ).to(self.dtype)
            down_w = (down_w.to(torch.float32) * self.experts_down_scale.unsqueeze(1)).to(self.dtype)
        out = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=normed,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_w,
            down_proj_weight=down_w,
            activation_function=ActFnType.SiLU,
            block_size=BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            # POST_SCALE: the affinity multiplies the expert's *output*, matching
            # ``expert_output * top_k_weights`` in ``Qwen3_5MoeExperts``.
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        out = out + self._shared_expert(normed)
        return self._combine(out, is_prefill=True)

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        norm: nn.Module,
        gamma: torch.Tensor,
        rank: torch.Tensor | None,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[0]
        if self.fused_decode and total_tokens <= FUSED_MAX_TOKENS:
            return self._forward_decode_fused(hidden_states, gamma)
        if self._use_hits(total_tokens):
            return self._forward_decode_hits(hidden_states, norm)
        # Selective loading: below the threshold the kernel DMAs only the experts
        # the batch actually selected. ``rank_id`` tells the kernel which slice
        # of the global expert ids this rank holds -- all of them under pure TP,
        # hence 0 there -- and the kernel only consults it on the all-expert
        # path, so under EP that path is mandatory rather than an optimization
        # choice. The denominator is the *local* expert count, since that is
        # what this rank would have to DMA.
        loaded_fraction = total_tokens * self.top_k / self.num_local_experts
        is_all_expert = (
            loaded_fraction >= SELECTIVE_LOADING_THRESHOLD or self.ep_degree > 1
        )
        rank_id = None
        if is_all_expert:
            rank_id = self._ep_rank_tensor(hidden_states.device).reshape(1, 1)

        if self.top_k > MAX_KERNEL_TOP_K:
            return self._forward_decode_unfused(hidden_states, norm, rank_id)

        out = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=gamma,
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self.experts_gate_up_weight,
            expert_down_weights=self.experts_down_weight,
            expert_gate_up_weights_scale=self.experts_gate_up_scale if self.fp8 else None,
            expert_down_weights_scale=self.experts_down_scale if self.fp8 else None,
            rank_id=rank_id,
            top_k=self.top_k,
            eps=self.eps,
            router_act_fn=RouterActFnType.SOFTMAX,
            # softmax over all logits, then top-k, then renormalise. See the
            # router note in ``forward_prefill``.
            router_pre_norm=True,
            norm_topk_prob=True,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            is_all_expert=is_all_expert,
            # The shared expert is applied outside, so the kernel must not add
            # one; and its router logits are unused.
            skip_router_logits=True,
        )
        if isinstance(out, tuple):
            out = out[0]

        out = out + self._shared_expert(norm(hidden_states))
        return self._combine(out, is_prefill=False)

    def _experts_dense(self, normed: torch.Tensor, affinities: torch.Tensor) -> torch.Tensor:
        """All local experts over all tokens, weighted by the ``[T, E_L]`` affinities.

        For few local experts (EP 64: 8 per rank) this is cheaper than
        ``moe_cte``, whose block count there exceeds what ``shard_on_block`` runs
        without a PSUM collision on SDK 2.34 (see ``contrib/models/mimo_v2_5``).
        """
        gate_up, down = self.experts_gate_up_weight, self.experts_down_weight
        if self.fp8:
            gate_up = (gate_up.to(torch.float32) * self.experts_gate_up_scale.unsqueeze(1)).to(self.dtype)
            down = (down.to(torch.float32) * self.experts_down_scale.unsqueeze(1)).to(self.dtype)
        e_l, h, _, i_r = gate_up.shape
        gu = torch.matmul(normed.unsqueeze(0), gate_up.reshape(e_l, h, 2 * i_r))  # [E_L, T, 2*I_r]
        gu = gu.view(e_l, -1, 2, i_r)
        act = F.silu(gu[:, :, 0]) * gu[:, :, 1]  # [E_L, T, I_r]
        y = torch.matmul(act, down)  # [E_L, T, H]
        weights = affinities.to(torch.float32).transpose(0, 1).unsqueeze(-1)  # [E_L, T, 1]
        return (y.float() * weights).sum(dim=0).to(self.dtype)

    def _forward_decode_fused(self, hidden_states: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """The whole decode block but the all-reduce in ``kernels/moe_decode_fused.py``.

        ``QWEN3_5_DECODE_FUSED=0`` falls back to the torch router + hit kernels.
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.moe_decode_fused import moe_decode_fused

        out = wrap_nki(moe_decode_fused)[get_logical_nc_config()](
            hidden_states,
            gamma.contiguous(),
            self.router_local_first_weight,
            self.experts_gate_up_weight,
            self.experts_down_weight,
            self.experts_gate_up_scale,
            self.experts_down_scale,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
            self.shared_expert_gate_weight,
            top_k=self.top_k,
            eps=self.eps,
        )
        return self._combine(out, is_prefill=False)

    def _use_hits(self, num_tokens: int) -> bool:
        """Hit kernels under EP, or for top-k above the fused router's limit.

        ``moe_block_tkg`` is all-expert under EP and its router stops at top-8,
        so 397B-A17B (EP 8, top-10) otherwise reads all 64 local experts of every
        layer at every step. ``QWEN3_5_DECODE_HITS=0`` turns this off.
        """
        if os.environ.get("QWEN3_5_DECODE_HITS", "1") == "0":
            return False
        return num_tokens <= HITS_MAX_TOKENS and (
            self.ep_degree > 1 or self.top_k > MAX_KERNEL_TOP_K
        )

    def _forward_decode_hits(self, hidden_states: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        """Decode over only this rank's routed experts (``kernels/moe_tkg_hits*.py``).

        One token: the top-k slots whose expert is local are packed first and
        ``moe_tkg_hits`` loops over their count. More tokens: the local experts
        any token routed to are packed first, with their affinity columns, and
        ``moe_tkg_hits_batch`` reads each once for the whole batch.
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.moe_tkg_hits import moe_tkg_hits
        from .kernels.moe_tkg_hits_batch import moe_tkg_hits_batch

        normed = norm(hidden_states)
        logits = normed.float() @ self.router_weight.float().T  # [T, E]
        probs = torch.softmax(logits, dim=-1)
        top_values, top_index = torch.topk(probs, self.top_k, dim=-1)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True)
        affinities = torch.zeros_like(probs).scatter(1, top_index, top_values)

        e_l = self.num_local_experts
        device = normed.device
        local_aff = NF.get_local_expert_affinities(
            affinities, self._local_expert_indices(device)
        ).to(torch.float32)  # [T, E_L]
        base = self._ep_rank_tensor(device).to(torch.long).reshape(1, 1) * e_l
        local_idx = top_index.to(torch.long) - base  # local if in [0, E_L)
        scales = {}
        if self.fp8:
            scales = dict(
                expert_gate_up_weights_scale=self.experts_gate_up_scale,
                expert_down_weights_scale=self.experts_down_scale,
            )
        grid = get_logical_nc_config()
        if normed.shape[0] == 1:
            valid = (local_idx >= 0) & (local_idx < e_l)
            perm = _pack_first_permutation(valid)  # [1, K, K]
            ids = torch.where(valid, local_idx, 0).to(torch.float32)
            packed = (ids.unsqueeze(-1) * perm).sum(dim=1)  # [1, K], local hits first
            out = wrap_nki(moe_tkg_hits)[grid](
                hidden_input=normed,
                expert_gate_up_weights=self.experts_gate_up_weight,
                expert_down_weights=self.experts_down_weight,
                expert_affinities=local_aff,
                expert_index=packed.to(torch.int32),
                num_hits=valid.sum(dim=1, keepdim=True, dtype=torch.int32),
                activation_fn=ActFnType.SiLU,
                **scales,
            )
        else:
            expert = torch.arange(e_l, device=device, dtype=torch.long)
            hit = (local_idx.unsqueeze(-1) == expert.view(1, 1, e_l)).any(dim=1).any(dim=0)
            perm = _pack_first_permutation(hit)  # [E_L, E_L]
            order = (expert.to(torch.float32).unsqueeze(-1) * perm).sum(dim=0)  # hit experts first
            out = wrap_nki(moe_tkg_hits_batch)[grid](
                hidden_input=normed,
                expert_gate_up_weights=self.experts_gate_up_weight,
                expert_down_weights=self.experts_down_weight,
                expert_affinities=local_aff @ perm,  # columns in the same order
                expert_index=order.view(1, e_l).to(torch.int32),
                num_hits=hit.sum(dtype=torch.int32).view(1, 1),
                activation_fn=ActFnType.SiLU,
                **scales,
            )
        out = out.to(self.dtype) + self._shared_expert(normed)
        return self._combine(out, is_prefill=False)

    def _forward_decode_unfused(
        self,
        hidden_states: torch.Tensor,
        norm: nn.Module,
        rank_id: torch.Tensor | None,
    ) -> torch.Tensor:
        """Decode for top-k > 8 (397B-A17B routes top-10): router in torch, experts in ``moe_tkg``.

        ``moe_block_tkg`` fuses the router through ``nkilib``'s ``router_topk``,
        which asserts ``K <= 8`` (its top-k is built from 8-wide DVE passes). The
        router is a ``[T, H] x [H, E]`` matmul at decode sizes, so it runs in
        torch here -- softmax over every expert, top-k, renormalise, as
        ``Qwen3_5MoeTopKRouter`` does -- and the experts still go through the
        ``moe_tkg`` kernel, on the full ``[T, E]`` affinities with the unselected
        experts masked, the same call ``NF.router``'s torch fallback feeds in
        prefill.
        """
        normed = norm(hidden_states)
        logits = normed.float() @ self.router_weight.float().T  # [T, E]
        probs = torch.softmax(logits, dim=-1)
        top_values, top_index = torch.topk(probs, self.top_k, dim=-1)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True)
        affinities = torch.zeros_like(probs).scatter(1, top_index, top_values)

        # This rank's experts' affinities, gathered here (by the traced EP rank,
        # see ``_ep_rank_tensor``) rather than sliced by the kernel from
        # ``rank_id``. On the native route the kernel's rank_id slice of the
        # [T, E] affinities (512 experts, 64 local under EP=8) faults with
        # "scatter/gather (indirect memory copy via scalar DGE) out-of-bound
        # access" in the decode graph, on every rank. Unselected experts already
        # carry affinity 0 (the scatter above), so no mask is needed.
        local_affinities = NF.get_local_expert_affinities(
            affinities, self._local_expert_indices(normed.device)
        )
        out = NF.moe_tkg(
            hidden_input=normed,
            expert_gate_up_weights=self.experts_gate_up_weight,
            expert_down_weights=self.experts_down_weight,
            expert_gate_up_weights_scale=self.experts_gate_up_scale if self.fp8 else None,
            expert_down_weights_scale=self.experts_down_scale if self.fp8 else None,
            expert_affinities=local_affinities.contiguous().to(self.dtype),
            expert_index=top_index.to(torch.int32),
            # The kernel only takes rank_id on the all-expert path, and under EP
            # (the only way 397B-A17B fits) that path is mandatory. The slice
            # above is already local, so its offset is 0.
            is_all_expert=True,
            rank_id=torch.zeros((1, 1), dtype=torch.int32, device=normed.device),
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
        )
        out = out + self._shared_expert(normed)
        return self._combine(out, is_prefill=False)


__all__ = ["BLOCK_SIZE", "Qwen3_5SparseMoeBlock"]
