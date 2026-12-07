# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
DeepSeek-V4 BF16 Implementation (native route)
==============================================

Implementation of DeepSeek-V4 (for example ``deepseek-ai/DeepSeek-V4-Flash-0731``)
for the Neuron native ``torch.compile`` route.

The checkpoint stores FP8 attention and shared-expert weights and FP4 routed
experts. The loaders in ``weights.py`` dequantize each weight once at load
time into BF16. The forward pass never dequantizes.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    DeepSeek-V4-specific code.

ARCHITECTURE (per decoder layer):
  - Manifold-constrained hyper-connections (mHC): the residual is
    ``hc_mult`` parallel streams. One HC module collapses the streams before
    the attention, and one HC module collapses them before the MoE.
  - Hybrid attention: shared-KV multi-query attention (1 KV head, head_dim 512)
    with a 128-token sliding window and a per-head sink. A CSA layer (ratio 4)
    or an HCA layer (ratio 128) also attends to compressed KV entries.
  - MoE: 256 routed experts (top 6, sqrt-softplus scores) and one shared
    expert. The first ``num_hash_layers`` layers route with a token-id table.

PARALLELISM SHARDING (TP = tensor_parallel_size, EP = expert parallel degree):
  - Attention heads: each rank owns ``64 // TP`` heads, so TP must divide 64.
    At TP 64 each rank owns one head and one o_lora block of its output
    group.
  - The low-rank query projection, the KV projection, the compressor and the
    indexer are replicated. They are small.
  - Routed experts: each EP rank owns ``256 // EP`` experts. The expert
    intermediate dimension is split across the ``TP // EP`` ranks of an EP
    partition.
  - Shared expert: the intermediate dimension is split across all TP ranks.
  - One fp32 TP all-reduce combines the attention output, and one combines
    the MoE output.

There is no sequence parallelism. Every rank processes every token. Prefill
and decode use the same graph code. The attention reads the full paged
context of each request from the KV cache.

KV CACHE:
  - ``layers.{i}.attn``: one 512-wide vector per token (the post-norm,
    post-RoPE shared K=V).
  - ``layers.{i}.attn.compressor`` (CSA and HCA layers): the raw compressor
    projections ``[kv | gate]`` per token. The attention computes the
    compressed entries from this cache at each step.

LIMITS:
  - The Lightning Indexer selects the top ``index_topk`` compressed CSA
    entries. When the context has at most ``4 * index_topk`` tokens (2048 for
    V4-Flash), the selection keeps every causal entry, and the indexer has no
    effect on the output. The factory refuses a longer max_model_len. The
    model loads the indexer weights, but the forward pass does not use them.
  - Prefix caching must be off. The attention finds the request of each token
    from its KV-cache block, and a shared block has more than one request.
  - The checkpoint's multi-token-prediction modules (``mtp.*`` keys) are not
    loaded: speculative decoding is not supported.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron import envs
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import DeepseekV4Config, compute_inv_freq
from .weights import (
    dequant_loader,
    plain_loader,
    read_dequantized,
    stacked_dequant_loader,
)

logger = logging.getLogger(__name__)

# The block that ``paged_slot_indices`` gives a pad slot. vLLM never assigns
# it to a request.
_NULL_BLOCK_ID = 0


# =============================================================================
# Section 1: Parallel layout helpers
# >>> PARALLELISM <<<
# =============================================================================


def _tp_info() -> tuple[object, int, int]:
    tp_group = get_tp_group()
    return tp_group, tp_group.world_size, tp_group.rank_in_group


def _ep_info(tp_size: int, tp_rank: int) -> tuple[int, int, int, int]:
    """Return ``(ep_degree, ep_rank, ep_tp_size, ep_tp_rank)`` for this rank."""
    from vllm_neuron.parallel.neuron_parallel_state import (
        get_neuron_ep_degree,
        get_neuron_ep_rank,
        get_neuron_ep_tp_group,
    )

    ep_degree = get_neuron_ep_degree()
    if ep_degree <= 1:
        return 1, 0, tp_size, tp_rank
    ep_tp_group = get_neuron_ep_tp_group()
    return (
        ep_degree,
        get_neuron_ep_rank(),
        ep_tp_group.world_size,
        ep_tp_group.rank_in_group,
    )


def _ep_rank_tensor(ep_degree: int, device: torch.device) -> torch.Tensor:
    """Return the EP rank as a (1,) int32 graph input.

    A Python-int rank makes one graph for each rank. The stamped
    ``rank_in_group_tensor`` keeps one graph for all ranks (SPMD).
    """
    if ep_degree <= 1:
        return torch.zeros(1, dtype=torch.int32, device=device)
    from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

    return get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)


class AttentionLayout:
    """Head and output-projection split of one attention layer on one rank.

    <-- MODEL-SPECIFIC: 64 query heads, 8 output groups of 8 heads, o_lora 1024.

    The tensor parallel size must divide the head count. A rank owns the heads
    ``[head_base, head_base + num_heads)``. When it owns fewer heads than one
    output group has, it owns a part of that group.
    """

    def __init__(self, config: DeepseekV4Config, tp_size: int, tp_rank: int):
        heads = config.num_attention_heads
        if heads % tp_size:
            raise ValueError(
                f"Tensor parallel size {tp_size} does not divide {heads} "
                "attention heads. Use a divisor of the head count."
            )
        self.heads_per_group = heads // config.o_groups
        self.num_heads = heads // tp_size
        self.head_base = tp_rank * self.num_heads
        self.rows = config.o_lora_rank
        if self.num_heads >= self.heads_per_group:
            self.num_groups = self.num_heads // self.heads_per_group
            self.heads_in_group = self.heads_per_group
        else:
            self.num_groups = 1
            self.heads_in_group = self.num_heads
        self.o_lora_rank = config.o_lora_rank
        self.head_dim = config.head_dim

    def group_slices(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Return the (wo_a rows, wo_a cols) of each local output group."""
        out = []
        for gi in range(self.num_groups):
            first_head = self.head_base + gi * self.heads_in_group
            group = first_head // self.heads_per_group
            j0 = first_head % self.heads_per_group
            row0 = group * self.o_lora_rank
            col0 = j0 * self.head_dim
            out.append(
                (
                    (row0, row0 + self.rows),
                    (col0, col0 + self.heads_in_group * self.head_dim),
                )
            )
        return out


def _grouped_loader(
    dtype: torch.dtype,
    ranges: list[tuple[tuple[int, int] | None, tuple[int, int] | None]],
) -> SafetensorsWeightLoader:
    """Read several (rows, cols) ranges of one weight and stack them on dim 0."""

    def transform(slices, rank):
        scale = slices[1] if len(slices) > 1 else None
        parts = [
            read_dequantized(slices[0], scale, rows=r, cols=c).to(dtype)
            for r, c in ranges
        ]
        return torch.stack(parts, dim=0)

    return SafetensorsWeightLoader(transform)


# =============================================================================
# Section 2: Norms, RoPE and hyper-connections
# <-- MODEL-SPECIFIC
# =============================================================================


class DeepseekV4RMSNorm(nn.Module):
    """RMSNorm with an fp32 weight.

    The HF reference keeps the weight in fp32. The output keeps the input
    dtype.
    """

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * h.to(dtype)).to(dtype)


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


def rope_tables(
    positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the interleaved RoPE to the trailing rope channels of ``x``.

    ``cos`` and ``sin`` have ``rope_dim // 2`` entries in the last dim and
    must broadcast to ``x[..., :rope_dim // 2]``.
    """
    cos = cos.repeat_interleave(2, dim=-1)
    sin = sin.repeat_interleave(2, dim=-1)
    rope_dim = cos.shape[-1]
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    rotated = torch.stack((-rope[..., 1::2], rope[..., 0::2]), dim=-1).flatten(-2)
    out = (rope.float() * cos + rotated.float() * sin).to(x.dtype)
    return torch.cat([nope, out], dim=-1)


class Weight(nn.Module):
    """Holder of one linear weight ``[out, in]``, so the name ends in ``.weight``."""

    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def hyper_connection(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the mHC ``(post, comb, collapsed)`` for streams ``[T, hc, H]``."""
    hc = hc_mult
    flat = unweighted_rms_norm(streams.flatten(start_dim=1).float(), norm_eps)
    mixes = F.linear(flat, fn.float())
    pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = base.float().split([hc, hc, hc * hc])
    scale = scale.float()

    pre = torch.sigmoid(pre_w * scale[0] + pre_b) + hc_eps
    post = 2 * torch.sigmoid(post_w * scale[1] + post_b)
    comb = comb_w.view(-1, hc, hc) * scale[2] + comb_b.view(hc, hc)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = (pre.unsqueeze(-1) * streams).sum(dim=1).to(streams.dtype)
    return post, comb, collapsed


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (head split, fp32 all-reduce) + MODEL-SPECIFIC
# =============================================================================


class DeepseekV4Compressor(nn.Module):
    """Compressor weights (``ape``, ``norm``, ``wgate``, ``wkv``).

    ``overlap`` is True for a CSA compressor. A CSA projection gives two
    series (Ca and Cb) of ``head_dim`` features each.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        ratio: int,
        overlap: bool,
        eps: float,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.ratio = ratio
        self.head_dim = head_dim
        self.overlap = overlap
        width = (2 if overlap else 1) * head_dim
        self.width = width
        self.ape = nn.Parameter(torch.empty(ratio, width, dtype=torch.float32))
        self.norm = DeepseekV4RMSNorm(head_dim, eps)
        self.wgate = Weight(width, hidden_size, dtype)
        self.wkv = Weight(width, hidden_size, dtype)

    def compress(
        self, raw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Compress the raw cache ``[B, S, 2 * width]`` into ``[B, S // ratio, hd]``.

        ``S`` must be a multiple of ``ratio``. ``cos`` and ``sin`` hold the
        RoPE values at the window start positions ``w * ratio``.
        """
        b, s, _ = raw.shape
        r, w, hd = self.ratio, self.width, self.head_dim
        n = s // r
        kv = raw[..., :w].reshape(b, n, r, w)
        gate = raw[..., w:].reshape(b, n, r, w) + self.ape
        if self.overlap:
            # Entry n mixes the Ca series of window n-1 with the Cb series of
            # window n. Window 0 has no Ca part: zero kv and -inf gate.
            prev_kv = torch.cat(
                [torch.zeros_like(kv[:, :1, :, :hd]), kv[:, :-1, :, :hd]], dim=1
            )
            prev_gate = torch.cat(
                [
                    torch.full_like(gate[:, :1, :, :hd], float("-inf")),
                    gate[:, :-1, :, :hd],
                ],
                dim=1,
            )
            kv = torch.cat([prev_kv, kv[..., hd:]], dim=2)
            gate = torch.cat([prev_gate, gate[..., hd:]], dim=2)
        weights = gate.softmax(dim=2, dtype=torch.float32).to(kv.dtype)
        compressed = self.norm((kv * weights).sum(dim=2))
        return apply_rope(compressed, cos.unsqueeze(0), sin.unsqueeze(0))


class DeepseekV4Indexer(nn.Module):
    """Lightning Indexer weights.

    The model loads these weights, so every checkpoint weight of the decoder
    layers has a parameter. The forward pass does not use them: in the
    supported context length the indexer selects every causal entry (see the
    module docstring).
    """

    def __init__(self, config: DeepseekV4Config, ratio: int, dtype: torch.dtype):
        super().__init__()
        self.compressor = DeepseekV4Compressor(
            config.hidden_size,
            config.index_head_dim,
            ratio,
            overlap=True,
            eps=config.rms_norm_eps,
            dtype=dtype,
        )
        self.weights_proj = Weight(config.index_n_heads, config.hidden_size, dtype)
        self.wq_b = Weight(
            config.index_n_heads * config.index_head_dim, config.q_lora_rank, dtype
        )


class DeepseekV4Attention(nn.Module):
    """Hybrid sliding-window and compressed attention.

    >>> PARALLELISM: TP <<<
    - Query heads are split across ranks (see ``AttentionLayout``).
    - The shared K=V projection and the compressor are replicated.
    - The grouped output projection gives a partial sum on each rank. One
      fp32 all-reduce combines the partial sums.

    <-- MODEL-SPECIFIC:
    - Shared-KV MQA, head_dim 512, partial interleaved RoPE (last 64 dims).
    - Per-head attention sink, de-rotation of the output with ``-sin``.
    - CSA (ratio 4, overlapping windows) or HCA (ratio 128) compressed entries.
    """

    def __init__(self, config: DeepseekV4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.sliding_window = config.sliding_window
        self.eps = config.rms_norm_eps
        self.scaling = self.head_dim**-0.5
        self.ratio = config.compress_ratios[layer_idx]
        self.cache_name = f"layers.{layer_idx}.attn"
        self.compressor_cache_name = f"layers.{layer_idx}.attn.compressor"

        # >>> PARALLELISM: TP group and head split <<<
        self.tp_group, self.world_size, self.rank = _tp_info()
        self.layout = AttentionLayout(config, self.world_size, self.rank)
        lay = self.layout
        dtype = self.dtype
        hidden = config.hidden_size

        # <-- MODEL-SPECIFIC: replicated low-rank query and shared KV projections
        self.wq_a = Weight(config.q_lora_rank, hidden, dtype)
        self.q_norm = DeepseekV4RMSNorm(config.q_lora_rank, self.eps)
        self.wq_b = Weight(lay.num_heads * self.head_dim, config.q_lora_rank, dtype)
        self.wkv = Weight(self.head_dim, hidden, dtype)
        self.kv_norm = DeepseekV4RMSNorm(self.head_dim, self.eps)
        self.attn_sink = nn.Parameter(torch.empty(lay.num_heads, dtype=torch.float32))

        # >>> PARALLELISM: grouped output projection, split by head and o_lora row <<<
        self.wo_a = Weight(1, 1, dtype)
        self.wo_a.weight = nn.Parameter(
            torch.empty(
                lay.num_groups,
                lay.rows,
                lay.heads_in_group * self.head_dim,
                dtype=dtype,
            )
        )
        self.wo_b = Weight(1, 1, dtype)
        self.wo_b.weight = nn.Parameter(
            torch.empty(lay.num_groups, hidden, lay.rows, dtype=dtype)
        )

        if self.ratio:
            self.compressor = DeepseekV4Compressor(
                hidden,
                self.head_dim,
                self.ratio,
                overlap=self.ratio == 4,
                eps=self.eps,
                dtype=dtype,
            )
            if self.ratio == 4:
                self.indexer = DeepseekV4Indexer(config, self.ratio, dtype)
        else:
            self.compressor = None

        self.cache = None
        self.compressor_cache = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        lay = self.layout
        dtype = self.dtype
        hb, hl, hd = lay.head_base, lay.num_heads, self.head_dim
        set_weight_loader(
            self.wq_b.weight,
            dequant_loader(dtype, rows_fn=lambda r: (hb * hd, (hb + hl) * hd)),
        )
        set_weight_loader(
            self.attn_sink,
            plain_loader(torch.float32, index_fn=lambda r: slice(hb, hb + hl)),
        )
        groups = lay.group_slices()
        set_weight_loader(self.wo_a.weight, _grouped_loader(dtype, groups))
        set_weight_loader(
            self.wo_b.weight,
            _grouped_loader(dtype, [(None, rows) for rows, _ in groups]),
        )

    def kv_specs(self) -> list[LayerSpec]:
        specs = [
            LayerSpec(
                name=self.cache_name,
                num_kv_heads=1,
                head_size=self.head_dim,
                dtype=self.dtype,
                key_only=True,
            )
        ]
        if self.compressor is not None:
            specs.append(
                LayerSpec(
                    name=self.compressor_cache_name,
                    num_kv_heads=1,
                    head_size=2 * self.compressor.width,
                    dtype=self.dtype,
                    key_only=True,
                )
            )
        return specs

    @staticmethod
    def _write(cache: torch.Tensor, values: torch.Tensor, meta: dict) -> None:
        block_size = meta["block_size"]
        blocks, offsets = paged_slot_indices(
            meta["slot_mapping"], block_size, cache.shape[0]
        )
        heads = torch.zeros_like(blocks)
        cache.index_put_((blocks, heads, offsets), values.to(cache.dtype))

    @staticmethod
    def _gather(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
        b, nb = block_table.shape
        g = cache[block_table.to(torch.long)]  # [B, nb, 1, bs, W]
        return g.reshape(b, nb * cache.shape[2], cache.shape[3])

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        rope: dict,
        token_req: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        lay = self.layout
        t = x.shape[0]
        hl, hd = lay.num_heads, self.head_dim
        meta = attn_metadata[self.cache_name]
        cos, sin = rope["main"] if self.ratio == 0 else rope["compress"]

        # -- Step 1: query and shared K=V -------------------------------------
        q_res = self.q_norm(self.wq_a(x))
        q = self.wq_b(q_res).view(t, hl, hd)
        q = unweighted_rms_norm(q, self.eps)
        q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        kv = apply_rope(self.kv_norm(self.wkv(x)), cos, sin)

        # -- Step 2: write the caches and gather the paged context ------------
        self._write(self.cache, kv, meta)
        block_table = meta["block_table_tensor"]
        keys = self._gather(self.cache, block_table)  # [B, S, hd]
        b, s, _ = keys.shape

        # A request sees context positions up to its largest query position.
        # Zero the positions after it: they can hold uninitialized memory, and
        # 0 * NaN in the value product is NaN.
        pos = positions.to(torch.int64)
        req_pos = torch.where(token_req, pos.unsqueeze(1), -1)  # [T, B]
        max_pos = req_pos.amax(dim=0)  # [B]
        ctx = torch.arange(s, device=x.device)
        ctx_valid = ctx.unsqueeze(0) <= max_pos.unsqueeze(1)  # [B, S]
        keys = torch.where(ctx_valid.unsqueeze(-1), keys, 0)

        # -- Step 3: masks (sliding window and compressed causality) ----------
        p = pos.view(t, 1, 1)
        j = ctx.view(1, 1, s)
        main_mask = (
            token_req.unsqueeze(-1) & (j <= p) & (j > p - self.sliding_window)
        ).reshape(t, b * s)
        values = keys.reshape(b * s, hd)
        mask = main_mask

        if self.compressor is not None:
            ratio = self.ratio
            comp = self.compressor
            raw_new = torch.cat([comp.wkv(x), comp.wgate(x)], dim=-1)
            cmeta = attn_metadata[self.compressor_cache_name]
            self._write(self.compressor_cache, raw_new, cmeta)
            raw = self._gather(self.compressor_cache, cmeta["block_table_tensor"])
            raw = torch.where(ctx_valid.unsqueeze(-1), raw, 0)
            pad = (-s) % ratio
            if pad:
                raw = F.pad(raw, (0, 0, 0, pad))
            n = (s + pad) // ratio
            win = torch.arange(n, device=x.device)
            c_cos, c_sin = rope_tables(win * ratio, rope["compress_inv_freq"], x.dtype)
            compressed = comp.compress(raw, c_cos, c_sin)  # [B, n, hd]
            comp_mask = (
                token_req.unsqueeze(-1)
                & (win.view(1, 1, n) < torch.div(p + 1, ratio, rounding_mode="floor"))
            ).reshape(t, b * n)
            values = torch.cat([values, compressed.reshape(b * n, hd)], dim=0)
            mask = torch.cat([main_mask, comp_mask], dim=-1)

        # -- Step 4: attention with sinks (fp32 scores) ------------------------
        scores = torch.einsum("thd,kd->thk", q.float(), values.float()) * self.scaling
        scores = torch.where(mask.unsqueeze(1), scores, float("-inf"))
        sink = self.attn_sink.float().view(1, hl, 1).expand(t, hl, 1)
        logits = torch.cat([scores, sink], dim=-1)
        logits = logits - logits.amax(dim=-1, keepdim=True)
        probs = torch.softmax(logits, dim=-1)[..., :-1].to(values.dtype)
        out = torch.einsum("thk,kd->thd", probs, values)  # [T, hl, hd]

        # <-- MODEL-SPECIFIC: K=V carries RoPE. Undo it on the output.
        out = apply_rope(out, cos.unsqueeze(1), -sin.unsqueeze(1))

        # -- Step 5: grouped output projection (partial sum on this rank) -----
        grouped = out.reshape(t, lay.num_groups, lay.heads_in_group * hd)
        o_a = torch.einsum("tgk,grk->tgr", grouped.float(), self.wo_a.weight.float())
        partial = torch.einsum("tgr,ghr->th", o_a, self.wo_b.weight.float())

        # >>> PARALLELISM: fp32 all-reduce over TP <<<
        if self.world_size > 1:
            partial = self.tp_group.all_reduce(partial)
        return partial.to(self.dtype)


# =============================================================================
# Section 4: MoE
# Mixed: PARALLELISM (EP experts, TP shared expert) + MODEL-SPECIFIC (routing)
# =============================================================================


class DeepseekV4Gate(nn.Module):
    """Router weights. A hash layer has ``tid2eid``. A top-k layer has ``bias``."""

    def __init__(self, config: DeepseekV4Config, is_hash: bool):
        super().__init__()
        self.is_hash = is_hash
        self.weight = nn.Parameter(
            torch.empty(
                config.n_routed_experts, config.hidden_size, dtype=torch.float32
            )
        )
        if is_hash:
            self.tid2eid = nn.Parameter(
                torch.empty(
                    config.vocab_size, config.num_experts_per_tok, dtype=torch.int32
                ),
                requires_grad=False,
            )
        else:
            self.bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32)
            )


class DeepseekV4Experts(nn.Module):
    """Local routed experts, stacked ``[L, ...]``."""

    def __init__(self, num_local: int, inter: int, hidden: int, dtype: torch.dtype):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(num_local, inter, hidden, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(num_local, hidden, inter, dtype=dtype))
        self.w3 = nn.Parameter(torch.empty(num_local, inter, hidden, dtype=dtype))


class DeepseekV4SharedExpert(nn.Module):
    def __init__(self, inter: int, hidden: int, dtype: torch.dtype):
        super().__init__()
        self.w1 = Weight(inter, hidden, dtype)
        self.w2 = Weight(hidden, inter, dtype)
        self.w3 = Weight(inter, hidden, dtype)


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def route_tokens(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor | None,
    tid2eid: torch.Tensor | None,
    input_ids: torch.Tensor,
    top_k: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the expert indices and the routing weights for each token, in fp32.

    A hash layer reads the indices from ``tid2eid``. A top-k layer selects them
    from the scores plus ``bias``. The weights always come from the scores.
    """
    logits = F.linear(x.float(), gate_weight.float())
    scores = F.softplus(logits).sqrt()
    if tid2eid is not None:
        indices = tid2eid[input_ids.to(torch.long)].to(torch.long)
    else:
        indices = torch.topk(scores + bias.float(), top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * scaling
    return indices, weights


class DeepseekV4MoE(nn.Module):
    """Routed experts plus one shared expert.

    >>> PARALLELISM <<<
    - EP: this rank owns the experts ``[ep_rank * L, (ep_rank + 1) * L)``.
      The local expert ids come from the stamped EP rank tensor (SPMD).
    - The expert intermediate dim is split across the ranks of the EP
      partition. The shared expert intermediate dim is split across TP.
    - The return value is the fp32 partial sum of this rank. The caller
      all-reduces it.

    <-- MODEL-SPECIFIC: sqrt-softplus scores, hash or bias-corrected top-k
    selection, normalized weights times ``routed_scaling_factor``, clamped
    SwiGLU.
    """

    def __init__(self, config: DeepseekV4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.dtype = config.torch_dtype
        self.is_hash = layer_idx < config.num_hash_layers
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.limit = config.swiglu_limit
        self.scaling = config.routed_scaling_factor
        hidden = config.hidden_size
        inter = config.moe_intermediate_size

        # >>> PARALLELISM: EP and TP layout <<<
        _, tp_size, tp_rank = _tp_info()
        self.ep_degree, self.ep_rank, ep_tp_size, ep_tp_rank = _ep_info(
            tp_size, tp_rank
        )
        if self.num_experts % self.ep_degree:
            raise ValueError(
                f"Expert parallel degree {self.ep_degree} does not divide "
                f"{self.num_experts} routed experts. Use a divisor of the expert "
                "count."
            )
        if inter % ep_tp_size or (inter // ep_tp_size) % 2:
            raise ValueError(
                f"Expert intermediate size {inter} does not split into an even "
                f"slice for {ep_tp_size} ranks of each EP partition. Increase the "
                "expert parallel degree."
            )
        if inter % tp_size:
            raise ValueError(
                f"Shared expert intermediate size {inter} does not divide by the "
                f"tensor parallel size {tp_size}. Use a divisor of {inter}."
            )
        self.num_local = self.num_experts // self.ep_degree
        self.local_experts = list(
            range(self.ep_rank * self.num_local, (self.ep_rank + 1) * self.num_local)
        )
        expert_inter = inter // ep_tp_size
        shared_inter = inter // tp_size

        self.gate = DeepseekV4Gate(config, self.is_hash)
        self.experts = DeepseekV4Experts(
            self.num_local, expert_inter, hidden, self.dtype
        )
        self.shared_experts = DeepseekV4SharedExpert(shared_inter, hidden, self.dtype)

        # >>> PARALLELISM: weight loaders <<<
        e0 = ep_tp_rank * expert_inter
        s0 = tp_rank * shared_inter
        dtype = self.dtype
        self._expert_ranges = {
            "w1": ((e0, e0 + expert_inter), None),
            "w3": ((e0, e0 + expert_inter), None),
            "w2": (None, (e0, e0 + expert_inter)),
        }
        self.set_expert_loaders(with_scale=True)
        set_weight_loader(
            self.shared_experts.w1.weight,
            dequant_loader(dtype, rows_fn=lambda r: (s0, s0 + shared_inter)),
        )
        set_weight_loader(
            self.shared_experts.w3.weight,
            dequant_loader(dtype, rows_fn=lambda r: (s0, s0 + shared_inter)),
        )
        set_weight_loader(
            self.shared_experts.w2.weight,
            dequant_loader(dtype, cols_fn=lambda r: (s0, s0 + shared_inter)),
        )

    def set_expert_loaders(self, with_scale: bool) -> None:
        """Attach the routed-expert loaders. ``with_scale`` selects key pairs."""
        for name, (rows, cols) in self._expert_ranges.items():
            set_weight_loader(
                getattr(self.experts, name),
                stacked_dequant_loader(
                    self.dtype,
                    rows_fn=(lambda r, v=rows: v) if rows else None,
                    cols_fn=(lambda r, v=cols: v) if cols else None,
                    with_scale=with_scale,
                ),
            )

    def expert_keys(self, prefix: str, name: str, with_scale: bool) -> list[str]:
        keys = []
        for e in self.local_experts:
            keys.append(f"{prefix}.experts.{e}.{name}.weight")
            if with_scale:
                keys.append(f"{prefix}.experts.{e}.{name}.scale")
        return keys

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]

        # -- Routing (fp32) ---------------------------------------------------
        indices, weights = route_tokens(
            x,
            self.gate.weight,
            None if self.is_hash else self.gate.bias,
            self.gate.tid2eid if self.is_hash else None,
            input_ids,
            self.top_k,
            self.scaling,
        )
        dense = torch.zeros(t, self.num_experts, dtype=torch.float32, device=x.device)
        dense = dense.scatter_add(1, indices, weights)

        # >>> PARALLELISM: local expert ids from the EP rank tensor (SPMD) <<<
        ep_rank = _ep_rank_tensor(self.ep_degree, x.device).to(torch.long)
        local_ids = ep_rank * self.num_local + torch.arange(
            self.num_local, device=x.device
        )
        local_weights = dense.index_select(1, local_ids)  # [T, L]

        # -- Routed experts (every local expert on every token) ---------------
        gate = torch.einsum("th,lih->tli", x, self.experts.w1).float()
        up = torch.einsum("th,lih->tli", x, self.experts.w3).float()
        act = swiglu(gate, up, self.limit).to(self.dtype)
        down = torch.einsum("tli,lhi->tlh", act, self.experts.w2).float()
        routed = (down * local_weights.unsqueeze(-1)).sum(dim=1)

        # -- Shared expert (TP-sharded intermediate) --------------------------
        sh = self.shared_experts
        act = swiglu(sh.w1(x).float(), sh.w3(x).float(), self.limit).to(self.dtype)
        shared = sh.w2(act).float()
        return routed + shared


# =============================================================================
# Section 5: Decoder layer and backbone
# =============================================================================


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(self, config: DeepseekV4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.tp_group, self.world_size, _ = _tp_info()
        hc = config.hc_mult
        mix = (2 + hc) * hc
        flat = hc * config.hidden_size
        self.attn_norm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = DeepseekV4Attention(config, layer_idx)
        self.ffn = DeepseekV4MoE(config, layer_idx)
        f32 = torch.float32
        self.hc_attn_fn = nn.Parameter(torch.empty(mix, flat, dtype=f32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix, dtype=f32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=f32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix, flat, dtype=f32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix, dtype=f32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=f32))

    def _hc(self, streams, fn, base, scale):
        c = self.config
        return hyper_connection(
            streams,
            fn,
            base,
            scale,
            c.hc_mult,
            c.hc_sinkhorn_iters,
            c.hc_eps,
            c.rms_norm_eps,
        )

    def forward(
        self,
        streams: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rope: dict,
        token_req: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        dtype = streams.dtype
        post, comb, collapsed = self._hc(
            streams, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale
        )
        attn_out = self.attn(
            self.attn_norm(collapsed), positions, rope, token_req, attn_metadata
        )
        streams = post.to(dtype).unsqueeze(-1) * attn_out.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), streams
        )

        post, comb, collapsed = self._hc(
            streams, self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale
        )
        moe_out = self.ffn(self.ffn_norm(collapsed), input_ids)
        # >>> PARALLELISM: fp32 all-reduce over TP <<<
        if self.world_size > 1:
            moe_out = self.tp_group.all_reduce(moe_out)
        moe_out = moe_out.to(dtype)
        return post.to(dtype).unsqueeze(-1) * moe_out.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), streams
        )


def token_request_map(meta: dict, num_tokens: int, num_blocks: int) -> torch.Tensor:
    """Return the ``[T, B]`` bool map of each token to its request.

    The map finds the KV-cache block of each token in the block table of each
    request. ``paged_slot_indices`` sends a pad slot (``PAD_SLOT_ID`` -1) and
    a slot outside the cache to the null block 0, and the null block matches
    no request.

    Args:
        meta: The attention metadata of one cache (``slot_mapping``,
            ``block_size`` and ``block_table_tensor``).
        num_tokens: The number of tokens ``T`` of the step.
        num_blocks: The number of blocks of the cache.

    Returns:
        A ``[T, B]`` bool tensor. Entry ``(t, b)`` is True when token ``t``
        belongs to request ``b``.

    Example:
        >>> meta = {"slot_mapping": torch.tensor([4, 5, -1]), "block_size": 4,
        ...     "block_table_tensor": torch.tensor([[1, 0]])}
        >>> token_request_map(meta, 3, 4)
        tensor([[ True],
                [ True],
                [False]])
    """
    slots = meta["slot_mapping"].to(torch.int64)
    block_table = meta["block_table_tensor"].to(torch.int64)
    blocks, _ = paged_slot_indices(slots, meta["block_size"], num_blocks)
    valid = blocks != _NULL_BLOCK_ID
    hit = (block_table.unsqueeze(0) == blocks.view(num_tokens, 1, 1)).any(dim=-1)
    return hit & valid.unsqueeze(1)


class DeepseekV4Model(nn.Module):
    def __init__(self, config: DeepseekV4Config):
        super().__init__()
        self.config = config
        self.tp_group, self.world_size, self.rank = _tp_info()

        # >>> PARALLELISM: vocab-sharded embedding <<<
        self.embed = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [DeepseekV4DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        hc = config.hc_mult
        f32 = torch.float32
        self.hc_head_fn = nn.Parameter(
            torch.empty(hc, hc * config.hidden_size, dtype=f32)
        )
        self.hc_head_base = nn.Parameter(torch.empty(hc, dtype=f32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=f32))
        self.norm = DeepseekV4RMSNorm(config.hidden_size, config.rms_norm_eps)

    def _rope(self, positions: torch.Tensor, dtype: torch.dtype) -> dict:
        c = self.config
        device = positions.device
        main_inv = compute_inv_freq(c.qk_rope_head_dim, c.rope_theta, device=device)
        comp_inv = compute_inv_freq(
            c.qk_rope_head_dim,
            c.compress_rope_theta,
            c.yarn_factor,
            c.yarn_original_max_position_embeddings,
            c.yarn_beta_fast,
            c.yarn_beta_slow,
            device=device,
        )
        return {
            "main": rope_tables(positions, main_inv, dtype),
            "compress": rope_tables(positions, comp_inv, dtype),
            "compress_inv_freq": comp_inv,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        t = input_ids.shape[0]
        if rank is None:
            rank = getattr(self.tp_group, "rank_in_group_tensor", None)
        embeds = self.embed(input_ids, scatter_tokens=False, rank=rank)
        streams = embeds.unsqueeze(1).expand(t, c.hc_mult, -1).contiguous()
        rope = self._rope(positions, embeds.dtype)
        token_req = token_request_map(
            attn_metadata["layers.0.attn"], t, self.layers[0].attn.cache.shape[0]
        )

        for layer in self.layers:
            streams = layer(
                streams, input_ids, positions, rope, token_req, attn_metadata
            )

        # <-- MODEL-SPECIFIC: HyperHead collapse, then the final norm
        flat = unweighted_rms_norm(streams.flatten(start_dim=1).float(), c.rms_norm_eps)
        mixes = F.linear(flat, self.hc_head_fn.float())
        pre = (
            torch.sigmoid(
                mixes * self.hc_head_scale.float() + self.hc_head_base.float()
            )
            + c.hc_eps
        )
        hidden = (pre.unsqueeze(-1) * streams).sum(dim=1).to(streams.dtype)
        return self.norm(hidden)


# =============================================================================
# Section 6: Language model head
# =============================================================================


class DeepseekV4ForCausalLM(nn.Module):
    """DeepSeek-V4 with a vocab-parallel LM head and optional on-device sampling."""

    def __init__(self, config: DeepseekV4Config):
        super().__init__()
        self.config = config
        self.model = DeepseekV4Model(config)
        self.tp_group, self.world_size, self.rank = _tp_info()

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: column-parallel LM head <<<
        if config.vocab_size % self.world_size:
            raise ValueError(
                f"Vocab size {config.vocab_size} does not divide by the tensor "
                f"parallel size {self.world_size}. Use a divisor of the vocab size."
            )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "DeepSeek-V4 got inputs_embeds. Supply input_ids: the model "
                "supports text input only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "DeepSeek-V4 got speculative decode metadata. Disable speculative "
                "decoding: this implementation does not support it."
            )
        positions = positions.to(torch.int32)
        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        if sampling_positions is not None:
            hidden_states = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = DeepseekV4Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for layer in self.model.layers:
            layers.extend(layer.attn.kv_specs())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.model.layers:
            attn = layer.attn
            for name in [s.name for s in attn.kv_specs()]:
                if name not in kv_caches:
                    raise RuntimeError(
                        f"KV cache for {name} is not initialized. Check that "
                        "get_kv_spec lists every cache of the model."
                    )
            attn.cache = kv_caches[attn.cache_name][0]
            if attn.compressor is not None:
                attn.compressor_cache = kv_caches[attn.compressor_cache_name][0]

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self, tensor_names: set[str]) -> dict:
        """Map each parameter name to its checkpoint key(s).

        A parameter under ``model.`` has the checkpoint key of its name without
        the ``model.`` prefix. A quantized weight also maps its ``.scale`` key.
        """
        mappings: dict = {}
        for name, _ in self.named_parameters():
            if name == "lm_head.weight":
                mappings[name] = "head.weight"
                continue
            key = name[len("model.") :] if name.startswith("model.") else name
            scale = (
                key[: -len(".weight")] + ".scale" if key.endswith(".weight") else None
            )
            if scale is not None and scale in tensor_names:
                mappings[name] = [key, scale]
            else:
                mappings[name] = key
        for i, layer in enumerate(self.model.layers):
            prefix = f"layers.{i}.ffn"
            # An unquantized checkpoint (for example a test checkpoint) has no
            # expert scale keys.
            with_scale = f"{prefix}.experts.0.w1.scale" in tensor_names
            layer.ffn.set_expert_loaders(with_scale)
            for w in ("w1", "w2", "w3"):
                mappings[f"model.{prefix}.experts.{w}"] = layer.ffn.expert_keys(
                    prefix, w, with_scale
                )
        return mappings

    def _set_default_loaders(self) -> None:
        """Give each parameter without a custom loader a dequantizing loader."""
        for _, param in self.named_parameters():
            if get_weight_loader(param).transform is not None:
                continue
            if param.dim() == 2 and param.is_floating_point():
                set_weight_loader(param, dequant_loader(param.dtype))
            else:
                set_weight_loader(param, plain_loader(param.dtype))

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and dequantize the checkpoint into the rank-local parameters."""
        self._set_default_loaders()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        mappings = self.checkpoint_mappings(checkpoint.get_tensor_names())
        if envs.VLLM_NEURON_CPU_MODE:
            result = checkpoint.load_sharded(
                self.rank, self.world_size, self, mappings, device
            )
        else:
            result = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device
            )
        state = result.state_dict
        params = dict(self.named_parameters())
        for name, tensor in state.items():
            if tensor.dtype != params[name].dtype:
                state[name] = tensor.to(params[name].dtype)
        missing = sorted(set(params) - set(state))
        if missing:
            raise RuntimeError(
                f"Checkpoint load gave no value for {len(missing)} parameters, for "
                f"example {missing[:5]}. Check the checkpoint and the key mappings."
            )
        self.load_state_dict(state, strict=False, assign=True)
