# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 text decoder for Neuron.

A hybrid stack: 18 gated-DeltaNet layers (``deltanet.py``) interleaved with 6
full-attention layers, in the pattern ``[linear, linear, linear, full] x 6``.
Every layer also has a dense SwiGLU MLP.

Three things here differ from the Qwen3-VL decoder next door, and each of them
is a silent-wrong-output hazard rather than a crash:

* **RMSNorm is zero-centred.** ``Qwen3_5RMSNorm`` scales by ``1 + weight``, not
  ``weight``, and the checkpoint's tensors are distributed around 0 accordingly.
  Using the usual form would multiply activations by roughly zero. Note the
  DeltaNet's own output norm is the *other* kind (plain ``weight``) — see
  ``Qwen3_5RMSNormGated`` upstream.
* **Attention output is gated.** ``q_proj`` emits twice the query width; per
  head it is ``[query | gate]``, and the attention output is scaled by
  ``sigmoid(gate)`` before ``o_proj``.
* **Rotary is partial and interleaved.** Only the first
  ``head_dim * partial_rotary_factor`` = 64 of each head's 256 dims are rotated;
  the rest pass through untouched. The 3 mRoPE axes are interleaved
  ``THWTHW...`` rather than laid out in chunks.

``head_dim`` is 256, above the flash-attention kernel's ``MAX_HEAD_DIM`` of 128,
so a single-shot prefill attends in torch. Chunked prefill (``kv_segment_size_buckets``,
needed for long contexts) runs nkilib's ``attention_segmented_cte``, and decode
``attention_block_tkg``; both take ``head_dim`` 256.

Model Runner V2 serves the model as a hybrid: attention layers get paged
``(k_cache, v_cache)`` ``[blocks, kv_heads, block_size, head_dim]``, and each
DeltaNet layer gets its conv and recurrent state views from the recurrent state
cache (``RecurrentLayerSpec``). Padded rows read and write vLLM's null block 0.
"""

from __future__ import annotations

import functools
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.interfaces import SupportsMRoPE
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, RecurrentLayerSpec
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import Qwen3_5Config, Qwen3_5TextConfig
from .deltanet import Qwen3_5GatedDeltaNet
from .moe import Qwen3_5SparseMoeBlock

HF_TEXT_PREFIX = "model.language_model"

logger = init_logger(__name__)

LINEAR_ATTENTION = "linear_attention"

# Query rows per block of the full-attention prefill (Qwen3_5Attention.forward_prefill).
PREFILL_ATTN_BLOCK = 2048
# Tokens per gathered KV sub-block in decode (Qwen3_5Attention.forward_decode).
_DECODE_SUB_BLOCK = 32
# Largest prefix segment of the chunked-prefill kernel (``_prefill_segment``).
_PREFILL_KV_SEGMENT = 2048
# nkilib attention_tkg's flash-attention tile (``_FA_TILE_SIZE``), used past one tile.
_DECODE_FA_TILE = 8192
# Token grid of the DeltaNet prefill checkpoints (prefix caching): the GDN
# prefill kernel's chunk (128; the torch reference's 64 divides it). A state
# saved at a multiple of it is the state a cold prefill holds there.
GDN_CHECKPOINT_ALIGNMENT = 128


def _num_prefill_checkpoints() -> int:
    """Interior prefill checkpoints per DeltaNet layer (``QWEN3_5_PREFILL_CHECKPOINT``, default 0).

    With one, vLLM saves the state at the prompt's last aligned boundary inside
    the final chunk (main's ``gdn_prefill(checkpoint_offsets=...)``). On SDK
    2.34 that gives wrong outputs even without a cache hit (397B-A17B, prefix
    caching on vs off: greedy tokens leave the top 5 within a few decode steps),
    so the default is 0: vLLM then ends a chunk at that boundary instead, and
    only chunk-end states are cached.
    """
    return int(os.environ.get("QWEN3_5_PREFILL_CHECKPOINT", "0"))

_FP8_KV = torch.float8_e4m3fn


@functools.cache
def _segmented_cte():
    """nkilib's ``attention_segmented_cte`` as a traceable op (vllm_neuron's
    ``segmented_attention`` wrapper caps ``head_dim`` at 128; the kernel takes 512)."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte

    return wrap_nki(nki.jit()(attention_segmented_cte))


def _cache_dtype() -> str:
    """vLLM's ``--kv-cache-dtype`` (``auto`` outside an engine)."""
    try:
        from vllm.config import get_current_vllm_config

        return str(get_current_vllm_config().cache_config.cache_dtype)
    except (AssertionError, AttributeError, RuntimeError):
        return "auto"


class Qwen3_5RMSNorm(nn.Module):
    """RMSNorm with a zero-centred weight: ``normalise(x) * (1 + weight)``.

    Matches ``transformers``' ``Qwen3_5RMSNorm``, including doing the scale in
    float32 before casting back — ``(x * w).to(dtype)`` rather than
    ``x.to(dtype) * w``.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (hidden_states * (1.0 + self.weight.float())).to(input_dtype)

    def scale(self) -> torch.Tensor:
        """``1 + weight``, the multiplier of a plain RMSNorm, in the weight dtype."""
        return (1.0 + self.weight.float()).to(self.weight.dtype)


class Qwen3_5RotaryEmbedding(nn.Module):
    """Partial, interleaved mRoPE.

    ``inv_freq`` is sized from ``rotary_dim`` (``head_dim *
    partial_rotary_factor``), not ``head_dim``, so ``cos``/``sin`` come back
    ``[T, rotary_dim / 2]`` and only that prefix of each head is rotated.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        dim = config.rotary_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(config.mrope_section)
        if sum(self.mrope_section) != dim // 2:
            raise ValueError(
                f"mrope_section {self.mrope_section} sums to "
                f"{sum(self.mrope_section)}, expected rotary_dim // 2 = {dim // 2}"
            )

    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``[3, T]`` (or ``[T]``) positions -> ``(cos, sin)`` of ``[T, rotary_dim/2]``."""
        if position_ids.ndim == 1:
            position_ids = position_ids[None, None, :].expand(3, 1, -1)
        elif position_ids.ndim == 2 and position_ids.shape[0] == 3:
            position_ids = position_ids.unsqueeze(1)
        else:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        freqs = (inv_freq @ position_ids[:, :, None, :].float()).transpose(2, 3)
        freqs = self.interleave_mrope(freqs, self.mrope_section)

        cos, sin = freqs.cos(), freqs.sin()
        if cos.shape[0] == 1:
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        return cos.to(dtype), sin.to(dtype)

    @staticmethod
    def interleave_mrope(freqs: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        """Reorder ``[3, ...]`` per-axis frequencies into one interleaved tensor.

        Slot ``i`` takes its frequency from axis ``i % 3`` while that axis still
        has section budget left; the leftover tail stays temporal. Written with
        ``torch.where`` rather than slice assignment so it traces cleanly.
        """
        indices = torch.arange(freqs.shape[-1], device=freqs.device, dtype=torch.int64)
        out = freqs[0]
        for axis, offset in enumerate((1, 2), start=1):
            mask = (indices % 3 == offset) & (indices < mrope_section[axis] * 3)
            out = torch.where(mask, freqs[axis], out)
        return out


def apply_partial_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the first ``2 * cos.shape[-1]`` dims of ``x``, pass the rest through.

    ``x`` is ``[heads, tokens, head_dim]`` and ``cos``/``sin`` are
    ``[tokens, rotary_dim / 2]``, doubled here to ``rotary_dim`` for the
    ``rotate_half`` convention.
    """
    rotary_dim = 2 * cos.shape[-1]
    cos = torch.cat((cos, cos), dim=-1).unsqueeze(0)
    sin = torch.cat((sin, sin), dim=-1).unsqueeze(0)
    rot, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    rotated = torch.cat((-rot[..., half:], rot[..., :half]), dim=-1)
    return torch.cat((rot * cos + rotated * sin, passthrough), dim=-1)


class Qwen3_5Attention(nn.Module):
    """Gated GQA with per-head QK norm and partial mRoPE.

    Q, K and V heads are TP-sharded. With 2 KV heads and TP=4 the KV heads are
    replicated: ranks 0-1 both hold KV head 0 (matching their Q heads 0-3) and
    ranks 2-3 hold KV head 1.

    A single-shot prefill computes attention in torch: ``head_dim`` 256 rules
    out ``NF.flash_attention``. A chunked prefill runs ``attention_segmented_cte``
    (``_prefill_chunk_kernel``). Decode runs nkilib's ``attention_block_tkg``
    (``_forward_decode_kernel``) where it applies: it fuses the QKV projection,
    q/k norm, the partial RoPE and paged attention, and handles ``head_dim`` 256;
    the gate and ``o_proj`` stay in torch.
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.scaling = config.head_dim**-0.5
        self.rotary_half = config.rotary_dim // 2

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        if max(num_heads, self.world_size) % min(num_heads, self.world_size):
            raise ValueError(
                f"num_attention_heads={num_heads} and tp_size={self.world_size} "
                f"must divide one another; neither sharding nor replication applies"
            )
        # Once the world is wider than the head count, whole query heads are
        # *replicated*: ``world_size // num_heads`` ranks each recompute the same
        # head, and the split moves into ``o_proj``, which is row-parallel over
        # ``head_dim`` and so shards to ``num_heads * head_dim // world_size``
        # rows on every rank regardless. Each of those ranks then feeds o_proj
        # only its own slice of the head's output (``_finish``), and the existing
        # tp all-reduce sums the partial products -- exactly the arithmetic a
        # narrower world does, just cut one level finer. Duplicating q/k/v/norms
        # costs a few MB per layer. 397B-A17B needs this at world_size 64: 32
        # query heads, 2 ranks each.
        self.q_replicas = max(1, self.world_size // num_heads)
        self.num_heads_per_rank = max(1, num_heads // self.world_size)
        if self.world_size >= num_kv_heads:
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // num_kv_heads
        else:
            self.num_kv_heads_per_rank = num_kv_heads // self.world_size
            self.num_kv_replicas = 1
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank

        # q_proj emits [query | gate] per head, hence the factor of two.
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        # o_proj's row count, and this rank's window into the attention output.
        # Equal to ``q_size`` unless query heads are replicated.
        self.o_size = self.q_size // self.q_replicas
        self.o_offset = (self.rank % self.q_replicas) * self.o_size

        self.q_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, 2 * self.q_size, dtype=self.dtype)
        )
        self.k_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.kv_size, dtype=self.dtype)
        )
        self.v_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.kv_size, dtype=self.dtype)
        )
        # The decode kernel's copies: q_proj's query halves in front of K and V
        # (``qkv_proj_weight``, the fused layout it takes) and its gate halves
        # (``gate_proj_weight``). The torch paths keep the separate weights: with
        # the fused one 2B's torch decode step went 7.2 -> 14.1 ms (the compiler
        # gathered V at 4x the instructions).
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.q_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.o_size, self.hidden_size, dtype=self.dtype)
        )
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)

        # Decode context gathered per request: ``max_model_len`` rounded up to 512.
        try:
            from vllm.config import get_current_vllm_config

            max_len = get_current_vllm_config().model_config.max_model_len
            self.decode_ctx_len = -(-max_len // 512) * 512
        except (AssertionError, AttributeError, RuntimeError):
            self.decode_ctx_len = None

        # Bound by ``bind_kv_cache``: [blocks, kv_heads, block_size, head_dim].
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None
        # FP8 KV cache (``--kv-cache-dtype fp8``): ``[q_k, q_v, d_k, d_v]``, the
        # quantizing (``1 / d``) and dequantizing (``d``) scales of K and V from
        # the profile of ``kv_scales.py``, set at weight load. A tensor rather
        # than Python floats, so every layer traces the same graph.
        self.kv_fp8 = _cache_dtype().startswith("fp8")
        if self.kv_fp8:
            self.kv_scale = nn.Parameter(torch.ones(4, dtype=torch.float32), requires_grad=False)

        # Each head contributes a contiguous 2 * head_dim block to q_proj, so
        # sharding its output dim by whole heads keeps query and gate together.
        q_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=2 * self.q_size,
            num_shards=self.world_size // self.q_replicas,
            is_storage_transposed=True,
        )
        if self.q_replicas > 1:
            q_loader = with_rank_override(q_loader, self.rank // self.q_replicas)
        # Replicated KV: several ranks share one KV head, so the shard index is
        # the KV head this rank's queries attend to, not the TP rank.
        kv_loader = with_rank_override(
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.kv_size,
                num_shards=max(num_kv_heads // self.num_kv_heads_per_rank, 1),
                is_storage_transposed=True,
            ),
            self.rank // self.num_kv_replicas,
        )
        nh, hd = self.num_heads_per_rank, self.head_dim

        def q_part(slices, rank, part):  # 0: query, 1: gate
            q = q_loader.load(slices[:1], rank)
            return q.view(q.shape[0], nh, 2, hd)[:, :, part].reshape(q.shape[0], nh * hd)

        set_weight_loader(
            self.qkv_proj_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: torch.cat(
                    [
                        q_part(slices, rank, 0),
                        kv_loader.load(slices[1:2], rank),
                        kv_loader.load(slices[2:3], rank),
                    ],
                    dim=1,
                )
            ),
        )
        set_weight_loader(
            self.gate_proj_weight,
            SafetensorsWeightLoader(transform=lambda slices, rank: q_part(slices, rank, 1)),
        )
        set_weight_loader(self.q_proj_weight, q_loader)
        for param in (self.k_proj_weight, self.v_proj_weight):
            set_weight_loader(param, kv_loader)
        # ``num_heads * head_dim`` rows split contiguously across the world. With
        # replicated query heads that lands each of a head's replica ranks on a
        # different ``o_size`` window of that head's rows, matching ``o_offset``.
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.o_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _qkv(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``hidden -> (q, k, v, gate)``, q/k normed and rotated.

        q, k and v come back as ``[heads, tokens, head_dim]``; ``gate`` stays
        flat at ``[tokens, q_size]`` because that is how it multiplies the
        attention output.
        """
        tokens = hidden_states.shape[0]
        hidden_states = hidden_states.to(self.dtype)

        qg = (hidden_states @ self.q_proj_weight).view(
            tokens, self.num_heads_per_rank, 2 * self.head_dim
        )
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(tokens, self.q_size)

        q = self.q_norm(q).transpose(0, 1)
        k = self.k_norm(
            (hidden_states @ self.k_proj_weight).view(
                tokens, self.num_kv_heads_per_rank, self.head_dim
            )
        ).transpose(0, 1)
        v = (
            (hidden_states @ self.v_proj_weight)
            .view(tokens, self.num_kv_heads_per_rank, self.head_dim)
            .transpose(0, 1)
        )

        return (
            apply_partial_rotary(q, cos, sin),
            apply_partial_rotary(k, cos, sin),
            v,
            gate,
        )

    def _cache_rows(self, x: torch.Tensor, which: int, keep: torch.Tensor) -> torch.Tensor:
        """``[N, head_dim]`` rows of K (``which`` 0) or V (1) in the cache dtype, zero where not ``keep``.

        An FP8 cache stores ``fp8(clamp(x * q, +-240))``; rows the decode kernel
        returns are FP8 already (it quantizes with the same scale).
        """
        cache = self.k_cache if which == 0 else self.v_cache
        if cache.dtype != _FP8_KV:
            return x.to(cache.dtype) * keep.to(cache.dtype)
        if x.dtype == _FP8_KV:  # exact through bf16
            return (x.to(self.dtype) * keep.to(self.dtype)).to(_FP8_KV)
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

        q = self.kv_scale[which] * keep.float()
        return (x.float() * q).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(_FP8_KV)

    def _from_cache(self, x: torch.Tensor, which: int) -> torch.Tensor:
        """Gathered FP8 cache values (K ``which`` 0, V 1), dequantized to float32."""
        return x.float() * self.kv_scale[2 + which]

    def _write_kv(self, k: torch.Tensor, v: torch.Tensor, metadata: dict) -> None:
        """Scatter ``[heads, tokens, head_dim]`` K/V into the paged cache.

        Padded tokens carry slot 0 or -1. They write zeros into vLLM's null
        block 0 instead: a padded *decode* row reads that block, and a gather
        reads it whole -- including the tail the softmax masks -- so it has to
        stay finite (``0 * NaN`` is NaN). Writing zeros keeps it zero.
        """
        slot_mapping = metadata["slot_mapping"]
        block_size = metadata["block_size"]
        num_tokens = slot_mapping.shape[0]
        nkh = self.num_kv_heads_per_rank
        live = slot_mapping > 0
        blocks = torch.where(live, slot_mapping // block_size, torch.zeros_like(slot_mapping))
        offsets = torch.where(live, slot_mapping % block_size, torch.zeros_like(slot_mapping))
        heads = torch.arange(nkh, dtype=torch.long, device=k.device).repeat_interleave(
            num_tokens
        )
        blocks, offsets = blocks.repeat(nkh), offsets.repeat(nkh)
        # A float multiply rather than ``torch.where`` (see DeltaNet._write_states).
        keep = live.repeat(nkh).view(-1, 1)
        k_rows = self._cache_rows(k.reshape(-1, self.head_dim), 0, keep)
        v_rows = self._cache_rows(v.reshape(-1, self.head_dim), 1, keep)
        self.k_cache.index_put_((blocks, heads, offsets), k_rows)
        self.v_cache.index_put_((blocks, heads, offsets), v_rows)

    def _finish(self, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Gate by ``sigmoid(gate)``, then the row-parallel output projection."""
        attn_output = attn_output * torch.sigmoid(gate.float()).to(attn_output.dtype)
        if self.q_replicas > 1:
            # Gate first, then narrow: the gate spans the whole (replicated) head
            # and only the product is split between the head's replica ranks.
            attn_output = attn_output.index_select(1, self._o_window(attn_output.device))
        return attn_output @ self.o_proj_weight

    def _o_window(self, device) -> torch.Tensor:
        """``[o_size]`` column indices of this rank's ``o_offset`` window.

        SPMD: from the TP group's stamped rank tensor rather than the Python-int
        ``o_offset``, which as a slice bound would be baked into the graph and
        give every rank its own graph to compile.
        """
        from vllm_neuron.parallel.neuron_parallel_state import try_get_rank_in_group_tensor

        stamped = try_get_rank_in_group_tensor(self.tp_group)
        if stamped is None:  # direct (non-SPMD) entry points, e.g. CPU tests
            offset = torch.tensor([self.o_offset], dtype=torch.int64, device=device)
        else:
            offset = (stamped.reshape(1).to(torch.int64) % self.q_replicas) * self.o_size
        return torch.arange(self.o_size, dtype=torch.int64, device=device) + offset

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        metadata = attn_metadata[self.layer_name]
        if metadata["max_query_len"] <= metadata["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, metadata
            )
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        metadata: dict,
    ) -> torch.Tensor:
        if metadata.get("cached_seq_len") is not None:
            return self.forward_prefill_chunk(hidden_states, position_embeddings, metadata)
        cos, sin = position_embeddings
        tokens = hidden_states.shape[0]
        q, k, v, gate = self._qkv(hidden_states, cos, sin)

        self._write_kv(k, v, metadata)

        k = k.repeat_interleave(self.num_kv_groups, dim=0)
        v = v.repeat_interleave(self.num_kv_groups, dim=0)

        # Flash-style: PREFILL_ATTN_BLOCK query rows against PREFILL_ATTN_BLOCK
        # keys at a time, up to the diagonal, with an online softmax across the
        # key blocks, so no tensor or reduction is wider than a block. One
        # [heads, T, T] attention fails to compile on 397B-A17B (one query head
        # per rank) at T=8448 and 9472 ("NCC_IINAR001 ... pftranspose ...
        # 'start_addr_active_channels'"), and so does a blocked version whose
        # softmax spans every key up to the diagonal; at T=2048 the plain
        # version compiles. The keys above the diagonal are skipped too.
        #
        # Every block is rank 3 ([heads, rows, keys]), which is what neuronx-cc
        # wants. ``masked_fill`` rather than ``torch.where``: the latter needs a
        # materialised full-size sentinel tensor, and at T=1024 that is an extra
        # [heads, 1024, 1024] float32 allocation the compiler did not accept.
        qf, kf = q.float(), k.float()
        outs = []
        for qs in range(0, tokens, PREFILL_ATTN_BLOCK):
            qe = min(qs + PREFILL_ATTN_BLOCK, tokens)
            qb = qf[:, qs:qe]
            m = l = acc = None
            for ks in range(0, qe, PREFILL_ATTN_BLOCK):
                ke = min(ks + PREFILL_ATTN_BLOCK, qe)
                s = (qb @ kf[:, ks:ke].transpose(-1, -2)) * self.scaling
                if ks == qs:  # the diagonal block
                    causal = torch.ones(qe - qs, ke - ks, dtype=torch.bool, device=q.device).triu(1)
                    s = s.masked_fill(causal, float("-inf"))
                mb = s.amax(dim=-1, keepdim=True)
                p = torch.exp(s - mb)
                lb = p.sum(dim=-1, keepdim=True)
                ob = (p.to(v.dtype) @ v[:, ks:ke]).float()
                if m is None:
                    m, l, acc = mb, lb, ob
                else:
                    mn = torch.maximum(m, mb)
                    a, b = torch.exp(m - mn), torch.exp(mb - mn)
                    m, l, acc = mn, l * a + lb * b, acc * a + ob * b
            outs.append((acc / l).to(v.dtype))
        attn_output = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        attn_output = attn_output.transpose(0, 1).reshape(tokens, self.q_size)

        output = self._finish(attn_output, gate)
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    def forward_prefill_chunk(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        metadata: dict,
    ) -> torch.Tensor:
        """Chunked prefill: one chunk of one sequence.

        ``cached_seq_len`` tokens of the sequence were prefilled by earlier
        steps; the chunk attends to them and causally to itself. The chunk's
        K/V are written first. On device the attention is nkilib's
        ``attention_segmented_cte`` (``_prefill_chunk_kernel``), whose loop
        over the prefix segments stops at ``cached_seq_len``, so a chunk costs
        what its prefix holds rather than what the block table could hold
        (``max_model_len`` on prefill).
        """
        cos, sin = position_embeddings
        tokens = hidden_states.shape[0]
        q, k, v, gate = self._qkv(hidden_states, cos, sin)
        self._write_kv(k, v, metadata)
        if self._use_prefill_kernel(q, metadata):
            attn_output = self._prefill_chunk_kernel(q, k, v, metadata)
        else:
            attn_output = self._prefill_chunk_torch(q, k, v, metadata)
        attn_output = attn_output.transpose(0, 1).reshape(tokens, self.q_size)

        output = self._finish(attn_output, gate)
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    def _prefill_block(self, metadata: dict) -> int:
        """Token block of the kernel's view of the prefix: divides the cache
        block (so a prefix-cache hit, which is block-aligned, starts on one) and
        fits the kernel's 128-partition V tile (a 256-token block fails its
        trace: "dma_copy dst partition dimension 256 exceeds maximum 128")."""
        import math

        return math.gcd(metadata["block_size"], 128)

    def _prefill_segment(self, metadata: dict) -> int:
        """Prefix tokens per iteration of the kernel's segment loop, at most
        ``_PREFILL_KV_SEGMENT``: at ``head_dim`` 256 an 8192 segment gives wrong
        attention once there is a prefix (397B shapes: relative error ~1.0 at
        prefixes 98304 and 253952; 2048 gives 0.0045 at every size)."""
        return min(int(metadata.get("kv_segment_size") or 0), _PREFILL_KV_SEGMENT)

    def _use_prefill_kernel(self, q: torch.Tensor, metadata: dict) -> bool:
        """Whether the chunk runs on ``attention_segmented_cte``.

        The kernel takes ``head_dim`` up to 512 in 128 multiples, a chunk that
        is a multiple of 128 and of its block, and a segment size that its block
        divides. ``QWEN3_5_PREFILL_ATTN_KERNEL=0`` keeps the torch path.
        """
        from vllm_neuron.utils.neuron_utils import can_run_kernel

        if os.environ.get("QWEN3_5_PREFILL_ATTN_KERNEL", "1") == "0" or not can_run_kernel(q):
            return False
        tokens, vb = q.shape[1], self._prefill_block(metadata)
        segment = self._prefill_segment(metadata)
        return (
            self.head_dim <= 512
            and self.head_dim % 128 == 0
            and tokens % 128 == 0
            and tokens % vb == 0
            and segment > 0
            and segment % vb == 0
        )

    def _prefill_chunk_kernel(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, metadata: dict
    ) -> torch.Tensor:
        """``[heads, T, head_dim]`` attention of the chunk on ``attention_segmented_cte``.

        The kernel reads K/V through a block table, from a BF16 cache with
        blocks of at most 128 tokens that tile its 512-token K tile, so it is
        handed a contiguous BF16 copy
        of this sequence's prefix: the table's pages gathered in order (FP8
        values cast without their scale, which is exact), plus the chunk's own
        K/V at ``cached_seq_len``, in blocks of ``_prefill_block`` tokens behind
        an identity table. Each KV head is one "sequence" of the kernel, with its
        query heads. The gather is as wide as the table; the attention loop is
        not. With an FP8 cache, q carries the K dequant scale and the output
        the V one.
        """
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        tokens, d = q.shape[1], self.head_dim
        nkh, block_size = self.num_kv_heads_per_rank, self.k_cache.shape[2]
        num_blocks = self.k_cache.shape[0]
        fp8 = self.k_cache.dtype == _FP8_KV
        vb = self._prefill_block(metadata)

        bt = metadata["block_table_tensor"][:1].to(torch.long)
        blocks = torch.where((bt > 0) & (bt < num_blocks), bt, torch.zeros_like(bt))
        # Null blocks past the table: the chunk is written at cached_seq_len,
        # and cached_seq_len + T can pass the table's span by up to T.
        tail = torch.zeros(1, -(-tokens // block_size), dtype=blocks.dtype, device=blocks.device)
        blocks = torch.cat([blocks, tail], dim=1)
        ctx_len = blocks.shape[1] * block_size
        kv_heads = torch.arange(nkh, device=blocks.device)
        rows = (blocks.unsqueeze(1) * nkh + kv_heads.view(1, nkh, 1)).reshape(-1)
        k_flat = self.k_cache.reshape(num_blocks * nkh, block_size, d)
        v_flat = self.v_cache.reshape(num_blocks * nkh, block_size, d)
        k_ctx = k_flat[rows].reshape(nkh, ctx_len, d).to(self.dtype)
        v_ctx = v_flat[rows].reshape(nkh, ctx_len, d).to(self.dtype)

        if fp8:
            k_new = (k.float() * self.kv_scale[0]).to(self.dtype)
            v_new = (v.float() * self.kv_scale[1]).to(self.dtype)
        else:
            k_new, v_new = k.to(self.dtype), v.to(self.dtype)
        prior = metadata["cached_seq_len"].reshape(1, 1).to(torch.int32)
        pos = prior.reshape(1).to(torch.long) + torch.arange(tokens, device=q.device)
        heads = kv_heads.repeat_interleave(tokens)
        k_ctx = k_ctx.index_put((heads, pos.repeat(nkh)), k_new.reshape(-1, d))
        v_ctx = v_ctx.index_put((heads, pos.repeat(nkh)), v_new.reshape(-1, d))

        per_head = ctx_len // vb
        k_ctx = k_ctx.reshape(nkh * per_head, 1, vb, d)
        v_ctx = v_ctx.reshape(nkh * per_head, 1, vb, d)
        table = torch.arange(nkh * per_head, dtype=torch.int32, device=q.device).view(nkh, per_head)

        if fp8:
            q_in, scale = (q.float() * (self.kv_scale[2] * self.scaling)).to(self.dtype), 1.0
        else:
            q_in, scale = q.to(self.dtype), self.scaling
        out = _segmented_cte()[get_logical_nc_config()](
            q=q_in,
            k_cache=k_ctx,
            v_cache=v_ctx,
            block_tables=table,
            prior_tokens=prior,
            block_size=vb,
            prior_seg_size=self._prefill_segment(metadata),
            scale=scale,
            tp_q=True,
            tp_out=False,
            num_q_heads=self.num_kv_groups,
        )
        if fp8:
            out = (out.float() * self.kv_scale[3]).to(self.dtype)
        return out

    def _prefill_chunk_torch(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, metadata: dict
    ) -> torch.Tensor:
        """``[heads, T, head_dim]`` attention of the chunk in torch.

        The prefix keys and values are read from the paged cache, the same
        flattened ``[blocks * kv_heads, block_size, dim]`` gather as
        ``forward_decode``, and the chunk's own come from this step's
        projections: keys are ``[prefix | chunk]``, the prefix visible below
        ``cached_seq_len`` and the chunk causally. The gather is the whole
        table and the scores ``[T, table + T]``, so this path is for short
        tables (CPU, or a kernel-incompatible geometry). The write came before
        the gather: it only touches positions at or past ``cached_seq_len``,
        which the gather masks, and gathering the cache as it was before the
        write made the compiler copy the whole cache (8 ms and 6.6 GB of reads
        per 128-token chunk on 397B-A17B).
        """
        tokens = q.shape[1]
        block_table = metadata["block_table_tensor"][:1].to(torch.long)
        num_blocks, nkh, block_size = self.k_cache.shape[0], self.k_cache.shape[1], self.k_cache.shape[2]
        # -1 (unused tail of the table) and out-of-range ids read the null block.
        blocks = torch.where(
            (block_table > 0) & (block_table < num_blocks), block_table, torch.zeros_like(block_table)
        )
        ctx_len = blocks.shape[1] * block_size
        kv_heads = torch.arange(nkh, device=blocks.device)
        rows = (blocks.unsqueeze(1) * nkh + kv_heads.view(1, nkh, 1)).reshape(-1)
        k_flat = self.k_cache.reshape(num_blocks * nkh, block_size, self.head_dim)
        v_flat = self.v_cache.reshape(num_blocks * nkh, block_size, self.head_dim)
        k_ctx = k_flat[rows].reshape(nkh, ctx_len, self.head_dim)
        v_ctx = v_flat[rows].reshape(nkh, ctx_len, self.head_dim)
        if self.k_cache.dtype == _FP8_KV:
            k_ctx = self._from_cache(k_ctx, 0)
            v_ctx = self._from_cache(v_ctx, 1).to(self.dtype)
        prior = metadata["cached_seq_len"].reshape(1, 1).to(torch.long)
        in_prefix = torch.arange(ctx_len, device=q.device).view(1, ctx_len) < prior
        # A select, not a multiply: the unwritten tail of a page can hold
        # non-finite bits (see ``forward_decode``).
        v_ctx = torch.where(in_prefix.view(1, ctx_len, 1), v_ctx, torch.zeros_like(v_ctx))

        # Query heads grouped under their KV head: [kv_heads, groups * T, dim].
        groups = self.num_kv_groups
        qg = q.reshape(nkh, groups * tokens, self.head_dim).float()
        keys = torch.cat([k_ctx.float(), k.float()], dim=1)  # [kv_heads, ctx + T, dim]
        values = torch.cat([v_ctx, v.to(v_ctx.dtype)], dim=1)
        scores = (qg @ keys.transpose(-1, -2)) * self.scaling  # [kv_heads, groups * T, ctx + T]
        i = torch.arange(tokens, device=q.device).view(tokens, 1)
        j = torch.arange(tokens, device=q.device).view(1, tokens)
        visible = torch.cat([in_prefix.expand(tokens, ctx_len), j <= i], dim=1)  # [T, ctx + T]
        visible = visible.repeat(groups, 1).unsqueeze(0)
        scores = scores.masked_fill(~visible, float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(values.dtype)
        return (attn @ values).reshape(self.num_heads_per_rank, tokens, self.head_dim)

    def _use_decode_kernel(self, hidden_states, block_table, block_size: int) -> bool:
        """Whether decode attention runs on nkilib's ``attention_block_tkg``.

        It takes ``head_dim`` up to 512 (a multiple of 128 above 128), partial
        rotary inside the first 128 dims, and block KV. One KV head per rank
        keeps the 2D block table and 3D cache it reads; contexts are kept
        512-aligned (the decode context buckets), which it tiles cleanly.
        ``QWEN3_5_DECODE_ATTN_KERNEL=0`` keeps the torch path.
        """
        from vllm_neuron.functional.attention.attention_decode import (
            _can_use_attention_block_kernel,
        )
        from vllm_neuron.functional.attention.attention_decode_mask import _resize_block_len

        if os.environ.get("QWEN3_5_DECODE_ATTN_KERNEL", "1") == "0":
            return False
        if self.num_kv_heads_per_rank != 1 or hidden_states.shape[0] != block_table.shape[0]:
            return False
        if self.head_dim > 512 or (self.head_dim > 128 and self.head_dim % 128):
            return False
        s_prior = block_table.shape[1] * block_size
        if 2 * self.rotary_half > min(self.head_dim, 128) or s_prior % 512:
            return False
        # Past 8K the kernel walks the context in 8K flash-attention tiles, and a
        # tile must hold whole pages: a 192-token page (397B-A17B, FP8 KV) fails
        # its trace there. --block-size 256 keeps long contexts on the kernel.
        if s_prior > _DECODE_FA_TILE and _DECODE_FA_TILE % block_size:
            return False
        # The kernel splits a page into sub-blocks; above 8 tokens they must be
        # a multiple of 8 (2B's 288-token pages split to 18 at a 4608 context).
        try:
            sub = _resize_block_len(
                block_size, block_table.shape[0], self.num_heads_per_rank, 1, s_prior
            )
        except AssertionError:
            return False
        if sub > 8 and sub % 8:
            return False
        x = hidden_states.view(block_table.shape[0], 1, -1)
        return _can_use_attention_block_kernel(x, self.v_cache.squeeze(1), block_table)

    def _forward_decode_kernel(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        metadata: dict,
    ) -> torch.Tensor:
        """One fused kernel for QKV, q/k norm, partial RoPE and paged attention.

        The kernel reads the cache as it was before this step and attends to
        this token's own K/V as the active column; it hands those back
        (``update_cache=False``: it cannot write a ``head_dim`` > 128 cache) and
        ``_write_kv`` stores them. The gate and ``o_proj`` stay in torch.
        """
        import vllm_neuron.functional as NF

        block_table = metadata["block_table_tensor"]
        num_reqs = block_table.shape[0]
        num_blocks = self.k_cache.shape[0]
        hidden_states = hidden_states.to(self.dtype)
        # Padded rows and the unused tail of the table read the null block 0.
        live_rows = (metadata["slot_mapping"].view(num_reqs, -1)[:, 0] > 0).view(-1, 1)
        bt = block_table.to(torch.long)
        blocks = torch.where(live_rows & (bt > 0) & (bt < num_blocks), bt, torch.zeros_like(bt))
        cos, sin = position_embeddings  # [reqs, rotary_dim / 2]
        cos = cos.to(self.dtype).transpose(0, 1).reshape(-1, num_reqs, 1)
        sin = sin.to(self.dtype).transpose(0, 1).reshape(-1, num_reqs, 1)
        fp8 = {}
        if self.k_cache.dtype == _FP8_KV:
            # The kernel quantizes this token's K/V with the q scales, reads the
            # cache as stored, and folds 1 / q_k into the default softmax scale
            # (1/sqrt(head_dim), which is ``self.scaling``). The output comes back
            # scaled by q_v; ``* d_v`` below undoes it. The mask stays in the
            # kernel (``pos_ids``): the wrapper's default for FP8, an external
            # mask, measured slower (397B shapes, 15 layers: bs1 ctx 1536 2.29 vs
            # 2.21 ms) and makes the kernel overwrite the window's last slot
            # instead of appending this token.
            fp8 = dict(
                k_scale=self.kv_scale[0:1].view(1, 1),
                v_scale=self.kv_scale[1:2].view(1, 1),
                fp8_fused_mask_allowed=True,
            )
        out, k_new, v_new = NF.attention_decode(
            X=hidden_states.view(num_reqs, 1, self.hidden_size),
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.scale().view(1, self.head_dim),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.scale().view(1, self.head_dim),
            cos=cos,
            sin=sin,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=blocks.to(torch.int32),
            K_cache=self.k_cache.squeeze(1),
            V_cache=self.v_cache.squeeze(1),
            attention_mask=None,
            softmax_scale=None if fp8 else self.scaling,
            pos_ids=positions.view(num_reqs, 1).to(torch.float32),
            update_cache=False,
            **fp8,
        )
        out = out.reshape(num_reqs, self.q_size)
        if fp8:
            out = (out.float() * self.kv_scale[3]).to(self.dtype)
        # k_new [head_dim, reqs, 1], v_new [reqs, 1, 1, head_dim] -> [1, reqs, head_dim].
        k = k_new.reshape(self.head_dim, num_reqs).transpose(0, 1).unsqueeze(0)
        v = v_new.reshape(1, num_reqs, self.head_dim)
        self._write_kv(k, v, metadata)

        gate = hidden_states @ self.gate_proj_weight
        output = self._finish(out, gate)
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        metadata: dict,
    ) -> torch.Tensor:
        block_table = metadata["block_table_tensor"]
        num_reqs = block_table.shape[0]
        if self._use_decode_kernel(hidden_states, block_table, metadata["block_size"]):
            return self._forward_decode_kernel(
                hidden_states, positions, position_embeddings, metadata
            )
        cos, sin = position_embeddings
        q, k, v, gate = self._qkv(hidden_states, cos, sin)
        self._write_kv(k, v, metadata)

        # Gather this batch's pages straight into the layout attention wants:
        # [reqs * kv_heads, ctx, dim].
        #
        # The obvious route — index the cache with the block table, then
        # ``permute(0, 2, 1, 3, 4)`` to bring the KV-head dim in front of the
        # block dim — **crashes neuronx-cc**. It emits a rank-5 transpose whose
        # copy fails backend verification ("NCC_IBTN006 ... pftranspose ...
        # 'start_addr_active_channels'") and takes the compiler process down with
        # it. Confirmed with ``probe_device_ops.py``: attention prefill compiles
        # and matches CPU, decode kills the process.
        #
        # So flatten the cache to [blocks * kv_heads, block_size, dim] and gather
        # rows by an index computed per (request, KV head). That removes the
        # rank-5 permute, and grouping the query heads per KV head below removes
        # the ``repeat_interleave`` that expanded KV heads up to query heads —
        # and everything downstream is rank 3.
        # Clamp for the same reason as DeltaNet's state_indices: padded batch
        # rows keep a stale block id, and an out-of-range id here is an
        # out-of-bound indirect DMA. Their outputs are discarded downstream.
        # Padded batch rows, and the unused tail of a real row's block table,
        # carry -1. Those have to read the null block 0 (kept zero) rather than
        # any block the allocator might hand out: a dead row's output is
        # discarded but its logits are not, and the sampler's argmax reduces
        # across the whole tile, so one NaN row replaces every row's token.
        bt = block_table.to(torch.long)
        num_blocks, nkh, block_size = self.k_cache.shape[0], self.k_cache.shape[1], self.k_cache.shape[2]
        live_rows = (metadata["slot_mapping"].view(num_reqs, -1)[:, 0] > 0).view(-1, 1)
        blocks = torch.where(
            live_rows & (bt > 0) & (bt < num_blocks),
            bt,
            torch.zeros_like(bt),  # the null block, kept zero
        )
        nh = self.num_heads_per_rank
        groups = self.num_kv_groups  # query heads per KV head
        rows = num_reqs * nkh  # one context row per (request, KV head)
        # Gather in ``_DECODE_SUB_BLOCK``-token sub-blocks over a 512-aligned
        # context: the hybrid cache gives attention blocks the recurrent page
        # size (2B: 288 tokens), and a 29 x 288 = 8352-token context tiles
        # raggedly through every op below. Positions stay below
        # ``max_model_len``, so the tail past ``decode_ctx_len`` is never visible.
        ctx_len = blocks.shape[1] * block_size
        if self.decode_ctx_len is not None:
            ctx_len = min(ctx_len, self.decode_ctx_len)
        # Whole blocks when the context is 512-aligned (fewest gather descriptors:
        # each is one GpSimd indirect DMA), else sub-blocks.
        sub = block_size
        if ctx_len % 512 or ctx_len % block_size:
            sub = _DECODE_SUB_BLOCK if block_size % _DECODE_SUB_BLOCK == 0 else block_size
        per_block = block_size // sub
        ctx_len -= ctx_len % sub
        sub_col = torch.arange(ctx_len // sub, device=blocks.device)
        sub_blocks = blocks[:, sub_col // per_block]  # [reqs, n_sub] block ids
        sub_offset = (sub_col % per_block).view(1, 1, -1)

        # After reshaping [blocks, kv_heads, ...] to [blocks * kv_heads, ...] the
        # row for (block b, kv head h) is ``b * nkh + h``. Each (request, KV head)
        # context is gathered ONCE and shared by its ``groups`` query heads, which
        # ride in the matmul's row dim: gathering per query head made the gather
        # ``groups`` times larger (2x on 2B, 6x on 27B), and on the native route
        # it is a DMA_INDIRECT per row that dominated batch-8 decode.
        kv_heads = torch.arange(nkh, device=blocks.device)
        # Sub-block ``o`` of (block ``b``, KV head ``h``) is row ``(b * nkh + h) * per_block + o``.
        base = (sub_blocks.unsqueeze(1) * nkh + kv_heads.view(1, nkh, 1)) * per_block + sub_offset

        k_flat = self.k_cache.reshape(num_blocks * nkh * per_block, sub, self.head_dim)
        v_flat = self.v_cache.reshape(num_blocks * nkh * per_block, sub, self.head_dim)
        k_ctx = k_flat[base.reshape(-1)].reshape(rows, ctx_len, self.head_dim)
        v_ctx = v_flat[base.reshape(-1)].reshape(rows, ctx_len, self.head_dim)
        if self.k_cache.dtype == _FP8_KV:
            k_ctx = self._from_cache(k_ctx, 0)
            v_ctx = self._from_cache(v_ctx, 1).to(self.dtype)
        # [heads, reqs, dim] -> [reqs * kv_heads, groups, dim]: query head j uses
        # KV head j // groups, so a KV head's query heads are contiguous.
        q = q.transpose(0, 1).reshape(rows, groups, self.head_dim)

        scores = (q.float() @ k_ctx.float().transpose(-1, -2)) * self.scaling
        # The pages hold everything *strictly before* this token's position. This
        # token's own K/V is handled separately below: the ``index_put_`` above is
        # functionalised, so the gather just done reads the page as it was before
        # the write, and the write only reaches HBM when the step ends.
        key_positions = torch.arange(ctx_len, device=q.device).view(1, 1, ctx_len)
        visible = key_positions < positions.repeat_interleave(nkh).view(rows, 1, 1)
        scores = scores.masked_fill(~visible, float("-inf"))
        # Masked positions come out of the softmax at probability exactly 0, but
        # that is not enough: blocks are recycled between KV-cache groups, so the
        # unwritten tail of a page this sequence owns holds another group's
        # float32 state, and read back as bf16 those bit patterns include
        # infinities and NaNs. ``attn @ v`` sums over the context axis, so one
        # such position NaNs the whole row -- output, logits, and, because the
        # on-device argmax reduces across the tile, every row's sampled token.
        #
        # It has to be a select. Multiplying by the mask does not sanitise
        # anything: ``inf * 0`` and ``NaN * 0`` are both NaN, so the multiply
        # creates exactly the NaN it is meant to remove. (``masked_fill`` on the
        # scores above is already a select, which is why that path was fine.)
        v_ctx = torch.where(visible.transpose(1, 2), v_ctx, torch.zeros_like(v_ctx))

        # k/v arrive as [kv_heads, reqs, dim]; append them as context column
        # ``ctx_len``. Appending rather than scattering into ``k_ctx`` keeps this
        # rank-3 and keeps the column unmaskable, which is what it should be -- a
        # token always attends to itself, so no row can come out fully -inf.
        k_cur = k.transpose(0, 1).reshape(rows, 1, self.head_dim)
        v_cur = v.transpose(0, 1).reshape(rows, 1, self.head_dim)
        scores_cur = (q.float() @ k_cur.float().transpose(-1, -2)) * self.scaling
        attn = torch.softmax(torch.cat([scores, scores_cur], dim=-1), dim=-1)
        v_all = torch.cat([v_ctx, v_cur.to(v_ctx.dtype)], dim=1)
        attn_output = (attn.to(v_all.dtype) @ v_all).reshape(num_reqs, self.q_size)

        output = self._finish(attn_output, gate)
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class Qwen3_5MLP(nn.Module):
    """Dense SwiGLU MLP with the intermediate dim TP-sharded."""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.dtype = config.torch_dtype
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        hidden = config.hidden_size
        if config.intermediate_size % self.world_size:
            raise ValueError(
                f"intermediate_size={config.intermediate_size} must be divisible "
                f"by tp_size={self.world_size}"
            )
        inter = config.intermediate_size // self.world_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, inter, dtype=self.dtype)
        )
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=self.dtype))
        self.down_proj_weight = nn.Parameter(
            torch.empty(inter, hidden, dtype=self.dtype)
        )

        for param in (self.gate_proj_weight, self.up_proj_weight):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=1,
                    shard_size=inter,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
            )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        out = (
            F.silu(hidden_states @ self.gate_proj_weight)
            * (hidden_states @ self.up_proj_weight)
        ) @ self.down_proj_weight

        if self.world_size > 1:
            if is_prefill:
                out = self.tp_group.reduce_scatter(out, dim=0).contiguous()
            else:
                self.tp_group.all_reduce(out)
        return out


class Qwen3_5DecoderLayer(nn.Module):
    """One layer: either a DeltaNet mixer or full attention, then the MLP."""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear_attention = config.layer_types[layer_idx] == LINEAR_ATTENTION
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        if self.is_linear_attention:
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
            self.mixer_name = self.linear_attn.layer_name
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
            self.mixer_name = self.self_attn.layer_name
        # The MoE block takes the residual before ``post_attention_layernorm``
        # and the norm module, because its decode kernel fuses the norm.
        self.is_moe = config.is_moe
        self.mlp = Qwen3_5SparseMoeBlock(config) if self.is_moe else Qwen3_5MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        metadata = attn_metadata[self.mixer_name]
        is_decode = metadata["max_query_len"] <= metadata["decode_token_threshold"]

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_linear_attention:
            hidden_states = self.linear_attn(hidden_states, positions, attn_metadata)
        else:
            hidden_states = self.self_attn(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        if self.is_moe:
            hidden_states = self.mlp(
                hidden_states,
                is_prefill=not is_decode,
                norm=self.post_attention_layernorm,
                positions=positions,
                rank=rank,
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        return residual + hidden_states


class Qwen3_5TextModel(nn.Module):
    """Embedding -> 24 hybrid decoder layers -> final norm."""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first = self.layers[0].mixer_name
        is_prefill = (
            attn_metadata[first]["max_query_len"]
            > attn_metadata[first]["decode_token_threshold"]
        )

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        position_embeddings = self.rotary_emb(
            rotary_position_ids if rotary_position_ids is not None else positions,
            dtype=self.config.torch_dtype,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata, rank=rank
            )

        hidden_states = self.norm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module, SupportsMRoPE):
    """Text-only Qwen3.5, hybrid (gated DeltaNet + full attention).

    The sparse checkpoints use the same class: ``Qwen3_5DecoderLayer`` swaps
    the dense MLP for ``Qwen3_5SparseMoeBlock`` when ``config.is_moe``.

    The ``mtp.*`` tensors of the checkpoint are not loaded; speculative
    decoding is not supported.
    """

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.text_config = config.text_config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.language_model = Qwen3_5TextModel(config.text_config)

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        self.lm_head = neuron_nn.ColumnParallelLinear(
            self.text_config.hidden_size,
            self.text_config.vocab_size,
            bias=False,
            dtype=self.text_config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.text_config.vocab_size // self.world_size,
                num_shards=self.world_size,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    # ── mRoPE ────────────────────────────────────────────────────────────

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list,
    ) -> tuple[torch.Tensor, int]:
        """3D mRoPE positions for a text-only prompt.

        vLLM derives ``uses_mrope`` from the HF config and then *requires* this
        protocol, so a text-only port of an mRoPE model still has to provide it.
        With no vision items the three axes carry identical values, which is
        exactly what a plain 1D position sequence expands to, and the decode
        offset is zero because the last position is ``len - 1``.
        """
        if mm_features:
            raise NotImplementedError(
                "This Qwen3.5 contrib port is text-only: mRoPE positions for "
                f"{len(mm_features)} multimodal item(s) need the vision grid "
                "layout, and the vision tower is not ported."
            )
        positions = torch.arange(len(input_tokens), dtype=torch.int64)
        return positions.unsqueeze(0).expand(3, -1).contiguous(), 0

    # ── KV / state cache ─────────────────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        """Paged KV for the attention layers, recurrent state for the DeltaNet layers."""
        return KVSpec(layers=self.cache_layer_specs(self.text_config, self.world_size))

    @staticmethod
    def cache_layer_specs(text_config, tp_size: int) -> list:
        """The per-rank cache layer specs, also read by the factory's hybrid hooks."""
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

        shapes = text_config.state_shapes(tp_size)
        dtypes = text_config.state_dtypes()
        kv_heads = max(1, text_config.num_key_value_heads // tp_size)
        layers = []
        for i, kind in enumerate(text_config.layer_types):
            if kind == LINEAR_ATTENTION:
                layers.append(
                    RecurrentLayerSpec(
                        name=f"layers.{i}.linear_attn",
                        state_shapes=shapes,
                        state_dtypes=dtypes,
                        state_names=("recurrent", "conv"),
                        state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
                        # Prefix caching (align mode): chunk-end states; the
                        # interior prefill checkpoint is opt-in (see above).
                        state_num_prefill_checkpoint_blocks=_num_prefill_checkpoints(),
                        state_prefill_checkpoint_alignment=(
                            GDN_CHECKPOINT_ALIGNMENT if _num_prefill_checkpoints() else None
                        ),
                    )
                )
            else:
                layers.append(
                    LayerSpec(
                        name=f"layers.{i}.self_attn",
                        num_kv_heads=kv_heads,
                        head_size=text_config.head_dim,
                        dtype=text_config.torch_dtype,
                    )
                )
        return layers

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches and the DeltaNet state views.

        An FP8 cache allocated with ``neuron_config.fp8_packed_kv`` (which is
        what lets the runner chunk prefills over an FP8 cache) comes with a
        swizzled 5-D K view; this model reads and writes K itself, so it takes
        the same bytes as the plain ``[blocks, kv_heads, block, head_dim]``
        layout.

        Then whether the DeltaNet writes have to keep their pages finite as
        BF16 (``deltanet._finite_as_bf16``): only when attention reads K/V from
        pool pages that also hold DeltaNet states. Model Runner V2 gives each
        attention layer that shares a recurrent buffer its own dense, zeroed
        K/V buffer, so with it no page tail attention reads ever held a state.
        """
        attention, deltanet = [], []
        for layer in self.language_model.layers:
            mixer = layer.linear_attn if layer.is_linear_attention else layer.self_attn
            if mixer.layer_name not in kv_caches:
                raise KeyError(f"The cache of {mixer.layer_name} is not initialized.")
            views = kv_caches[mixer.layer_name]
            if layer.is_linear_attention:
                mixer.bind_state(views)
                deltanet.append(mixer)
                continue
            k_cache, v_cache = views[:2]
            if k_cache.dim() == v_cache.dim() + 1:  # packed FP8 K
                k_cache = k_cache.view(v_cache.shape)
            if (k_cache.dtype == _FP8_KV) != (v_cache.dtype == _FP8_KV):
                raise ValueError(f"{mixer.layer_name}: K {k_cache.dtype} and V {v_cache.dtype} caches differ")
            if k_cache.dtype == _FP8_KV and not mixer.kv_fp8:
                raise ValueError(f"{mixer.layer_name}: FP8 cache bound without FP8 KV scales")
            mixer.k_cache, mixer.v_cache = k_cache, v_cache
            attention.append(mixer)

        state_storage = {
            base.untyped_storage().data_ptr() for d in deltanet for base in d.state_cache_bases
        }
        shared = [
            a.layer_name
            for a in attention
            if {a.k_cache.untyped_storage().data_ptr(), a.v_cache.untyped_storage().data_ptr()}
            & state_storage
        ]
        if shared and any(a.k_cache.dtype == _FP8_KV for a in attention):
            raise NotImplementedError(
                f"{shared[0]} reads its FP8 K/V from pages shared with DeltaNet states; their "
                "leftover bytes can decode as FP8 NaN (the BF16 bit-7 clear does not cover FP8)."
            )
        for d in deltanet:
            d.state_pages_read_as_kv = bool(shared)
        logger.info(
            "Qwen3.5 caches: %d attention layers (%s KV), %s; DeltaNet states %s",
            len(attention),
            attention[0].k_cache.dtype if attention else None,
            f"{len(shared)} on DeltaNet pages" if shared else "all on their own buffers",
            self.text_config.ssm_dtype,
        )

    # ── Forward ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """The runner's forward interface (see ``vllm_neuron/model/qwen3``).

        ``inputs_embeds``/``is_token_ids`` (prompt embeddings) are not
        supported and must be None. ``rotary_position_ids`` is the ``[3, T]``
        mRoPE position tensor, which the runner passes because the checkpoint
        declares mRoPE.
        """
        if inputs_embeds is not None:
            raise NotImplementedError("Qwen3.5 does not support prompt embeddings")
        if spec_decode_metadata is not None:
            raise NotImplementedError("Qwen3.5 does not support speculative decoding")
        positions = positions.to(torch.int32)

        first = self.language_model.layers[0].mixer_name
        is_prefill = (
            attn_metadata[first]["max_query_len"]
            > attn_metadata[first]["decode_token_threshold"]
        )
        num_tokens = input_ids.shape[0]
        if is_prefill and (
            num_tokens <= self.world_size or num_tokens % self.world_size
        ):
            raise ValueError(
                f"prompt length ({num_tokens}) must be a multiple of world_size "
                f"({self.world_size}) and larger than it, for sequence parallelism"
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            rotary_position_ids,
            attn_metadata,
            rank=rank,
        )

        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        # Note for anyone tempted to add a NaN guard here: the on-device argmax
        # reduces across the whole tile, so one non-finite row -- even a padded
        # one whose output is discarded -- becomes every row's token. Guarding
        # here does not compile, though: ``isfinite``, a scalar fill value and
        # ``zeros_like`` all lower to f64 constants and neuronx-cc rejects f64.
        # Keep the pages a dead row reads finite instead; see ``forward_decode``.
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── Construction and weights ─────────────────────────────────────────

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config=None,
        encoder_neuron_config=None,
    ) -> "Qwen3_5ForCausalLM":
        # ``encoder_neuron_config`` is ignored: no vision tower is built.
        return cls(
            Qwen3_5Config.from_configs(hf_config, text_neuron_config=text_neuron_config)
        )

    # ── Compiler arguments ───────────────────────────────────────────────

    _MAC_THRESHOLD_OPT = "--modular-flow-mac-threshold=10"
    _HLO2TENSORIZER_PREFIX = "--internal-hlo2tensorizer-options="

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Per-graph neuronx-cc arguments (the runner's per-graph policy hook).

        The runner calls this for the plain decode graph (``"decode"``) only,
        and only when the caller did not pass an explicit optimization level.
        Prefill keeps the base arguments.

        Drop ``--modular-flow-mac-threshold=10`` from the decode graph and
        compile it at ``-O3``: with the threshold, neuronx-cc fails codegen on
        the decode graph (``NCC_IBTN006``), and 27B's decode graph fails ISA
        validation at ``-O1``.

        Example:
            >>> model.compiler_args_for(  # doctest: +SKIP
            ...     "decode",
            ...     None,
            ...     ["-O1", "--internal-hlo2tensorizer-options="
            ...      "--modular-flow-mac-threshold=10"],
            ... )
            ['-O3']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        # MoE checkpoints keep the base arguments: their NKI kernels need the threshold.
        if graph_type != "decode" or self.text_config.is_moe:
            return base
        args = []
        for arg in base:
            if arg.startswith(self._HLO2TENSORIZER_PREFIX):
                opts = arg[len(self._HLO2TENSORIZER_PREFIX) :].split()
                opts = [o for o in opts if o != self._MAC_THRESHOLD_OPT]
                if not opts:
                    continue
                arg = self._HLO2TENSORIZER_PREFIX + " ".join(opts)
            args.append(arg)
        return with_optimization_level(args, 3)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        mappings: dict[str, object] = {}
        for i, layer in enumerate(self.language_model.layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            ours = f"language_model.layers.{i}"

            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            if layer.is_moe:
                # The stacked expert tensors are plain parameters: no ``.weight``.
                mlp = {
                    "experts_gate_up_weight": "experts.gate_up_proj",
                    "experts_down_weight": "experts.down_proj",
                    "router_weight": "gate.weight",
                    "shared_gate_proj_weight": "shared_expert.gate_proj.weight",
                    "shared_up_proj_weight": "shared_expert.up_proj.weight",
                    "shared_down_proj_weight": "shared_expert.down_proj.weight",
                    "shared_expert_gate_weight": "shared_expert_gate.weight",
                }
                if layer.mlp.fused_decode:
                    mlp["router_local_first_weight"] = "gate.weight"
                if layer.mlp.fp8:
                    mlp["experts_gate_up_scale"] = "experts.gate_up_proj_scale"
                    mlp["experts_down_scale"] = "experts.down_proj_scale"
            else:
                mlp = {
                    f"{name}_weight": f"{name}.weight"
                    for name in ("gate_proj", "up_proj", "down_proj")
                }
            for ours_name, hf_name in mlp.items():
                mappings[f"{ours}.mlp.{ours_name}"] = f"{hf}.mlp.{hf_name}"

            if layer.is_linear_attention:
                mixer_hf = f"{hf}.linear_attn"
                mixer = f"{ours}.linear_attn"
                mappings[f"{mixer}.in_proj_qkv_weight"] = (
                    f"{mixer_hf}.in_proj_qkv.weight"
                )
                mappings[f"{mixer}.in_proj_z_weight"] = f"{mixer_hf}.in_proj_z.weight"
                # Order matters: the loader concatenates b then a.
                mappings[f"{mixer}.in_proj_ba_weight"] = [
                    f"{mixer_hf}.in_proj_b.weight",
                    f"{mixer_hf}.in_proj_a.weight",
                ]
                mappings[f"{mixer}.conv1d_weight"] = f"{mixer_hf}.conv1d.weight"
                mappings[f"{mixer}.dt_bias"] = f"{mixer_hf}.dt_bias"
                mappings[f"{mixer}.A_log"] = f"{mixer_hf}.A_log"
                mappings[f"{mixer}.norm_weight"] = f"{mixer_hf}.norm.weight"
                mappings[f"{mixer}.out_proj_weight"] = f"{mixer_hf}.out_proj.weight"
            else:
                mixer_hf = f"{hf}.self_attn"
                mixer = f"{ours}.self_attn"
                mappings[f"{mixer}.qkv_proj_weight"] = [
                    f"{mixer_hf}.{name}_proj.weight" for name in ("q", "k", "v")
                ]
                mappings[f"{mixer}.gate_proj_weight"] = f"{mixer_hf}.q_proj.weight"
                for name in ("q", "k", "v"):
                    mappings[f"{mixer}.{name}_proj_weight"] = f"{mixer_hf}.{name}_proj.weight"
                mappings[f"{mixer}.o_proj_weight"] = f"{mixer_hf}.o_proj.weight"
                mappings[f"{mixer}.q_norm.weight"] = f"{mixer_hf}.q_norm.weight"
                mappings[f"{mixer}.k_norm.weight"] = f"{mixer_hf}.k_norm.weight"

        mappings["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        # The head follows tie_word_embeddings. 2B ties it and genuinely ships
        # no ``lm_head`` tensor; 27B is untied and ships ``lm_head.weight`` at
        # the checkpoint's *top level*, outside HF_TEXT_PREFIX. Either way it is
        # a plain vocab-major matrix, so the ColumnParallelLinear and its
        # shard-dim-0 loader above are unchanged.
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if self.text_config.tie_word_embeddings
            else "lm_head.weight"
        )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict

        # The checkpoint loader is necessarily strict=False (it does not know
        # about buffers like rotary inv_freq), which means a parameter whose
        # mapping key is wrong stays at its uninitialised ``torch.empty`` value
        # and the model generates fluent garbage with no error anywhere. Check
        # explicitly instead.
        # Only the text parameters: a VL model's ``visual.*`` weights are loaded
        # afterwards by the tower's own loader, on the vision TP group.
        rank_sharded.update(self._kv_scale_tensors(checkpoint_path, device))
        expected = {
            name
            for name, _ in self.named_parameters()
            if not name.startswith("visual.")
        }
        unfilled = sorted(expected - set(rank_sharded))
        if unfilled:
            raise RuntimeError(
                f"{len(unfilled)} parameter(s) got no checkpoint tensor and "
                f"would stay uninitialised: {unfilled[:8]}"
                + (" ..." if len(unfilled) > 8 else "")
            )

        # dt_bias / A_log stay float32 (they feed a softplus/exp whose result
        # decides the decay rate); everything else follows the model dtype.
        target = self.text_config.torch_dtype
        keep_fp32 = {"dt_bias", "A_log"}
        for name, tensor in rank_sharded.items():
            # FP8 expert weights and their FP32 row scales keep their dtypes.
            if tensor.dtype == torch.float8_e4m3fn or name.endswith(("_scale", "kv_scale")):
                continue
            if name.rsplit(".", 1)[-1] in keep_fp32:
                rank_sharded[name] = tensor.to(torch.float32)
            elif tensor.dtype != target:
                rank_sharded[name] = tensor.to(target)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
        self._bind_gdn_mask_pack(device)

    def load_weights_lite(self, checkpoint_path, device, cache_dir) -> None:
        """CPU compile (meta weights): give the prefill kernel its constant mask."""
        self._bind_gdn_mask_pack(device)

    def _kv_scale_tensors(self, checkpoint_path: str, device) -> dict[str, torch.Tensor]:
        """``{name: [q_k, q_v, d_k, d_v]}`` of each attention layer with an FP8 KV cache."""
        attention = [
            layer.self_attn
            for layer in self.language_model.layers
            if not layer.is_linear_attention and layer.self_attn.kv_fp8
        ]
        if not attention:
            return {}
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

        from .kv_scales import load_kv_scales

        scales, source = load_kv_scales(
            checkpoint_path,
            [a.layer_idx for a in attention],
            self.text_config.num_hidden_layers,
            FP8_CLAMP_MAX,
        )
        if self.rank == 0:
            logger.info("FP8 KV cache: K/V scales of %d layers from %s", len(scales), source)
        out = {}
        for a in attention:
            d_k, d_v = scales[a.layer_idx]
            out[f"language_model.layers.{a.layer_idx}.self_attn.kv_scale"] = torch.tensor(
                [1.0 / d_k, 1.0 / d_v, d_k, d_v], dtype=torch.float32, device=device
            )
        return out

    def _bind_gdn_mask_pack(self, device) -> None:
        from vllm_neuron.functional.gated_delta_net import build_gdn_mask_pack

        mask_pack = build_gdn_mask_pack().to(device)
        for layer in self.language_model.layers:
            if layer.is_linear_attention:
                layer.linear_attn.gdn_mask_pack = mask_pack


__all__ = ["Qwen3_5ForCausalLM", "Qwen3_5TextModel"]
