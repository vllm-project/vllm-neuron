# SPDX-License-Identifier: Apache-2.0
"""
MuseGlimmer Text Decoder (BF16)
===============================

Text decoder of ``MuseGlimmerForConditionalGeneration`` for vLLM-Neuron.

Architecture (per layer, as HF ``modeling_muse_glimmer.py``):

    residual = x
    x = input_layernorm(x)                        # centered RMSNorm, (1 + w), eps 1e-5
    x = attention(x)                              # gated, QK-normed, SWA+RoPE or full+NoPE
    x = post_attention_layernorm(x)               # centered RMSNorm, eps 1e-8
    x = residual + x
    residual = x
    x = pre_feedforward_layernorm(x)              # centered RMSNorm, eps 1e-5
    x = mlp(x)                                    # SwiGLU
    x = post_feedforward_layernorm(x)             # centered RMSNorm, eps 1e-8
    x = residual + x

Attention:
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    q, k = rmsnorm(q), rmsnorm(k)                 # weightless, per head, eps 1e-5
    q = q * qk_scale_factor                       # folded into the softmax scale here
    q, k = rope(q, k)  (sliding layers only; full layers are NoPE)
    o = softmax(q k^T / sqrt(d)) v                # sliding window on sliding layers
    o = o * sigmoid(x @ Wgate)                    # output gate, before o_proj
    out = o @ Wo

Backbone: embed -> weightless RMSNorm (embed_norm) -> [vision scatter] ->
layers -> weighted RMSNorm. Logits: ``cap * tanh(lm_head(x) * mult / cap)``.

The perception encoder lives in ``vision_encoder_bf16.py`` (``self.visual``);
``embed_multimodal`` packs images on CPU and writes the projected features into
the on-device encoder cache. ``mm_language_model_only`` skips the tower.
"""

from __future__ import annotations

import logging
import math
import os
import time as _time

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import ComputationMode, NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.model.kv_cache import build_per_head_block_table
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.functional.attention.attention_decode_mask import (
    maybe_transpose_mask_for_qk_swap,
)
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from vllm_neuron.model.qwen3_vl.utils.vision_block_packing import select_vision_bucket

from .vision_packing import pack_items_per_block

from . import decode_fusions as _df
from . import fp8_ops as _fp8_ops
from . import fp8 as _fp8
from . import kv_fp8 as _kv_fp8
from .config import MuseGlimmerConfig, MuseGlimmerTextConfig
from .utils.vision_preprocessing import pack_vision_inputs, plan_video_items
from .vision_encoder_bf16 import (
    WIN_CHUNK,
    MuseGlimmerVisionModel,
    vision_opt_level,
    vision_win_split,
)
from .utils.vision_preprocessing import max_window_chunks

logger = logging.getLogger(__name__)

# Escape hatch: route decode attention through the plain-torch reference
# (``_torch_attention_decode_impl``) instead of the fused NKI megakernel.
DECODE_TORCH_ENV = "MUSE_GLIMMER_DECODE_TORCH"


def _decode_torch_forced() -> bool:
    return os.environ.get(DECODE_TORCH_ENV, "0").strip().lower() in ("1", "true", "yes")


# Decode KV writes (when not written inside the kernel) are deferred past the layer
# loop and coalesced: one index_put_ per physical (k, v) buffer. Why: with the hybrid
# KV cache manager, layers share KV buffers (``kv_cache_tensors[*].shared_by``). The
# FX pass rewrites in-place index_put_ to functional form, and with N layers on one
# buffer only the last result of the chain is aliasable, so the N-1 intermediates
# become full-buffer HBM copies when other ops sit between the writes (1.31 GB per
# step measured at batch 13). Without shared buffers every group has one member and
# the writes are plain per-layer index_put_ calls.


# neuronx-cc -O level for the plain decode graph only (runner per-graph policy,
# ``compiler_args_for``). Default 3: -O3 disables neuronx-cc modular flow (as Qwen3-VL's
# decode policy) and on trn2 cuts the decode step 10-13 % at BS >= 32 (FP8 MLP, BF16 and
# FP8 KV), is neutral at BS <= 16, and gives the same greedy tokens and logits as -O2.
# "off" (or "0") keeps the engine level for every graph. Prefill and the encoder graphs
# keep the engine level. An explicit --optimization-level disables per-graph policies
# in the runner.
DECODE_OPT_ENV = "MUSE_GLIMMER_DECODE_OPT"


def _decode_opt_level() -> int | None:
    v = os.environ.get(DECODE_OPT_ENV, "3").strip().lower() or "3"
    if v in ("off", "0"):
        return None
    if v not in ("1", "2", "3"):
        raise ValueError(f"{DECODE_OPT_ENV}={v!r} not in (off, 1, 2, 3)")
    return int(v)


# vision encoder graph shape knobs (see vision_encoder_bf16.py for the module knobs).
VIS_SMALL_BLOCK_ENV = "MUSE_GLIMMER_VIS_SMALL_BLOCK"


def _vis_small_block(vnc) -> bool:
    """Buckets below the block size compile ONE block of ``bucket`` rows (block = image size)."""
    on = os.environ.get(VIS_SMALL_BLOCK_ENV, "0").strip() == "1"
    return on and vnc.dp_size == 1


def _graph_block_rows(bucket: int, vnc) -> tuple[int, int]:
    """(rows per block, num_blocks) of the encoder graph for ``bucket``."""
    bs, dp = vnc.encoder_attention_block_size, vnc.dp_size
    if bucket < bs and _vis_small_block(vnc):
        if bucket % 128:
            raise ValueError(
                f"{VIS_SMALL_BLOCK_ENV}: bucket {bucket} must be a multiple of 128"
            )
        return bucket, 1
    return bs, math.ceil(math.ceil(bucket / bs) / dp) * dp


def _enc_cache_block(vnc, mu: int) -> int:
    """Merged tokens per encoder-cache block (see factory.encoder_cache_block_size)."""
    from .factory import encoder_cache_block_size

    return encoder_cache_block_size(vnc, mu)


def _cache_blocks_per_graph_block(rows: int, mu: int, cache_block: int) -> int:
    """Cache blocks one encoder-graph block of ``rows`` raw rows writes."""
    return -(-(rows // mu) // cache_block)


def _vis_win_chunks(rows: int) -> int:
    """Window-split chunk count for a block of ``rows`` (0 = no split)."""
    if not vision_win_split() or rows <= WIN_CHUNK:
        return 0
    return max_window_chunks(rows, WIN_CHUNK)


# The decode kernels shard a sliding-window table's prior tokens across the LNC=2
# programs; each shard must be a multiple of 128 tokens, so the whole table must be a
# multiple of 256 tokens. vllm-neuron's runner pads the trimmed table only to 128 tokens
# (window 2048 + one block at block size 32 gives 68 blocks = 2176 tokens), which the
# kernels reject (NCC_INKI016). The model pads it here with the DMA-skip sentinel (-1):
# the padded columns sit after the real blocks, past every position of the trimmed
# frame, so the causal mask hides them and no KV is read for them.
# MUSE_GLIMMER_SWA_TABLE_TOKENS raises the pad target (for example 4096, which lets
# the decode kernel move larger KV DMA chunks); it must stay <= max_model_len.
SWA_TABLE_TOKENS_ENV = "MUSE_GLIMMER_SWA_TABLE_TOKENS"
_PAD_BLOCK = -1


def _swa_table_tokens() -> int:
    v = int(os.environ.get(SWA_TABLE_TOKENS_ENV, "256"))
    if v % 256:
        raise ValueError(f"{SWA_TABLE_TOKENS_ENV}={v} must be a multiple of 256")
    return v


_SWA_TABLE_TOKENS = _swa_table_tokens()


# With --disable-hybrid-kv-cache-manager every layer is in one full-attention KV group,
# so the runner does not trim the sliding-window layers' block table to the window and
# they read the whole context bucket. MUSE_GLIMMER_SWA_MODEL_TRIM=<tokens> makes the model
# trim it to the window itself (the runner's rule, _compute_swa_decode_tensors: the
# window's blocks ending at the block of the newest token), padded with the DMA-skip
# sentinel to <tokens>. The width sets the decode kernel's block-length resize, so it
# must be a width the kernel handles well (3072 or 4096 at block 32; 2304 resizes the
# block length to 1-2 and is slower). 0 (default) = off.
SWA_MODEL_TRIM_ENV = "MUSE_GLIMMER_SWA_MODEL_TRIM"


def _swa_model_trim_tokens() -> int:
    v = int(os.environ.get(SWA_MODEL_TRIM_ENV, "0"))
    if v % 256:
        raise ValueError(f"{SWA_MODEL_TRIM_ENV}={v} must be a multiple of 256")
    return v


def _trim_swa_decode_table(
    attn_metadata: dict,
    table: torch.Tensor,
    positions: torch.Tensor,
    B: int,
    S: int,
    block_size: int,
    sliding_window: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Trim an untrimmed sliding-window decode table to the window (see SWA_MODEL_TRIM_ENV).

    Returns ``(table, swa_kv_pos_offset)``. The table has ``trim_tokens // block_size``
    columns: the window's blocks, then the DMA-skip sentinel. The offset is None (no
    trim) when the trim is off or the table is not wider than that. One result per step
    and block size, cached in ``attn_metadata``, serves every sliding layer.
    """
    width = _swa_model_trim_tokens() // block_size
    n = -(-(sliding_window // block_size + 1) // max(1, 128 // block_size)) * max(
        1, 128 // block_size
    )
    if width == 0 or table.shape[-1] <= width or n > width:
        return table, None
    key = f"_mg_swa_trim_{block_size}_{width}"
    hit = attn_metadata.get(key)
    if hit is not None:
        return hit
    # The newest token of each row sets the window end (the runner uses the context length
    # plus the active tail); padded rows have position 0 and start at block 0.
    last = positions.view(B, S)[:, -1].to(torch.int64)
    start = torch.clamp(last // block_size - (n - 1), min=0)
    idx = start.view(B, 1) + torch.arange(
        n, device=table.device, dtype=torch.int64
    ).view(1, n)
    win = torch.gather(table, 1, idx)
    if width > n:
        win = torch.nn.functional.pad(win, (0, width - n), value=_PAD_BLOCK)
    res = (win, (start * block_size).to(torch.int32))
    attn_metadata[key] = res
    return res


def _pad_swa_decode_table(table: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pad a trimmed sliding-window block table to a multiple of 256 tokens (and at
    least _SWA_TABLE_TOKENS). Shapes only: no Python state keyed on the tensor, so
    Dynamo does not guard on the table object."""
    n = table.shape[-1]
    per = max(1, 256 // block_size)
    want = max(-(-n // per) * per, _SWA_TABLE_TOKENS // block_size)
    if want == n:
        return table
    return torch.nn.functional.pad(table, (0, want - n), value=_PAD_BLOCK)


def _resolve_kv_ptr_groups(layers) -> list[int] | None:
    """``layer_idx -> group id`` keyed on the (k, v) ``data_ptr()`` pair.

    NOT traced: called from ``bind_kv_cache`` only. ``.data_ptr()`` inside the
    trace aborts Dynamo, and the per-layer cache attributes are distinct view
    objects over shared storage, so ``is`` cannot group them. Returns None
    (-> per-layer deferred writes) if a pointer cannot be read.
    """
    try:
        ptr_to_gid: dict[tuple, int] = {}
        group_of: list[int] = []
        for layer in layers:
            attn = layer.self_attn
            if attn.k_cache is None or attn.v_cache is None:
                return None
            # Shapes are in the key too: the coalesced write indexes the first
            # member's view, so all members must view the buffer identically.
            key = (
                int(attn.k_cache.data_ptr()),
                int(attn.v_cache.data_ptr()),
                tuple(attn.k_cache.shape),
                tuple(attn.v_cache.shape),
            )
            group_of.append(ptr_to_gid.setdefault(key, len(ptr_to_gid)))
        return group_of
    except Exception:  # pragma: no cover - defensive
        logger.warning(
            "MuseGlimmer: could not resolve KV data_ptr groups; using per-layer "
            "deferred KV writes.",
            exc_info=True,
        )
        return None


def _issue_decode_kv_writes(writeback: list, group_of: list[int] | None) -> None:
    """Issue the deferred decode KV writes after the layer loop.

    ``writeback`` entries: ``(layer_idx, attn, k_new, v_new, slot_mapping,
    block_size)`` with ``k_new``/``v_new`` ``[nkh, B*S, d]``.

    Byte-identity of the deferral: decode attention runs ``update_cache=False``.
    The kernel (and the torch reference) attends over the PRIOR cache, with the
    prior mask ``iota < pos`` excluding the token's own slot, plus the active
    K/V it holds on chip (the torch reference overlays it into the last S_tkg
    columns). No layer reads the slot written this step, and another layer on the
    same buffer reads only its own KV group's blocks, so moving the writes after
    the loop leaves every attention input unchanged.

    ``group_of is None`` -> per-layer index_put_ calls.
    Otherwise -> one index_put_ per physical buffer. Concatenation is
    valid only for disjoint slots. The members of one buffer come from different
    KV groups (``shared_by`` takes one layer per group), each with its own
    ``slot_mapping`` and its own blocks, so real slots never collide. The
    ``slot_mapping`` object-identity check below (free at trace time) keeps two
    layers of one KV group out of the same concatenation. Decode padding rows
    use NULL_BLOCK_ID (0) -> slot 0 in the reserved null block, which is never
    attended unmasked; duplicate pad writes there are harmless, as they already
    are within one layer.
    """
    if group_of is None:
        for _li, attn, k, v, slot, bsz in writeback:
            attn._write_paged_kv(k, v, slot, bsz)
        return

    groups: dict = {}
    order: list = []
    for item in writeback:
        li, attn, _k, _v, slot, _bsz = item
        gid = group_of[li] if li < len(group_of) else ("solo", li)
        g = groups.get(gid)
        if g is not None and any(slot is s for s in g[1]):
            gid = ("solo", li)  # same slot source: do not concatenate
            g = None
        if g is None:
            g = groups[gid] = [[], []]
            order.append(gid)
        g[0].append(item)
        g[1].append(slot)

    for gid in order:
        items = groups[gid][0]
        if len(items) == 1:
            _li, attn, k, v, slot, bsz = items[0]
            attn._write_paged_kv(k, v, slot, bsz)
            continue
        attn0 = items[0][1]
        idx = [
            attn._paged_kv_indices(slot, bsz, k.device)
            for _li, attn, k, _v, slot, bsz in items
        ]
        d = attn0.head_dim
        kc, vc = attn0.k_cache, attn0.v_cache

        def cat(sel, j):
            return torch.cat([idx[i][j] for i in sel])

        # FP8 KV -> per-layer quantization before the concat (scales differ per layer).
        allr = list(range(len(items)))
        vc.index_put_(
            (cat(allr, 0), cat(allr, 1), cat(allr, 2)),
            torch.cat(
                [_kv_fp8.to_cache(it[1], it[3].reshape(-1, d), "v", vc) for it in items]
            ),
        )
        kc.index_put_(
            (cat(allr, 0), cat(allr, 1), cat(allr, 2)),
            torch.cat(
                [_kv_fp8.to_cache(it[1], it[2].reshape(-1, d), "k", kc) for it in items]
            ),
        )


# ---------------------------------------------------------------------------
# Section 1: Normalization
# ---------------------------------------------------------------------------


class MuseGlimmerRMSNorm(nn.Module):
    """Standard RMSNorm (optionally weightless), computed in fp32.

    HF: ``x * pow(mean(x^2) + eps, -0.5) [* w]`` then cast back. rsqrt and
    pow(-0.5) agree to fp32 rounding.
    """

    def __init__(
        self, dim: int | None, eps: float, dtype: torch.dtype, with_scale: bool
    ):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.with_scale:
            xf = xf * self.weight.to(torch.float32)
        return xf.to(in_dtype)


class MuseGlimmerCenteredRMSNorm(nn.Module):
    """Centered RMSNorm: ``x * rsqrt(mean(x^2) + eps) * (1 + w)``.

    ``w`` is stored as an **fp32** parameter and ``1 + w`` is formed in fp32,
    exactly like HF. Folding ``+1`` into a bf16 weight would round ``1 + w`` to
    8 mantissa bits.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        xf = xf * (1.0 + self.weight)
        return xf.to(in_dtype)


# ---------------------------------------------------------------------------
# Section 2: RoPE (plain 1D, rotate_half, full head_dim; sliding layers only)
# ---------------------------------------------------------------------------


class MuseGlimmerRotaryEmbedding(nn.Module):
    """Default RoPE. inv_freq is computed lazily (meta-tensor rule)."""

    def __init__(self, config: MuseGlimmerTextConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(cos, sin)`` each ``[T, head_dim // 2]`` in fp32."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, self.head_dim, 2, dtype=torch.float32, device=positions.device
                )
                / self.head_dim
            )
        )
        freqs = positions.reshape(-1).to(torch.float32)[:, None] * inv_freq[None, :]
        return freqs.cos(), freqs.sin()


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------


class MuseGlimmerAttention(nn.Module):
    """Gated GQA attention with weightless QK-norm.

    Parallelism (kept from qwen3_vl / gpt_oss):
    - Q heads and the gate are column-sharded; o_proj is row-sharded.
    - KV heads < TP -> replicated (``num_kv_replicas``); rank r owns KV head
      ``r // num_kv_replicas``, which matches HF's repeat_kv grouping.
    - Prefill: SP all-gather -> attention -> reduce-scatter.
    - Decode: fused megakernel (W_out=None) -> gate -> o_proj -> all-reduce.
    """

    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.qk_norm_eps = config.rms_norm_eps
        # <-- MODEL-SPECIFIC: Q multiplier folded into the softmax scale.
        self.scaling = config.attention_scale
        # <-- MODEL-SPECIFIC: sliding (RoPE) vs full (NoPE) per layer.
        self.is_sliding = config.is_sliding(layer_idx)
        self.apply_rope = config.uses_rope(layer_idx)
        self.sliding_window = config.sliding_window if self.is_sliding else None

        # >>> PARALLELISM: TP group + head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible by "
                f"TP={self.world_size}"
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"TP={self.world_size} not a multiple of num_kv_heads="
                    f"{self.num_key_value_heads}"
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"num_kv_heads={self.num_key_value_heads} not divisible by "
                    f"TP={self.world_size}"
                )
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: output gate, sharded exactly like Q.
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # decode fusion flags (read once; MUSE_GLIMMER_DECODE_FUSE).
        self.fuse = _df.decode_fuse_flags()
        self.k_cache = None
        self.v_cache = None
        # FP8 KV state, set in bind_kv_cache by kv_fp8.setup (outside the trace).
        self.kv_fp8 = False
        # Decode K/V written inside the megakernel (MUSE_GLIMMER_KV_INKERNEL), set in kv_fp8.setup.
        self.kv_inkernel = False
        self.k_dq = 1.0
        self.v_dq = 1.0
        _kv_fp8.register_buffers(self)
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        loaders = {
            "qkv_proj": fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
            "gate_proj": sharding_weight_loader(
                shard_dim=1,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
            "o_proj": sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        }
        for name, ld in loaders.items():
            set_weight_loader(getattr(self, f"{name}_weight"), ld)

    def _gate(self, x: torch.Tensor) -> torch.Tensor:
        """sigmoid(x @ Wgate), x [T, H] -> [T, q_size]."""
        return torch.sigmoid(x @ self.gate_proj_weight)

    # ── dispatch ────────────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: dict,
        kv_writeback: list | None = None,
        in_norm: nn.Module | None = None,
    ) -> torch.Tensor:
        """``in_norm``: the input norm was NOT applied by the caller; fold it into the kernel."""
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                kv_writeback,
                in_norm,
            )
        if in_norm is not None:
            hidden_states = in_norm(hidden_states)
        # >>> PARALLELISM: SP all-gather before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def _paged_kv_indices(self, slot_mapping, block_size, device):
        """(block_idx, head_idx, pos_idx) for ``[nkh, T, d]`` values flattened to ``[nkh*T, d]``."""
        nkh = self.num_key_value_heads_per_rank
        n = slot_mapping.shape[0]
        block_idx = (slot_mapping // block_size).repeat(nkh)
        pos_idx = (slot_mapping % block_size).repeat(nkh)
        head_idx = torch.arange(nkh, dtype=torch.long, device=device).repeat_interleave(
            n
        )
        return block_idx, head_idx, pos_idx

    def _write_paged_kv(self, k, v, slot_mapping, block_size):
        """k, v: [nkh, T, d] -> 4D paged cache [blocks, nkh, block, d]."""
        # fp8 caches quantize (scale + clamp) here; already-fp8 values pass through.
        k_q = _kv_fp8.to_cache(self, k.reshape(-1, self.head_dim), "k", self.k_cache)
        v_q = _kv_fp8.to_cache(self, v.reshape(-1, self.head_dim), "v", self.v_cache)
        idx = self._paged_kv_indices(slot_mapping, block_size, k.device)
        self.k_cache.index_put_(idx, k_q)
        self.v_cache.index_put_(idx, v_q)

    def _fp8_decode_mask(
        self,
        attn_metadata,
        pos,
        swa_start,
        B,
        S,
        s_prior,
        block_size,
        kernel_layout=False,
    ):
        """full [s_prior, B, q_heads, S] decode mask for the FP8 path, cached per step.

        The mask depends only on (sliding, s_prior) and the positions. Every SWA KV group
        gets the same ``swa_kv_pos_offset`` values (same context lengths, window and
        block size), so one mask serves all sliding layers and one all full layers.

        ``kernel_layout``: the gated kernel reads a pre-generated mask in the QK-swap
        layout [B, q_heads, S, s_prior] when nkilib selects that path for the shape;
        the transposed copy is cached too, so it is built once per step instead of
        once per layer.
        """
        key = f"_mg_kvfp8_mask_{int(self.is_sliding)}_{s_prior}"
        if kernel_layout:
            tkey = key + "_k"
            m = attn_metadata.get(tkey)
            if m is None:
                m = maybe_transpose_mask_for_qk_swap(
                    self._fp8_decode_mask(
                        attn_metadata, pos, swa_start, B, S, s_prior, block_size
                    ),
                    d_head=self.head_dim,
                    is_fp8_kv=True,
                )
                attn_metadata[tkey] = m
            return m
        m = attn_metadata.get(key)
        if m is not None:
            return m
        m = NF.gen_attention_decode_mask(
            pos_ids=pos.reshape(1, B * S),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S,
            s_prior=s_prior,
            start_pos=swa_start.reshape(1, B * S) if swa_start is not None else None,
            block_len=block_size,
        )
        attn_metadata[key] = m
        return m

    # ── prefill ─────────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # <-- MODEL-SPECIFIC: RoPE only on sliding layers (full layers are NoPE).
        cos_cache = sin_cache = None
        if self.apply_rope:
            cos, sin = position_embeddings
            cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0).to(self.dtype)
            sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0).to(self.dtype)

        # <-- MODEL-SPECIFIC: weightless QK RMSNorm (gamma=None) before RoPE.
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.qk_norm_eps,
            qk_norm_pre_rope_q_gamma=None,
            qk_norm_pre_rope_k_gamma=None,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.reshape(
            tokens, self.num_attention_heads_per_rank, self.head_dim
        ).transpose(0, 1)
        k = k.reshape(
            tokens, self.num_key_value_heads_per_rank, self.head_dim
        ).transpose(0, 1)
        v = v.reshape(
            tokens, self.num_key_value_heads_per_rank, self.head_dim
        ).transpose(0, 1)

        kv_segment_size = meta.get("kv_segment_size")
        self._write_paged_kv(k, v, meta["slot_mapping"], meta["block_size"])

        if kv_segment_size:
            # Chunked (segmented) prefill (BF16 KV; FP8 KV requires single-shot prefill,
            # see kv_fp8._check_single_shot_prefill): attend over the paged cache, which
            # now holds prior chunks plus this chunk.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=meta["block_size"],
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
            )  # [N, D, T]
        else:
            # attention_cte handles GQA natively (q batch N, kv batch N/groups): no K/V replication.
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [N, D, T]
                k.transpose(1, 2),  # [N, D, T]
                v,  # [N, T, D]
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )  # [N, D, T]

        # <-- MODEL-SPECIFIC: sigmoid output gate before o_proj.
        gate = self._gate(hidden_states)  # [T, N*D]
        gate = gate.view(
            tokens, self.num_attention_heads_per_rank, self.head_dim
        ).permute(1, 2, 0)
        attn_output = (attn_output * gate).to(self.dtype)
        out = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(
            0
        )  # [T, H]

        # >>> PARALLELISM: reduce-scatter back to SP layout <<<
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    # ── decode ──────────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: dict,
        kv_writeback: list | None = None,
        in_norm: nn.Module | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        assert tokens == B * S
        swa_off = meta.get("swa_kv_pos_offset")
        if self.sliding_window is not None:
            block_table, model_off = _trim_swa_decode_table(
                attn_metadata,
                block_table,
                positions,
                B,
                S,
                block_size,
                self.sliding_window,
            )
            if model_off is not None:
                swa_off = model_off
            block_table = _pad_swa_decode_table(block_table, block_size)
        nkh = self.num_key_value_heads_per_rank
        d = self.head_dim

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S, hidden)

        cos_k = sin_k = None
        if self.apply_rope:
            cos, sin = position_embeddings  # [T, d/2]
            cos_k = cos.view(B, S, d // 2).permute(2, 0, 1).contiguous().to(self.dtype)
            sin_k = sin.view(B, S, d // 2).permute(2, 0, 1).contiguous().to(self.dtype)

        # In-kernel mask generation: pos_ids (+ SWA window start).
        pos = positions.view(B, S).to(torch.float32)
        swa_start = None
        if self.sliding_window is not None:
            # The runner (hybrid KV cache manager) or the model (_trim_swa_decode_table)
            # trims the SWA block table to the window; the offset is the trimmed-frame
            # start (= start_block * block_size).
            if swa_off is not None:
                pos = torch.clamp(pos - swa_off.view(B, 1).to(torch.float32), min=0.0)
            # HF window: kv > q - W, i.e. start = pos - W + 1 (inclusive).
            swa_start = torch.clamp(pos - (self.sliding_window - 1), min=0.0)

        k_cache, v_cache = self.k_cache, self.v_cache
        table = block_table
        ik_max = _kv_fp8.inkernel_max_bs()
        kv_inkernel = self.kv_inkernel and (ik_max == 0 or B <= ik_max)
        if nkh == 1:
            # 3D [blocks, block, d] cache + 2D table: kernel-eligible. The in-kernel K/V write
            # instead gets the runner's 4-D cache tensors themselves (with the kv-head dim), so
            # its aliased in-place update lands on the bound buffer without a view in between.
            if not kv_inkernel:
                k_cache = k_cache.squeeze(1) if k_cache.dim() == 4 else k_cache
                v_cache = v_cache.squeeze(1) if v_cache.dim() == 4 else v_cache
        elif can_run_kernel(X) and not _decode_torch_forced():
            # GQA reaches the kernel only with a per-head 3D table.
            table = build_per_head_block_table(block_table, nkh)

        on_kernel = can_run_kernel(X) and not _decode_torch_forced()
        # gate + o_proj inside the megakernel (bf16 attention weights, single B*S tile).
        # Only for decode batch buckets >= MUSE_GLIMMER_DECODE_FUSE_GATE_MIN_BS (slower at B=1 on trn2).
        use_gate = (
            "gate" in self.fuse
            and tokens <= 128
            and not _decode_torch_forced()
            and B >= _df.gate_min_bs()
            and (nkh == 1 or on_kernel)
        )
        # fold the input norm into the kernel (gamma = 1 + w in fp32). Without the in-kernel
        # gate the torch gate still needs the normed input, so the norm is computed in torch as well.
        norm_kw = {}
        if in_norm is not None:
            norm_kw = dict(
                rmsnorm_X_enabled=True,
                rmsnorm_X_eps=in_norm.eps,
                rmsnorm_X_gamma=_df.centered_gamma(in_norm),
            )
            if not use_gate:
                hidden_states = in_norm(hidden_states)
                if not on_kernel:  # torch fallback: plain normed input, no fold
                    X = hidden_states.view(B, S, hidden)
                    norm_kw = {}
        early_gate = None
        if "early_gate" in self.fuse and not use_gate:
            # Cheap variant: issue the gate projection before the megakernel (weight DMA overlap).
            early_gate = self._gate(hidden_states)
        # FP8 KV. The kernel quantizes the active K/V with k_scale / v_scale
        # (returns them in fp8) and reads the fp8 cache; the K dequant folds into the
        # softmax scale, the V dequant multiplies the output before the gate.
        kv_q = {}
        softmax_scale = self.scaling
        if self.kv_fp8:
            softmax_scale = self.scaling * self.k_dq
            kv_q = dict(k_scale=self.kv_k_qscale, v_scale=self.kv_v_qscale)
        decode_kwargs = dict(
            X=X,
            W_qkv=self.qkv_proj_weight,
            rmsnorm_X_enabled=False,  # input norm applied by the decoder layer (unless folded, norm_kw)
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.qk_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=None,
            rmsnorm_QK_pre_rope_W_K=None,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            active_blocks_table=table,
            K_cache=k_cache,
            V_cache=v_cache,
            softmax_scale=softmax_scale,
            update_cache=False,
            W_out=None,  # gate must be applied before o_proj
            **kv_q,
        )
        decode_kwargs.update(norm_kw)
        # In-kernel K/V write: the kernel stores this step's K/V at slot_mapping (update_cache=True) and
        # the deferred scatter is skipped for this layer.
        inkernel = kv_inkernel
        if inkernel:
            decode_kwargs["update_cache"] = True
            decode_kwargs["kv_cache_update_idx"] = slot_mapping.view(B, S).to(
                torch.uint32 if on_kernel else slot_mapping.dtype
            )
        if use_gate:
            return self._forward_decode_gated(
                decode_kwargs,
                attn_metadata,
                pos,
                swa_start,
                B,
                S,
                table,
                block_size,
                slot_mapping,
                kv_writeback,
            )
        if _decode_torch_forced():
            from vllm_neuron.functional.attention.attention_decode import (
                _torch_attention_decode_impl,
            )

            s_prior = table.shape[-1] * block_size
            mask = NF.gen_attention_decode_mask(
                pos_ids=pos.reshape(1, B * S),
                bs=B,
                q_head=self.num_attention_heads_per_rank,
                s_active=S,
                s_prior=s_prior,
                start_pos=swa_start.reshape(1, B * S)
                if swa_start is not None
                else None,
                block_len=block_size,
            )
            res = _torch_attention_decode_impl(attention_mask=mask, **decode_kwargs)
            output, K_new, V_new = (res, None, None) if inkernel else res
        else:
            mask_kw = dict(pos_ids=pos, swa_start_pos_ids=swa_start)
            if self.kv_fp8:
                # FP8 + fused mask is not validated per bucket: use the external
                # mask (what attention_decode would build), generated once per step
                # per (sliding, window offset, context) instead of once per layer.
                mask_kw = dict(
                    attention_mask=self._fp8_decode_mask(
                        attn_metadata,
                        pos,
                        swa_start,
                        B,
                        S,
                        table.shape[-1] * block_size,
                        block_size,
                    )
                )
            res = NF.attention_decode(
                K_cache_transposed=False,
                transposed_out=False,
                out_in_sb=False,
                **mask_kw,
                **decode_kwargs,
            )
            output, K_new, V_new = (res, None, None) if inkernel else res

        # output: [B, Nq, d, S] -> [B*S, Nq*d]
        attn = output.permute(0, 3, 1, 2).reshape(B * S, self.q_size)
        gate = early_gate if early_gate is not None else self._gate(hidden_states)
        if self.kv_fp8:
            gate = (
                gate * self.kv_v_dq
            )  # V dequant before the gate (cannot fold into W_out)
        attn = (attn * gate).to(self.dtype)
        out = attn @ self.o_proj_weight  # [B*S, H]

        if inkernel:  # the kernel wrote this step's K/V into the cache
            if self.world_size > 1:
                self.tp_group.all_reduce(out)
            return out
        # Manual KV scatter. K_new: [d, B*nkh, S] (torch) / [d, B, nkh, S] or
        # [d, B, S] (kernel); V_new: [B, nkh, S, d].
        k_new = K_new.reshape(d, B, nkh, S).permute(2, 1, 3, 0).reshape(nkh, B * S, d)
        v_new = V_new.reshape(B, nkh, S, d).permute(1, 0, 2, 3).reshape(nkh, B * S, d)
        if kv_writeback is not None:
            # defer the write past the layer loop (see _issue_decode_kv_writes).
            kv_writeback.append(
                (self.layer_idx, self, k_new, v_new, slot_mapping, block_size)
            )
        else:
            self._write_paged_kv(k_new, v_new, slot_mapping, block_size)

        # >>> PARALLELISM: TP all-reduce of o_proj partials <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out

    def _forward_decode_gated(
        self,
        kw,
        attn_metadata,
        pos,
        swa_start,
        B,
        S,
        table,
        block_size,
        slot_mapping,
        kv_writeback,
    ):
        """megakernel with the sigmoid gate and o_proj in SBUF (``gate_decode``)."""
        from .gate_decode import gated_attention_decode

        mask_kw = dict(pos_ids=pos, swa_start_pos_ids=swa_start)
        if self.kv_fp8:
            mask_kw = dict(
                attention_mask=self._fp8_decode_mask(
                    attn_metadata,
                    pos,
                    swa_start,
                    B,
                    S,
                    table.shape[-1] * block_size,
                    block_size,
                    kernel_layout=can_run_kernel(kw["X"])
                    and not _decode_torch_forced(),
                )
            )
        out, K_new, V_new = gated_attention_decode(
            X=kw["X"],
            W_qkv=kw["W_qkv"],
            W_gate=self.gate_proj_weight,
            W_out=self.o_proj_weight,
            K_cache=kw["K_cache"],
            V_cache=kw["V_cache"],
            active_blocks_table=table,
            softmax_scale=kw["softmax_scale"],
            qk_norm_eps=self.qk_norm_eps,
            cos=kw["cos"],
            sin=kw["sin"],
            rmsnorm_X_enabled=kw["rmsnorm_X_enabled"],
            rmsnorm_X_eps=kw.get("rmsnorm_X_eps"),
            rmsnorm_X_gamma=kw.get("rmsnorm_X_gamma"),
            k_scale=kw.get("k_scale"),
            v_scale=kw.get("v_scale"),
            # FP8 KV: V dequant folded into the gate (compile-time float; the NEFF then depends on the
            # calibration, unlike the unfused path that reads the kv_v_dq buffer).
            gate_dq=self.v_dq if self.kv_fp8 else 1.0,
            force_torch=_decode_torch_forced(),
            kv_cache_update_idx=kw.get("kv_cache_update_idx"),
            **mask_kw,
        )
        out = out.reshape(B * S, self.hidden_size)
        if kw.get("update_cache"):  # in-kernel K/V write (MUSE_GLIMMER_KV_INKERNEL)
            if self.world_size > 1:
                self.tp_group.all_reduce(out)
            return out
        nkh, d = self.num_key_value_heads_per_rank, self.head_dim
        k_new = K_new.reshape(d, B, nkh, S).permute(2, 1, 3, 0).reshape(nkh, B * S, d)
        v_new = V_new.reshape(B, nkh, S, d).permute(1, 0, 2, 3).reshape(nkh, B * S, d)
        if kv_writeback is not None:
            kv_writeback.append(
                (self.layer_idx, self, k_new, v_new, slot_mapping, block_size)
            )
        else:
            self._write_paged_kv(k_new, v_new, slot_mapping, block_size)
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out


# ---------------------------------------------------------------------------
# Section 4: MLP (SwiGLU)
# ---------------------------------------------------------------------------

# nkilib mlp picks TKG for B*S <= 96 (TKG_BS_SEQLEN_THRESHOLD); TKG ROW takes bf16 input.
_MLP_TKG_MAX_T = 96
# MUSE_GLIMMER_MLP_TKG_MAX_T (default 128; 96 = nkilib default threshold): FP8 decode batches of 97..N rows also take the TKG
# ROW kernel (ComputationMode.DECODE: bf16 activations x fp8 weights, one 128-row BxS tile, the same kernel as
# <= 96 rows) instead of rmsnorm_quant(ROW) + CTE ROW (dynamic per-row fp8 activations). trn2, 128-row decode
# graph: MLP 474 -> 360 us/layer, step 58.4 -> 52.9 ms; greedy-agreement and gsm8k checks unchanged. Prefill is unchanged.
_MLP_TKG_FORCE_MAX_T = max(
    _MLP_TKG_MAX_T,
    min(128, int(os.environ.get("MUSE_GLIMMER_MLP_TKG_MAX_T", "128") or 128)),
)
# The nkilib mlp CTE ROW kernel fails kernel validation ("Stack out of memory",
# NCC_INKI016, allocate_intermediate_tensor_tile in row quantization) for T >= 1024 at
# H=6656 / I=5120 per rank; 512 passes. Rows are independent (per-row activation
# scales), so prefill is split into row chunks of MUSE_GLIMMER_FP8_CTE_CHUNK rows
# (default 512) when T is a multiple of it. 0 disables chunking.
_MLP_CTE_ROW_CHUNK = int(os.environ.get("MUSE_GLIMMER_FP8_CTE_CHUNK", "512") or 0)


# MUSE_GLIMMER_PREFILL_FUSED_ADD_NORM (default 0): in prefill, fuse each residual add with the following centered
# RMSNorm (pre-FFN norm, and the next layer's input norm) into one nkilib rmsnorm_residual_prefill call: the add runs in
# the DMA engines during the load and the sum is returned as the next residual.
_PREFILL_FUSED_ADD_NORM = (
    os.environ.get("MUSE_GLIMMER_PREFILL_FUSED_ADD_NORM", "0") == "1"
)
# MUSE_GLIMMER_PREFILL_QUANT_BEFORE_AG (default 1): in the SP prefill MLP, row-quantize this rank's rows to FP8
# before the all-gather (gather fp8 instead of bf16, quant on T/tp rows instead of T). Bit-exact on the CPU path; on
# trn2 61/66 eq prompts give bit-identical step-0 logits, and the long-prompt differences stay inside the existing
# Neuron-vs-HF band. TTFT -6.1 / -2.7 / -3.2 % at 1k / 4k / 8k. `0` restores gather-then-quant.
_PREFILL_QUANT_BEFORE_AG = (
    os.environ.get("MUSE_GLIMMER_PREFILL_QUANT_BEFORE_AG", "1") == "1"
)


class MuseGlimmerMLP(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError("intermediate_size must be divisible by TP")
        inter = config.intermediate_size // self.world_size
        H = config.hidden_size
        dt = config.torch_dtype
        # A str, not a torch.dtype attribute (Dynamo warm restore); wrap_nki takes it as is.
        self.out_dtype_name = str(dt).removeprefix("torch.")
        # FP8 (ROW: per-output-channel weight scales, dynamic per-token activations).
        self.fp8 = "mlp" in _fp8.fp8_modules()
        if self.fp8:
            ip = _fp8.round_up(
                inter, _fp8.FP8_I_ALIGN
            )  # zero-padded intermediate (see fp8.py)
            f8 = _fp8.FP8_DTYPE
            self.gate_proj_weight = nn.Parameter(
                torch.empty(H, ip, dtype=f8), requires_grad=False
            )
            self.up_proj_weight = nn.Parameter(
                torch.empty(H, ip, dtype=f8), requires_grad=False
            )
            self.down_proj_weight = nn.Parameter(
                torch.empty(ip, H, dtype=f8), requires_grad=False
            )
            self.gate_w_scale = nn.Parameter(
                torch.empty(_fp8.PMAX, ip, dtype=torch.float32), requires_grad=False
            )
            self.up_w_scale = nn.Parameter(
                torch.empty(_fp8.PMAX, ip, dtype=torch.float32), requires_grad=False
            )
            self.down_w_scale = nn.Parameter(
                torch.empty(_fp8.PMAX, H, dtype=torch.float32), requires_grad=False
            )
            kw = dict(num_shards=self.world_size, shard_size=inter, pad_to=ip)
            for name in ("gate_proj_weight", "up_proj_weight"):
                set_weight_loader(
                    getattr(self, name), _fp8.fp8_weight_loader(shard_out=True, **kw)
                )
            for name in ("gate_w_scale", "up_w_scale"):
                set_weight_loader(
                    getattr(self, name), _fp8.fp8_scale_loader(shard_out=True, **kw)
                )
            set_weight_loader(
                self.down_proj_weight, _fp8.fp8_weight_loader(shard_out=False, **kw)
            )
            set_weight_loader(
                self.down_w_scale, _fp8.fp8_scale_loader(shard_out=False, **kw)
            )
            return
        self.gate_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dt))
        self.up_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dt))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, H, dtype=dt))
        col = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        row = sharding_weight_loader(
            shard_dim=0,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, col)
        set_weight_loader(self.up_proj_weight, col)
        set_weight_loader(self.down_proj_weight, row)

    def _mlp_fp8(self, x: torch.Tensor, is_prefill: bool = True) -> torch.Tensor:
        if not is_prefill and _MLP_TKG_MAX_T < x.shape[0] <= _MLP_TKG_FORCE_MAX_T:
            return self._mlp_fp8_call(x, computation_mode=ComputationMode.DECODE)
        if x.shape[0] > _MLP_TKG_MAX_T:
            # CTE (prefill / large T): the ROW CTE kernel needs a pre-quantized input,
            # [T, H+4] fp8 with the per-token fp32 dequant scale in the tail.
            # ln_w is unused by NO_NORM; it is only shape-checked by the API.
            return self._mlp_fp8_cte(_fp8_ops.row_quant(x))
        return self._mlp_fp8_call(x)

    def _mlp_fp8_cte(self, xq: torch.Tensor) -> torch.Tensor:
        """CTE ROW MLP on pre-quantized rows, in ``MUSE_GLIMMER_FP8_CTE_CHUNK``-row chunks."""
        C = _MLP_CTE_ROW_CHUNK
        if C and xq.shape[0] > C and xq.shape[0] % C == 0:
            return torch.cat([self._mlp_fp8_call(c) for c in torch.split(xq, C)], dim=0)
        return self._mlp_fp8_call(xq)

    def _mlp_fp8_call(self, x: torch.Tensor, **kw) -> torch.Tensor:
        return _fp8_ops.row_mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            self.gate_w_scale,
            self.up_w_scale,
            self.down_w_scale,
            output_dtype=self.out_dtype_name,
            **kw,
        )

    def forward_fused_decode(
        self, residual: torch.Tensor, attn_out: torch.Tensor, norm
    ) -> tuple:
        """(residual + attn_out) -> centered RMSNorm (gamma = 1 + w, fp32) -> MLP, in one NF.mlp
        call (TKG fused add + norm). Returns ``(mlp_out, residual + attn_out)``; mlp_out is all-reduced."""
        kw = dict(
            eps=norm.eps,
            ln_w=_df.centered_gamma(norm),
            norm_type=NormType.RMS_NORM,
            fused_add_tensor=attn_out,
            store_fused_add_result=True,
        )
        if self.fp8:
            out, hsum = _fp8_ops.row_mlp(
                residual,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                self.gate_w_scale,
                self.up_w_scale,
                self.down_w_scale,
                output_dtype=self.out_dtype_name,
                **kw,
            )
        else:
            out, hsum = NF.mlp(
                residual,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                **kw,
            )
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out, hsum.to(residual.dtype)

    def _forward_prefill_quant_then_gather(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """SP prefill MLP with the ROW activation quant moved BEFORE the all-gather
        (MUSE_GLIMMER_PREFILL_QUANT_BEFORE_AG): quantize this rank's [T/tp, H] rows to [T/tp, H+4] fp8
        (4x fewer rows for the quant kernel), all-gather the fp8 rows (half the bf16 bytes), then run
        the CTE MLP on the gathered pre-quantized rows. Per-row quantization commutes with a row gather,
        so the MLP input is bit-identical to quantizing after the gather."""
        xq = _fp8_ops.row_quant(hidden_states)
        # all-gather as raw bytes (fp8 payload + packed fp32 scale): byte-exact, dtype-agnostic
        xg = self.tp_group.all_gather(xq.view(torch.uint8), dim=0).view(xq.dtype)
        out = self._mlp_fp8_cte(xg)
        return self.tp_group.reduce_scatter(out, dim=0)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if (
            is_prefill
            and self.world_size > 1
            and self.fp8
            and _PREFILL_QUANT_BEFORE_AG
            and hidden_states.shape[0] * self.world_size > _MLP_TKG_MAX_T
        ):
            return self._forward_prefill_quant_then_gather(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        if self.fp8:
            out = self._mlp_fp8(hidden_states, is_prefill)
        else:
            out = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )
        if self.world_size > 1:
            if is_prefill:
                out = self.tp_group.reduce_scatter(out, dim=0)
            else:
                self.tp_group.all_reduce(out)
        return out


# ---------------------------------------------------------------------------
# Section 5: Decoder layer (sandwich norms)
# ---------------------------------------------------------------------------


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        H = config.hidden_size
        self.input_layernorm = MuseGlimmerCenteredRMSNorm(H, config.rms_norm_eps)
        self.post_attention_layernorm = MuseGlimmerCenteredRMSNorm(
            H, config.post_norm_eps
        )
        self.pre_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(
            H, config.rms_norm_eps
        )
        self.post_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(
            H, config.post_norm_eps
        )
        self.self_attn = MuseGlimmerAttention(config, layer_idx)
        self.mlp = MuseGlimmerMLP(config)

    def forward(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        is_prefill,
        kv_writeback=None,
        pending=None,
    ):
        """``pending``: the previous layer's un-added FFN output (MUSE_GLIMMER_PREFILL_FUSED_ADD_NORM, prefill).
        Then ``hidden_states`` is that layer's residual, and the add is fused into this layer's input norm.
        With ``return_pending`` set on the layer, the end-of-layer add is left to the next layer the same way:
        the return value is ``(residual, h)`` instead of ``residual + h``."""
        fuse = self.self_attn.fuse if not is_prefill else ()
        T = hidden_states.shape[0]
        if pending is not None:
            x, hidden_states = NF.rmsnorm_residual_prefill(
                pending,
                _df.centered_gamma(self.input_layernorm),
                hidden_states,
                eps=self.input_layernorm.eps,
            )
            residual = hidden_states
            h = self.self_attn(
                x, positions, position_embeddings, attn_metadata, kv_writeback
            )
            h = self.post_attention_layernorm(h)
            return self._ffn(h, residual, fuse, T, is_prefill)
        residual = hidden_states
        if "norm" in fuse:  # input norm folded into the decode megakernel
            h = self.self_attn(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                kv_writeback,
                in_norm=self.input_layernorm,
            )
        else:
            h = self.self_attn(
                self.input_layernorm(hidden_states),
                positions,
                position_embeddings,
                attn_metadata,
                kv_writeback,
            )
        h = self.post_attention_layernorm(h)
        return self._ffn(h, residual, fuse, T, is_prefill)

    def _ffn(self, h, residual, fuse, T, is_prefill):
        if (
            "ffn" in fuse and T <= _MLP_TKG_MAX_T
        ):  # residual add + pre-FFN norm inside NF.mlp
            h, residual = self.mlp.forward_fused_decode(
                residual, h, self.pre_feedforward_layernorm
            )
        elif is_prefill and _PREFILL_FUSED_ADD_NORM and T >= 128:
            # residual add + pre-FFN centered RMSNorm in one nkilib kernel (prefill, SP rows).
            h, residual = NF.rmsnorm_residual_prefill(
                h,
                _df.centered_gamma(self.pre_feedforward_layernorm),
                residual,
                eps=self.pre_feedforward_layernorm.eps,
            )
            h = self.mlp(h, is_prefill=is_prefill)
        else:
            hidden_states = residual + h
            residual = hidden_states
            h = self.pre_feedforward_layernorm(hidden_states)
            h = self.mlp(h, is_prefill=is_prefill)
        h = self.post_feedforward_layernorm(h)
        if getattr(self, "return_pending", False) and is_prefill:
            return residual, h
        return residual + h


# ---------------------------------------------------------------------------
# Section 6: Backbone
# ---------------------------------------------------------------------------


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, config: MuseGlimmerTextConfig):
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
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )
        # <-- MODEL-SPECIFIC: weightless norm right after the embedding lookup.
        self.embed_norm = MuseGlimmerRMSNorm(
            None, config.rms_norm_eps, config.torch_dtype, with_scale=False
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = MuseGlimmerRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype, with_scale=True
        )
        self.rotary_emb = MuseGlimmerRotaryEmbedding(config)
        # layer_idx -> physical (k_ptr, v_ptr) group id, resolved in bind_kv_cache
        # (outside the trace). None -> per-layer deferred writes.
        self.kv_ptr_group_of: list[int] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta0 = attn_metadata["layers.0.self_attn"]
        is_prefill = meta0["max_query_len"] > meta0["decode_token_threshold"]

        # >>> PARALLELISM: embedding reduce-scatters (SP) in prefill <<<
        h = self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank)
        h = self.embed_norm(h)

        # Vision features replace placeholder rows AFTER embed_norm (HF order).
        # vllm-neuron 0.32 contract: the whole encoder-cache buffer + one flat cache
        # slot per batch position (text positions hold an out-of-range slot). The SP
        # rank comes from the runtime tensor so every rank traces one graph (SPMD).
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            h, _ = merge_multimodal_embeddings(
                h,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        position_embeddings = self.rotary_emb(positions)

        # decode KV writes are deferred past the layer loop (see _issue_decode_kv_writes).
        kv_writeback = [] if not is_prefill else None
        # MUSE_GLIMMER_PREFILL_FUSED_ADD_NORM: in prefill each layer's end-of-layer residual add is fused into
        # the next layer's input norm (one nkilib rmsnorm_residual_prefill per boundary).
        fuse_bound = is_prefill and _PREFILL_FUSED_ADD_NORM and h.shape[0] >= 128
        pending = None
        n = len(self.layers)
        for idx, layer in enumerate(self.layers):
            layer.return_pending = fuse_bound and idx + 1 < n
            out = layer(
                h,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
                kv_writeback,
                pending=pending,
            )
            if isinstance(out, tuple):
                h, pending = out
            else:
                h, pending = out, None
        if pending is not None:
            h = h + pending
        if kv_writeback:
            _issue_decode_kv_writes(kv_writeback, self.kv_ptr_group_of)

        h = self.norm(h)
        if is_prefill and self.world_size > 1:
            h = self.tp_group.all_gather(h, dim=0)
        return h


# ---------------------------------------------------------------------------
# Section 7: Top-level model (LM head, softcap, KV spec, weight loading)
# ---------------------------------------------------------------------------

HF_TEXT_PREFIX = "model.language_model"


class MuseGlimmerForConditionalGeneration(nn.Module):
    """MuseGlimmer multimodal model: text decoder + perception encoder."""

    def __init__(self, config: MuseGlimmerConfig):
        super().__init__()
        vnc = config.vision_config.neuron_config if config.vision_config else None
        self.mm_encoder_only = bool(vnc and vnc.mm_encoder_only)
        self.mm_language_model_only = bool(vnc and vnc.mm_language_model_only)
        if self.mm_encoder_only:
            raise NotImplementedError(
                "MuseGlimmer: mm_encoder_only (vision-only EPD pool) is not "
                "supported yet; run the monolithic model."
            )
        self.config = config
        self.text_config = config.text_config
        tc = config.text_config

        # Vision tower (skipped on a language-only pool).
        self.visual = (
            None if self.mm_language_model_only else MuseGlimmerVisionModel(config)
        )

        self.language_model = MuseGlimmerTextModel(tc)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = tc.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or debug_logits

        if tc.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size={tc.vocab_size} not divisible by TP={self.world_size}"
            )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            tc.hidden_size,
            tc.vocab_size,
            bias=False,
            dtype=tc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=0,
                shard_size=tc.vocab_size // self.world_size,
                num_shards=self.world_size,
                pad_dim=1,
                padded_size=tc.hidden_size,
                unpadded_size=tc.hidden_size,
            ),
        )
        self.sampler = (
            Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )
            if self.on_device_sampling_config is not None
            else None
        )
        # <-- MODEL-SPECIFIC: logit multiplier + tanh softcap (Python floats).
        self.logit_softcap = float(tc.final_logit_softcapping)
        self.logit_pre_scale = float(tc.output_multiplier) / self.logit_softcap

    def _softcap(self, logits: torch.Tensor) -> torch.Tensor:
        """``cap * tanh(logits * mult / cap)`` in fp32 (elementwise, so it
        commutes with vocab sharding and is applied before sampling and
        before the logprobs gather)."""
        return (
            torch.tanh(logits.to(torch.float32) * self.logit_pre_scale)
            * self.logit_softcap
        )

    @property
    def compiler_args_for(self):
        """per-graph neuronx-cc policy (decode graph -O, ``MUSE_GLIMMER_DECODE_OPT``).

        The runner enables per-graph args when this attribute is not None. With
        ``MUSE_GLIMMER_DECODE_OPT=off`` it is None and every graph keeps the engine level.
        """
        level = _decode_opt_level()
        vis = vision_opt_level()  # encoder graph -O (MUSE_GLIMMER_VIS_OPT)
        if level is None and vis is None:
            return None
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        def policy(graph_type, example_inputs, base):
            base = list(base or [])
            if graph_type == "decode" and level is not None:
                return with_optimization_level(base, level)
            if graph_type == "encoder" and vis is not None:
                return with_optimization_level(base, vis)
            return base

        return policy

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ):
        if kwargs.get("encoder_block_ids") is not None:
            raise ValueError(
                "This vllm-neuron passes encoder_block_ids encoder merge inputs; the "
                "optimized Muse-Glimmer needs vllm-neuron >= 0.32 (encoder_slot_mapping)."
            )
        positions = positions.to(torch.int32)
        meta0 = attn_metadata["layers.0.self_attn"]
        is_prefill = meta0["max_query_len"] > meta0["decode_token_threshold"]
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "speculative decoding is not supported for the optimized Muse-Glimmer"
            )

        h = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        h = torch.index_select(h, dim=0, index=sampling_positions)
        logits = self._softcap(self.lm_head(h))

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled, gathered_logits

    # ── multimodal ──────────────────────────────────────────────────────

    # no_grad: the runner calls this outside a grad-free context; without it the
    # encoder-cache index_put_ keeps every activation's autograd graph alive (CPU mode
    # leaked ~9 GB per 4096-patch image).
    @torch.no_grad()
    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Encode images or videos and write their features into the on-device encoder cache.

        Flow (as qwen3_vl): allocate cache blocks per item -> pick a vision
        bucket -> one-item-per-block packing -> CPU preprocessing in the
        MuseGlimmer pack order -> VE graph scatter-writes into the cache.

        Video (``pixel_values_videos`` / ``video_grid_thw``) uses the image path
        unchanged: HF ``get_video_features`` == ``get_image_features``, and the
        HF ViT attends per temporal group (``cu_seqlens`` repeats ``h*w`` ``t``
        times; windows never cross a group). Each ``[T, H, W]`` row therefore
        becomes ``T`` items ``[1, H, W]`` that share the video's block run
        (``group_ids``): a block holds whole temporal groups, each with its own
        full/window bounds, RoPE and position taps, so the features equal HF's.
        A group must fit in one block (``H*W <= encoder_attention_block_size``);
        a video spans ``ceil(T / (block // (H*W)))`` blocks, non-last blocks
        may carry a pad tail recorded in ``tokens_per_block``.
        """
        if self.visual is None:
            raise RuntimeError(
                "MuseGlimmer: vision tower not built (mm_language_model_only)"
            )
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError(
                "embed_multimodal: images and videos must come in separate calls"
            )
        is_video = pixel_values is None and pixel_values_videos is not None
        if is_video:
            pixel_values, image_grid_thw = pixel_values_videos, video_grid_thw
        if pixel_values is None or image_grid_thw is None:
            raise ValueError(
                "embed_multimodal requires (pixel_values, image_grid_thw) or "
                "(pixel_values_videos, video_grid_thw)"
            )

        cache = encoder_cache
        vc = self.config.vision_config
        vnc = vc.neuron_config
        t0 = _time.perf_counter()
        mu = vc.merge_size**2
        block_size = vnc.encoder_attention_block_size
        grid_thw = image_grid_thw.to(torch.int64).reshape(-1, 3)
        rows = grid_thw.tolist()
        if len(mm_hashes) != len(rows):
            raise ValueError(f"{len(mm_hashes)} mm_hashes for {len(rows)} items")

        if is_video:
            grid_ve, group_ids, tpb = plan_video_items(
                grid_thw, block_size, vc.merge_size
            )
        else:
            for t, h, w in rows:
                if t * h * w > block_size:
                    raise ValueError(
                        f"encoder_attention_block_size={block_size} < image patches {t * h * w}; "
                        "an image must fit in one block. Increase the block size / bucket "
                        "or lower mm_processor_kwargs max_image_tokens."
                    )
            grid_ve = grid_thw
            group_ids = None
            tpb = [
                cache.dense_tokens_per_block(t * h * w // mu, block_size // mu)
                for t, h, w in rows
            ]
        # tpb[i]: merged tokens per encoder-graph block of item i. A cache block may be
        # smaller than a graph block (MUSE_GLIMMER_ENC_CACHE_BLOCK): each graph block then
        # takes ceil(tokens / cache block) cache blocks.
        cb = cache.block_size
        split = cb < block_size // mu
        block_map = [
            cache.allocate(
                mm_hashes[i],
                [n for g in tpb[i] for n in cache.dense_tokens_per_block(g, cb)],
            )
            if split
            else cache.allocate(mm_hashes[i], tpb[i])
            for i in range(len(rows))
        ]
        tokens = [int(t * h * w) for t, h, w in grid_ve.tolist()]
        required_blocks = sum(len(g) for g in tpb)
        _bucket, num_blocks = select_vision_bucket(
            max(sum(tokens), required_blocks * block_size),
            vnc.num_encoder_input_buckets,
            block_size,
            dp_size=vnc.dp_size,
        )
        # (MUSE_GLIMMER_VIS_SMALL_BLOCK): one-block requests run the smallest
        # bucket that holds them; a bucket below the block size is ONE block of `bucket` rows.
        blk_rows = block_size
        if required_blocks == 1 and _vis_small_block(vnc):
            _bucket = min(b for b in vnc.num_encoder_input_buckets if b >= sum(tokens))
            blk_rows, num_blocks = _graph_block_rows(_bucket, vnc)
        assignment = pack_items_per_block(tokens, blk_rows, num_blocks, group_ids)
        packed = pack_vision_inputs(
            pixel_values.reshape(-1, vc.patch_dim),
            grid_ve,
            assignment,
            head_dim=vc.head_dim,
            rope_theta=vc.rope_theta,
            num_grid_per_side=vc.pos_emb_height,
            merge_size=vc.merge_size,
            rope_dtype=self.visual.dtype,
            win_chunks=_vis_win_chunks(blk_rows),
            win_chunk=WIN_CHUNK,
        )
        flat = [b for blocks in block_map for b in blocks]
        cache_write_ids = None
        if split:
            # graph block j -> its K cache-block slots (scratch-padded), in item order.
            K = _cache_blocks_per_graph_block(blk_rows, mu, cb)
            slots = []
            for i, graph_tokens in enumerate(tpb):
                it = iter(block_map[i])
                for g in graph_tokens:
                    n = -(-g // cb)
                    slots += [next(it) for _ in range(n)] + [cache.scratch_block_id] * (
                        K - n
                    )
            slots += [cache.scratch_block_id] * (num_blocks * K - len(slots))
            cache_write_ids = torch.tensor(slots, dtype=torch.int64)
            flat = flat[:0]
        write_ids = torch.tensor(
            flat + [cache.scratch_block_id] * (num_blocks - len(flat)),
            dtype=torch.int64,
        )
        t1 = _time.perf_counter()

        device = next(self.visual.parameters()).device
        kw = packed.as_kwargs()
        kw["pixel_values"] = kw["pixel_values"].to(self.visual.dtype)
        if cache_write_ids is not None:
            kw["cache_write_ids"] = cache_write_ids
        kw = {k: v.to(device) for k, v in kw.items()}
        write_dev = write_ids.to(device)
        with self._scoped_encoder_args():
            self.visual(
                **kw, encoder_cache_buffer=cache.buffer, write_block_ids=write_dev
            )
        logger.debug(
            "[embed_multimodal] %d %s, %d patches, %d blocks: cpu=%.1fms device=%.1fms",
            len(grid_thw),
            "videos" if is_video else "images",
            sum(tokens),
            num_blocks,
            (t1 - t0) * 1e3,
            (_time.perf_counter() - t1) * 1e3,
        )

    def _scoped_encoder_args(self):
        """scope the "encoder" per-graph compiler args (MUSE_GLIMMER_VIS_OPT) for the VE call."""
        from contextlib import nullcontext

        base = getattr(self, "_neuron_base_compiler_args", None)
        policy = self.compiler_args_for
        # Unset knob: no scope, the plain call (same graph hash as warmup).
        if base is None or policy is None or vision_opt_level() is None:
            return nullcontext()
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        return scoped_compiler_args(policy("encoder", None, base))

    def get_encoder(self) -> torch.nn.Module | None:
        """The vision tower (None on a language-only pool)."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Shape-only inputs for ``self.visual`` warmup / tracing (per bucket)."""
        vc = self.config.vision_config
        bs, nb = _graph_block_rows(bucket, encoder_neuron_config)
        mu = vc.merge_size**2
        z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        win = {}
        K = _vis_win_chunks(bs)
        if K:  # chunk gather/scatter + chunk-local bounds
            win = {
                "win_gather": z(nb, K * WIN_CHUNK, dtype=torch.int64),
                "win_scatter": z(nb, bs, dtype=torch.int64),
                "win_bound_min": z(nb * K, WIN_CHUNK, 1, dtype=torch.int32),
                "win_bound_max": z(nb * K, WIN_CHUNK, 1, dtype=torch.int32),
            }
        cw = {}
        cb = _enc_cache_block(encoder_neuron_config, mu)
        if cb < encoder_neuron_config.encoder_attention_block_size // mu:
            cw = {
                "cache_write_ids": z(
                    nb * _cache_blocks_per_graph_block(bs, mu, cb), dtype=torch.int64
                )
            }
        # One encoder-cache block id per graph block. vllm-neuron 0.32 no longer adds it
        # to the warmup inputs, so the model returns it here, in the same order as
        # embed_multimodal passes it (after encoder_cache_buffer, which the runner adds).
        wb = {"write_block_ids": z(nb, dtype=torch.int64)}
        return (
            {
                "pixel_values": z(nb, bs, vc.patch_dim, dtype=self.visual.dtype),
                "pos_emb_idx": z(4, nb, bs, dtype=torch.int32),
                "pos_emb_weight": z(4, nb, bs, dtype=torch.float32),
                "cos": z(nb, bs, vc.head_dim, dtype=torch.float32),
                "sin": z(nb, bs, vc.head_dim, dtype=torch.float32),
                "bound_min": z(nb, bs, 1, dtype=torch.int32),
                "bound_max": z(nb, bs, 1, dtype=torch.int32),
                "window_bound_min": z(nb, bs, 1, dtype=torch.int32),
                "window_bound_max": z(nb, bs, 1, dtype=torch.int32),
                # Built on CPU then moved: aten::repeat (unfold) has no neuron impl.
                "merged_order": torch.arange(bs // mu, dtype=torch.int64)
                .repeat(nb, 1)
                .to(device)
                if device != torch.device("meta")
                else z(nb, bs // mu, dtype=torch.int64),
            }
            | win
            | cw
            | wb
        )  # same kwarg order as embed_multimodal (PackedVisionInputs field order)

    # ── construction ────────────────────────────────────────────────────

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ):
        config = MuseGlimmerConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV cache ────────────────────────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    # <-- MODEL-SPECIFIC: per-layer SWA -> SlidingWindowSpec
                    sliding_window_size=attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise Exception(f"KV cache for layer {name} not initialized")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]
        # resolve physical-buffer groups here, never inside the trace.
        lm = self.language_model
        _kv_fp8.setup(lm.layers)  # FP8 KV scales (no-op for a bf16 cache)
        lm.kv_ptr_group_of = _resolve_kv_ptr_groups(lm.layers)
        if lm.kv_ptr_group_of is not None:
            groups: dict[int, list[int]] = {}
            for i, g in enumerate(lm.kv_ptr_group_of):
                groups.setdefault(g, []).append(i)
            logger.info(
                "MuseGlimmer KV: %d layers -> %d physical (k,v) buffers: %s",
                len(lm.layers),
                len(groups),
                list(groups.values()),
            )

    # ── weights ─────────────────────────────────────────────────────────

    def build_text_weight_mappings(self) -> dict[str, str | list[str]]:
        m: dict[str, str | list[str]] = {}
        for i in range(len(self.language_model.layers)):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            ours = f"language_model.layers.{i}"
            m[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            m[f"{ours}.self_attn.gate_proj_weight"] = f"{hf}.self_attn.gate_proj.weight"
            m[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
            for n in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                m[f"{ours}.{n}.weight"] = f"{hf}.{n}.weight"
            for p in ("gate_proj", "up_proj", "down_proj"):
                m[f"{ours}.mlp.{p}_weight"] = f"{hf}.mlp.{p}.weight"
                if self.language_model.layers[i].mlp.fp8:
                    # the scale is derived from the same BF16 tensor at load time.
                    m[f"{ours}.mlp.{p.split('_')[0]}_w_scale"] = f"{hf}.mlp.{p}.weight"
        m["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        m["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        m["lm_head.weight"] = "lm_head.weight"
        return m

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        mappings = self.build_text_weight_mappings()
        params = {
            n: p for n, p in self.named_parameters() if not n.startswith("visual.")
        }
        unmapped = sorted(set(params) - set(mappings))
        if unmapped:
            raise RuntimeError(
                f"MuseGlimmer: parameters without a checkpoint mapping: {unmapped}"
            )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        visual, self.visual = (
            self.visual,
            None,
        )  # text-TP load must not see vision params
        try:
            sd = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device, strict=True
            ).state_dict
        finally:
            self.visual = visual
        # Keep each parameter's own dtype: bf16 weights, fp32 centered-norm w.
        for name, tensor in sd.items():
            want = params[name].dtype
            if tensor.dtype != want:
                sd[name] = tensor.to(want)
        missing = sorted(set(params) - set(sd))
        if missing:
            raise RuntimeError(f"MuseGlimmer: checkpoint did not provide: {missing}")
        self.load_state_dict(sd, strict=False, assign=True)
        _kv_fp8.load_scales(self.language_model.layers)  # (unused with a bf16 cache)
        # Vision tower (model.vision_tower.*, vision_adapter, vision_projection) on the
        # vision TP group (DP: full copy per rank).
        if self.visual is not None:
            self.visual.load_weights(checkpoint_path, device="cpu", cache_dir=cache_dir)
