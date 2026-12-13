# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Mellum BF16 Implementation
==========================

Implementation of Mellum (``MellumForCausalLM``) for the Neuron backend. The
attention with per-head QK-norm follows the Qwen3 model of vLLM Neuron. The
sliding-window layers and the expert-parallel MoE block follow its GPT-OSS
model.

Reference model: JetBrains/Mellum2.1-12B-A2.5B-Thinking (text-only).
  - 28 layers. The layer types repeat [sliding x3, full]. The window is 1024.
  - GQA with 32 query heads, 4 KV heads and head_dim 128. No bias.
  - Per-head QK RMSNorm before RoPE.
  - The full-attention layers use YaRN RoPE (factor 16, attention factor 1.277).
    The sliding layers use the default RoPE. Both use rope_theta 500000.
  - Each MLP is a sparse MoE: 64 experts, top-8, softmax router, renormalized
    top-k weights, SiLU-gated experts with intermediate size 896. No shared
    expert.

Supported parallelism: TP + SP for attention, EP (or TP) for the experts.

Comment markers:
  # >>> PARALLELISM: ... <<<   Tensor-, sequence- or expert-parallel code.
  # <-- MODEL-SPECIFIC: ...    Code that is specific to Mellum.
"""

import math

import nki.language as nl
import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    build_per_head_slot_mapping,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
    fused_qkv_weight_loader,
    get_shard,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import FULL_ATTENTION, SLIDING_ATTENTION, MellumConfig
from .o_proj_fp32 import o_proj_fp32

# Token block size of the blockwise MoE prefill kernel (same as GPT-OSS).
MOE_PREFILL_BLOCK_SIZE = 256

# Alignment of the hidden dimension for the blockwise MoE prefill kernel. The
# shard_on_block kernel reads the hidden dimension in tiles that are larger
# than 128. At H=2304 it reads [2304, 2431] and fails the bounds check. Pad H
# with zeros to a multiple of 1024. Mellum then uses H=3072, which is the
# hidden size of GPT-OSS.
MOE_PREFILL_HIDDEN_ALIGN = 1024

# Alignment of the decode s_prior in tokens (LNC2 * P_MAX). The decode mask
# kernel and the decode attention kernel shard s_prior over the LNC programs.
DECODE_SPRIOR_ALIGN = 2 * 128


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Standard RMSNorm. QK-norm uses it on head_dim.
# =============================================================================


class MellumRMSNorm(nn.Module):
    """RMS Normalization. Computes in fp32 and multiplies the weight last."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: One RoPE table for each layer type. The full layers use
#     YaRN. The sliding layers use the default RoPE.
# =============================================================================


def compute_rope_inv_freq(
    rope_parameters: dict, head_dim: int
) -> tuple[torch.Tensor, float]:
    """Return ``(inv_freq [head_dim/2], attention_scaling)`` for one layer type.

    Supports ``rope_type`` "default" and "yarn". The YaRN formula truncates the
    correction range to whole dimensions, as the reference implementation does.

    Example:
        >>> inv_freq, scale = compute_rope_inv_freq(
        ...     {"rope_type": "default", "rope_theta": 500000.0}, 128
        ... )
        >>> inv_freq.shape, scale
        (torch.Size([64]), 1.0)
    """
    rope_type = rope_parameters.get("rope_type", "default")
    base = float(rope_parameters["rope_theta"])
    dim = head_dim
    # Build the table on the CPU. The runner builds the model under the meta
    # device, and load_weights does not fill a buffer, so a meta table stays
    # empty and the model cannot move to the Neuron device.
    pos_freqs = base ** (
        torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
    )

    if rope_type == "default":
        return 1.0 / pos_freqs, 1.0

    if rope_type != "yarn":
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported for Mellum. "
            "Use 'default' or 'yarn'."
        )

    factor = float(rope_parameters["factor"])
    original_max = rope_parameters["original_max_position_embeddings"]
    attention_factor = rope_parameters.get("attention_factor")
    if attention_factor is None:
        attention_factor = 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0
    beta_fast = rope_parameters.get("beta_fast") or 32
    beta_slow = rope_parameters.get("beta_slow") or 1
    truncate = rope_parameters.get("truncate", True)

    def correction_dim(num_rotations: float) -> float:
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low = correction_dim(beta_fast)
    high = correction_dim(beta_slow)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0)
    high = min(high, dim - 1)
    if low == high:
        high += 0.001

    ramp = torch.clamp(
        (torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low)
        / (high - low),
        0,
        1,
    )
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    inv_freq = inv_freq_interpolation * ramp + inv_freq_extrapolation * (1 - ramp)
    return inv_freq, float(attention_factor)


class MellumRotaryEmbedding(nn.Module):
    """RoPE (rotate_half layout) for one Mellum layer type.

    <-- MODEL-SPECIFIC: YaRN multiplies cos and sin by ``attention_scaling``.
    """

    def __init__(self, rope_parameters: dict, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        inv_freq, self.attention_scaling = compute_rope_inv_freq(
            rope_parameters, head_dim
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm before RoPE, sliding window per layer)
# =============================================================================


def reduce_partials_fp32(partials: torch.Tensor, reduce_fn) -> torch.Tensor:
    """Sum the per-rank partials of a residual branch in fp32.

    <-- MODEL-SPECIFIC: A bf16 collective rounds the sum at each reduction
    step, and the TP 16 / EP 16 groups have 16 ranks. The reference computes
    each projection as one matmul with fp32 accumulation and rounds one time.
    A bf16 sum of 16 partials adds a rounding error to every residual branch,
    which can show as a constant shift and a scale error of the logits. Thus
    cast the partials to fp32, reduce them, and round the sum one time.

    Example:
        >>> out = reduce_partials_fp32(
        ...     torch.ones(2, 4, dtype=torch.bfloat16), lambda t: t * 16
        ... )
        >>> out.dtype, out[0, 0].item()
        (torch.bfloat16, 16.0)
    """
    return reduce_fn(partials.to(torch.float32)).to(partials.dtype)


def _swa_decode_positions(
    positions: torch.Tensor,
    layer_metadata: dict,
    batch_size: int,
    s_decode: int,
    sliding_window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(pos_ids, start_pos)`` [1, B*S] in the trimmed SWA cache frame.

    The model runner trims the block table of a sliding layer to the window and
    gives ``swa_kv_pos_offset`` (= start_block * block_size) for each sequence.
    Shift the positions into that frame, and clamp them to zero, as GPT-OSS
    does. A padding row then gets an empty window. See
    ``_precompute_decode_attn_masks`` in ``vllm_neuron/model/gpt_oss/model_bf16.py``
    for the full reason.

    Example:
        >>> pos, start = _swa_decode_positions(
        ...     torch.tensor([5]), {}, batch_size=1, s_decode=1, sliding_window=4
        ... )
        >>> pos.tolist(), start.tolist()
        ([[5]], [[2]])
    """
    pos_ids = positions.reshape(1, batch_size * s_decode)
    swa_kv_pos_offset = layer_metadata.get("swa_kv_pos_offset")
    if swa_kv_pos_offset is not None:
        pos_ids = pos_ids - swa_kv_pos_offset.reshape(batch_size, 1).expand(
            batch_size, s_decode
        ).reshape(1, batch_size * s_decode)
        pos_ids = torch.clamp(pos_ids, min=0)
    start_pos = torch.clamp(pos_ids - sliding_window + 1, min=0)
    return pos_ids, start_pos


def decode_num_blocks(max_blocks_per_seq: int, block_size: int) -> int:
    """Return the decode block count, aligned to DECODE_SPRIOR_ALIGN tokens.

    The decode attention kernel shards s_prior over the LNC programs. s_prior must then be a multiple of LNC * P_MAX tokens.
    The model runner trims the block table of a sliding layer to the window
    plus one block. At a window of 1024 and a block size of 32, this gives
    36 blocks (1152 tokens), which the kernels refuse.

    Example:
        >>> decode_num_blocks(36, 32)
        40
        >>> decode_num_blocks(64, 32)
        64
    """
    align_blocks = math.lcm(DECODE_SPRIOR_ALIGN, block_size) // block_size
    return math.ceil(max_blocks_per_seq / align_blocks) * align_blocks


def pad_decode_block_table(
    block_table: torch.Tensor, max_blocks_per_seq: int, block_size: int
) -> torch.Tensor:
    """Pad the decode block table to the width of ``decode_num_blocks``.

    Each padding column repeats the last block ID of its row, so each ID stays
    valid. The padding slots come after the current position of the row, so
    the prior mask of the kernel removes them.

    Example:
        >>> pad_decode_block_table(torch.arange(36).view(1, 36), 36, 32).shape
        torch.Size([1, 40])
    """
    pad = decode_num_blocks(max_blocks_per_seq, block_size) - block_table.shape[1]
    if pad <= 0:
        return block_table
    return torch.cat(
        [block_table, block_table[:, -1:].expand(block_table.shape[0], pad)], dim=1
    )


class MellumAttention(nn.Module):
    """GQA attention with TP head sharding, per-head QK-norm and optional SWA.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather -> QKV -> norm -> RoPE -> attn -> O proj -> reduce-scatter
    - Decode: fused megakernel -> all-reduce

    <-- MODEL-SPECIFIC:
    - 32 Q heads / 4 KV heads, head_dim 128, no bias
    - Per-head QK-norm before RoPE
    - Sliding window (1024) on the sliding layers, full attention on the others
    """

    def __init__(self, config: MellumConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # <-- MODEL-SPECIFIC: Per-layer attention type
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.layer_sliding_window(layer_idx)

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )

        # >>> PARALLELISM: Head sharding <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim)
        self.q_norm = MellumRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = MellumRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: Separate Q, K, V (no bias). HF stores transposed.
        """
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # -- Forward dispatch ----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                attention_mask=attention_mask,
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path --------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # FP8 KV cache quantize-on-write (only under kv_cache_dtype=fp8).
        if self.k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.v_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Step 3: Attention. <-- MODEL-SPECIFIC: sliding window on SWA layers.
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            q_flash = q.transpose(1, 2)  # [Nh, Dh, T]
            k_flash = k.transpose(1, 2)  # [Nh, Dh, T]
            v_flash = v  # [Nh, T, Dh]

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        # Step 4: Output projection with an fp32 partial. The kernel reads the
        # attention output in the layout [Nh, Dh, T].
        attn_output = o_proj_fp32(attn_output.contiguous(), self.o_proj_weight)

        # >>> PARALLELISM: Reduce-scatter to SP layout (fp32 sum) <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.to(self.dtype).contiguous()

    # -- Decode path ---------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        attention_mask: torch.Tensor | None = None,
    ):
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True. The
        kernel builds the prior mask from ``pos_ids``. On the SWA layers,
        ``swa_start_pos_ids`` gives the sliding window.

        The kernel writes the new K/V into the cache, as in GPT-OSS and Qwen3-VL.
        A manual scatter of the returned K/V uses the layout of the torch
        fallback, which is not the layout of the device kernel. That scatter
        corrupts the cache when the context is long.

        ``attention_mask`` is the optional active-token mask of the kernel. None
        gives the default causal mask over the active tokens.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        layer_metadata = attn_metadata[layer_name]
        slot_mapping = layer_metadata["slot_mapping"]
        block_size = layer_metadata["block_size"]
        block_table = layer_metadata["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        # <-- MODEL-SPECIFIC: The kernel builds the prior mask on the chip from
        # pos_ids. A sliding layer also gives swa_start_pos_ids. Both are in the
        # trimmed cache frame of the model runner.
        assert positions is not None
        if self.sliding_window is not None:
            pos_ids, start_pos = _swa_decode_positions(
                positions, layer_metadata, B, S_decode, self.sliding_window
            )
            swa_start_pos_ids_kernel = start_pos.view(B, S_decode).to(torch.float32)
        else:
            pos_ids = positions.reshape(1, B * S_decode)
            swa_start_pos_ids_kernel = None
        pos_ids_kernel = pos_ids.view(B, S_decode).to(torch.float32)

        # Pad the table to a width that the kernel can shard over the LNC
        # programs. The prior mask removes the padding slots.
        block_table = pad_decode_block_table(
            block_table, layer_metadata["max_blocks_per_seq"], block_size
        )

        # Give the 4D cache [num_blocks, nkh, block_size, d_head] and a per-head
        # 3D table [B, nkh, num_blocks] at each nkh. The kernel folds the cache
        # into a pool of num_blocks * nkh blocks, and the table indexes it.
        active_blocks_table = build_per_head_block_table(block_table, nkh).to(
            torch.int32
        )

        # The kernel writes the new K/V into the cache (update_cache=True). The
        # slots use the same block numbers as the per-head table. The kernel
        # skips a pad slot, because it is out of range after the uint32 cast.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        is_fp8_cache = self.k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]

        # <-- MODEL-SPECIFIC: QK-norm gamma weights so decode matches prefill.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,  # RMSNorm applied by decoder layer
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=swa_start_pos_ids_kernel,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            # <-- MODEL-SPECIFIC: No o_proj in the kernel. The kernel o_proj
            # gives a bf16 partial. See o_proj_fp32.
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale if is_fp8_cache else None,
            v_scale=self.v_scale if is_fp8_cache else None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # The attention output has the layout [B, Nh, Dh, S_decode]. The
        # kernel reads [Nh, Dh, T] with the token index T = b * S_decode + s.
        num_heads = output.shape[1]
        attn = (
            output.permute(1, 2, 0, 3)
            .reshape(num_heads, self.head_dim, B * S_decode)
            .contiguous()
        )
        output = o_proj_fp32(attn, self.o_proj_weight) / self.v_scale_float

        # >>> PARALLELISM: TP all-reduce (fp32 sum) <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output.to(self.dtype)


# =============================================================================
# Section 4: Sparse MoE block
# Mixed: PARALLELISM (EP expert partition or TP intermediate sharding, SP) +
#        MODEL-SPECIFIC (softmax top-8 router with renormalization, SiLU experts)
# =============================================================================


def _expert_gate_up_loader(
    intermediate_size_per_rank: int, num_shards: int, shard_rank: int
) -> SafetensorsWeightLoader:
    """Fuse per-expert gate/up checkpoint tensors into ``[E, H, 2*I_r]``.

    ``slices`` is ``[gate_0..gate_{E-1}, up_0..up_{E-1}]``. Each tensor is
    ``[I, H]``. The loader shards the intermediate dimension, transposes, and
    puts gate before up on the last dimension.

    Example:
        >>> loader = _expert_gate_up_loader(896, num_shards=1, shard_rank=0)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        num_experts = len(slices) // 2
        fused = []
        for e in range(num_experts):
            gate = get_shard(
                slices[e], 0, intermediate_size_per_rank, num_shards, shard_rank
            )
            up = get_shard(
                slices[num_experts + e],
                0,
                intermediate_size_per_rank,
                num_shards,
                shard_rank,
            )
            fused.append(torch.cat([gate.T, up.T], dim=-1))
        return torch.stack(fused, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_loader(
    intermediate_size_per_rank: int, num_shards: int, shard_rank: int
) -> SafetensorsWeightLoader:
    """Stack per-expert down checkpoint tensors into ``[E, I_r, H]``.

    ``slices`` is ``[down_0..down_{E-1}]``. Each tensor is ``[H, I]``.

    Example:
        >>> loader = _expert_down_loader(896, num_shards=1, shard_rank=0)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return torch.stack(
            [
                get_shard(s, 1, intermediate_size_per_rank, num_shards, shard_rank).T
                for s in slices
            ],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)


class MellumSparseMoeBlock(nn.Module):
    """Sparse MoE with the pre-MLP RMSNorm fused in.

    >>> PARALLELISM: EP (preferred) or TP <<<
    - EP enabled: experts are partitioned across the EP ranks (linear placement).
      Pure EP (ep_degree = TP size) keeps the full intermediate on each rank.
    - EP disabled: all experts on all ranks, intermediate sharded by the MLP TP
      group.
    - Prefill: router on the SP shard -> all-gather -> blockwise MoE ->
      reduce-scatter. Decode: fp32 router -> all-expert MLP -> all-reduce.

    <-- MODEL-SPECIFIC:
    - Softmax router over 64 experts, top-8, renormalized top-k weights. The
      kernels compute softmax over the selected logits, which is the same.
    - SiLU-gated experts (down(silu(gate(x)) * up(x))), no bias, no shared expert.
    """

    def __init__(self, config: MellumConfig):
        super().__init__()

        self.tp_group = get_tp_group()
        self.rank = self.tp_group.rank_in_group

        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        self.ep_enabled = vllm_config.parallel_config.enable_expert_parallel
        dp_size = vllm_config.parallel_config.data_parallel_size
        if self.ep_enabled and dp_size > 1:
            raise ValueError(
                f"Mellum does not support expert parallelism across DP replicas "
                f"(data_parallel_size={dp_size}). Use data_parallel_size=1."
            )

        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_mlp_tp_group

        self.mlp_tp_group = get_neuron_mlp_tp_group()

        # >>> PARALLELISM: EP / TP configuration (same as GPT-OSS) <<<
        if self.ep_enabled:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            self.ep_degree = get_neuron_ep_degree()
            self.ep_rank = get_neuron_ep_rank()
            self.ep_tp_group = get_neuron_ep_tp_group()
            self.tp_degree = self.ep_tp_group.world_size
            self.shard_rank = self.ep_tp_group.rank_in_group
            self.moe_group = self.tp_group
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.mlp_tp_group.world_size
            self.shard_rank = self.mlp_tp_group.rank_in_group
            self.moe_group = self.mlp_tp_group

        self.total_num_experts = config.num_experts
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.total_num_experts}) does not divide by the "
                f"EP degree ({self.ep_degree}). Use an EP degree that divides it."
            )
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        if self.intermediate_size % self.tp_degree != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.intermediate_size}) does not divide "
                f"by the expert TP degree ({self.tp_degree}). Enable expert "
                "parallelism (--enable-expert-parallel) to keep the full "
                "intermediate size on each rank."
            )
        self.intermediate_size_per_rank = self.intermediate_size // self.tp_degree
        self.rms_norm_eps = config.rms_norm_eps
        self.block_size = MOE_PREFILL_BLOCK_SIZE
        self.prefill_hidden_size = (
            math.ceil(self.hidden_size / MOE_PREFILL_HIDDEN_ALIGN)
            * MOE_PREFILL_HIDDEN_ALIGN
        )

        if not config.norm_topk_prob:
            raise ValueError(
                "norm_topk_prob=False is not supported for Mellum. The MoE "
                "kernels renormalize the top-k weights."
            )

        # <-- MODEL-SPECIFIC: Pre-MLP RMSNorm (the decode path computes it inline)
        self.post_attention_layernorm = MellumRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # >>> PARALLELISM: Router weights replicated on all ranks <<<
        self.router_weight = nn.Parameter(
            torch.empty(
                self.total_num_experts, self.hidden_size, dtype=config.torch_dtype
            )
        )

        # gate_up_proj: [E_L, H, 2*I_r] with gate in the first half, up second.
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                self.intermediate_size_per_rank * 2,
                dtype=config.torch_dtype,
            )
        )
        # down_proj: [E_L, I_r, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: EP selection of experts, TP sharding of intermediate <<<"""
        local_expert_indices = list(
            range(
                self.ep_rank * self.num_local_experts,
                (self.ep_rank + 1) * self.num_local_experts,
            )
        )

        def _maybe_ep_wrap(loader):
            if self.ep_degree > 1:
                loader = expert_parallel_grouped_loader(
                    local_expert_indices, loader, self.total_num_experts
                )
            return loader

        set_weight_loader(
            self.gate_up_proj_weight,
            _maybe_ep_wrap(
                _expert_gate_up_loader(
                    self.intermediate_size_per_rank, self.tp_degree, self.shard_rank
                )
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            _maybe_ep_wrap(
                _expert_down_loader(
                    self.intermediate_size_per_rank, self.tp_degree, self.shard_rank
                )
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_decode: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if is_decode:
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_local_experts,
            self.hidden_size,
            2,
            self.intermediate_size_per_rank,
        )

    def _ep_rank_id(self) -> torch.Tensor:
        """Return the ``[[ep_rank]]`` int32 kernel input as a runtime tensor.

        The rank must be a graph input, so that all ranks trace one graph,
        as in ``GptOssExperts._ep_rank_id`` of
        ``vllm_neuron/model/gpt_oss/model_mxfp4.py``.
        """
        if self.ep_degree <= 1:
            return torch.zeros(
                (1, 1), dtype=torch.int32, device=self.gate_up_proj_weight.device
            )
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def _exact_topk_softmax(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Select the top-k experts with exact fp32 compares, then apply softmax.

        <-- MODEL-SPECIFIC: The 8th and the 9th router logit of a token can
        be very close. If the selection is not exact, the 9th expert can be
        selected, and the output of the token changes. This function uses
        only elementwise fp32 compares and sums, so the selection does not
        depend on the device lowering of ``torch.topk``. A tie selects the
        lower expert index, as ``torch.topk`` does.

        Args:
            router_logits: fp32 router logits [B, E].

        Returns:
            fp32 expert affinities [B, E]. The affinities of the top-k experts
            sum to 1. All other affinities are 0.

        Example:
            >>> affinities = self._exact_topk_softmax(torch.randn(4, 64))
        """
        logits = router_logits.to(torch.float32)
        num_experts = logits.shape[-1]
        # rank[b, e] = number of experts j that come before expert e.
        other = logits.unsqueeze(1)  # [B, 1, E] -> index j
        this = logits.unsqueeze(2)  # [B, E, 1] -> index e
        idx = torch.arange(num_experts, device=logits.device, dtype=torch.int32)
        lower_index = (idx.view(1, num_experts) < idx.view(num_experts, 1)).unsqueeze(
            0
        )  # [1, E(e), E(j)]: j < e
        before = (other > this) | ((other == this) & lower_index)
        rank = before.to(torch.float32).sum(dim=-1)  # [B, E]
        selected = (rank < float(self.num_experts_per_token)).to(torch.float32)

        # The top-1 expert is always selected, so its logit is a safe shift.
        shifted = logits - logits.amax(dim=-1, keepdim=True)
        weights = torch.exp(shifted) * selected
        return weights / weights.sum(dim=-1, keepdim=True)

    @staticmethod
    def _split_bf16_exact(x: torch.Tensor) -> list[torch.Tensor]:
        """Split fp32 values into 3 fp32 parts that bf16 holds exactly.

        <-- MODEL-SPECIFIC: The parts sum to ``x`` exactly. A cast of a part
        to bf16 does not change its value. The split clears the low 16 bits of
        the int32 bit pattern. The compiler cannot fold this integer mask, as
        it can fold an fp32 -> bf16 -> fp32 convert pair.

        Args:
            x: fp32 values of any shape.

        Returns:
            The parts ``[hi, mid, lo]`` in fp32, from the largest to the
            smallest. Each part has a maximum of 8 significant bits.

        Example:
            >>> hi, mid, lo = MellumSparseMoeBlock._split_bf16_exact(x)
            >>> torch.equal(hi + mid + lo, x)
            True
        """
        high_mask = -65536  # 0xFFFF0000 as int32: sign, exponent, 7 mantissa bits
        hi = (x.view(torch.int32) & high_mask).view(torch.float32)
        rest = x - hi  # Exact: rest holds the low 16 mantissa bits of x.
        mid = (rest.view(torch.int32) & high_mask).view(torch.float32)
        lo = rest - mid  # Exact: lo holds a maximum of 8 significant bits.
        return [hi, mid, lo]

    def _exact_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the router logits with fp32 accuracy for any matmul cast.

        <-- MODEL-SPECIFIC: The router weights are bf16 values. Each part of
        ``x`` from ``_split_bf16_exact`` is also a bf16 value. Thus a matmul
        that casts its inputs to bf16 multiplies the exact values, and it
        accumulates in fp32. The sum adds the smallest part first.

        Args:
            x: fp32 router input [B, H].

        Returns:
            fp32 router logits [B, E].

        Example:
            >>> logits = moe._exact_router_logits(x.float())
        """
        router_weight_t = self.router_weight.to(torch.float32).T  # [H, E]
        hi, mid, lo = self._split_bf16_exact(x.to(torch.float32).contiguous())
        logits = torch.matmul(lo, router_weight_t)
        logits = logits + torch.matmul(mid, router_weight_t)
        return logits + torch.matmul(hi, router_weight_t)

    def _decode_router(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode: compute the fp32 RMSNorm and the fp32 router.

        This function has no collectives, so a test can run it alone and
        compare it with the reference router.

        Args:
            hidden_states: decode hidden states [B, H] in the model dtype.

        Returns:
            A tuple of 4 tensors:
            - the fp32 norm output [B, H],
            - the norm output in the model dtype [B, H], for the experts,
            - the fp32 router logits [B, E],
            - the fp32 expert affinities [B, E]. They are 0 outside the top-k.

        Example:
            >>> x, expert_input, logits, affinities = moe._decode_router(h)
        """
        input_dtype = hidden_states.dtype

        # <-- MODEL-SPECIFIC: Pre-MLP RMSNorm. Keep the fp32 result for the
        # router. Give the experts the result in the model dtype, as the
        # reference does.
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.rms_norm_eps)
        x = self.post_attention_layernorm.weight.to(torch.float32) * x
        expert_input = x.to(input_dtype)

        # <-- MODEL-SPECIFIC: Compute the router logits with fp32 accuracy. A
        # token with a small top-8 margin selects a different expert if the
        # logit error is larger than the margin.
        router_logits = self._exact_router_logits(x)  # [B, E]

        # Router: [B, E] -> [B, E] (zero outside the top-k). Softmax over the
        # top-k logits equals softmax over all experts followed by
        # renormalization of the top-k.
        expert_affinities = self._exact_topk_softmax(router_logits)
        return x, expert_input, router_logits, expert_affinities

    def _local_experts_torch(
        self, expert_input: torch.Tensor, expert_affinities: torch.Tensor
    ) -> torch.Tensor:
        """Run the all-expert MLP of the local experts in PyTorch.

        This is the path of :meth:`forward_decode` where the NKI kernels do not
        run (CPU mode without the NKI simulator). It computes what the
        all-expert ``moe_tkg`` kernel computes: for each local expert ``e``,
        ``affinity[:, e] * down_e(silu(gate_e(x)) * up_e(x))``, summed over the
        local experts. The expert matmuls run in the model dtype, and the sum
        over the experts runs in fp32.

        Args:
            expert_input: norm output [B, H] in the model dtype.
            expert_affinities: global expert affinities [B, E] in the model
                dtype. They are 0 outside the top-k.

        Returns:
            The partial MoE output [B, H] of this rank in the model dtype.

        Example:
            >>> out = moe._local_experts_torch(x, affinities)  # [B, H]
        """
        local_expert_indices = (
            torch.arange(
                self.num_local_experts,
                device=expert_input.device,
                dtype=torch.int32,
            )
            + self._ep_rank_id().reshape(()) * self.num_local_experts
        )
        local_affinities = torch.index_select(
            expert_affinities, 1, local_expert_indices
        )  # [B, E_L]
        gate_up = self._gate_up_4d()  # [E_L, H, 2, I_r]
        gate = torch.einsum("bh,ehi->ebi", expert_input, gate_up[:, :, 0, :])
        up = torch.einsum("bh,ehi->ebi", expert_input, gate_up[:, :, 1, :])
        act = nn.functional.silu(gate) * up  # [E_L, B, I_r]
        down = torch.einsum("ebi,eih->ebh", act, self.down_proj_weight)  # [E_L, B, H]
        weights = local_affinities.transpose(0, 1).unsqueeze(-1).to(torch.float32)
        return (down.to(torch.float32) * weights).sum(dim=0).to(expert_input.dtype)

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: fp32 RMSNorm + fp32 router + all-expert MLP, then all-reduce.

        <-- MODEL-SPECIFIC: Do not use the fused ``moe_block_tkg`` kernel here.
        Its router multiplies a bf16 norm output by bf16 weights. The 64-expert
        softmax router has near-tie logits, so the bf16 router selects a
        different top-8 expert on some tokens. A decode batch has few tokens,
        so one changed expert controls the error of the full batch. The router
        here uses the fp32 norm output, as the prefill router does. The expert
        MLPs use the ``moe_tkg`` NKI kernel without its router.
        """
        input_dtype = hidden_states.dtype
        _, expert_input, _, expert_affinities = self._decode_router(hidden_states)

        # The kernel API needs the [B, K] expert indices. With
        # mask_unselected_experts=False, the all-expert kernel does not read
        # them. The exact fp32 selection is in the affinities, which are 0
        # outside the top-k.
        expert_index = torch.topk(
            expert_affinities, self.num_experts_per_token, dim=-1
        ).indices.to(torch.int32)

        # All-expert SiLU-gated MLP on the local experts with the moe_tkg NKI
        # kernel. A token that does not select an expert has an affinity of 0
        # for that expert.
        # >>> PARALLELISM: The kernel gets the global [B, E] affinities. It
        # slices the local experts with rank_id. The EP rank is a graph input,
        # so that all ranks trace one graph. <<<
        # NF.moe_tkg has no PyTorch path, so a CPU run without the NKI
        # simulator takes _local_experts_torch instead.
        if can_run_kernel(expert_input):
            output = NF.moe_tkg(
                hidden_input=expert_input,
                expert_gate_up_weights=self._gate_up_4d(),
                expert_down_weights=self.down_proj_weight,
                expert_affinities=expert_affinities.to(expert_input.dtype),
                expert_index=expert_index,
                is_all_expert=True,
                rank_id=self._ep_rank_id(),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            output = self._local_experts_torch(
                expert_input, expert_affinities.to(expert_input.dtype)
            )

        # The kernel adds the local expert outputs in bf16 and returns bf16.
        # An fp32 kernel output is not supported on Trn2, because the transpose
        # store needs equal input and output dtypes.
        # >>> PARALLELISM: Sum the expert partials across the ranks in fp32 <<<
        # Cast the partial to fp32 before the sum. Then the full sum has one
        # bf16 rounding.
        output = output.to(torch.float32)
        if self.moe_group.world_size > 1:
            output = self.moe_group.all_reduce(output)
        return output.to(input_dtype)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: blockwise MoE with the CTE kernel.

        >>> PARALLELISM: SP shard -> all-gather -> MoE -> reduce-scatter <<<
        """
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Router: [T/world, H] -> [T/world, E] (zero outside the top-k)
        expert_affinities = NF.router(
            hidden_states=hidden_states,
            router_weights=self.router_weight.T,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.float32,
        )

        # >>> PARALLELISM: All-gather from SP <<<
        if self.tp_group.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        # >>> PARALLELISM: With EP, map global affinities to local experts <<<
        if self.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_group,
            )

            ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
            local_expert_indices = (
                torch.arange(
                    self.num_local_experts,
                    device=hidden_states.device,
                    dtype=torch.int32,
                )
                + ep_rank * self.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        # <-- MODEL-SPECIFIC: Pad H with zeros for the kernel. The zero rows of
        # gate_up and the zero columns of down give zero in the padded output
        # columns, and the real columns do not change. Remove the padding after
        # the kernel.
        pad_h = self.prefill_hidden_size - self.hidden_size
        gate_up_weight = self._gate_up_4d()
        down_weight = self.down_proj_weight
        if pad_h > 0:
            hidden_states = nn.functional.pad(hidden_states, (0, pad_h))
            gate_up_weight = nn.functional.pad(gate_up_weight, (0, 0, 0, 0, 0, pad_h))
            down_weight = nn.functional.pad(down_weight, (0, pad_h))

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_weight,
            down_proj_weight=down_weight,
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        if pad_h > 0:
            output = output[:, : self.hidden_size].contiguous()

        # >>> PARALLELISM: Combine expert results and return to SP layout (fp32 sum) <<<
        if self.moe_group.world_size > 1:
            output = reduce_partials_fp32(
                output, lambda t: self.moe_group.reduce_scatter(t, dim=0)
            )

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class MellumDecoderLayer(nn.Module):
    """hidden -> RMSNorm -> Attention -> residual -> (RMSNorm + MoE) -> residual"""

    def __init__(self, config: MellumConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = MellumRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = MellumAttention(config, layer_idx=layer_idx)
        self.mlp = MellumSparseMoeBlock(config)

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        attention_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            attention_mask=attention_mask,
        )
        hidden_states = residual + hidden_states

        # The MoE block applies post_attention_layernorm itself.
        residual = hidden_states
        hidden_states = self.mlp(hidden_states, positions, is_decode, rank)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (per-type RoPE/mask)
# =============================================================================


class MellumModel(nn.Module):
    """Mellum transformer backbone.

    >>> PARALLELISM: SP during prefill: embed -> chunk -> layers -> all-gather. <<<
    <-- MODEL-SPECIFIC: One RoPE table and one decode mask for each layer type.
    """

    def __init__(self, config: MellumConfig):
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
            [
                MellumDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = MellumRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # <-- MODEL-SPECIFIC: RoPE for each layer type
        self.rotary_emb = nn.ModuleDict(
            {
                FULL_ATTENTION: MellumRotaryEmbedding(
                    config.full_rope_parameters, config.head_dim
                ),
                SLIDING_ATTENTION: MellumRotaryEmbedding(
                    config.sliding_rope_parameters, config.head_dim
                ),
            }
        )

        # The first layer of each type supplies the decode mask metadata.
        self.first_layer_of_type = {
            lt: config.first_layer_of_type(lt)
            for lt in (FULL_ATTENTION, SLIDING_ATTENTION)
            if config.first_layer_of_type(lt) is not None
        }

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        position_embeddings = {
            layer_type: self.rotary_emb[layer_type](
                positions, device=hidden_states.device, dtype=hidden_states.dtype
            )
            for layer_type in self.first_layer_of_type
        }

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings[decoder_layer.layer_type],
                attn_metadata=attn_metadata,
                rank=rank,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: LM Head + Weight Loading
# =============================================================================


def mellum_weight_mappings(num_layers: int, num_experts: int) -> dict:
    """Return the map from each model parameter name to its checkpoint key(s).

    Every parameter is in the map, so a missing checkpoint key fails the load.

    Example:
        >>> m = mellum_weight_mappings(num_layers=28, num_experts=64)
        >>> m["model.layers.0.mlp.router_weight"]
        'model.layers.0.mlp.gate.weight'
    """
    mappings = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "model.norm.weight": "model.norm.weight",
    }
    for layer_id in range(num_layers):
        mappings.update(mellum_layer_weight_mappings(layer_id, num_experts))
    return mappings


def mellum_layer_weight_mappings(
    layer_id: int, num_experts: int, prefix: str | None = None
) -> dict:
    """Return the parameter -> checkpoint key map of one decoder layer.

    ``prefix`` is the parameter name prefix. The default is the full-model name
    ``model.layers.<layer_id>``. Use "" for a standalone decoder layer.

    Example:
        >>> m = mellum_layer_weight_mappings(3, 64, prefix="")
        >>> m["self_attn.o_proj_weight"]
        'model.layers.3.self_attn.o_proj.weight'
    """
    ckpt = f"model.layers.{layer_id}"
    p = f"model.layers.{layer_id}." if prefix is None else prefix
    experts = f"{ckpt}.mlp.experts"
    return {
        f"{p}input_layernorm.weight": f"{ckpt}.input_layernorm.weight",
        f"{p}self_attn.qkv_proj_weight": [
            f"{ckpt}.self_attn.q_proj.weight",
            f"{ckpt}.self_attn.k_proj.weight",
            f"{ckpt}.self_attn.v_proj.weight",
        ],
        f"{p}self_attn.o_proj_weight": f"{ckpt}.self_attn.o_proj.weight",
        f"{p}self_attn.q_norm.weight": f"{ckpt}.self_attn.q_norm.weight",
        f"{p}self_attn.k_norm.weight": f"{ckpt}.self_attn.k_norm.weight",
        f"{p}mlp.post_attention_layernorm.weight": (
            f"{ckpt}.post_attention_layernorm.weight"
        ),
        f"{p}mlp.router_weight": f"{ckpt}.mlp.gate.weight",
        f"{p}mlp.gate_up_proj_weight": [
            f"{experts}.{e}.gate_proj.weight" for e in range(num_experts)
        ]
        + [f"{experts}.{e}.up_proj.weight" for e in range(num_experts)],
        f"{p}mlp.down_proj_weight": [
            f"{experts}.{e}.down_proj.weight" for e in range(num_experts)
        ],
    }


class MellumForCausalLM(nn.Module):
    """Mellum model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: Untied lm_head. Text-only.
    """

    def __init__(self, config: MellumConfig):
        super().__init__()
        self.config = config
        self.model = MellumModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) does not divide by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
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
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Mellum is a text-only model and does not accept inputs_embeds. "
                "Give input_ids."
            )

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not a multiple of world_size "
                f"({self.world_size}) larger than world_size. Use prefill buckets "
                "that are multiples of the TP size."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = MellumConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache --------------------------------------------------------------
    # <-- MODEL-SPECIFIC: sliding_window_size varies by layer type

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading --------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load all layers and all experts from the BF16 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding and EP selection. <<<
        """
        mappings = mellum_weight_mappings(
            len(self.model.layers), self.config.num_experts
        )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.is_floating_point() and tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile (KV scales only)."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        vllm_config = get_current_vllm_config()
        if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn
            for scale_name in ("k_scale", "v_scale"):
                key = f"model.layers.{layer_id}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()
