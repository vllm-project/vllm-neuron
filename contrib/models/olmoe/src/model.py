# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
OLMoE BF16 Implementation
=========================

Annotated implementation of OLMoE for the Neuron backend. The attention follows
the structure of the Qwen3 model and the MoE block follows the structure of the
GPT-OSS model in ``vllm_neuron/model/``.

Supported parallelism: TP, SP (prefill).
Reference model: allenai/OLMoE-1B-7B-0924 (16 layers, 16Q/16KV MHA,
head_dim=128, 64 experts, top-8, no top-k renormalization).

Key differences from Qwen3:
  - QK-norm applies to the full projection width (num_heads * head_dim). Under
    TP the width is sharded, so the norm needs one all-reduce of the local
    sums of squares.
  - MoE MLP with 64 experts and a softmax router over all experts. The router
    takes the top-8 probabilities and does not renormalize them. The router
    weight and the router logits are FP32 in prefill and decode.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code shared by most decoder models.
  # <-- MODEL-SPECIFIC: ...    OLMoE-specific code.

KERNEL ROUTES:
  - Prefill attention: NF.qkv_proj (no fused norm) -> torch distributed QK-norm
    -> torch RoPE -> NF.flash_attention or NF.segmented_attention -> NF.o_proj.
  - Decode attention: NF.qkv_proj -> torch distributed QK-norm -> NF.attention_decode.
    The fused decode kernel gets the normalized [q | k | v] rows as its input
    and an identity matrix as W_qkv. The kernel then applies RoPE, the paged
    attention and the output projection. The kernel QK-norm works on one head
    only, so it cannot compute the OLMoE full-width norm.
  - Prefill MoE: RMSNorm -> softmax_topk_router (src/router.py, FP32
    router_topk kernel) -> NF.build_blockwise_mapping -> NF.moe_cte -> FP32
    reduce-scatter.
  - Decode MoE: NF.moe_block_tkg (fused RMSNorm, router, experts).
  The moe_cte (shard_on_block) and moe_block_tkg kernels need 2 physical
  NeuronCores for BF16 weights. At LNC 1 they take their PyTorch fallbacks, so
  run this model at LNC 2.
"""

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    RouterActFnType,
)
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

from .config import OlmoeConfig
from .router import softmax_topk_router

# Use all experts in the decode kernel when the expected expert load per rank
# is at or above this ratio. Same value as GPT-OSS.
DEFAULT_SELECTIVE_LOADING_THRESHOLD = 1.0


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Standard RMSNorm (fp32 variance, no padding).
# =============================================================================


class OlmoeRMSNorm(nn.Module):
    """RMS Normalization — standard, no padding."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def forward_rounded(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Same math as forward(), with an explicit BF16 rounding at each step.

        The device cast from FP32 to BF16 does not round to the nearest value.
        It moves about half of the elements by one ULP toward zero. This
        changes the order of two experts that have almost the same score.
        Round in FP32 arithmetic first. Then each cast to BF16 is exact.
        """
        input_dtype = hidden_states.dtype
        if input_dtype != torch.bfloat16:
            return self.forward(hidden_states)
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = _round_to_bf16(hidden_states)
        # The product of two BF16 values is exact in FP32.
        hidden_states = _round_to_bf16(self.weight.to(torch.float32) * hidden_states)
        return hidden_states.to(input_dtype)


# Veltkamp split constant: 2**(24 - 8) + 1. FP32 has 24 significand bits and
# BF16 has 8.
_BF16_SPLIT = float(2**16 + 1)


def _round_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to the nearest BF16 value, and keep them in FP32."""
    t = x * _BF16_SPLIT
    return t - (t - x)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Standard RoPE (rotate_half), rope_theta = 10_000.
# =============================================================================


class OlmoeRotaryEmbedding(nn.Module):
    """Standard RoPE for OLMoE (no rope scaling)."""

    def __init__(self, config: OlmoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x [Nh, T, Dh] with cos/sin [T, Dh]."""
    return (x * cos.unsqueeze(0)) + (_rotate_half(x) * sin.unsqueeze(0))


def _norm_shard_loader(shard_size: int, num_replicas: int) -> SafetensorsWeightLoader:
    """Load the shard of a full-width QK-norm weight that this rank keeps.

    A rank keeps the norm weights of its own heads. When the KV heads are
    replicated, ``num_replicas`` ranks share one KV head shard.
    """

    def transform(slices, rank):
        assert len(slices) == 1
        start = (rank // num_replicas) * shard_size
        return slices[0][start : start + shard_size]

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, full-width QK-norm before RoPE, no bias)
# =============================================================================


class OlmoeAttention(nn.Module):
    """Multi-head attention with TP head sharding and full-width QK-norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: all-gather → QKV → distributed norm → RoPE → attn → O proj
      → reduce-scatter
    - Decode: QKV → distributed norm → fused decode kernel → all-reduce

    <-- MODEL-SPECIFIC:
    - q_norm / k_norm are RMSNorms over num_heads * head_dim (2048 for 1B-7B)
    - No attention bias, no sinks, no sliding window
    - Standard RoPE (rotate_half)
    """

    def __init__(self, config: OlmoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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
        self.qkv_size = qkv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # <-- MODEL-SPECIFIC: Full-width QK-norm. Each rank keeps the weights of
        # its own heads. The variance uses the full width (see _qk_norm).
        self.q_norm_full_width = self.num_attention_heads * self.head_dim
        self.k_norm_full_width = self.num_key_value_heads * self.head_dim
        self.q_norm_weight = nn.Parameter(torch.ones(q_size, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(kv_size, dtype=self.dtype))

        # The decode kernel gets [q | k | v] as its input, so its QKV weight is
        # an identity matrix. load_weights() fills this buffer.
        self.register_buffer(
            "decode_qkv_identity",
            torch.empty(qkv_size, qkv_size, dtype=self.dtype),
            persistent=True,
        )

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV, O-proj and QK-norm weights. <<<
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
        set_weight_loader(
            self.q_norm_weight, _norm_shard_loader(self.q_size, num_replicas=1)
        )
        set_weight_loader(
            self.k_norm_weight,
            _norm_shard_loader(self.kv_size, num_replicas=self.num_kv_replicas),
        )

    # ── Distributed QK-norm ───────────────────────────────────────────────

    def _qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the full-width RMSNorm to the local q [T, q_size] and k [T, kv_size].

        >>> PARALLELISM: One all-reduce of the per-token sums of squares. <<<
        A replicated KV head adds its sum of squares once for each replica, so
        the k divisor includes the replica count.
        """
        q_f = q.to(torch.float32)
        k_f = k.to(torch.float32)
        sum_sq = torch.stack([q_f.pow(2).sum(-1), k_f.pow(2).sum(-1)], dim=-1)  # [T, 2]
        if self.world_size > 1:
            sum_sq = self.tp_group.all_reduce(sum_sq)
        q_var = sum_sq[:, 0:1] / self.q_norm_full_width
        k_var = sum_sq[:, 1:2] / (self.k_norm_full_width * self.num_kv_replicas)
        q_n = (q_f * torch.rsqrt(q_var + self.rms_norm_eps)).to(q.dtype)
        k_n = (k_f * torch.rsqrt(k_var + self.rms_norm_eps)).to(k.dtype)
        return self.q_norm_weight * q_n, self.k_norm_weight * k_n

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        else:
            # >>> PARALLELISM: All-gather from SP <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata
            )

    # ── Prefill path ──────────────────────────────────────────────────────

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

        # Step 1: QKV projection. The kernel does not apply the norm or RoPE,
        # because the OLMoE QK-norm needs the full width.
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Step 2: Full-width QK-norm, then RoPE
        q, k = self._qk_norm(q, k)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.reshape(
            tokens, self.num_attention_heads_per_rank, self.head_dim
        ).transpose(0, 1)
        k = k.reshape(
            tokens, self.num_key_value_heads_per_rank, self.head_dim
        ).transpose(0, 1)
        v = v.reshape(
            tokens, self.num_key_value_heads_per_rank, self.head_dim
        ).transpose(0, 1)

        cos, sin = position_embeddings
        q = _apply_rope(q, cos, sin).to(self.dtype)
        k = _apply_rope(k, cos, sin).to(self.dtype)

        # Step 3: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # FP8 KV cache quantize-on-write.
        # This path triggers only under kv_cache_dtype=fp8.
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

        # Step 4: Attention — no sinks, no sliding window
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
                tp_q=True,
                tp_out=True,
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Step 5: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused decode kernel with TP. <<<
        <-- MODEL-SPECIFIC: The full-width QK-norm runs before the kernel. The
        kernel gets the normalized [q | k | v] rows and an identity W_qkv. The
        kernel applies RoPE, attention and the output projection.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Make the decode token count a multiple of the batch size."
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        # Step 1: QKV projection and full-width QK-norm (no RoPE here)
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q, k = self._qk_norm(q, k)
        X = torch.cat([q, k, v.to(self.dtype)], dim=-1).view(B, S_decode, self.qkv_size)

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

        # KV heads > 1 reach the fused kernel only with a per-head 3D block
        # table and the 4D cache. One KV head uses the 3D cache and a 2D table.
        # The torch fallback gathers GQA heads from the 4D cache with the 2D
        # table only. Thus send the 2D table when no NKI kernel can run.
        if nkh > 1:
            if can_run_kernel(X):
                active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                    torch.int32
                )
            else:
                active_blocks_table = block_table.to(torch.int32)
            k_cache = self.k_cache
            v_cache = self.v_cache
        else:
            active_blocks_table = block_table.to(torch.int32)
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )

        # The decode kernel and its torch fallback fold the KV heads of the
        # cache into the batch, and the block layout of the mask depends on
        # that folded geometry. Build the mask for the KV heads of the cache
        # that the kernel reads. With the default of one KV head, the layout
        # differs at LNC 2 for some shapes (for example batch 1 with a
        # 256-token context), and decode then attends to the wrong slots.
        assert positions is not None
        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(v_cache),
        )

        # Step 2: Fused decode attention. The identity W_qkv keeps X unchanged.
        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.qkv_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.decode_qkv_identity,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # Step 3: Write the new K/V rows to the paged cache
        if nkh > 1:
            # The torch fallback gives K_new as [d_head, B * nkh, S]. Restore
            # the [d_head, B, nkh, S] layout of the kernel.
            if K_new.dim() == 3:
                K_new = K_new.view(self.head_dim, B, nkh, S_decode)
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            # One KV head: the kernel drops the head axis of K_new. Use the
            # same manual write as Qwen3.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            k_new_flat = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(-1, self.head_dim)
            )
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            head_indices_for_put = torch.zeros(
                slot_mapping.shape[0], dtype=torch.long, device=hidden_states.device
            )
            self.k_cache.index_put_(
                (block_indices, head_indices_for_put, position_indices),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (block_indices, head_indices_for_put, position_indices),
                v_new_flat.to(self.v_cache.dtype),
            )

        # >>> PARALLELISM: TP all-reduce <<<
        output = output.reshape(tokens, hidden)
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Experts (MoE MLP)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (softmax over all experts, top-8, no renormalization,
#        SiLU gated experts, no bias)
# =============================================================================


# Router weight and router logit dtype. Prefill and decode use the same dtype.
ROUTER_DTYPE = torch.float32


def _router_loader() -> SafetensorsWeightLoader:
    """Load the full router weight [E, H] and cast it to ROUTER_DTYPE.

    The cast from BF16 to FP32 is exact.
    """

    def transform(slices, rank):
        assert len(slices) == 1
        return slices[0][:].to(ROUTER_DTYPE)

    return SafetensorsWeightLoader(transform=transform)


def _expert_gate_up_loader(
    num_experts: int, shard_size: int
) -> SafetensorsWeightLoader:
    """Fuse the per-expert gate_proj and up_proj weights into [E, H, 2, I_rank].

    The slices list holds the gate_proj weights of all experts first, then the
    up_proj weights. Each HF weight is [I, H]. Index 0 of the fused axis is
    the gate and index 1 is the up projection.
    """

    def transform(slices, rank):
        assert len(slices) == 2 * num_experts
        start = rank * shard_size
        end = start + shard_size
        experts = []
        for e in range(num_experts):
            gate = slices[e][start:end, :].T  # [H, I_rank]
            up = slices[num_experts + e][start:end, :].T  # [H, I_rank]
            experts.append(torch.stack([gate, up], dim=1))  # [H, 2, I_rank]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_loader(num_experts: int, shard_size: int) -> SafetensorsWeightLoader:
    """Stack the per-expert down_proj weights into [E, I_rank, H].

    Each HF weight is [H, I]. The rank keeps the columns of its intermediate shard.
    """

    def transform(slices, rank):
        assert len(slices) == num_experts
        start = rank * shard_size
        end = start + shard_size
        experts = [slices[e][:, start:end].T for e in range(num_experts)]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


class OlmoeExperts(nn.Module):
    """Sparse MoE block with TP sharding of the expert intermediate dimension.

    >>> PARALLELISM: TP <<<
    - All experts on all ranks. The expert intermediate dim is TP-sharded.
    - Prefill: router on the SP shard → all-gather → blockwise MoE kernel
      → reduce-scatter
    - Decode: fused MoE kernel (RMSNorm + router + experts) → all-reduce

    <-- MODEL-SPECIFIC:
    - 64 experts, top-8 per token
    - Softmax over all experts, then top-k. No renormalization.
    - SiLU gated experts, no bias
    - Holds the pre-MLP RMSNorm (post_attention_layernorm), so that the
      decode kernel can fuse it
    """

    def __init__(self, config: OlmoeConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.num_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.rms_norm_eps = config.rms_norm_eps
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size
        self.block_size = 256

        # <-- MODEL-SPECIFIC: Pre-MLP RMSNorm
        self.post_attention_layernorm = OlmoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # >>> PARALLELISM: Router weights replicated on all ranks <<<
        # <-- MODEL-SPECIFIC: Keep the router in FP32. The top-8 choice over 64
        # experts is sensitive to BF16 rounding of the router logits.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=ROUTER_DTYPE)
        )
        set_weight_loader(self.router_weight, _router_loader())

        # >>> PARALLELISM: Expert weights sharded on intermediate dim <<<
        # gate_up_proj: [E, H, 2, I_per_rank] (index 0 = gate, index 1 = up)
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                2,
                self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        # down_proj: [E, I_per_rank, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        set_weight_loader(
            self.gate_up_proj_weight,
            _expert_gate_up_loader(self.num_experts, self.intermediate_size_per_rank),
        )
        set_weight_loader(
            self.down_proj_weight,
            _expert_down_loader(self.num_experts, self.intermediate_size_per_rank),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_decode: bool,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        if is_decode:
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def route(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the dense expert affinities [T, E] for normalized hidden states.

        <-- MODEL-SPECIFIC: FP32 router logits, softmax in FP32 over all experts,
        top-k, no renormalization. The values of the other experts are zero.
        This is the same order as HF OLMoE and the decode kernel
        (router_pre_norm=True, norm_topk_prob=False).

        softmax_topk_router (src/router.py) runs the router_topk NKI kernel on
        the device. The input and the weight are FP32, and the kernel
        accumulates the logits in FP32.
        """
        return softmax_topk_router(
            hidden_states,
            self.router_weight.T,
            top_k=self.num_experts_per_token,
            computation_dtype=ROUTER_DTYPE,
        )

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: fused MoE kernel. The kernel applies the RMSNorm."""
        total_tokens = hidden_states.shape[0]
        perc_experts_loaded = (
            total_tokens * self.num_experts_per_token / self.num_experts
        )
        use_all_experts = perc_experts_loaded >= DEFAULT_SELECTIVE_LOADING_THRESHOLD
        rank_id = None
        if use_all_experts:
            # No EP: every rank holds all experts, so the EP rank is 0.
            rank_id = torch.zeros(
                (1, 1), dtype=torch.int32, device=hidden_states.device
            )

        output = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=self.post_attention_layernorm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            rank_id=rank_id,
            top_k=self.num_experts_per_token,
            eps=self.rms_norm_eps,
            # <-- MODEL-SPECIFIC: softmax before top-k, no renormalization
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True,
            norm_topk_prob=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            # The kernel needs the same dtype for the router input and weight.
            router_mm_dtype=nl.float32,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )
        output = output.reshape(total_tokens, self.hidden_size)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: router kernel, then the blockwise MoE kernel.

        >>> PARALLELISM: All-gather from SP → MoE → reduce-scatter back to SP <<<
        """
        # <-- MODEL-SPECIFIC: Pre-MLP RMSNorm and router on the SP shard
        hidden_states = self.post_attention_layernorm.forward_rounded(hidden_states)
        expert_affinities = self.route(hidden_states)

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # Padding mask from positions (True = real token, False = padding).
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            # <-- MODEL-SPECIFIC: SiLU gated experts, no bias, no clamps
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Combine the partial sums and return to SP layout <<<
        # Add the 8 partial sums in FP32, then round one time to BF16. A BF16
        # ring adds one rounding at each step. On large values, this error is
        # larger than the BF16 reference error.
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output.to(torch.float32), dim=0).to(
                self.dtype
            )

        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual connections. The MoE block owns the
#     pre-MLP RMSNorm.
# =============================================================================


class OlmoeDecoderLayer(nn.Module):
    """Single OLMoE transformer decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MoE → residual
    """

    def __init__(self, config: OlmoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = OlmoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = OlmoeAttention(config, layer_idx=layer_idx)
        self.mlp = OlmoeExperts(config)
        self.layer_idx = layer_idx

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
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            hidden_states, positions=positions, is_decode=is_decode
        )
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class OlmoeModel(nn.Module):
    """OLMoE transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
    """

    def __init__(self, config: OlmoeConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # <-- MODEL-SPECIFIC: 16 decoder layers
        self.layers = nn.ModuleList(
            [
                OlmoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm
        self.norm = OlmoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = OlmoeRotaryEmbedding(config)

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

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


def check_tp_degree(config: OlmoeConfig, world_size: int) -> None:
    """Stop when the TP degree does not divide the sharded dimensions.

    The Q heads, the expert intermediate size and the vocabulary are split
    evenly across the TP ranks. The KV heads are split, or replicated when
    the TP degree is larger than their count.

    Raises:
        ValueError: A sharded dimension is not divisible by ``world_size``.
    """
    num_kv = config.num_key_value_heads
    checks = [
        ("num_attention_heads", config.num_attention_heads % world_size == 0),
        (
            "num_key_value_heads",
            world_size % num_kv == 0
            if world_size >= num_kv
            else num_kv % world_size == 0,
        ),
        ("intermediate_size", config.intermediate_size % world_size == 0),
        ("vocab_size", config.vocab_size % world_size == 0),
    ]
    bad = [name for name, ok in checks if not ok]
    if bad:
        values = ", ".join(f"{name}={getattr(config, name)}" for name in bad)
        raise ValueError(
            f"OLMoE on Neuron cannot shard {values} across tensor_parallel_size="
            f"{world_size}: the values are not divisible. Choose a TP degree "
            f"that divides them."
        )


# =============================================================================
# Section 7: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


@async_speculative_decoding
class OlmoeForCausalLM(nn.Module):
    """OLMoE model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: OlmoeConfig):
        super().__init__()
        check_tp_degree(config, get_tp_group().world_size)
        self.config = config
        self.model = OlmoeModel(config)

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

        # >>> PARALLELISM: Column-parallel LM head <<<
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
        **kwargs,  # @async_speculative_decoding injects async-spec args
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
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
                f"Prefill token count ({T}) is not valid for SP with world_size "
                f"({self.world_size}). Use a token bucket that is larger than "
                f"world_size and a multiple of world_size."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        # One-token decode is row-aligned by construction. Skip the gather.
        if (
            not is_prefill
            and max_query_len == 1
            and spec_decode_metadata is None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: return logits directly ─────────────────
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

        # ── Speculative decoding: rejection sampling ──────────────────────
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = OlmoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. Bind a "
                    f"KV cache for each attention layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from the model parameter name to the HF checkpoint key(s).

        <-- MODEL-SPECIFIC: OLMoE HF key → model parameter mappings.
        """
        mappings: dict[str, str | list[str]] = {}

        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["lm_head.weight"] = "lm_head.weight"
        mappings["model.norm.weight"] = "model.norm.weight"

        num_experts = self.config.num_experts
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"

            # Separate Q, K, V → fused QKV
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )

            # Full-width QK-norm weights, sharded by head
            mappings[f"{prefix}.self_attn.q_norm_weight"] = (
                f"{prefix}.self_attn.q_norm.weight"
            )
            mappings[f"{prefix}.self_attn.k_norm_weight"] = (
                f"{prefix}.self_attn.k_norm.weight"
            )

            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            # The MoE block owns the pre-MLP RMSNorm.
            mappings[f"{prefix}.mlp.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            # Router and experts
            mappings[f"{prefix}.mlp.router_weight"] = f"{prefix}.mlp.gate.weight"
            mappings[f"{prefix}.mlp.gate_up_proj_weight"] = [
                f"{prefix}.mlp.experts.{e}.gate_proj.weight" for e in range(num_experts)
            ] + [f"{prefix}.mlp.experts.{e}.up_proj.weight" for e in range(num_experts)]
            mappings[f"{prefix}.mlp.down_proj_weight"] = [
                f"{prefix}.mlp.experts.{e}.down_proj.weight" for e in range(num_experts)
            ]

        return mappings

    def _add_decode_identity(
        self, state_dict: dict[str, torch.Tensor], device: torch.device
    ) -> None:
        """Add the identity W_qkv of each layer to the state dict."""
        # torch.eye has no Neuron kernel. Build the identity on CPU, then copy it.
        for layer_id, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            state_dict[f"model.layers.{layer_id}.self_attn.decode_qkv_identity"] = (
                torch.eye(attn.qkv_size, dtype=attn.dtype).to(device)
            )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the OLMoE HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        """
        mappings = self.get_weight_mappings()

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # Keep the FP32 router. Cast each other tensor to the model dtype.
        for name, tensor in rank_sharded.items():
            target_dtype = (
                ROUTER_DTYPE
                if name.endswith(".mlp.router_weight")
                else self.config.torch_dtype
            )
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self._add_decode_identity(rank_sharded, device)
        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile.

        Only loads KV cache scales so the scale-derived compile-time constant
        ``softmax_scale = self.scaling / self.k_scale_float`` is correct.
        Full weights are not necessary for tracing.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        vllm_config = get_current_vllm_config()

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn

            if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue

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
