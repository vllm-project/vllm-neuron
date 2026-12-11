# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-1.5 composed model (BF16).

Top-level ``LlavaForConditionalGeneration``: CLIP vision tower + projector +
Llama text decoder + image placeholder merge.

The llava-1.5-7b decoder is a standard Llama-2 decoder (MHA 32Q/32KV,
head_dim=128, SiLU, standard 1D RoPE, no QK-norm, no bias).

The checkpoint stores fp16 weights. The model computes in bf16, because the
runner allocates the encoder cache in bf16 and the native kernels run in bf16.
The loader casts each weight to bf16.

Image path: ``embed_multimodal`` runs the vision tower, which writes the
projected image features into the on-device encoder cache. The prefill graph
then reads them through ``encoder_slot_mapping`` and writes them over the
``<image>`` placeholder embeddings (``NF.merge_multimodal_embeddings``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    Code specific to LLaVA.
"""

from __future__ import annotations

import logging
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import (
    EncoderNeuronConfig,
    NeuronConfig,
    compiled_block_count,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import LlavaConfig, LlavaTextConfig
from .vision_encoder import LlavaVisionModel

logger = logging.getLogger(__name__)

# The key prefixes that llava-hf checkpoints use. Each part of the checkpoint
# is found on its own, because the writers mix them:
# - the transformers 4.36 export (the pinned checkpoint): "language_model.model",
#   "language_model.lm_head.weight", "vision_tower.vision_model" and
#   "multi_modal_projector";
# - an export of transformers 4.52 to 4.57: "model.language_model", "lm_head.weight",
#   "model.vision_tower.vision_model" and "model.multi_modal_projector";
# - save_pretrained of transformers 5: the 4.36 names, but the CLIP tower
#   without the "vision_model" level ("vision_tower").
_TEXT_PREFIXES = ("language_model.model", "model.language_model")
_LM_HEAD_KEYS = ("language_model.lm_head.weight", "lm_head.weight")
_VISION_PREFIXES = (
    "vision_tower.vision_model",
    "model.vision_tower.vision_model",
    "vision_tower",
    "model.vision_tower",
)
_PROJECTOR_PREFIXES = ("multi_modal_projector", "model.multi_modal_projector")


def detect_checkpoint_layout(tensor_names: set[str]) -> dict[str, str]:
    """Return the key prefixes of the text, lm_head, vision and projector tensors.

    Each part is found from the tensor names on its own. A checkpoint with tied
    embeddings has no lm_head tensor, so ``"lm_head"`` is None then.

    Raises:
        ValueError: The names have no text embedding, vision tower or
            projector of a llava-hf checkpoint.

    Example:
        >>> names = {
        ...     "language_model.model.embed_tokens.weight",
        ...     "language_model.lm_head.weight",
        ...     "vision_tower.embeddings.class_embedding",
        ...     "multi_modal_projector.linear_1.weight",
        ... }
        >>> detect_checkpoint_layout(names)["vision"]
        'vision_tower'
    """

    def find(candidates, suffix, what):
        for prefix in candidates:
            if f"{prefix}{suffix}" in tensor_names:
                return prefix
        expected = " or ".join(f"'{p}{suffix}'" for p in candidates)
        raise ValueError(
            f"The checkpoint has no LLaVA {what}. Expected {expected}. Use a "
            "llava-hf checkpoint."
        )

    lm_head = next((k for k in _LM_HEAD_KEYS if k in tensor_names), None)
    return {
        "text": find(_TEXT_PREFIXES, ".embed_tokens.weight", "text embedding"),
        "lm_head": lm_head,
        "vision": find(_VISION_PREFIXES, ".embeddings.class_embedding", "vision tower"),
        "projector": find(
            _PROJECTOR_PREFIXES, ".linear_1.weight", "multimodal projector"
        ),
    }


def select_encoder_blocks(
    num_tokens: int, buckets: list[int], block_size: int, dp_size: int
) -> int:
    """Return the block count of the smallest encoder graph that holds ``num_tokens``.

    The graph of a bucket has ``compiled_block_count(bucket, block_size,
    dp_size)`` blocks, the count that the encoder warmup compiles.

    Raises:
        ValueError: If no bucket holds ``num_tokens``.

    Example:
        >>> select_encoder_blocks(576, [576, 2304], 576, 2)
        2
        >>> select_encoder_blocks(1152, [576, 2304], 576, 2)
        4
    """
    for bucket in sorted(buckets):
        if bucket >= num_tokens:
            return compiled_block_count(bucket, block_size, dp_size)
    raise ValueError(
        f"The images need {num_tokens} encoder tokens, more than the largest "
        f"encoder bucket ({max(buckets)}). Add a larger bucket to "
        "num_encoder_input_buckets."
    )


# =============================================================================
# Text decoder
# =============================================================================


class LlavaTextRMSNorm(nn.Module):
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
        return (self.weight * hidden_states).to(input_dtype)


class LlavaTextRotaryEmbedding(nn.Module):
    """Standard RoPE for the Llama decoder.

    <-- MODEL-SPECIFIC: rope_theta=10000, no rope_scaling.
    """

    def __init__(self, config: LlavaTextConfig):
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


class LlavaTextAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather from SP → QKV (with fused input norm and RoPE) →
      attn → O proj → reduce-scatter to SP
    - Decode: fused attention block kernel (with fused input norm) →
      all-reduce (no SP)

    <-- MODEL-SPECIFIC:
    - MHA: 32 Q heads / 32 KV heads (llava-1.5-7b)
    - No QK-norm, no attention bias, no sinks, no sliding window
    - Standard RoPE (rotate_half)
    """

    def __init__(self, config: LlavaTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not "
                f"divisible by the TP size ({self.world_size}). Use a TP size "
                "that divides the attention head count."
            )
        larger = max(self.num_key_value_heads, self.world_size)
        smaller = min(self.num_key_value_heads, self.world_size)
        if larger % smaller != 0:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) and the TP "
                f"size ({self.world_size}) do not divide one another. Use a TP "
                "size that divides the KV head count or a multiple of it."
            )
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

        # Pre-attention input RMSNorm
        self.input_layernorm = LlavaTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # KV caches bound externally: [num_blocks, kv_heads, block_size, head_dim]
        self.k_cache = None
        self.v_cache = None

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

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<

        This module owns ``input_layernorm`` and folds it into the QKV kernel on
        each path, so the caller must not normalize ``hidden_states`` first.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        else:
            # >>> PARALLELISM: All-gather from SP <<<
            # The gather precedes the fused norm, so each rank normalizes every
            # token instead of its own shard. RMSNorm is per token, so the
            # result is the same.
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

        # Step 1: Fused input RMSNorm + QKV projection + RoPE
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
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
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
        if attn_metadata[layer_name].get("kv_segment_size"):
            raise ValueError(
                "LLaVA on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from the neuron_config."
            )

        # paged_slot_indices sends a pad slot (-1) to the null block.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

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

        # Step 3: Attention — causal, no sinks, no sliding window. The whole
        # prompt is in this step (the factory rejects chunked and segmented
        # prefill and prefix caching), so the attention needs no cached context.
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)

        q_flash = q.transpose(1, 2)
        k_flash = k.transpose(1, 2)
        v_flash = v

        attn_output = NF.flash_attention(
            q_flash,
            k_flash,
            v_flash,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )

        # Step 4: Output projection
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
        attention_mask: torch.Tensor | None = None,
    ):
        """>>> PARALLELISM: Fused attention block kernel with TP. <<<
        <-- MODEL-SPECIFIC: No QK-norm (rmsnorm_QK_pre_rope_enabled=False).
        No sinks, no sliding window.

        The kernel takes the 4D cache, the shared ``[B, num_blocks]`` block table
        and the shared ``[B, S]`` write slots of vLLM. ``NF.attention_decode``
        builds the per-head forms that the kernel needs when a rank holds more
        than one KV head, and its torch fallback reads the shared forms.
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
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size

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

        if attention_mask is None:
            # Positions are required to construct the causal attention mask.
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
                # The mask uses the folded GQA layout of the decode kernel,
                # which folds the KV heads of the cache.
                kv_heads=NF.cache_kv_heads(self.v_cache),
            )

        # Fold the pre-attention RMSNorm into the megakernel. The kernel reads
        # gamma as [1, H].
        rmsnorm_X_gamma = self.input_layernorm.weight.view(1, -1)
        rmsnorm_X_eps = self.input_layernorm.variance_epsilon

        # In-kernel KV cache update (update_cache=True): the kernel writes the
        # new K/V into the paged cache at the shared [B, S] slots. The kernel
        # skips a pad slot (-1), which is out of range after the uint32 cast.
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)
        active_blocks_table = block_table.to(torch.int32)

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=rmsnorm_X_eps,
            rmsnorm_X_gamma=rmsnorm_X_gamma,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            # <-- MODEL-SPECIFIC: Llama has no QK-norm.
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_pre_rope_W_Q=None,
            rmsnorm_QK_pre_rope_W_K=None,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


class LlavaTextMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP + SP <<<
    - gate_proj, up_proj: hidden → intermediate/TP per rank
    - down_proj: intermediate/TP → hidden per rank
    - Prefill: all-gather from SP → compute → reduce-scatter to SP
    - Decode: compute → all-reduce

    <-- MODEL-SPECIFIC: SiLU activation (silu(gate) * up), no bias.
    """

    def __init__(self, config: LlavaTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides "
                "the intermediate size."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # The post-attention RMSNorm
        self.post_attention_layernorm = LlavaTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first. Decode folds that norm into the kernel.
        ``fused_add_tensor`` also folds the attention residual in. The return is
        then ``(output, sum)``. Prefill normalizes before the gather and takes
        no fused add.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path must not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        if is_prefill:
            # Normalize on the SP shard, before the gather, then tell the kernel
            # that the activation is already normalized.
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
        result = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            # Turn off the column tiling, which adds a transpose of the gate-up
            # product before the down projection.
            column_tiling=False,
            eps=self.post_attention_layernorm.variance_epsilon,
            ln_w=ln_w,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=fused_add_tensor is not None,
        )
        if fused_add_tensor is not None:
            output, fused_add_result = result
        else:
            output, fused_add_result = result, None

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class LlavaTextDecoderLayer(nn.Module):
    """Single Llama decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MLP → residual

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one.
    """

    def __init__(self, config: LlavaTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = LlavaTextAttention(config, layer_idx=layer_idx)
        self.mlp = LlavaTextMLP(config)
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
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # Decode gives the attention residual to the MLP kernel, which adds it
        # before the norm and returns the sum.
        if is_decode:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        hidden_states = residual + hidden_states

        return hidden_states


class LlavaTextModel(nn.Module):
    """Llama text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP-only. SP needs
    ``T % world_size == 0`` and ``T > world_size`` on the prompt length.
    """

    def __init__(self, config: LlavaTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # <-- MODEL-SPECIFIC: 32 decoder layers (llava-1.5-7b)
        self.layers = nn.ModuleList(
            [
                LlavaTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = LlavaTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlavaTextRotaryEmbedding(config)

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
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        # <-- On-device image encoder cache inputs (prefill only).
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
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

        # Image embedding merge (prefill only). encoder_slot_mapping gives, for
        # each position of the step, the cache row that fills it, or a value at
        # or above the cache size for a text position. Each SP rank reads only
        # its own positions, so the merge runs on the SP-sharded hidden_states.
        # LLaVA has no deepstack, so the second output is None.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = NF.merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)

        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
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

        # >>> PARALLELISM: SP — all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Composed model — vision tower + text decoder + merge + sampler.
# =============================================================================


class LlavaForConditionalGeneration(nn.Module):
    """Composed LLaVA model: CLIP vision tower + projector + Llama text decoder."""

    def __init__(self, config: LlavaConfig):
        super().__init__()

        self.config = config
        self.text_config = config.text_config

        # <-- MODEL-SPECIFIC: vision tower + projector, and the text decoder.
        # One engine runs both (the factory rejects the split encoder and
        # language-model pools).
        self.visual = LlavaVisionModel(config.vision_config)
        self.language_model = LlavaTextModel(config.text_config)

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if config.text_config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.text_config.vocab_size}) is not divisible "
                f"by the TP size ({self.world_size}). The lm_head shards the "
                "vocabulary evenly. Use a TP size that divides the vocabulary."
            )

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
            dtype=config.text_config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=self.text_config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=self.text_config.hidden_size,
                unpadded_size=self.text_config.hidden_size,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The runner calls this policy one time for each graph, before the cache
        hash. Return the full argument list for that graph. An explicit
        ``--optimization-level`` from the caller wins, and the runner then does
        not call this policy.

        LLaVA compiles the decode graph and the vision encoder graph at ``-O3``.
        Prefill keeps the base level.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])
            ['-O3']
            >>> model.compiler_args_for("prefill", None, ["-O1"])
            ['-O1']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved arguments of this graph for an in-process compile.

        Example:
            >>> with model._scoped_compiler_args("encoder"):
            ...     model.visual(...)  # doctest: +SKIP
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the composed model from an HF config and the NeuronConfigs."""
        config = LlavaConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Forward (text backbone -> sampling)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        # <-- On-device image encoder cache inputs (prefill only). The runner
        #     injects them as mm_kwargs.
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one image-prefill or text-decode step."""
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
                f"Prompt length {T} is too short for sequence parallelism "
                f"(world_size={self.world_size}). Use a prompt with length > "
                f"{self.world_size} and divisible by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache wiring (text layers)
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Vision encoder hooks (warmup and EPD)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower, which the encoder warmup compiles and calls."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only tensors for the vision encoder forward signature.

        The worker adds ``encoder_cache_buffer``. ``write_block_ids`` sends
        every block of the warmup to cache block 0, which holds no image yet.

        Example:
            >>> inputs = model.build_encoder_synthetic_inputs(576, cfg, "cpu")  # doctest: +SKIP
            >>> inputs["pixel_patches"].shape  # doctest: +SKIP
            torch.Size([16, 576, 588])
        """
        vc = self.config.vision_config
        num_blocks = compiled_block_count(
            bucket,
            encoder_neuron_config.encoder_attention_block_size,
            encoder_neuron_config.dp_size,
        )
        seq = self.visual.padded_seq_len()
        return {
            "pixel_patches": torch.zeros(
                num_blocks,
                vc.num_patches,
                vc.patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "bound_min": torch.zeros(
                num_blocks, seq, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.full(
                (num_blocks, seq, 1),
                vc.num_positions,
                dtype=torch.int32,
                device=device,
            ),
            "write_block_ids": torch.zeros(
                num_blocks, dtype=torch.int64, device=device
            ),
        }

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls,
        num_hidden_layers: int,
        tie_word_embeddings: bool,
        layout: dict[str, str | None],
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its HF checkpoint key or keys.

        ``layout`` is the result of ``detect_checkpoint_layout``.

        Raises:
            ValueError: The embeddings are not tied and the checkpoint has no
                lm_head tensor.
        """
        prefix = layout["text"]
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{prefix}.embed_tokens.weight",
            "language_model.norm.weight": f"{prefix}.norm.weight",
        }

        # llava-1.5-7b has tie_word_embeddings=False, with a separate lm_head.
        if tie_word_embeddings:
            mappings["lm_head.weight"] = f"{prefix}.embed_tokens.weight"
        elif layout["lm_head"] is None:
            raise ValueError(
                "The config sets tie_word_embeddings=False, but the checkpoint "
                "has no lm_head weight. Use a complete llava-hf checkpoint."
            )
        else:
            mappings["lm_head.weight"] = layout["lm_head"]

        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{prefix}.layers.{layer_id}"

            # Fused QKV: a list value goes to fused_qkv_weight_loader.
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"

            # The 2 layer norms live in the modules that fold them in.
            mappings[f"{our}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{our}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )

            mappings[f"{our}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{our}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{our}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"

        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text decoder weights, then the vision tower weights.

        The loader casts each fp16 checkpoint tensor to bf16. A text parameter
        without a checkpoint tensor causes an error.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        layout = detect_checkpoint_layout(checkpoint.get_tensor_names())

        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers),
            self.text_config.tie_word_embeddings,
            layout,
        )
        # The vision tower loads its own weights below, on the encoder TP
        # group. Load the other parameters here.
        text_only = _TextOnlyView(self)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            text_only,
            mappings,
            device,
            strict=True,
        ).state_dict

        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.text_config.torch_dtype:
                rank_sharded[name] = tensor.to(self.text_config.torch_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision tower loads its weights on the encoder TP group, on the
        # CPU side, independent of the text TP shard.
        self.visual.load_weights(
            checkpoint_path,
            device="cpu",
            cpu_mode=True,
            vision_prefix=layout["vision"],
            projector_prefix=layout["projector"],
            cache_dir=cache_dir,
        )

    # ------------------------------------------------------------------
    # Image path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_embeds: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode images, then allocate and write the on-device cache blocks.

        Each image occupies one cache block of ``num_patches`` (576) tokens.
        The encoder writes the projector output into ``encoder_cache.buffer``.
        When the images of one step need more tokens than the largest encoder
        bucket holds, the encoder runs once for each group of images that fits.

        Args:
            pixel_values: ``[num_images, 3, 336, 336]`` pixels from the LLaVA
                processor, or a list of ``[3, 336, 336]`` tensors.
            image_embeds: Not supported. Give pixel_values.
            encoder_cache: EncoderCacheBlocks (buffer, allocate, scratch_block_id).
            mm_hashes: One identifier for each image, in image order.
        """
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        if image_embeds is not None:
            raise ValueError(
                "image_embeds input is not supported for LLaVA on Neuron. "
                "Give the image as pixel_values."
            )
        if pixel_values is None:
            raise ValueError(
                "embed_multimodal received no pixel_values. Give the image "
                "modality as pixel_values."
            )
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = torch.stack(list(pixel_values), dim=0)

        cache: EncoderCacheBlocks = encoder_cache
        vc = self.config.vision_config
        enc_nc = vc.neuron_config
        t_start = _time.perf_counter()

        num_images = pixel_values.shape[0]
        if mm_hashes is None or len(mm_hashes) != num_images:
            raise ValueError(
                f"embed_multimodal received "
                f"{0 if mm_hashes is None else len(mm_hashes)} mm_hashes for "
                f"{num_images} images. Give one mm_hash for each image."
            )
        expected = (vc.num_channels, vc.image_size, vc.image_size)
        if tuple(pixel_values.shape[1:]) != expected:
            raise ValueError(
                f"pixel_values shape {tuple(pixel_values.shape)} is not "
                f"[N, {expected[0]}, {expected[1]}, {expected[2]}]. Use the "
                "LLaVA image processor."
            )

        # 1. Patchify: [N, C, G*P, G*P] -> [N, G*G, C*P*P] with (C, P, P) rows,
        #    the same order as the patch Conv2d weight.
        grid = vc.image_size // vc.patch_size
        p = vc.patch_size
        patches = (
            pixel_values.reshape(num_images, vc.num_channels, grid, p, grid, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(num_images, vc.num_patches, vc.patch_dim)
        )

        # 2. Allocate one cache block for each image.
        block_size = enc_nc.encoder_attention_block_size
        write_blocks: list[int] = []
        for i in range(num_images):
            blocks = cache.allocate(
                mm_hashes[i], cache.dense_tokens_per_block(vc.num_patches, block_size)
            )
            write_blocks.extend(blocks)

        # 3. Run the encoder on groups of images that fit the largest bucket.
        images_per_run = max(enc_nc.num_encoder_input_buckets) // vc.num_patches
        for first in range(0, num_images, images_per_run):
            last = min(first + images_per_run, num_images)
            self._run_vision_encoder(
                patches[first:last], write_blocks[first:last], cache
            )
        logger.debug(
            "[embed_multimodal] %d images: %.1fms",
            num_images,
            (_time.perf_counter() - t_start) * 1000,
        )

    def _run_vision_encoder(
        self, patches: torch.Tensor, write_blocks: list[int], cache
    ) -> None:
        """Run the vision encoder graph of one bucket on up to a bucket of images.

        Args:
            patches: ``[n, num_patches, patch_dim]`` patchified images.
            write_blocks: The cache block of each image.
            cache: The EncoderCacheBlocks of the runner.
        """
        vc = self.config.vision_config
        enc_nc = vc.neuron_config
        num_images = patches.shape[0]

        # Select the smallest bucket that holds the images, and pad the image
        # count to the block count of its compiled graph.
        num_blocks = select_encoder_blocks(
            num_images * vc.num_patches,
            enc_nc.num_encoder_input_buckets,
            enc_nc.encoder_attention_block_size,
            enc_nc.dp_size,
        )
        if num_blocks > num_images:
            patches = torch.nn.functional.pad(
                patches, (0, 0, 0, 0, 0, num_blocks - num_images)
            )

        # Bounds: each row reads the class token and the 576 patches.
        seq = self.visual.padded_seq_len()
        bound_min = torch.zeros(num_blocks, seq, 1, dtype=torch.int32)
        bound_max = torch.full(
            (num_blocks, seq, 1), vc.num_positions, dtype=torch.int32
        )

        # write_block_ids: pad the bucket tail with the scratch block id.
        write_block_ids = torch.tensor(
            write_blocks + [cache.scratch_block_id] * (num_blocks - num_images),
            dtype=torch.int64,
        )

        # Run the encoder in cache-write mode (input-output alias on
        # cache.buffer). Scope the "encoder" graph arguments, so the graph
        # hashes to the same arguments as the warmup.
        device = next(self.visual.parameters()).device
        with self._scoped_compiler_args("encoder"):
            self.visual(
                pixel_patches=patches.to(dtype=vc.torch_dtype, device=device),
                bound_min=bound_min.to(device),
                bound_max=bound_max.to(device),
                encoder_cache_buffer=cache.buffer,
                write_block_ids=write_block_ids.to(device),
            )


class _TextOnlyView(nn.Module):
    """Expose the text parameters of the composed model, without the vision tower.

    The checkpoint loader walks ``named_parameters()``. The vision tower loads
    on its own TP group, so the text load must not include its parameters.
    """

    def __init__(self, model: LlavaForConditionalGeneration):
        super().__init__()
        object.__setattr__(self, "_model", model)

    def named_parameters(self, prefix: str = "", recurse: bool = True, **kwargs):
        for name, param in self._model.named_parameters(
            prefix=prefix, recurse=recurse, **kwargs
        ):
            if not name.startswith("visual."):
                yield name, param
