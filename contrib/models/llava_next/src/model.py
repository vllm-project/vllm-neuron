# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-NeXT composed model (BF16).

Top-level ``LlavaNextForConditionalGeneration``: CLIP vision tower with the
anyres merge, a Mistral-7B text decoder, and the image-placeholder fusion.

The text decoder is dense Mistral (GQA 32Q/8KV, head_dim=128, SiLU, standard
1D RoPE with rope_theta=1e6, no sliding window). It has no QK-norm.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    Code specific to LLaVA-NeXT.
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
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    build_per_head_slot_mapping,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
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

from .anyres import (
    compute_write_indices,
    crops_for_bucket,
    group_images_into_calls,
    pick_bucket_crops,
    plan_image_layout,
    split_pixel_values,
)
from .config import LlavaNextConfig, LlavaNextTextConfig
from .vision_encoder import LlavaNextVisionEncoder

logger = logging.getLogger(__name__)

# HF checkpoint prefixes. The text decoder lives under `language_model.model.*`
# and its head under `language_model.lm_head.*`.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def _tp_reduce_fp32(tp_group, partial: torch.Tensor, scatter: bool) -> torch.Tensor:
    """>>> PARALLELISM: Sum the TP partial outputs in FP32. <<<

    A BF16 collective rounds the running sum at each step of the reduction.
    HF rounds the full projection output one time. The FP32 sum keeps one
    final rounding: the result goes back to the input dtype one time.
    ``scatter`` selects the reduce-scatter of the prefill SP layout. Otherwise
    the function does an all-reduce.
    """
    dtype = partial.dtype
    partial = partial.to(torch.float32)
    if scatter:
        total = tp_group.reduce_scatter(partial, dim=0)
    else:
        total = tp_group.all_reduce(partial)
    return total.to(dtype)


# =============================================================================
# Text decoder
# =============================================================================


class LlavaNextTextRMSNorm(nn.Module):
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


class LlavaNextTextRotaryEmbedding(nn.Module):
    """Standard RoPE for the LLaVA-NeXT decoder (no Llama3-style scaling).

    <-- MODEL-SPECIFIC: rope_theta=1_000_000, no rope_scaling.
    """

    def __init__(self, config: LlavaNextTextConfig):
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


class LlavaNextTextAttention(nn.Module):
    """Multi-head attention with TP head sharding (Mistral GQA).

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather from SP → QKV (with fused input norm) → RoPE →
      attn → O proj → reduce-scatter to SP
    - Decode: fused megakernel (with fused input norm) → all-reduce (no SP)

    <-- MODEL-SPECIFIC:
    - GQA: 32 Q heads / 8 KV heads (Mistral-7B)
    - No QK-norm, no attention bias, no sinks, no sliding window
    - Standard RoPE (rotate_half)
    """

    def __init__(self, config: LlavaNextTextConfig, layer_idx: int):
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
        self.input_layernorm = LlavaNextTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        # 3D views of the caches, for the nkh == 1 decode kernel. bind_kv_cache
        # makes them, because the decode graph must not make the view itself.
        self.k_cache_3d = None
        self.v_cache_3d = None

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

        # Step 3: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        if attn_metadata[layer_name].get("kv_segment_size"):
            # The factory refuses segmented prefill. A prefill step attends only
            # to its own tokens, so a prompt must prefill in one step.
            raise ValueError(
                "LLaVA-NeXT on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets and set --max-num-batched-tokens to "
                "--max-model-len."
            )

        # paged_slot_indices sends a padding slot (-1) to the null block.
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

        # Step 4: Causal attention over the tokens of this step. No sinks, no
        # sliding window.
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

        # Step 5: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = _tp_reduce_fp32(self.tp_group, attn_output, scatter=True)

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
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: no QK-norm (rmsnorm_QK_pre_rope_enabled=False).
        No sinks, no sliding window.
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
            )

        # Fold the pre-attention RMSNorm into the megakernel. The kernel reads
        # gamma as [1, H]. Both call sites below share these 3 arguments.
        rmsnorm_X_gamma = self.input_layernorm.weight.view(1, -1)
        rmsnorm_X_eps = self.input_layernorm.variance_epsilon

        # GQA (nkh > 1, e.g. TP=4 on the 8-KV-head model) reaches the fused
        # decode megakernel only via a per-head 3D block table + the 4D cache
        # kept as-is; a 2D table routes GQA to the slow torch fallback.
        # In-kernel KV cache update (update_cache=True): the kernel writes the new
        # K/V into the paged cache, so no scatter runs after it and K/V never go to
        # HBM and back. The kernel then returns the attention output only.
        # The slots index the flat num_blocks * kv_heads pool, the same pool that
        # the per-head block table targets. The kernel reads uint32.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        if nkh > 1:
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )

            output = NF.attention_decode(
                X=X,
                X_hidden_dim_actual=self.hidden_size,
                rmsnorm_X_enabled=True,
                rmsnorm_X_eps=rmsnorm_X_eps,
                rmsnorm_X_gamma=rmsnorm_X_gamma,
                W_qkv=self.qkv_proj_weight,
                bias_qkv=None,
                rmsnorm_QK_pre_rope_enabled=False,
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

            if self.world_size > 1:
                output = _tp_reduce_fp32(self.tp_group, output, scatter=False)

            return output

        # nkh == 1 (TP >= num_kv_heads): the kernel takes a 3D
        # [num_blocks, block_len, d_head] cache + a 2D [B, num_blocks] table.
        k_cache = self.k_cache_3d if self.k_cache_3d is not None else self.k_cache
        v_cache = self.v_cache_3d if self.v_cache_3d is not None else self.v_cache

        active_blocks_table = block_table.to(torch.int32)

        # <-- MODEL-SPECIFIC: Mistral has no QK-norm.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=rmsnorm_X_eps,
            rmsnorm_X_gamma=rmsnorm_X_gamma,
            W_qkv=self.qkv_proj_weight,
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
            output = _tp_reduce_fp32(self.tp_group, output, scatter=False)

        return output


class LlavaNextTextMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP + SP <<<
    - gate_proj, up_proj: hidden → intermediate/TP per rank
    - down_proj: intermediate/TP → hidden per rank
    - Prefill: all-gather from SP → compute → reduce-scatter to SP
    - Decode: compute → all-reduce

    <-- MODEL-SPECIFIC: SiLU activation (gate * silu(up)), no bias.
    """

    def __init__(self, config: LlavaNextTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # The post-attention RMSNorm
        self.post_attention_layernorm = LlavaNextTextRMSNorm(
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

        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config: LlavaNextTextConfig):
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

        This module owns ``post_attention_layernorm``. The caller must not normalize first.
        Decode folds that norm into the kernel. ``fused_add_tensor`` also folds the
        attention residual in. The return is then ``(output, sum)``. The layer uses the
        sum as its next residual. Prefill norms before the gather, which keeps the norm on the
        local shard, and it takes no fused add, because the residual is on the
        shard while the kernel input is gathered.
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
            # Turn the column tiling off which introduces gate-up product transpose
            # before the down projection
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
            output = _tp_reduce_fp32(self.tp_group, output, scatter=is_prefill)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class LlavaNextTextDecoderLayer(nn.Module):
    """Single LLaVA-NeXT decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MLP → residual

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one. Decode folds each norm
    into the kernel that follows it, and folds the attention residual add into
    the MLP kernel. Prefill folds the pre-attention norm only.
    """

    def __init__(self, config: LlavaNextTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = LlavaNextTextAttention(config, layer_idx=layer_idx)
        self.mlp = LlavaNextTextMLP(config)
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
        # before the norm and returns the sum. That removes 1 add operator and
        # the gap between the 2 kernels. The second add stays here.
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


class LlavaNextTextModel(nn.Module):
    """LLaVA-NeXT text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP-only. SP needs
    ``T % world_size == 0`` and ``T > world_size`` on the prompt length.
    """

    def __init__(self, config: LlavaNextTextConfig):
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

        # <-- MODEL-SPECIFIC: 32 decoder layers (Mistral-7B)
        self.layers = nn.ModuleList(
            [
                LlavaNextTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm
        self.norm = LlavaNextTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlavaNextTextRotaryEmbedding(config)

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
        # <-- On-device vision encoder cache inputs (prefill-only).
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

        # Image embedding merge (prefill only, decode has no image inputs). Copy
        # the encoder outputs from the on-device cache blocks into the image
        # placeholder positions. The merge does the SP coordinate remap, so it
        # runs on the SP-sharded hidden_states. The cache holds no deepstack
        # rows, so the second output is None.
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
# Composed model — vision encoder + text decoder + fusion + sampler.
# =============================================================================


class LlavaNextForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """Composed LLaVA-NeXT model: CLIP vision tower + Mistral text decoder.

    ``SupportsEncoderWarmup`` lets the shared encoder warmup compile the vision
    tower for each crop bucket before the first request.
    """

    def __init__(self, config: LlavaNextConfig):
        super().__init__()

        # >>> PARALLELISM: disaggregated encoder roles (encoder-only or
        # language-model-only engine). The factory refuses both. <<<
        # Read the role flags from the vision encoder neuron config.
        # Both are False for a single-pool model.
        vision_neuron_config = (
            config.vision_config.neuron_config if config.vision_config else None
        )
        self.mm_encoder_only = bool(
            vision_neuron_config and vision_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            vision_neuron_config and vision_neuron_config.mm_language_model_only
        )

        self.config = config
        self.text_config = config.text_config

        # <-- MODEL-SPECIFIC: vision tower. The runner finds it by the attribute
        #     name "visual". A language-model-only engine builds no tower.
        if config.vision_config is not None and not self.mm_language_model_only:
            self.visual = LlavaNextVisionEncoder(config.vision_config)
        else:
            self.visual = None

        if not self.mm_encoder_only:
            self.language_model = LlavaNextTextModel(config.text_config)
        else:
            self.language_model = None

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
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
        else:
            self.lm_head = None
            self.sampler = None

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The runner calls this policy one time for each graph, before the cache
        hash. An explicit ``--optimization-level`` from the caller wins, and
        the runner then does not call this policy.

        LLaVA-NeXT compiles the decode graph and the vision-encoder graph at
        ``-O3``, the same policy as the other encoder models. Prefill keeps the
        base level.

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

        Open a null scope when the runner did not enable per-graph tuning, so
        the base arguments apply.

        Example:
            >>> with model._scoped_compiler_args("encoder"):
            ...     model.visual(...)  # doctest: +SKIP
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower. None on a language-only PD pool."""
        return self.visual

    @staticmethod
    def _crop_bounds(
        num_crops: int, block_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the bounds that mask the padding of each crop block."""
        bound_min = torch.zeros(num_crops, block_size, 1, dtype=torch.int32)
        bound_max = torch.full((num_crops, block_size, 1), seq_len, dtype=torch.int32)
        return bound_min, bound_max

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only vision tower inputs for one raw-token bucket.

        Use the crop count rule of embed_multimodal, so the shapes match serving.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_crops = crops_for_bucket(bucket, block_size, encoder_neuron_config.dp_size)
        bound_min, bound_max = self._crop_bounds(num_crops, block_size, vc.seq_len)
        return {
            "pixel_values": torch.zeros(
                num_crops,
                vc.num_channels,
                vc.image_size,
                vc.image_size,
                dtype=vc.torch_dtype,
                device=device,
            ),
            "bound_min": bound_min.to(device),
            "bound_max": bound_max.to(device),
            "write_indices": torch.zeros(
                num_crops * vc.num_patches, dtype=torch.int64, device=device
            ),
            "newline_write_indices": torch.zeros(
                num_crops * vc.patches_per_side, dtype=torch.int64, device=device
            ),
        }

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
        """Build the composed model from a raw HF config and the neuron configs.

        The runner calls ``from_configs(hf_config=, text_neuron_config=,
        encoder_neuron_config=)``. This method gives ``encoder_neuron_config``
        to the vision sub-config.
        """
        config = LlavaNextConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            vision_neuron_config=encoder_neuron_config,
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
        # <-- On-device vision encoder cache inputs (prefill-only). The runner
        #     gives them as mm_kwargs.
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
        if self.language_model is None:
            return KVSpec(layers=[])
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
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            k_cache = kv_caches[layer_name][0]
            v_cache = kv_caches[layer_name][1]
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache
            # Prefill keeps the 4D cache, because its index_put_ gives a head
            # index. Decode at nkh == 1 needs a 3D cache. Make that view here,
            # one time, so the decode graph gets a plain input.
            if k_cache.dim() == 4 and k_cache.shape[1] == 1:
                layer.self_attn.k_cache_3d = k_cache.squeeze(1)
                layer.self_attn.v_cache_3d = v_cache.squeeze(1)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Map each text-decoder parameter name to its checkpoint key or keys."""
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
        }

        # tie_word_embeddings=False for llava-v1.6-mistral-7b: lm_head reads
        # language_model.lm_head.weight.
        if tie_word_embeddings:
            mappings["lm_head.weight"] = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = HF_LM_HEAD_KEY

        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"

            # Fused QKV: a list value selects fused_qkv_weight_loader.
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
        """Load the text-decoder weights, then the vision-tower weights.

        The checkpoint stores float16. The loader casts every text tensor to the
        bfloat16 text dtype. The vision tower loads its own weights through the
        encoder TP group on the CPU.
        """
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers),
                self.text_config.tie_word_embeddings,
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

            for name, tensor in rank_sharded.items():
                if tensor.dtype != self.text_config.torch_dtype:
                    rank_sharded[name] = tensor.to(self.text_config.torch_dtype)

            self.load_state_dict(rank_sharded, strict=False, assign=True)

        if self.visual is not None:
            self.visual.load_weights(
                checkpoint_path, device="cpu", cpu_mode=True, cache_dir=cache_dir
            )

    # ------------------------------------------------------------------
    # Image-fusion path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_sizes: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the images and write the merged features to the on-device cache.

        The runner groups the mm_kwargs by modality, so one call holds only
        images. For each image, this method plans the anyres layout and
        allocates one cache row for each image token. It then groups whole
        images into encoder calls of one compiled crop bucket. The encoder graph
        writes the features and the ``image_newline`` vectors to the cache.

        Args:
            pixel_values: ``[B, n, 3, 336, 336]`` or a list of ``[n_i, 3, 336,
                336]`` crops. The processor can pad the crop axis. This method
                keeps the first ``1 + nph * npw`` crops of each image, the same
                rule as the HF model.
            image_sizes: ``[B, 2]`` original ``(height, width)`` of each image.
            encoder_cache: EncoderCacheBlocks (buffer, allocate, scratch_block_id).
            mm_hashes: One identifier for each image, in image order.
        """
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        if pixel_values is None or image_sizes is None:
            raise ValueError(
                "embed_multimodal received no pixel_values or no image_sizes. "
                "Give both for the image modality."
            )
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "image_embeds input is not supported. Give pixel_values and "
                "image_sizes."
            )
        cache: EncoderCacheBlocks = encoder_cache
        vc = self.config.vision_config
        vision_neuron_config = vc.neuron_config
        if vision_neuron_config is None:
            raise ValueError(
                "The vision config has no encoder neuron config. Set the "
                "encoder neuron config to run the image encoder."
            )
        t_start = _time.perf_counter()

        # 1. Original size of each image.
        if isinstance(image_sizes, torch.Tensor):
            sizes = [tuple(int(v) for v in s) for s in image_sizes.reshape(-1, 2)]
        else:
            sizes = [
                tuple(int(v) for v in torch.as_tensor(s).flatten()) for s in image_sizes
            ]
        num_images = len(sizes)
        if mm_hashes is None or len(mm_hashes) != num_images:
            raise ValueError(
                f"embed_multimodal received "
                f"{0 if mm_hashes is None else len(mm_hashes)} mm_hashes for "
                f"{num_images} images. Give one mm_hash for each image."
            )

        # 2. Anyres layout of each image, and the crops that the encoder runs.
        layouts = [
            plan_image_layout(
                size, vc.image_grid_pinpoints, vc.image_size, vc.patches_per_side
            )
            for size in sizes
        ]
        crops = []
        for index, (part, layout) in enumerate(
            zip(split_pixel_values(pixel_values, num_images), layouts)
        ):
            if part.shape[0] < layout.num_crops:
                raise ValueError(
                    f"Image {index} has {part.shape[0]} crops but its size "
                    f"{layout.image_size} needs {layout.num_crops}. Use the "
                    "LLaVA-NeXT image processor."
                )
            crops.append(part[: layout.num_crops])

        # 3. Allocate one cache row for each image token.
        cache_block_size = cache.block_size
        cache_rows = []
        for mm_hash, layout in zip(mm_hashes, layouts):
            block_ids = cache.allocate(
                mm_hash,
                EncoderCacheBlocks.dense_tokens_per_block(
                    layout.num_tokens, cache_block_size
                ),
            )
            cache_rows.append(
                [
                    block_ids[j // cache_block_size] * cache_block_size
                    + j % cache_block_size
                    for j in range(layout.num_tokens)
                ]
            )
        scratch_row = cache.scratch_block_id * cache_block_size

        # 4. Group whole images into calls of one compiled crop bucket.
        buckets = vision_neuron_config.num_encoder_input_buckets
        if not buckets:
            raise ValueError(
                "num_encoder_input_buckets is empty. Configure one or more "
                "encoder buckets for the image modality."
            )
        block_size = vision_neuron_config.encoder_attention_block_size
        bucket_crops = [
            crops_for_bucket(b, block_size, vision_neuron_config.dp_size)
            for b in buckets
        ]
        calls = group_images_into_calls(
            [layout.num_crops for layout in layouts], max(bucket_crops)
        )

        device = next(self.visual.parameters()).device
        for call in calls:
            call_crops = torch.cat([crops[i] for i in call], dim=0)
            num_call_crops = pick_bucket_crops(call_crops.shape[0], bucket_crops)
            if call_crops.shape[0] < num_call_crops:
                call_crops = torch.cat(
                    [
                        call_crops,
                        call_crops.new_zeros(
                            num_call_crops - call_crops.shape[0],
                            *call_crops.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            write_indices, newline_indices = compute_write_indices(
                [layouts[i] for i in call],
                [cache_rows[i] for i in call],
                num_call_crops,
                vc.num_patches,
                vc.patches_per_side,
                scratch_row,
            )
            bound_min, bound_max = self._crop_bounds(
                num_call_crops, block_size, vc.seq_len
            )
            # Scope the "encoder" graph arguments, so the compiled graph hashes
            # to the same arguments (-O3) as the capture and the warmup.
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    pixel_values=call_crops.to(dtype=vc.torch_dtype, device=device),
                    bound_min=bound_min.to(device),
                    bound_max=bound_max.to(device),
                    encoder_cache_buffer=cache.buffer,
                    write_indices=write_indices.to(device),
                    newline_write_indices=newline_indices.to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images, %d encoder calls: %.1fms",
            num_images,
            len(calls),
            (_time.perf_counter() - t_start) * 1000,
        )
