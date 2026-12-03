# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Fun-Audio-Chat text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of Fun-Audio-Chat: the dense
Qwen3 text decoder and the ``lm_head``. The audio towers of the checkpoint
(``continuous_audio_tower``, ``audio_tower`` and ``audio_invert_tower``) are
not implemented.

The decoder has the Qwen3-8B geometry: 36 layers, hidden size 4096, GQA with
32 Q heads and 8 KV heads of head_dim 128, a per-head RMSNorm on Q and K
before RoPE, no bias, a SiLU gated MLP with intermediate size 12288, RMSNorm,
1D RoPE with theta 5e6, and a separate ``lm_head``.

The decoder classes are adapted from the Qwen3-ASR text decoder in
``vllm_neuron/model/qwen3_asr/model_bf16.py`` (vLLM Neuron 0.32.0.1.3.0),
which is the same dense Qwen3 stack. This module drops the audio embedding
merge and the audio tower, reads the decoder tensors from the
``language_model.*`` keys of the Fun-Audio-Chat checkpoint, and changes two
numerical steps:

- The TP partial outputs of the O projection and of the MLP down projection
  are summed in FP32 and cast back to BF16 once (``_tp_reduce``). A BF16
  all-reduce or reduce-scatter rounds the running sum at every step, and the
  HF reference has no such step.
- The prefill attention gives the softmax scale to the attention kernel
  (``prefill_attention.causal_flash_attention``), which applies it to the
  FP32 scores, instead of scaling Q in BF16 first.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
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

from .config import FunAudioChatTextConfig
from .prefill_attention import causal_flash_attention

logger = logging.getLogger(__name__)

# HF checkpoint prefixes. The text decoder is under ``language_model.model.*``
# and its head under ``language_model.lm_head.weight``.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def tp_head_layout(
    num_attention_heads: int, num_key_value_heads: int, tp_size: int
) -> tuple[int, int, int]:
    """Return the per-rank head layout at a TP degree, or raise.

    Each rank holds ``num_attention_heads / tp_size`` Q heads. With fewer KV
    heads than ranks, each rank holds one KV head and a group of
    ``tp_size / num_key_value_heads`` ranks shares it.

    Returns:
        ``(q_heads_per_rank, kv_heads_per_rank, num_kv_replicas)``.

    Raises:
        ValueError: If the TP degree does not divide the Q heads, or does not
            divide (or is not a multiple of) the KV heads.

    Example:
        >>> tp_head_layout(32, 8, 8)
        (4, 1, 1)
        >>> tp_head_layout(32, 8, 16)
        (2, 1, 2)
    """
    if num_attention_heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads ({num_attention_heads}) is not divisible by the "
            f"TP size ({tp_size}). Use a TP size that divides it."
        )
    if tp_size >= num_key_value_heads:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(
                f"The TP size ({tp_size}) is not a multiple of num_key_value_heads "
                f"({num_key_value_heads}), so the KV heads cannot be replicated "
                "evenly. Use a TP size that divides the KV heads or is a multiple "
                "of them."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads ({num_key_value_heads}) is not divisible by the "
            f"TP size ({tp_size}). Use a TP size that divides it."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def _wait_collective(tensor: torch.Tensor) -> torch.Tensor:
    """Return a plain tensor for a functional collective output.

    In CPU mode, a collective gives a lazy AsyncCollectiveTensor, and the NKI
    kernel HOP has no rule for it. Wait for the value before it reaches a
    kernel. On device, the collective gives a plain tensor, and this function
    then does nothing.

    Example:
        >>> x = _wait_collective(tp_group.all_gather(x, dim=0))  # doctest: +SKIP
    """
    if isinstance(tensor, AsyncCollectiveTensor):
        tensor = tensor.wait()
    return tensor


def _tp_reduce(
    tp_group, x: torch.Tensor, scatter_dim: int | None = None
) -> torch.Tensor:
    """Sum the TP partials of ``x`` in FP32 and cast the sum back to ``x.dtype``.

    With ``scatter_dim`` None this is an all-reduce. Otherwise it is a
    reduce-scatter on ``scatter_dim``, which returns this rank's shard.

    Example:
        >>> out = _tp_reduce(tp_group, partial, scatter_dim=0)  # doctest: +SKIP
    """
    out_dtype = x.dtype
    x = x.to(torch.float32)
    if scatter_dim is None:
        x = tp_group.all_reduce(x)
    else:
        x = tp_group.reduce_scatter(x, dim=scatter_dim)
    return _wait_collective(x).to(out_dtype)


# =============================================================================
# Text decoder
# =============================================================================


class FunAudioChatTextRMSNorm(nn.Module):
    """RMS normalization in FP32, cast back to the input dtype."""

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


class FunAudioChatTextRotaryEmbedding(nn.Module):
    """Default 1D RoPE (no scaling), theta 5e6 on Fun-Audio-Chat-8B."""

    def __init__(self, config: FunAudioChatTextConfig):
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


class FunAudioChatTextAttention(nn.Module):
    """GQA attention with TP head sharding and a per-head QK RMSNorm.

    - Q, K and V heads are sharded over the TP ranks. With fewer KV heads than
      ranks, a group of ranks shares one KV head.
    - Prefill: all-gather from SP, the fused input RMSNorm + QKV + QK norm +
      RoPE kernel, the KV cache write, attention with the scale in the kernel,
      the O projection and an FP32 reduce-scatter to SP.
    - Decode: the fused attention block kernel (input norm, QKV, QK norm, RoPE,
      in-place KV cache write, attention, O projection), then an FP32
      all-reduce.

    The QK norm is applied before RoPE. There is no attention bias, no sink and
    no sliding window.
    """

    def __init__(self, config: FunAudioChatTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        ) = tp_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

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

        # Pre-attention input RMSNorm.
        self.input_layernorm = FunAudioChatTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # Per-head QK norm (on head_dim, not on hidden_size).
        self.q_norm = FunAudioChatTextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_norm = FunAudioChatTextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        # The KV caches are bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Shard the QKV and O projection weights. HF stores them transposed."""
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill or the decode path.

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
        # The gather precedes the fused norm, so each rank normalizes every
        # token instead of its own shard. RMSNorm is per token, so the result
        # is the same.
        if self.world_size > 1:
            hidden_states = _wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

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
        tokens, _ = hidden_states.shape

        # Fused input RMSNorm + QKV projection + pre-RoPE QK norm + RoPE.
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
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Per-head layout: [T, Nh, Dh] -> [Nh, T, Dh].
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # KV cache write. A padding slot (-1) writes the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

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

        # Attention: no sink, no sliding window.
        if kv_segment_size:
            # Segmented prefill attends to the cached context of the earlier
            # chunks through the paged KV cache.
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

            # q, k: [Nh, Dh, T]; v: [Nh, T, Dh]. The output is [Nh, Dh, T].
            attn_output = causal_flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Output projection.
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # FP32 reduce-scatter to the SP layout.
        if self.world_size > 1:
            attn_output = _tp_reduce(self.tp_group, attn_output, scatter_dim=0)

        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Run the fused attention block kernel with TP.

        The kernel applies the QK norm before RoPE
        (``rmsnorm_QK_pre_rope_enabled=True``) with the learned norm weights,
        so decode matches prefill.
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

        # Positions are required to build the causal attention mask.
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
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # Pass vLLM's shared KV mapping as is: the 2D block table and the slots
        # [B, S]. attention_decode builds the per-head mapping of the kernel
        # from them. Pass the bound 4D cache itself and not a view of it,
        # because the kernel writes the new K/V into it in place
        # (update_cache=True). The kernel then returns the attention output.
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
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

        # FP32 all-reduce of the O projection partials.
        if self.world_size > 1:
            output = _tp_reduce(self.tp_group, output)

        return output


class FunAudioChatTextMLP(nn.Module):
    """Dense SiLU gated MLP with the intermediate dimension sharded over TP.

    - gate_proj, up_proj: hidden -> intermediate / TP on each rank.
    - down_proj: intermediate / TP -> hidden on each rank.
    - Prefill: all-gather from SP, the MLP kernel, FP32 reduce-scatter to SP.
    - Decode: the MLP kernel, then an FP32 all-reduce.
    """

    def __init__(self, config: FunAudioChatTextConfig):
        super().__init__()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # The post-attention RMSNorm.
        self.post_attention_layernorm = FunAudioChatTextRMSNorm(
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
        """Shard the MLP weights over the intermediate dimension."""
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
        """Run the MLP. SP gather and reduce-scatter on prefill, all-reduce on decode.

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first. Decode folds that norm into the kernel, and
        ``fused_add_tensor`` also folds the attention residual in. The return
        is then ``(output, sum)``, and the layer uses the sum as its next
        residual. Prefill normalizes before the gather, which keeps the norm on
        the local shard, and takes no fused add, because the residual is on
        the shard while the kernel input is gathered.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path must not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        if is_prefill:
            # Normalize on the SP shard, before the gather, then tell the
            # kernel that the activation is already normalized.
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = _wait_collective(
                    self.tp_group.all_gather(hidden_states, dim=0)
                )
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        result = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            # Column tiling off: it would transpose the gate-up product before
            # the down projection.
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

        # FP32 sum of the down projection partials.
        if self.world_size > 1:
            output = _tp_reduce(
                self.tp_group, output, scatter_dim=0 if is_prefill else None
            )

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class FunAudioChatTextDecoderLayer(nn.Module):
    """One decoder layer: RMSNorm, attention, residual, RMSNorm, MLP, residual.

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one. Decode folds each
    norm into the kernel that follows it, and folds the attention residual add
    into the MLP kernel. Prefill folds the pre-attention norm only.
    """

    def __init__(self, config: FunAudioChatTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = FunAudioChatTextAttention(config, layer_idx=layer_idx)
        self.mlp = FunAudioChatTextMLP(config)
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
        # before the norm and returns the sum. The second add stays here.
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


class FunAudioChatTextModel(nn.Module):
    """Text decoder backbone.

    Prefill shards the residual stream on dim 0 (sequence parallelism).
    Decode is TP only. SP needs a prefill token count ``T`` with
    ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: FunAudioChatTextConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # Vocab-sharded embedding.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                FunAudioChatTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = FunAudioChatTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = FunAudioChatTextRotaryEmbedding(config)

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
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # VocabDimShardedEmbedding scatters the prefill tokens to SP.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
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
        # The decode embedding ends with an all-reduce. Its output is the input
        # of the first decode kernels (attention and the MLP residual add).
        hidden_states = _wait_collective(hidden_states)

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

        # SP: all-gather the full sequence.
        if is_prefill and self.world_size > 1:
            hidden_states = _wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )

        return hidden_states


# =============================================================================
# Top model: text decoder + lm_head + sampler
# =============================================================================


class FunAudioChatTextForCausalLM(nn.Module):
    """Fun-Audio-Chat for text generation: the text decoder and the ``lm_head``."""

    def __init__(self, config: FunAudioChatTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = FunAudioChatTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # Vocab-dim sharded lm_head (column parallel). With tied embeddings it
        # loads the embedding tensor (see build_text_weight_mappings).
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "FunAudioChatTextForCausalLM":
        """Build the model from the top-level HF config and a NeuronConfig."""
        return cls(FunAudioChatTextConfig.from_configs(hf_config, neuron_config))

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Return the neuronx-cc arguments of one graph.

        The model runner resolves this policy one time per graph, when the
        caller sets no ``--optimization-level``. The decode graph compiles at
        ``-O3``, as the Qwen3-ASR decoder of vLLM Neuron does; the other graphs
        keep the base arguments.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])  # doctest: +SKIP
            ['-O3']
            >>> model.compiler_args_for("prefill", None, ["-O1"])  # doctest: +SKIP
            ['-O1']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step of the text decoder."""
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        T = input_ids.shape[0]

        # Sequence parallelism splits the prefill tokens evenly over the ranks.
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill length {T} is not valid for sequence parallelism "
                f"(world_size={self.world_size}). Use a length that is larger "
                f"than {self.world_size} and a multiple of {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache wiring
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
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
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the parameter name -> checkpoint key(s) map of the decoder.

        Without ``tie_word_embeddings`` (the Fun-Audio-Chat-8B config) the
        ``lm_head`` reads ``language_model.lm_head.weight``. With it, the
        ``lm_head`` reads the embedding tensor.

        Example:
            >>> m = FunAudioChatTextForCausalLM.build_text_weight_mappings(36, False)
            >>> m["lm_head.weight"]
            'language_model.lm_head.weight'
            >>> FunAudioChatTextForCausalLM.build_text_weight_mappings(36, True)[
            ...     "lm_head.weight"
            ... ]
            'language_model.model.embed_tokens.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{p}.embed_tokens.weight",
            "language_model.norm.weight": f"{p}.norm.weight",
            "lm_head.weight": (
                f"{p}.embed_tokens.weight" if tie_word_embeddings else HF_LM_HEAD_KEY
            ),
        }
        for layer_id in range(num_hidden_layers):
            ours = f"language_model.layers.{layer_id}"
            hf = f"{p}.layers.{layer_id}"
            mappings.update(
                {
                    f"{ours}.self_attn.qkv_proj_weight": [
                        f"{hf}.self_attn.q_proj.weight",
                        f"{hf}.self_attn.k_proj.weight",
                        f"{hf}.self_attn.v_proj.weight",
                    ],
                    f"{ours}.self_attn.o_proj_weight": f"{hf}.self_attn.o_proj.weight",
                    f"{ours}.self_attn.q_norm.weight": f"{hf}.self_attn.q_norm.weight",
                    f"{ours}.self_attn.k_norm.weight": f"{hf}.self_attn.k_norm.weight",
                    # The two layer norms live in the modules that fold them in,
                    # so their names carry the self_attn and mlp prefixes. The
                    # HF names stay at the layer level.
                    f"{ours}.self_attn.input_layernorm.weight": (
                        f"{hf}.input_layernorm.weight"
                    ),
                    f"{ours}.mlp.post_attention_layernorm.weight": (
                        f"{hf}.post_attention_layernorm.weight"
                    ),
                    f"{ours}.mlp.gate_proj_weight": f"{hf}.mlp.gate_proj.weight",
                    f"{ours}.mlp.up_proj_weight": f"{hf}.mlp.up_proj.weight",
                    f"{ours}.mlp.down_proj_weight": f"{hf}.mlp.down_proj.weight",
                }
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text decoder and lm_head weights of this rank.

        The checkpoint also holds the audio towers (``continuous_audio_tower.*``,
        ``audio_tower.*`` and ``audio_invert_tower.*``). The mappings do not
        name them, so the load skips them.

        Example:
            >>> model.load_weights("/path/to/Fun-Audio-Chat-8B", "cpu")  # doctest: +SKIP
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint does not have {len(result.missing_keys)} mapped "
                f"keys, for example {result.missing_keys[:4]}. Use a "
                "Fun-Audio-Chat checkpoint with the language_model.* tensors."
            )
        rank_sharded = result.state_dict

        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
