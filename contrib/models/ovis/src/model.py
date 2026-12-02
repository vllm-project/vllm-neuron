# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Ovis2 text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of Ovis2: the Qwen2 decoder
under ``llm.*`` in the checkpoint and its ``lm_head``. The visual tokenizer
(the AIMv2 backbone, the visual head and the visual embedding table) is not
implemented, so the model takes text in and gives text out.

The Qwen2 decoder of Ovis2-1B has GQA (14 Q heads, 2 KV heads, head_dim 64),
a bias on Q, K and V, no bias on O and on the MLP, a SiLU gated MLP, RMSNorm,
1D RoPE and an LM head tied to the embedding.

HIDDEN PADDING:
  The hidden size (896) is not a multiple of 128. The NKI QKV, decode attention
  and MLP kernels need a multiple of 128. The residual stream keeps 896. Each
  kernel input is padded with zeros to ``padded_hidden_size`` (1024), and each
  kernel output is sliced back to 896. The padded weight rows and columns are
  zero. The QKV kernel and the decode kernel get the actual hidden size, so
  the RMS variance uses 896. The MLP norm runs in torch on the 896 columns,
  because the MLP kernel has no actual-hidden-size argument.

PARALLELISM:
  Tensor parallelism (TP) over the heads, the MLP intermediate dimension and
  the vocabulary, with sequence parallelism (SP) of the prefill residual
  stream.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Ovis2-specific.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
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
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    last_dim_padding_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import OvisTextConfig, check_tp_degree

logger = logging.getLogger(__name__)

# HF checkpoint prefixes. The Qwen2 decoder lives under `llm.model.*` and its
# head under `llm.lm_head.*`.
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"


def _pad_last(x: torch.Tensor, size: int) -> torch.Tensor:
    """Pad the last dimension of ``x`` with zeros to ``size``."""
    if x.shape[-1] == size:
        return x
    return F.pad(x, (0, size - x.shape[-1]))


def text_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Return a loader that fuses and shards the Q, K and V biases.

    Rank ``r`` gets ``q[r * q_size:(r + 1) * q_size]``, then the K and V slices
    of KV rank ``r // num_kv_replicas``. The order matches
    ``fused_qkv_weight_loader``, so the bias columns align with the weight
    columns.

    Args:
        q_size: The Q bias width for one rank.
        kv_size: The K (and V) bias width for one rank.
        num_shards: The TP world size.
        num_kv_replicas: The number of ranks that share one KV shard.

    Returns:
        A SafetensorsWeightLoader. Map the parameter to the list
        ``[q_proj.bias, k_proj.bias, v_proj.bias]``.

    Example:
        >>> loader = text_qkv_bias_loader(448, 64, num_shards=2, num_kv_replicas=1)
        >>> q, k, v = torch.arange(896.0), torch.arange(128.0), torch.arange(128.0)
        >>> loader.load([q, k, v], 1)[:2]
        tensor([448., 449.])
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, (
            "text_qkv_bias_loader expects the [Q, K, V] bias slices in order"
        )
        q_slice, k_slice, v_slice = slices
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        q = q_slice[local_rank * q_size : (local_rank + 1) * q_size]
        k = k_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = v_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([q, k, v], dim=0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Text decoder
# =============================================================================


class OvisTextRMSNorm(nn.Module):
    """Qwen2 RMSNorm. The weight multiplies before the cast to the input dtype."""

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


class OvisTextRotaryEmbedding(nn.Module):
    """Standard RoPE for the Qwen2 decoder.

    <-- MODEL-SPECIFIC: rope_theta 1_000_000, no rope_scaling.
    """

    def __init__(self, config: OvisTextConfig):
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


class OvisTextAttention(nn.Module):
    """Qwen2 attention with TP head sharding, a QKV bias and a padded hidden size.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather from SP -> pad -> QKV (fused input norm, bias, RoPE)
      -> attn -> O proj -> slice -> reduce-scatter to SP
    - Decode: pad -> fused megakernel (fused input norm, bias) -> all-reduce
      -> slice

    <-- MODEL-SPECIFIC:
    - GQA: 14 Q heads / 2 KV heads (Ovis2-1B)
    - Bias on Q, K and V. No bias on O. No QK norm.
    - Standard RoPE (rotate_half)
    """

    def __init__(self, config: OvisTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.padded_hidden_size = config.padded_hidden_size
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

        # <-- MODEL-SPECIFIC: the hidden dimension of each weight is padded.
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.padded_hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.padded_hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.o_proj_in_features = o_proj_in_features
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # Pre-attention input RMSNorm. The gamma is padded with zeros, so the
        # padded columns stay zero after the fused norm.
        self.input_layernorm = OvisTextRMSNorm(
            self.padded_hidden_size, config.rms_norm_eps, self.dtype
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
        <-- MODEL-SPECIFIC: Separate Q, K, V with bias. HF stores transposed.
        The hidden dimension is padded with zeros.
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
                padded_hidden_size=self.padded_hidden_size,
                unpadded_hidden_size=self.hidden_size,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            text_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader_with_padding(
                shard_dim=0,
                shard_size=self.o_proj_in_features,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=1,
                padded_size=self.padded_hidden_size,
                unpadded_size=self.hidden_size,
            ),
        )
        set_weight_loader(
            self.input_layernorm.weight,
            last_dim_padding_weight_loader(self.padded_hidden_size),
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
        The input and the output have the unpadded hidden size.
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
        tokens = hidden_states.shape[0]

        # Step 1: Fused input RMSNorm + QKV projection + bias + RoPE. The input
        # is padded. hidden_actual keeps the RMS variance on the real columns.
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=_pad_last(hidden_states, self.padded_hidden_size).unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.view(1, -1),
            hidden_actual=self.hidden_size,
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

        # Step 3: Attention — no sinks, no sliding window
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

        # Step 4: Output projection to the padded hidden size, then slice.
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)[:, : self.hidden_size]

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
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: QKV bias, no QK norm, no sinks, no sliding window.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        X = _pad_last(hidden_states, self.padded_hidden_size).view(
            B, S_decode, self.padded_hidden_size
        )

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

        # In-kernel KV cache update (update_cache=True). The slots index the flat
        # num_blocks * kv_heads pool. The kernel reads uint32.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        if nkh > 1:
            # GQA with more than 1 KV head on each rank needs the per-head 3D
            # block table and the 4D cache.
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            # nkh == 1 (TP >= num_kv_heads): the kernel takes a 3D
            # [num_blocks, block_len, d_head] cache + a 2D [B, num_blocks] table.
            active_blocks_table = block_table.to(torch.int32)
            k_cache = self.k_cache_3d if self.k_cache_3d is not None else self.k_cache
            v_cache = self.v_cache_3d if self.v_cache_3d is not None else self.v_cache

        # <-- MODEL-SPECIFIC: X_hidden_dim_actual keeps the RMS variance on the
        # real columns. bias_qkv adds the Qwen2 QKV bias.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.view(1, -1),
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
            self.tp_group.all_reduce(output)

        return output.reshape(tokens, -1)[:, : self.hidden_size]


class OvisTextMLP(nn.Module):
    """Qwen2 dense MLP with TP intermediate sharding and a padded hidden size.

    >>> PARALLELISM: TP + SP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: norm on the SP shard -> all-gather -> pad -> MLP -> slice ->
      reduce-scatter to SP
    - Decode: norm -> pad -> MLP -> all-reduce -> slice

    <-- MODEL-SPECIFIC: SiLU activation (silu(gate) * up), no bias. The norm
    runs in torch, because the MLP kernel computes the RMS variance over the
    padded width.
    """

    def __init__(self, config: OvisTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        self.padded_hidden_size = config.padded_hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

        self.post_attention_layernorm = OvisTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                self.padded_hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                self.padded_hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, self.padded_hidden_size, dtype=dtype
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights, with hidden padding. <<<"""
        gate_up_loader = sharding_weight_loader_with_padding(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=0,
            padded_size=self.padded_hidden_size,
            unpadded_size=self.hidden_size,
        )
        down_loader = sharding_weight_loader_with_padding(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=1,
            padded_size=self.padded_hidden_size,
            unpadded_size=self.hidden_size,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first. The input and the output have the unpadded hidden size.
        """
        hidden_states = self.post_attention_layernorm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
        output = NF.mlp(
            _pad_last(hidden_states, self.padded_hidden_size),
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            # Turn the column tiling off. Column tiling adds a transpose of the
            # gate-up product before the down projection.
            column_tiling=False,
            norm_type=NormType.NO_NORM,
        )

        if self.world_size > 1:
            if is_prefill:
                # Slice before the reduce-scatter to move less data.
                output = self.tp_group.reduce_scatter(
                    output[:, : self.hidden_size].contiguous(), dim=0
                )
                return output
            self.tp_group.all_reduce(output)
        return output[:, : self.hidden_size]


class OvisTextDecoderLayer(nn.Module):
    """Single Qwen2 decoder layer.

    Architecture: hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one.
    """

    def __init__(self, config: OvisTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = OvisTextAttention(config, layer_idx=layer_idx)
        self.mlp = OvisTextMLP(config)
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
        is_prefill = not self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


class OvisTextModel(nn.Module):
    """Qwen2 text decoder backbone of Ovis2.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP-only. SP needs
    ``T % world_size == 0`` and ``T > world_size`` on the prompt length.
    """

    def __init__(self, config: OvisTextConfig):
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

        # <-- MODEL-SPECIFIC: 24 decoder layers on Ovis2-1B
        self.layers = nn.ModuleList(
            [
                OvisTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = OvisTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = OvisTextRotaryEmbedding(config)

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

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Prompt embeddings (prefill only). The prefill inputs are full length,
        # and the embedding output is the SP shard of this rank, so take the
        # same shard of the prompt embeddings and of their mask.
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
# Causal LM: text decoder + lm_head + sampler
# =============================================================================


class OvisTextForCausalLM(nn.Module):
    """Ovis2 text decoder with the LM head and the on-device sampler."""

    def __init__(self, config: OvisTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_degree(config, self.world_size)

        self.language_model = OvisTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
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
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "OvisTextForCausalLM":
        """Build the model from the Ovis config and the text neuron config."""
        return cls(OvisTextConfig.from_configs(hf_config, neuron_config))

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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step.

        Returns the full-vocabulary logits of the sampling positions when
        on-device sampling is off. Otherwise returns the sampled tokens and the
        gathered logits (None unless logprobs are requested).
        """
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
                f"Prompt length {T} is too short or not aligned for sequence "
                f"parallelism (world_size={self.world_size}). Use a prompt "
                f"length that is larger than {self.world_size} and a multiple "
                f"of {self.world_size}."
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
        """Return one KV cache spec for each decoder layer."""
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
        """Bind the K and V caches of each decoder layer."""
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
        """Return the parameter name to checkpoint key map of the text decoder.

        Example:
            >>> m = OvisTextForCausalLM.build_text_weight_mappings(24, True)
            >>> m["lm_head.weight"]
            'llm.model.embed_tokens.weight'
        """
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
        }

        # Ovis2-1B ties the head to the embedding. The checkpoint also stores
        # llm.lm_head.weight, with the same values.
        if tie_word_embeddings:
            mappings["lm_head.weight"] = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = HF_LM_HEAD_KEY

        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"

            # Fused QKV: a list value gives the 3 slices to the fused loader.
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.qkv_proj_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"

            # The 2 layer norms live in the modules that use them.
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
        """Load the text decoder weights. The visual tokenizer tensors stay unread."""
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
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
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)

        missing = sorted(set(mappings) - set(rank_sharded))
        if missing:
            raise ValueError(
                f"The checkpoint has no tensor for {len(missing)} text "
                f"parameters, for example {missing[:3]}. Use an Ovis2 "
                f"checkpoint with a Qwen2 decoder under '{HF_TEXT_PREFIX}'."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)
