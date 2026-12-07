# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2.5-VL text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of Qwen2.5-VL: the text
decoder and the LM head. The vision encoder is not implemented.

The text decoder is a dense Qwen2 stack: GQA with a bias on Q, K and V, no
bias on O and on the MLP, no QK norm, a SiLU gated MLP, RMSNorm and M-RoPE.
A text token gets the same position on the three M-RoPE sections (time,
height and width), so for text input M-RoPE is equal to 1D RoPE with
``rope_theta``, and this module computes 1D RoPE.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Qwen2.5-VL-specific.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import Qwen2_5_VLTextConfig


# ---------------------------------------------------------------------------
# Section 1: TP layout and the fused QKV bias loader
# ---------------------------------------------------------------------------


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
        >>> tp_head_layout(16, 2, 4)
        (4, 1, 2)
        >>> tp_head_layout(16, 2, 1)
        (16, 2, 1)
    """
    if num_attention_heads % tp_size != 0:
        raise ValueError(
            f"Attention head count {num_attention_heads} does not divide by the "
            f"TP degree {tp_size}. Use a TP degree that divides "
            f"{num_attention_heads}."
        )
    if tp_size >= num_key_value_heads:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(
                f"TP degree {tp_size} is not a multiple of the KV head count "
                f"{num_key_value_heads}. Use a TP degree that the KV heads divide, "
                "or one that divides the KV heads."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"KV head count {num_key_value_heads} does not divide by the TP "
            f"degree {tp_size}. Use a TP degree that divides {num_key_value_heads}."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def text_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Return a loader that fuses the Q, K and V biases for one TP rank.

    The fused bias must use the same head sharding as the fused QKV weight of
    ``fused_qkv_weight_loader``, which includes the KV head replication: the
    KV shard index is ``rank // num_kv_replicas``. The mappings must give the
    slices in the order ``[q_bias, k_bias, v_bias]``.

    Args:
        q_size: Q bias elements for each rank.
        kv_size: K (and V) bias elements for each rank.
        num_shards: TP degree.
        num_kv_replicas: Ranks that share one KV head.

    Returns:
        A SafetensorsWeightLoader that gives a ``[q_size + 2 * kv_size]`` tensor.

    Example:
        >>> loader = text_qkv_bias_loader(512, 128, num_shards=4, num_kv_replicas=2)
    """

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"text_qkv_bias_loader got {len(slices)} slices. Map exactly 3 "
                "checkpoint keys in the order q_proj.bias, k_proj.bias, v_proj.bias."
            )
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        bq = slices[0][local_rank * q_size : (local_rank + 1) * q_size]
        bk = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        bv = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([bq, bk, bv], dim=0)

    return SafetensorsWeightLoader(transform=transform)


# ---------------------------------------------------------------------------
# Section 2: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class Qwen2_5_VLTextRMSNorm(nn.Module):
    """RMSNorm of the Qwen2 text decoder.

    HuggingFace casts the normalized value to the input dtype before the
    multiply by the weight.
    """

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


class Qwen2_5_VLTextRotaryEmbedding(nn.Module):
    """1D RoPE, equal to the Qwen2.5-VL M-RoPE for text positions.

    The forward returns ``(cos, sin)``, each ``[T, head_dim]`` in the HF
    ``cat(freqs, freqs)`` layout.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Qwen2_5_VLTextConfig):
        super().__init__()
        dim = config.head_dim
        # Create the buffer on the CPU. The runner builds the model under
        # torch.device("meta"), and load_weights does not fill a buffer.
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        positions: torch.Tensor,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``cos`` and ``sin`` from ``[T]`` position IDs."""
        freqs = positions.reshape(-1, 1).float() * self.inv_freq.float()[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------
# GQA with a bias on Q, K and V. No QK norm. Prefill uses the fused QKV + RoPE
# kernel and flash attention (or segmented attention for a chunked prefill).
# Decode uses the fused attention block kernel with bias_qkv.


class Qwen2_5_VLTextAttention(nn.Module):
    """Multi-head attention with GQA and a QKV bias.

    Parallelism:
    - Q, K and V heads sharded across the TP ranks.
    - KV heads replicated when there are fewer than the TP degree.
    - Prefill: SP all-gather, compute, reduce-scatter.
    - Decode: fused kernel, then TP all-reduce.
    """

    def __init__(self, config: Qwen2_5_VLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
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

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Qwen2 has a bias on Q, K and V (not on O).
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the attention weights and the bias. <<<"""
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
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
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
        """Dispatch to the prefill path or the decode path."""
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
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
        """Prefill: QKV projection with bias and RoPE, attention, O projection."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: fused QKV projection + bias + RoPE.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: write the new K and V into the paged KV cache. A padding slot
        # (-1) goes to the null block through paged_slot_indices.
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")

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

        # Step 3: attention. With segmented prefill, a chunk attends to the
        # cached context of the earlier chunks and to itself. Without it, the
        # prompt prefills in one step (the factory rejects a chunked prefill
        # without segmented prefill), so the step is the whole context.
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

        # Step 4: output projection (no bias).
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: the fused attention block kernel with the QKV bias and RoPE.

        The kernel takes vLLM's shared KV mapping (the 2D block table and the
        ``[B, S]`` write slots) and the bound 4D cache itself, not a view of
        it, because it writes the new K and V into the cache in place
        (``update_cache=True``). ``NF.attention_decode`` builds the per-head
        mapping of the kernel when a rank holds more than one KV head. A
        padding slot (-1) becomes an out-of-range uint32 slot, which the
        kernel skips.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count {tokens} is not a multiple of the batch size {B}."
            )

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # [T, head_dim] in the cat(freqs, freqs) layout -> the kernel layout
        # [head_dim / 2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: QKV bias, no QK norm.
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after the kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class Qwen2_5_VLTextMLP(nn.Module):
    """Dense SwiGLU MLP without bias, sharded on the intermediate dimension."""

    def __init__(self, config: Qwen2_5_VLTextConfig):
        super().__init__()
        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Intermediate size {config.intermediate_size} does not divide by "
                f"the TP degree {self.world_size}. Use a TP degree that divides "
                f"{config.intermediate_size}."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        i_rank = self.intermediate_size_per_rank
        dtype = config.torch_dtype

        self.gate_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, i_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, i_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(i_rank, config.hidden_size, dtype=dtype)
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the MLP weights. <<<"""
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with the SP and TP collectives."""
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # >>> PARALLELISM: Combine the TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 5: Decoder layer and backbone
# ---------------------------------------------------------------------------


def _is_prefill(attn_metadata) -> bool:
    meta = attn_metadata["layers.0.self_attn"]
    return meta["max_query_len"] > meta["decode_token_threshold"]


class Qwen2_5_VLTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: norm, attention, residual, norm, MLP, residual."""

    def __init__(self, config: Qwen2_5_VLTextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen2_5_VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen2_5_VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen2_5_VLTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen2_5_VLTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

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
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


class Qwen2_5_VLTextModel(nn.Module):
    """Qwen2.5-VL text backbone.

    The prefill residual stream is sequence parallel: it needs
    ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: Qwen2_5_VLTextConfig):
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
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [
                Qwen2_5_VLTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen2_5_VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen2_5_VLTextRotaryEmbedding(config)

    # Adapted from Qwen3VLTextBackboneForwardMixin.forward in
    # vllm_neuron/model/qwen3_vl/model_common.py, without the vision merge.
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the prefill
        # tokens to the SP shards <<<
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

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Weight mappings
# ---------------------------------------------------------------------------


def detect_text_prefix(tensor_names: set[str]) -> str:
    """Return the text decoder prefix of a Qwen2.5-VL checkpoint.

    transformers 4.x writes ``model.*`` (and ``visual.*``). transformers 5.x
    writes ``model.language_model.*`` (and ``model.visual.*``).

    Example:
        >>> detect_text_prefix({"model.norm.weight", "visual.merger.ln_q.weight"})
        'model'
    """
    if "model.language_model.norm.weight" in tensor_names:
        return "model.language_model"
    if "model.norm.weight" in tensor_names:
        return "model"
    raise ValueError(
        "The checkpoint has no Qwen2.5-VL text norm weight. Expected the key "
        "'model.norm.weight' or 'model.language_model.norm.weight'. Make sure "
        "that the path points to a Qwen2.5-VL checkpoint."
    )


def build_text_weight_mappings(
    num_layers: int, text_prefix: str, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each text parameter name to its checkpoint key or keys.

    The vision tower tensors (``visual.*`` or ``model.visual.*``) are not
    mapped, so the load skips them.

    Example:
        >>> m = build_text_weight_mappings(1, "model", True)
        >>> m["lm_head.weight"]
        'model.embed_tokens.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for layer_id in range(num_layers):
        hf = f"{text_prefix}.layers.{layer_id}"
        ours = f"language_model.layers.{layer_id}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.qkv_proj_bias"] = [
            f"{hf}.self_attn.q_proj.bias",
            f"{hf}.self_attn.k_proj.bias",
            f"{hf}.self_attn.v_proj.bias",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{hf}.post_attention_layernorm.weight"
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
    mappings["language_model.embed_tokens.weight"] = (
        f"{text_prefix}.embed_tokens.weight"
    )
    mappings["language_model.norm.weight"] = f"{text_prefix}.norm.weight"
    # <-- MODEL-SPECIFIC: the 3B checkpoint ties the LM head to the embedding.
    mappings["lm_head.weight"] = (
        f"{text_prefix}.embed_tokens.weight"
        if tie_word_embeddings
        else "lm_head.weight"
    )
    return mappings


# ---------------------------------------------------------------------------
# Section 7: Top-level model (text decoder, LM head and sampler)
# ---------------------------------------------------------------------------


class Qwen2_5_VLTextForCausalLM(nn.Module):
    """Qwen2.5-VL text generation: the text decoder, the LM head and the sampler."""

    def __init__(self, config: Qwen2_5_VLTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = Qwen2_5_VLTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Vocabulary size {config.vocab_size} does not divide by the TP "
                f"degree {self.world_size}. Use a TP degree that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head, sharded on the vocab <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=0,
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
    ) -> "Qwen2_5_VLTextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(Qwen2_5_VLTextConfig.from_configs(hf_config, neuron_config))

    # Adapted from Qwen3VLGenerationMixin.forward in
    # vllm_neuron/model/qwen3_vl/model_common.py, without the M-RoPE positions
    # and the encoder cache inputs.
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} must be larger than and divisible by the TP "
                f"degree {self.world_size} for sequence parallelism."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head counts <<<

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
                    f"KV cache for layer {layer_name} is not initialized. Call "
                    "bind_kv_cache() with every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the TP-sharded text weights of this rank.

        Every text parameter must map to a checkpoint key. The vision tower
        tensors of the checkpoint are not mapped, so the load skips them.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        text_prefix = detect_text_prefix(set(checkpoint.get_tensor_names()))
        mappings = build_text_weight_mappings(
            len(self.language_model.layers),
            text_prefix,
            self.config.tie_word_embeddings,
        )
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
                f"The checkpoint has no tensor for {len(result.missing_keys)} text "
                f"parameters, for example {result.missing_keys[:4]}. Make sure that "
                "the checkpoint is a complete Qwen2.5-VL checkpoint."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
