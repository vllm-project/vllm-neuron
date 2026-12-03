# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Molmo2 text decoder (BF16)
==========================

The Qwen3-style text decoder and the ``lm_head`` of a Molmo2 checkpoint, for
text generation. The vision encoder and the pooling adapter are not
implemented, and the model takes text input only.

Text decoder:
- GQA without bias (32 Q heads and 8 KV heads of dimension 128 for
  Molmo2-8B), with an RMSNorm of each Q and K head before RoPE.
- 1-D RoPE (rotate_half layout), unscaled, theta 1e6.
- SwiGLU MLP without bias, pre-norm RMSNorm blocks, a final RMSNorm.
- ``lm_head`` with its own weight over 151,936 tokens.

The checkpoint layout differs from Qwen3:
- ``self_attn.att_proj`` fuses ``[Q | K | V]``, and ``mlp.ff_proj`` fuses
  ``[up | gate]``. ``weight_loaders.py`` splits and shards them for each rank.
- The token embedding is ``cat[wte.embedding, wte.new_embedding]`` (151,936 +
  128 rows). The additional rows belong to the image and video marker tokens
  of the processor, which the tokenizer also produces for their text form.
- The weights are FP32. The loader casts them to BF16.

A text prompt has no image tokens, so the HF model applies the causal mask,
which is what this model computes. The structure of the attention, the KV
cache writes and the parallel layout follow
``vllm_neuron/model/qwen3/model.py`` at vLLM Neuron 0.32.0.1.3.0, reduced to
what this checkpoint needs: BF16 weights and KV cache, tensor parallelism with
sequence parallelism in prefill, and no attention, MLP, embedding or LM head
data parallelism, no decode context parallelism, no LoRA and no speculative
decoding. The factory rejects the configurations that this code does not
implement.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Molmo2-specific code.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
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
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import Molmo2TextConfig
from .weight_loaders import (
    concat_vocab_weight_loader,
    ff_proj_half_weight_loader,
    fused_att_proj_weight_loader,
)

# HF checkpoint prefix of the text decoder. The vision encoder and the adapter
# (``model.vision_backbone.*``) are not loaded.
HF_TEXT_PREFIX = "model.transformer"
# HF checkpoint name of the untied ``lm_head``.
HF_LM_HEAD = "lm_head.weight"


def check_tp_degree(config: Molmo2TextConfig, tp_size: int) -> None:
    """Reject a TP degree that the text decoder cannot shard.

    The query heads, the intermediate size and the ``lm_head`` vocabulary must
    divide by the TP degree. The KV heads must divide by the TP degree, or the
    TP degree must be a multiple of the KV heads (each KV head is then
    replicated).

    Raises:
        ValueError: If ``tp_size`` does not shard the decoder.

    Example:
        >>> check_tp_degree(Molmo2TextConfig(), 16)
        >>> check_tp_degree(Molmo2TextConfig(), 3)
        Traceback (most recent call last):
        ...
        ValueError: num_attention_heads 32 is not divisible by the TP size 3. ...
    """
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    if heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads {heads} is not divisible by the TP size "
            f"{tp_size}. Select a TP size that divides the number of attention "
            "heads."
        )
    if tp_size >= kv_heads:
        if tp_size % kv_heads != 0:
            raise ValueError(
                f"TP size {tp_size} is not a multiple of num_key_value_heads "
                f"{kv_heads}. Select a TP size that is a multiple of the KV head "
                "count."
            )
    elif kv_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads {kv_heads} is not divisible by the TP size "
            f"{tp_size}. Select a TP size that divides the KV head count."
        )
    for name in ("intermediate_size", "vocab_size"):
        value = getattr(config, name)
        if value % tp_size != 0:
            raise ValueError(
                f"{name} {value} is not divisible by the TP size {tp_size}. "
                f"Select a TP size that divides the {name.replace('_', ' ')}."
            )


def _is_prefill(attn_metadata) -> bool:
    first = attn_metadata["layers.0.self_attn"]
    return first["max_query_len"] > first["decode_token_threshold"]


# ---------------------------------------------------------------------------
# Section 1: RMSNorm, RoPE and MLP
# ---------------------------------------------------------------------------


class Molmo2RMSNorm(nn.Module):
    """Molmo2 RMSNorm.

    <-- MODEL-SPECIFIC: the normalization runs in FP32, then the result is cast
    to the input dtype before the gamma multiply, as in the HF
    ``Molmo2RMSNorm``.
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


class Molmo2RotaryEmbedding(nn.Module):
    """Unscaled 1-D RoPE over the full head dimension.

    Returns cos and sin with shape ``[T, head_dim / 2]``. The prefill
    attention doubles them to ``[T, head_dim]`` (rotate_half layout), and the
    decode kernel takes the half.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Molmo2TextConfig):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        # The runner builds the model on the meta device. No checkpoint tensor
        # fills this buffer, so it is created on the CPU.
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.reshape(-1).float()[:, None] * self.inv_freq[None, :].float()
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class Molmo2MLP(nn.Module):
    """SwiGLU MLP ``ff_out(silu(gate) * up)`` without bias.

    Parallelism:
    - gate/up/down projections sharded on the intermediate dim across TP
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: compute -> all-reduce
    """

    def __init__(self, config: Molmo2TextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        rows = self.intermediate_size_per_rank

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, rows, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, rows, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(rows, self.hidden_size, dtype=dtype)
        )

        # <-- MODEL-SPECIFIC: ff_proj stores [up | gate] in one tensor.
        set_weight_loader(
            self.up_proj_weight,
            ff_proj_half_weight_loader(config.intermediate_size, rows, half=0),
        )
        set_weight_loader(
            self.gate_proj_weight,
            ff_proj_half_weight_loader(config.intermediate_size, rows, half=1),
        )
        # >>> PARALLELISM: TP sharding of the down projection <<<
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=rows,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with SP/TP collectives."""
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
# Section 2: Attention
# ---------------------------------------------------------------------------


class Molmo2Attention(nn.Module):
    """GQA attention without bias, with an RMSNorm of each Q and K head before RoPE.

    Parallelism:
    - Q/K/V heads sharded across the TP ranks
    - KV heads replicated when the TP size is larger than the KV head count
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: ``NF.attention_decode``, then TP all-reduce
    """

    def __init__(self, config: Molmo2TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.layer_norm_eps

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

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: per-head QK RMSNorm (qk_norm_type "qwen3").
        self.q_norm = Molmo2RMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)
        self.k_norm = Molmo2RMSNorm(self.head_dim, self.rms_norm_eps, self.dtype)

        # KV caches bound externally via bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

        # <-- MODEL-SPECIFIC: att_proj stores [Q | K | V] in one tensor.
        set_weight_loader(
            self.qkv_proj_weight,
            fused_att_proj_weight_loader(
                num_q_heads=self.num_attention_heads,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                q_heads_per_rank=self.num_attention_heads_per_rank,
                kv_heads_per_rank=self.num_key_value_heads_per_rank,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        # >>> PARALLELISM: Row-parallel O projection <<<
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Dispatch to the prefill path or the decode path."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Prefill: QKV proj with QK norm and RoPE -> KV write -> attention -> O proj."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape
        nq = self.num_attention_heads_per_rank
        nkv = self.num_key_value_heads_per_rank

        # The qkv kernel applies the QK norm and RoPE. It takes cos and sin as
        # [1, T, head_dim].
        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=nq,
            num_kv_heads=nkv,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, nq, self.head_dim).transpose(0, 1)
        k = k.view(tokens, nkv, self.head_dim).transpose(0, 1)
        v = v.view(tokens, nkv, self.head_dim).transpose(0, 1)

        # KV cache write. paged_slot_indices sends the padding slots (-1) to
        # the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        head_indices_for_put = torch.arange(
            nkv, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkv)
        position_indices_for_put = position_indices.repeat(nkv)

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        # Segmented prefill reads the earlier KV from the paged cache. A prefill
        # without segments attends over the current tokens only, so the factory
        # rejects a chunked prefill without segments.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: QKV, QK norm, RoPE, attention, KV write and O proj in one call.

        ``NF.attention_decode`` builds the causal mask of the cached tokens
        from ``pos_ids`` and writes the new K/V into the paged cache
        (``update_cache=True``). It takes the per-head block table and write
        slots of ``vllm_neuron.model.kv_cache``.
        """
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.to(self.dtype).view(B, S_decode, hidden)
        # [T, Dh/2] -> [Dh/2, B, S] for the kernel
        cos, sin = position_embeddings
        cos_kernel = cos.view(B, S_decode, -1).permute(2, 0, 1).contiguous()
        sin_kernel = sin.view(B, S_decode, -1).permute(2, 0, 1).contiguous()

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            # <-- MODEL-SPECIFIC: per-head QK RMSNorm before RoPE.
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel.to(self.dtype),
            sin=sin_kernel.to(self.dtype),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=build_per_head_block_table(block_table, nkh),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(B, S_decode).to(torch.float32),
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=build_per_head_slot_mapping(
                slot_mapping, block_size, nkh, B
            ),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after the fused kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 3: Decoder layer and backbone
# ---------------------------------------------------------------------------


class Molmo2DecoderLayer(nn.Module):
    """Pre-norm decoder layer: attn_norm, attention, ff_norm and MLP."""

    def __init__(self, config: Molmo2TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        eps, dtype = config.layer_norm_eps, config.torch_dtype
        self.attn_norm = Molmo2RMSNorm(config.hidden_size, eps, dtype)
        self.ff_norm = Molmo2RMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = Molmo2Attention(config, layer_idx)
        self.mlp = Molmo2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.attn_norm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.ff_norm(hidden_states), is_prefill=is_prefill)
        return residual + hidden_states


class Molmo2TextModel(nn.Module):
    """Molmo2 text backbone: embedding, decoder layers and ``ln_f``."""

    def __init__(self, config: Molmo2TextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        # <-- MODEL-SPECIFIC: the table is cat[embedding, new_embedding].
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.embedding_rows,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            concat_vocab_weight_loader(
                [config.vocab_size, config.embedding_rows - config.vocab_size],
                self.embed_tokens.vocab_size_per_rank,
            ),
        )
        self.layers = nn.ModuleList(
            [Molmo2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Molmo2RMSNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Molmo2RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # The attention all-gathers the SP shards, so RoPE covers all tokens.
        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 4: Top-level model
# ---------------------------------------------------------------------------


class Molmo2TextForCausalLM(nn.Module):
    """Molmo2 BF16 text decoder with its LM head and sampler."""

    def __init__(self, config: Molmo2TextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_degree(config, self.world_size)

        self.language_model = Molmo2TextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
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
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Molmo2TextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(Molmo2TextConfig.from_configs(hf_config, neuron_config))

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
        """Run one prefill or decode step of the text decoder."""
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Molmo2 does not support speculative decoding. Remove the "
                "speculative config."
            )
        positions = positions.to(torch.int32)

        T = input_ids.shape[0]
        # >>> PARALLELISM: sequence parallelism splits the prefill tokens evenly <<<
        if _is_prefill(attn_metadata) and (
            (T <= self.world_size) or (T % self.world_size != 0)
        ):
            raise ValueError(
                f"Prompt length {T} is not valid for SP with TP size "
                f"{self.world_size}. Use a prefill bucket that is larger than and "
                "divisible by the TP size."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── KV cache ───────────────────────────────────────────────────────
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. Allocate "
                    "the KV cache before binding."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != 4 or v_cache.dim() != 4:
                raise NotImplementedError(
                    f"{layer_name}: this model needs the 4D BF16 paged KV cache "
                    "[num_blocks, kv_heads, block_size, head_dim]. A packed FP8 "
                    "K cache is not supported. Unset fp8_packed_kv."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ── Weight loading ─────────────────────────────────────────────────

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map the parameter names of this model to the checkpoint keys.

        The vision encoder and adapter keys of the checkpoint are not mapped,
        so the load skips them.

        Example:
            >>> m = Molmo2TextForCausalLM.build_weight_mappings(36)
            >>> m["language_model.embed_tokens.weight"]
            ['model.transformer.wte.embedding', 'model.transformer.wte.new_embedding']
        """
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.blocks.{i}"
            ours = f"language_model.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = (
                f"{hf}.self_attn.att_proj.weight"
            )
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.attn_out.weight"
            )
            mappings[f"{ours}.self_attn.q_norm.weight"] = (
                f"{hf}.self_attn.q_norm.weight"
            )
            mappings[f"{ours}.self_attn.k_norm.weight"] = (
                f"{hf}.self_attn.k_norm.weight"
            )
            mappings[f"{ours}.attn_norm.weight"] = f"{hf}.attn_norm.weight"
            mappings[f"{ours}.ff_norm.weight"] = f"{hf}.ff_norm.weight"
            # <-- MODEL-SPECIFIC: up and gate are the two halves of ff_proj.
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.ff_proj.weight"
            mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.ff_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.ff_out.weight"
        mappings["language_model.embed_tokens.weight"] = [
            f"{HF_TEXT_PREFIX}.wte.embedding",
            f"{HF_TEXT_PREFIX}.wte.new_embedding",
        ]
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.ln_f.weight"
        mappings["lm_head.weight"] = HF_LM_HEAD
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and LM head weights of this TP rank.

        Every parameter must have its checkpoint tensor (``strict=True``). The
        checkpoint stores FP32 tensors, and each one is cast to BF16.
        """
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state_dict = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in state_dict.items():
            if tensor.dtype != target_dtype:
                state_dict[name] = tensor.to(target_dtype)
        self.load_state_dict(state_dict, strict=False, assign=True)


__all__ = [
    "HF_LM_HEAD",
    "HF_TEXT_PREFIX",
    "Molmo2TextForCausalLM",
    "check_tp_degree",
]
