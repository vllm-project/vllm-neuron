# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kanana-1.5-V text decoder (BF16)
================================

The Llama text decoder and the ``lm_head`` of a Kanana-1.5-V checkpoint, for
text generation. The Qwen2-VL vision encoder and the C-Abstractor projector
are not implemented, and the model takes text input only.

Text decoder (Llama):
- GQA without bias (32 Q heads and 8 KV heads of dimension 128 for
  kanana-1.5-v-3b-instruct). The Q projection is 4096 wide and the hidden
  size is 2048.
- 1-D RoPE (rotate_half layout), unscaled, theta 8e6.
- SwiGLU MLP without bias, RMSNorm.
- ``lm_head`` with its own weight (not tied to the token embedding).
- A vocabulary of 128,259 tokens. That is not a multiple of the TP size, so
  the token embedding and the ``lm_head`` pad the shard of the last rank, and
  the forward masks the pad logits.

The structure of the attention, the decode mask and the parallel layout follow
``vllm_neuron/model/llama3/model.py`` at vLLM Neuron 0.32.0.1.3.0, reduced to
what this checkpoint needs: BF16 weights and KV cache, tensor parallelism with
sequence parallelism in prefill, and no attention, MLP, embedding or LM head
data parallelism, no decode context parallelism, no LoRA and no speculative
decoding. The factory rejects the configurations that this code does not
implement.

Row-parallel precision: the O projection and the MLP kernels round each rank
partial sum to BF16. The attention and the MLP then cast the partial sum to
FP32 and reduce it in FP32. The decoder layer adds the residual in FP32 and
rounds one time.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Kanana-1.5-V-specific code.
"""

from __future__ import annotations

import math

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
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import KananaVTextConfig

# HF checkpoint prefix of the text decoder. The vision encoder
# (``vision_model.*``) and the projector (``abstractor.*``) are not loaded.
HF_TEXT_PREFIX = "language_model.model"
# HF checkpoint name of the untied ``lm_head``.
HF_LM_HEAD = "language_model.lm_head.weight"


def check_tp_degree(config: KananaVTextConfig, tp_size: int) -> None:
    """Reject a TP degree that the text decoder cannot shard.

    The query heads and the intermediate size must divide by the TP degree.
    The KV heads must divide by the TP degree, or the TP degree must be a
    multiple of the KV heads (each KV head is then replicated). The
    vocabulary does not need to divide: the embedding and the ``lm_head`` pad
    it to a multiple of the TP degree.

    Raises:
        ValueError: If ``tp_size`` does not shard the decoder.

    Example:
        >>> check_tp_degree(KananaVTextConfig(), 4)
        >>> check_tp_degree(KananaVTextConfig(), 3)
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
    if config.intermediate_size % tp_size != 0:
        raise ValueError(
            f"intermediate_size {config.intermediate_size} is not divisible by "
            f"the TP size {tp_size}. Select a TP size that divides the "
            "intermediate size."
        )


def padded_vocab_size(vocab_size: int, tp_size: int) -> int:
    """Return the vocabulary padded to a multiple of the TP size.

    Example:
        >>> padded_vocab_size(128259, 4)
        128260
    """
    return math.ceil(vocab_size / tp_size) * tp_size


def _is_prefill(attn_metadata) -> bool:
    first = attn_metadata["layers.0.self_attn"]
    return first["max_query_len"] > first["decode_token_threshold"]


# ---------------------------------------------------------------------------
# Section 1: RMSNorm, RoPE and MLP
# ---------------------------------------------------------------------------


class KananaVRMSNorm(nn.Module):
    """Llama RMSNorm.

    <-- MODEL-SPECIFIC: the normalization runs in FP32, then the result is cast
    to the input dtype before the gamma multiply, as in the HF ``LlamaRMSNorm``.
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


class KananaVRotaryEmbedding(nn.Module):
    """Unscaled 1-D RoPE.

    Returns cos and sin with shape ``[T, head_dim / 2]``. The prefill
    attention doubles them to ``[T, head_dim]`` (rotate_half layout), and the
    decode kernel takes the half.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: KananaVTextConfig):
        super().__init__()
        dim = config.head_dim
        base = config.rope_theta
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.reshape(-1).float()[:, None] * self.inv_freq[None, :].float()
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class KananaVMLP(nn.Module):
    """Llama SwiGLU MLP without bias.

    Parallelism:
    - gate/up/down projections sharded on the intermediate dim across TP
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: compute -> all-reduce
    - The reduce runs in FP32, and the output is FP32
    """

    def __init__(self, config: KananaVTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, self.hidden_size, dtype=dtype)
        )

        # >>> PARALLELISM: TP sharding of the MLP weights <<<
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

        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32. A BF16 reduce
        # adds one rounding that the HF model does not have.
        output = output.float()

        # >>> PARALLELISM: Combine the TP shards <<<
        if is_prefill:
            if self.world_size > 1:
                output = self.tp_group.reduce_scatter(output, dim=0)
        elif self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# ---------------------------------------------------------------------------
# Section 2: Attention
# ---------------------------------------------------------------------------


class KananaVAttention(nn.Module):
    """Llama GQA attention without bias.

    Parallelism:
    - Q/K/V heads sharded across the TP ranks
    - KV heads replicated when the TP size is larger than the KV head count
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: ``NF.attention_decode``, then TP all-reduce
    """

    def __init__(self, config: KananaVTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: the loaders shard the checkpoint tensors <<<
        # <-- MODEL-SPECIFIC: separate Q, K and V weights without bias.
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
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
        decode_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch to the prefill path or the decode path."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, position_embeddings, attn_metadata, decode_mask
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
        """Prefill: QKV proj with RoPE -> KV write -> attention -> O proj."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # The qkv kernel applies RoPE. It takes cos and sin as [1, T, head_dim].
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
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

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
        nkh = self.num_key_value_heads_per_rank
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)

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
        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32
        attn_output = attn_output.float()

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        decode_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode: QKV, RoPE, attention, KV write and O proj in one call.

        ``NF.attention_decode`` writes the new K/V into the paged cache
        (``update_cache=True``). It takes vLLM's shared block table and write
        slots, and converts them to the per-head form of the kernel when a
        rank has more than one KV head. ``decode_mask`` is the mask of
        ``KananaVTextModel.build_decode_mask`` for this step.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # [T, Dh/2] -> [Dh/2, B, S] for the kernel
        cos, sin = position_embeddings
        cos_kernel = (
            cos.view(B, S_decode, -1).permute(2, 0, 1).contiguous().to(self.dtype)
        )
        sin_kernel = (
            sin.view(B, S_decode, -1).permute(2, 0, 1).contiguous().to(self.dtype)
        )

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: no QKV bias, no QK norm
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=decode_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32
        output = output.float()

        # >>> PARALLELISM: TP all-reduce after the fused kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 3: Decoder layer and backbone
# ---------------------------------------------------------------------------


class KananaVDecoderLayer(nn.Module):
    """Pre-norm Llama decoder layer."""

    def __init__(self, config: KananaVTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = KananaVRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = KananaVRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = KananaVAttention(config, layer_idx)
        self.mlp = KananaVMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        is_prefill: bool,
        decode_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: the attention and the MLP give FP32 outputs. Add
        # the residual in FP32 and round one time.
        dtype = hidden_states.dtype
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
            decode_mask,
        )
        hidden_states = (residual.float() + hidden_states).to(dtype)
        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return (residual.float() + hidden_states).to(dtype)


class KananaVTextModel(nn.Module):
    """Llama text backbone: embedding, decoder layers and final norm."""

    def __init__(self, config: KananaVTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding. It sets its own loader, which
        # pads the shard of the last rank with zero rows. <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [KananaVDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = KananaVRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = KananaVRotaryEmbedding(config)

    def build_decode_mask(
        self, positions: torch.Tensor, attn_metadata: object
    ) -> torch.Tensor:
        """Build the decode attention mask of one step, once for all layers.

        Every layer has the same block table, block size and KV layout, so
        one mask serves all of them. The mask uses the per-head KV layout of
        the decode kernel at more than one KV head per rank.
        """
        meta = attn_metadata["layers.0.self_attn"]
        block_size = meta["block_size"]
        batch = meta["block_table_tensor"].shape[0]
        s_decode = positions.reshape(-1).shape[0] // batch
        attn = self.layers[0].self_attn
        return NF.gen_attention_decode_mask(
            pos_ids=positions.reshape(1, batch * s_decode).to(torch.float32),
            bs=batch,
            q_head=attn.num_attention_heads_per_rank,
            s_active=s_decode,
            s_prior=meta["max_blocks_per_seq"] * block_size,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(attn.v_cache),
        )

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
        decode_mask = (
            None if is_prefill else self.build_decode_mask(positions, attn_metadata)
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
                decode_mask,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 4: Top-level model
# ---------------------------------------------------------------------------


class KananaVTextForCausalLM(nn.Module):
    """Kanana-1.5-V BF16 text decoder with its LM head and sampler."""

    def __init__(self, config: KananaVTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_degree(config, self.world_size)

        self.language_model = KananaVTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head over the padded vocabulary <<<
        # <-- MODEL-SPECIFIC: 128,259 is not a multiple of the TP size. The
        # last rank holds fewer real rows, and its loader fills the rest with
        # zeros. The forward masks the logits of the pad columns.
        self.vocab_size = config.vocab_size
        self.padded_vocab_size = padded_vocab_size(config.vocab_size, self.world_size)
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
                is_storage_transposed=False,
                pad_shard=True,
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
    ) -> "KananaVTextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(KananaVTextConfig.from_configs(hf_config, neuron_config))

    def _mask_pad_logits(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Set the logits of the pad vocabulary columns of a shard to the dtype minimum.

        ``logits`` is the ``[N, padded_vocab_size / TP]`` shard of this rank.
        The sampler then never picks a pad column.
        """
        if self.padded_vocab_size == self.vocab_size:
            return logits
        per_rank = logits.shape[-1]
        col = torch.arange(per_rank, device=logits.device, dtype=torch.int64)
        if rank is None:
            col = col + self.rank * per_rank
        else:
            col = col + rank.to(torch.int64).reshape(-1)[0] * per_rank
        return torch.where(
            col < self.vocab_size,
            logits,
            torch.full_like(logits, torch.finfo(logits.dtype).min),
        )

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
                "Kanana-1.5-V does not support speculative decoding. Remove the "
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

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: the logits have the padded vocabulary ───
        if self.on_device_sampling_config is None:
            return logits[:, : self.vocab_size]

        # ── On-device sampling: the logits are vocabulary-sharded ──────────
        logits = self._mask_pad_logits(logits, rank)

        # >>> PARALLELISM: gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
            gathered_logits = gathered_logits[:, : self.vocab_size]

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
    def build_weight_mappings(
        num_layers: int, tie_word_embeddings: bool = False
    ) -> dict[str, str | list[str]]:
        """Map the parameter names of this model to the checkpoint keys.

        The vision encoder and projector keys of the checkpoint are not
        mapped, so the load skips them. The ``lm_head`` loads its own tensor,
        or the token embedding when the checkpoint ties the two.

        Example:
            >>> m = KananaVTextForCausalLM.build_weight_mappings(32)
            >>> m["lm_head.weight"]
            'language_model.lm_head.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            ours = f"language_model.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
        mappings["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        # <-- MODEL-SPECIFIC: kanana-1.5-v-3b-instruct has tie_word_embeddings=False.
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if tie_word_embeddings
            else HF_LM_HEAD
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and LM head weights of this TP rank.

        Every parameter must have its checkpoint tensor (``strict=True``). A
        tensor stored in another dtype is cast to BF16.
        """
        mappings = self.build_weight_mappings(
            self.config.num_hidden_layers, self.config.tie_word_embeddings
        )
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
    "KananaVTextForCausalLM",
    "check_tp_degree",
    "padded_vocab_size",
]
