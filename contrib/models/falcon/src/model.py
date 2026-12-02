# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Falcon BF16 Implementation
==========================

Falcon "new decoder architecture" (Falcon-40B) for the Neuron backend. The
structure follows the Llama 3 model of vLLM Neuron
(``vllm_neuron/model/llama3/model.py``).

Differences from Llama:
  - Parallel attention and MLP. Each layer has two LayerNorms (ln_attn and
    ln_mlp) with bias. The layer gives x + attn(ln_attn(x)) + mlp(ln_mlp(x)).
  - Grouped QKV checkpoint layout. The fused query_key_value rows hold, for each
    KV group, (heads_per_group) Q heads, then one K head, then one V head.
  - Non-gated MLP: dense_4h_to_h(gelu(dense_h_to_4h(x))) with the exact GELU.
  - Final LayerNorm with bias. No linear layer has a bias.
  - HF ties lm_head.weight to transformer.word_embeddings.weight.

Parallelism: tensor parallelism (TP), with sequence parallelism (SP) in
prefill.

Annotations:
  # >>> PARALLELISM: ... <<<   Parallelism code that does not depend on Falcon.
  # <-- MODEL-SPECIFIC: ...    Falcon-specific code.
"""

import logging
import os

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType
from torch import nn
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
    set_weight_loader,
    sharding_weight_loader,
)

from .config import FalconConfig

logger = logging.getLogger(__name__)

# The checkpoint files that load_weights reads. resolve_checkpoint_dir
# downloads only these files of a pinned Hub revision.
CHECKPOINT_FILE_PATTERNS = ["*.safetensors", "model.safetensors.index.json"]


# =============================================================================
# Section 1: LayerNorm
# <-- MODEL-SPECIFIC: Falcon uses full LayerNorm with bias (not RMSNorm)
# =============================================================================


class FalconLayerNorm(nn.Module):
    """LayerNorm with weight and bias.

    This stays a torch op, as the LayerNorm with bias of the Qwen3-VL vision
    encoder does (``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py``).
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            hidden_states, self.weight.shape, self.weight, self.bias, self.eps
        )


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: NeoX rotate_half RoPE over the full head dimension
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE. q: [Nh, T, Dh], k: [Nkv, T, Dh], cos/sin: [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class FalconRotaryEmbedding(nn.Module):
    """Default RoPE (no scaling) with base rope_theta."""

    def __init__(self, config: FalconConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, both with the shape [T, head_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(
            0, 1
        )  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Grouped QKV weight loader
# <-- MODEL-SPECIFIC: Falcon new-architecture QKV row layout
# =============================================================================


def falcon_grouped_qkv_rows(
    rank: int,
    num_shards: int,
    num_attention_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> list[tuple[int, int]]:
    """Return the checkpoint row ranges of the Q, K and V heads of one TP rank.

    The fused query_key_value weight has num_kv_heads groups. Each group holds
    (num_attention_heads // num_kv_heads) Q heads, one K head and one V head,
    each with head_dim rows. The result lists the Q heads of the rank, then its
    K heads, then its V heads. When num_shards > num_kv_heads, each KV head is
    replicated on (num_shards // num_kv_heads) consecutive ranks.
    """
    q_per_group = num_attention_heads // num_kv_heads
    group_rows = (q_per_group + 2) * head_dim
    q_per_rank = num_attention_heads // num_shards
    if num_shards >= num_kv_heads:
        kv_heads = [rank // (num_shards // num_kv_heads)]
    else:
        kv_per_rank = num_kv_heads // num_shards
        kv_heads = list(range(rank * kv_per_rank, (rank + 1) * kv_per_rank))

    rows = []
    for head in range(rank * q_per_rank, (rank + 1) * q_per_rank):
        group, slot = divmod(head, q_per_group)
        start = group * group_rows + slot * head_dim
        rows.append((start, start + head_dim))
    for slot in (q_per_group, q_per_group + 1):  # K slot, then V slot
        for group in kv_heads:
            start = group * group_rows + slot * head_dim
            rows.append((start, start + head_dim))
    return rows


def falcon_qkv_weight_loader(
    num_shards: int,
    num_attention_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> SafetensorsWeightLoader:
    """Load the grouped query_key_value weight as a [H, (q + 2 * kv) * Dh] shard."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "falcon_qkv_weight_loader takes one tensor"
        rows = falcon_grouped_qkv_rows(
            rank % num_shards, num_shards, num_attention_heads, num_kv_heads, head_dim
        )
        parts = [slices[0][start:end, :] for start, end in rows]
        return torch.cat(parts, dim=0).transpose(0, 1).contiguous()

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 4: Attention
# =============================================================================


class FalconAttention(nn.Module):
    """Grouped-query attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q heads are sharded across TP ranks. KV heads are replicated when the
      TP degree is larger than the KV head count.
    - The caller gives the full sequence in prefill, and does the TP reduction
      of the output (sum with the MLP output first).
    - Decode: fused attention block kernel. The caller does the all-reduce.
    """

    def __init__(self, config: FalconConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_kv_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP degree ({self.world_size}). Use a TP degree that divides it."
            )
        if (
            self.world_size % self.num_key_value_heads != 0
            and self.num_key_value_heads % self.world_size != 0
        ):
            raise ValueError(
                f"num_kv_heads ({self.num_key_value_heads}) and the TP degree "
                f"({self.world_size}) do not divide. Use a TP degree that is a "
                "multiple or a divisor of num_kv_heads."
            )

        # >>> PARALLELISM: Head sharding calculation <<<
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

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        set_weight_loader(
            self.qkv_proj_weight,
            falcon_qkv_weight_loader(
                num_shards=self.world_size,
                num_attention_heads=self.num_attention_heads,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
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

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Prefill attention on the full sequence. Return the per-rank partial [T, H].

        Pipeline: QKV projection -> RoPE -> KV cache write -> flash attention
        (or segmented attention) -> output projection.
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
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

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # A padding slot is PAD_SLOT_ID (-1). paged_slot_indices sends it to
        # the null block, so the write does not touch the cache of a sequence.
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
            )  # [Nh, Dh, T]
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dh, T]
                k.transpose(1, 2),  # [Nh, Dh, T]
                v,  # [Nh, T, Dh]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        return attn_output.squeeze(0)  # [T, H] partial sum of this rank

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode attention with the fused kernel. Return the per-rank partial [T, H]."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # Kernel RoPE layout: [T, Hd] -> [Hd/2, B, S]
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

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=max_blocks_per_seq * block_size,
            start_pos=None,
            block_len=block_size,
        )

        # In-kernel KV cache update (update_cache=True), as in the Llama 3
        # decode path. The uint32 cast turns a padding slot (-1) into
        # 0xFFFFFFFF, which is out of range: the kernel skips that write, and
        # the CPU path of NF.attention_decode sends it to the last cache slot.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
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
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        return output.reshape(tokens, hidden)


# =============================================================================
# Section 5: MLP (non-gated, exact GELU)
# =============================================================================


class FalconMLP(nn.Module):
    """dense_4h_to_h(gelu(dense_h_to_4h(x))) with TP intermediate sharding.

    The nkilib MLP kernel runs this with skip_gate=True. The kernel needs a
    gate tensor, so the up weight goes into both arguments. The kernel does
    not read the gate tensor when skip_gate is True. The caller does the TP
    reduction.
    """

    def __init__(self, config: FalconConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"ffn_hidden_size ({config.intermediate_size}) is not divisible by "
                f"the TP degree ({self.world_size}). Use a TP degree that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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
        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return NF.mlp(
            hidden_states,
            self.up_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU,
        )


# =============================================================================
# Section 6: Decoder Layer (parallel attention + MLP)
# =============================================================================


class FalconDecoderLayer(nn.Module):
    """out = x + attn(ln_attn(x)) + mlp(ln_mlp(x)).

    >>> PARALLELISM: TP + SP <<<
    - Prefill: x arrives in SP layout. One all-gather gives the full sequence
      to both branches. The attention and MLP partial sums are added first,
      and one reduce-scatter returns the SP layout.
    - Decode: one all-reduce of the summed attention and MLP partials.
    """

    def __init__(self, config: FalconConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.ln_attn = FalconLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.ln_mlp = FalconLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.self_attn = FalconAttention(config, layer_idx=layer_idx)
        self.mlp = FalconMLP(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        if is_prefill:
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            attn_output = self.self_attn.forward_prefill(
                self.ln_attn(hidden_states), position_embeddings, attn_metadata
            )
        else:
            attn_output = self.self_attn.forward_decode(
                self.ln_attn(hidden_states),
                positions,
                position_embeddings,
                attn_metadata,
            )
        mlp_output = self.mlp(self.ln_mlp(hidden_states))

        # <-- MODEL-SPECIFIC: HF adds the attention output to the MLP output,
        # then adds the residual.
        output = mlp_output + attn_output
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return residual + output


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class FalconModel(nn.Module):
    """Falcon transformer backbone with SP in prefill."""

    def __init__(self, config: FalconConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                FalconDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = FalconLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.rotary_emb = FalconRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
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

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters tokens for SP <<<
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
                is_prefill=is_prefill,
            )

        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class FalconForCausalLM(nn.Module):
    """Falcon model with a column-parallel LM head and on-device sampling."""

    def __init__(self, config: FalconConfig):
        super().__init__()
        self.config = config
        self.model = FalconModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"degree ({self.world_size}). Use a TP degree that divides it."
            )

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
            raise ValueError("inputs_embeds is not supported. Pass input_ids.")

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) and "
                f"divisible by it for SP. Use prefill buckets that are multiples of "
                f"{self.world_size}."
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
        config = FalconConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str]:
        """Return the model parameter name -> HF checkpoint key map."""
        mappings = {
            "model.embed_tokens.weight": "transformer.word_embeddings.weight",
            "model.norm.weight": "transformer.ln_f.weight",
            "model.norm.bias": "transformer.ln_f.bias",
        }
        for layer_id in range(len(self.model.layers)):
            dst = f"model.layers.{layer_id}"
            src = f"transformer.h.{layer_id}"
            mappings[f"{dst}.self_attn.qkv_proj_weight"] = (
                f"{src}.self_attention.query_key_value.weight"
            )
            mappings[f"{dst}.self_attn.o_proj_weight"] = (
                f"{src}.self_attention.dense.weight"
            )
            for norm in ("ln_attn", "ln_mlp"):
                for kind in ("weight", "bias"):
                    mappings[f"{dst}.{norm}.{kind}"] = f"{src}.{norm}.{kind}"
            mappings[f"{dst}.mlp.up_proj_weight"] = f"{src}.mlp.dense_h_to_4h.weight"
            mappings[f"{dst}.mlp.down_proj_weight"] = f"{src}.mlp.dense_4h_to_h.weight"
        # <-- MODEL-SPECIFIC: HF ties lm_head to the word embeddings when
        # tie_word_embeddings is True. HF then does not read lm_head.weight.
        mappings["lm_head.weight"] = (
            "transformer.word_embeddings.weight"
            if self.config.tie_word_embeddings
            else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint_path = resolve_checkpoint_dir(checkpoint_path, cache_dir)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)


def resolve_checkpoint_dir(
    checkpoint_path: str, cache_dir: str | None, vllm_config=None
) -> str:
    """Return the checkpoint to load: a local directory, or the Hub id unchanged.

    ``SafetensorsCheckpoint`` reads a Hub id at its default branch. With
    ``--revision`` (``LLM(revision=...)``), vLLM reads the config and the
    tokenizer at that revision. This function downloads the weight files of the
    same revision (``CHECKPOINT_FILE_PATTERNS``) and returns their snapshot
    directory, so the weights match the config. A local directory, a Hub id
    without a revision and ``--load-format dummy`` keep the given path.

    Args:
        checkpoint_path: The model path or Hub id that vLLM gives
            ``load_weights``.
        cache_dir: The download directory (``--download-dir``), or None for the
            HF cache.
        vllm_config: The vLLM config. None reads the current one.

    Returns:
        The path for ``SafetensorsCheckpoint``.
    """
    if os.path.isdir(checkpoint_path):
        return checkpoint_path
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    revision = getattr(model_config, "revision", None)
    load_format = getattr(getattr(vllm_config, "load_config", None), "load_format", "")
    if not revision or load_format == "dummy":
        return checkpoint_path

    from huggingface_hub import snapshot_download

    logger.info("Resolving %s at revision %s", checkpoint_path, revision)
    return snapshot_download(
        checkpoint_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=CHECKPOINT_FILE_PATTERNS,
    )
