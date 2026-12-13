# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi-4-reasoning-vision text decoder (Phi4ForCausalLMV)
======================================================

Phi-3 dense decoder with GQA, a fused QKV projection, a fused gate/up
projection, SwiGLU, RMSNorm and 1D RoPE. It has no QK norm and no bias. The LM
head is not tied to the embedding.

The checkpoint also holds a SigLIP2 vision tower and a projector
(``model.vision_tower.*``, ``model.mm_projector.*``). This module builds the
text decoder only, and the loader reads only the text keys.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Phi-4 specific code.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import Phi4SiglipTextConfig
from .weight_loaders import phi3_gate_up_weight_loader, phi3_qkv_weight_loader

# HF checkpoint prefix for the text model weights.
HF_TEXT_PREFIX = "model"


# ---------------------------------------------------------------------------
# Section 1: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class Phi4SiglipRMSNorm(nn.Module):
    """RMSNorm (Phi3RMSNorm): fp32 math, no mean subtraction, no bias."""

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


class Phi4SiglipRotaryEmbedding(nn.Module):
    """Default 1D RoPE over the full head dim (rotate_half layout).

    The forward returns ``cos`` and ``sin`` of shape ``[T, head_dim / 2]``.
    The attention doubles them for the prefill kernel and slices them for
    the decode kernel.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Phi4SiglipTextConfig):
        super().__init__()
        if config.rope_scaling:
            raise ValueError(
                f"rope_scaling {config.rope_scaling!r} is not supported. Use a "
                "checkpoint without rope_scaling."
            )
        if config.partial_rotary_factor != 1.0:
            raise ValueError(
                f"partial_rotary_factor {config.partial_rotary_factor} is not "
                "supported. Use a checkpoint with full rotary dimension."
            )
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq.to(
            positions.device
        ).unsqueeze(0)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 2: Attention
# ---------------------------------------------------------------------------


class Phi4SiglipTextAttention(nn.Module):
    """GQA attention with a fused QKV projection and no QK norm.

    Parallelism:
    - Q/K/V heads sharded across TP ranks.
    - Prefill: SP all-gather, compute, reduce-scatter.
    - Decode: fused decode kernel, then TP all-reduce.
    """

    def __init__(self, config: Phi4SiglipTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size:
            raise ValueError(
                f"num_attention_heads {self.num_attention_heads} does not divide "
                f"by the TP degree {self.world_size}. Change tensor_parallel_size."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        # <-- MODEL-SPECIFIC: 10 KV heads. A TP degree must divide them; the
        # degrees that are multiples of 10 do not divide the vocabulary.
        if self.num_key_value_heads % self.world_size:
            raise ValueError(
                f"num_key_value_heads {self.num_key_value_heads} does not "
                f"divide by the TP degree {self.world_size}. Change "
                "tensor_parallel_size."
            )
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        self.q_size = self.num_attention_heads_per_rank * self.head_dim
        self.kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]
        o_proj_in_features = self.q_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the TP loaders for the fused Phi-3 QKV and the O projection."""
        # <-- MODEL-SPECIFIC: the checkpoint fuses q|k|v on the rows.
        set_weight_loader(
            self.qkv_proj_weight,
            phi3_qkv_weight_loader(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.world_size,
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
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Select the prefill path or the decode path from the metadata."""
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
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV projection with RoPE, KV write, attention, O projection."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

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

        # Write the new K/V into the paged cache.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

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
            k.reshape(-1, self.head_dim),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v.reshape(-1, self.head_dim),
        )

        # A segmented prefill reads the prior KV from the paged cache.
        # A one-shot prefill attends over the current tokens only.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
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
        """Decode: fused decode kernel (QKV, RoPE, attention, O projection)."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        cos, sin = position_embeddings
        cos_kernel = cos.view(B, S_decode, -1).permute(2, 0, 1).contiguous()
        sin_kernel = sin.view(B, S_decode, -1).permute(2, 0, 1).contiguous()
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # Pass vLLM's shared KV mapping as is: the 2D block table and the
        # slots [B, S]. NF.attention_decode builds the per-head mapping of the
        # kernel from them, and the kernel writes the new K/V into the bound 4D
        # cache in place (update_cache=True). A padding slot (-1) becomes an
        # out-of-range uint32 slot: the NKI kernel skips it, and the torch
        # fallback of NF.attention_decode sends it to the last cache slot,
        # which no sequence reads.
        active_blocks_table = block_table
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel.to(self.dtype),
            sin=sin_kernel.to(self.dtype),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after the decode kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# ---------------------------------------------------------------------------
# Section 3: MLP
# ---------------------------------------------------------------------------


class Phi4SiglipTextMLP(nn.Module):
    """SwiGLU MLP: ``down(up(x) * silu(gate(x)))`` with TP on the intermediate dim."""

    def __init__(self, config: Phi4SiglipTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size:
            raise ValueError(
                f"intermediate_size {config.intermediate_size} does not divide by "
                f"the TP degree {self.world_size}. Change tensor_parallel_size."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )

        # <-- MODEL-SPECIFIC: gate and up come from one fused checkpoint key.
        set_weight_loader(
            self.gate_proj_weight,
            phi3_gate_up_weight_loader(
                config.intermediate_size, self.world_size, part="gate"
            ),
        )
        set_weight_loader(
            self.up_proj_weight,
            phi3_gate_up_weight_loader(
                config.intermediate_size, self.world_size, part="up"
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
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
# Section 4: Decoder layer and backbone
# ---------------------------------------------------------------------------


class Phi4SiglipDecoderLayer(nn.Module):
    """Pre-norm decoder layer. The Phi-3 residual dropouts are identity."""

    def __init__(self, config: Phi4SiglipTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Phi4SiglipRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Phi4SiglipRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Phi4SiglipTextAttention(config, layer_idx)
        self.mlp = Phi4SiglipTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_prefill = (
            attn_metadata[layer_name]["max_query_len"]
            > attn_metadata[layer_name]["decode_token_threshold"]
        )

        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return residual + hidden_states


class Phi4SiglipTextModel(nn.Module):
    """Vocab-sharded embedding, decoder layers and the final RMSNorm."""

    def __init__(self, config: Phi4SiglipTextConfig):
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
            [Phi4SiglipDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Phi4SiglipRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Phi4SiglipRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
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
# Section 5: Top-level model
# ---------------------------------------------------------------------------


class Phi4ForCausalLMV(nn.Module):
    """Phi-4-reasoning-vision text decoder with the LM head and the sampler."""

    def __init__(self, config: Phi4SiglipTextConfig):
        super().__init__()
        self.config = config
        self.language_model = Phi4SiglipTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and nc.max_logprobs != 0

        if config.vocab_size % self.world_size:
            raise ValueError(
                f"vocab_size {config.vocab_size} does not divide by the TP degree "
                f"{self.world_size}. Change tensor_parallel_size."
            )
        # >>> PARALLELISM: Column-parallel LM head on the vocab dim <<<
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
        self.sampler = None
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
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not valid for sequence parallelism. Use a "
                f"length that is larger than and divides by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        # >>> PARALLELISM: Gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
    ) -> "Phi4ForCausalLMV":
        return cls(Phi4SiglipTextConfig.from_configs(hf_config, neuron_config))

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: The KV spec uses the per-rank head counts <<<

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.language_model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Check the KV spec."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    @staticmethod
    def build_weight_mappings(
        num_layers: int, tie_word_embeddings: bool = False
    ) -> dict[str, str]:
        """Map each parameter name to its checkpoint key."""
        p = HF_TEXT_PREFIX
        mappings: dict[str, str] = {}
        for i in range(num_layers):
            ours = f"language_model.layers.{i}"
            ck = f"{p}.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = (
                f"{ck}.self_attn.qkv_proj.weight"
            )
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{ck}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.mlp.gate_proj_weight"] = f"{ck}.mlp.gate_up_proj.weight"
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{ck}.mlp.gate_up_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{ck}.mlp.down_proj.weight"
            mappings[f"{ours}.input_layernorm.weight"] = f"{ck}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{ck}.post_attention_layernorm.weight"
            )
        mappings["language_model.embed_tokens.weight"] = f"{p}.embed_tokens.weight"
        mappings["language_model.norm.weight"] = f"{p}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{p}.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder weights for this TP rank.

        The vision tower and projector keys of the checkpoint are not read.
        """
        mappings = self.build_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        missing = [name for name, _ in self.named_parameters() if name not in mappings]
        if missing:
            raise RuntimeError(
                f"Parameters have no checkpoint mapping: {missing[:8]}. Update "
                "build_weight_mappings."
            )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
