# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Cosmos3 text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of Cosmos3: the text decoder
and the LM head. The vision tower and the generation tower of the checkpoint
are not implemented, so the model serves text prompts only.

The text decoder is the Qwen3-VL text decoder, a dense stack: GQA without
bias, a per-head RMSNorm on Q and K before RoPE, a SiLU gated MLP, RMSNorm and
interleaved M-RoPE. A text token gets the same position on the three M-RoPE
axes, so for text input M-RoPE is equal to 1D RoPE with ``rope_theta``, and
this module computes 1D RoPE.

The attention, the MLP and the decoder layer are adapted from
``vllm_neuron/model/qwen3_vl/model_bf16.py``, and the backbone and the
top-level forward from ``vllm_neuron/model/qwen3_vl/model_common.py``, both at
vLLM Neuron 0.32.0.1.3.0. The differences are the checkpoint layout (see
``weights.py``), the 1D RoPE, and the absence of the vision inputs.

Compute paths (the shared kernels of ``vllm_neuron.functional``):

- Prefill: ``NF.qkv_proj`` (fused QKV projection with the QK RMSNorm and RoPE),
  ``NF.flash_attention`` (or ``NF.segmented_attention`` for a segmented
  prefill), ``NF.o_proj`` and ``NF.mlp``.
- Decode: ``NF.attention_decode`` (QKV projection, QK RMSNorm, RoPE,
  attention over the paged KV cache, the cache write and the O projection in
  one kernel) and ``NF.mlp``.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Cosmos3-specific.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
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
    sharding_weight_loader_with_padding,
)

from .config import Cosmos3TextConfig
from .weights import (
    build_text_weight_mappings,
    check_unexpected_keys,
    resolve_text_checkpoint_dir,
)


# ---------------------------------------------------------------------------
# Section 1: TP layout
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
        >>> tp_head_layout(32, 8, 8)
        (4, 1, 1)
        >>> tp_head_layout(32, 8, 16)
        (2, 1, 2)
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
                f"{num_key_value_heads}. Use a TP degree that divides "
                f"{num_key_value_heads} or is a multiple of it."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"KV head count {num_key_value_heads} does not divide by the TP "
            f"degree {tp_size}. Use a TP degree that divides {num_key_value_heads}."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def _is_prefill(attn_metadata) -> bool:
    first_layer_name = "layers.0.self_attn"
    max_query_len = attn_metadata[first_layer_name]["max_query_len"]
    decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
    return max_query_len > decode_token_threshold


# ---------------------------------------------------------------------------
# Section 2: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class Cosmos3TextRMSNorm(nn.Module):
    """RMSNorm of the Qwen3-VL text decoder.

    HF ``Qwen3VLTextRMSNorm`` normalizes in FP32, casts the result to the input
    dtype, then multiplies by the weight.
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


class Cosmos3TextRotaryEmbedding(nn.Module):
    """1D RoPE, equal to the Cosmos3 M-RoPE for text positions.

    The forward returns ``(cos, sin)``, each ``[T, head_dim / 2]``, the layout
    of the Qwen3-VL rotary module. The attention doubles them to the HF
    ``cat(freqs, freqs)`` layout where a kernel needs it.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Cosmos3TextConfig):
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
        """Compute ``cos`` and ``sin`` from ``[T]`` position IDs in FP32."""
        freqs = positions.reshape(-1, 1).float() * self.inv_freq.float()[None, :]
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------
# GQA with a per-head RMSNorm on Q and K before RoPE. 32 Q heads and 8 KV
# heads. No attention bias, no sinks, no sliding window. Prefill uses the fused
# QKV + QK-norm + RoPE kernel and flash attention (or segmented attention for a
# segmented prefill). Decode uses the fused decode kernel.


class Cosmos3TextAttention(nn.Module):
    """Multi-head attention with GQA and a per-head QK RMSNorm.

    Adapted from ``Qwen3VLTextAttention`` in
    ``vllm_neuron/model/qwen3_vl/model_bf16.py``.

    Parallelism:
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: SP all-gather → compute → reduce-scatter
    - Decode: fused kernel with TP all-reduce
    """

    def __init__(self, config: Cosmos3TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding calculation <<<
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
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        # Per-head QK RMSNorm before RoPE. The kernels read the weights.
        self.q_layernorm = Cosmos3TextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_layernorm = Cosmos3TextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach weight loaders for checkpoint → parameter transformation.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        No bias. is_storage_transposed=True for HF checkpoint format.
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
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Forward dispatch ─────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill or the decode path from the metadata."""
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

    # ── Prefill path ─────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj → QK norm → RoPE → flash attention → O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused QKV projection + QK RMSNorm + RoPE
        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.unsqueeze(0),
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

        # Step 2: Update the KV cache. paged_slot_indices sends a padding slot
        # (-1) to the null block, so a padding token cannot overwrite a block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim)
        v_flat = v.reshape(-1, self.head_dim)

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

        # Step 3: Attention. A segmented prefill (kv_segment_size set) reads
        # the earlier segments of the prompt from the paged cache. A one-step
        # prefill attends over the current tokens only; the factory rejects a
        # chunked prefill without segmented prefill.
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

        # Step 4: Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ──────────────────────────────────────────────────────

    def _decode_cos_sin(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        B: int,
        S_decode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape ``[T, head_dim / 2]`` cos/sin into the kernel's ``[half_d, B, S]``."""
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        return cos_kernel, sin_kernel

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: the fused decode kernel with the QK RMSNorm and RoPE."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        X = hidden_states.to(self.dtype).view(B, S_decode, hidden)
        cos_kernel, sin_kernel = self._decode_cos_sin(position_embeddings, B, S_decode)
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # Pass vLLM's shared KV mapping as is: the 2D block table and the slots
        # [B, S]. attention_decode builds the kernel's per-head mapping from
        # them. Pass the bound 4D cache itself and not a view of it, because the
        # kernel writes the new K/V into it in place (update_cache=True).
        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            # The input RMSNorm runs in the decoder layer, not in the kernel.
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_layernorm.weight.view(self.head_dim, 1),
            rmsnorm_QK_pre_rope_W_K=self.k_layernorm.weight.view(self.head_dim, 1),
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

        # >>> PARALLELISM: TP all-reduce after the decode kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class Cosmos3TextMLP(nn.Module):
    """Dense SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with TP sharding.

    Adapted from ``Qwen3VLTextMLP`` in ``vllm_neuron/model/qwen3_vl/model_bf16.py``.

    Parallelism:
    - gate/up/down projections sharded on intermediate dim across TP
    - Prefill: SP all-gather → compute → reduce-scatter
    - Decode: compute → all-reduce
    """

    def __init__(self, config: Cosmos3TextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size {config.intermediate_size} does not divide "
                f"by the TP degree {self.world_size}. Use a TP degree that divides it."
            )
        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        def weight(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(rows, cols, dtype=config.torch_dtype))

        self.gate_proj_weight = weight(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.up_proj_weight = weight(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.down_proj_weight = weight(
            self.intermediate_size_per_rank, config.hidden_size
        )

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
        """SwiGLU forward with the SP/TP collectives."""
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


class Cosmos3TextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm → attention → residual → RMSNorm → MLP → residual."""

    def __init__(self, config: Cosmos3TextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Cosmos3TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Cosmos3TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Cosmos3TextAttention(config, layer_idx=layer_idx)
        self.mlp = Cosmos3TextMLP(config)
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
        hidden_states = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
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


class Cosmos3TextModel(nn.Module):
    """Cosmos3 text backbone: vocab-sharded embedding, decoder layers, final norm.

    The prefill residual stream is sequence parallel: it needs
    ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: Cosmos3TextConfig):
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
                Cosmos3TextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Cosmos3TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Cosmos3TextRotaryEmbedding(config)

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
# Section 6: Top-level model (text decoder, LM head and sampler)
# ---------------------------------------------------------------------------


class Cosmos3ForCausalLM(nn.Module):
    """Cosmos3 text generation: the text decoder, the LM head and the sampler."""

    def __init__(self, config: Cosmos3TextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = Cosmos3TextModel(config)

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
    ) -> "Cosmos3ForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(Cosmos3TextConfig.from_configs(hf_config, neuron_config))

    # Adapted from Qwen3VLGenerationMixin.compiler_args_for in
    # vllm_neuron/model/qwen3_vl/model_common.py (the text graphs only).
    def compiler_args_for(self, graph_type, example_inputs, base):
        """Compile the plain decode graph at ``-O3``; keep the base args otherwise.

        The runner calls this policy only when the caller does not set an
        optimization level. ``-O3`` turns off the neuronx-cc modular flow,
        which lowers the latency of the decode graph.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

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
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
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
        """Load the TP-sharded text weights of this rank from ``transformer/``.

        Every text parameter must map to a checkpoint key. The shared loader
        skips a missing key, so without this check a wrong key name would
        leave weights uninitialized. The generation tower tensors of
        ``transformer/`` are not mapped, and any other unmapped tensor is an
        error. The vision tower (``vision_encoder/``) is not read.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
        """
        mappings = build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        text_dir = resolve_text_checkpoint_dir(checkpoint_path, cache_dir)
        checkpoint = SafetensorsCheckpoint(text_dir, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=False
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(result.missing_keys)} text "
                f"parameters, for example {result.missing_keys[:4]}. Supply the "
                "original Cosmos3 checkpoint."
            )
        check_unexpected_keys(result.unexpected_keys)
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
