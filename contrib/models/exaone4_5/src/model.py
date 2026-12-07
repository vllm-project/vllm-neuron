# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
EXAONE 4.5 text decoder (BF16)
==============================

The text decoder of ``Exaone4_5_ForConditionalGeneration``. It is the
HuggingFace Exaone4 decoder:

- GQA attention with a per-head QK RMSNorm before RoPE.
- Hybrid attention. A sliding layer uses sliding-window attention with llama3
  RoPE. A full layer uses full causal attention without position embedding
  (NoPE).
- Post-norm decoder layer. The norm is applied to the attention output and to
  the MLP output, before each residual add. The layer has no input norm.
- SwiGLU MLP without bias.
- 1-D positions.

The vision tower of the checkpoint is not implemented, and its tensors are not
loaded.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code: TP sharding and collectives.
  # <-- MODEL-SPECIFIC: ...    EXAONE 4.5 specific code.

PARALLELISM SHARDING:
  TP: Q/K/V heads, the O-proj input and the MLP intermediate dimension are
      sharded. The embedding and the LM head are sharded on the vocabulary.
  SP: Prefill keeps the hidden states sharded on the sequence between layers.
"""

from __future__ import annotations

import math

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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import Exaone4_5TextConfig

# Checkpoint prefix of the text decoder tensors.
HF_TEXT_PREFIX = "model.language_model"


# ---------------------------------------------------------------------------
# Section 1: RMSNorm
# ---------------------------------------------------------------------------


class Exaone4_5TextRMSNorm(nn.Module):
    """RMSNorm with the HF Exaone4 cast order.

    <-- MODEL-SPECIFIC: HF casts the fp32 normalized value to the input dtype
    before the multiply by the weight.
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


# ---------------------------------------------------------------------------
# Section 2: RoPE (llama3 scaling)
# ---------------------------------------------------------------------------


class Exaone4_5RotaryEmbedding(nn.Module):
    """Rotary position embedding with llama3 frequency scaling.

    <-- MODEL-SPECIFIC: Only the sliding layers apply this RoPE. The global
    layers use identity cos/sin (NoPE).
    """

    def __init__(self, config: Exaone4_5TextConfig):
        super().__init__()
        self.rope_parameters = dict(config.rope_parameters or {})
        self.rope_theta = self.rope_parameters.get("rope_theta", 10000.0)
        self.head_dim = config.head_dim
        self.rope_type = self.rope_parameters.get("rope_type", "default")
        if self.rope_type == "llama3":
            self.scaling_factor = self.rope_parameters.get("factor", 1.0)
            self.low_freq_factor = self.rope_parameters.get("low_freq_factor", 1.0)
            self.high_freq_factor = self.rope_parameters.get("high_freq_factor", 1.0)
            self.orig_max_position = self.rope_parameters.get(
                "original_max_position_embeddings", 8192
            )
        elif self.rope_type not in (None, "default"):
            raise ValueError(
                f"rope_type {self.rope_type!r} is not supported. "
                "EXAONE 4.5 supports 'llama3' and 'default' only."
            )

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        if self.rope_type == "llama3":
            inv_freq = self._apply_llama3_scaling(inv_freq)
        return inv_freq

    def _apply_llama3_scaling(self, inv_freq: torch.Tensor) -> torch.Tensor:
        low_freq_wavelen = self.orig_max_position / self.low_freq_factor
        high_freq_wavelen = self.orig_max_position / self.high_freq_factor
        wave_len = 2 * math.pi / inv_freq

        if self.low_freq_factor != self.high_freq_factor:
            smooth = (self.orig_max_position / wave_len - self.low_freq_factor) / (
                self.high_freq_factor - self.low_freq_factor
            )
        else:
            smooth = torch.zeros_like(wave_len)

        return torch.where(
            wave_len < high_freq_wavelen,
            inv_freq,
            torch.where(
                wave_len > low_freq_wavelen,
                inv_freq / self.scaling_factor,
                (1 - smooth) * inv_freq / self.scaling_factor + smooth * inv_freq,
            ),
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin for the positions.

        Returns:
            cos, sin: both of shape ``[T, head_dim // 2]``.
        """
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        positions_expanded = position_ids.reshape(1, -1).float()  # [1, T]
        freqs = (inv_freq[:, None].float() @ positions_expanded).transpose(0, 1)
        return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------


class Exaone4_5TextAttention(nn.Module):
    """GQA attention with per-head QK RMSNorm and hybrid sliding/global layers.

    Parallelism:
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: SP all-gather, compute, reduce-scatter
    - Decode: fused megakernel with TP all-reduce
    """

    def __init__(self, config: Exaone4_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # <-- MODEL-SPECIFIC: sliding layers use SWA and RoPE. Global layers use
        # full attention and NoPE.
        self.sliding_window = (
            config.sliding_window if config.is_sliding_layer(layer_idx) else None
        )
        self.use_rope = config.uses_rope(layer_idx)

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"The TP size ({self.world_size}) is not a multiple of "
                    f"num_key_value_heads ({self.num_key_value_heads}). Use a TP "
                    "size that divides the KV heads or is a multiple of them."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.num_key_value_heads}) is not "
                    f"divisible by the TP size ({self.world_size}). Use a TP "
                    "size that divides the KV heads or is a multiple of them."
                )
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
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        # Per-head QK RMSNorm before RoPE
        self.q_layernorm = Exaone4_5TextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_layernorm = Exaone4_5TextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Weight loaders handle TP sharding. No bias. <<<"""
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

    def _layer_cos_sin(
        self, position_embeddings: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """<-- MODEL-SPECIFIC: Return identity cos/sin on a NoPE layer."""
        cos, sin = position_embeddings
        if self.use_rope:
            return cos, sin
        return torch.ones_like(cos), torch.zeros_like(sin)

    # ── Forward dispatch ─────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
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
        """Prefill: QKV proj, QK norm, RoPE, attention, O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection, QK RMSNorm and RoPE
        cos, sin = self._layer_cos_sin(position_embeddings)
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

        # Step 2: Update the KV cache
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

        # Step 3: Attention. A segmented prefill reads the prior K/V from the
        # paged cache. A full prefill uses flash attention on the current tokens.
        # <-- MODEL-SPECIFIC: sliding_window is None on a global layer.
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
                sliding_window=self.sliding_window,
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
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        # Step 4: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout (fp32) <<<
        # <-- MODEL-SPECIFIC: a bf16 ring reduce-scatter rounds the partial sum
        # at each hop, so the error grows with the TP degree. Reduce in fp32
        # and round one time, as the unsharded reference does.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output.float(), dim=0).to(
                self.dtype
            )

        return attn_output.contiguous()

    # ── Decode path ──────────────────────────────────────────────────────

    def _decode_cos_sin(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        B: int,
        S_decode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape ``[T, head_dim // 2]`` cos/sin into the ``[half_d, B, S]``
        kernel layout."""
        cos, sin = self._layer_cos_sin(position_embeddings)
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
        return cos_kernel, sin_kernel

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused megakernel with QK norm, RoPE and sliding window."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        cos_kernel, sin_kernel = self._decode_cos_sin(position_embeddings, B, S_decode)

        # <-- MODEL-SPECIFIC: sliding-window decode positions. The runner trims
        # block_table to the window blocks of a sliding layer, and it gives
        # swa_kv_pos_offset = start_block * block_size for each sequence. Move
        # pos_ids into the trimmed frame. Clamp a pad row to 0, because a
        # negative position marks the full window as valid.
        pos_ids = positions.view(1, B * S_decode)
        start_pos = None
        if self.sliding_window is not None:
            swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")
            if swa_kv_pos_offset is not None:
                pos_ids = pos_ids - swa_kv_pos_offset.view(B, 1).expand(
                    B, S_decode
                ).reshape(1, B * S_decode)
                pos_ids = torch.clamp(pos_ids, min=0)
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)

        pos_ids_kernel = pos_ids.view(B, S_decode).to(torch.float32)
        swa_start_pos_ids_kernel = (
            start_pos.view(B, S_decode).to(torch.float32)
            if start_pos is not None
            else None
        )

        # Pass the 4D cache [num_blocks, nkh, block_size, d_head] and a per-head
        # 3D block table [B, nkh, num_blocks]. The kernel folds the cache into a
        # [num_blocks * nkh] pool, and the per-head table indexes that pool.
        active_blocks_table = build_per_head_block_table(block_table, nkh)

        # The kernel writes the new K/V directly into the cache. The slots use
        # the numbering of the per-head table, base_block * nkh + h.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        W_q_norm = self.q_layernorm.weight.view(self.head_dim, 1)
        W_k_norm = self.k_layernorm.weight.view(self.head_dim, 1)

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            # The decoder layer has no input norm, so the kernel S0 norm is OFF.
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=W_q_norm,
            rmsnorm_QK_pre_rope_W_K=W_k_norm,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=swa_start_pos_ids_kernel,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------

# The prefill MLP kernel gives one PSUM bank to each 512-column intermediate
# tile, and the core has 8 banks. See ``_can_use_kernel`` in
# ``vllm_neuron/functional/mlp.py``.
_MLP_MAX_CHUNK = 8 * 512


def mlp_chunk_layout(intermediate_size_per_rank: int) -> tuple[int, int]:
    """Return the chunk count and the chunk size of the MLP intermediate shard.

    The function uses the smallest chunk count that divides the shard into
    equal chunks of a maximum of ``_MLP_MAX_CHUNK`` columns.

    Example:
        >>> mlp_chunk_layout(6848)
        (2, 3424)
    """
    n = math.ceil(intermediate_size_per_rank / _MLP_MAX_CHUNK)
    while intermediate_size_per_rank % n != 0:
        n += 1
    return n, intermediate_size_per_rank // n


class Exaone4_5TextMLP(nn.Module):
    """Dense SwiGLU MLP without bias: ``down(silu(gate(x)) * up(x))``.

    Parallelism:
    - gate/up/down projections sharded on the intermediate dimension
    - Prefill: SP all-gather, compute, reduce-scatter
    - Decode: compute, all-reduce

    <-- MODEL-SPECIFIC: intermediate chunks. The prefill MLP kernel keeps the
    intermediate tiles of one call in the PSUM banks, so ``NF.mlp`` accepts a
    maximum of ``_MLP_MAX_CHUNK`` intermediate columns in prefill. At TP 8 the
    rank has 3424 columns, which is one chunk. At TP 4 it has 6848 columns,
    which the kernel rejects in one call. The module keeps the shard as equal
    chunks. Each chunk is one ``NF.mlp`` call, and the module adds the partial
    outputs in fp32. Decode uses the same chunks.
    """

    def __init__(self, config: Exaone4_5TextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.num_chunks, self.chunk_size = mlp_chunk_layout(
            self.intermediate_size_per_rank
        )

        # Chunk i holds the intermediate columns [i * c, (i + 1) * c) of the shard.
        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                config.hidden_size,
                self.chunk_size,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                config.hidden_size,
                self.chunk_size,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                self.chunk_size,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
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
        n, c, h = self.num_chunks, self.chunk_size, self.hidden_size

        def gate_up_chunks(slices, rank):
            # [H, n * c] -> [n, H, c]
            return gate_up_loader.load(slices, rank).view(h, n, c).permute(1, 0, 2)

        def down_chunks(slices, rank):
            # [n * c, H] -> [n, c, H]
            return down_loader.load(slices, rank).view(n, c, h)

        set_weight_loader(
            self.gate_proj_weight, SafetensorsWeightLoader(transform=gate_up_chunks)
        )
        set_weight_loader(
            self.up_proj_weight, SafetensorsWeightLoader(transform=gate_up_chunks)
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_chunks)
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with SP/TP collectives."""
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: one kernel call for each intermediate chunk.
        # Add the partial outputs in fp32, then round one time.
        output = None
        for i in range(self.num_chunks):
            partial = NF.mlp(
                hidden_states,
                self.gate_proj_weight[i],
                self.up_proj_weight[i],
                self.down_proj_weight[i],
            )
            output = partial.float() if output is None else output + partial.float()

        # >>> PARALLELISM: Combine TP shards <<<
        # <-- MODEL-SPECIFIC: the prefill reduce-scatter adds the fp32 partial
        # sums and rounds one time (see Exaone4_5TextAttention.forward_prefill).
        # Decode keeps the bf16 all-reduce.
        if is_prefill:
            if self.world_size > 1:
                output = self.tp_group.reduce_scatter(output, dim=0)
            output = output.to(hidden_states.dtype)
        else:
            output = output.to(hidden_states.dtype)
            if self.world_size > 1:
                self.tp_group.all_reduce(output)

        return output


# ---------------------------------------------------------------------------
# Section 5: Decoder Layer
# ---------------------------------------------------------------------------
# <-- MODEL-SPECIFIC: post-norm residual architecture:
#   h = h + post_attention_layernorm(attn(h))
#   h = h + post_feedforward_layernorm(mlp(h))


class Exaone4_5TextDecoderLayer(nn.Module):
    """One post-norm decoder layer of the EXAONE 4.5 text model."""

    def __init__(self, config: Exaone4_5TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Exaone4_5TextAttention(config, layer_idx=layer_idx)
        self.mlp = Exaone4_5TextMLP(config)
        self.post_attention_layernorm = Exaone4_5TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_feedforward_layernorm = Exaone4_5TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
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
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Text Backbone
# ---------------------------------------------------------------------------


class Exaone4_5TextModel(nn.Module):
    """EXAONE 4.5 text backbone: embedding, decoder layers and final norm."""

    def __init__(self, config: Exaone4_5TextConfig):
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
        self.layers = nn.ModuleList(
            [
                Exaone4_5TextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Exaone4_5TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Exaone4_5RotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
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
        """Run the text backbone.

        Args:
            input_ids: Token IDs.
            positions: 1-D position IDs. They give the RoPE positions and the
                attention mask positions.
            attn_metadata: Attention metadata dict.
            rank: TP rank tensor.
        """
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

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# ---------------------------------------------------------------------------
# Section 7: Text generation model
# ---------------------------------------------------------------------------


def build_text_weight_mappings(
    num_layers: int, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each model parameter name to its checkpoint key or keys.

    The checkpoint also holds the vision tower (``model.visual.*``) and the
    multi-token-prediction head (``mtp.*``). This model does not use them, so
    no parameter maps to them.

    Example:
        >>> m = build_text_weight_mappings(1, False)
        >>> m["language_model.layers.0.self_attn.o_proj_weight"]
        'model.language_model.layers.0.self_attn.o_proj.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for layer_id in range(num_layers):
        hf_prefix = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
        our_prefix = f"language_model.layers.{layer_id}"

        # Attention: the separate Q, K and V go into one fused QKV weight.
        mappings[f"{our_prefix}.self_attn.qkv_proj_weight"] = [
            f"{hf_prefix}.self_attn.q_proj.weight",
            f"{hf_prefix}.self_attn.k_proj.weight",
            f"{hf_prefix}.self_attn.v_proj.weight",
        ]
        mappings[f"{our_prefix}.self_attn.o_proj_weight"] = (
            f"{hf_prefix}.self_attn.o_proj.weight"
        )
        mappings[f"{our_prefix}.self_attn.q_layernorm.weight"] = (
            f"{hf_prefix}.self_attn.q_norm.weight"
        )
        mappings[f"{our_prefix}.self_attn.k_layernorm.weight"] = (
            f"{hf_prefix}.self_attn.k_norm.weight"
        )

        # <-- MODEL-SPECIFIC: the norms of the post-norm decoder layer.
        mappings[f"{our_prefix}.post_attention_layernorm.weight"] = (
            f"{hf_prefix}.post_attention_layernorm.weight"
        )
        mappings[f"{our_prefix}.post_feedforward_layernorm.weight"] = (
            f"{hf_prefix}.post_feedforward_layernorm.weight"
        )

        for proj in ("gate", "up", "down"):
            mappings[f"{our_prefix}.mlp.{proj}_proj_weight"] = (
                f"{hf_prefix}.mlp.{proj}_proj.weight"
            )

    mappings["language_model.embed_tokens.weight"] = (
        f"{HF_TEXT_PREFIX}.embed_tokens.weight"
    )
    mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
    if tie_word_embeddings:
        mappings["lm_head.weight"] = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
    else:
        mappings["lm_head.weight"] = "lm_head.weight"
    return mappings


class Exaone4_5TextForCausalLM(nn.Module):
    """EXAONE 4.5 text generation: the text decoder, the LM head and the sampler."""

    def __init__(self, config: Exaone4_5TextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = Exaone4_5TextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"size ({self.world_size}). Use a TP size that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head, sharded on the vocabulary <<<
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
    ) -> "Exaone4_5TextForCausalLM":
        """Build the model from the checkpoint config and a NeuronConfig."""
        return cls(Exaone4_5TextConfig.from_configs(hf_config, neuron_config))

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

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} must be larger than and divisible by the TP "
                f"size {self.world_size} for sequence parallelism."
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
                    # <-- MODEL-SPECIFIC: None on a full-attention layer.
                    sliding_window_size=layer.self_attn.sliding_window,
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
                    "Call bind_kv_cache() with every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the TP-sharded text weights of this rank.

        >>> PARALLELISM: the weight loaders shard the tensors for TP <<<

        Every parameter must map to a checkpoint tensor. The vision tower and
        the multi-token-prediction tensors of the checkpoint are not mapped, so
        the load skips them.
        """
        mappings = build_text_weight_mappings(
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
                f"The checkpoint has no tensor for {len(result.missing_keys)} text "
                f"parameters, for example {result.missing_keys[:4]}. Use a complete "
                "EXAONE 4.5 checkpoint."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
