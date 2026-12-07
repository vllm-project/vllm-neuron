# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Nemotron-NAS (DeciLM) BF16 Implementation
=========================================

Implementation of the Nemotron-NAS architecture (``DeciLMForCausalLM``) for the
Neuron native backend, for checkpoints such as
``nvidia/Llama-3_3-Nemotron-Super-49B-v1``. Adapted from the BF16 Llama model in
``vllm_neuron/model/llama3/model.py`` (dense, not MoE).

Nemotron-NAS is a Llama-3 derivative. A neural architecture search made each
decoder layer different:

- Some layers have no attention block (``attention.no_op``). These layers have
  no ``input_layernorm``, no ``self_attn`` and no KV cache.
- Each attention layer has its own GQA group size (``n_heads_in_group``).
- Each layer has its own MLP intermediate size (``ffn_mult``).

All other parts are the same as Llama-3: RMSNorm, Llama-3 scaled RoPE, a SiLU
gated MLP, no bias, and an untied LM head.

Supported parallelism: TP and SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code, the same as in the Llama model.
  # <-- MODEL-SPECIFIC: ...    Nemotron-NAS-specific code.

PARALLELISM SHARDING:
  Attention heads are sharded. Each rank holds one KV head of each attention
  layer, so the TP degree is a multiple of the KV head count, and a KV head is
  replicated when the TP degree is larger. Each MLP intermediate dimension is
  sharded.

KERNELS (main compute path):
  Prefill attention:  NF.qkv_proj -> NF.flash_attention or
                      NF.segmented_attention -> NF.o_proj
  Decode attention:   NF.attention_decode (fused QKV, RoPE, cache update,
                      attention and output projection)
  Prefill/decode MLP: NF.mlp
"""

import logging
import math

import torch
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
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import NemotronNasConfig

logger = logging.getLogger(__name__)


def attention_layer_name(layer_idx: int) -> str:
    """Return the KV cache and metadata name of one attention layer."""
    return f"layers.{layer_idx}.self_attn"


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: DeciLMRMSNorm. The FP32 variance, then a cast to the
# input dtype, then the multiplication by the weight.
# =============================================================================


class NemotronNasRMSNorm(nn.Module):
    """RMS Normalization with the same operation order as ``DeciLMRMSNorm``."""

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


# =============================================================================
# Section 2: Rotary Position Embedding (Llama3 RoPE)
# <-- MODEL-SPECIFIC: Llama-3 frequency scaling, the same as llama3/model.py
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: rotate_half style RoPE."""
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
    """Apply rotary position embeddings to the query and key tensors.

    Args:
        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        cos: [T, Dh], sin: [T, Dh]

    Returns:
        The rotated (q, k) tensors.
    """
    cos = cos.unsqueeze(0)  # [1, T, Dh]
    sin = sin.unsqueeze(0)  # [1, T, Dh]
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class NemotronNasRotaryEmbedding(nn.Module):
    """Rotary Position Embedding with Llama-3 scaling.

    <-- MODEL-SPECIFIC: The checkpoint uses ``rope_type == "llama3"``.
    """

    def __init__(self, config: NemotronNasConfig):
        super().__init__()
        self.rope_parameters = config.rope_parameters
        self.rope_theta = self.rope_parameters["rope_theta"]
        self.head_dim = config.head_dim

        rope_type = self.rope_parameters.get("rope_type")
        if rope_type == "llama3":
            self.scaling_factor = self.rope_parameters.get("factor", 1.0)
            self.low_freq_factor = self.rope_parameters.get("low_freq_factor", 1.0)
            self.high_freq_factor = self.rope_parameters.get("high_freq_factor", 1.0)
            self.orig_max_position = self.rope_parameters.get(
                "original_max_position_embeddings", 8192
            )
        elif rope_type not in (None, "default"):
            raise NotImplementedError(
                f"rope_type '{rope_type}' is not supported. Use 'llama3' or 'default'."
            )

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        if self.rope_parameters.get("rope_type") == "llama3":
            inv_freq = self._apply_llama3_scaling(inv_freq)
        return inv_freq

    def _apply_llama3_scaling(self, inv_freq: torch.Tensor) -> torch.Tensor:
        """<-- MODEL-SPECIFIC: Llama-3 piecewise frequency scaling."""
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
        """Compute the cos/sin embeddings for the given positions.

        Returns:
            cos, sin: both of shape [T, head_dim]
        """
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (per-layer GQA group size, no bias, no sliding window)
# =============================================================================


class NemotronNasAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - The Q/K/V heads are sharded across the TP ranks.
    - The KV heads are replicated when the KV head count is less than the TP
      degree (GQA).
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused attention kernel, then a TP all-reduce

    <-- MODEL-SPECIFIC:
    - The KV head count comes from the ``n_heads_in_group`` of this layer.
    - No attention bias, no sinks and no sliding window.
    """

    def __init__(self, config: NemotronNasConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = attention_layer_name(layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        # <-- MODEL-SPECIFIC: Per-layer KV head count
        self.num_key_value_heads = config.num_key_value_heads_per_layer[layer_idx]
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not "
                f"divisible by the TP degree ({self.world_size}). Use a TP "
                "degree that divides the attention head count."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        # <-- MODEL-SPECIFIC: One KV head per rank. The prefill cache write and
        # the decode kernel call (``update_cache=True`` with the [B, S] slot
        # mapping) use the layout of a cache with one KV head per rank.
        if self.world_size < self.num_key_value_heads:
            raise ValueError(
                f"Layer {layer_idx} has {self.num_key_value_heads} KV heads, more "
                f"than the TP degree ({self.world_size}). Nemotron-NAS on Neuron "
                f"keeps one KV head on each rank. Use a TP degree that is a "
                f"multiple of {self.num_key_value_heads}."
            )
        if self.world_size % self.num_key_value_heads != 0:
            raise ValueError(
                f"The TP degree ({self.world_size}) is not a multiple of the "
                f"KV head count ({self.num_key_value_heads}) of layer "
                f"{layer_idx}. Use a TP degree that the KV head count divides."
            )
        self.num_key_value_heads_per_rank = 1
        self.num_kv_replicas = self.world_size // self.num_key_value_heads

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

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # bind_kv_cache() sets the KV caches.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the weight loaders that shard the checkpoint tensors.

        <-- MODEL-SPECIFIC: The checkpoint has separate Q, K, V weights and no bias.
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

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Select the prefill path or the decode path from the metadata.

        >>> PARALLELISM: Dispatch logic <<<
        - Prefill: all-gather for SP before attention, reduce-scatter after
        - Decode: the fused kernel works on all tokens, then a TP all-reduce
        """
        max_query_len = attn_metadata[self.layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[self.layer_name][
            "decode_token_threshold"
        ]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
            )
        else:
            # >>> PARALLELISM: All-gather from SP before attention <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

            return self.forward_prefill(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
            )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: full-sequence attention.

        Pipeline:
        1. QKV projection (NF.qkv_proj)     >>> PARALLELISM: TP sharded heads <<<
        2. RoPE
        3. KV cache update                  >>> PARALLELISM: per-rank cache <<<
        4. NF.flash_attention, or NF.segmented_attention for a prior context
        5. Output projection (NF.o_proj)    >>> PARALLELISM: reduce-scatter <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection -------------------------------------------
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

        # -- Step 2: Apply RoPE -----------------------------------------------
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # -- Step 3: Update KV Cache -----------------------------------------
        layer_meta = attn_metadata[self.layer_name]
        slot_mapping = layer_meta["slot_mapping"]
        block_size = layer_meta["block_size"]
        block_table = layer_meta["block_table_tensor"]
        cached_seq_len = layer_meta.get("cached_seq_len")
        kv_segment_size = layer_meta.get("kv_segment_size")

        # A padding token has the slot PAD_SLOT_ID (-1). paged_slot_indices
        # sends it, and any slot past the cache, to the null block, so the
        # write cannot reach the KV of a live sequence or leave the cache.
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

        # -- Step 4: Attention ------------------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend over the KV cache segments.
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
            # Full prefill: causal flash attention.
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            q_flash = q.transpose(1, 2)  # [Nh, Dh, T]
            k_flash = k.transpose(1, 2)  # [Nh, Dh, T]
            v_flash = v  # [Nh, T, Dh]

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        # -- Step 5: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)  # [1, T, H]
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused attention kernel for token generation.

        >>> PARALLELISM: Each rank computes its heads. Then a TP all-reduce. <<<

        The kernel writes the new K/V tokens into the cache in place
        (``update_cache=True``), the same as the llama3 dense decode path.
        """
        layer_meta = attn_metadata[self.layer_name]
        slot_mapping = layer_meta["slot_mapping"]
        block_size = layer_meta["block_size"]
        max_blocks_per_seq = layer_meta["max_blocks_per_seq"]
        block_table = layer_meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size

        X = hidden_states.view(B, S_decode, hidden)

        # Change RoPE to the kernel format: [T, Hd] -> [Hd/2, B, S]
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

        # <-- MODEL-SPECIFIC: Standard causal mask, no sliding window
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

        # >>> PARALLELISM: TP all-reduce after the kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (per-layer intermediate size, SiLU gated MLP)
# =============================================================================


class NemotronNasMLP(nn.Module):
    """Dense SiLU gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC:
    - The intermediate size comes from the ``ffn_mult`` of this layer.
    - down(silu(gate(x)) * up(x)), no bias.
    """

    def __init__(self, config: NemotronNasConfig, layer_idx: int):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        # <-- MODEL-SPECIFIC: Per-layer intermediate size
        self.intermediate_size = config.intermediate_size_per_layer[layer_idx]
        if self.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The intermediate size ({self.intermediate_size}) of layer "
                f"{layer_idx} is not divisible by the TP degree "
                f"({self.world_size}). Use a TP degree that divides it."
            )
        # >>> PARALLELISM: The intermediate dimension is sharded across TP <<<
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size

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
        """
        >>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode <<<
        """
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
                # <-- MODEL-SPECIFIC: Reduce the partial sums in FP32. A BF16
                # reduce-scatter rounds the running sum again at each reduction
                # step; the FP32 sum is rounded to BF16 once.
                output = self.tp_group.reduce_scatter(
                    output.to(torch.float32), dim=0
                ).to(hidden_states.dtype)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: The attention sub-block is optional.
# =============================================================================


class NemotronNasDecoderLayer(nn.Module):
    """One heterogeneous decoder layer.

    Architecture (MODEL-SPECIFIC, the same as ``DeciLMDecoderLayer``):
        if attention is not no_op:
            x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))

    A no-op attention layer has no ``input_layernorm`` and no ``self_attn``.
    The checkpoint has no tensors for them.
    """

    def __init__(self, config: NemotronNasConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.has_attention = not config.attention_no_op[layer_idx]
        if self.has_attention:
            self.input_layernorm = NemotronNasRMSNorm(
                config.hidden_size, config.rms_norm_eps, config.torch_dtype
            )
            self.self_attn = NemotronNasAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = NemotronNasRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.mlp = NemotronNasMLP(config, layer_idx=layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        # -- Self Attention (only when the layer has it) ----------------------
        if self.has_attention:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
            hidden_states = residual + hidden_states

        # -- MLP Feed-Forward -------------------------------------------------
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP chunking / gathering) +
#        MODEL-SPECIFIC (embedding, heterogeneous layer stack, final norm)
# =============================================================================


def _is_prefill(attn_metadata: dict, layer_name: str) -> bool:
    """Return True when the metadata of ``layer_name`` describes a prefill step."""
    max_query_len = attn_metadata[layer_name]["max_query_len"]
    decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
    return max_query_len > decode_token_threshold


class NemotronNasModel(nn.Module):
    """Nemotron-NAS transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - After the embedding: each TP rank gets T/world_size tokens.
    - After all layers: all-gather to make the full sequence again.
    During decode:
    - No SP. All ranks process all tokens.

    <-- MODEL-SPECIFIC: The runner gives attention metadata only for the layers
    that have a KV cache. The phase comes from the first attention layer.
    """

    def __init__(self, config: NemotronNasConfig):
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
                NemotronNasDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.first_attention_layer_name = attention_layer_name(
            config.attention_layer_indices[0]
        )

        self.norm = NemotronNasRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = NemotronNasRotaryEmbedding(config)

        # Weight loader: shard the embedding on the vocab dimension.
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
        is_prefill = _is_prefill(attn_metadata, self.first_attention_layer_name)

        # >>> PARALLELISM: VocabDimShardedEmbedding does the SP scatter <<<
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

        # >>> PARALLELISM: SP - all-gather to make the full sequence again <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head and weight mappings
# =============================================================================


def build_weight_mappings(config: NemotronNasConfig) -> dict[str, str | list[str]]:
    """Return the parameter-name to checkpoint-key mappings of Nemotron-NAS.

    The mappings contain only the tensors that exist in the checkpoint. A
    no-op attention layer has no attention or ``input_layernorm`` entry. The
    loader uses the parameter name for a parameter that is not in the mappings
    (``model.embed_tokens.weight``, ``model.norm.weight``, ``lm_head.weight``).

    Args:
        config: The parsed Nemotron-NAS config.

    Returns:
        A dict from the model parameter name to one checkpoint key, or to the
        list of Q, K and V keys for a fused QKV parameter.

    Example:
        >>> mappings = build_weight_mappings(config)  # doctest: +SKIP
        >>> mappings["model.layers.0.mlp.up_proj_weight"]  # doctest: +SKIP
        'model.layers.0.mlp.up_proj.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for layer_id in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_id}"

        if not config.attention_no_op[layer_id]:
            # <-- MODEL-SPECIFIC: Separate Q, K, V -> fused QKV
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )

        mappings[f"{prefix}.post_attention_layernorm.weight"] = (
            f"{prefix}.post_attention_layernorm.weight"
        )
        mappings[f"{prefix}.mlp.gate_proj_weight"] = f"{prefix}.mlp.gate_proj.weight"
        mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
        mappings[f"{prefix}.mlp.down_proj_weight"] = f"{prefix}.mlp.down_proj.weight"

    if config.tie_word_embeddings:
        mappings["lm_head.weight"] = "model.embed_tokens.weight"
    return mappings


class NemotronNasForCausalLM(nn.Module):
    """Nemotron-NAS model with the language modeling head.

    >>> PARALLELISM: Column-parallel linear for the LM head <<<

    <-- MODEL-SPECIFIC: The checkpoint has an untied ``lm_head.weight``.
    """

    def __init__(self, config: NemotronNasConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"degree ({self.world_size}). Use a TP degree that divides it."
            )

        self.model = NemotronNasModel(config)

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        # Gather the logits if max_logprobs != 0 or if debug logits is on.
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
            raise ValueError(
                "inputs_embeds is not supported. Give input_ids to the model."
            )

        positions = positions.to(torch.int32)

        is_prefill = _is_prefill(attn_metadata, self.model.first_attention_layer_name)

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than the TP degree "
                f"({self.world_size}) and a multiple of it for SP. Use a "
                "prefill bucket that is a multiple of the TP degree."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # -- No on-device sampling: return the logits -------------------------
        if self.on_device_sampling_config is None:
            return logits

        # -- On-device sampling -----------------------------------------------
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        # -- Speculative decoding: rejection sampling -------------------------
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            rejection_sampled_tokens = rejection_sampler(
                spec_decode_metadata, sampled_tokens
            )
            return rejection_sampled_tokens

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = NemotronNasConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # <-- MODEL-SPECIFIC: Only the attention layers have a KV cache.

    def _attention_layers(self):
        for layer in self.model.layers:
            if layer.has_attention:
                yield layer

    def get_kv_spec(self):
        layers = []
        for layer in self._attention_layers():
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=attn.layer_name,
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for layer in self._attention_layers():
            layer_name = layer.self_attn.layer_name
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Make sure that the KV cache spec contains this layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights from the checkpoint.

        >>> PARALLELISM: The weight loaders do the TP sharding. <<<

        Each parameter must have a checkpoint tensor (``strict=True``). Each
        decoder-layer tensor of the checkpoint must have a parameter. A tensor
        that is not used shows a mapping defect, so this method raises an error.
        """
        mappings = build_weight_mappings(self.config)

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        unused_layer_keys = [
            k for k in result.unexpected_keys if k.startswith("model.layers.")
        ]
        if unused_layer_keys:
            raise RuntimeError(
                f"The model does not use {len(unused_layer_keys)} decoder-layer "
                f"checkpoint tensors (for example {unused_layer_keys[:4]}). "
                "Make sure that the block_configs agree with the checkpoint."
            )
        if result.unexpected_keys:
            logger.warning(
                "The model does not use these checkpoint tensors: %s",
                result.unexpected_keys,
            )
        rank_sharded = result.state_dict

        # Change to the model dtype if necessary.
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
