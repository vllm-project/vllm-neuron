# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
dots.ocr BF16 Implementation
============================

Annotated implementation of the dots.ocr model for the Neuron backend.

The dots.ocr text stack is a Qwen2 decoder. It is the same as Llama with two
differences: the Q, K and V projections have a bias, and the LM head has its
own weight (no tied embeddings).

When the runner gives an encoder config, the model also builds the vision
tower (``vision_encoder.DotsVisionModel``). The image flow is the same as in
Qwen3-VL: ``embed_multimodal`` writes the image embeds into the on-device
encoder cache, and the prefill graph merges them after the token embedding.
dots.ocr uses 1D positions (no M-RoPE) and has no deepstack.

Main-path kernels (text stack):
  - Prefill: ``NF.qkv_proj``, ``NF.flash_attention`` or
    ``NF.segmented_attention``, ``NF.o_proj``, and ``NF.mlp`` in intermediate
    chunks (see ``mlp_prefill_chunks``).
  - Decode: ``NF.attention_decode`` and ``NF.mlp``.
  - Image merge: ``merge_multimodal_embeddings`` (NKI on device).

Supported parallelism: TP, SP.
Model: dots.ocr (dense, GQA 12Q/2KV, SiLU, QKV bias, untied LM head).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code (TP sharding, SP collectives).
  # <-- MODEL-SPECIFIC: ...    dots.ocr-specific code.

PARALLELISM SHARDING:
  TP-only:  Attention heads sharded, MLP intermediate sharded
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import (
    EncoderNeuronConfig,
    NeuronConfig,
    compiled_block_count,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import DotsOCRConfig
from .vision_encoder import DotsVisionModel
from .vision_utils import (
    compute_block_bounds,
    compute_rotary_pos_emb,
    one_image_per_block,
    scatter_to_blocks,
    select_vision_bucket,
    split_into_runs,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Section 0: Weight loaders
# >>> PARALLELISM: TP sharding of the fused QKV bias <<<
# =============================================================================


def fused_qkv_bias_loader(
    q_size: int, kv_size: int, num_kv_replicas: int = 1
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V biases into one rank-local bias.

    The slicing is the same as in ``fused_qkv_weight_loader``: Q uses the TP
    rank, and K and V use ``rank // num_kv_replicas``. Thus the bias columns
    align with the fused weight columns.

    Args:
        q_size: Size of the Q bias on one rank (Q heads per rank x head_dim).
        kv_size: Size of the K bias (and the V bias) on one rank.
        num_kv_replicas: Number of TP ranks that share one KV head.

    Returns:
        A loader that gives a 1-D tensor of size ``q_size + 2 * kv_size``.

    Example::
        set_weight_loader(param, fused_qkv_bias_loader(768, 128, num_kv_replicas=1))
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "fused_qkv_bias_loader expects [Q, K, V] slices"
        q_slice, k_slice, v_slice = slices
        kv_rank = rank // num_kv_replicas
        q = q_slice[rank * q_size : (rank + 1) * q_size]
        k = k_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        v = v_slice[kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([q, k, v], dim=0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: dots.ocr uses standard RMSNorm (no hidden dim padding)
# =============================================================================


class DotsOCRRMSNorm(nn.Module):
    """RMS Normalization.

    <-- MODEL-SPECIFIC: Standard RMSNorm without padding. Other models may use
    LayerNorm or RMSNorm with padded hidden dim.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states, self.weight.shape, self.weight, self.variance_epsilon
        )


# =============================================================================
# Section 2: Rotary Position Embedding (Standard RoPE)
# <-- MODEL-SPECIFIC: dots.ocr uses standard RoPE without scaling
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: Interleaved RoPE (rotate_half style)."""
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
    """Apply rotary position embeddings to query and key tensors.

    <-- MODEL-SPECIFIC: dots.ocr uses rotate_half style (interleaved).

    Args:
        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        cos: [T, Dh], sin: [T, Dh]

    Returns:
        Rotated (q, k) tensors
    """
    cos = cos.unsqueeze(0)  # [1, T, Dh]
    sin = sin.unsqueeze(0)  # [1, T, Dh]
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class DotsOCRRotaryEmbedding(nn.Module):
    """Rotary Position Embedding with standard RoPE (no scaling).

    <-- MODEL-SPECIFIC: dots.ocr uses standard RoPE without any scaling.
    Only rope_theta sets the base frequency. The factory rejects a
    rope_scaling config.
    """

    def __init__(self, config: DotsOCRConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        return inv_freq

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin embeddings for given positions.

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
#        MODEL-SPECIFIC (GQA config, QKV bias, no sinks, no sliding window)
# =============================================================================


class DotsOCRAttention(nn.Module):
    """Multi-head attention with TP head sharding and a fused QKV bias.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - KV heads are replicated when fewer than TP size (GQA)
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused megakernel with TP all-reduce

    <-- MODEL-SPECIFIC:
    - GQA with separate Q and KV head counts
    - Bias on Q, K and V. No bias on O. No sinks, no sliding window
    - RoPE (rotate_half style) on all layers
    """

    def __init__(self, config: DotsOCRConfig, layer_idx: int):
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
        self.rank = self.tp_group.rank_in_group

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
        # <-- MODEL-SPECIFIC: Qwen2 has a bias on Q, K and V (fused like the weight)
        self.qkv_proj_bias = nn.Parameter(torch.zeros(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach weight loaders for checkpoint -> parameter transformation.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        <-- MODEL-SPECIFIC: dots.ocr stores separate Q, K, V weights and biases.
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
            self.qkv_proj_bias,
            fused_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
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
        """Dispatch to prefill or decode path based on metadata.

        >>> PARALLELISM: Dispatch logic <<<
        - Prefill: all-gather for SP before attention, reduce-scatter after
        - Decode: fused megakernel handles TP internally
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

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
        """Prefill: full-sequence attention with flash attention.

        Pipeline:
        1. QKV projection          >>> PARALLELISM: TP sharded heads <<<
        2. RoPE
        3. KV cache update         >>> PARALLELISM: per-rank cache <<<
        4. Flash attention          <-- MODEL-SPECIFIC: no sinks, no sliding window
        5. Output projection       >>> PARALLELISM: reduce-scatter after O proj <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection -------------------------------------------
        # >>> PARALLELISM: Each rank computes only its sharded Q/K/V heads <<<
        # <-- MODEL-SPECIFIC: Add the fused QKV bias
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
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

        # -- Step 2: Apply RoPE ----------------------------------------------
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # -- Step 3: Update KV Cache -----------------------------------------
        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # A padding slot (PAD_SLOT_ID, -1) goes to the null block.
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
        # <-- MODEL-SPECIFIC: No sinks, no sliding window (standard causal attention)
        if kv_segment_size:
            # Segmented prefill: attend over KV cache segments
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
            # Full prefill: standard flash attention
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

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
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
        """Decode: fused megakernel for single-token generation.

        >>> PARALLELISM: The megakernel handles TP internally. <<<

        <-- MODEL-SPECIFIC: No sink tokens, no sliding window. The kernel adds the
        fused QKV bias. The O projection has no bias.
        """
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
        S_ctx = max_blocks_per_seq * block_size

        X = hidden_states.view(B, S_decode, hidden)

        # Prepare RoPE for megakernel format: [T, Hd] -> [Hd/2, B, S]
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

        active_blocks_table = block_table

        # >>> PARALLELISM: Fused megakernel with TP-sharded weights <<<
        # In-kernel KV cache update (update_cache=True): the kernel writes the
        # new K/V tokens into self.k_cache/self.v_cache in place, as the llama3
        # dense decode path of the plugin does.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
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
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SiLU activation, gate/up/down structure)
# =============================================================================


# The CTE MLP kernel tiles the intermediate dim in 512-column tiles, and the
# PSUM has 8 banks. Thus one unsharded call takes a maximum of 4096 columns.
MLP_PREFILL_MAX_INTERMEDIATE = 4096
_MLP_CHUNK_ALIGN = 128


def mlp_prefill_chunks(intermediate_size: int) -> list[tuple[int, int]]:
    """Split the intermediate dim into ranges that the prefill MLP kernel accepts.

    Each range has a maximum of ``MLP_PREFILL_MAX_INTERMEDIATE`` columns. Each
    range boundary except the last is a multiple of 128.

    Example::
        mlp_prefill_chunks(4480)  # [(0, 2304), (2304, 4480)]
        mlp_prefill_chunks(2240)  # [(0, 2240)]
    """
    num_chunks = -(-intermediate_size // MLP_PREFILL_MAX_INTERMEDIATE)
    if num_chunks <= 1:
        return [(0, intermediate_size)]
    per_chunk = -(-intermediate_size // num_chunks)
    per_chunk = -(-per_chunk // _MLP_CHUNK_ALIGN) * _MLP_CHUNK_ALIGN
    chunks = []
    start = 0
    while start < intermediate_size:
        end = min(start + per_chunk, intermediate_size)
        chunks.append((start, end))
        start = end
    return chunks


class DotsOCRMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC:
    - SiLU activation (gate * silu(up))
    - No bias on any projection
    """

    def __init__(self, config: DotsOCRConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # <-- MODEL-SPECIFIC: Separate gate and up projections (SwiGLU pattern)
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

        # The prefill (CTE) MLP kernel needs ceil(I / 512) <= 8 when it cannot
        # shard I. dots.ocr has H = 1536, so it never shards I, and I per rank
        # is 4480 at TP2. Split I into chunks that fit the kernel.
        self.prefill_chunks = mlp_prefill_chunks(self.intermediate_size_per_rank)

        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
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

    def _forward_prefill_chunked(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the prefill MLP as one ``NF.mlp`` kernel call per intermediate chunk.

        The SwiGLU is independent for each intermediate column, and the down
        projection is a sum over the intermediate dim. Thus the sum of the chunk
        outputs is the full MLP output. Add the chunk outputs in FP32.
        """
        output = None
        for start, end in self.prefill_chunks:
            part = NF.mlp(
                hidden_states,
                self.gate_proj_weight[:, start:end].contiguous(),
                self.up_proj_weight[:, start:end].contiguous(),
                self.down_proj_weight[start:end],
            ).float()
            output = part if output is None else output + part
        return output.to(hidden_states.dtype)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """
        >>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode <<<
        """
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP (gate * silu(up))
        if is_prefill and len(self.prefill_chunks) > 1:
            output = self._forward_prefill_chunked(hidden_states)
        else:
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )

        # >>> PARALLELISM: Combine TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# Mixed: PARALLELISM (SP residual handling) +
#        MODEL-SPECIFIC (pre-attention norm, residual connections)
# =============================================================================


class DotsOCRDecoderLayer(nn.Module):
    """Single transformer decoder layer.

    Architecture (MODEL-SPECIFIC):
        hidden_states -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual

    Parallelism (TP + SP):
        - Input arrives in SP layout (T/world_size tokens per rank) during prefill
        - Attention all-gathers before and reduce-scatters after
        - MLP all-gathers before and reduce-scatters after
        - Residual connection operates on SP-local slice
    """

    def __init__(self, config: DotsOCRConfig, layer_idx: int):
        super().__init__()
        # <-- MODEL-SPECIFIC: Pre-attention and pre-MLP RMSNorm
        self.input_layernorm = DotsOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = DotsOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = DotsOCRAttention(config, layer_idx=layer_idx)
        self.mlp = DotsOCRMLP(config)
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

        # -- Self Attention ---------------------------------------------------
        residual = hidden_states
        # <-- MODEL-SPECIFIC: Pre-attention RMSNorm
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
        # <-- MODEL-SPECIFIC: Pre-MLP RMSNorm
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP chunking / gathering) +
#        MODEL-SPECIFIC (embedding, layer stack, final norm)
# =============================================================================


class DotsOCRModel(nn.Module):
    """dots.ocr text transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - After embedding: chunk sequence across TP ranks (each gets T/world_size)
    - After all layers: all-gather to reconstruct full sequence
    During decode:
    - No SP; all ranks process all tokens
    """

    def __init__(self, config: DotsOCRConfig):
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

        # <-- MODEL-SPECIFIC: Stack of decoder layers
        self.layers = nn.ModuleList(
            DotsOCRDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm
        self.norm = DotsOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = DotsOCRRotaryEmbedding(config)

        # Weight loaders: shard embedding on vocab dim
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
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the text backbone. Merge the image embeds on prefill.

        The encoder inputs are the same as in the Qwen3-VL backbone
        (``Qwen3VLTextBackboneForwardMixin.forward``). dots.ocr has no
        deepstack, so the cache holds only the merged image embeds.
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

        # Image embedding merge (prefill only, decode has no image inputs).
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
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

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# Mixed: PARALLELISM (column-parallel LM head) +
#        MODEL-SPECIFIC (untied LM head, sampling)
# =============================================================================


class DotsOCRForCausalLM(nn.Module):
    """dots.ocr text model with language modeling head.

    >>> PARALLELISM: Column-parallel linear for LM head <<<

    <-- MODEL-SPECIFIC: The dots.ocr checkpoint has its own lm_head.weight
    (tie_word_embeddings is false). A tied config loads the LM head from the
    embedding key.
    """

    def __init__(self, config: DotsOCRConfig):
        super().__init__()
        self.config = config

        # EPD role flags come from the encoder Neuron config. Both False gives
        # the full model (vision tower and text stack).
        encoder_neuron_config = (
            config.vision_config.neuron_config if config.vision_config else None
        )
        self.mm_encoder_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_language_model_only
        )
        if self.mm_encoder_only:
            raise NotImplementedError(
                "dots.ocr on Neuron does not support an encoder-only pool. "
                "Remove --mm-encoder-only."
            )

        # <-- MODEL-SPECIFIC: The vision tower exists only when the runner gives
        # an encoder config. Without it, the model is the text stack only.
        if config.vision_config is not None and not self.mm_language_model_only:
            self.visual = DotsVisionModel(config.vision_config, dtype=torch.bfloat16)
        else:
            self.visual = None

        self.model = DotsOCRModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        # Gather logits if max_logprobs != 0 OR if debug logits is enabled
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # <-- MODEL-SPECIFIC: Column-parallel LM head. The parameter is always
        # vocab-sharded on dim 0. The load_weights mapping selects the checkpoint
        # key (lm_head.weight, or the embedding key for a tied config).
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
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError("Input Embedding as Inputs is Not Supported Yet.")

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
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # -- No on-device sampling: return logits directly --------------------
        if self.on_device_sampling_config is None:
            return logits

        # -- On-device sampling -----------------------------------------------
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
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

    # -- Vision encoder -------------------------------------------------------
    # The image flow is the same as in the Qwen3-VL model of the plugin. dots.ocr
    # has no learned position embedding and no deepstack.

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its neuronx-cc compiler arguments.

        The decode graph and the encoder graph compile at ``-O3``, as in the
        Qwen3-VL model. Prefill keeps the base level.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Open a compiler-argument scope with the resolved arguments of one graph."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the images and write the embeds into the on-device cache.

        Each image takes one attention block of the encoder graph, and its
        merged tokens take their own run of encoder-cache blocks. When the
        images of one step need more blocks than one bucket's graph has, the
        images are encoded in more than one run (``split_into_runs``).

        Args:
            pixel_values: ``[total_patches, patch_dim]`` for all the images.
            image_grid_thw: ``[num_images, 3]``, the (T, H, W) of each image.
            encoder_cache: The ``EncoderCacheBlocks`` instance of the runner.
            mm_hashes: The mm_hash of each image, in the order of the grid.
        """
        if kwargs.get("pixel_values_videos") is not None:
            raise ValueError(
                "dots.ocr supports image inputs only. Remove the video input."
            )
        if pixel_values is None or image_grid_thw is None:
            raise ValueError(
                "embed_multimodal needs pixel_values and image_grid_thw. "
                "Give both image inputs."
            )
        if self.visual is None:
            raise RuntimeError(
                "dots.ocr has no vision tower in this process. Give an "
                "encoder_neuron_config to encode images."
            )

        enc = self.config.vision_config.neuron_config
        block_size = enc.encoder_attention_block_size
        tokens_per_image = image_grid_thw.prod(dim=1).tolist()
        runs = split_into_runs(
            tokens_per_image,
            enc.num_encoder_input_buckets,
            block_size,
            dp_size=enc.dp_size,
        )
        row_ends = [0]
        for tokens in tokens_per_image:
            row_ends.append(row_ends[-1] + tokens)
        for run in runs:
            first, last = run[0], run[-1]
            self._encode_run(
                pixel_values[row_ends[first] : row_ends[last + 1]],
                image_grid_thw[first : last + 1],
                encoder_cache,
                mm_hashes[first : last + 1],
            )

    def _encode_run(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        cache,
        mm_hashes: list[str],
    ) -> None:
        """Encode the images of one run in one encoder graph call."""
        from vllm.v1.utils import record_function_or_nullcontext

        vc = self.config.vision_config
        enc = vc.neuron_config
        merge_factor = vc.spatial_merge_size**2
        block_size = enc.encoder_attention_block_size
        tokens_per_image = image_grid_thw.prod(dim=1).tolist()

        # Check the run before allocate(), so that a bad image leaves no
        # orphan cache blocks.
        _bucket, num_blocks = select_vision_bucket(
            sum(tokens_per_image),
            enc.num_encoder_input_buckets,
            block_size,
            dp_size=enc.dp_size,
            min_blocks=len(tokens_per_image),
        )
        assignment = one_image_per_block(tokens_per_image, block_size, num_blocks)

        # 1. Allocate the cache blocks of each image. The runner sets the cache
        # block size (cache.block_size merged rows).
        cache_block_size = cache.block_size
        cache_blocks = [
            cache.allocate(
                mm_hash,
                cache.dense_tokens_per_block(tokens // merge_factor, cache_block_size),
            )
            for mm_hash, tokens in zip(mm_hashes, tokens_per_image)
        ]

        # 2. CPU preprocessing. The 2D RoPE is the same as in HF dots.ocr:
        # theta 1e4 on head_dim // 2, with the (row, col) order of the merge.
        cos, sin = compute_rotary_pos_emb(
            image_grid_thw, vc.head_dim, vc.spatial_merge_size
        )
        bound_min, bound_max = compute_block_bounds(
            tokens_per_image, assignment, image_grid_thw
        )
        packed_pixels = scatter_to_blocks(pixel_values, tokens_per_image, assignment)
        packed_cos = scatter_to_blocks(cos, tokens_per_image, assignment)
        packed_sin = scatter_to_blocks(sin, tokens_per_image, assignment)

        # 3. Map each merged output row to its cache slot. Image i is in
        # encoder block i. The padding rows and the unused blocks write to the
        # scratch block.
        merged_rows = block_size // merge_factor
        write_indices = torch.full(
            (num_blocks * merged_rows,),
            cache.scratch_block_id * cache_block_size,
            dtype=torch.int64,
        )
        for i, (blocks, tokens) in enumerate(zip(cache_blocks, tokens_per_image)):
            k = torch.arange(tokens // merge_factor, dtype=torch.int64)
            blocks_t = torch.as_tensor(blocks, dtype=torch.int64)
            write_indices[i * merged_rows : i * merged_rows + len(k)] = (
                blocks_t[k // cache_block_size] * cache_block_size
                + k % cache_block_size
            )

        # 4. Run the encoder graph. It writes the embeds into the cache buffer.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    packed_pixels.to(device=device, dtype=torch.bfloat16),
                    packed_cos.to(device=device, dtype=torch.float32),
                    packed_sin.to(device=device, dtype=torch.float32),
                    bound_min.to(device),
                    bound_max.to(device),
                    cache.buffer,
                    write_indices.to(device),
                )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower. Return None for a text-only model."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make zero tensors with the shapes of the vision encoder inputs.

        The worker adds ``encoder_cache_buffer`` and passes the result to
        ``get_encoder()(**kwargs)`` at warmup.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        return {
            "pixel_values": torch.zeros(
                num_blocks,
                block_size,
                vc.patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "cos": torch.zeros(
                num_blocks, block_size, vc.head_dim, dtype=torch.float32, device=device
            ),
            "sin": torch.zeros(
                num_blocks, block_size, vc.head_dim, dtype=torch.float32, device=device
            ),
            "bound_min": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "write_indices": torch.zeros(
                num_blocks * (block_size // vc.spatial_merge_size**2),
                dtype=torch.int64,
                device=device,
            ),
        }

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ):
        """Build the model. The runner gives the encoder config for image input."""
        config = DotsOCRConfig.from_configs(
            hf_config,
            neuron_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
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

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool = False
    ) -> dict:
        """Map each text parameter name to its checkpoint key or keys.

        <-- MODEL-SPECIFIC: HF checkpoint key -> model parameter mappings. The
        vision tower loads its ``vision_tower.*`` keys separately
        (``DotsVisionModel.build_weight_mappings``).
        """
        mappings = {}
        for layer_id in range(num_layers):
            prefix = f"model.layers.{layer_id}"
            # Separate Q, K, V -> fused QKV weight and bias
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.qkv_proj_bias"] = [
                f"{prefix}.self_attn.q_proj.bias",
                f"{prefix}.self_attn.k_proj.bias",
                f"{prefix}.self_attn.v_proj.bias",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                mappings[f"{prefix}.{norm}.weight"] = f"{prefix}.{norm}.weight"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{prefix}.mlp.{proj}_weight"] = f"{prefix}.mlp.{proj}.weight"
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        # dots.ocr has an untied LM head. A tied config loads the LM head from
        # the embedding key.
        mappings["lm_head.weight"] = (
            "model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
        <-- MODEL-SPECIFIC: HF checkpoint key -> model parameter mappings
        """
        tp_rank = self.rank
        tp_size = self.world_size
        mappings = self.build_text_weight_mappings(
            len(self.model.layers), self.config.tie_word_embeddings
        )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # strict=False: the visual.* parameters have no text mapping. The check
        # below makes sure that each text parameter has a checkpoint tensor.
        rank_sharded = checkpoint.load_sharded_pipelined(
            tp_rank, tp_size, self, mappings, device, strict=False
        ).state_dict

        # Convert to model dtype if needed
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        # Each text parameter must have a checkpoint tensor. Only the vision
        # parameters stay for the vision load.
        missing = [
            name
            for name in dict(self.named_parameters())
            if name not in rank_sharded and not name.startswith("visual.")
        ]
        if missing:
            raise RuntimeError(
                f"dots.ocr text weights are missing for {len(missing)} parameters "
                f"(for example {missing[:5]}). Use the complete checkpoint."
            )

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision tower loads on CPU, as in Qwen3-VL. The runner moves the
        # model to the device after the load.
        if self.visual is not None:
            self.visual.load_weights(
                checkpoint_path, device="cpu", cpu_mode=True, cache_dir=cache_dir
            )
