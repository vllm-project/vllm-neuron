# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar BF16 Implementation
=========================

Implementation of Solar Pro (``SolarForCausalLM``, for example
solar-pro-preview-instruct) for the native Neuron backend. Adapted from the
BF16 path of the Llama model in ``vllm_neuron/model/llama3/model.py`` of vLLM
Neuron 0.32.0.1.3.0, with the classes renamed.

Solar is a Llama-style decoder (GQA, rotate-half RoPE, SiLU-gated MLP,
RMSNorm, untied lm_head) with these changes:

- <-- MODEL-SPECIFIC: block skip connections ("bskcn"). Before some decoder
  layers, the model stores the residual stream or blends a stored state into
  it (``apply_block_skip_connections``). The blend is elementwise, so each
  rank applies it to its own sequence-parallel slice.
- <-- MODEL-SPECIFIC: zero-padded KV groups. 40 query heads and 10 KV heads
  do not split evenly over every TP degree (TP 8 cannot split 10 KV heads).
  The model adds zero KV groups of the same group size until the heads split
  (``padded_head_counts``). A zero group has zero Q, K, V and o_proj weights,
  so it adds nothing to the layer output.
- <-- MODEL-SPECIFIC: padded vocabulary. When the TP degree does not divide
  32128, the last rank holds padding columns of the LM head. Their logits are
  set to the dtype minimum (``mask_padded_vocab``), and the gathered logits
  are sliced back to the vocabulary size.
- RoPE: the default frequencies with ``rope_theta`` from the config. The
  factory refuses any RoPE scaling.
- The checkpoint's sliding window (2047) is not applied. The factory limits
  ``max_model_len`` to the window, so full causal attention is exact.
- BF16 only: the quantized variants and the FP8 KV cache are removed. TP with
  sequence parallelism (SP) in prefill only: attention, MLP, embedding and
  LM-head data parallelism, decode context parallelism, LoRA and the Eagle3
  outputs are removed.
- The prefill KV writes map padding slots (-1) to the null block through
  ``paged_slot_indices``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code, the same as in the Llama model.
  # <-- MODEL-SPECIFIC: ...    Solar-specific code.

PARALLELISM SHARDING:
  Attention heads sharded after the KV-group padding (a KV head is replicated
  when the TP degree is larger than the padded KV head count), MLP
  intermediate sharded, vocabulary sharded with padding to a multiple of TP.

KERNELS (main compute path):
  Prefill attention:  NF.qkv_proj -> RoPE -> NF.flash_attention, or
                      NF.segmented_attention for a chunked prefill
                      -> NF.o_proj
  Decode attention:   NF.gen_attention_decode_mask, then NF.attention_decode
                      (fused QKV, RoPE, cache update, attention and output
                      projection)
  Prefill/decode MLP: NF.mlp
"""

import logging
import math

import torch
import torch.nn.functional as F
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

from .config import SolarConfig

logger = logging.getLogger(__name__)

# The decode mask is the same in every layer of one step. The first layer
# builds it and keeps it in the step's attention metadata under this key.
_DECODE_MASK_CACHE_KEY = "_solar_decode_attention_mask"


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: The checkpoint's RMSNorm computes in fp32 and casts back
# to the input dtype before the weight multiply. F.rms_norm on bf16 inputs
# gives the same result.
# =============================================================================


class SolarRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states, self.weight.shape, self.weight, self.variance_epsilon
        )


# =============================================================================
# Section 2: Rotary Position Embedding (default RoPE, no scaling)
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
    """Apply rotate_half RoPE. q: [Nh, T, Dh], k: [Nkv, T, Dh], cos/sin: [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class SolarRotaryEmbedding(nn.Module):
    """Default RoPE tables. The frequencies are computed in fp32, as in HF."""

    def __init__(self, config: SolarConfig):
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
        """Return cos, sin with shape [T, head_dim]."""
        inv_freq = self._compute_inv_freq(device)
        inv_freq_expanded = inv_freq[:, None].float()
        positions_expanded = position_ids[None, :].float()
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


def padded_head_counts(
    num_heads: int, num_kv_heads: int, tp_size: int
) -> tuple[int, int]:
    """Return (query heads, KV heads) after zero padding for ``tp_size``.

    The function keeps the GQA group size. It adds zero KV groups until the
    query heads divide by ``tp_size``, and the KV heads divide by ``tp_size``
    or ``tp_size`` divides by the KV heads. With no padding necessary, it
    returns the input counts.

    A zero group has zero Q, K, V and o_proj weights. Its attention output is
    zero, and its o_proj rows are zero. Thus the padding does not change the
    layer output.

    Example:
        >>> padded_head_counts(40, 10, 2)
        (40, 10)
        >>> padded_head_counts(40, 10, 8)
        (64, 16)
    """
    group = num_heads // num_kv_heads
    kv = num_kv_heads
    while not (
        (kv * group) % tp_size == 0 and (kv % tp_size == 0 or tp_size % kv == 0)
    ):
        kv += 1
    return kv * group, kv


def _rows_or_zeros(slice_obj, start: int, size: int) -> torch.Tensor:
    """Read rows ``[start, start + size)`` of a 2D checkpoint slice.

    Rows at or after the end of the checkpoint tensor are padding rows. The
    function returns zeros for these rows.
    """
    total = slice_obj.get_shape()[0]
    stop = min(start + size, total)
    if start >= total:
        ref = slice_obj[0:1, :]
        return torch.zeros((size, ref.shape[1]), dtype=ref.dtype)
    rows = slice_obj[start:stop, :]
    if rows.shape[0] == size:
        return rows
    pad = torch.zeros((size - rows.shape[0], rows.shape[1]), dtype=rows.dtype)
    return torch.cat([rows, pad], dim=0)


def _cols_or_zeros(slice_obj, start: int, size: int) -> torch.Tensor:
    """Read columns ``[start, start + size)`` of a 2D checkpoint slice.

    Columns at or after the end of the checkpoint tensor are padding columns.
    The function returns zeros for these columns.
    """
    total = slice_obj.get_shape()[1]
    stop = min(start + size, total)
    if start >= total:
        ref = slice_obj[:, 0:1]
        return torch.zeros((ref.shape[0], size), dtype=ref.dtype)
    cols = slice_obj[:, start:stop]
    if cols.shape[1] == size:
        return cols
    pad = torch.zeros((cols.shape[0], size - cols.shape[1]), dtype=cols.dtype)
    return torch.cat([cols, pad], dim=1)


def padded_qkv_weight_loader(
    q_size: int, kv_size: int, num_shards: int, num_kv_replicas: int
) -> SafetensorsWeightLoader:
    """Load the fused QKV weight ``[hidden, q + 2 * kv]`` with zero padded heads.

    The checkpoint stores Q, K and V as ``[out, hidden]``. Rank ``r`` gets the
    query rows of shard ``r`` and the KV rows of shard ``r // num_kv_replicas``.
    Rows after the end of the checkpoint tensor are zeros.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "padded_qkv_weight_loader expects [Q, K, V] slices"
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        q = _rows_or_zeros(slices[0], local_rank * q_size, q_size)
        k = _rows_or_zeros(slices[1], kv_rank * kv_size, kv_size)
        v = _rows_or_zeros(slices[2], kv_rank * kv_size, kv_size)
        return torch.cat([q.T, k.T, v.T], dim=1)

    return SafetensorsWeightLoader(transform=transform)


def padded_o_proj_weight_loader(
    shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Load the o_proj weight ``[shard_size, hidden]`` with zero padded heads.

    The checkpoint stores o_proj as ``[hidden, heads * head_dim]``. Rank ``r``
    gets the input columns of shard ``r``. Columns after the end of the
    checkpoint tensor are zeros.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "padded_o_proj_weight_loader expects one slice"
        local_rank = rank % num_shards
        return _cols_or_zeros(slices[0], local_rank * shard_size, shard_size).T

    return SafetensorsWeightLoader(transform=transform)


class SolarAttention(nn.Module):
    """GQA attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused attention block kernel, then TP all-reduce
    - Zero KV groups pad the heads when TP does not split them. At TP 8 the
      model has 64 query heads and 16 KV heads: each rank holds 8 query heads
      and 2 KV heads. Ranks 0-4 hold the 40 real query heads and ranks 5-7
      hold zero heads.

    <-- MODEL-SPECIFIC:
    - No attention bias, no sinks.
    - The checkpoint's sliding window (2047) is not applied. The factory limits
      max_model_len to the window, so full causal attention is exact.
    """

    def __init__(self, config: SolarConfig, layer_idx: int):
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

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a multiple "
                f"of num_key_value_heads ({self.num_key_value_heads}). Correct the "
                f"head counts in config.json."
            )

        # >>> PARALLELISM: Head sharding calculation <<<
        # Add zero KV groups when TP does not split the heads. The padded
        # counts are equal to the real counts when TP splits them.
        self.num_padded_attention_heads, self.num_padded_key_value_heads = (
            padded_head_counts(
                self.num_attention_heads, self.num_key_value_heads, self.world_size
            )
        )
        self.num_attention_heads_per_rank = (
            self.num_padded_attention_heads // self.world_size
        )
        if self.world_size >= self.num_padded_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_padded_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_padded_key_value_heads // self.world_size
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

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        # <-- MODEL-SPECIFIC: Separate Q, K, V weights in the checkpoint (no bias).
        # The loaders give zeros for the padded heads. A rank that holds only
        # padded heads gets all-zero attention weights.
        set_weight_loader(
            self.qkv_proj_weight,
            padded_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            padded_o_proj_weight_loader(
                shard_size=self.q_size, num_shards=self.world_size
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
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

    # -- Prefill path ---------------------------------------------------------

    def _write_paged_kv_cache(self, k, v, slot_mapping, block_size):
        """Write K/V ([Nkv, T, Dh]) to the paged cache at ``slot_mapping``.

        A padding token has the slot PAD_SLOT_ID (-1). ``paged_slot_indices``
        sends it, and any slot past the cache, to the null block, so the write
        cannot reach the KV of a live sequence or leave the cache.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_slots = slot_mapping.shape[0]
        nkh = self.num_key_value_heads_per_rank

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        # K/V rows are head-major: row i is head i // T and token i % T.
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(num_slots)
        index = (
            block_indices.repeat(nkh),
            head_indices,
            position_indices.repeat(nkh),
        )
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: attention over the prompt tokens of this step.

        Pipeline:
        1. QKV projection          >>> PARALLELISM: TP sharded heads <<<
        2. RoPE                    <-- MODEL-SPECIFIC: default RoPE
        3. KV cache update         >>> PARALLELISM: per-rank cache <<<
        4. Flash attention, or segmented attention over the cached context
        5. Output projection       >>> PARALLELISM: reduce-scatter <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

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

        # -- Step 2: RoPE ------------------------------------------------------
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

        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 4: Attention ------------------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend over the KV cache segments, which hold
            # the cached context and the tokens written above.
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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]
        else:
            # Full prefill: standard flash attention over this step's tokens.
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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]

        # -- Step 5: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)  # [1, T, H]
        attn_output = attn_output.squeeze(0)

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
        """Decode: fused attention block kernel (QKV, RoPE, cache update, attention, O proj).

        >>> PARALLELISM: The kernel works on the TP-sharded weights. <<<

        <-- MODEL-SPECIFIC: No sink tokens, no sliding window, no attention bias.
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

        # Prepare RoPE for the kernel format: [T, Hd] -> [Hd/2, B, S]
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

        # <-- MODEL-SPECIFIC: Standard causal mask, no sliding window. With more
        # than one KV head on the rank, the kernel folds the KV heads into the
        # batch, and the mask is built for the same layout (kv_heads).
        pos_ids = positions.view(1, B * S_decode)
        attention_mask = attn_metadata.get(_DECODE_MASK_CACHE_KEY)
        if attention_mask is None:
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=pos_ids.to(torch.float32),
                bs=B,
                q_head=self.num_attention_heads_per_rank,
                s_active=S_decode,
                s_prior=S_ctx,
                start_pos=None,
                block_len=block_size,
                kv_heads=NF.cache_kv_heads(self.v_cache),
            )
            attn_metadata[_DECODE_MASK_CACHE_KEY] = attention_mask

        # >>> PARALLELISM: Fused kernel with TP-sharded weights <<<
        # In-kernel KV cache update (update_cache=True): the kernel writes the
        # new K/V in place, and the FX aliasing pass gives the write back to
        # self.k_cache/self.v_cache. The slots go to the kernel as uint32, so a
        # padding slot (-1) is out of range, and the kernel does not write it.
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

        # >>> PARALLELISM: TP all-reduce after the attention block <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense, SiLU-gated)
# =============================================================================


class SolarMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC:
    - HF: ``down(silu(gate(x)) * up(x))``. No bias on any projection.
    """

    def __init__(self, config: SolarConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by tensor_parallel_size ({self.world_size}). Use a "
                f"tensor_parallel_size that divides {config.intermediate_size}."
            )

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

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
                output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class SolarDecoderLayer(nn.Module):
    """hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual."""

    def __init__(self, config: SolarConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = SolarRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = SolarRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = SolarAttention(config, layer_idx=layer_idx)
        self.mlp = SolarMLP(config)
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
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Block skip connections
# <-- MODEL-SPECIFIC: Solar bskcn
# =============================================================================


def apply_block_skip_connections(
    layer_idx: int,
    hidden_states: torch.Tensor,
    stored: dict[str, torch.Tensor | None],
    config: SolarConfig,
) -> torch.Tensor:
    """Apply the Solar block skip connections before decoder layer ``layer_idx``.

    The order of the four checks is the same as in the layer loop of the
    checkpoint's ``SolarModel.forward`` (eval mode). ``stored`` keeps the
    states "b1" and "b2" between calls.

    Example:
        >>> cfg = SolarConfig()
        >>> stored = {"b1": None, "b2": None}
        >>> _ = apply_block_skip_connections(12, torch.full((1,), 10.0), stored, cfg)
        >>> apply_block_skip_connections(16, torch.zeros(1), stored, cfg)
        tensor([8.])
    """
    tv = config.bskcn_eval_tv
    if layer_idx in config.bskcn_1:
        stored["b1"] = hidden_states
    if layer_idx in config.bskcn_2:
        stored["b2"] = hidden_states
    if layer_idx in config.bskcn_3:
        hidden_states = stored["b1"] * tv + hidden_states * (1 - tv)
    if layer_idx in config.bskcn_4:
        hidden_states = stored["b2"] * tv + hidden_states * (1 - tv)
    return hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class SolarModel(nn.Module):
    """Solar transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    Prefill: the embedding scatters tokens over the TP ranks. After the last
    layer, an all-gather builds the full sequence again. Decode: no SP.
    """

    def __init__(self, config: SolarConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        # The embedding pads each shard to ceil(vocab / TP) rows and attaches its
        # own pad_shard weight loader. Keep that loader: vocab 32128 does not
        # divide by every TP degree.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                SolarDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = SolarRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = SolarRotaryEmbedding(config)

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

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        stored: dict[str, torch.Tensor | None] = {"b1": None, "b2": None}
        for layer_idx, decoder_layer in enumerate(self.layers):
            # <-- MODEL-SPECIFIC: block skip connections before the layer
            hidden_states = apply_block_skip_connections(
                layer_idx, hidden_states, stored, self.config
            )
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
# Section 8: Language Model Head
# =============================================================================


def mask_padded_vocab(
    logits: torch.Tensor,
    vocab_size: int,
    shard_size: int,
    rank: torch.Tensor | int,
) -> torch.Tensor:
    """Set the logits of the padded vocabulary columns of this rank to the dtype minimum.

    ``logits`` is the local shard [B, shard_size]. Global column
    ``rank * shard_size + j`` is padding when it is ``vocab_size`` or more.

    Example:
        >>> out = mask_padded_vocab(torch.zeros(1, 4), 6, 4, 1)
        >>> bool((out[0, 2:] == torch.finfo(torch.float32).min).all())
        True
    """
    local = torch.arange(shard_size, dtype=torch.int64, device=logits.device)
    if isinstance(rank, torch.Tensor):
        offset = rank.to(device=logits.device, dtype=torch.int64).reshape(1)
    else:
        offset = torch.tensor([int(rank)], dtype=torch.int64, device=logits.device)
    is_pad = (local + offset * shard_size) >= vocab_size
    return logits.masked_fill(is_pad.unsqueeze(0), torch.finfo(logits.dtype).min)


class SolarForCausalLM(nn.Module):
    """Solar model with a column-parallel, untied LM head.

    >>> PARALLELISM: The LM head pads the vocabulary to a multiple of TP. <<<
    Each rank holds ceil(vocab / TP) columns, the same as the embedding. The
    padded columns get zero weights and a dtype-minimum logit, so the sampler
    never selects them. The gathered logits are sliced back to vocab_size.
    """

    def __init__(self, config: SolarConfig):
        super().__init__()
        self.config = config
        self.model = SolarModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size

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

        # The model gathers and slices the logits itself, so gather_output=False.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=False,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    def _gather_full_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        if self.world_size > 1:
            logits = self.tp_group.all_gather(logits, dim=1)
        if self.padded_vocab_size != self.vocab_size:
            logits = logits[:, : self.vocab_size]
        return logits

    def _pad_logit_mask(self, logit_mask: torch.Tensor | None) -> torch.Tensor | None:
        # The sampler shards a full-vocab mask by the local shard width, so the
        # mask must have the padded width. Padded columns are not allowed.
        if (
            logit_mask is None
            or self.padded_vocab_size == self.vocab_size
            or logit_mask.shape[-1] != self.vocab_size
        ):
            return logit_mask
        pad = torch.zeros(
            (*logit_mask.shape[:-1], self.padded_vocab_size - self.vocab_size),
            dtype=logit_mask.dtype,
            device=logit_mask.device,
        )
        return torch.cat([logit_mask, pad], dim=-1)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Solar on Neuron does not support prompt embeddings "
                "(inputs_embeds). Send token ids."
            )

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
                f"Prefill length ({T}) must be larger than and divisible by "
                f"world_size ({self.world_size}) for SP. Use prefill buckets "
                f"that are multiples of {self.world_size}."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)  # [B, vocab_per_rank]
        if self.padded_vocab_size != self.vocab_size:
            logits = mask_padded_vocab(
                logits,
                self.vocab_size,
                self.vocab_size_per_rank,
                rank if rank is not None else self.rank,
            )

        # -- No on-device sampling: return the gathered logits directly -------
        if self.on_device_sampling_config is None:
            return self._gather_full_vocab(logits)

        # -- On-device sampling -----------------------------------------------
        sampled_tokens = self.sampler(
            logits,
            sampling_params,
            logit_mask=self._pad_logit_mask(logit_mask),
            tp_rank=rank,
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self._gather_full_vocab(logits)

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = SolarConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (after padding) <<<

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    # Full attention. The factory limits max_model_len to the
                    # checkpoint's sliding window, so the window never masks a
                    # key.
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    f"Allocate the KV cache before bind_kv_cache()."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != v_cache.dim():
                # A packed FP8 K cache has one more dim than V.
                raise NotImplementedError(
                    f"{layer_name}: a packed FP8 K cache was allocated, and "
                    f"Solar on Neuron keeps the KV cache in bfloat16. Unset "
                    f"fp8_packed_kv."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the model parameter -> HF checkpoint key mappings that rename a key.

        Parameters that keep the HF name (embed_tokens, the final norm and
        lm_head) need no mapping.

        Example:
            >>> SolarForCausalLM.checkpoint_mappings(1)["model.layers.0.mlp.up_proj_weight"]
            'model.layers.0.mlp.up_proj.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            prefix = f"model.layers.{layer_id}"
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
            mappings[f"{prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_proj.weight"
            )
            mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding and head padding <<<
        """
        mappings = self.checkpoint_mappings(len(self.model.layers))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
