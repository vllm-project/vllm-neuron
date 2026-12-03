# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
TeleChat2 BF16 Implementation
=============================

TeleChat2 for the Neuron native backend, with the structure of the plugin's
Qwen3 dense model (``vllm_neuron/model/qwen3``). Dense, MHA
(num_key_value_heads == num_attention_heads), SiLU gated MLP, rotate_half RoPE
with base 10000.

Supported parallelism: TP, SP (prefill).
Reference checkpoint: chuhac/TeleChat2-35B (64 layers, 48 heads, head_dim=128).

Differences from Qwen3:
  - No QK-norm.
  - The checkpoint stores Q as ``query`` and K/V as one ``key_value`` tensor.
    The ``key_value`` rows interleave per head: [k_h(hd), v_h(hd)] for each
    head h. The QKV loader de-interleaves these rows.
  - The output projection (``dense``) and ``mlp.down_proj`` have a bias. The
    kernels get no bias. The model adds each bias once, after the TP reduction.
  - RMSNorm multiplies the gamma after the cast to the input dtype.
  - The HF RoPE rounds cos/sin to float16. This model applies the same rounding.
  - The HF RoPE adds NTK scaling above ``training_seqlen`` (8192) tokens. The
    factory rejects a ``max_model_len`` above that value.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code (TP sharding, SP, collectives).
  # <-- MODEL-SPECIFIC: ...    TeleChat2-specific code.
"""

import logging

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import TeleChat2Config

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: TeleChat2 MixedFusedRMSNorm. The variance is in float32.
#     The gamma multiplies AFTER the cast back to the input dtype.
# =============================================================================


class TeleChat2RMSNorm(nn.Module):
    """RMS Normalization in the TeleChat2 order (gamma after the cast)."""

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
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: rotate_half RoPE, base 10000, cos/sin rounded to float16.
# =============================================================================


class TeleChat2RotaryEmbedding(nn.Module):
    """Standard RoPE with the TeleChat2 float16 rounding of cos/sin.

    The HF code computes cos/sin in float32 and stores them as float16. This
    module applies the same rounding before the cast to the target dtype. The
    NTK scaling of the HF code applies only above ``training_seqlen`` tokens,
    and the factory rejects that range.
    """

    def __init__(self, config: TeleChat2Config):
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
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        cos = emb.cos().to(torch.float16).to(dtype)
        sin = emb.sin().to(torch.float16).to(dtype)
        return cos, sin


# =============================================================================
# Section 3: Weight loaders
# <-- MODEL-SPECIFIC: query + per-head interleaved key_value -> fused QKV.
# =============================================================================


def telechat2_qkv_weight_loader(
    num_heads_per_rank: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Create a loader that fuses the TeleChat2 ``query`` and ``key_value`` weights.

    The checkpoint stores ``query.weight`` as ``[num_heads * hd, hidden]`` and
    ``key_value.weight`` as ``[num_kv_heads * 2 * hd, hidden]``. In
    ``key_value``, the rows of each KV head hold K (``hd`` rows) and then V
    (``hd`` rows). The loader takes the heads of one TP rank, de-interleaves
    K and V, and returns the fused ``[hidden, q + k + v]`` parameter.

    Args:
        num_heads_per_rank: Number of Q heads on each TP rank.
        num_kv_heads_per_rank: Number of KV heads on each TP rank.
        head_dim: Size of one head.
        num_kv_replicas: Number of TP ranks that share one KV head. Use 1 when
            the TP degree is not larger than the number of KV heads.

    Returns:
        A SafetensorsWeightLoader that takes the ``[query, key_value]`` slices.

    Example:
        >>> loader = telechat2_qkv_weight_loader(3, 3, 128)
        >>> set_weight_loader(attn.qkv_proj_weight, loader)  # doctest: +SKIP
    """
    q_rows = num_heads_per_rank * head_dim
    kv_rows = num_kv_heads_per_rank * 2 * head_dim

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 2, (
            "telechat2_qkv_weight_loader expects [query, key_value] slices in order"
        )
        q_slice, kv_slice = slices
        assert len(q_slice.get_shape()) == 2, "query slice must be 2 dimensional"
        assert len(kv_slice.get_shape()) == 2, "key_value slice must be 2 dimensional"

        kv_rank = rank // num_kv_replicas
        q = q_slice[rank * q_rows : (rank + 1) * q_rows, :]
        kv = kv_slice[kv_rank * kv_rows : (kv_rank + 1) * kv_rows, :]
        hidden = kv.shape[-1]
        kv = kv.reshape(num_kv_heads_per_rank, 2, head_dim, hidden)
        k = kv[:, 0].reshape(num_kv_heads_per_rank * head_dim, hidden)
        v = kv[:, 1].reshape(num_kv_heads_per_rank * head_dim, hidden)
        return torch.cat([q, k, v], dim=0).T

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 4: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, no QK-norm, output bias after the reduction)
# =============================================================================


class TeleChat2Attention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - Prefill: all-gather -> QKV + RoPE -> flash attention -> O proj -> reduce-scatter
    - Decode: fused attention megakernel -> all-reduce

    <-- MODEL-SPECIFIC:
    - MHA: 48 Q heads / 48 KV heads (35B)
    - No QK-norm, no QKV bias, no sinks, no sliding window
    - Output projection bias, added once after the TP reduction
    """

    def __init__(self, config: TeleChat2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Output projection bias (replicated on each rank)
        self.o_proj_bias = nn.Parameter(torch.zeros(self.hidden_size, dtype=self.dtype))

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: query + interleaved key_value. HF stores transposed.
        """
        set_weight_loader(
            self.qkv_proj_weight,
            telechat2_qkv_weight_loader(
                num_heads_per_rank=self.num_attention_heads_per_rank,
                num_kv_heads_per_rank=self.num_key_value_heads_per_rank,
                head_dim=self.head_dim,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        # The bias uses the default identity loader: each rank holds all of it.

    # -- Forward dispatch ----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path --------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection + RoPE (no QK-norm)
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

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

        # Reshape to per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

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

        # Step 3: Attention. No sinks, no sliding window.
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

        # Step 4: Output projection (the bias is added after the reduction)
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        # <-- MODEL-SPECIFIC: Add the replicated bias once, on the reduced output
        attn_output = attn_output + self.o_proj_bias
        return attn_output.contiguous()

    # -- Decode path ---------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: No QK-norm. The output bias is added after the
        all-reduce.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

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

        # Positions are necessary to build the causal attention mask.
        assert positions is not None
        # Give the positions to the kernel. The kernel then makes the prior mask
        # on the chip, and the wrapper makes the active mask. Do not use a full
        # pre-generated mask here. Its tile layout comes from a block-length
        # resize for [B, q_heads]. The kernel folds the KV heads into the batch,
        # and resizes for [B * kv_heads, q_heads / kv_heads]. With one query head
        # for each KV head (MHA), the two resizes are different. The mask then
        # selects the wrong prior slots in each decode step.
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # A rank with more than one KV head (TP16 on 48 heads gives 3) reaches
        # the fused megakernel through a per-head 3D block table and the 4D
        # cache. A 2D table sends that case to the slow torch fallback.
        if nkh > 1:
            k_cache = self.k_cache
            v_cache = self.v_cache
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )
        else:
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
            active_blocks_table = block_table.to(torch.int32)

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            # The decoder layer applies the input RMSNorm. TeleChat2 multiplies
            # the gamma after the cast, so the fused norm does not match it.
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=None,
            pos_ids=pos_ids_kernel,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            num_tokens = slot_mapping.shape[0]
            k_new_flat = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(-1, self.head_dim)
            )
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            head_indices_for_put = torch.arange(
                nkh, dtype=torch.long, device=hidden_states.device
            ).repeat_interleave(num_tokens)
            self.k_cache.index_put_(
                (
                    block_indices.repeat(nkh),
                    head_indices_for_put,
                    position_indices.repeat(nkh),
                ),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (
                    block_indices.repeat(nkh),
                    head_indices_for_put,
                    position_indices.repeat(nkh),
                ),
                v_new_flat.to(self.v_cache.dtype),
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        # <-- MODEL-SPECIFIC: Add the replicated bias once, on the reduced output
        output = output.reshape(tokens, hidden) + self.o_proj_bias
        return output


# =============================================================================
# Section 5: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SiLU gate/up/down, down_proj bias)
# =============================================================================


class TeleChat2MLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather -> compute -> reduce-scatter (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC: down(silu(gate(x)) * up(x)). gate/up have no bias.
    down_proj has a bias, added once after the reduction.
    """

    def __init__(self, config: TeleChat2Config):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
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
        # <-- MODEL-SPECIFIC: down_proj bias (replicated on each rank)
        self.down_proj_bias = nn.Parameter(
            torch.zeros(config.hidden_size, dtype=config.torch_dtype)
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP, no bias in the kernel
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        # <-- MODEL-SPECIFIC: Add the replicated bias once, on the reduced output
        return output + self.down_proj_bias


# =============================================================================
# Section 6: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual from the block input
#     (apply_residual_connection_post_layernorm=False)
# =============================================================================


class TeleChat2DecoderLayer(nn.Module):
    """Single TeleChat2 transformer block.

    Architecture: hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual
    """

    def __init__(self, config: TeleChat2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = TeleChat2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = TeleChat2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = TeleChat2Attention(config, layer_idx=layer_idx)
        self.mlp = TeleChat2MLP(config)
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
# Section 7: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class TeleChat2Model(nn.Module):
    """TeleChat2 transformer backbone.

    >>> PARALLELISM: SP during prefill — embed -> chunk -> layers -> all-gather. <<<
    """

    def __init__(self, config: TeleChat2Config):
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

        # <-- MODEL-SPECIFIC: 64 decoder layers
        self.layers = nn.ModuleList(
            [
                TeleChat2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm (ln_f)
        self.norm = TeleChat2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = TeleChat2RotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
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

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class TeleChatForCausalLM(nn.Module):
    """TeleChat2 model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings. The lm_head has no bias.
    """

    def __init__(self, config: TeleChat2Config):
        super().__init__()
        self.config = config
        self.model = TeleChat2Model(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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
                "TeleChat2 does not support input embeddings. Send token IDs."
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
                f"Prompt length ({T}) must be larger than world_size "
                f"({self.world_size}) and divisible by it for SP. "
                "Use a prefill bucket that is a multiple of the TP degree."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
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

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = TeleChat2Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache ------------------------------------------------------------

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
                raise KeyError(f"KV cache for layer {layer_name} is not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading ------------------------------------------------------

    @staticmethod
    def get_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the parameter name -> checkpoint key mappings.

        <-- MODEL-SPECIFIC: TeleChat2 stores the backbone under ``transformer.``.
        """
        mappings = {
            "model.embed_tokens.weight": "transformer.word_embeddings.weight",
            "model.norm.weight": "transformer.ln_f.weight",
            "lm_head.weight": "lm_head.weight",
        }
        for layer_id in range(num_layers):
            src = f"transformer.h.{layer_id}"
            dst = f"model.layers.{layer_id}"
            mappings[f"{dst}.self_attn.qkv_proj_weight"] = [
                f"{src}.self_attention.query.weight",
                f"{src}.self_attention.key_value.weight",
            ]
            mappings[f"{dst}.self_attn.o_proj_weight"] = (
                f"{src}.self_attention.dense.weight"
            )
            mappings[f"{dst}.self_attn.o_proj_bias"] = (
                f"{src}.self_attention.dense.bias"
            )
            mappings[f"{dst}.input_layernorm.weight"] = f"{src}.input_layernorm.weight"
            mappings[f"{dst}.post_attention_layernorm.weight"] = (
                f"{src}.post_attention_layernorm.weight"
            )
            mappings[f"{dst}.mlp.gate_proj_weight"] = f"{src}.mlp.gate_proj.weight"
            mappings[f"{dst}.mlp.up_proj_weight"] = f"{src}.mlp.up_proj.weight"
            mappings[f"{dst}.mlp.down_proj_weight"] = f"{src}.mlp.down_proj.weight"
            mappings[f"{dst}.mlp.down_proj_bias"] = f"{src}.mlp.down_proj.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the TeleChat2 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        <-- MODEL-SPECIFIC: TeleChat2 HF key -> model parameter mappings.
        """
        mappings = self.get_weight_mappings(len(self.model.layers))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
