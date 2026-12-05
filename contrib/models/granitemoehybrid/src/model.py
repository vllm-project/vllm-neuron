# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GraniteMoeHybrid BF16 Implementation
====================================

GraniteMoeHybrid on the Neuron native backend. The model mixes Mamba-2 mixer
layers and NoPE GQA attention layers. Each layer also has a top-k MoE block
and a shared dense MLP.

Supported parallelism: TP (attention heads, Mamba heads, expert and shared
intermediate dims), SP in prefill.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code.
  # <-- MODEL-SPECIFIC: ...    GraniteMoeHybrid-specific code.

PARALLELISM SHARDING (TP = t):
  Attention: Q heads / t, KV heads / t, o_proj input / t.
  Mamba: heads / t, x and z channels / t. B and C (one group) are replicated.
      The gated RMSNorm sums the squares over all ranks with one all-reduce.
  MoE: all experts on each rank, expert intermediate dim / t.
  Shared MLP: intermediate dim / t.

RECURRENT STATE:
  Each Mamba layer declares a ``RecurrentLayerSpec`` with two float32 states:
  conv ``[conv_dim / t, K - 1]`` and SSM ``[heads / t, d_state, head_dim]``.
  Model Runner V2 keeps one state page for each request. The layer metadata
  gives the read page, the write page and the cold flag of each request row.
  A cold row and an invalid page read zeros, and a write to the null page is
  dropped. The conv state holds bfloat16 values, so its float32 storage is
  exact.

NUMERICS:
  The weights and the activations are bfloat16, as in the HF reference loaded
  in bfloat16. float32 is used where the HF reference uses it: the RMS norm
  statistics, the router softmax, the SSD scan and its state, and the gated
  RMSNorm after the scan. The conv sums its taps in float32 and rounds to
  bfloat16 with the bias, then the SiLU runs in bfloat16, as the bfloat16 HF
  conv does. ``dt + dt_bias`` and its softplus are bfloat16, as in HF.
"""

import math

import nki.language as nl
import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    RouterActFnType,
)
from vllm_neuron.functional.recurrent_state import (
    prepare_mamba_state_cache_access,
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    RecurrentLayerSpec,
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GraniteMoeHybridConfig
from .mamba_ops import causal_conv1d_decode, causal_conv1d_prefill, ssd_scan

# Chunk length of the SSD scan in prefill. The scan applies the causal mask
# before the exp, so the chunk length does not change the fp32 range. The
# prefill pads a length that is not a multiple of the chunk with dt = 0
# tokens, which leave the state unchanged.
_SSD_PREFILL_CHUNK = 64

# The float32 dtype of both recurrent states (see the module docstring).
STATE_DTYPES = (torch.float32, torch.float32)

# MoE decode: use the all-expert kernel mode when T * top_k / E is at or above
# this value.
_ALL_EXPERT_THRESHOLD = 1.0

# Block size of the blockwise MoE prefill kernel.
_MOE_BLOCK_SIZE = 256

# The NKI decode attention reads the decode context in tiles of this many
# tokens on each logical core.
_DECODE_CONTEXT_TILE = 128


def _is_decode(attn_metadata: dict, layer_name: str) -> bool:
    md = attn_metadata[layer_name]
    return md["max_query_len"] <= md["decode_token_threshold"]


def mamba_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.mamba"


def attention_layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.self_attn"


def check_tp_size(config: GraniteMoeHybridConfig, world_size: int) -> None:
    """Refuse a TP degree that does not shard the model evenly.

    The decode path of the attention kernel needs more than one KV head on
    each rank, so ``num_key_value_heads / world_size`` must be at least 2.

    Raises:
        ValueError: A sharded size does not divide by the TP degree, or a rank
            would keep one KV head.

    Example:
        >>> check_tp_size(GraniteMoeHybridConfig(), 2)
    """
    kv_heads = config.num_key_value_heads
    sizes = {
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": kv_heads,
        "mamba_n_heads": config.mamba_n_heads,
        "mamba_expand * hidden_size": config.mamba_intermediate_size,
        "intermediate_size": config.intermediate_size,
        "shared_intermediate_size": config.shared_intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in sizes.items():
        if value % world_size != 0:
            raise ValueError(
                f"GraniteMoeHybrid {name}={value} does not divide by the TP size "
                f"{world_size}. Use a TP size that divides {value}."
            )
    if kv_heads // world_size < 2:
        raise ValueError(
            f"TP {world_size} gives {kv_heads // world_size} KV head on each rank. "
            "GraniteMoeHybrid on Neuron needs at least 2 KV heads on each rank. "
            f"Use a TP size of {kv_heads // 2} or less."
        )


def check_decode_context(s_prior: int, block_size: int, lnc: int | None = None) -> None:
    """Refuse a decode context that the NKI decode attention cannot tile.

    The decode context is the block-table width times the block size. The
    decode kernel splits it over the logical cores in 128-token tiles, so it
    must be a multiple of ``128 * LNC``. Model Runner V2 makes the attention
    block a multiple of the requested ``--block-size`` that holds one Mamba
    state page. With the default block, the pinned checkpoint gets an
    800-token block, so a 2,048-token model length gives a 2,400-token
    context. A requested block that is a multiple of ``128 * LNC`` always
    gives a valid context.

    Args:
        s_prior: The decode context in tokens.
        block_size: The attention block size in tokens.
        lnc: The logical NeuronCore degree. None reads the process degree.

    Raises:
        ValueError: The context is not a multiple of ``128 * LNC``.

    Example:
        >>> check_decode_context(2048, 1024, lnc=2)
    """
    if lnc is None:
        lnc = get_logical_nc_config()
    multiple = _DECODE_CONTEXT_TILE * lnc
    if s_prior % multiple:
        raise ValueError(
            f"The decode context is {s_prior} tokens ({s_prior // block_size} "
            f"blocks of {block_size} tokens). The NKI decode attention at LNC "
            f"{lnc} needs a multiple of {multiple} tokens. Set --block-size to "
            f"a multiple of {multiple}, for example 1024."
        )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: standard RMSNorm (no mean subtraction, no bias)
# =============================================================================


class GraniteMoeHybridRMSNorm(nn.Module):
    """HF ``GraniteMoeHybridRMSNorm``: fp32 statistics, then the weight in bf16."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * h.to(hidden_states.dtype)


# =============================================================================
# Section 2: Attention (NoPE GQA)
# =============================================================================


class GraniteMoeHybridAttention(nn.Module):
    """GQA attention without position embedding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather (SP) -> QKV proj -> flash attention -> O proj ->
      reduce-scatter.
    - Decode: fused decode kernel, then all-reduce.

    <-- MODEL-SPECIFIC:
    - NoPE. Prefill does no rotation. Decode gives cos=1 and sin=0 to the
      kernel, which is the identity rotation.
    - Softmax scale is ``attention_multiplier``, not ``head_dim ** -0.5``.
    """

    def __init__(self, config: GraniteMoeHybridConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = attention_layer_name(layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # <-- MODEL-SPECIFIC: scale from the config
        self.scaling = config.attention_multiplier

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        # The factory accepts only TP degrees that keep more than one KV head
        # on each rank (see the decode kernel path below).
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size
        self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # The model runner binds the caches with bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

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
                shard_size=o_proj_in_features,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        if _is_decode(attn_metadata, self.layer_name):
            return self.forward_decode(hidden_states, positions, attn_metadata)
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, attn_metadata)

    def forward_prefill(
        self, hidden_states: torch.Tensor, attn_metadata: dict
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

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
        # <-- MODEL-SPECIFIC: NoPE. No rotation.

        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]

        # >>> PARALLELISM: per-rank KV cache write. Pad slots go to the null block.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_put = block_indices.repeat(nkh)
        position_put = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (block_put, head_indices, position_put),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_put, head_indices, position_put),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        # A prompt prefills in one step (the factory rejects chunked and
        # segmented prefill), so the prompt tokens are the whole context.
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [Nh, Dh, T]

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        max_blocks_per_seq = md["max_blocks_per_seq"]
        block_table = md["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size ({B})."
        )
        nkh = self.num_key_value_heads_per_rank
        # The factory accepts only TP degrees that keep more than one KV head
        # on each rank, so the decode kernel uses its per-head GQA path.
        assert nkh > 1, (
            f"KV heads per rank is {nkh}. This model supports only TP degrees "
            "that keep more than one KV head on each rank."
        )

        hidden_states = hidden_states.to(self.dtype)
        if not can_run_kernel(hidden_states):
            output = self._forward_decode_torch(hidden_states, positions, md)
            # >>> PARALLELISM: TP all-reduce <<<
            if self.world_size > 1:
                output = self.tp_group.all_reduce(output)
            return output

        X = hidden_states.view(B, S_decode, hidden)
        half_d = self.head_dim // 2
        # <-- MODEL-SPECIFIC: NoPE. cos=1 and sin=0 give the identity rotation.
        cos_kernel = torch.ones(
            half_d, B, S_decode, dtype=self.dtype, device=hidden_states.device
        )
        sin_kernel = torch.zeros(
            half_d, B, S_decode, dtype=self.dtype, device=hidden_states.device
        )

        s_prior = max_blocks_per_seq * block_size
        check_decode_context(s_prior, block_size)
        # The kernel folds the KV heads into the batch. kv_heads gives the mask
        # the same folded geometry, so both use the same block length.
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=s_prior,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )
        active_blocks_table = build_per_head_block_table(block_table, nkh).to(
            torch.int32
        )

        output, K_new, V_new = NF.attention_decode(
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
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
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

        # >>> PARALLELISM: TP all-reduce after the decode kernel <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output.reshape(tokens, hidden)

    def _forward_decode_torch(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, md: dict
    ) -> torch.Tensor:
        """Run the decode attention in torch, for CPU mode without NKI kernels.

        The torch fallback of ``NF.attention_decode`` does not take the
        per-head block table that more than one KV head on a rank needs. This
        path computes the same attention: it writes the new K/V into the paged
        cache, reads the context of each request through its block table and
        masks each key after the query position. The softmax is fp32, as in
        the HF eager attention.

        Returns:
            ``[T, H]`` partial output of this rank.
        """
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S = tokens // B
        nkh, nqh, hd = (
            self.num_key_value_heads_per_rank,
            self.num_attention_heads_per_rank,
            self.head_dim,
        )

        qkv = hidden_states @ self.qkv_proj_weight
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # >>> PARALLELISM: per-rank KV cache write. Pad slots go to the null block.
        blocks, offsets = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        heads = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(tokens)
        index = (blocks.repeat(nkh), heads, offsets.repeat(nkh))
        self.k_cache.index_put_(
            index, k.view(tokens, nkh, hd).transpose(0, 1).reshape(-1, hd)
        )
        self.v_cache.index_put_(
            index, v.view(tokens, nkh, hd).transpose(0, 1).reshape(-1, hd)
        )

        # Read the context of each request. A pad entry (-1) reads the null
        # block. The mask hides each key after the query position.
        safe = block_table.clamp(min=0).to(torch.long)  # [B, nb]
        ctx = safe.shape[1] * block_size
        keys = self.k_cache[safe].permute(0, 2, 1, 3, 4).reshape(B, nkh, ctx, hd)
        values = self.v_cache[safe].permute(0, 2, 1, 3, 4).reshape(B, nkh, ctx, hd)
        keys = keys.repeat_interleave(self.num_key_value_groups, dim=1)
        values = values.repeat_interleave(self.num_key_value_groups, dim=1)

        q = q.view(B, S, nqh, hd).transpose(1, 2)  # [B, nqh, S, hd]
        scores = torch.matmul(q, keys.transpose(-1, -2)).float() * self.scaling
        key_pos = torch.arange(ctx, device=hidden_states.device)
        visible = key_pos.view(1, 1, 1, ctx) <= positions.view(B, 1, S, 1)
        scores = scores.masked_fill(~visible, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(self.dtype)
        attn = torch.matmul(probs, values)  # [B, nqh, S, hd]
        attn = attn.transpose(1, 2).reshape(tokens, nqh * hd)
        return attn @ self.o_proj_weight


# =============================================================================
# Section 3: Mamba-2 mixer
# =============================================================================


def _project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply ``[T, K]`` by ``[K, N]`` with the NKI projection of ``NF.o_proj``.

    ``NF.o_proj`` accepts a general ``[B, S, K]`` input. Its kernel computes
    in fp32 PSUM and gives the output in the input dtype, as ``torch.matmul``
    does for a bf16 input.
    """
    return NF.o_proj(x.unsqueeze(0), weight, None)[0]


class GraniteMoeHybridMamba(nn.Module):
    """Mamba-2 mixer with one B/C group.

    Pipeline: in_proj -> split (z, xBC, dt) -> causal conv + SiLU on xBC ->
    SSD scan -> gated RMSNorm with z -> out_proj.

    >>> PARALLELISM: TP <<<
    - Heads, x channels and z channels are sharded. B and C are replicated.
    - The gated RMSNorm normalizes over the full intermediate dim, so the
      sum of squares is all-reduced.
    - Prefill: all-gather (SP) at the start, reduce-scatter at the end.
    - Decode: all-reduce at the end.

    The runner forward adapter finds this module by ``state_cache_bases``.
    """

    def __init__(self, config: GraniteMoeHybridConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.name = mamba_layer_name(layer_idx)
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        tp = self.world_size
        self.intermediate_size = config.mamba_intermediate_size
        self.num_heads = config.mamba_n_heads
        self.head_dim = config.mamba_d_head
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.group_size = config.mamba_n_groups * config.mamba_d_state
        self.eps = config.rms_norm_eps

        if self.num_heads % tp != 0 or self.intermediate_size % tp != 0:
            raise ValueError(
                f"Mamba heads ({self.num_heads}) and the intermediate size "
                f"({self.intermediate_size}) must divide by the TP degree ({tp}). "
                "Use a TP degree that divides both values."
            )
        self.heads_per_rank = self.num_heads // tp
        self.inter_per_rank = self.intermediate_size // tp
        self.conv_dim_per_rank = self.inter_per_rank + 2 * self.group_size
        self.proj_width = (
            self.inter_per_rank + self.conv_dim_per_rank + (self.heads_per_rank)
        )

        # Store in_proj transposed: [H, z | x | B | C | dt] for this rank.
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.proj_width, dtype=self.dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, self.d_conv, dtype=self.dtype)
        )
        self.conv1d_bias = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: the SSM scalars keep the checkpoint dtype. The
        # scan reads them in fp32.
        self.A_log = nn.Parameter(torch.empty(self.heads_per_rank, dtype=self.dtype))
        self.D = nn.Parameter(torch.empty(self.heads_per_rank, dtype=self.dtype))
        self.dt_bias = nn.Parameter(torch.empty(self.heads_per_rank, dtype=self.dtype))
        self.norm_weight = nn.Parameter(
            torch.empty(self.inter_per_rank, dtype=self.dtype)
        )
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.inter_per_rank, self.hidden_size, dtype=self.dtype)
        )

        # The states of this rank, in page order: conv, then SSM.
        self.state_shapes = config.mamba_state_shapes(tp)
        self.state_dtypes = STATE_DTYPES
        # bind_kv_cache sets the carrier bases and the static view layout.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        inter = self.intermediate_size
        il = self.inter_per_rank
        gs = self.group_size
        hl = self.heads_per_rank

        def in_proj_transform(slices, rank):
            s = slices[0]  # [2I + 2gs + nh, H]
            rows = [
                s[rank * il : (rank + 1) * il],  # z
                s[inter + rank * il : inter + (rank + 1) * il],  # x
                s[2 * inter : 2 * inter + 2 * gs],  # B, C
                s[
                    2 * inter + 2 * gs + rank * hl : 2 * inter
                    + 2 * gs
                    + (rank + 1) * hl
                ],
            ]
            return torch.cat(rows, dim=0).t()

        def conv_rows(s, rank):
            return torch.cat(
                [s[rank * il : (rank + 1) * il], s[inter : inter + 2 * gs]], dim=0
            )

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform)
        )
        set_weight_loader(
            self.conv1d_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: conv_rows(slices[0], rank).reshape(
                    self.conv_dim_per_rank, self.d_conv
                )
            ),
        )
        set_weight_loader(
            self.conv1d_bias,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: conv_rows(slices[0], rank)
            ),
        )
        head_loader = sharding_weight_loader(
            shard_dim=0, shard_size=hl, num_shards=self.world_size
        )
        for param in (self.A_log, self.D, self.dt_bias):
            set_weight_loader(param, head_loader)
        set_weight_loader(
            self.norm_weight,
            sharding_weight_loader(
                shard_dim=0, shard_size=il, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=il,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def recurrent_layer_spec(self) -> RecurrentLayerSpec:
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

        return RecurrentLayerSpec(
            name=self.name,
            state_shapes=self.state_shapes,
            state_dtypes=self.state_dtypes,
            state_names=("conv", "ssm"),
            state_backend_type=MambaAttentionBackendEnum.MAMBA2,
        )

    # -- Shared pieces --------------------------------------------------------

    def _split_proj(self, proj: torch.Tensor):
        z, xbc, dt = torch.split(
            proj,
            [self.inter_per_rank, self.conv_dim_per_rank, self.heads_per_rank],
            dim=-1,
        )
        return z, xbc, dt

    def _dt(self, dt: torch.Tensor) -> torch.Tensor:
        """Return ``softplus(dt + dt_bias)`` in fp32, rounded to bf16 as in HF."""
        return F.softplus(dt + self.dt_bias.to(dt.dtype)).float()

    def _gated_norm_out(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Apply the gated RMSNorm over the full intermediate dim and out_proj.

        Args:
            y: ``[T, inter_per_rank]`` SSD output (fp32).
            z: ``[T, inter_per_rank]`` gate.

        Returns:
            ``[T, H]`` partial sum of this rank.
        """
        g = y.float() * F.silu(z.float())
        sumsq = (g * g).sum(dim=-1, keepdim=True)
        # >>> PARALLELISM: the norm spans all ranks <<<
        if self.world_size > 1:
            sumsq = self.tp_group.all_reduce(sumsq)
        g = g * torch.rsqrt(sumsq / self.intermediate_size + self.eps)
        g = (self.norm_weight.float() * g).to(self.dtype)
        return _project(g, self.out_proj_weight)

    def _split_xbc(self, xbc: torch.Tensor):
        """Split ``[T, conv_dim]`` into x ``[T, heads, hd]``, B and C ``[T, ds]``."""
        x, b, c = torch.split(
            xbc, [self.inter_per_rank, self.group_size, self.group_size], dim=-1
        )
        return x.reshape(-1, self.heads_per_rank, self.head_dim), b, c

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.name]
        is_decode = _is_decode(attn_metadata, self.name)
        if not self.state_cache_bases:
            raise RuntimeError(
                f"The state cache of {self.name} is not bound. Call bind_kv_cache()."
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # A cold row (a new request) and an invalid page read zeros.
        conv_state, ssm_state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_read_page_ids"],
            cold=meta["recurrent_state_cold"],
        )
        if is_decode:
            out, conv_state, ssm_state = self.forward_decode(
                hidden_states, conv_state, ssm_state
            )
        else:
            out, conv_state, ssm_state = self.forward_prefill(
                hidden_states, positions, conv_state, ssm_state
            )
        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"],
            [conv_state, ssm_state],
        )

        # >>> PARALLELISM: Reduce-scatter (prefill) or all-reduce (decode) <<<
        if self.world_size > 1:
            if is_decode:
                out = self.tp_group.all_reduce(out)
            else:
                out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the mixer over the one prefill request of the step.

        A prefill step has one request row. Pad tokens follow the last real
        token. A pad token gets ``dt = 0``, so it does not change the SSM
        state.

        Args:
            hidden_states: ``[T, H]`` tokens of the request.
            positions: ``[T]`` positions. Pad tokens have position 0.
            conv_state: ``[1, C, K - 1]`` fp32 conv state.
            ssm_state: ``[1, heads, d_state, head_dim]`` fp32 SSM state.

        Returns:
            ``[T, H]`` partial output of this rank, and the new conv and SSM
            states in the read shapes.
        """
        if conv_state.shape[0] != 1:
            raise ValueError(
                f"A prefill step has {conv_state.shape[0]} request rows. The "
                "Mamba mixer prefills one request in each step."
            )
        device = hidden_states.device
        T = hidden_states.shape[0]
        km1 = self.d_conv - 1

        proj = _project(hidden_states.to(self.dtype), self.in_proj_weight)
        z, xbc, dt = self._split_proj(proj)

        last_real = torch.argmax(positions)
        token_idx = torch.arange(T, device=device)
        valid = (token_idx <= last_real).to(torch.float32)  # [T]

        # -- Causal conv with the history of the request ----------------------
        x_ext = torch.cat([conv_state[0].to(xbc.dtype), xbc.t()], dim=1)  # [C, K-1+T]
        conv_out = causal_conv1d_prefill(x_ext, self.conv1d_weight, self.conv1d_bias)
        xbc_act = F.silu(conv_out.to(self.dtype)).t()  # [T, C]

        # The new conv state is the last K-1 inputs up to the last real token.
        # Columns last_real+1 .. last_real+K-1 of x_ext hold these inputs.
        col_idx = last_real + 1 + torch.arange(km1, device=device)
        new_conv = torch.index_select(x_ext, 1, col_idx).unsqueeze(0)

        # -- SSD scan ---------------------------------------------------------
        x, b, c = self._split_xbc(xbc_act)  # [T, h, hd], [T, ds], [T, ds]
        dt = self._dt(dt) * valid.unsqueeze(-1)
        A = -torch.exp(self.A_log.float())

        t_pad = int(math.ceil(T / _SSD_PREFILL_CHUNK)) * _SSD_PREFILL_CHUNK
        pad = t_pad - T
        x_s = F.pad(x.float().permute(1, 0, 2), (0, 0, 0, pad)).unsqueeze(0)
        dt_s = F.pad(dt.t(), (0, pad)).unsqueeze(0)  # [1, h, Tp]
        b_s = F.pad(b.float(), (0, 0, 0, pad)).unsqueeze(0)  # [1, Tp, ds]
        c_s = F.pad(c.float(), (0, 0, 0, pad)).unsqueeze(0)
        y, new_ssm = ssd_scan(
            x_s.contiguous(),
            dt_s.contiguous(),
            A,
            b_s.contiguous(),
            c_s.contiguous(),
            self.D.float(),
            ssm_state.contiguous(),
            chunk_size=_SSD_PREFILL_CHUNK,
        )
        y = y[0, :, :T].permute(1, 0, 2).reshape(T, self.inter_per_rank)

        return self._gated_norm_out(y, z), new_conv, new_ssm

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one recurrence step for each request row of the decode batch.

        Args:
            hidden_states: ``[B, H]``, one token for each request row.
            conv_state: ``[B, C, K - 1]`` fp32 conv state.
            ssm_state: ``[B, heads, d_state, head_dim]`` fp32 SSM state.

        Returns:
            ``[B, H]`` partial output of this rank, and the new conv and SSM
            states.
        """
        B = conv_state.shape[0]
        tokens = hidden_states.shape[0]
        if tokens != B:
            raise ValueError(
                f"Decode has {tokens} tokens for {B} requests. The Mamba mixer "
                "supports one decode token for each request. Disable "
                "speculative decoding for this model."
            )

        proj = _project(hidden_states.to(self.dtype), self.in_proj_weight)
        z, xbc, dt = self._split_proj(proj)

        window = torch.cat(
            [conv_state.transpose(1, 2).to(xbc.dtype), xbc.unsqueeze(1)], dim=1
        )  # [B, K, C]
        conv_out = causal_conv1d_decode(window, self.conv1d_weight, self.conv1d_bias)
        xbc_act = F.silu(conv_out.to(self.dtype))  # [B, C]
        new_conv = window[:, 1:].transpose(1, 2)  # [B, C, K-1]

        x, b, c = self._split_xbc(xbc_act)
        dt = self._dt(dt)  # [B, h]
        A = -torch.exp(self.A_log.float())
        y, new_ssm = ssd_scan(
            x.float().unsqueeze(2).contiguous(),  # [B, h, 1, hd]
            dt.unsqueeze(-1).contiguous(),  # [B, h, 1]
            A,
            b.float().unsqueeze(1).contiguous(),  # [B, 1, ds]
            c.float().unsqueeze(1).contiguous(),
            self.D.float(),
            ssm_state.contiguous(),
            chunk_size=1,
        )
        y = y[:, :, 0].reshape(B, self.inter_per_rank)

        return self._gated_norm_out(y, z), new_conv, new_ssm


# =============================================================================
# Section 4: MoE block + shared MLP
# =============================================================================


class GraniteMoeHybridMoE(nn.Module):
    """Top-k MoE block and shared dense MLP after the post-mixer RMSNorm.

    The routing is a linear router, then top-k, then softmax over the top-k
    logits. Each expert is a SiLU gated MLP.

    >>> PARALLELISM: TP <<<
    - Each rank holds all experts with the intermediate dim sharded.
    - The MoE and shared partial sums are added, then one collective
      combines them (reduce-scatter in prefill, all-reduce in decode).
    """

    def __init__(
        self,
        config: GraniteMoeHybridConfig,
        layer_idx: int,
        metadata_layer_name: str,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.metadata_layer_name = metadata_layer_name
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        tp = self.world_size

        self.expert_inter = config.intermediate_size
        self.shared_inter = config.shared_intermediate_size
        if self.expert_inter % tp != 0 or self.shared_inter % tp != 0:
            raise ValueError(
                f"Expert intermediate size ({self.expert_inter}) and shared "
                f"intermediate size ({self.shared_inter}) must divide by the TP "
                f"degree ({tp}). Use a TP degree that divides both values."
            )
        self.expert_inter_per_rank = self.expert_inter // tp
        self.shared_inter_per_rank = self.shared_inter // tp

        self.post_attention_layernorm = GraniteMoeHybridRMSNorm(
            config.hidden_size, config.rms_norm_eps, self.dtype
        )
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=self.dtype)
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                2,
                self.expert_inter_per_rank,
                dtype=self.dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.expert_inter_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )
        self.shared_gate_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.shared_inter_per_rank, dtype=self.dtype)
        )
        self.shared_up_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.shared_inter_per_rank, dtype=self.dtype)
        )
        self.shared_down_weight = nn.Parameter(
            torch.empty(self.shared_inter_per_rank, self.hidden_size, dtype=self.dtype)
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        ie = self.expert_inter
        il = self.expert_inter_per_rank
        si = self.shared_inter
        sl = self.shared_inter_per_rank

        def gate_up_transform(slices, rank):
            s = slices[0]  # [E, 2*Ie, H]; gate rows first, then up rows
            gate = s[:, rank * il : (rank + 1) * il, :]
            up = s[:, ie + rank * il : ie + (rank + 1) * il, :]
            return torch.stack([gate, up], dim=1).permute(0, 3, 1, 2)  # [E,H,2,Il]

        def down_transform(slices, rank):
            s = slices[0]  # [E, H, Ie]
            return s[:, :, rank * il : (rank + 1) * il].transpose(1, 2)  # [E,Il,H]

        set_weight_loader(
            self.gate_up_proj_weight,
            SafetensorsWeightLoader(transform=gate_up_transform),
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_transform)
        )
        set_weight_loader(
            self.shared_gate_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: slices[0][
                    rank * sl : (rank + 1) * sl
                ].t()
            ),
        )
        set_weight_loader(
            self.shared_up_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: slices[0][
                    si + rank * sl : si + (rank + 1) * sl
                ].t()
            ),
        )
        set_weight_loader(
            self.shared_down_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=sl,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _shared_mlp(self, normed: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: silu(gate) * up, then down
        return NF.mlp(
            normed,
            self.shared_gate_weight,
            self.shared_up_weight,
            self.shared_down_weight,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        if _is_decode(attn_metadata, self.metadata_layer_name):
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        normed = self.post_attention_layernorm(hidden_states)  # SP-local
        # <-- MODEL-SPECIFIC: linear router, top-k, softmax over the top-k
        expert_affinities = NF.router(
            hidden_states=normed,
            router_weights=self.router_weight.T,
            top_k=self.top_k,
            router_bias=None,
            activation="softmax",
            computation_dtype=torch.float32,
        )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)

        last_real = torch.argmax(positions)
        token_idx = torch.arange(positions.shape[0], device=positions.device)
        padding_mask = token_idx <= last_real

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.top_k,
            block_size=_MOE_BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )
        moe_out = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=normed,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=_MOE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        out = moe_out.reshape(normed.shape).to(self.dtype) + self._shared_mlp(normed)

        # >>> PARALLELISM: Reduce-scatter to the SP layout <<<
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        use_all_experts = (
            tokens * self.top_k / self.num_experts >= _ALL_EXPERT_THRESHOLD
        )
        rank_id = None
        if use_all_experts:
            rank_id = torch.zeros(
                (1, 1), dtype=torch.int32, device=hidden_states.device
            )
        # The kernel fuses the RMSNorm. Give it the un-normed input and gamma.
        moe_out = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=self.post_attention_layernorm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            rank_id=rank_id,
            top_k=self.top_k,
            router_bias=None,
            eps=self.eps,
            # <-- MODEL-SPECIFIC: top-k first, then softmax over the top-k
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            hidden_actual=self.hidden_size,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )
        if isinstance(moe_out, (tuple, list)):
            moe_out = moe_out[0]
        normed = self.post_attention_layernorm(hidden_states)
        out = moe_out.reshape(tokens, self.hidden_size).to(self.dtype)
        out = out + self._shared_mlp(normed)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out


# =============================================================================
# Section 5: Decoder layer
# =============================================================================


class GraniteMoeHybridDecoderLayer(nn.Module):
    """One layer: RMSNorm -> mixer -> scaled residual -> MoE -> scaled residual.

    <-- MODEL-SPECIFIC: the residual adds ``residual_multiplier * branch``.
    """

    def __init__(self, config: GraniteMoeHybridConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.residual_multiplier = config.residual_multiplier
        self.input_layernorm = GraniteMoeHybridRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        if self.layer_type == "attention":
            self.self_attn = GraniteMoeHybridAttention(config, layer_idx)
            self.mixer_name = attention_layer_name(layer_idx)
        else:
            self.mamba = GraniteMoeHybridMamba(config, layer_idx)
            self.mixer_name = mamba_layer_name(layer_idx)
        # The MoE block reads the step phase from the metadata of the mixer.
        self.block_sparse_moe = GraniteMoeHybridMoE(config, layer_idx, self.mixer_name)

    @property
    def post_attention_layernorm(self) -> GraniteMoeHybridRMSNorm:
        return self.block_sparse_moe.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "attention":
            hidden_states = self.self_attn(hidden_states, positions, attn_metadata)
        else:
            hidden_states = self.mamba(hidden_states, positions, attn_metadata)
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.block_sparse_moe(hidden_states, positions, attn_metadata)
        hidden_states = residual + hidden_states * self.residual_multiplier
        return hidden_states


# =============================================================================
# Section 6: Backbone
# =============================================================================


class GraniteMoeHybridModel(nn.Module):
    """Embedding, layer stack and final norm.

    >>> PARALLELISM: SP in prefill. The embedding scatters the tokens, and the
    final all-gather gives the full sequence. <<<
    """

    def __init__(self, config: GraniteMoeHybridConfig):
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
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [
                GraniteMoeHybridDecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        # Each layer has metadata with the step phase. Read it from layer 0.
        self.metadata_layer_name = self.layers[0].mixer_name
        self.norm = GraniteMoeHybridRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = not _is_decode(attn_metadata, self.metadata_layer_name)
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        # <-- MODEL-SPECIFIC: embedding multiplier
        hidden_states = hidden_states * self.config.embedding_multiplier

        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, attn_metadata)

        hidden_states = self.norm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: Causal LM
# =============================================================================


class GraniteMoeHybridForCausalLM(nn.Module):
    """GraniteMoeHybrid with a column-parallel LM head and the sampler.

    <-- MODEL-SPECIFIC: tied embeddings; logits are divided by
    ``logits_scaling``.
    """

    def __init__(self, config: GraniteMoeHybridConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)

        self.model = GraniteMoeHybridModel(config)
        self.metadata_layer_name = self.model.metadata_layer_name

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
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "Input embeddings are not supported. Give input_ids instead."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decoding is not supported for GraniteMoeHybrid. "
                "Remove the speculative config."
            )
        unsupported = sorted(
            name for name, value in kwargs.items() if value is not None
        )
        if unsupported:
            raise ValueError(
                f"GraniteMoeHybrid on Neuron does not support the inputs "
                f"{unsupported}. Remove the features that give them (for "
                "example LoRA or prompt embeddings)."
            )
        positions = positions.to(torch.int32)
        is_prefill = not _is_decode(attn_metadata, self.metadata_layer_name)
        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than world_size "
                f"({self.world_size}) and divide by it for SP."
            )

        hidden_states = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)

        # <-- MODEL-SPECIFIC: logits scaling
        logits = self.lm_head(hidden_states) / self.config.logits_scaling

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None):
        return cls(GraniteMoeHybridConfig.from_configs(hf_config, neuron_config))

    # -- KV cache and recurrent state -----------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare a K/V cache for each attention layer and a state for each Mamba layer."""
        layers: list = []
        for i, layer in enumerate(self.model.layers):
            if layer.layer_type == "attention":
                attn = layer.self_attn
                layers.append(
                    LayerSpec(
                        name=attention_layer_name(i),
                        num_kv_heads=attn.num_key_value_heads_per_rank,
                        head_size=attn.head_dim,
                        dtype=attn.dtype,
                    )
                )
            else:
                layers.append(layer.mamba.recurrent_layer_spec())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches of the attention layers and the Mamba state views."""
        for layer in self.model.layers:
            name = layer.mixer_name
            views = kv_caches.get(name)
            if views is None:
                raise KeyError(
                    f"The cache of layer {name} is not initialized. Check that "
                    "get_kv_spec declares this layer."
                )
            if layer.layer_type == "attention":
                attn = layer.self_attn
                if len(views) != 2:
                    raise ValueError(
                        f"Layer {name} needs a K and a V cache, but got "
                        f"{len(views)} tensors."
                    )
                if views[0].dtype != attn.dtype:
                    raise ValueError(
                        f"The KV cache of {name} is {views[0].dtype}. "
                        f"GraniteMoeHybrid on Neuron needs {attn.dtype}. Leave "
                        "--kv-cache-dtype unset."
                    )
                attn.k_cache, attn.v_cache = views[0], views[1]
                continue
            mixer = layer.mamba
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The state cache of {name} has {len(views)} views. It needs "
                    f"{len(mixer.state_shapes)}."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {name} has the shape "
                        f"{tuple(view.shape[1:])} and the dtype {view.dtype}. It "
                        f"needs {tuple(shape)} and {dtype}. Use the same TP "
                        "degree for the state and the model."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from a parameter name to its checkpoint key(s).

        A parameter that is not in the map uses its own name as the key.
        """
        mappings: dict[str, str | list[str]] = {}
        for i, layer in enumerate(self.model.layers):
            p = f"model.layers.{i}"
            if layer.layer_type == "attention":
                mappings[f"{p}.self_attn.qkv_proj_weight"] = [
                    f"{p}.self_attn.q_proj.weight",
                    f"{p}.self_attn.k_proj.weight",
                    f"{p}.self_attn.v_proj.weight",
                ]
                mappings[f"{p}.self_attn.o_proj_weight"] = (
                    f"{p}.self_attn.o_proj.weight"
                )
            else:
                m = f"{p}.mamba"
                mappings[f"{m}.in_proj_weight"] = f"{m}.in_proj.weight"
                mappings[f"{m}.conv1d_weight"] = f"{m}.conv1d.weight"
                mappings[f"{m}.conv1d_bias"] = f"{m}.conv1d.bias"
                mappings[f"{m}.norm_weight"] = f"{m}.norm.weight"
                mappings[f"{m}.out_proj_weight"] = f"{m}.out_proj.weight"
            moe = f"{p}.block_sparse_moe"
            mappings[f"{moe}.post_attention_layernorm.weight"] = (
                f"{p}.post_attention_layernorm.weight"
            )
            mappings[f"{moe}.router_weight"] = f"{moe}.router.layer.weight"
            mappings[f"{moe}.gate_up_proj_weight"] = f"{moe}.input_linear.weight"
            mappings[f"{moe}.down_proj_weight"] = f"{moe}.output_linear.weight"
            mappings[f"{moe}.shared_gate_weight"] = (
                f"{p}.shared_mlp.input_linear.weight"
            )
            mappings[f"{moe}.shared_up_weight"] = f"{p}.shared_mlp.input_linear.weight"
            mappings[f"{moe}.shared_down_weight"] = (
                f"{p}.shared_mlp.output_linear.weight"
            )
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self.checkpoint_mappings(),
            device,
            strict=True,
        )
        if result.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint has {len(result.unexpected_keys)} keys that no "
                f"parameter uses, for example {sorted(result.unexpected_keys)[:5]}. "
                "Add a mapping for each checkpoint key."
            )
        self.assign_loaded_state(result.state_dict)

    def assign_loaded_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Cast each tensor to the dtype of its parameter (bf16), then assign it."""
        params = dict(self.named_parameters())
        missing = sorted(set(params) - set(state_dict))
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters have no loaded value, for example "
                f"{missing[:5]}. Check the checkpoint mappings."
            )
        cast = {
            name: tensor.to(params[name].dtype) if name in params else tensor
            for name, tensor in state_dict.items()
        }
        # The check above covers each parameter. strict=False skips the
        # buffers, which are not in the checkpoint.
        self.load_state_dict(cast, strict=False, assign=True)
