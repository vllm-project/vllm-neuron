# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
PLaMo-2 BF16 Implementation
===========================

Native Neuron implementation of PLaMo-2 (``Plamo2ForCausalLM``).

PLaMo-2 is a hybrid decoder. With ``mamba_step`` 2 the even layers have a
Mamba-2 mixer and the odd layers have an attention mixer. Each layer has a
SwiGLU MLP and four offset RMS norms: pre-mixer and pre-MLP with offset 1,
post-mixer with offset 1/5 and post-MLP with offset 1/5**1.5.

Supported parallelism: TP, SP (prefill).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code.
  # <-- MODEL-SPECIFIC: ...    PLaMo-2-specific code.

PARALLELISM SHARDING:
  Attention: Q heads sharded, the KV head replicated on each rank.
  Mamba:     Mamba heads sharded. ``bcdt_proj`` is row parallel, so its small
             ``[T, 2 * d_state + dt_dim]`` output is all-reduced: B, C and dt
             are shared by all heads.
  MLP:       intermediate dim sharded.

KERNEL ROUTING:
  Prefill attention: ``NF.qkv_proj``, ``NF.flash_attention``, ``NF.o_proj``.
  Decode attention:  ``NF.attention_decode``. PLaMo-2 has one Q/K norm weight
                     for each head, and the kernel norm has one weight for
                     all heads. The model applies the projection and the norm
                     in torch, and gives the kernel the normed ``[q | k | v]``
                     row and an identity ``W_qkv``. The kernel applies RoPE,
                     writes the KV cache, runs the attention and ``W_out``.
  MLP:               ``NF.mlp``.
  Mamba:             the torch operations of ``ssm.py``.

NUMERICS:
  The weights and the activations are bfloat16, as in the HF reference loaded
  in bfloat16. float32 is used where the HF reference uses it: the RMS norm
  statistics, the SSM state and the scan. The conv and the scan compute in
  float32 inside the operation, and the result rounds to bfloat16 at the same
  points as the HF reference (after the conv SiLU, after the ``silu(z)``
  gate). A TP partial sum adds in float32 and rounds to bfloat16 once.

STATE LAYOUT:
  Each Mamba layer declares a ``RecurrentLayerSpec`` with two float32 states:
  the conv state ``[channels, d_conv - 1]`` and the SSM state ``[heads,
  head_dim, d_state]``. Model Runner V2 keeps one state page for each request
  and gives the read page, the write page and the cold flag of each request
  row in the layer metadata. The conv state holds bfloat16 values, so its
  float32 storage is exact.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    RecurrentLayerSpec,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from .config import Plamo2Config
from .ssm import causal_depthwise_conv1d, selective_scan_decode, ssd_prefill

logger = logging.getLogger(__name__)

# <-- MODEL-SPECIFIC: HF norm offsets. The checkpoint norm weights start at 0.
PRE_NORM_OFFSET = 1.0
POST_MIXER_NORM_OFFSET = 1.0 / 5
POST_MLP_NORM_OFFSET = 1.0 / (5**1.5)
# HF applies the weightless Q/K norm with this epsilon.
QK_NORM_EPS = 1e-6


def layer_name(layer_idx: int) -> str:
    return f"layers.{layer_idx}.mixer"


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """HF ``_rms_norm`` without a weight: compute in float32, return in x.dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _is_decode(meta: dict) -> bool:
    return meta["max_query_len"] <= meta["decode_token_threshold"]


def _loader(transform, dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Return a loader that applies ``transform`` and casts to ``dtype``."""
    return SafetensorsWeightLoader(
        lambda slices, rank: transform(slices, rank).contiguous().to(dtype)
    )


def _rows(size: int, dtype: torch.dtype, transpose: bool) -> SafetensorsWeightLoader:
    """Shard dim 0 of the checkpoint tensor in blocks of ``size``.

    With ``transpose``, the parameter is the transpose of the shard.
    """

    def transform(slices, rank):
        shard = slices[0][rank * size : (rank + 1) * size]
        return shard.T if transpose else shard

    return _loader(transform, dtype)


def _cols_t(size: int, dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Shard dim 1 of a 2D checkpoint tensor, then transpose."""
    return _loader(lambda s, rank: s[0][:, rank * size : (rank + 1) * size].T, dtype)


def _full(dtype: torch.dtype) -> SafetensorsWeightLoader:
    return _loader(lambda s, rank: s[0][:], dtype)


def _sum_fp32(tp_group, x: torch.Tensor, reduce_scatter: bool) -> torch.Tensor:
    """Sum the TP partials in float32 and round to the input dtype once."""
    out = x.float()
    if reduce_scatter:
        out = tp_group.reduce_scatter(out, dim=0)
    else:
        tp_group.all_reduce(out)
    return out.to(x.dtype)


def check_tp_size(config: Plamo2Config, world_size: int) -> None:
    """Stop with a clear error when the TP size does not shard the model evenly.

    Raises:
        ValueError: The TP size does not divide a sharded size, does not fit
            the KV head count, or gives an odd Q head count on a rank.

    Example:
        >>> check_tp_size(Plamo2Config(), 8)
    """
    sizes = {
        "num_attention_heads": config.num_attention_heads,
        "mamba_num_heads": config.mamba_num_heads,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in sizes.items():
        if value % world_size != 0:
            raise ValueError(
                f"PLaMo-2 {name}={value} does not divide by the TP size "
                f"{world_size}. Use a TP size that divides {value}."
            )
    kv = config.num_key_value_heads
    if world_size % kv and kv % world_size:
        raise ValueError(
            f"num_key_value_heads={kv} and the TP size {world_size} do not divide "
            f"one another. Use a TP size that is a multiple or a divisor of {kv}."
        )
    if (config.num_attention_heads // world_size) % 2 != 0:
        raise ValueError(
            f"PLaMo-2 on Neuron needs an even count of attention heads on each "
            f"rank for the decode kernel. TP {world_size} gives "
            f"{config.num_attention_heads // world_size}. Use a smaller TP size."
        )


# =============================================================================
# Section 1: RMS normalization with an offset
# =============================================================================


class Plamo2RMSNorm(nn.Module):
    """<-- MODEL-SPECIFIC: HF PLaMo-2 RMSNorm: ``(offset + w) * rms(x)``."""

    def __init__(self, hidden_size: int, eps: float, offset: float, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.offset + self.weight) * _rms(x, self.eps)


# =============================================================================
# Section 2: Rotary position embedding
# =============================================================================


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Plamo2RotaryEmbedding(nn.Module):
    """<-- MODEL-SPECIFIC: Standard RoPE with ``rope_local_theta``."""

    def __init__(self, config: Plamo2Config):
        super().__init__()
        self.base = config.rope_local_theta
        self.head_dim = config.head_dim

    def forward(
        self, positions: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        exponent = (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
            / self.head_dim
        )
        inv_freq = 1.0 / (self.base**exponent)
        freqs = positions[:, None].float() * inv_freq[None, :]  # [T, Dh/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Dh]
        return emb.cos().to(dtype), emb.sin().to(dtype)


# =============================================================================
# Section 3: Attention mixer
# =============================================================================


class Plamo2Attention(nn.Module):
    """Attention mixer with a per-head Q/K RMS norm.

    >>> PARALLELISM: TP <<<
    - Q heads are sharded. The KV head is replicated when the KV head count
      is smaller than the TP size.
    - Prefill: all-gather -> QKV -> attention -> O proj -> reduce-scatter.
    - Decode: torch QKV and Q/K norm -> fused decode kernel -> all-reduce.
    """

    def __init__(self, config: Plamo2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.name = layer_name(layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        if self.world_size >= config.num_key_value_heads:
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // config.num_key_value_heads
        else:
            self.num_kv_heads_per_rank = config.num_key_value_heads // self.world_size
            self.num_kv_replicas = 1
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank

        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_size = self.q_size + 2 * self.kv_size
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        dtype = self.dtype
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.qkv_size, dtype=dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=dtype)
        )
        # <-- MODEL-SPECIFIC: One Q/K norm weight for each head (no offset).
        self.q_weight = nn.Parameter(
            torch.ones(self.num_heads_per_rank, self.head_dim, dtype=dtype)
        )
        self.k_weight = nn.Parameter(
            torch.ones(self.num_kv_heads_per_rank, self.head_dim, dtype=dtype)
        )

        # The runner binds the paged KV cache: [blocks, kv_heads, block, Dh].
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders(config)

    def _kv_head_start(self, rank: int) -> int:
        if self.num_kv_replicas > 1:
            return rank // self.num_kv_replicas
        return rank * self.num_kv_heads_per_rank

    def _setup_weight_loaders(self, config: Plamo2Config) -> None:
        q_size, kv_size, dh = self.q_size, self.kv_size, self.head_dim
        total_q = config.num_attention_heads * dh
        total_kv = config.num_key_value_heads * dh
        kv_heads = self.num_kv_heads_per_rank
        dtype = self.dtype

        # <-- MODEL-SPECIFIC: HF fuses Q, K and V in one [q + k + v, H] tensor.
        def qkv_transform(slices, rank):
            s = slices[0]
            kv0 = self._kv_head_start(rank) * dh
            q = s[rank * q_size : (rank + 1) * q_size, :]
            k = s[total_q + kv0 : total_q + kv0 + kv_size, :]
            v = s[total_q + total_kv + kv0 : total_q + total_kv + kv0 + kv_size, :]
            return torch.cat([q, k, v], dim=0).T

        def k_weight_transform(slices, rank):
            h0 = self._kv_head_start(rank)
            return slices[0][h0 : h0 + kv_heads, :]

        set_weight_loader(self.qkv_proj_weight, _loader(qkv_transform, dtype))
        set_weight_loader(self.k_weight, _loader(k_weight_transform, dtype))
        set_weight_loader(self.q_weight, _rows(self.num_heads_per_rank, dtype, False))
        set_weight_loader(self.o_proj_weight, _cols_t(q_size, dtype))

    def _qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """<-- MODEL-SPECIFIC: HF ``_rms_norm(q) * q_weight``. q, k: [N, T, Dh]."""
        q = _rms(q, QK_NORM_EPS) * self.q_weight[:, None, :]
        k = _rms(k, QK_NORM_EPS) * self.k_weight[:, None, :]
        return q, k

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        valid: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        del valid
        if not is_prefill:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.name]
        tokens = hidden_states.shape[0]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        q, k = self._qk_norm(q, k)
        cos, sin = position_embeddings
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # -- KV cache update. A pad slot goes to the null block. ---------------
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
        nkh = self.num_kv_heads_per_rank
        head_idx = torch.arange(
            nkh, dtype=torch.long, device=q.device
        ).repeat_interleave(slot_mapping.shape[0])
        blk = block_indices.repeat(nkh)
        pos = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (blk, head_idx, pos), k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (blk, head_idx, pos), v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

        # -- Causal attention over this prefill step ---------------------------
        # The factory keeps max_model_len within the attention window and each
        # prompt in one prefill step, so this step holds the whole context.
        k = k.repeat_interleave(self.num_kv_groups, dim=0)
        v = v.repeat_interleave(self.num_kv_groups, dim=0)
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [Nh, Dh, T]

        attn_output = NF.o_proj(
            attn_output.unsqueeze(0), self.o_proj_weight, None
        ).squeeze(0)  # [T, H] partial

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = _sum_fp32(self.tp_group, attn_output, reduce_scatter=True)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S = tokens // B
        assert tokens == B * S, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Check the decode bucket configuration."
        )
        S_ctx = meta["max_blocks_per_seq"] * block_size

        # <-- MODEL-SPECIFIC: The projection and the per-head Q/K norm run in
        # torch. The kernel gets the normed [q | k | v] row as X and an
        # identity W_qkv, which leaves the row unchanged.
        qkv = hidden_states @ self.qkv_proj_weight  # [T, qkv]
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        q, k = self._qk_norm(q, k)
        X = torch.cat(
            [
                q.transpose(0, 1).reshape(tokens, -1),
                k.transpose(0, 1).reshape(tokens, -1),
                v,
            ],
            dim=-1,
        ).view(B, S, self.qkv_size)
        W_identity = torch.eye(
            self.qkv_size, dtype=self.dtype, device=hidden_states.device
        )

        # The kernel applies RoPE from the [Dh / 2, B, S] cos and sin.
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous()
        sin_kernel = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous()

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank,
            s_active=S,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # The kernel writes K and V into the cache in place. A pad slot (-1)
        # becomes an out-of-range uint32 index, which the kernel skips.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.qkv_size,
            rmsnorm_X_enabled=False,
            W_qkv=W_identity,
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
            kv_cache_update_idx=slot_mapping.view(B, S).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        output = output.reshape(tokens, self.hidden_size)

        # >>> PARALLELISM: TP all-reduce after the decode kernel <<<
        if self.world_size > 1:
            output = _sum_fp32(self.tp_group, output, reduce_scatter=False)
        return output


# =============================================================================
# Section 4: Mamba-2 mixer
# =============================================================================


class Plamo2Mamba(nn.Module):
    """<-- MODEL-SPECIFIC: PLaMo-2 Mamba-2 mixer (one B/C group).

    >>> PARALLELISM: TP <<<
    - ``in_proj`` is column parallel on the Mamba heads. Each rank keeps
      ``mamba_num_heads / tp`` heads and their z, x, conv, dt, A and D channels.
    - ``bcdt_proj`` is row parallel. The ``[T, 2 * d_state + dt_dim]`` partial
      sum is all-reduced, because B, C and dt are shared by all heads.
    - ``out_proj`` is row parallel: reduce-scatter in prefill, all-reduce in
      decode.

    The runner forward adapter finds this module by ``state_cache_bases``.
    """

    def __init__(self, config: Plamo2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.name = layer_name(layer_idx)
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.dt_dim = config.mamba_dt_dim
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.num_heads = config.mamba_num_heads // self.world_size
        self.channels = self.num_heads * self.head_dim  # x channels of this rank
        self.bcdt_size = 2 * self.d_state + self.dt_dim

        dtype = self.dtype
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, 2 * self.channels, dtype=dtype)
        )
        self.conv_weight = nn.Parameter(
            torch.empty(self.channels, self.d_conv, dtype=dtype)
        )
        self.bcdt_proj_weight = nn.Parameter(
            torch.empty(self.channels, self.bcdt_size, dtype=dtype)
        )
        self.dt_proj_weight = nn.Parameter(
            torch.empty(self.dt_dim, self.num_heads, dtype=dtype)
        )
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=dtype))
        self.D = nn.Parameter(torch.empty(self.num_heads, dtype=dtype))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=dtype))
        self.dt_norm_weight = nn.Parameter(torch.ones(self.dt_dim, dtype=dtype))
        self.B_norm_weight = nn.Parameter(torch.ones(self.d_state, dtype=dtype))
        self.C_norm_weight = nn.Parameter(torch.ones(self.d_state, dtype=dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.channels, self.hidden_size, dtype=dtype)
        )

        # The states of this rank, in page order: conv, then SSM. Both are
        # float32 (see the module docstring).
        self.state_shapes = (
            (self.channels, self.d_conv - 1),
            (self.num_heads, self.head_dim, self.d_state),
        )
        self.state_dtypes = (torch.float32, torch.float32)
        # bind_kv_cache sets the carrier bases and the static view layout.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        dtype, channels, heads = self.dtype, self.channels, self.num_heads

        # HF in_proj rows: head h owns rows [h * 2Dh, (h + 1) * 2Dh) as [z | x],
        # so the heads of one rank are contiguous rows.
        set_weight_loader(self.in_proj_weight, _rows(2 * channels, dtype, True))
        # HF conv1d.weight is [C, 1, K].
        set_weight_loader(
            self.conv_weight,
            _loader(
                lambda s, rank: s[0][rank * channels : (rank + 1) * channels].reshape(
                    channels, -1
                ),
                dtype,
            ),
        )
        set_weight_loader(self.bcdt_proj_weight, _cols_t(channels, dtype))
        set_weight_loader(self.dt_proj_weight, _rows(heads, dtype, True))
        for p in (self.A_log, self.D, self.dt_bias):
            set_weight_loader(p, _rows(heads, dtype, False))
        for p in (self.dt_norm_weight, self.B_norm_weight, self.C_norm_weight):
            set_weight_loader(p, _full(dtype))
        set_weight_loader(self.out_proj_weight, _cols_t(channels, dtype))

    def recurrent_layer_spec(self) -> RecurrentLayerSpec:
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

        return RecurrentLayerSpec(
            name=self.name,
            state_shapes=self.state_shapes,
            state_dtypes=self.state_dtypes,
            state_names=("conv", "ssm"),
            state_backend_type=MambaAttentionBackendEnum.MAMBA2,
        )

    def _bcdt(self, x: torch.Tensor):
        """x: [T, C] -> (B [T, N], C [T, N], dt [T, heads]) in the model dtype."""
        bcdt = x @ self.bcdt_proj_weight
        # >>> PARALLELISM: Row-parallel bcdt_proj: sum the partials <<<
        if self.world_size > 1:
            bcdt = _sum_fp32(self.tp_group, bcdt, reduce_scatter=False)
        Bm, Cm, dt = torch.split(
            bcdt, [self.d_state, self.d_state, self.dt_dim], dim=-1
        )
        # <-- MODEL-SPECIFIC: HF weightless RMS norm, then the norm weight.
        dt = _rms(dt, self.eps) * self.dt_norm_weight
        Bm = _rms(Bm, self.eps) * self.B_norm_weight
        Cm = _rms(Cm, self.eps) * self.C_norm_weight
        dt = dt @ self.dt_proj_weight
        return Bm, Cm, dt

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        valid: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Run the mixer for each request row of the step.

        Args:
            valid: ``[T]`` bool mask of the real tokens. The tokens of a row
                are contiguous, and the real tokens of a row come first.
        """
        from vllm_neuron.functional.recurrent_state import (
            read_mamba_state_pages,
            write_mamba_state_pages,
        )

        del positions, position_embeddings
        # >>> PARALLELISM: All-gather from SP before the mixer <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        meta = attn_metadata[self.name]
        read_pages = meta["recurrent_state_read_page_ids"]
        rows = read_pages.shape[0]
        tokens = hidden_states.shape[0]
        seq = tokens // rows
        assert tokens == rows * seq, (
            f"The token count ({tokens}) is not a multiple of the request rows "
            f"({rows}). Each row must have the same padded length."
        )
        if not self.state_cache_bases:
            raise RuntimeError(
                f"The state cache of {self.name} is not bound. Call bind_kv_cache()."
            )

        # A cold row (a new request) and an invalid page read zeros.
        conv_state, ssm_state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            read_pages,
            cold=meta["recurrent_state_cold"],
        )

        valid_rows = valid.view(rows, seq)
        num_valid = valid_rows.to(torch.int64).sum(dim=1)

        zx = (hidden_states @ self.in_proj_weight).view(
            tokens, self.num_heads, 2 * self.head_dim
        )
        z, x = torch.split(zx, [self.head_dim, self.head_dim], dim=-1)

        # -- Causal conv: float32 inside, bfloat16 after the SiLU (as HF) ------
        x = x.reshape(rows, seq, self.channels)
        x = torch.where(valid_rows[..., None], x, torch.zeros_like(x))
        x_conv, conv_state = causal_depthwise_conv1d(
            x.transpose(1, 2), self.conv_weight, conv_state, num_valid=num_valid
        )
        x = F.silu(x_conv).transpose(1, 2).to(self.dtype)  # [rows, seq, C]
        x = x.reshape(tokens, self.channels)

        Bm, Cm, dt = self._bcdt(x)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        # A pad token keeps the state: dt = 0 and x = 0.
        mask = valid[:, None]
        dt = torch.where(mask, dt, torch.zeros_like(dt))
        x = torch.where(mask, x, torch.zeros_like(x))
        A = -torch.exp(self.A_log.float())

        if seq == 1:
            y, ssm_state = selective_scan_decode(
                x.view(rows, self.num_heads, self.head_dim),
                dt,
                A,
                Bm,
                Cm,
                self.D,
                ssm_state,
            )  # y: [rows, heads, Dh]
            y = y.reshape(tokens, self.num_heads, self.head_dim)
        else:
            y, ssm_state = ssd_prefill(
                x.view(rows, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3),
                dt.view(rows, seq, self.num_heads).transpose(1, 2),
                A,
                Bm.view(rows, seq, self.d_state),
                Cm.view(rows, seq, self.d_state),
                self.D,
                ssm_state,
            )  # y: [rows, heads, seq, Dh]
            y = y.permute(0, 2, 1, 3).reshape(tokens, self.num_heads, self.head_dim)

        # <-- MODEL-SPECIFIC: y * silu(z), rounded to the model dtype.
        y = (y * F.silu(z.float())).to(self.dtype).reshape(tokens, self.channels)
        out = y @ self.out_proj_weight  # [T, H] partial

        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"],
            [conv_state, ssm_state],
        )

        # >>> PARALLELISM: Reduce-scatter (prefill) or all-reduce (decode) <<<
        if self.world_size > 1:
            out = _sum_fp32(self.tp_group, out, reduce_scatter=is_prefill)
        return out.contiguous()


# =============================================================================
# Section 5: MLP
# =============================================================================


class Plamo2MLP(nn.Module):
    """SwiGLU MLP: ``down(silu(gate) * up)``. HF fuses gate and up in one tensor."""

    def __init__(self, config: Plamo2Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        full = config.intermediate_size
        inter = full // self.world_size
        dtype = config.torch_dtype
        H = config.hidden_size
        self.gate_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, H, dtype=dtype))

        # <-- MODEL-SPECIFIC: gate_up_proj.weight is [gate (I) | up (I), H].
        set_weight_loader(
            self.gate_proj_weight,
            _loader(lambda s, r: s[0][r * inter : (r + 1) * inter, :].T, dtype),
        )
        set_weight_loader(
            self.up_proj_weight,
            _loader(
                lambda s, r: s[0][full + r * inter : full + (r + 1) * inter, :].T,
                dtype,
            ),
        )
        set_weight_loader(self.down_proj_weight, _cols_t(inter, dtype))

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        if self.world_size > 1:
            output = _sum_fp32(self.tp_group, output, reduce_scatter=is_prefill)
        return output


# =============================================================================
# Section 6: Decoder layer and backbone
# =============================================================================


class Plamo2DecoderLayer(nn.Module):
    """<-- MODEL-SPECIFIC: HF PLaMo-2 layer with four offset norms.

    h = h + post_mixer_norm(mixer(pre_mixer_norm(h)))
    h = h + post_mlp_norm(mlp(pre_mlp_norm(h)))
    """

    def __init__(self, config: Plamo2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mamba = config.is_mamba(layer_idx)
        H, eps, dtype = config.hidden_size, config.rms_norm_eps, config.torch_dtype
        self.mixer = (
            Plamo2Mamba(config, layer_idx)
            if self.is_mamba
            else Plamo2Attention(config, layer_idx)
        )
        self.mlp = Plamo2MLP(config)
        self.pre_mixer_norm = Plamo2RMSNorm(H, eps, PRE_NORM_OFFSET, dtype)
        self.post_mixer_norm = Plamo2RMSNorm(H, eps, POST_MIXER_NORM_OFFSET, dtype)
        self.pre_mlp_norm = Plamo2RMSNorm(H, eps, PRE_NORM_OFFSET, dtype)
        self.post_mlp_norm = Plamo2RMSNorm(H, eps, POST_MLP_NORM_OFFSET, dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        valid: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.mixer(
            self.pre_mixer_norm(hidden_states),
            positions,
            position_embeddings,
            valid,
            attn_metadata,
            is_prefill,
        )
        hidden_states = residual + self.post_mixer_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.mlp(self.pre_mlp_norm(hidden_states), is_prefill)
        return residual + self.post_mlp_norm(hidden_states)


class Plamo2Model(nn.Module):
    """PLaMo-2 backbone. >>> PARALLELISM: SP in prefill <<<"""

    def __init__(self, config: Plamo2Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.first_attention_layer = layer_name(config.attention_layer_indices[0])

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [Plamo2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Plamo2RMSNorm(
            config.hidden_size, config.rms_norm_eps, PRE_NORM_OFFSET, config.torch_dtype
        )
        self.rotary_emb = Plamo2RotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            _rows(self.embed_tokens.vocab_size_per_rank, config.torch_dtype, False),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # A real token has a cache slot outside the null block 0. A pad token
        # has slot 0 or -1.
        attn_meta = attn_metadata[self.first_attention_layer]
        valid = attn_meta["slot_mapping"] >= attn_meta["block_size"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                valid,
                attn_metadata,
                is_prefill,
            )
        hidden_states = self.norm(hidden_states)
        # >>> PARALLELISM: SP - all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: Language model head
# =============================================================================


class Plamo2ForCausalLM(nn.Module):
    """PLaMo-2 with a column-parallel LM head (tied to the embedding)."""

    def __init__(self, config: Plamo2Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)
        self.model = Plamo2Model(config)

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        self._gather_logits = neuron_config is not None and (
            neuron_config.max_logprobs != 0
            or neuron_config.debug_logits_dir is not None
        )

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
            _rows(config.vocab_size // self.world_size, config.torch_dtype, False),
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "PLaMo-2 on Neuron does not support inputs_embeds. Give input_ids."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "PLaMo-2 on Neuron does not support speculative decoding. "
                "Disable speculation."
            )

        positions = positions.to(torch.int32)
        is_prefill = not _is_decode(attn_metadata[self.model.first_attention_layer])

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length ({T}) must be larger than the TP size "
                f"({self.world_size}) and divide by it for sequence parallelism."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata, is_prefill, rank=rank
        )
        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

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
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(Plamo2Config.from_configs(hf_config, neuron_config))

    # -- KV cache and recurrent state -----------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare a K/V cache for each attention layer and a state for each Mamba layer."""
        layers: list = []
        for layer in self.model.layers:
            mixer = layer.mixer
            if layer.is_mamba:
                layers.append(mixer.recurrent_layer_spec())
            else:
                layers.append(
                    LayerSpec(
                        name=mixer.name,
                        num_kv_heads=mixer.num_kv_heads_per_rank,
                        head_size=mixer.head_dim,
                        dtype=mixer.dtype,
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches of the attention layers and the Mamba state views."""
        from vllm_neuron.functional.recurrent_state import (
            prepare_mamba_state_cache_access,
        )

        for layer in self.model.layers:
            mixer = layer.mixer
            views = kv_caches.get(mixer.name)
            if views is None:
                raise KeyError(
                    f"The cache of layer {mixer.name} is not initialized. Check "
                    "that get_kv_spec declares this layer."
                )
            if not layer.is_mamba:
                if len(views) != 2:
                    raise ValueError(
                        f"Layer {mixer.name} needs a K and a V cache, but got "
                        f"{len(views)} tensors."
                    )
                if views[0].dtype != mixer.dtype:
                    raise ValueError(
                        f"The KV cache of {mixer.name} is {views[0].dtype}. "
                        f"PLaMo-2 on Neuron needs {mixer.dtype}. Leave "
                        "--kv-cache-dtype unset."
                    )
                mixer.k_cache, mixer.v_cache = views[0], views[1]
                continue
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The state cache of {mixer.name} has {len(views)} views. "
                    f"It needs {len(mixer.state_shapes)}."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {mixer.name} has the shape "
                        f"{tuple(view.shape[1:])} and the dtype {view.dtype}. "
                        f"It needs {tuple(shape)} and {dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # -- Weight loading -------------------------------------------------------

    def weight_mappings(self) -> dict[str, str]:
        """Return the map from each model parameter to its checkpoint key."""
        mappings = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.norm.weight": "model.norm.weight",
            # <-- MODEL-SPECIFIC: The LM head is tied to the embedding.
            "lm_head.weight": "model.embed_tokens.weight",
        }
        for i, layer in enumerate(self.model.layers):
            p = f"model.layers.{i}"
            c = f"model.layers.layers.{i}"
            for norm in (
                "pre_mixer_norm",
                "post_mixer_norm",
                "pre_mlp_norm",
                "post_mlp_norm",
            ):
                mappings[f"{p}.{norm}.weight"] = f"{c}.{norm}.weight"
            mappings[f"{p}.mlp.gate_proj_weight"] = f"{c}.mlp.gate_up_proj.weight"
            mappings[f"{p}.mlp.up_proj_weight"] = f"{c}.mlp.gate_up_proj.weight"
            mappings[f"{p}.mlp.down_proj_weight"] = f"{c}.mlp.down_proj.weight"
            if layer.is_mamba:
                names = {
                    "in_proj_weight": "in_proj.weight",
                    "conv_weight": "conv1d.weight",
                    "bcdt_proj_weight": "bcdt_proj.weight",
                    "dt_proj_weight": "dt_proj.weight",
                    "A_log": "A_log",
                    "D": "D",
                    "dt_bias": "dt_bias",
                    "dt_norm_weight": "dt_norm_weight",
                    "B_norm_weight": "B_norm_weight",
                    "C_norm_weight": "C_norm_weight",
                    "out_proj_weight": "out_proj.weight",
                }
            else:
                names = {
                    "qkv_proj_weight": "qkv_proj.weight",
                    "q_weight": "q_weight",
                    "k_weight": "k_weight",
                    "o_proj_weight": "o_proj.weight",
                }
            for param, key in names.items():
                mappings[f"{p}.mixer.{param}"] = f"{c}.mixer.{key}"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of this rank. Every weight becomes bfloat16."""
        mappings = self.weight_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict
        missing = sorted(set(mappings) - set(rank_sharded))
        if missing:
            raise RuntimeError(
                f"The checkpoint load did not give {len(missing)} parameters, for "
                f"example {missing[:4]}. Check the checkpoint keys."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)
