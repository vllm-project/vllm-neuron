# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Zamba2 Implementation
=====================

Zamba2 (``Zamba2ForCausalLM``) for the native Neuron backend. The model is a
hybrid model:

- Each of the ``num_hidden_layers`` layers has a Mamba2 mixer with a residual.
- Each layer in ``hybrid_layer_ids`` first runs a shared transformer block on
  ``cat([h, embed])``. A per-layer ``linear`` maps the block output, and the
  result goes into the mixer input (not into the residual).
- The shared blocks alternate between ``num_mem_blocks`` weight sets. Each
  hybrid layer has its own LoRA adapter on the shared gate and up projection.

Supported parallelism: TP, with sequence parallelism (SP) in prefill. TP must
divide the 32 attention heads and the 112 Mamba heads: TP 1, 2, 4, 8 or 16.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Zamba2-specific code.

KERNEL PATHS:
  attention prefill  NF.qkv_proj, attention_cte (``attention.py``), NF.o_proj
  attention decode   NF.attention_decode (W_out=None), NF.o_proj
  shared MLP         NF.mlp (GELU)
  mixer in_proj      NF.qkv_proj (the output width is padded to 128)
  mixer conv1d       nkilib depthwise_conv1d_implicit_gemm (``mamba2_ssm.py``)
  mixer SSD scan     SSD prefill and decode kernels (``mamba2_ssm.py``)
  mixer out_proj     NF.qkv_proj (the input width is padded to 128)

LOAD-TIME FOLDS (the math does not change):
  - The adapter of hybrid layer j is added into its gate and up weights:
    ``W_gate_j = W_gate + A1_j[gate rows] @ A0_j``. Each hybrid layer holds its
    own folded copy, so all adapters stay in the model.
  - The per-layer ``linear`` is folded into the shared down projection:
    ``W_down_i = W_linear_i @ W_down``.
  - The attention head dimension 224 is zero-padded to 256 in the split-half
    RoPE layout. Dims [0:112] stay, dims [112:224] go to [128:240]. A pad
    dimension has zero Q, K and V, and RoPE gives it cos=1 and sin=0, so the
    scores and the outputs do not change.

NUMERICS:
  The model computes in BF16, the serving dtype. FP32 is used where the HF
  reference uses it: the RMSNorm statistics, the gated RMSNorm of the mixer,
  ``A = -exp(A_log)``, the SSD scan and its state. The time step ``dt`` adds
  the bias in BF16 and computes the softplus in FP32 with one rounding to
  BF16, as the HF reference does. The TP reductions of the projection outputs
  add the BF16 partial sums in FP32.

CACHE AND STATE (see ``state_cache.py``):
  Every cache layer has the same spec, the KV heads of one rank at the padded
  head size: the attention of each hybrid layer (``layers.{i}.self_attn``) and
  the mixer of each layer (``layers.{i}.mamba``). A mixer keeps its state in
  the first block of each request. A prefill step has one request and starts
  from a zero state; the factory refuses a prefill in more than one step.
  Padding tokens have slot -1 or a slot in the null block 0. A decode token at
  position 0 is the first token of a new request and starts from a zero state.
"""

import logging
import math

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .attention import causal_prefill_attention
from .checkpoint import IndexedSafetensorsCheckpoint
from .config import Zamba2Config
from .mamba2_ssm import (
    mamba2_conv1d_decode,
    mamba2_conv1d_prefill,
    mamba2_ssd_decode,
    mamba2_ssd_prefill,
    time_step_softplus,
)
from .state_cache import (
    min_block_size,
    read_state,
    state_block_ids,
    state_fits,
    write_state,
)

logger = logging.getLogger(__name__)

# Padded attention head dimension. attention_cte tiles a head dimension above
# 128 in 128-row tiles, and the decode kernel needs an even d_head.
PADDED_HEAD_DIM = 256
_ALIGN = 128

# Parameters that stay in FP32. They are BF16 in the checkpoint, and the HF
# reference reads them in FP32 (A_log) or adds them to FP32 values (D).
_FP32_PARAM_SUFFIXES = (".A_log", ".D", ".dt_bias")


def attention_cache_name(layer_idx: int) -> str:
    """Return the cache layer name of the attention of a hybrid layer."""
    return f"layers.{layer_idx}.self_attn"


def mixer_cache_name(layer_idx: int) -> str:
    """Return the cache layer name of the Mamba2 mixer of a layer."""
    return f"layers.{layer_idx}.mamba"


def _ceil_to(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _rows(s, start: int, size: int) -> torch.Tensor:
    """Read ``size`` rows from ``start`` of a checkpoint slice."""
    ndim = len(s.get_shape())
    index = (slice(start, start + size),) + (slice(None),) * (ndim - 1)
    return s[index]


def _pad_head_rows(w: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Pad ``[num_heads * head_dim, X]`` rows to ``PADDED_HEAD_DIM`` per head.

    The function keeps the split-half RoPE layout: the first half of a head
    goes to ``[0:head_dim/2]``, and the second half goes to
    ``[PADDED_HEAD_DIM/2 : PADDED_HEAD_DIM/2 + head_dim/2]``.
    """
    half = head_dim // 2
    half_pad = PADDED_HEAD_DIM // 2
    w = w.reshape(num_heads, 2, half, w.shape[-1])
    out = w.new_zeros(num_heads, 2, half_pad, w.shape[-1])
    out[:, :, :half] = w
    return out.reshape(num_heads * PADDED_HEAD_DIM, -1)


def _pad_rows(w: torch.Tensor, rows: int) -> torch.Tensor:
    if w.shape[0] == rows:
        return w
    return torch.cat([w, w.new_zeros(rows - w.shape[0], *w.shape[1:])], dim=0)


def is_prefill_step(attn_metadata: dict) -> bool:
    """Return True for a prefill step (more tokens than the decode threshold)."""
    meta = attn_metadata[mixer_cache_name(0)]
    return bool(meta["max_query_len"] > meta["decode_token_threshold"])


# =============================================================================
# Section 1: Normalization
# <-- MODEL-SPECIFIC: Zamba2RMSNorm computes in FP32 and multiplies the weight
# after the cast back to the input dtype (HF Zamba2RMSNorm).
# =============================================================================


class Zamba2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Standard RoPE on the 224-dim head, laid out for the
# 256-dim padded head.
# =============================================================================


class Zamba2RotaryEmbedding(nn.Module):
    def __init__(self, config: Zamba2Config):
        super().__init__()
        self.rope_theta = float(config.rope_theta)
        self.head_dim = config.attention_head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin with the shape ``[T, PADDED_HEAD_DIM]``.

        A pad dimension gets frequency 0, so cos is 1 and sin is 0.
        """
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, Hd/2]
        freqs = F.pad(freqs, (0, PADDED_HEAD_DIM // 2 - freqs.shape[-1]))
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, 256]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


# =============================================================================
# Section 3: Shared-block attention
# =============================================================================


class Zamba2Attention(nn.Module):
    """Causal multi-head attention of the shared transformer block.

    >>> PARALLELISM: TP shards the heads. Prefill all-gathers the SP input and
    reduce-scatters the output. Decode all-reduces the output. <<<

    <-- MODEL-SPECIFIC: The input width is ``attention_hidden_size`` (2 x
    hidden). The head dimension is 224, padded to 256. The softmax scale is
    ``(head_dim / 2) ** -0.5``. There is no residual around this block.
    """

    def __init__(self, config: Zamba2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_name = attention_cache_name(layer_idx)
        self.dtype = config.torch_dtype
        self.input_size = config.attention_hidden_size
        self.hidden_size = config.hidden_size
        self.orig_head_dim = config.attention_head_dim
        self.head_dim = PADDED_HEAD_DIM
        self.scaling = (config.attention_head_dim / 2) ** -0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        self.num_kv_heads_per_rank = config.num_key_value_heads // self.world_size
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.input_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )

        # Bound by Zamba2ForCausalLM.bind_kv_cache.
        self.k_cache = None
        self.v_cache = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        nqh = self.num_heads_per_rank
        nkh = self.num_kv_heads_per_rank
        d = self.orig_head_dim

        def qkv_transform(slices, rank):
            q = _rows(slices[0], rank * nqh * d, nqh * d)
            k = _rows(slices[1], rank * nkh * d, nkh * d)
            v = _rows(slices[2], rank * nkh * d, nkh * d)
            fused = torch.cat(
                [
                    _pad_head_rows(q, nqh, d),
                    _pad_head_rows(k, nkh, d),
                    _pad_head_rows(v, nkh, d),
                ],
                dim=0,
            )
            return fused.t()

        def o_transform(slices, rank):
            o = slices[0][:, rank * nqh * d : (rank + 1) * nqh * d]  # [H, nqh*d]
            return _pad_head_rows(o.t(), nqh, d)

        set_weight_loader(
            self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv_transform)
        )
        set_weight_loader(
            self.o_proj_weight, SafetensorsWeightLoader(transform=o_transform)
        )

    def _o_proj(self, attn: torch.Tensor) -> torch.Tensor:
        """Project ``[B, Nh, 256, S]`` to ``[B, S, H]`` with the o_proj kernel.

        The kernel admits a head dimension up to 128. Split each padded head
        into two 128-dim heads. The weight rows have the same order.
        """
        B, Nh, D, S = attn.shape
        attn = attn.reshape(B, Nh * (D // _ALIGN), _ALIGN, S)
        return NF.o_proj(attn, self.o_proj_weight, None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        if self.k_cache is None or self.v_cache is None:
            raise RuntimeError(
                f"The KV cache of {self.cache_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.cache_name]
        if is_prefill:
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(hidden_states, position_embeddings, meta)
        return self.forward_decode(hidden_states, position_embeddings, positions, meta)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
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

        cos, sin = position_embeddings
        q = _apply_rotary(q, cos.unsqueeze(0), sin.unsqueeze(0)).to(self.dtype)
        k = _apply_rotary(k, cos.unsqueeze(0), sin.unsqueeze(0)).to(self.dtype)

        # Write K and V to the paged cache. A padding slot (-1, or out of
        # range) goes to the null block.
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
        nkh = self.num_kv_heads_per_rank
        head_idx = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        blk_idx = block_indices.repeat(nkh)
        pos_idx = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (blk_idx, head_idx, pos_idx),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (blk_idx, head_idx, pos_idx),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        # The prefill attends to its own tokens. The factory refuses a prefill
        # in more than one step, so no earlier context exists.
        attn = causal_prefill_attention(
            q.transpose(1, 2),  # [Nh, D, T]
            k.transpose(1, 2),  # [Nkv, D, T]
            v,  # [Nkv, T, D]
            self.scaling,
        )  # [Nh, D, T]

        out = self._o_proj(attn.unsqueeze(0)).squeeze(0)  # [T, H]
        # >>> PARALLELISM: add the partial sums of the ranks in FP32 <<<
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out.float(), dim=0).to(self.dtype)
        return out.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        meta: dict,
    ) -> torch.Tensor:
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S = tokens // B
        if tokens != B * S:
            raise ValueError(
                f"The decode step has {tokens} tokens for {B} block-table rows. "
                "Give each request the same number of decode tokens."
            )
        nkh = self.num_kv_heads_per_rank

        X = hidden_states.to(self.dtype).view(B, S, self.input_size)
        cos, sin = position_embeddings
        half = self.head_dim // 2
        cos_k = cos[:, :half].view(B, S, half).permute(2, 0, 1).contiguous()
        sin_k = sin[:, :half].view(B, S, half).permute(2, 0, 1).contiguous()

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S).to(torch.float32),
            bs=B,
            q_head=self.num_heads_per_rank,
            s_active=S,
            s_prior=max_blocks_per_seq * block_size,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # The fused kernel does the QKV projection, RoPE and attention. The
        # output projection runs in the o_proj kernel, because the padded head
        # dimension is larger than the in-kernel projection admits.
        attn, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.input_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )  # attn: [B, Nh, D, S]

        # The kernel drops the head axis of K_new at one KV head. The torch
        # path merges B and the KV heads, with B as the outer axis. Both
        # layouts give [D, B, nkh, S] with a view.
        if K_new.dim() == 3:
            K_new = K_new.view(self.head_dim, B, nkh, S)
        V_new = V_new.reshape(B, nkh, S, self.head_dim)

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

        out = self._o_proj(attn).reshape(B * S, self.hidden_size)
        # >>> PARALLELISM: add the partial sums of the ranks in FP32 <<<
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out.float()).to(self.dtype)
        return out


# =============================================================================
# Section 4: Shared-block MLP with the folded adapter and linear
# =============================================================================


class Zamba2MLP(nn.Module):
    """Gated GELU MLP of the shared block, folded for one hybrid layer.

    >>> PARALLELISM: TP shards the intermediate dimension. <<<

    <-- MODEL-SPECIFIC: ``gelu(gate) * up``, where gate and up include the
    LoRA adapter of this hybrid layer. The down weight includes the per-layer
    ``linear`` of the hybrid layer.
    """

    def __init__(self, config: Zamba2Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype
        H, I_r = config.hidden_size, self.intermediate_size_per_rank
        self.gate_proj_weight = nn.Parameter(torch.empty(H, I_r, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(H, I_r, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(I_r, H, dtype=dtype))
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        I_r = self.intermediate_size_per_rank
        inter = self.intermediate_size

        def gate_up_transform(offset):
            # slices: [gate_up_proj, adapter.0 (rank x H), adapter.1 (2I x rank)]
            def transform(slices, rank):
                start = offset + rank * I_r
                base = _rows(slices[0], start, I_r).float()
                lora_b = _rows(slices[2], start, I_r).float()
                lora_a = slices[1][:].float()
                return (base + lora_b @ lora_a).t()

            return transform

        def down_transform(slices, rank):
            # slices: [down_proj (H x I), linear (H x H)]
            down = slices[0][:, rank * I_r : (rank + 1) * I_r].float()
            linear = slices[1][:].float()
            return (linear @ down).t()

        set_weight_loader(
            self.gate_proj_weight,
            SafetensorsWeightLoader(transform=gate_up_transform(0)),
        )
        set_weight_loader(
            self.up_proj_weight,
            SafetensorsWeightLoader(transform=gate_up_transform(inter)),
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_transform)
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # The MLP kernel needs the input dtype and the weight dtype to agree.
        hidden_states = hidden_states.to(self.gate_proj_weight.dtype)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        out = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            act_fn=ActFnType.GELU,
        )
        # >>> PARALLELISM: add the partial sums of the ranks in FP32 <<<
        if self.world_size > 1:
            if is_prefill:
                out = self.tp_group.reduce_scatter(out.float(), dim=0)
            else:
                out = self.tp_group.all_reduce(out.float())
            out = out.to(self.gate_proj_weight.dtype)
        return out


# =============================================================================
# Section 5: Mamba2 mixer
# =============================================================================


class Zamba2Mamba2Mixer(nn.Module):
    """Mamba2 mixer with TP-sharded heads.

    >>> PARALLELISM: TP shards the 112 heads. A rank holds the B and C
    columns of the group that owns its heads. The gated norm groups span
    several ranks when TP is larger than the group count, so the sum of
    squares is all-reduced. Prefill all-gathers the SP input and
    reduce-scatters the output. Decode all-reduces the output. <<<

    State of one request on one rank (``state_cache.py``):
      ssm   FP32 ``[heads_per_rank, d_state, head_dim]``
      conv  BF16 ``[conv_dim_per_rank, d_conv - 1]``, oldest token first
    """

    def __init__(self, config: Zamba2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_name = mixer_cache_name(layer_idx)
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        self.rank = r = self.tp_group.rank_in_group

        self.num_heads = config.n_mamba_heads
        self.head_dim = config.mamba_headdim
        self.state_size = N = config.mamba_d_state
        self.n_groups = ng = config.mamba_ngroups
        self.d_conv = config.mamba_d_conv
        self.time_step_min = config.time_step_min
        self.intermediate_size = config.mamba_intermediate_size
        self.group_size = self.intermediate_size // ng

        self.heads_per_rank = self.num_heads // tp
        self.inner_per_rank = self.heads_per_rank * self.head_dim
        if tp >= ng:
            self.local_groups = 1
            self.first_group = r // (tp // ng)
        else:
            self.local_groups = ng // tp
            self.first_group = r * self.local_groups
        self.heads_per_local_group = self.heads_per_rank // self.local_groups
        self.bc_per_rank = self.local_groups * N
        self.conv_dim_per_rank = self.inner_per_rank + 2 * self.bc_per_rank

        I_r = self.inner_per_rank
        self.in_proj_width = 2 * I_r + 2 * self.bc_per_rank + self.heads_per_rank
        self.in_proj_padded = _ceil_to(self.in_proj_width, _ALIGN)
        self.out_proj_padded = _ceil_to(I_r, _ALIGN)

        dtype = self.dtype
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.in_proj_padded, dtype=dtype)
        )
        self.conv_weight = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, self.d_conv, dtype=dtype)
        )
        self.conv_bias = nn.Parameter(torch.empty(self.conv_dim_per_rank, dtype=dtype))
        self.A_log = nn.Parameter(torch.empty(self.heads_per_rank, dtype=torch.float32))
        self.D = nn.Parameter(torch.empty(self.heads_per_rank, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.empty(self.heads_per_rank, dtype=torch.float32)
        )
        self.norm_weight = nn.Parameter(torch.empty(I_r, dtype=dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.out_proj_padded, self.hidden_size, dtype=dtype)
        )

        # Bound by Zamba2ForCausalLM.bind_kv_cache.
        self.k_cache = None
        self.v_cache = None
        self._setup_weight_loaders()

    @property
    def ssm_cells(self) -> int:
        """Value count of the SSM state of one request on this rank."""
        return self.heads_per_rank * self.state_size * self.head_dim

    @property
    def conv_shape(self) -> tuple[int, int]:
        """Shape of the conv state of one request on this rank."""
        return (self.conv_dim_per_rank, self.d_conv - 1)

    def _setup_weight_loaders(self):
        inner = self.intermediate_size
        I_r = self.inner_per_rank
        nh = self.num_heads
        nh_r = self.heads_per_rank
        N = self.state_size
        ng = self.n_groups
        bc = self.bc_per_rank
        g0 = self.first_group
        padded = self.in_proj_padded
        out_padded = self.out_proj_padded

        def conv_rows(s, rank):
            # Conv channel order: [x (I) | B (ng*N) | C (ng*N)].
            return torch.cat(
                [
                    _rows(s, rank * I_r, I_r),
                    _rows(s, inner + g0 * N, bc),
                    _rows(s, inner + ng * N + g0 * N, bc),
                ],
                dim=0,
            )

        def in_proj_transform(slices, rank):
            # in_proj row order: [gate (I) | x (I) | B | C | dt (nh)].
            s = slices[0]
            w = torch.cat(
                [
                    _rows(s, rank * I_r, I_r),
                    _rows(s, inner + rank * I_r, I_r),
                    _rows(s, 2 * inner + g0 * N, bc),
                    _rows(s, 2 * inner + ng * N + g0 * N, bc),
                    _rows(s, 2 * inner + 2 * ng * N + rank * nh_r, nh_r),
                ],
                dim=0,
            )
            return _pad_rows(w, padded).t()

        def conv_weight_transform(slices, rank):
            w = conv_rows(slices[0], rank)
            return w.reshape(w.shape[0], -1)

        def conv_bias_transform(slices, rank):
            return conv_rows(slices[0], rank)

        def head_transform(slices, rank):
            return _rows(slices[0], rank * nh_r, nh_r)

        def norm_transform(slices, rank):
            return _rows(slices[0], rank * I_r, I_r)

        def out_proj_transform(slices, rank):
            w = slices[0][:, rank * I_r : (rank + 1) * I_r].t()
            return _pad_rows(w, out_padded)

        assert nh % self.world_size == 0
        for param, fn in (
            (self.in_proj_weight, in_proj_transform),
            (self.conv_weight, conv_weight_transform),
            (self.conv_bias, conv_bias_transform),
            (self.A_log, head_transform),
            (self.D, head_transform),
            (self.dt_bias, head_transform),
            (self.norm_weight, norm_transform),
            (self.out_proj_weight, out_proj_transform),
        ):
            set_weight_loader(param, SafetensorsWeightLoader(transform=fn))

    # -- shared pieces ------------------------------------------------------

    def _split_projection(self, proj: torch.Tensor):
        I_r = self.inner_per_rank
        conv_end = 2 * I_r + 2 * self.bc_per_rank
        gate = proj[:, :I_r]
        xbc = proj[:, I_r:conv_end]
        dt = proj[:, conv_end : conv_end + self.heads_per_rank]
        return gate, xbc, dt

    def _split_conv_out(self, xbc: torch.Tensor):
        I_r = self.inner_per_rank
        bc = self.bc_per_rank
        return xbc[:, :I_r], xbc[:, I_r : I_r + bc], xbc[:, I_r + bc :]

    def _time_step(self, dt_raw: torch.Tensor) -> torch.Tensor:
        """Return ``softplus(dt + dt_bias)`` in the serving dtype, as in HF.

        The add is in the serving dtype. The softplus is computed in FP32
        (``time_step_softplus``) and rounded once to the serving dtype, which
        are the rounding points of the HF BF16 forward.
        """
        x = dt_raw.to(self.dtype) + self.dt_bias.to(self.dtype)
        return time_step_softplus(x).to(self.dtype)

    def _gated_norm(self, y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Grouped RMS norm of ``y * silu(gate)`` (HF Zamba2RMSNormGated).

        A group spans several ranks when TP is larger than the group count.
        """
        y = y.float() * F.silu(gate.float())
        T = y.shape[0]
        if self.world_size > self.n_groups:
            sumsq = y.pow(2).sum(-1, keepdim=True)  # [T, 1]
            onehot = torch.zeros(1, self.n_groups, dtype=y.dtype, device=y.device)
            onehot[0, self.first_group] = 1.0
            per_group = sumsq * onehot  # [T, ng]
            per_group = self.tp_group.all_reduce(per_group)
            variance = per_group[:, self.first_group : self.first_group + 1]
            variance = variance / self.group_size
            y = y * torch.rsqrt(variance + self.eps)
        else:
            g = y.view(T, self.local_groups, -1)
            variance = g.pow(2).mean(-1, keepdim=True)
            y = (g * torch.rsqrt(variance + self.eps)).view(T, -1)
        return (self.norm_weight.float() * y).to(self.dtype)

    def _out_proj(self, y: torch.Tensor) -> torch.Tensor:
        pad = self.out_proj_padded - y.shape[-1]
        if pad:
            y = F.pad(y, (0, pad))
        return NF.qkv_proj(
            hidden=y.unsqueeze(0), qkv_weights=self.out_proj_weight, bias=None
        ).squeeze(0)

    def _in_proj(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return NF.qkv_proj(
            hidden=hidden_states.to(self.dtype).unsqueeze(0),
            qkv_weights=self.in_proj_weight,
            bias=None,
        ).squeeze(0)

    def _group_heads(self, group: int) -> slice:
        hg = self.heads_per_local_group
        return slice(group * hg, (group + 1) * hg)

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        if self.k_cache is None or self.v_cache is None:
            raise RuntimeError(
                f"The state cache of {self.cache_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.cache_name]
        if is_prefill:
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            out = self.forward_prefill(hidden_states, meta)
            # >>> PARALLELISM: add the out_proj partial sums in FP32 <<<
            if self.world_size > 1:
                out = self.tp_group.reduce_scatter(out.float(), dim=0).to(self.dtype)
            return out.contiguous()
        out = self.forward_decode(hidden_states, positions, meta)
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out.float()).to(self.dtype)
        return out

    def forward_prefill(self, hidden_states: torch.Tensor, meta: dict) -> torch.Tensor:
        """Run one prefill from a zero state, then save the final state.

        The step has one request, in row 0 of the block table. The real
        tokens come first. A padding token (slot -1, or a slot in the null
        block 0) gets ``dt = 0`` and a zero conv input, so it does not change
        the state.
        """
        T = hidden_states.shape[0]
        K = self.d_conv
        N = self.state_size
        P = self.head_dim
        hg = self.heads_per_local_group
        blocks = state_block_ids(meta["block_table_tensor"][:1], self.k_cache.shape[0])
        valid = meta["slot_mapping"][:T] >= meta["block_size"]  # [T]

        proj = self._in_proj(hidden_states)
        gate, xbc, dt_raw = self._split_projection(proj)
        xbc = xbc * valid[:, None].to(xbc.dtype)

        # The conv state is the conv input of the last K-1 real tokens.
        n_valid = valid.to(torch.long).sum()
        xpad = torch.cat(
            [torch.zeros(K - 1, xbc.shape[1], dtype=xbc.dtype, device=xbc.device), xbc],
            dim=0,
        )
        tail = n_valid + torch.arange(K - 1, device=xbc.device)
        conv_state = xpad.index_select(0, tail).t()  # [C, K-1]

        xbc = mamba2_conv1d_prefill(xbc, self.conv_weight, self.conv_bias)
        x, Bm, Cm = self._split_conv_out(xbc)

        # <-- MODEL-SPECIFIC: HF clamps the prefill time step at time_step_min.
        dt = torch.clamp(self._time_step(dt_raw), min=self.time_step_min)
        dt = dt.float() * valid.to(torch.float32)[:, None]
        A = -torch.exp(self.A_log.float())

        ys = []
        finals = []
        for g in range(self.local_groups):
            heads = self._group_heads(g)
            y_g, final_g = mamba2_ssd_prefill(
                x[:, heads.start * P : heads.stop * P],
                dt[:, heads],
                A[heads],
                Bm[:, g * N : (g + 1) * N],
                Cm[:, g * N : (g + 1) * N],
                self.D[heads],
            )
            ys.append(y_g)
            finals.append(final_g.reshape(1, hg * N * P))
        y = torch.cat(ys, dim=-1) if len(ys) > 1 else ys[0]
        final = torch.cat(finals, dim=-1) if len(finals) > 1 else finals[0]

        write_state(self.k_cache, self.v_cache, blocks, final, conv_state.unsqueeze(0))
        return self._out_proj(self._gated_norm(y, gate))

    def forward_decode(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, meta: dict
    ) -> torch.Tensor:
        """Run one recurrent step for each request of the decode batch."""
        block_table = meta["block_table_tensor"]
        B = hidden_states.shape[0]
        if block_table.shape[0] != B:
            raise ValueError(
                f"The Mamba2 decode step has {B} tokens and {block_table.shape[0]} "
                "block-table rows. Give each request exactly one decode token."
            )
        N = self.state_size
        P = self.head_dim
        hg = self.heads_per_local_group
        blocks = state_block_ids(block_table, self.k_cache.shape[0])

        # A token at position 0 starts a new request. Start it from zero.
        keep = (positions[:B] != 0)[:, None]
        ssm, conv_state = read_state(
            self.k_cache, self.v_cache, blocks, self.ssm_cells, self.conv_shape
        )
        ssm = ssm * keep.to(ssm.dtype)
        conv_state = conv_state * keep[:, :, None].to(conv_state.dtype)

        proj = self._in_proj(hidden_states)
        gate, xbc, dt_raw = self._split_projection(proj)
        xbc, new_conv = mamba2_conv1d_decode(
            xbc, conv_state, self.conv_weight, self.conv_bias
        )
        x, Bm, Cm = self._split_conv_out(xbc)

        # HF does not clamp the decode time step.
        dt = self._time_step(dt_raw).float()
        A = -torch.exp(self.A_log.float())

        ys = []
        states = []
        cells = hg * N * P
        for g in range(self.local_groups):
            heads = self._group_heads(g)
            y_g, s_g = mamba2_ssd_decode(
                ssm[:, g * cells : (g + 1) * cells],
                x[:, heads.start * P : heads.stop * P],
                dt[:, heads],
                A[heads],
                Bm[:, g * N : (g + 1) * N],
                Cm[:, g * N : (g + 1) * N],
                self.D[heads],
            )
            ys.append(y_g)
            states.append(s_g)
        y = torch.cat(ys, dim=-1) if len(ys) > 1 else ys[0]
        new_ssm = torch.cat(states, dim=-1) if len(states) > 1 else states[0]

        write_state(self.k_cache, self.v_cache, blocks, new_ssm, new_conv)
        return self._out_proj(self._gated_norm(y, gate))


# =============================================================================
# Section 6: Layers
# =============================================================================


class Zamba2MambaLayer(nn.Module):
    """``h + mamba(input_layernorm(h))``."""

    def __init__(self, config: Zamba2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Zamba2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.mamba = Zamba2Mamba2Mixer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        embeds: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.mamba(hidden_states, positions, attn_metadata, is_prefill)
        return residual + hidden_states


class Zamba2HybridLayer(nn.Module):
    """Shared transformer block, folded ``linear``, then a Mamba2 layer.

    ``t = mlp(pre_ff_norm(attn(shared_norm(cat[h, embed]))))``, with the
    ``linear`` folded into the MLP down weight.
    ``out = h + mamba(mamba_input_layernorm(h + t))``.
    """

    def __init__(self, config: Zamba2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        dtype = config.torch_dtype
        self.shared_input_layernorm = Zamba2RMSNorm(
            config.attention_hidden_size, config.rms_norm_eps, dtype
        )
        self.self_attn = Zamba2Attention(config, layer_idx)
        self.pre_ff_layernorm = Zamba2RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype
        )
        self.mlp = Zamba2MLP(config)
        self.mamba_input_layernorm = Zamba2RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype
        )
        self.mamba = Zamba2Mamba2Mixer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        embeds: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        t = torch.cat([hidden_states, embeds], dim=-1)
        t = self.shared_input_layernorm(t)
        t = self.self_attn(t, position_embeddings, positions, attn_metadata, is_prefill)
        t = self.pre_ff_layernorm(t)
        t = self.mlp(t, is_prefill)

        residual = hidden_states
        hidden_states = self.mamba_input_layernorm(hidden_states + t)
        hidden_states = self.mamba(hidden_states, positions, attn_metadata, is_prefill)
        return residual + hidden_states


# =============================================================================
# Section 7: Backbone
# =============================================================================


class Zamba2Model(nn.Module):
    """>>> PARALLELISM: SP for prefill. The embedding scatters the tokens, and
    the backbone all-gathers after the final norm. <<<"""

    def __init__(self, config: Zamba2Config):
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

        hybrid = set(config.hybrid_layer_ids)
        self.layers = nn.ModuleList(
            [
                Zamba2HybridLayer(config, i)
                if i in hybrid
                else Zamba2MambaLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_layernorm = Zamba2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Zamba2RotaryEmbedding(config)

    def forward(self, input_ids, positions, attn_metadata, is_prefill, rank=None):
        embeds = self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank)
        # The full positions: the attention all-gathers the SP input first.
        position_embeddings = self.rotary_emb(
            positions, device=embeds.device, dtype=embeds.dtype
        )
        hidden_states = embeds
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                embeds,
                position_embeddings,
                positions,
                attn_metadata,
                is_prefill,
            )
        hidden_states = self.final_layernorm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Causal LM
# =============================================================================


class Zamba2ForCausalLM(nn.Module):
    def __init__(self, config: Zamba2Config):
        super().__init__()
        self.config = config
        self.model = Zamba2Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.hybrid_layer_ids = list(config.hybrid_layer_ids)
        # The revision of a Hub id that load_weights reads. The factory sets it
        # from the engine's model config.
        self.checkpoint_revision: str | None = None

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

        # >>> PARALLELISM: column-parallel (vocab sharded) LM head <<<
        # <-- MODEL-SPECIFIC: tied to model.embed_tokens.weight at load time.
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
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "Zamba2 on Neuron does not support inputs_embeds. Send token ids."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Zamba2 on Neuron does not support speculative decoding. Remove "
                "the speculative config."
            )
        positions = positions.to(torch.int32)
        is_prefill = is_prefill_step(attn_metadata)

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt bucket {T} is not valid for SP. Use a prefill bucket "
                f"that is a multiple of {self.world_size} and larger than it."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata, is_prefill, rank=rank
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits
        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered = logits
        return sampled, gathered

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(Zamba2Config.from_configs(hf_config, neuron_config))

    # -- KV cache and state ------------------------------------------------

    @property
    def cache_kv_heads(self) -> int:
        """KV heads of one rank in the shared cache spec."""
        return self.config.num_key_value_heads // self.world_size

    def cache_layer_names(self) -> list[str]:
        """Return the cache layer names, in layer order."""
        names = []
        for layer in self.model.layers:
            if isinstance(layer, Zamba2HybridLayer):
                names.append(layer.self_attn.cache_name)
            names.append(layer.mamba.cache_name)
        return names

    def get_kv_spec(self) -> KVSpec:
        """Declare one paged cache with the attention layout for each layer.

        The mixers keep their state in the first block of each request.
        """
        return KVSpec(
            layers=[
                LayerSpec(
                    name=name,
                    num_kv_heads=self.cache_kv_heads,
                    head_size=PADDED_HEAD_DIM,
                    dtype=self.config.torch_dtype,
                )
                for name in self.cache_layer_names()
            ]
        )

    def _check_cache(self, name: str, caches: list[torch.Tensor]) -> None:
        if len(caches) != 2:
            raise RuntimeError(
                f"Layer {name} received {len(caches)} cache tensors. Zamba2 "
                "needs a K and a V tensor."
            )
        for tensor in caches:
            if (
                tensor.dim() != 4
                or tensor.shape[1] != self.cache_kv_heads
                or tensor.shape[3] != PADDED_HEAD_DIM
                or tensor.dtype != self.config.torch_dtype
            ):
                raise ValueError(
                    f"Layer {name} received a {tensor.dtype} cache tensor of the "
                    f"shape {tuple(tensor.shape)}. Zamba2 needs "
                    f"{self.config.torch_dtype} [blocks, {self.cache_kv_heads}, "
                    f"block_size, {PADDED_HEAD_DIM}]."
                )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.model.layers:
            modules = [layer.mamba]
            if isinstance(layer, Zamba2HybridLayer):
                modules.insert(0, layer.self_attn)
            for module in modules:
                name = module.cache_name
                if name not in kv_caches:
                    raise RuntimeError(
                        f"The KV cache of layer {name} is missing. Check get_kv_spec."
                    )
                caches = list(kv_caches[name])
                self._check_cache(name, caches)
                module.k_cache, module.v_cache = caches
            mixer = layer.mamba
            block_size = mixer.k_cache.shape[2]
            if not state_fits(
                mixer.ssm_cells,
                math.prod(mixer.conv_shape),
                self.cache_kv_heads,
                block_size,
                PADDED_HEAD_DIM,
            ):
                need = min_block_size(
                    mixer.ssm_cells,
                    math.prod(mixer.conv_shape),
                    self.cache_kv_heads,
                    PADDED_HEAD_DIM,
                )
                raise ValueError(
                    f"The {block_size}-token cache blocks of {mixer.cache_name} "
                    f"do not hold the Mamba2 state of one request. Pass "
                    f"--block-size {need}."
                )

    # -- Weights -------------------------------------------------------------

    def weight_mappings(
        self, checkpoint_keys: set[str] | None = None
    ) -> dict[str, str | list[str]]:
        """Return the map from each parameter name to its checkpoint keys.

        Args:
            checkpoint_keys: The tensor names in the indexed checkpoint shards.
                If the set has no ``lm_head.weight``, the LM head uses the
                embedding weight, also when the config is not tied.
        """
        mappings: dict[str, str | list[str]] = {}
        hybrid_ids = self.hybrid_layer_ids
        num_blocks = self.config.num_mem_blocks
        mixer_keys = {
            "in_proj_weight": "in_proj.weight",
            "conv_weight": "conv1d.weight",
            "conv_bias": "conv1d.bias",
            "A_log": "A_log",
            "D": "D",
            "dt_bias": "dt_bias",
            "norm_weight": "norm.weight",
            "out_proj_weight": "out_proj.weight",
        }
        for layer in self.model.layers:
            i = layer.layer_idx
            p = f"model.layers.{i}"
            if isinstance(layer, Zamba2HybridLayer):
                # <-- MODEL-SPECIFIC: hybrid layer j uses the shared block
                # weights of hybrid layer j % num_mem_blocks and adapter j.
                j = hybrid_ids.index(i)
                src = f"model.layers.{hybrid_ids[j % num_blocks]}.shared_transformer"
                ff = f"{src}.feed_forward"
                adapter = f"{ff}.gate_up_proj_adapter_list.{j}"
                attn = f"{src}.self_attn"
                mappings[f"{p}.shared_input_layernorm.weight"] = (
                    f"{src}.input_layernorm.weight"
                )
                mappings[f"{p}.pre_ff_layernorm.weight"] = (
                    f"{src}.pre_ff_layernorm.weight"
                )
                mappings[f"{p}.self_attn.qkv_proj_weight"] = [
                    f"{attn}.q_proj.weight",
                    f"{attn}.k_proj.weight",
                    f"{attn}.v_proj.weight",
                ]
                mappings[f"{p}.self_attn.o_proj_weight"] = f"{attn}.o_proj.weight"
                gate_up = [
                    f"{ff}.gate_up_proj.weight",
                    f"{adapter}.0.weight",
                    f"{adapter}.1.weight",
                ]
                mappings[f"{p}.mlp.gate_proj_weight"] = gate_up
                mappings[f"{p}.mlp.up_proj_weight"] = list(gate_up)
                mappings[f"{p}.mlp.down_proj_weight"] = [
                    f"{ff}.down_proj.weight",
                    f"{p}.linear.weight",
                ]
                mappings[f"{p}.mamba_input_layernorm.weight"] = (
                    f"{p}.mamba_decoder.input_layernorm.weight"
                )
                mixer_prefix = f"{p}.mamba_decoder.mamba"
            else:
                mappings[f"{p}.input_layernorm.weight"] = f"{p}.input_layernorm.weight"
                mixer_prefix = f"{p}.mamba"
            for param, key in mixer_keys.items():
                mappings[f"{p}.mamba.{param}"] = f"{mixer_prefix}.{key}"

        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.final_layernorm.weight"] = "model.final_layernorm.weight"
        # vLLM unties the embeddings when any safetensors file of the
        # repository has an lm_head, also a file outside the index. The HF
        # model reads only the indexed shards and then ties the head.
        tied = self.config.tie_word_embeddings or (
            checkpoint_keys is not None and "lm_head.weight" not in checkpoint_keys
        )
        mappings["lm_head.weight"] = (
            "model.embed_tokens.weight" if tied else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = IndexedSafetensorsCheckpoint(
            checkpoint_path, cache_dir, revision=self.checkpoint_revision
        )
        checkpoint_keys = (
            checkpoint.get_tensor_names() if not checkpoint.is_dummy else None
        )
        if (
            checkpoint_keys is not None
            and not self.config.tie_word_embeddings
            and "lm_head.weight" not in checkpoint_keys
        ):
            logger.info(
                "The config does not tie the word embeddings, but the indexed "
                "checkpoint has no lm_head.weight. The LM head uses "
                "model.embed_tokens.weight, as in the HF model."
            )
        state = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self.weight_mappings(checkpoint_keys),
            device,
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in state.items():
            if name.endswith(_FP32_PARAM_SUFFIXES):
                state[name] = tensor.to(torch.float32)
            elif tensor.dtype != target_dtype:
                state[name] = tensor.to(target_dtype)
        missing, unexpected = self.load_state_dict(state, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Weight loading is not complete. Missing: {missing}. "
                f"Unexpected: {unexpected}."
            )
