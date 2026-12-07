# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
IQuest Loop Coder BF16 Implementation
=====================================

Implementation of IQuest Loop Coder (IQuestLoopCoderForCausalLM) for the
Neuron native backend, adapted from the Llama3 model of vLLM Neuron
(``vllm_neuron/model/llama3/model.py``).

The model runs the same 80-layer decoder stack two times (``loop_num=2``):

  Loop 0: standard causal GQA attention. Each layer writes its K/V into the
          "shared" KV cache (KV spec layer ``layers.{i}.self_attn``).
  Loop 1: each layer computes new Q/K/V from the loop-1 hidden state.
          - Global attention: Q attends to the loop-0 K/V of the same layer.
          - Local attention: Q attends to the loop-1 K/V of the last
            ``loop_window_size`` (64) tokens. The loop-1 K/V goes into a
            second KV cache (KV spec layer ``layers.{i + 80}.self_attn``).
          - A per-head sigmoid gate on the rotated Q mixes the two results:
            ``out = local * (1 - g) + global * g``.

The final RMSNorm runs one time, after loop 1. No norm runs between loops.

Local-window semantics follow the vLLM model
(``vllm/model_executor/models/iquest_loopcoder.py``): a query at position t
sees the loop-1 keys in ``[t - 63, t]``, in prefill and in decode. See
README.md for the difference against the HF remote-code file.

Supported parallelism: TP (with SP in prefill). The query heads are padded so
that each rank holds an even number of heads (NKI decode kernel constraint).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    IQuest Loop Coder specific.

PARALLELISM SHARDING (TP=8, 40 Q heads, 8 KV heads):
  One KV head on each rank (no KV replication). Each KV group has 5 real Q
  heads. The model pads each group to 6 Q heads, so each rank holds 6 Q heads
  (48 padded heads in total). The pad heads have zero Q weights, zero gate
  weights and zero O-proj rows, so they add nothing to the output.
"""

import torch
from torch import nn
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

from .config import IQuestLoopCoderConfig


# >>> PARALLELISM: TP reductions in FP32 <<<
# A BF16 reduction rounds the partial sum at each step: TP 8 gives 7
# roundings. Sum the BF16 partials in FP32, then round one time. The inputs
# and the outputs of the reduction stay BF16.
def _all_reduce_fp32(tp_group, t: torch.Tensor) -> torch.Tensor:
    return tp_group.all_reduce(t.float()).to(t.dtype)


def _reduce_scatter_fp32(tp_group, t: torch.Tensor, dim: int) -> torch.Tensor:
    return tp_group.reduce_scatter(t.float(), dim=dim).to(t.dtype)


# =============================================================================
# Section 1: Padded Q-head layout
# <-- MODEL-SPECIFIC: 40 Q heads and 8 KV heads give 5 Q heads per KV group.
# 5 is odd, so a plain TP split cannot give an even head count on each rank.
# =============================================================================


def padded_head_layout(
    num_heads: int, num_kv_heads: int, world_size: int
) -> tuple[int, int, int]:
    """Return ``(num_kv_replicas, padded_group_size, heads_per_rank)``.

    Each KV group of ``num_heads // num_kv_heads`` real Q heads is padded to the
    smallest size that divides into the KV replicas with an even number of
    heads on each rank.
    """
    if world_size % num_kv_heads != 0:
        raise ValueError(
            f"Tensor parallel size {world_size} is not a multiple of the KV head "
            f"count {num_kv_heads}. Set tensor_parallel_size to a multiple of "
            f"{num_kv_heads}, for example {num_kv_heads}."
        )
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"Q head count {num_heads} is not a multiple of the KV head count "
            f"{num_kv_heads}. Use a checkpoint with a valid GQA layout."
        )
    replicas = world_size // num_kv_heads
    group = num_heads // num_kv_heads
    step = 2 * replicas
    padded_group = ((group + step - 1) // step) * step
    return replicas, padded_group, padded_group // replicas


def rank_head_sources(
    rank: int, num_heads: int, num_kv_heads: int, world_size: int
) -> list[int | None]:
    """Return the real Q head index for each local head. ``None`` is a pad head."""
    replicas, padded_group, heads_per_rank = padded_head_layout(
        num_heads, num_kv_heads, world_size
    )
    group = num_heads // num_kv_heads
    kv_group = rank // replicas
    sub = rank % replicas
    sources: list[int | None] = []
    for j in range(sub * heads_per_rank, (sub + 1) * heads_per_rank):
        sources.append(kv_group * group + j if j < group else None)
    return sources


def _head_rows(slice_obj, head: int | None, head_dim: int, ref: torch.Tensor):
    """Return the ``[head_dim, in]`` rows of one head, or zeros for a pad head."""
    if head is None:
        return torch.zeros(head_dim, ref.shape[1], dtype=ref.dtype)
    return slice_obj[head * head_dim : (head + 1) * head_dim, :]


def padded_qkv_weight_loader(
    num_heads: int, num_kv_heads: int, head_dim: int, world_size: int, with_kv: bool
) -> SafetensorsWeightLoader:
    """Loader for the fused ``[H, (hpr + 2) * D]`` QKV weight or the ``[H, hpr * D]`` Q weight.

    The checkpoint stores q/k/v_proj as ``[out, in]``. The loader picks the
    local Q heads (zeros for pads), appends the local K/V head if ``with_kv``,
    and transposes the result to ``[in, out]``.
    """
    replicas = world_size // num_kv_heads

    def transform(slices: list, rank: int) -> torch.Tensor:
        expected = 3 if with_kv else 1
        if len(slices) != expected:
            raise ValueError(
                f"The QKV loader received {len(slices)} slices. It needs {expected}."
            )
        sources = rank_head_sources(rank, num_heads, num_kv_heads, world_size)
        kv_rank = rank // replicas
        q_slice = slices[0]
        if with_kv:
            k_t = slices[1][kv_rank * head_dim : (kv_rank + 1) * head_dim, :]
            v_t = slices[2][kv_rank * head_dim : (kv_rank + 1) * head_dim, :]
            ref = k_t
        else:
            k_t = v_t = None
            ref = q_slice[0:head_dim, :]
        parts = [_head_rows(q_slice, h, head_dim, ref) for h in sources]
        if with_kv:
            parts += [k_t, v_t]
        return torch.cat(parts, dim=0).T

    return SafetensorsWeightLoader(transform=transform)


def padded_o_proj_weight_loader(
    num_heads: int, num_kv_heads: int, head_dim: int, world_size: int
) -> SafetensorsWeightLoader:
    """Loader for the ``[hpr * D, H]`` O-proj weight. Pad heads get zero rows."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        o = slices[0]  # [H, num_heads * D]
        sources = rank_head_sources(rank, num_heads, num_kv_heads, world_size)
        ref = o[:, 0:head_dim]
        parts = []
        for h in sources:
            if h is None:
                parts.append(torch.zeros(head_dim, ref.shape[0], dtype=ref.dtype))
            else:
                parts.append(o[:, h * head_dim : (h + 1) * head_dim].T)
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def padded_gate_loader(
    num_heads: int, num_kv_heads: int, world_size: int
) -> SafetensorsWeightLoader:
    """Loader for the per-head gate weight ``[hpr, D]`` or bias ``[hpr]``."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        g = slices[0]
        sources = rank_head_sources(rank, num_heads, num_kv_heads, world_size)
        ref = g[0:1]
        parts = [torch.zeros_like(ref) if h is None else g[h : h + 1] for h in sources]
        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 2: RMS Normalization
# <-- MODEL-SPECIFIC: Llama-style RMSNorm. Compute in FP32, cast to the input
# dtype, then multiply by the weight (same order as HF).
# =============================================================================


class IQuestLoopCoderRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


# =============================================================================
# Section 3: Rotary Position Embedding (standard RoPE, no scaling)
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: rotate_half RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class IQuestLoopCoderRotaryEmbedding(nn.Module):
    def __init__(self, config: IQuestLoopCoderConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, both with shape [T, head_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        freqs = (inv_freq[:, None] @ position_ids[None, :].float()).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 4: Loop attention
# =============================================================================


class IQuestLoopCoderAttention(nn.Module):
    """GQA attention for loop 0 and the gated global/local attention for loop 1.

    >>> PARALLELISM: TP <<<
    - Padded Q heads are sharded across TP ranks. Each rank holds 1 KV head.
    - Prefill: all-gather (SP) -> QKV -> attention -> O-proj -> reduce-scatter.
    - Decode: NKI attention block kernel(s) -> O-proj -> all-reduce.
    """

    def __init__(self, config: IQuestLoopCoderConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_layers = config.num_hidden_layers
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.window = config.loop_window_size
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # <-- MODEL-SPECIFIC: padded Q-head layout (1 KV head on each rank)
        (
            self.num_kv_replicas,
            self.padded_group_size,
            self.num_attention_heads_per_rank,
        ) = padded_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_heads_per_rank = 1
        self.num_key_value_groups = self.num_attention_heads_per_rank

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Q-only weight. The loop-1 decode gate needs the
        # rotated Q, and the decode kernel does not return Q.
        self.q_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: loop-1 gate (model.gate_projections.{i})
        self.gate_weight = nn.Parameter(
            torch.empty(
                self.num_attention_heads_per_rank, self.head_dim, dtype=self.dtype
            )
        )
        self.gate_bias = nn.Parameter(
            torch.empty(self.num_attention_heads_per_rank, dtype=self.dtype)
        )

        # KV caches bound externally via bind_kv_cache().
        # k_cache/v_cache: loop-0 (shared) cache. *_local: loop-1 window cache.
        self.k_cache = None
        self.v_cache = None
        self.k_cache_local = None
        self.v_cache_local = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        args = (self.num_attention_heads, self.num_key_value_heads)
        set_weight_loader(
            self.qkv_proj_weight,
            padded_qkv_weight_loader(
                *args, self.head_dim, self.world_size, with_kv=True
            ),
        )
        set_weight_loader(
            self.q_proj_weight,
            padded_qkv_weight_loader(
                *args, self.head_dim, self.world_size, with_kv=False
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            padded_o_proj_weight_loader(*args, self.head_dim, self.world_size),
        )
        gate_loader = padded_gate_loader(*args, self.world_size)
        set_weight_loader(self.gate_weight, gate_loader)
        set_weight_loader(self.gate_bias, gate_loader)

    # -- Shared helpers -------------------------------------------------------

    def _gate(self, q_rot: torch.Tensor) -> torch.Tensor:
        """Return sigmoid(q . w_h + b_h) in FP32. ``q_rot`` is ``[..., Nh, T, D]``."""
        logits = torch.einsum(
            "...htd,hd->...ht", q_rot.float(), self.gate_weight.float()
        )
        return torch.sigmoid(logits + self.gate_bias.float()[:, None])

    def _project_qkv_prefill(self, hidden_states, cos, sin):
        tokens = hidden_states.shape[0]
        hidden = hidden_states.unsqueeze(0)
        qkv = NF.qkv_proj(
            hidden=hidden, qkv_weights=self.qkv_proj_weight, bias=None
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, 1, self.head_dim)
        v = v.view(tokens, 1, self.head_dim)
        q = q.transpose(0, 1)  # [Nh, T, D]
        k = k.transpose(0, 1)  # [1, T, D]
        v = v.transpose(0, 1)  # [1, T, D]
        q = _apply_rotary_emb(q, cos.unsqueeze(0), sin.unsqueeze(0))
        k = _apply_rotary_emb(k, cos.unsqueeze(0), sin.unsqueeze(0))
        return q, k, v

    def _write_cache_prefill(self, k, v, k_cache, v_cache, meta):
        """Write the post-RoPE K/V of a prefill into a paged cache.

        >>> PARALLELISM: per-rank cache (1 KV head) <<<

        ``paged_slot_indices`` sends a padding slot (``-1``) and any slot past
        the cache to the null block, so a padded prefill never writes into the
        KV of a live sequence.
        """
        block_indices, position_indices = paged_slot_indices(
            meta["slot_mapping"], meta["block_size"], k_cache.shape[0]
        )
        head_indices = torch.zeros_like(block_indices)
        k_cache.index_put_(
            (block_indices, head_indices, position_indices),
            k.reshape(-1, self.head_dim).to(k_cache.dtype),
        )
        v_cache.index_put_(
            (block_indices, head_indices, position_indices),
            v.reshape(-1, self.head_dim).to(v_cache.dtype),
        )

    def _o_proj_prefill(self, attn_output: torch.Tensor) -> torch.Tensor:
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, D, T]
        out = NF.o_proj(attn_output, self.o_proj_weight, None).squeeze(0)
        # >>> PARALLELISM: reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            out = _reduce_scatter_fp32(self.tp_group, out, dim=0)
        return out.contiguous()

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill_loop0(self, hidden_states, position_embeddings, attn_metadata):
        """Loop 0 prefill. Return (output, k, v); k/v are post-RoPE ``[1, T, D]``."""
        hidden_states = hidden_states.to(self.dtype)
        cos, sin = position_embeddings
        q, k, v = self._project_qkv_prefill(hidden_states, cos, sin)

        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        self._write_cache_prefill(k, v, self.k_cache, self.v_cache, meta)

        k_rep = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v_rep = v.repeat_interleave(self.num_key_value_groups, dim=0)
        attn_output = NF.flash_attention(
            q.transpose(1, 2),
            k_rep.transpose(1, 2),
            v_rep,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [Nh, D, T]
        return self._o_proj_prefill(attn_output), k_rep, v_rep

    def forward_prefill_loop1(
        self,
        hidden_states,
        position_embeddings,
        attn_metadata,
        shared_kv,
        local_bounds,
    ):
        """Loop 1 prefill: gated mix of global and window attention."""
        hidden_states = hidden_states.to(self.dtype)
        cos, sin = position_embeddings
        q, k, v = self._project_qkv_prefill(hidden_states, cos, sin)

        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        self._write_cache_prefill(k, v, self.k_cache_local, self.v_cache_local, meta)

        k_shared, v_shared = shared_kv  # [Nh, T, D], already repeated
        attn_global = NF.flash_attention(
            q.transpose(1, 2),
            k_shared.transpose(1, 2),
            v_shared,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [Nh, D, T]

        # <-- MODEL-SPECIFIC: window attention over the loop-1 K/V. The bounds
        # give each query row the sliding window (see _prefill_local_bounds).
        k_rep = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v_rep = v.repeat_interleave(self.num_key_value_groups, dim=0)
        bound_min, bound_max = local_bounds
        attn_local = NF.flash_attention(
            q,
            k_rep,
            v_rep,
            scale=self.scaling,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=bound_min.expand(q.shape[0], -1, -1).contiguous(),
            bound_max=bound_max.expand(q.shape[0], -1, -1).contiguous(),
        )  # [Nh, D, T]

        gate = self._gate(q).unsqueeze(1)  # [Nh, 1, T]
        mixed = attn_local.float() * (1.0 - gate) + attn_global.float() * gate
        return self._o_proj_prefill(mixed.to(self.dtype))

    # -- Decode path ----------------------------------------------------------

    def _decode_kernel_args(self, X, decode_ctx):
        return dict(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=decode_ctx["cos_kernel"],
            sin=decode_ctx["sin_kernel"],
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=decode_ctx["block_table"],
            softmax_scale=self.scaling,
            sink=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

    def forward_decode_loop0(self, hidden_states, decode_ctx):
        """Loop 0 decode. Return (output, K_cache, V_cache) with the new token written."""
        B, S = decode_ctx["B"], decode_ctx["S"]
        X = hidden_states.to(self.dtype).view(B, S, self.hidden_size)
        output, k_cache, v_cache = NF.attention_decode(
            **self._decode_kernel_args(X, decode_ctx),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=decode_ctx["mask_loop0"],
            update_cache=True,
            return_updated_kv=True,
            kv_cache_update_idx=decode_ctx["update_idx"],
            W_out=self.o_proj_weight,
        )
        # >>> PARALLELISM: TP all-reduce after the kernel <<<
        if self.world_size > 1:
            output = _all_reduce_fp32(self.tp_group, output)
        return output, k_cache, v_cache

    def forward_decode_loop1(self, hidden_states, decode_ctx, shared_kv):
        """Loop 1 decode: gated mix of global and window attention."""
        B, S = decode_ctx["B"], decode_ctx["S"]
        X = hidden_states.to(self.dtype).view(B, S, self.hidden_size)

        # Window attention. The kernel writes the loop-1 K/V into the local cache.
        attn_local = NF.attention_decode(
            **self._decode_kernel_args(X, decode_ctx),
            K_cache=self.k_cache_local,
            V_cache=self.v_cache_local,
            attention_mask=decode_ctx["mask_local"],
            update_cache=True,
            kv_cache_update_idx=decode_ctx["update_idx"],
            W_out=None,
        )  # [B, Nh, D, S]

        # Global attention over the loop-0 cache, positions [0, p]. The mask
        # removes the active (loop-1) token. The cache is not updated.
        k_shared, v_shared = shared_kv
        attn_global, _, _ = NF.attention_decode(
            **self._decode_kernel_args(X, decode_ctx),
            K_cache=k_shared,
            V_cache=v_shared,
            attention_mask=decode_ctx["mask_global"],
            update_cache=False,
            W_out=None,
        )  # [B, Nh, D, S]

        # <-- MODEL-SPECIFIC: gate from the rotated loop-1 Q
        q = NF.qkv_proj(hidden=X, qkv_weights=self.q_proj_weight, bias=None)
        q = q.view(B, S, self.num_attention_heads_per_rank, self.head_dim)
        q = q.transpose(1, 2)  # [B, Nh, S, D]
        cos, sin = decode_ctx["cos"], decode_ctx["sin"]  # [B*S, D]
        cos = cos.view(B, 1, S, self.head_dim)
        sin = sin.view(B, 1, S, self.head_dim)
        q = _apply_rotary_emb(q, cos, sin)
        gate = self._gate(q).unsqueeze(2)  # [B, Nh, 1, S]

        mixed = attn_local.float() * (1.0 - gate) + attn_global.float() * gate
        mixed = mixed.to(self.dtype)  # [B, Nh, D, S]
        output = NF.o_proj(mixed, self.o_proj_weight, None)  # [B, S, H]
        output = output.reshape(B * S, self.hidden_size)
        if self.world_size > 1:
            output = _all_reduce_fp32(self.tp_group, output)
        return output


# =============================================================================
# Section 5: MLP (dense SwiGLU)
# =============================================================================


class IQuestLoopCoderMLP(nn.Module):
    def __init__(self, config: IQuestLoopCoderConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size {config.intermediate_size} is not a multiple of "
                f"the tensor parallel size {self.world_size}. Use a different "
                f"tensor_parallel_size."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dt = config.torch_dtype
        hidden, inter = config.hidden_size, self.intermediate_size_per_rank
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dt))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dt))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dt))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self, hidden_states: torch.Tensor, is_prefill: bool, loop_idx: int
    ) -> torch.Tensor:
        # >>> PARALLELISM: all-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        if self.world_size > 1:
            if is_prefill:
                output = _reduce_scatter_fp32(self.tp_group, output, dim=0)
            else:
                output = _all_reduce_fp32(self.tp_group, output)
        return output


# =============================================================================
# Section 6: Decoder layer
# =============================================================================


class IQuestLoopCoderDecoderLayer(nn.Module):
    def __init__(self, config: IQuestLoopCoderConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = IQuestLoopCoderRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = IQuestLoopCoderRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = IQuestLoopCoderAttention(config, layer_idx)
        self.mlp = IQuestLoopCoderMLP(config, layer_idx)
        self.world_size = self.self_attn.world_size
        self.tp_group = self.self_attn.tp_group

    def forward(
        self,
        hidden_states: torch.Tensor,
        loop_idx: int,
        is_prefill: bool,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        decode_ctx: dict | None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        local_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Return (hidden_states, kv). kv is the loop-0 K/V for loop 1, else None."""
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        kv = None
        if is_prefill:
            # >>> PARALLELISM: all-gather from SP before attention <<<
            if self.world_size > 1:
                x = self.tp_group.all_gather(x, dim=0)
            if loop_idx == 0:
                x, k, v = self.self_attn.forward_prefill_loop0(
                    x, position_embeddings, attn_metadata
                )
                kv = (k, v)
            else:
                x = self.self_attn.forward_prefill_loop1(
                    x, position_embeddings, attn_metadata, shared_kv, local_bounds
                )
        else:
            if loop_idx == 0:
                x, k_cache, v_cache = self.self_attn.forward_decode_loop0(x, decode_ctx)
                kv = (k_cache, v_cache)
            else:
                x = self.self_attn.forward_decode_loop1(x, decode_ctx, shared_kv)
        hidden_states = residual + x

        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        x = self.mlp(x, is_prefill=is_prefill, loop_idx=loop_idx)
        return residual + x, kv


# =============================================================================
# Section 7: Backbone
# =============================================================================


class IQuestLoopCoderModel(nn.Module):
    """Backbone: embedding, two passes over the layer stack, final norm.

    >>> PARALLELISM: SP in prefill (scatter after embedding, gather at the end) <<<
    """

    def __init__(self, config: IQuestLoopCoderConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.window = config.loop_window_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                IQuestLoopCoderDecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = IQuestLoopCoderRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = IQuestLoopCoderRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

    def _prefill_local_bounds(self, tokens: int, device):
        """Return int32 ``[1, T, 1]`` window bounds for the loop-1 prefill.

        A query row t sees the keys in ``[t - W + 1, t]``. This is the sliding
        window of the vLLM model. The decode path uses the same window.
        """
        t = torch.arange(tokens, dtype=torch.int32, device=device)
        lower = torch.clamp(t - (self.window - 1), min=0)
        upper = t + 1
        return (
            lower.view(1, tokens, 1).to(torch.int32),
            upper.view(1, tokens, 1).to(torch.int32),
        )

    def _decode_context(self, positions, position_embeddings, attn_metadata):
        """Build the decode inputs that all layers share (masks, RoPE, slots)."""
        meta = attn_metadata["layers.0.self_attn"]
        block_table = meta["block_table_tensor"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        slot_mapping = meta["slot_mapping"]
        B = block_table.shape[0]
        S = positions.shape[0] // B
        if S != 1:
            raise ValueError(
                f"IQuest Loop Coder decode supports one token for each sequence. "
                f"The forward has {S} tokens for each sequence. "
                f"Disable speculative decoding."
            )
        S_ctx = max_blocks_per_seq * block_size
        attn0 = self.layers[0].self_attn
        nh = attn0.num_attention_heads_per_rank
        half_d = attn0.head_dim // 2
        dtype = self.config.torch_dtype

        cos, sin = position_embeddings
        cos_kernel = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous()
        sin_kernel = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous()

        pos = positions.view(1, B * S).to(torch.float32)
        mask_loop0 = NF.gen_attention_decode_mask(
            pos_ids=pos,
            bs=B,
            q_head=nh,
            s_active=S,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )
        # <-- MODEL-SPECIFIC: window of W tokens, prior [p - W + 1, p - 1] + active
        start = torch.clamp(positions.to(torch.float32) - (self.window - 1), min=0)
        mask_local = NF.gen_attention_decode_mask(
            pos_ids=pos,
            bs=B,
            q_head=nh,
            s_active=S,
            s_prior=S_ctx,
            start_pos=start.view(1, B * S),
            block_len=block_size,
        )
        # <-- MODEL-SPECIFIC: global = loop-0 cache slots [0, p], active masked.
        mask_global = NF.gen_attention_decode_mask(
            pos_ids=pos,
            bs=B,
            q_head=nh,
            s_active=S,
            s_prior=S_ctx,
            block_len=block_size,
            local_filled_slots=positions.to(torch.float32).view(B) + 1.0,
            dcp_active_mask=torch.zeros(B, dtype=torch.float32, device=pos.device),
        )
        return {
            "B": B,
            "S": S,
            "block_table": block_table,
            "update_idx": slot_mapping.view(B, S).to(torch.uint32),
            "cos": cos.to(dtype),
            "sin": sin.to(dtype),
            "cos_kernel": cos_kernel.to(dtype),
            "sin_kernel": sin_kernel.to(dtype),
            "mask_loop0": mask_loop0,
            "mask_local": mask_local,
            "mask_global": mask_global,
        }

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object,
        sampling_positions: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        decode_ctx = None
        local_bounds = None
        if is_prefill:
            local_bounds = self._prefill_local_bounds(
                input_ids.shape[0], hidden_states.device
            )
        else:
            decode_ctx = self._decode_context(
                positions, position_embeddings, attn_metadata
            )

        # <-- MODEL-SPECIFIC: loop 0 over all layers, then loop 1 over all layers
        shared = []
        for layer in self.layers:
            hidden_states, kv = layer(
                hidden_states,
                0,
                is_prefill,
                position_embeddings,
                attn_metadata,
                decode_ctx,
            )
            shared.append(kv)
        for layer, kv in zip(self.layers, shared):
            hidden_states, _ = layer(
                hidden_states,
                1,
                is_prefill,
                position_embeddings,
                attn_metadata,
                decode_ctx,
                shared_kv=kv,
                local_bounds=local_bounds,
            )

        hidden_states = self.norm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Causal LM
# =============================================================================


class IQuestLoopCoderForCausalLM(nn.Module):
    def __init__(self, config: IQuestLoopCoderConfig):
        super().__init__()
        self.config = config
        self.model = IQuestLoopCoderModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size {config.vocab_size} is not a multiple of the tensor "
                f"parallel size {self.world_size}. Use a different tensor_parallel_size."
            )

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

        # <-- MODEL-SPECIFIC: untied LM head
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
                "IQuest Loop Coder does not support inputs_embeds. Send token IDs."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "IQuest Loop Coder does not support speculative decoding. "
                "Remove the speculative config."
            )

        positions = positions.to(torch.int32)
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be > world_size ({self.world_size}) "
                f"and a multiple of it for SP."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
            rank=rank,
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
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None):
        config = IQuestLoopCoderConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache management --------------------------------------------------
    # <-- MODEL-SPECIFIC: 2 caches for each layer. Spec layer i is the loop-0
    # (shared) cache. Spec layer i + num_layers is the loop-1 window cache.

    def get_kv_spec(self):
        num_layers = len(self.model.layers)
        layers = []
        for i in range(2 * num_layers):
            attn = self.model.layers[i % num_layers].self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        num_layers = len(self.model.layers)
        for i, layer in enumerate(self.model.layers):
            for name in (f"layers.{i}.self_attn", f"layers.{i + num_layers}.self_attn"):
                if name not in kv_caches:
                    raise RuntimeError(
                        f"The KV cache for {name} is not initialized. "
                        f"Make sure that the runner uses get_kv_spec()."
                    )
            shared = kv_caches[f"layers.{i}.self_attn"]
            local = kv_caches[f"layers.{i + num_layers}.self_attn"]
            layer.self_attn.k_cache, layer.self_attn.v_cache = shared[0], shared[1]
            layer.self_attn.k_cache_local = local[0]
            layer.self_attn.v_cache_local = local[1]

    # -- Weight loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map each model parameter name to its HF checkpoint key(s)."""
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            p = f"model.layers.{i}"
            attn = f"{p}.self_attn"
            mappings[f"{attn}.qkv_proj_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{attn}.q_proj_weight"] = [f"{attn}.q_proj.weight"]
            mappings[f"{attn}.o_proj_weight"] = f"{attn}.o_proj.weight"
            mappings[f"{attn}.gate_weight"] = f"model.gate_projections.{i}.weight"
            mappings[f"{attn}.gate_bias"] = f"model.gate_projections.{i}.bias"
            mappings[f"{p}.input_layernorm.weight"] = f"{p}.input_layernorm.weight"
            mappings[f"{p}.post_attention_layernorm.weight"] = (
                f"{p}.post_attention_layernorm.weight"
            )
            mappings[f"{p}.mlp.gate_proj_weight"] = f"{p}.mlp.gate_proj.weight"
            mappings[f"{p}.mlp.up_proj_weight"] = f"{p}.mlp.up_proj.weight"
            mappings[f"{p}.mlp.down_proj_weight"] = f"{p}.mlp.down_proj.weight"
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        mappings["lm_head.weight"] = "lm_head.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        mappings = self.checkpoint_mappings(len(self.model.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        missing = set(dict(self.named_parameters())) - set(rank_sharded)
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters have no checkpoint weight, for example "
                f"{sorted(missing)[:3]}. Use the original "
                f"IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct checkpoint."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)
