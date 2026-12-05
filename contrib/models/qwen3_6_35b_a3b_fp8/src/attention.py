# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Gated full attention for Qwen3.6 MoE.

<-- MODEL-SPECIFIC:
- head_dim 256 with partial RoPE on the first 64 dims.
- Per-head q/k RMSNorm with the (1 + w) scale.
- q_proj gives [query | gate] for each head. The output is
  attn * sigmoid(gate) before o_proj.

Kernels:
- Decode uses ``NF.attention_decode`` (the attention_block_tkg kernel). The
  kernel does the QKV projection, the q/k RMSNorm, the RoPE and the
  attention over the paged cache. ``W_out`` is None, because the output gate
  comes before o_proj. The module writes the new K and V to the cache.
- Prefill uses the nkilib attention_cte kernel through ``attention_cte.py``
  (head_dim up to 512). The prior context comes from the paged cache.
- The loader splits q_proj into a fused [query | K | V] weight for the
  kernels and a separate gate weight.
- ``NF.qkv_proj`` (the nkilib qkv kernel) gives the prefill [query | K | V]
  projection with the fused q/k RMSNorm and RoPE. It also gives the gate
  projection in both phases. ``NF.o_proj`` (the output_projection_cte
  kernel) gives o_proj in both phases.
- Both kernels rotate the dim pairs (i, i + 128) of a 256-dim head. The
  checkpoint rotates the pairs (i, i + 32) of the first 64 dims. The loader
  reads the q and k dims of each head, and the q/k norm weights, in the
  kernel order of ``rope_head_ranges``. ``rope_cos_sin`` gives cos 1 and
  sin 0 for the pass dims. The order is the same for q and k, so the
  scores do not change. The K cache holds K in the kernel order.
- The PyTorch path runs when the kernel predicate is False, for example on
  CPU.

>>> PARALLELISM: TP <<<
- Each rank holds num_heads / TP query heads.
- When TP > num_kv_heads, each rank holds one KV head (replicated).
- Prefill: all-gather (SP) -> attention -> o_proj -> reduce-scatter.
- Decode: attention -> o_proj -> all-reduce.
"""

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.weight_loader import set_weight_loader

from .attention_cte import attention_cte, can_use_attention_cte
from .config import Qwen36MoeConfig
from .layers import OffsetRMSNorm, rope_head_ranges
from .weights import col_range_loader, fused_rows_loader, vector_ranges_loader

# A finite score for a masked key. Its exp is 0 in fp32.
MASK_VALUE = -30000.0


def project_in(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return x @ weight for x [T, H] with ``NF.qkv_proj``.

    Example:
        >>> y = project_in(x, w)  # doctest: +SKIP
    """
    return NF.qkv_proj(x.unsqueeze(0), weight)[0]


def project_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return the fp32 x @ weight for x [T, ND] with ``NF.o_proj``.

    Example:
        >>> y = project_out(x, w)  # doctest: +SKIP
    """
    return NF.o_proj(x.unsqueeze(0), weight)[0].float()


def project_qkv_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_head: int,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
) -> torch.Tensor:
    """Return [T, (Nq + 2 Nkv) * d] = RoPE(RMSNorm(x @ weight)) for q and k.

    ``NF.qkv_proj`` does the projection, the per-head RMSNorm of q and k with
    the [1, d] gammas, and the half-split RoPE with cos and sin [T, d]. V
    gets the projection only. On CPU, ``NF.qkv_proj`` runs its PyTorch
    reference of the same operations.

    Example:
        >>> y = project_qkv_rope(x, w, cos, sin, 256, 1, 1, 1e-6, gq, gk)  # doctest: +SKIP
    """
    return NF.qkv_proj(
        hidden=x.unsqueeze(0),
        qkv_weights=weight,
        bias=None,
        d_head=d_head,
        cos_cache=cos.unsqueeze(0),
        sin_cache=sin.unsqueeze(0),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
        qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
        qk_norm_pre_rope_eps=eps,
        qk_norm_pre_rope_q_gamma=q_gamma,
        qk_norm_pre_rope_k_gamma=k_gamma,
    )[0]


def kv_head_layout(num_kv_heads: int, tp: int, rank: int) -> tuple[int, int]:
    """Return (first KV head, KV heads per rank) for a TP rank.

    Example:
        >>> kv_head_layout(2, 16, 9)
        (1, 1)
    """
    if tp <= num_kv_heads:
        per_rank = num_kv_heads // tp
        return rank * per_rank, per_rank
    return rank // (tp // num_kv_heads), 1


class Qwen36GatedAttention(nn.Module):
    def __init__(self, config: Qwen36MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.rotary_dim = config.rotary_dim
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        tp = self.world_size
        if config.num_attention_heads % tp != 0:
            raise ValueError(
                f"num_attention_heads ({config.num_attention_heads}) is not "
                f"divisible by TP ({tp}). Use a TP degree that divides it."
            )
        if tp > config.num_key_value_heads and tp % config.num_key_value_heads:
            raise ValueError(
                f"TP ({tp}) is not a multiple of num_key_value_heads "
                f"({config.num_key_value_heads}). Change the TP degree."
            )
        self.heads_per_rank = config.num_attention_heads // tp
        self.kv_head_start, self.kv_heads_per_rank = kv_head_layout(
            config.num_key_value_heads, tp, self.rank
        )
        self.groups = self.heads_per_rank // self.kv_heads_per_rank

        h, d = self.hidden_size, self.head_dim
        hpr, kvpr = self.heads_per_rank, self.kv_heads_per_rank
        self.q_size = hpr * d
        self.kv_size = kvpr * d
        # Columns: [query of each local head | K | V].
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(h, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(h, self.q_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(torch.empty(self.q_size, h, dtype=self.dtype))
        self.q_norm = OffsetRMSNorm(d, config.rms_norm_eps, self.dtype)
        self.k_norm = OffsetRMSNorm(d, config.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None
        self.set_checkpoint_format(config.fp8_block_size is not None)

    def set_checkpoint_format(self, fp8: bool) -> None:
        """Set the weight loaders for an FP8 block-scale or a BF16 checkpoint."""
        self.num_mats = 2 if fp8 else 1
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        d, hpr = self.head_dim, self.heads_per_rank
        kvh, kvpr = self.kv_head_start, self.kv_heads_per_rank

        # The q and k dims of each head, in the kernel order of the RoPE.
        order = rope_head_ranges(self.rotary_dim, d)

        # q_proj holds [query | gate] for each global head g, 2 * d rows.
        def heads(rank):
            return range(rank * hpr, (rank + 1) * hpr)

        def ordered(start):
            return [(start + a, start + b) for a, b in order]

        # The mapping gives the slices of q_proj, k_proj and v_proj, in this
        # order. The KV head of this rank is fixed at init. V keeps the
        # checkpoint order.
        def qkv_parts(rank):
            parts = [(0, r) for g in heads(rank) for r in ordered(g * 2 * d)]
            kv_heads = range(kvh, kvh + kvpr)
            parts += [(1, r) for h in kv_heads for r in ordered(h * d)]
            parts.append((2, (kvh * d, (kvh + kvpr) * d)))
            return parts

        def gate_parts(rank):
            return [(0, (g * 2 * d + d, (g + 1) * 2 * d)) for g in heads(rank)]

        def o_cols(rank):
            return (rank * hpr * d, (rank + 1) * hpr * d)

        nm, dt = self.num_mats, self.dtype
        set_weight_loader(self.qkv_proj_weight, fused_rows_loader(qkv_parts, nm, dt))
        set_weight_loader(self.gate_proj_weight, fused_rows_loader(gate_parts, nm, dt))
        set_weight_loader(self.o_proj_weight, col_range_loader(o_cols, dt))
        for norm in (self.q_norm, self.k_norm):
            set_weight_loader(norm.weight, vector_ranges_loader(lambda r: order, dt))

    # -- Shared pieces -------------------------------------------------------

    def _qk_gammas(self):
        """Return the [1, d] q and k norm scales (1 + w) for the kernels."""
        w_q = (1.0 + self.q_norm.weight.float()).to(self.dtype).view(1, -1)
        w_k = (1.0 + self.k_norm.weight.float()).to(self.dtype).view(1, -1)
        return w_q, w_k

    def _project(self, x, cos, sin):
        """Return q, k, v [T, heads, d]. q and k have the norm and the RoPE."""
        t = x.shape[0]
        w_q, w_k = self._qk_gammas()
        qkv = project_qkv_rope(
            x,
            self.qkv_proj_weight,
            cos,
            sin,
            self.head_dim,
            self.heads_per_rank,
            self.kv_heads_per_rank,
            self.q_norm.eps,
            w_q,
            w_k,
        )
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], -1)
        q = q.view(t, self.heads_per_rank, self.head_dim)
        k = k.view(t, self.kv_heads_per_rank, self.head_dim)
        v = v.view(t, self.kv_heads_per_rank, self.head_dim)
        return q, k, v

    def _write_cache(self, k, v, slot_mapping, block_size):
        """Write K, V [T, KVH, D] to the paged cache at ``slot_mapping``.

        A padding slot (-1) goes to the null block (``paged_slot_indices``).
        """
        blocks, offs = paged_slot_indices(
            slot_mapping.to(torch.int64), block_size, self.k_cache.shape[0]
        )
        n = blocks.shape[0]
        heads = torch.arange(
            self.kv_heads_per_rank, dtype=torch.int64, device=k.device
        ).repeat_interleave(n)
        blocks = blocks.repeat(self.kv_heads_per_rank)
        offs = offs.repeat(self.kv_heads_per_rank)
        k_flat = k.transpose(0, 1).reshape(-1, self.head_dim)
        v_flat = v.transpose(0, 1).reshape(-1, self.head_dim)
        self.k_cache.index_put_((blocks, heads, offs), k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_((blocks, heads, offs), v_flat.to(self.v_cache.dtype))

    def _gather_cache(self, block_table):
        """Return K, V [B, KVH, S, D] for each row of the block table."""
        bt = block_table.to(torch.int64)
        bt = torch.where(bt < 0, torch.zeros_like(bt), bt)
        b, nb = bt.shape
        k = self.k_cache[bt]
        v = self.v_cache[bt]
        bs = k.shape[-2]
        k = k.permute(0, 2, 1, 3, 4).reshape(b, self.kv_heads_per_rank, nb * bs, -1)
        v = v.permute(0, 2, 1, 3, 4).reshape(b, self.kv_heads_per_rank, nb * bs, -1)
        return k, v

    def _attend(self, q, k, v, q_pos):
        """Compute causal attention against the cache (the PyTorch path).

        q: [B, Tq, H, D], k/v: [B, KVH, S, D], q_pos: [B, Tq].
        Returns [B, Tq, H * D].
        """
        b, tq = q.shape[:2]
        s = k.shape[2]
        k = k.repeat_interleave(self.groups, dim=1).float()
        v = v.repeat_interleave(self.groups, dim=1).float()
        qf = q.permute(0, 2, 1, 3).float()
        key_pos = torch.arange(s, device=q.device, dtype=q_pos.dtype)
        # Set V to 0 after the last query position. A cache slot that no
        # token wrote can hold a NaN, and 0 * NaN is NaN in probs @ v.
        seen = key_pos.view(1, 1, s, 1) <= q_pos.amax(dim=-1).view(b, 1, 1, 1)
        v = torch.where(seen, v, torch.zeros_like(v))
        scores = (qf @ k.transpose(-1, -2)) * self.scaling
        allowed = key_pos.view(1, 1, 1, s) <= q_pos.view(b, 1, tq, 1)
        # Use a finite masked softmax. The exp argument is never positive, and
        # the masked probabilities are exactly 0.
        scores = torch.where(allowed, scores, torch.full_like(scores, MASK_VALUE))
        e = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        e = torch.where(allowed, e, torch.zeros_like(e))
        probs = e / e.sum(dim=-1, keepdim=True)
        out = (probs @ v).to(self.dtype)
        return out.permute(0, 2, 1, 3).reshape(b, tq, -1)

    def _finish(self, attn, x):
        # Give an fp32 partial. The TP collective then adds the ranks in fp32.
        gate = project_in(x, self.gate_proj_weight)
        out = attn * torch.sigmoid(gate)
        return project_out(out, self.o_proj_weight)

    def _use_decode_kernel(self, x3d, block_table) -> bool:
        """Return True when the decode attention kernel can run."""
        if self.kv_heads_per_rank != 1:
            # The kernel needs a per-head block table for a 4D cache.
            return False
        v_cache = self.v_cache.squeeze(1)
        return _can_use_attention_block_kernel(x3d, v_cache, block_table)

    # -- Forward -------------------------------------------------------------

    def forward(self, hidden_states, positions, cos_sin, attn_metadata, is_decode):
        meta = attn_metadata[self.layer_name]
        cos, sin = cos_sin
        if is_decode:
            x = hidden_states.to(self.dtype)
            out = self._forward_decode(x, positions, cos, sin, meta)
            if self.world_size > 1:
                out = self.tp_group.all_reduce(out)
            return out
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        x = hidden_states.to(self.dtype)
        out = self._forward_prefill(x, positions, cos, sin, meta)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out

    def _forward_decode(self, x, positions, cos, sin, meta):
        block_table = meta["block_table_tensor"]
        b = block_table.shape[0]
        t = x.shape[0]
        s = t // b
        if t != b * s:
            raise ValueError(
                f"Decode got {t} tokens for {b} requests. The token count must "
                "be a multiple of the request count."
            )
        x3d = x.view(b, s, self.hidden_size)
        table = block_table.to(torch.int32)
        if not self._use_decode_kernel(x3d, table):
            q, k, v = self._project(x, cos, sin)
            self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
            kc, vc = self._gather_cache(block_table)
            attn = self._attend(
                q.view(b, s, self.heads_per_rank, self.head_dim),
                kc,
                vc,
                positions.view(b, s),
            )
            return self._finish(attn.reshape(t, -1), x)

        d, hpr, bsz = self.head_dim, self.heads_per_rank, meta["block_size"]
        half = d // 2

        # The kernel rotates the dim pairs (i, i + d / 2) and reads the first
        # half of cos and sin. The pass dims have cos 1 and sin 0. See
        # rope_head_ranges.
        def rope_input(c):
            c = c[:, :half].reshape(b, s, half).permute(2, 0, 1)
            return c.contiguous().to(self.dtype)

        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, t).to(torch.float32),
            bs=b,
            q_head=hpr,
            s_active=s,
            s_prior=meta["max_blocks_per_seq"] * bsz,
            start_pos=None,
            block_len=bsz,
        )
        # The kernel norm multiplies by its weight. Give it the (1 + w) scale.
        w_q, w_k = self._qk_gammas()
        out, k_new, v_new = NF.attention_decode(
            X=x3d,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.eps,
            rmsnorm_QK_pre_rope_W_Q=w_q,
            rmsnorm_QK_pre_rope_W_K=w_k,
            rmsnorm_QK_post_rope_enabled=False,
            cos=rope_input(cos),
            sin=rope_input(sin),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=self.k_cache.squeeze(1),
            V_cache=self.v_cache.squeeze(1),
            attention_mask=mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        # Without W_out the kernel gives [B, heads, D, S]. K_new is [D, B, S]
        # and V_new is [B, 1, S, D] for one KV head.
        attn = out.permute(0, 3, 1, 2).reshape(t, hpr * d)
        k_tok = k_new.permute(1, 2, 0).reshape(t, 1, d)
        v_tok = v_new.transpose(1, 2).reshape(t, 1, d)
        self._write_cache(k_tok, v_tok, meta["slot_mapping"], bsz)
        return self._finish(attn, x)

    def _forward_prefill(self, x, positions, cos, sin, meta):
        t = x.shape[0]
        block_table = meta["block_table_tensor"]
        q, k, v = self._project(x, cos, sin)
        # Write the cache first. The PyTorch path reads the full context, so
        # that a chunked prefill also sees the earlier chunks.
        self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
        vk = v.transpose(0, 1).contiguous()
        if not can_use_attention_cte(vk):
            kc, vc = self._gather_cache(block_table[0:1])
            attn = self._attend(q.unsqueeze(0), kc, vc, positions.view(1, -1))
            return self._finish(attn[0], x)

        prior = {}
        cached = meta.get("cached_seq_len")
        if cached is not None:
            # Prefill holds one request. The kernel uses the first ``cached``
            # prior tokens and shifts the causal mask by the same count. Set
            # the other prior tokens to 0, so that a NaN in an unwritten slot
            # cannot reach the output.
            used = cached.reshape(-1)[0:1]
            kc, vc = self._gather_cache(block_table[0:1])
            s_prior = kc.shape[2]
            idx = torch.arange(s_prior, device=x.device, dtype=used.dtype)
            seen = (idx < used).view(1, s_prior, 1)
            kp = torch.where(seen, kc[0], torch.zeros_like(kc[0]))
            vp = torch.where(seen, vc[0], torch.zeros_like(vc[0]))
            prior = {
                "k_prior": kp.transpose(1, 2).contiguous(),
                "v_prior": vp.contiguous(),
                "prior_used_len": used.to(torch.float32),
            }
        out = attention_cte(
            q.transpose(0, 1).contiguous(),
            k.permute(1, 2, 0).contiguous(),
            vk,
            self.scaling,
            **prior,
        )
        attn = out.transpose(0, 1).reshape(t, self.q_size)
        return self._finish(attn, x)
