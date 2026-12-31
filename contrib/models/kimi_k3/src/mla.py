# SPDX-License-Identifier: Apache-2.0
"""Multi-head latent attention of Kimi-K3, with the Kimi-K3.1 DSA indexer.

MLA (HF ``KimiMLAAttention``): no RoPE (``mla_use_nope``; the 64 "rope" dims
are a shared key part without rotation), softmax scale ``(nope + rope)**-0.5``,
and a sigmoid output gate ``g_proj`` before ``o_proj``. The cache row of a token
is ``[kv_a_layernorm(c_kv) | k_rot]`` (576 values), shared by all heads.

DSA indexer (Kimi-K3.1, checkpoint ``dsa_config``: ``index_rope_dim=0``,
``index_k_norm_type="layernorm"``; no Hadamard rotation, BF16 head gates):

* ``q = wq_b(q_lora)`` ``[T, n_heads, d]`` (``q_lora = q_a_layernorm(q_a_proj(x))``).
* ``k = LayerNorm(wk(x))`` ``[T, d]`` (fp32 LayerNorm, eps ``rms_norm_eps``), cached.
* ``w = bf16(weights_proj(x)) * n_heads**-0.5 * d**-0.5``.
* ``score[t, s] = sum_h w[t, h] * relu(q[t, h] . k[s])`` over causal ``s <= t``.
* The attention of query ``t`` reads only its ``index_topk`` best keys. With at
  most ``index_topk`` keys this is all of them, so it equals dense MLA.
"""

import torch
from torch import nn

from .cache import gather_context, write_rows
from .layers import KimiRMSNorm, Weight, all_reduce, heads_per_rank

MASK_VALUE = torch.finfo(torch.float32).min


class KimiIndexer(nn.Module):
    """DSA indexer of one Kimi-K3.1 MLA layer (replicated on every rank)."""

    def __init__(self, config):
        super().__init__()
        dt = config.torch_dtype
        self.n_heads = config.index_n_heads
        self.head_dim = d = config.index_head_dim
        self.topk = config.index_topk
        self.eps = config.rms_norm_eps
        self.wq_b = Weight((self.n_heads * d, config.q_lora_rank), dt)
        self.wk = Weight((d, config.hidden_size), dt)
        self.k_norm = Weight((d,), torch.float32, bias_shape=(d,))
        self.weights_proj = Weight((self.n_heads, config.hidden_size), dt)
        self.k_cache = None

    def keys(self, x: torch.Tensor) -> torch.Tensor:
        """``[T, d]`` fp32 LayerNorm keys."""
        k = self.wk(x).float()
        return torch.nn.functional.layer_norm(
            k, (self.head_dim,), self.k_norm.weight.float(), self.k_norm.bias.float(), self.eps
        )

    def scores(self, x: torch.Tensor, q_lora: torch.Tensor, ctx_keys: torch.Tensor):
        """Index scores ``[B, Tq, S]`` (fp32) of queries ``x`` ``[B, Tq, H]`` over ``ctx_keys`` ``[B, S, d]``."""
        q = self.wq_b(q_lora).float().unflatten(-1, (self.n_heads, self.head_dim))
        w = (self.weights_proj(x) * self.n_heads**-0.5).float() * self.head_dim**-0.5
        dots = torch.einsum("bthd,bsd->bths", q, ctx_keys.float())
        return torch.einsum("bths,bth->bts", torch.relu(dots), w)


class KimiMLAAttention(nn.Module):
    """MLA layer, heads sharded over TP. ``forward`` returns the all-reduced output.

    When the heads do not divide by the TP degree they are padded with zero heads
    (``heads_per_rank``): zero ``q_b_proj``, ``kv_b_proj`` and ``g_proj`` rows and
    zero ``o_proj`` columns. A zero head has ``v = 0``, so its attention output, and
    its input to ``o_proj``, is exactly 0 whatever its (uniform) softmax is.
    """

    def __init__(self, config, layer_idx: int, tp_group, world_size: int, rank: int):
        super().__init__()
        nh = config.num_attention_heads
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.indexer_name = f"layers.{layer_idx}.self_attn.indexer"
        self.tp_group, self.world_size = tp_group, world_size
        self.num_heads = h = heads_per_rank(nh, world_size)
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.v_dim = config.v_head_dim
        self.kv_lora = config.kv_lora_rank
        self.cache_dim = config.mla_cache_dim
        self.scaling = config.qk_head_dim**-0.5
        self.dtype = dt = config.torch_dtype
        hsz = config.hidden_size

        self.q_a_proj = Weight((config.q_lora_rank, hsz), dt)
        self.q_a_layernorm = KimiRMSNorm(config.q_lora_rank, 1e-6, dt)
        qk, nv = config.qk_head_dim, self.nope + self.v_dim
        self.q_b_proj = Weight((h * qk, config.q_lora_rank), dt, 0, rank, total=nh * qk)
        self.kv_a_proj_with_mqa = Weight((self.cache_dim, hsz), dt)
        self.kv_a_layernorm = KimiRMSNorm(self.kv_lora, 1e-6, dt)
        self.kv_b_proj = Weight((h * nv, self.kv_lora), dt, 0, rank, total=nh * nv)
        self.use_output_gate = config.mla_use_output_gate
        if self.use_output_gate:
            self.g_proj = Weight((h * self.v_dim, hsz), dt, 0, rank, total=nh * self.v_dim)
        self.o_proj = Weight((hsz, h * self.v_dim), dt, 1, rank, total=nh * self.v_dim)
        self.indexer = KimiIndexer(config) if config.is_dsa_layer(layer_idx) else None
        self.k_cache = None

    def forward(self, x: torch.Tensor, positions: torch.Tensor, attn_metadata) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]
        t = x.shape[0]
        pos = positions.to(torch.int64)
        # Requests and queries: prefill is one request of T queries; decode is T requests.
        if is_decode:
            b, tq = t, 1
            block_table = meta["block_table_tensor"][:t]
        else:
            b, tq = 1, t
            block_table = meta["block_table_tensor"][:1]

        q_lora = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(q_lora).view(t, self.num_heads, self.nope + self.rope)
        ckv = self.kv_a_proj_with_mqa(x)
        c, k_rot = ckv.split([self.kv_lora, self.rope], dim=-1)
        latent = torch.cat([self.kv_a_layernorm(c), k_rot], dim=-1)
        write_rows(self.k_cache, latent, meta["slot_mapping"])

        ctx = gather_context(self.k_cache, block_table)  # [B, S, 576]
        s = ctx.shape[1]
        kv = self.kv_b_proj(ctx[..., : self.kv_lora]).view(
            b, s, self.num_heads, self.nope + self.v_dim
        )
        k_nope, v = kv.split([self.nope, self.v_dim], dim=-1)
        k_rot_ctx = ctx[..., self.kv_lora :]

        qb = q.view(b, tq, self.num_heads, -1).float()
        scores = torch.einsum("bthd,bshd->bhts", qb[..., : self.nope], k_nope.float())
        scores = scores + torch.einsum(
            "bthd,bsd->bhts", qb[..., self.nope :], k_rot_ctx.float()
        )
        scores = scores * self.scaling

        qpos = pos.view(b, tq)
        kpos = torch.arange(s, device=x.device)
        allowed = kpos[None, None, :] <= qpos[:, :, None]  # [B, Tq, S]
        if self.indexer is not None:
            allowed = allowed & self._index_mask(x, q_lora, meta, block_table, allowed, b, tq)
        scores = scores.masked_fill(~allowed[:, None], MASK_VALUE)
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhts,bshd->bthd", probs, v.float()).to(self.dtype)
        out = out.reshape(t, self.num_heads * self.v_dim)
        if self.use_output_gate:
            out = out * torch.sigmoid(self.g_proj(x))
        out = self.o_proj(out)
        return all_reduce(out, self.tp_group, self.world_size)

    def _index_mask(self, x, q_lora, meta, block_table, allowed, b, tq):
        """Top-k key selection of the DSA indexer ``[B, Tq, S]`` (all True if S <= topk)."""
        idx = self.indexer
        write_rows(idx.k_cache, idx.keys(x), meta["slot_mapping"])
        keys = gather_context(idx.k_cache, block_table)  # [B, S, d]
        s = keys.shape[1]
        if s <= idx.topk:
            # Static shape check: every causal key fits in the top-k (dense MLA).
            return torch.ones_like(allowed)
        scores = idx.scores(
            x.view(b, tq, -1), q_lora.view(b, tq, -1), keys
        ).masked_fill(~allowed, MASK_VALUE)
        top = torch.topk(scores, idx.topk, dim=-1).indices
        return torch.zeros_like(allowed).scatter(-1, top, True)
