# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
BailingMoeV3 BF16 Implementation
================================

Implementation of BailingMoeV3 (Ling 3.0, for example Ling-3.0-tiny) for the
native Neuron backend and Model Runner V2.

The decoder stack mixes two token mixers:

* Kimi delta attention (KDA). This is a gated delta-rule linear attention with
  a per-channel decay and a short causal convolution on q, k and v. Each KDA
  layer keeps a convolution state and a recurrent state for each request in a
  paged recurrent state cache (a ``RecurrentLayerSpec`` in ``get_kv_spec``).
* Multi-latent attention (MLA) with a per-head sigmoid output gate. MLA keeps a
  key-only paged cache entry ``[kv_a_layernorm(c_kv) | roped k_rot]`` (576
  values) for each token.

The MLP of the first ``first_k_dense_replace`` layers is dense. The other
layers use routed experts (group-limited sigmoid routing with an expert bias)
and one shared expert.

Supported parallelism: TP (with SP in prefill).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    BailingMoeV3-specific code.

PARALLELISM SHARDING (TP degree ``ws``):
  MLA:  q_b_proj, kv_b_proj, g_proj by head. dense by input. The low-rank
        projections and their norms are replicated.
  KDA:  q/k/v/f/g projections, convolutions, A_log, dt_bias and b_proj by
        head. o_proj by input. o_norm is replicated.
  MoE:  The intermediate dim of each expert and of the shared expert is
        sharded. The router is replicated in FP32.
  Prefill: SP layout between layers. All-gather before each mixer and each
        MLP. Reduce-scatter after.
  Decode: all-reduce after each mixer and each MLP.

STEP CONTRACT (Model Runner V2):
  A prefill step holds one request, right-padded to the prefill bucket, and
  prefills the whole prompt (the factory refuses the settings in which a prompt
  prefills in more than one step). A decode step has one token for each row.
  A padding token or row has the KV slot of the null block 0. Each KDA layer
  reads the state page of each row (a new request, a cold row, reads zeros)
  and writes the new state to the same page. A padding row has the null page,
  which it reads as zeros and does not write.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import (
    KDA_STATE_NAMES,
    BailingMoeV3Config,
    check_tp_size,
    kda_state_layout,
)

logger = logging.getLogger(__name__)

# KDA chunk length and the sub-block length of the chunk algorithm.
KDA_CHUNK = 64
KDA_SUB_BLOCK = 16
# The epsilon of the q/k L2 norm of the KDA kernels.
_L2NORM_EPS = 1e-6
# Larger than each routing score, and finite in FP32.
_GROUP_MASK_PENALTY = 1.0e9


def _is_decode(meta: dict) -> bool:
    return meta["max_query_len"] <= meta["decode_token_threshold"]


def _valid_tokens(meta: dict) -> torch.Tensor:
    """Return the ``[T]`` mask of the real tokens of a step.

    A real token has a KV slot outside the null block 0. The runner gives a
    padding token slot 0 (or -1).
    """
    return meta["slot_mapping"] >= meta["block_size"]


# =============================================================================
# Section 1: Basic modules
# =============================================================================


class BailingMoeV3RMSNorm(nn.Module):
    """RMSNorm. Compute in FP32, cast to the input dtype, then scale.

    <-- MODEL-SPECIFIC: The HF order is ``weight * x_norm.to(input_dtype)``.
    """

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


class _Proj(nn.Module):
    """Bias-free linear layer with an ``[out, in]`` weight and an optional TP shard.

    ``shard_dim=0`` shards the output dim. ``shard_dim=1`` shards the input
    dim. ``shard_dim=None`` keeps the full weight on each rank.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        shard_dim: int | None,
        num_shards: int,
    ):
        super().__init__()
        out_r, in_r = out_features, in_features
        if shard_dim == 0:
            out_r = out_features // num_shards
        elif shard_dim == 1:
            in_r = in_features // num_shards
        self.weight = nn.Parameter(torch.empty(out_r, in_r, dtype=dtype))
        nn.init.normal_(self.weight, std=0.02)
        if shard_dim is not None:
            set_weight_loader(
                self.weight,
                sharding_weight_loader(
                    shard_dim=shard_dim,
                    shard_size=out_r if shard_dim == 0 else in_r,
                    num_shards=num_shards,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def _sharded_param(
    shape: tuple[int, ...], dtype: torch.dtype, num_shards: int
) -> nn.Parameter:
    """Return a parameter that the loader shards on dim 0."""
    param = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
    set_weight_loader(
        param,
        sharding_weight_loader(shard_dim=0, shard_size=shape[0], num_shards=num_shards),
    )
    return param


# =============================================================================
# Section 2: Rotary embedding
# <-- MODEL-SPECIFIC: Default RoPE on qk_rope_head_dim with the interleaved
# weight layout (``rope_interleave=True``).
# =============================================================================


class BailingMoeV3RotaryEmbedding(nn.Module):
    def __init__(self, config: BailingMoeV3Config):
        super().__init__()
        self.dim = config.qk_rope_head_dim
        self.base = config.rope_theta

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        exponent = (
            torch.arange(0, self.dim, 2, dtype=torch.int64, device=positions.device).to(
                torch.float32
            )
            / self.dim
        )
        inv_freq = 1.0 / (self.base**exponent)
        freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_interleave(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to ``x [T, H, d]`` with the HF interleaved layout.

    ``cos`` and ``sin`` have the shape ``[T, d]``.
    """
    t, h, d = x.shape
    x = x.view(t, h, d // 2, 2).transpose(-1, -2).reshape(t, h, d)
    return (x * cos[:, None, :]) + (_rotate_half(x) * sin[:, None, :])


# =============================================================================
# Section 3: Multi-latent attention with a head-wise output gate
# =============================================================================


class BailingMoeV3MLA(nn.Module):
    """MLA with a key-only paged cache.

    The cache stores ``[kv_a_layernorm(c_kv) (kv_lora_rank) | k_rot (rope dim)]``
    for each token. Each read applies ``kv_b_proj`` to the cached latent. This
    keeps the HF numerics: HF also computes k_nope and v from the normalized
    latent in the model dtype.
    """

    def __init__(self, config: BailingMoeV3Config, layer_idx: int, ws: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.attention"
        self.num_heads_per_rank = config.num_attention_heads // ws
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.cache_width = config.mla_cache_width
        self.scaling = self.qk_head_dim ** (-0.5)
        self.dtype = config.torch_dtype
        dtype = config.torch_dtype
        hidden = config.hidden_size
        heads = config.num_attention_heads

        # <-- MODEL-SPECIFIC: HF submodule names, so checkpoint keys map 1:1.
        self.q_a_proj = _Proj(hidden, config.q_lora_rank, dtype, None, ws)
        self.q_a_layernorm = BailingMoeV3RMSNorm(
            config.q_lora_rank, config.rms_norm_eps, dtype
        )
        # >>> PARALLELISM: Head-sharded up projections and gate <<<
        self.q_b_proj = _Proj(
            config.q_lora_rank, heads * self.qk_head_dim, dtype, 0, ws
        )
        self.kv_a_proj_with_mqa = _Proj(hidden, self.cache_width, dtype, None, ws)
        self.kv_a_layernorm = BailingMoeV3RMSNorm(
            config.kv_lora_rank, config.rms_norm_eps, dtype
        )
        self.kv_b_proj = _Proj(
            config.kv_lora_rank,
            heads * (self.qk_nope_head_dim + self.v_head_dim),
            dtype,
            0,
            ws,
        )
        self.g_proj = _Proj(hidden, heads, dtype, 0, ws)
        # >>> PARALLELISM: Row-parallel output projection <<<
        self.dense = _Proj(heads * self.v_head_dim, hidden, dtype, 1, ws)

        # Bound by bind_kv_cache. The runner forward adapter finds the cache
        # owner by ``k_cache`` and ``v_cache``. A key-only layer has no V.
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    def layer_spec(self) -> LayerSpec:
        return LayerSpec(
            name=self.layer_name,
            num_kv_heads=1,
            head_size=self.cache_width,
            dtype=self.dtype,
            key_only=True,
        )

    def _write_cache(self, entry: torch.Tensor, meta: dict) -> None:
        # paged_slot_indices sends a padding slot (-1, or the null block 0) to
        # the null block.
        block_idx, pos_idx = paged_slot_indices(
            meta["slot_mapping"], meta["block_size"], self.k_cache.shape[0]
        )
        head_idx = torch.zeros_like(block_idx)
        self.k_cache.index_put_(
            (block_idx, head_idx, pos_idx), entry.to(self.k_cache.dtype)
        )

    def _attend(
        self, q: torch.Tensor, rows: torch.Tensor, visible: torch.Tensor
    ) -> torch.Tensor:
        """Attend ``q [B, Tq, H, qk]`` over the key rows ``rows [B, L, cache_width]``.

        ``visible [B, Tq, L]`` is True for each key that a query can see. Each
        query sees a minimum of one key.
        """
        b, length, _ = rows.shape
        h = self.num_heads_per_rank
        latent = rows[..., : self.kv_lora_rank]
        k_rot = rows[..., self.kv_lora_rank :]
        kv = self.kv_b_proj(latent).view(
            b, length, h, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = torch.cat(
            (k_nope, k_rot[:, :, None, :].expand(b, length, h, self.qk_rope_head_dim)),
            dim=-1,
        )
        scores = (
            torch.einsum("bqhd,bkhd->bhqk", q.to(torch.float32), k.to(torch.float32))
            * self.scaling
        )
        scores = scores.masked_fill(~visible[:, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        return torch.einsum("bhqk,bkhd->bqhd", probs, v)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: dict,
        valid: torch.Tensor,
        is_decode: bool,
    ) -> torch.Tensor:
        if self.k_cache is None:
            raise RuntimeError(
                f"The KV cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        t = hidden_states.shape[0]
        h = self.num_heads_per_rank

        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(t, h, self.qk_head_dim)
        q_nope, q_rot = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        ckv = self.kv_a_proj_with_mqa(hidden_states)
        latent, k_rot = torch.split(
            ckv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        latent = self.kv_a_layernorm(latent)
        q_rot = apply_rotary_interleave(q_rot, cos, sin)
        k_rot = apply_rotary_interleave(k_rot[:, None, :], cos, sin)[:, 0, :]
        q = torch.cat((q_nope, q_rot), dim=-1)
        entry = torch.cat((latent, k_rot), dim=-1).to(self.k_cache.dtype)

        if is_decode:
            # One token for each row. Read the earlier context from the cache
            # before the write: the new token comes from ``entry``. A cached
            # row is visible when its position is before the query.
            block_table = meta["block_table_tensor"].clamp(min=0).to(torch.long)
            b, nb = block_table.shape
            block_size = self.k_cache.shape[2]
            cached = self.k_cache[block_table][:, :, 0]  # [B, nb, block, width]
            cached = cached.reshape(b, nb * block_size, self.cache_width)
            key_pos = torch.arange(
                nb * block_size, device=positions.device, dtype=positions.dtype
            )
            visible_cached = key_pos[None, :] < positions[:, None]
            # A row that the query does not see can hold the bytes of an
            # earlier request or uninitialized memory. Zero it, so that its
            # value row is finite and its zero softmax weight removes it.
            cached = torch.where(
                visible_cached[..., None], cached, torch.zeros_like(cached)
            )
            visible_new = torch.ones_like(visible_cached[:, :1])
            rows = torch.cat((cached, entry[:, None]), dim=1)
            visible = torch.cat((visible_cached, visible_new), dim=-1)
            out = self._attend(q[:, None], rows, visible[:, None])[:, 0]
        else:
            # One request that prefills the whole prompt: the queries attend
            # to the real tokens of this step, causally.
            idx = torch.arange(t, device=hidden_states.device)
            visible = (idx[None, :] <= idx[:, None]) & valid[None, :]
            out = self._attend(q[None], entry[None], visible[None])[0]

        self._write_cache(entry, meta)

        # <-- MODEL-SPECIFIC: Head-wise sigmoid gate on the attention output
        gate = torch.sigmoid(self.g_proj(hidden_states).to(torch.float32)).to(
            hidden_states.dtype
        )
        out = out * gate[:, :, None]
        return self.dense(out.reshape(t, h * self.v_head_dim))


# =============================================================================
# Section 4: Kimi delta attention
# =============================================================================


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + _L2NORM_EPS)


def _unit_lower_inverse(a: torch.Tensor) -> torch.Tensor:
    """Return ``(I + a)^-1`` for a strictly lower-triangular ``a [..., n, n]``.

    Use forward substitution, one row after the other. The loop length is
    static.
    """
    n = a.shape[-1]
    eye = torch.eye(n, dtype=a.dtype, device=a.device)
    rows = [eye[0].expand(a.shape[:-2] + (n,))]
    for r in range(1, n):
        prev = torch.stack(rows, dim=-2)  # [..., r, n]
        rows.append(eye[r] - torch.einsum("...c,...cd->...d", a[..., r, :r], prev))
    return torch.stack(rows, dim=-2)


def _block_unit_lower_inverse(a: torch.Tensor, block: int) -> torch.Tensor:
    """Return ``(I + a)^-1`` for a strictly lower-triangular ``a [..., C, C]``.

    Invert the diagonal blocks by forward substitution. Then compute each
    lower block with ``T_ij = -T_ii * sum_{k=j}^{i-1} A_ik T_kj``.
    """
    c = a.shape[-1]
    nb = c // block
    blk = a.reshape(a.shape[:-2] + (nb, block, nb, block)).transpose(-3, -2)
    # blk[..., i, j, :, :] is block (i, j).
    diag = _unit_lower_inverse(
        torch.stack([blk[..., i, i, :, :] for i in range(nb)], -3)
    )
    t_blocks: dict[tuple[int, int], torch.Tensor] = {}
    for i in range(nb):
        t_blocks[(i, i)] = diag[..., i, :, :]
    for i in range(1, nb):
        for j in range(i - 1, -1, -1):
            acc = blk[..., i, j, :, :] @ t_blocks[(j, j)]
            for k in range(j + 1, i):
                acc = acc + blk[..., i, k, :, :] @ t_blocks[(k, j)]
            t_blocks[(i, j)] = -(t_blocks[(i, i)] @ acc)
    zero = torch.zeros_like(diag[..., 0, :, :])
    row_list = [
        torch.cat([t_blocks.get((i, j), zero) for j in range(nb)], dim=-1)
        for i in range(nb)
    ]
    return torch.cat(row_list, dim=-2)


def _intra_chunk_scores(
    left: torch.Tensor,
    right: torch.Tensor,
    g: torch.Tensor,
    block: int,
    include_diagonal: bool,
) -> torch.Tensor:
    """Return ``M[t, s] = sum_d left[t, d] * right[s, d] * exp(g[t, d] - g[s, d])``.

    The inputs have the shape ``[..., C, K]``. ``g`` is the inclusive cumsum of
    the log decay inside the chunk, so it does not increase along ``t``. The
    result keeps ``s < t`` (or ``s <= t`` when ``include_diagonal``) and is 0
    elsewhere.

    Each exponent is 0 or less. A diagonal block uses the pairwise form. A
    lower block ``(i, j)`` factors at the last row ``r`` of block ``j``:
    ``exp(g_t - g_s) = exp(g_t - g_r) * exp(g_r - g_s)``. Both factors are 1
    or less, so the product cannot overflow.
    """
    c, k = g.shape[-2], g.shape[-1]
    nb = c // block
    lead = g.shape[:-2]
    gb = g.reshape(lead + (nb, block, k))
    lb = left.reshape(lead + (nb, block, k))
    rb = right.reshape(lead + (nb, block, k))
    g_ref = gb[..., -1, :]  # [..., nb, K]

    # Lower blocks: index [..., i, j, t, s].
    left_scaled = lb[..., :, None, :, :] * torch.exp(
        torch.clamp(gb[..., :, None, :, :] - g_ref[..., None, :, None, :], max=0.0)
    )
    right_scaled = rb * torch.exp(g_ref[..., :, None, :] - gb)
    off = torch.einsum("...ijtk,...jsk->...ijts", left_scaled, right_scaled)
    blk_idx = torch.arange(nb, device=g.device)
    lower_blocks = (blk_idx[:, None] > blk_idx[None, :]).to(g.dtype)
    off = off * lower_blocks[:, :, None, None]

    # Diagonal blocks: pairwise exponent.
    decay = torch.exp(
        torch.clamp(gb[..., :, None, :] - gb[..., None, :, :], max=0.0)
    )  # [..., nb, t, s, K]
    diag = (lb[..., :, None, :] * rb[..., None, :, :] * decay).sum(-1)
    tri = torch.tril(
        torch.ones(block, block, dtype=g.dtype, device=g.device),
        diagonal=0 if include_diagonal else -1,
    )
    diag = diag * tri
    eye_blocks = torch.eye(nb, dtype=g.dtype, device=g.device)
    full = off + diag[..., :, None, :, :] * eye_blocks[:, :, None, None]
    # [..., i, j, t, s] -> [..., i, t, j, s] -> [..., C, C]
    return full.transpose(-3, -2).reshape(lead + (c, c))


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int = KDA_CHUNK,
    sub_block: int = KDA_SUB_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the KDA delta rule over one sequence with the chunked WY form.

    The recurrence for each token is::

        S' = diag(exp(log_decay_t)) S
        S  = S' + beta_t k_t (v_t - S'^T k_t)^T
        o_t = S^T q_t

    Args:
        q, k: ``[T, H, K]`` FP32. Apply the L2 norm and the query scale first.
        v: ``[T, H, V]`` FP32.
        log_decay: ``[T, H, K]`` FP32, with values of 0 or less.
        beta: ``[T, H]`` FP32.
        initial_state: ``[H, K, V]`` FP32.

    Returns:
        ``(o [T, H, V], final_state [H, K, V])`` in FP32. A token with
        ``beta = 0`` and ``log_decay = 0`` does not change the state.
    """
    t, h, _ = k.shape
    vd = v.shape[-1]
    n = (t + chunk_size - 1) // chunk_size
    pad = n * chunk_size - t
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))

    def chunks(x: torch.Tensor) -> torch.Tensor:
        # [T, H, D] -> [H, N, C, D]
        return x.reshape(n, chunk_size, h, x.shape[-1]).permute(2, 0, 1, 3)

    qc, kc, vc, gc = chunks(q), chunks(k), chunks(v), chunks(log_decay)
    bc = beta.reshape(n, chunk_size, h).permute(2, 0, 1)  # [H, N, C]
    g = torch.cumsum(gc, dim=2)

    a = _intra_chunk_scores(kc, kc, g, sub_block, include_diagonal=False)
    a = a * bc[..., :, None]
    p = _intra_chunk_scores(qc, kc, g, sub_block, include_diagonal=True)
    t_inv = _block_unit_lower_inverse(a, sub_block)

    u_tilde = t_inv @ (bc[..., None] * vc)  # [H, N, C, V]
    w = t_inv @ (bc[..., None] * kc * torch.exp(g))  # [H, N, C, K]
    q_decayed = qc * torch.exp(g)
    g_last = g[..., -1, :]  # [H, N, K]
    k_decayed = kc * torch.exp(g_last[..., None, :] - g)
    chunk_decay = torch.exp(g_last)

    state = initial_state
    outputs = []
    for i in range(n):
        u = u_tilde[:, i] - w[:, i] @ state
        outputs.append(q_decayed[:, i] @ state + p[:, i] @ u)
        state = (
            chunk_decay[:, i, :, None] * state + k_decayed[:, i].transpose(-1, -2) @ u
        )
    o = torch.stack(outputs, dim=1)  # [H, N, C, V]
    o = o.permute(1, 2, 0, 3).reshape(n * chunk_size, h, vd)[:t]
    return o, state


def recurrent_kda_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one KDA token for each batch row.

    Args:
        q, k, log_decay: ``[B, H, K]`` FP32.
        v: ``[B, H, V]`` FP32.
        beta: ``[B, H]`` FP32.
        state: ``[B, H, K, V]`` FP32.

    Returns:
        ``(o [B, H, V], new_state [B, H, K, V])``.
    """
    state = torch.exp(log_decay)[..., None] * state
    kv_mem = torch.einsum("bhkv,bhk->bhv", state, k)
    u = beta[..., None] * (v - kv_mem)
    state = state + k[..., :, None] * u[..., None, :]
    o = torch.einsum("bhkv,bhk->bhv", state, q)
    return o, state


class _ShortConv(nn.Module):
    """Depthwise causal convolution with SiLU. The HF weight has the shape ``[D, 1, W]``.

    The state holds the last ``W - 1`` inputs of the request as ``[W - 1, D]``.
    """

    def __init__(self, dim: int, kernel_size: int, dtype: torch.dtype, ws: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = _sharded_param((dim // ws, 1, kernel_size), dtype, ws)

    def _taps(self) -> torch.Tensor:
        return self.weight[:, 0, :].to(torch.float32).transpose(0, 1)  # [W, D]

    def forward_prefill(
        self, x: torch.Tensor, state: torch.Tensor, num_real: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convolve ``x [T, D]`` after ``state [W - 1, D]``.

        Returns the output and the new state: the ``W - 1`` inputs before the
        first padding token.
        """
        t = x.shape[0]
        w = self.kernel_size
        xp = torch.cat((state.to(x.dtype), x), dim=0)  # [T + W - 1, D]
        taps = self._taps()
        y = xp[0:t].to(torch.float32) * taps[0]
        for j in range(1, w):
            y = y + xp[j : j + t].to(torch.float32) * taps[j]
        y = F.silu(y).to(x.dtype)
        idx = num_real + torch.arange(w - 1, device=x.device, dtype=num_real.dtype)
        return y, torch.index_select(xp, 0, idx)

    def forward_decode(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convolve one token for each row. ``x [B, D]``, ``state [B, W - 1, D]``."""
        xp = torch.cat((state.to(x.dtype), x[:, None, :]), dim=1)  # [B, W, D]
        y = (xp.to(torch.float32) * self._taps()[None]).sum(dim=1)
        return F.silu(y).to(x.dtype), xp[:, 1:]


class _GatedRMSNorm(nn.Module):
    """``rmsnorm(x) * weight * sigmoid(gate)`` in FP32 (the fla ``FusedRMSNormGated``)."""

    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = xf * self.weight.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))
        return out.to(x.dtype)


class BailingMoeV3KDA(nn.Module):
    """Kimi delta attention with a paged conv and recurrent state for each request."""

    def __init__(self, config: BailingMoeV3Config, layer_idx: int, ws: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.attention"
        self.num_heads_per_rank = config.num_attention_heads // ws
        self.head_dim = config.head_dim
        self.lower_bound = float(config.kda_lower_bound)
        self.conv_size = config.short_conv_kernel_size
        dtype = config.torch_dtype
        self.dtype = dtype
        hidden = config.hidden_size
        proj = config.num_attention_heads * config.head_dim
        self.proj_per_rank = proj // ws

        # <-- MODEL-SPECIFIC: HF submodule names, so checkpoint keys map 1:1.
        # >>> PARALLELISM: Each projection is sharded by head <<<
        self.q_proj = _Proj(hidden, proj, dtype, 0, ws)
        self.k_proj = _Proj(hidden, proj, dtype, 0, ws)
        self.v_proj = _Proj(hidden, proj, dtype, 0, ws)
        self.q_conv1d = _ShortConv(proj, self.conv_size, dtype, ws)
        self.k_conv1d = _ShortConv(proj, self.conv_size, dtype, ws)
        self.v_conv1d = _ShortConv(proj, self.conv_size, dtype, ws)
        # <-- MODEL-SPECIFIC: keep the decay parameters in FP32, as the
        # checkpoint stores them.
        self.A_log = _sharded_param((self.num_heads_per_rank,), torch.float32, ws)
        self.f_proj = _Proj(hidden, proj, dtype, 0, ws)
        self.dt_bias = _sharded_param((self.proj_per_rank,), torch.float32, ws)
        self.b_proj = _Proj(hidden, config.num_attention_heads, dtype, 0, ws)
        self.g_proj = _Proj(hidden, proj, dtype, 0, ws)
        self.o_norm = _GatedRMSNorm(config.head_dim, config.rms_norm_eps, dtype)
        # >>> PARALLELISM: Row-parallel output projection <<<
        self.o_proj = _Proj(proj, hidden, dtype, 1, ws)

        shapes, dtypes = kda_state_layout(config, ws)
        self.state_shapes = shapes
        self.state_dtypes = dtypes
        # Bound by bind_kv_cache. The runner forward adapter finds the module
        # by ``state_cache_bases``.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

    def recurrent_layer_spec(self) -> RecurrentLayerSpec:
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

        return RecurrentLayerSpec(
            name=self.layer_name,
            state_shapes=self.state_shapes,
            state_dtypes=self.state_dtypes,
            state_names=KDA_STATE_NAMES,
            state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

    def _log_decay(self, f: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: the fla KDA gate with use_gate_in_kernel and a
        # lower bound: lower_bound * sigmoid(exp(A_log) * (f + dt_bias)).
        lead = f.shape[:-1]
        f = f.to(torch.float32).view(lead + (self.num_heads_per_rank, self.head_dim))
        dt_bias = self.dt_bias.to(torch.float32).view(
            self.num_heads_per_rank, self.head_dim
        )
        a = torch.exp(self.A_log.to(torch.float32))[:, None]
        return self.lower_bound * torch.sigmoid(a * (f + dt_bias))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        is_decode: bool,
    ) -> torch.Tensor:
        """Run the mixer for each request row of the step.

        Args:
            hidden_states: ``[T, hidden]``, the full step (after the SP gather).
            attn_metadata: The step metadata, with the state pages of this layer.
            valid: ``[T]`` mask of the real tokens. In prefill the step holds
                one request, and its real tokens come first.
            is_decode: Whether the step is a decode step (one token per row).
        """
        from vllm_neuron.functional.recurrent_state import (
            read_mamba_state_pages,
            write_mamba_state_pages,
        )

        if not self.state_cache_bases:
            raise RuntimeError(
                f"The state cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.layer_name]
        read_pages = meta["recurrent_state_read_page_ids"]
        rows = read_pages.shape[0]
        # A cold row (a new request) and an invalid page read zeros.
        conv_state, rec_state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            read_pages,
            cold=meta["recurrent_state_cold"],
        )
        t = hidden_states.shape[0]
        h, d = self.num_heads_per_rank, self.head_dim

        q_lin = self.q_proj(hidden_states)
        k_lin = self.k_proj(hidden_states)
        v_lin = self.v_proj(hidden_states)
        log_decay = self._log_decay(self.f_proj(hidden_states))  # [T, H, K]
        beta = torch.sigmoid(self.b_proj(hidden_states).to(torch.float32))  # [T, H]

        if is_decode:
            if rows != t:
                raise ValueError(
                    f"Decode has {t} tokens and {rows} state rows. This model "
                    "supports one decode token for each row."
                )
            q, q_state = self.q_conv1d.forward_decode(q_lin, conv_state[:, 0])
            k, k_state = self.k_conv1d.forward_decode(k_lin, conv_state[:, 1])
            v, v_state = self.v_conv1d.forward_decode(v_lin, conv_state[:, 2])
            qf = _l2norm(q.view(t, h, d).to(torch.float32)) * (d**-0.5)
            kf = _l2norm(k.view(t, h, d).to(torch.float32))
            vf = v.view(t, h, d).to(torch.float32)
            o, rec_new = recurrent_kda_step(qf, kf, vf, log_decay, beta, rec_state)
            conv_new = torch.stack((q_state, k_state, v_state), dim=1)
        else:
            if rows != 1:
                raise ValueError(
                    f"A prefill step has {rows} state rows. This model prefills "
                    "one request in each step."
                )
            num_real = valid.to(torch.int64).sum().reshape(1)
            q, q_state = self.q_conv1d.forward_prefill(
                q_lin, conv_state[0, 0], num_real
            )
            k, k_state = self.k_conv1d.forward_prefill(
                k_lin, conv_state[0, 1], num_real
            )
            v, v_state = self.v_conv1d.forward_prefill(
                v_lin, conv_state[0, 2], num_real
            )
            # A padding token gets k = 0, beta = 0 and log_decay = 0, so it
            # keeps the recurrent state.
            maskf = valid.to(torch.float32)
            qf = _l2norm(q.view(t, h, d).to(torch.float32)) * (d**-0.5)
            kf = _l2norm(k.view(t, h, d).to(torch.float32)) * maskf[:, None, None]
            vf = v.view(t, h, d).to(torch.float32)
            log_decay = log_decay * maskf[:, None, None]
            beta = beta * maskf[:, None]
            o, rec_last = chunk_kda(qf, kf, vf, log_decay, beta, rec_state[0])
            rec_new = rec_last[None]
            conv_new = torch.stack((q_state, k_state, v_state), dim=0)[None]

        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"],
            [conv_new.to(self.state_dtypes[0]), rec_new.to(self.state_dtypes[1])],
        )

        # The fla kernels return o in the dtype of v.
        o = o.to(hidden_states.dtype)
        gate = self.g_proj(hidden_states).view(t, h, d)
        o = self.o_norm(o, gate)
        return self.o_proj(o.reshape(t, h * d))


# =============================================================================
# Section 5: MLP and mixture of experts
# =============================================================================


class BailingMoeV3MLP(nn.Module):
    """SwiGLU MLP with a TP-sharded intermediate dim. Returns a partial sum."""

    def __init__(self, hidden: int, intermediate: int, dtype: torch.dtype, ws: int):
        super().__init__()
        self.gate_proj = _Proj(hidden, intermediate, dtype, 0, ws)
        self.up_proj = _Proj(hidden, intermediate, dtype, 0, ws)
        self.down_proj = _Proj(intermediate, hidden, dtype, 1, ws)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _top_rank_mask(x: torch.Tensor, k: int) -> torch.Tensor:
    """Return an FP32 mask of the ``k`` largest values on the last dim of ``x``.

    The mask is 1.0 for a selected value and 0.0 for the other values. For
    equal values, the lower index has the higher rank. The function uses
    pairwise comparisons only, with no ``topk`` or ``scatter``.
    """
    n = x.shape[-1]
    idx = torch.arange(n, device=x.device)
    # before[i, j] is True when index j comes before index i in an equal pair.
    before = idx[None, :] < idx[:, None]
    xi = x[..., :, None]
    xj = x[..., None, :]
    beats = (xj > xi) | ((xj == xi) & before)
    rank = beats.to(torch.float32).sum(dim=-1)
    return (rank < k).to(torch.float32)


def _one_hot(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Return the FP32 one-hot ``[..., n]`` of ``idx`` with comparisons only."""
    return (idx[..., None] == torch.arange(n, device=idx.device)).to(torch.float32)


class BailingMoeV3Router(nn.Module):
    """Group-limited sigmoid router with an expert bias, in FP32.

    <-- MODEL-SPECIFIC: The math of the HF ``BailingMoeV3Gate``. The router
    weight and the expert bias stay in FP32.
    """

    def __init__(self, config: BailingMoeV3Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(
            torch.zeros(config.num_experts, config.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        # HF keeps expert_bias as a buffer. The loader fills parameters only,
        # so this module keeps it as a parameter.
        self.expert_bias = nn.Parameter(
            torch.zeros(config.num_experts, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(topk_idx [T, k], topk_weight [T, k] FP32)``.

        The group steps use comparisons and sums only. The single ``topk`` is a
        2-D ``topk`` on the last dim.
        """
        t = x.shape[0]
        per_group = self.num_experts // self.n_group
        logits = F.linear(x.to(torch.float32), self.weight.to(torch.float32))
        scores = torch.sigmoid(logits)
        routing = scores + self.expert_bias.to(torch.float32)

        # The score of a group is the sum of its 2 largest routing scores.
        grouped = routing.view(t, self.n_group, per_group)
        group_scores = (grouped * _top_rank_mask(grouped, 2)).sum(dim=-1)
        group_mask = _top_rank_mask(group_scores, self.topk_group)
        score_mask = (
            group_mask[:, :, None].expand(t, self.n_group, per_group).reshape(t, -1)
        )
        # A finite penalty keeps the experts of the other groups out of the top k.
        masked = routing - (1.0 - score_mask) * _GROUP_MASK_PENALTY
        topk_idx = torch.topk(masked, k=self.top_k, dim=-1)[1]

        weights = (_one_hot(topk_idx, self.num_experts) * scores[:, None, :]).sum(
            dim=-1
        )
        if self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, weights * self.routed_scaling_factor


def dense_routing_weights(
    topk_idx: torch.Tensor, topk_weight: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Expand the top-k routing weights to FP32 ``[T, num_experts]``.

    The function uses a one-hot product in place of ``scatter``.
    """
    onehot = _one_hot(topk_idx, num_experts)
    return (onehot * topk_weight.to(torch.float32)[:, :, None]).sum(dim=1)


def _fused_gate_up_loader(
    num_experts: int, shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Fuse ``[gate_0, up_0, gate_1, up_1, ...]`` into ``[E * 2 * I_r, D]``."""

    def transform(slices, rank: int) -> torch.Tensor:
        if len(slices) != 2 * num_experts:
            raise ValueError(
                f"The fused gate/up loader got {len(slices)} tensors. It needs "
                f"{2 * num_experts} (gate and up for each expert)."
            )
        start = (rank % num_shards) * shard_size
        end = start + shard_size
        return torch.cat([s[start:end, :] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _fused_down_loader(
    num_experts: int, shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Fuse ``[down_0, down_1, ...]`` into ``[D, E * I_r]``."""

    def transform(slices, rank: int) -> torch.Tensor:
        if len(slices) != num_experts:
            raise ValueError(
                f"The fused down loader got {len(slices)} tensors. It needs "
                f"{num_experts} (one for each expert)."
            )
        start = (rank % num_shards) * shard_size
        end = start + shard_size
        return torch.cat([s[:, start:end] for s in slices], dim=1)

    return SafetensorsWeightLoader(transform=transform)


class BailingMoeV3Experts(nn.Module):
    """All routed experts as two dense matmuls on each rank.

    >>> PARALLELISM: The intermediate dim of each expert is TP-sharded. Each
    rank computes all experts for all tokens, scales the activations with the
    dense routing weights, and returns a partial sum.
    """

    def __init__(self, config: BailingMoeV3Config, ws: int):
        super().__init__()
        self.num_experts = config.num_experts
        self.inter_per_rank = config.moe_intermediate_size // ws
        e, i_r, d = self.num_experts, self.inter_per_rank, config.hidden_size
        dtype = config.torch_dtype
        self.gate_up_weight = nn.Parameter(
            torch.empty(e * 2 * i_r, d, dtype=dtype), requires_grad=False
        )
        self.down_weight = nn.Parameter(
            torch.empty(d, e * i_r, dtype=dtype), requires_grad=False
        )
        nn.init.normal_(self.gate_up_weight, std=0.02)
        nn.init.normal_(self.down_weight, std=0.02)
        set_weight_loader(self.gate_up_weight, _fused_gate_up_loader(e, i_r, ws))
        set_weight_loader(self.down_weight, _fused_down_loader(e, i_r, ws))

    def forward(self, x: torch.Tensor, dense_weights: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        gu = F.linear(x, self.gate_up_weight).view(t, self.num_experts, 2, -1)
        act = F.silu(gu[:, :, 0]) * gu[:, :, 1]
        act = (act.to(torch.float32) * dense_weights[:, :, None]).to(x.dtype)
        return F.linear(act.reshape(t, -1), self.down_weight)


class BailingMoeV3SparseMoeBlock(nn.Module):
    def __init__(self, config: BailingMoeV3Config, ws: int):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate = BailingMoeV3Router(config)
        self.experts = BailingMoeV3Experts(config, ws)
        self.shared_experts = None
        if config.num_shared_experts:
            self.shared_experts = BailingMoeV3MLP(
                config.hidden_size,
                config.moe_shared_expert_intermediate_size * config.num_shared_experts,
                config.torch_dtype,
                ws,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topk_idx, topk_weight = self.gate(x)
        dense_weights = dense_routing_weights(topk_idx, topk_weight, self.num_experts)
        out = self.experts(x, dense_weights)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out


# =============================================================================
# Section 6: Decoder layer and model
# =============================================================================


class BailingMoeV3DecoderLayer(nn.Module):
    def __init__(self, config: BailingMoeV3Config, layer_idx: int, tp_group):
        super().__init__()
        self.tp_group = tp_group
        self.world_size = tp_group.world_size
        ws = self.world_size
        self.is_mla = config.is_mla_layer(layer_idx)
        if self.is_mla:
            self.attention = BailingMoeV3MLA(config, layer_idx, ws)
        else:
            self.attention = BailingMoeV3KDA(config, layer_idx, ws)
        if config.is_moe_layer(layer_idx):
            self.mlp = BailingMoeV3SparseMoeBlock(config, ws)
        else:
            self.mlp = BailingMoeV3MLP(
                config.hidden_size, config.intermediate_size, config.torch_dtype, ws
            )
        self.input_layernorm = BailingMoeV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = BailingMoeV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    # >>> PARALLELISM: SP gather before and reduce after each block <<<
    def _gather(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        if not is_decode and self.world_size > 1:
            return self.tp_group.all_gather(x, dim=0)
        return x

    def _reduce(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        if self.world_size > 1:
            if not is_decode:
                return self.tp_group.reduce_scatter(x, dim=0)
            self.tp_group.all_reduce(x)
        return x

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_metadata: dict,
        mla_meta: dict,
        valid: torch.Tensor,
        is_decode: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self._gather(self.input_layernorm(hidden_states), is_decode)
        if self.is_mla:
            meta = attn_metadata[self.attention.layer_name]
            x = self.attention(x, positions, cos, sin, meta, valid, is_decode)
        else:
            x = self.attention(x, attn_metadata, valid, is_decode)
        hidden_states = residual + self._reduce(x, is_decode)

        residual = hidden_states
        x = self._gather(self.post_attention_layernorm(hidden_states), is_decode)
        x = self.mlp(x)
        return residual + self._reduce(x, is_decode)


class BailingMoeV3Model(nn.Module):
    def __init__(self, config: BailingMoeV3Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.word_embeddings = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.word_embeddings.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.word_embeddings.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            BailingMoeV3DecoderLayer(config, i, self.tp_group)
            for i in range(config.num_hidden_layers)
        )
        self.norm = BailingMoeV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = BailingMoeV3RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        mla_meta: dict,
        valid: torch.Tensor,
        is_decode: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.word_embeddings(
            input_ids, scatter_tokens=not is_decode, rank=rank
        )
        cos, sin = self.rotary_emb(positions, self.config.torch_dtype)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                cos,
                sin,
                attn_metadata,
                mla_meta,
                valid,
                is_decode,
            )
        hidden_states = self.norm(hidden_states)
        # >>> PARALLELISM: SP - all-gather to rebuild the full sequence <<<
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: Language model head
# =============================================================================


class BailingMoeV3ForCausalLM(nn.Module):
    def __init__(self, config: BailingMoeV3Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)

        self.model = BailingMoeV3Model(config)
        self.first_mla_layer = f"layers.{config.mla_layers[0]}.attention"

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        # >>> PARALLELISM: Column-parallel LM head (untied) <<<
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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                "BailingMoeV3 on Neuron does not support prompt embeddings. "
                "Give input_ids."
            )
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "BailingMoeV3 on Neuron does not support speculative decoding. "
                "Disable speculative decoding."
            )
        positions = positions.to(torch.int32)
        mla_meta = attn_metadata[self.first_mla_layer]
        is_decode = _is_decode(mla_meta)
        valid = _valid_tokens(mla_meta)
        t = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if not is_decode and ((t <= self.world_size) or (t % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({t}) must be larger than and a multiple of "
                f"world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata, mla_meta, valid, is_decode, rank=rank
        )
        if sampling_positions is not None:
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
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig):
        config = BailingMoeV3Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache and recurrent state -----------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare one cache entry for each decoder layer, in layer order."""
        layers: list = []
        for layer in self.model.layers:
            if layer.is_mla:
                layers.append(layer.attention.layer_spec())
            else:
                layers.append(layer.attention.recurrent_layer_spec())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the MLA key caches and the KDA state views."""
        from vllm_neuron.functional.recurrent_state import (
            prepare_mamba_state_cache_access,
        )

        for layer in self.model.layers:
            attn = layer.attention
            views = kv_caches.get(attn.layer_name)
            if views is None:
                raise KeyError(
                    f"The cache for layer {attn.layer_name} is not initialized."
                )
            if layer.is_mla:
                if len(views) != 1:
                    raise ValueError(
                        f"The cache of {attn.layer_name} has {len(views)} tensors, "
                        "but a key-only layer needs 1."
                    )
                cache = views[0]
                if cache.dtype != attn.dtype:
                    raise NotImplementedError(
                        f"KV cache dtype {cache.dtype} is not supported for "
                        f"BailingMoeV3. Use kv_cache_dtype='auto' ({attn.dtype})."
                    )
                if (
                    cache.ndim != 4
                    or cache.shape[1] != 1
                    or cache.shape[3] != (attn.cache_width)
                ):
                    raise ValueError(
                        f"The key cache of {attn.layer_name} has the shape "
                        f"{tuple(cache.shape)}. It needs [blocks, 1, block_size, "
                        f"{attn.cache_width}]."
                    )
                attn.k_cache = cache
                continue

            if len(views) != len(attn.state_shapes):
                raise ValueError(
                    f"The state cache of {attn.layer_name} has {len(views)} views. "
                    f"It needs {len(attn.state_shapes)}."
                )
            for view, shape, dtype in zip(
                views, attn.state_shapes, attn.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {attn.layer_name} has the shape "
                        f"{tuple(view.shape[1:])} and the dtype {view.dtype}. "
                        f"It needs {tuple(shape)} and {dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            attn.state_cache_bases = tuple(bases)
            attn.state_cache_layout = layout

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the parameter-to-checkpoint-key map.

        Most parameters have the HF name, so the identity map applies. The
        fused expert parameters read all expert tensors of the layer.
        """
        mappings: dict[str, str | list[str]] = {}
        for i, layer in enumerate(self.model.layers):
            if not isinstance(layer.mlp, BailingMoeV3SparseMoeBlock):
                continue
            prefix = f"model.layers.{i}.mlp.experts"
            n = layer.mlp.num_experts
            gate_up: list[str] = []
            for e in range(n):
                gate_up.append(f"{prefix}.{e}.gate_proj.weight")
                gate_up.append(f"{prefix}.{e}.up_proj.weight")
            mappings[f"{prefix}.gate_up_weight"] = gate_up
            mappings[f"{prefix}.down_weight"] = [
                f"{prefix}.{e}.down_proj.weight" for e in range(n)
            ]
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of this rank from the safetensors checkpoint.

        Each tensor is cast to the dtype of its parameter: the router weight,
        the expert bias, ``A_log`` and ``dt_bias`` stay FP32.

        Raises:
            RuntimeError: The checkpoint has no tensor for a parameter.
        """
        mappings = self.checkpoint_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(result.missing_keys)} "
                f"parameters, for example {result.missing_keys[:5]}."
            )
        params = dict(self.named_parameters())
        state_dict = {}
        for name, tensor in result.state_dict.items():
            target = params[name].dtype
            state_dict[name] = tensor if tensor.dtype == target else tensor.to(target)
        self.load_state_dict(state_dict, strict=False, assign=True)
        logger.info(
            "Loaded %d BailingMoeV3 parameters for rank %d of %d.",
            len(state_dict),
            self.rank,
            self.world_size,
        )

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Do nothing during CPU compile. Tracing does not need the weights."""
        return None
