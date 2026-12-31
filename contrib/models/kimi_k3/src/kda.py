# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention (KDA), the linear-attention layer of Kimi-K3.

Math (HF ``KimiDeltaAttention`` with fla ``chunk_kda`` / ``fused_recurrent_kda``,
``use_qk_l2norm_in_kernel``, ``use_gate_in_kernel``, ``use_beta_sigmoid_in_kernel``,
``safe_gate`` / ``lower_bound``):

* ``q, k, v = silu(causal_conv1d(proj(x)))`` with a depthwise kernel of 4 taps.
* ``q = l2norm(q) * K**-0.5``, ``k = l2norm(k)`` (eps 1e-6, fla ``l2norm_fwd``).
* Per-channel log decay ``g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))``
  (fla ``naive_kda_lowerbound_gate``), or ``-exp(A_log) * softplus(...)`` without a bound.
* ``beta = sigmoid(b_proj(x))``.
* Per head: ``S = diag(exp(g_t)) S``; ``S += k_t (beta_t (v_t - S^T k_t))^T``; ``o_t = S^T q_t``
  (fla ``naive_recurrent_kda``; ``S`` is ``[K, V]``).
* ``o = o_proj(rmsnorm(o) * o_norm * sigmoid(g_proj(x)))`` per head.

Prefill uses the chunked (WY) form of fla ``naive_chunk_kda`` with a static chunk
loop; decode runs one recurrence step.

State in the paged cache
------------------------
The runner has no recurrent-state cache. Each KDA layer instead declares a
key-only cache whose block holds one *state snapshot*: the fp32 recurrent state
and the conv window after the last token written to that block. A step at
absolute position ``p0`` reads the snapshot of the block that holds ``p0 - 1``
and writes the snapshot of every block it completes plus the block of its last
real token. This keeps three properties:

* Chunked prefill: the next chunk reads the snapshot of its predecessor token.
* Decode: the step reads the block of ``p - 1`` and overwrites the block of ``p``.
* Prefix caching: vLLM caches only full blocks, and the snapshot of a full block
  is the state after its last token. A block hash chains its whole prefix, so
  a cache hit of ``n`` blocks restores exactly the state after ``n * block_size``
  tokens.

To place block boundaries on chunk boundaries, prefill shifts the tokens into a
virtual sequence that starts at an absolute position that is a multiple of the
chunk size (``block_size % chunk_size == 0``); the shifted-in slots and the
padding tokens are identity steps (``g = 0``, ``beta = 0``).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from .cache import NULL_BLOCK, block_of_position, safe_blocks, snapshot_from_rows, snapshot_to_rows
from .layers import KimiRMSNorm, Weight, all_reduce, heads_per_rank, row_shard_loader

L2_EPS = 1e-6
DEFAULT_CHUNK = 16


# =============================================================================
# Math
# =============================================================================


def l2norm(x: torch.Tensor, eps: float = L2_EPS) -> torch.Tensor:
    """fla ``l2norm_fwd``: ``x / sqrt(sum(x^2) + eps)`` over the last dim, in fp32."""
    x = x.float()
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def kda_gate(
    g: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float | None
) -> torch.Tensor:
    """Log-space decay ``[..., H, K]`` from the raw gate ``[..., H, K]`` (fp32)."""
    h, kdim = g.shape[-2:]
    x = g.float() + dt_bias.float().view(h, kdim)
    a = a_log.float().exp().view(h, 1)
    if lower_bound is None:
        return -a * F.softplus(x)
    return lower_bound * torch.sigmoid(a * x)


def kda_chunk_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked gated delta rule (fla ``naive_chunk_kda`` math), one sequence.

    Args:
        q: ``[N, H, K]`` scaled, normalized queries (fp32). ``N % chunk_size == 0``.
        k: ``[N, H, K]`` normalized keys.
        v: ``[N, H, V]`` values.
        g: ``[N, H, K]`` log decays (``<= 0``).
        beta: ``[N, H]``.
        initial_state: ``[H, K, V]``.
        chunk_size: tokens per chunk.

    Returns:
        ``o`` ``[N, H, V]`` and the states after each chunk ``[N / C, H, K, V]``.
    """
    n, h, kd = q.shape
    vd = v.shape[-1]
    c = chunk_size
    nc = n // c

    def chunks(x):  # [N, H, ...] -> [nc, H, C, ...]
        return x.reshape(nc, c, h, *x.shape[2:]).transpose(1, 2)

    q, k, v, g = (chunks(t.float()) for t in (q, k, v, g))
    beta = chunks(beta.float())  # [nc, H, C]
    gc = g.cumsum(dim=2)  # [nc, H, C, K]

    idx = torch.arange(c, device=q.device)
    lower_incl = idx[:, None] >= idx[None, :]  # j <= i
    lower_strict = idx[:, None] > idx[None, :]  # j < i
    # exp(gc_i - gc_j) for j <= i (<= 1); 0 above the diagonal.
    diff = gc[:, :, :, None, :] - gc[:, :, None, :, :]  # [nc, H, C, C, K]
    decay = torch.exp(torch.clamp(diff, max=0.0)) * lower_incl[:, :, None]

    akk = torch.einsum("nhid,nhjd,nhijd->nhij", k, k, decay)
    neg = -(akk * beta[..., :, None]) * lower_strict  # -L, strictly lower

    # (I + L)^-1 by forward substitution (fla naive_chunk_kda), row by row.
    rows = [neg[..., 0, :]]
    for i in range(1, c):
        prev = torch.stack(rows, dim=-2)  # [nc, H, i, C]
        rows.append(neg[..., i, :] + torch.einsum("nhm,nhmc->nhc", neg[..., i, :i], prev))
    tmat = (torch.stack(rows, dim=-2) + torch.eye(c, device=q.device)) * beta[..., None, :]

    w = tmat @ (torch.exp(gc) * k)  # [nc, H, C, K]
    u = tmat @ v  # [nc, H, C, V]
    aqk = torch.einsum("nhid,nhjd,nhijd->nhij", q, k, decay)  # j <= i

    state = initial_state.float()
    outs, states = [], []
    for i in range(nc):
        v_new = u[i] - w[i] @ state  # [H, C, V]
        outs.append((q[i] * torch.exp(gc[i])) @ state + aqk[i] @ v_new)
        g_last = gc[i][:, -1, :]  # [H, K]
        state = state * torch.exp(g_last)[..., None] + (
            torch.exp(g_last[:, None, :] - gc[i]) * k[i]
        ).transpose(-1, -2) @ v_new
        states.append(state)
    o = torch.stack(outs, dim=0)  # [nc, H, C, V]
    o = o.transpose(1, 2).reshape(n, h, vd)
    return o, torch.stack(states, dim=0)


def kda_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One token per row: ``q, k, g`` ``[B, H, K]``, ``v`` ``[B, H, V]``, ``beta`` ``[B, H]``,
    ``state`` ``[B, H, K, V]``. Returns ``o`` ``[B, H, V]`` and the next state."""
    state = state.float() * torch.exp(g.float())[..., None]
    kf, vf = k.float(), v.float()
    pred = torch.einsum("bhk,bhkv->bhv", kf, state)
    delta = beta.float()[..., None] * (vf - pred)
    state = state + kf[..., :, None] * delta[..., None, :]
    o = torch.einsum("bhk,bhkv->bhv", q.float(), state)
    return o, state


# =============================================================================
# Layer
# =============================================================================


def _conv_loader(rank: int, size: int, total: int) -> SafetensorsWeightLoader:
    """Conv weight ``[W, 1, taps]``: keep this rank's channels (zero past ``total``)."""
    return row_shard_loader(rank, size, 0, total)


class KimiDeltaAttention(nn.Module):
    """KDA layer, heads sharded over TP. ``forward`` returns the all-reduced output.

    When the heads do not divide by the TP degree they are padded with zero heads
    (``heads_per_rank``): every per-head weight of a padded head is 0 (q/k/v
    projections and convolutions, ``A_log``, ``dt_bias``, ``f_b_proj``, ``b_proj``,
    the output gate, the ``o_proj`` columns). A zero head has ``k = v = 0`` and
    ``q = 0``, so its state stays 0 and its input to ``o_proj`` is exactly 0; its
    decay and beta stay finite (``A_log = 0``).
    """

    def __init__(self, config, layer_idx: int, tp_group, world_size: int, rank: int):
        super().__init__()
        nh = config.kda_num_heads
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_group, self.world_size = tp_group, world_size
        self.num_heads = heads_per_rank(nh, world_size)
        self.head_dim = d = config.kda_head_dim
        self.width = w = self.num_heads * d
        tw = nh * d  # checkpoint width
        self.taps = config.short_conv_kernel_size
        self.lower_bound = config.gate_lower_bound
        self.dtype = dt = config.torch_dtype
        self.chunk_size = DEFAULT_CHUNK
        hsz = config.hidden_size

        self.q_proj = Weight((w, hsz), dt, 0, rank, total=tw)
        self.k_proj = Weight((w, hsz), dt, 0, rank, total=tw)
        self.v_proj = Weight((w, hsz), dt, 0, rank, total=tw)
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            conv = Weight((w, 1, self.taps), torch.float32)
            set_weight_loader(conv.weight, _conv_loader(rank, w, tw))
            setattr(self, name, conv)
        self.A_log = nn.Parameter(torch.empty(self.num_heads), requires_grad=False)
        set_weight_loader(self.A_log, row_shard_loader(rank, self.num_heads, 0, nh))
        self.dt_bias = nn.Parameter(torch.empty(w), requires_grad=False)
        set_weight_loader(self.dt_bias, row_shard_loader(rank, w, 0, tw))
        self.f_a_proj = Weight((d, hsz), dt)
        self.f_b_proj = Weight((w, d), dt, 0, rank, total=tw)
        self.b_proj = Weight((self.num_heads, hsz), dt, 0, rank, total=nh)
        self.use_full_rank_gate = config.use_full_rank_gate
        if self.use_full_rank_gate:
            self.g_proj = Weight((w, hsz), dt, 0, rank, total=tw)
        else:
            self.g_a_proj = Weight((d, hsz), dt)
            self.g_b_proj = Weight((w, d), dt, 0, rank, total=tw)
        self.o_norm = KimiRMSNorm(d, config.rms_norm_eps, torch.float32)
        self.o_proj = Weight((hsz, w), dt, 1, rank, total=tw)

        # Snapshot layout (fp32): [recurrent H*K*V | conv 3 * W * (taps - 1)].
        self.rec_numel = self.num_heads * d * d
        self.conv_numel = 3 * w * (self.taps - 1)
        self.state_numel = self.rec_numel + self.conv_numel
        self.k_cache = None

    # -- cache -------------------------------------------------------------
    def cache_head_size(self, block_size: int) -> int:
        """Width of one cache row so that a block holds one fp32 snapshot (even, in bf16)."""
        if block_size % self.chunk_size:
            raise ValueError(
                f"KDA needs block_size % {self.chunk_size} == 0, got block_size={block_size}."
            )
        bf16_elems = 2 * self.state_numel
        size = math.ceil(bf16_elems / block_size)
        return size + (size % 2)

    def _read_state(self, blocks: torch.Tensor, has_prev: torch.Tensor):
        """Snapshots of ``blocks`` ``[B]``: recurrent ``[B, H, K, V]``, conv ``[B, 3, taps-1, W]``.

        Only the gathered blocks are reinterpreted as fp32 (``snapshot_from_rows``); a
        dtype or sliced view of the whole cache would make the compiled graph copy it."""
        rows = self.k_cache[blocks].reshape(blocks.shape[0], -1)  # [B, bs * hs], cache dtype
        snap = snapshot_from_rows(rows, self.state_numel)
        # where, not a multiply: a never-written block may hold any bits.
        snap = torch.where(has_prev[:, None], snap, 0.0)
        rec = snap[:, : self.rec_numel].view(-1, self.num_heads, self.head_dim, self.head_dim)
        conv = snap[:, self.rec_numel :].view(-1, 3, self.taps - 1, self.width)
        return rec, conv

    def _write_state(self, blocks: torch.Tensor, rec: torch.Tensor, conv: torch.Tensor):
        snap = torch.cat([rec.reshape(rec.shape[0], -1), conv.reshape(conv.shape[0], -1)], -1)
        rows = snapshot_to_rows(snap, self.k_cache)  # [B, 1, bs, hs], cache dtype
        self.k_cache.index_put_((blocks,), rows)

    # -- projections -------------------------------------------------------
    def _gates(self, x: torch.Tensor):
        g = self.f_b_proj(self.f_a_proj(x)).view(-1, self.num_heads, self.head_dim)
        g = kda_gate(g, self.A_log, self.dt_bias, self.lower_bound)
        beta = torch.sigmoid(self.b_proj(x).float())
        return g, beta

    def _output(self, x: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        if self.use_full_rank_gate:
            gate = self.g_proj(x)
        else:
            gate = self.g_b_proj(self.g_a_proj(x))
        gate = gate.view(-1, self.num_heads, self.head_dim).float()
        o = o.to(self.dtype).float()  # the HF kernel returns o in the model dtype
        normed = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.o_norm.variance_epsilon)
        y = (normed * self.o_norm.weight.float() * torch.sigmoid(gate)).to(self.dtype)
        out = self.o_proj(y.reshape(-1, self.width))
        return all_reduce(out, self.tp_group, self.world_size)

    def _conv(self, window: torch.Tensor, which: int) -> torch.Tensor:
        """``window`` ``[T + taps - 1, W]`` -> ``silu(depthwise causal conv)`` ``[T, W]`` (fp32)."""
        wgt = getattr(self, ("q_conv1d", "k_conv1d", "v_conv1d")[which]).weight
        wgt = wgt.float().view(self.width, self.taps)
        t = window.shape[0] - (self.taps - 1)
        acc = sum(window[j : j + t].float() * wgt[:, j] for j in range(self.taps))
        return F.silu(acc)

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor, positions: torch.Tensor, attn_metadata) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(x, positions, meta)
        return self.forward_prefill(x, positions, meta)

    def forward_prefill(self, x: torch.Tensor, positions: torch.Tensor, meta) -> torch.Tensor:
        """One request (the Neuron scheduler prefills one request per step)."""
        t = x.shape[0]
        c = self.chunk_size
        bs = meta["block_size"]
        num_blocks = self.k_cache.shape[0]
        bt = meta["block_table_tensor"][0]  # [nb]
        slot = meta["slot_mapping"].to(torch.int64)
        pos = positions.to(torch.int64)
        # A padding token's slot is either PAD_SLOT_ID (-1) or a slot of the null
        # block 0 (the runner pads prefill slots with 0), so a token is real iff its
        # slot lies in a block >= 1. The null block never belongs to a request.
        valid = torch.div(slot, bs, rounding_mode="floor") > NULL_BLOCK
        start = pos[0]
        last = torch.where(valid, pos, torch.full_like(pos, -1)).max()

        # Initial state: snapshot of the block of start - 1 (zero at position 0).
        has_prev = (start > 0).reshape(1)
        prev_block = block_of_position(bt, (start - 1).clamp(min=0).reshape(1), bs, num_blocks)
        rec0, conv0 = self._read_state(prev_block, has_prev)

        # Conv over [previous taps-1 inputs | this chunk].
        projs = (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        windows = [torch.cat([conv0[0, i], projs[i].float()], dim=0) for i in range(3)]
        q, k, v = (
            self._conv(windows[i], i).view(t, self.num_heads, self.head_dim) for i in range(3)
        )
        q = l2norm(q) * self.head_dim**-0.5
        k = l2norm(k)
        g, beta = self._gates(x)

        # Virtual sequence aligned to the chunk grid; padding / shift slots are identity.
        s0 = torch.remainder(start, c)
        tv = math.ceil((t + c - 1) / c) * c
        vidx = torch.arange(tv, device=x.device) - s0
        vsafe = vidx.clamp(0, t - 1)
        vmask = ((vidx >= 0) & (vidx < t) & valid[vsafe]).float()

        def virt(a):
            return a[vsafe] * vmask.view(-1, *([1] * (a.dim() - 1)))

        o_v, states = kda_chunk_scan(
            virt(q), virt(k), virt(v), virt(g), virt(beta), rec0[0], c
        )
        o = o_v[torch.arange(t, device=x.device) + s0]

        # Snapshots: blocks completed in this step and the block of the last real token.
        nc = tv // c
        base = start - s0
        cidx = torch.arange(nc, device=x.device)
        chunk_start = base + cidx * c
        chunk_end = chunk_start + c  # exclusive
        has_last = (chunk_start <= last) & (last < chunk_end)
        block_end = (torch.remainder(chunk_end, bs) == 0) & (chunk_end - 1 <= last)
        target = torch.where(has_last, last, chunk_end - 1).clamp(min=0)
        blocks = block_of_position(bt, target, bs, num_blocks)
        blocks = torch.where(has_last | block_end, blocks, torch.full_like(blocks, NULL_BLOCK))
        # Conv window ending at each target: rows (target - taps + 2 .. target) of the window.
        widx = target - start + (self.taps - 1)  # index of target in ``windows``
        offs = torch.arange(-(self.taps - 2), 1, device=x.device)
        rows = (widx[:, None] + offs[None, :]).clamp(0, t + self.taps - 2)
        conv_snap = torch.stack([windows[i][rows] for i in range(3)], dim=1)
        self._write_state(blocks, states, conv_snap)

        return self._output(x, o)

    def forward_decode(self, x: torch.Tensor, positions: torch.Tensor, meta) -> torch.Tensor:
        """One token per request row."""
        b = x.shape[0]
        bs = meta["block_size"]
        num_blocks = self.k_cache.shape[0]
        bt = meta["block_table_tensor"][:b]
        pos = positions.to(torch.int64)
        has_prev = pos > 0
        prev_block = block_of_position(bt, (pos - 1).clamp(min=0), bs, num_blocks)
        rec, conv = self._read_state(prev_block, has_prev)

        projs = (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        windows = [torch.cat([conv[:, i], projs[i].float()[:, None, :]], dim=1) for i in range(3)]
        outs = []
        for i in range(3):
            wgt = getattr(self, ("q_conv1d", "k_conv1d", "v_conv1d")[i]).weight
            wgt = wgt.float().view(self.width, self.taps)
            outs.append(F.silu((windows[i] * wgt.t()[None]).sum(1)))
        q, k, v = (o.view(b, self.num_heads, self.head_dim) for o in outs)
        q = l2norm(q) * self.head_dim**-0.5
        k = l2norm(k)
        g, beta = self._gates(x)
        o, rec = kda_recurrent_step(q, k, v, g, beta, rec)

        slot = meta["slot_mapping"].to(torch.int64)
        blocks = safe_blocks(
            torch.where(slot >= 0, torch.div(slot, bs, rounding_mode="floor"), -1), num_blocks
        )
        conv_next = torch.stack([w[:, 1:] for w in windows], dim=1)
        self._write_state(blocks, rec, conv_next)
        return self._output(x, o)
