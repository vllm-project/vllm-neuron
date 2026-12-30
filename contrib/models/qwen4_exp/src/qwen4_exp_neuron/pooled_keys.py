# SPDX-License-Identifier: Apache-2.0
"""A pooled-key side cache for the QSA indexer, so that decode does not re-pool the whole raw-key window.

Layout. Next to each QSA layer's indexer cache ``attn.idx_cache`` ``[blocks, 1, 512, D]`` (raw keys, UNCHANGED), the
patch allocates ``attn.pk_cache`` ``[blocks, 512 / r, D]`` (r = 4): row m of block X holds the pooled key of the
4-token block that covers rows 4m .. 4m+3 of indexer block X (fp32 mean of the 4 raw keys -> bf16 -> k_layernorm ->
partial RoPE at the block's first position: the lines of ``layers._qsa_cheap_scores``). It is indexed by the
indexer's own block table / slot mapping (same block ids), so it needs no vLLM KV-cache spec and no extra metadata.
It is allocated (zeros) when the model binds its KV caches: ``num_blocks * 32 KiB`` per QSA layer, outside the KV
pool budget.

Writers (every step that writes indexer rows also writes the pooled rows of the 4-token blocks it touches):
  decode      qsa_decode_v2.window_decode -> window_decode_pooled (qsa_decode_tkg calls it too): the open block's
              pooled key every step (partial until the block completes; see below)
  prefill / verify / non-v2 decode  layers._qsa_cheap_window -> cheap_window_pk (original lines, then the pooled
              rows of the touched blocks from the raw window it built)
  multi-token qsa_decode_multi.window_multi (T = 2..4 MTP verify / draft first pass)
  dense short layers._paged_prefill_dense_short -> dense_short_pk
  token mask  layers._qsa_token_mask -> token_mask_pk (dense-mask forms; not dispatched in serving)
  unreachable Qwen4ExpAttention._qsa_mask_paged (needs idx_meta None, then fails on it) -> raises if ever called
Reader: decode only. window_decode_pooled returns ``[B, nb, 1, D]`` (4-D = already pooled) and
layers._qsa_cheap_scores -> cheap_scores_dispatch scores it without pooling; a 3-D raw window (prefill, verify) runs
the original lines. Prefill numerics are therefore unchanged.

Device form. On the mutated caches, the indexer cache is written FIRST and then read only by whole-block
``index_select`` (the open block's 512 rows, 4 rows picked on chip); the pooled cache is written first and then read
whole-block (``read_pk``). Reads before the write in the same graph, or row gathers on ``cache.view(-1, D)``, made the
time grow with the pool size (whole-cache copies).

Why the open block does not matter: a query at p sees c = (p + 1) // 4 complete blocks; scores of blocks j >= c are
-inf before the top-k. Decode uses the stored row only for j < p // 4 (complete before this step and not written by
it); block p // 4 takes this step's in-graph pooled key (complete when p % 4 == 3, else masked); j > p // 4 take 0.
A cache write is not guaranteed visible to a read of the same graph on neuronx-cc, so no stored row written in a
step is a source in that step.

On by default; ``QWEN4_EXP_POOLED_KEYS=0`` turns it off (read at import). install() patches the attributes above; with
the switch off nothing is patched. Module-level imports only (no import inside traced code).
"""

import os

import torch
import torch.nn.functional as F

from . import layers as L
from . import model_bf16 as _MB
from . import mtp as _MTP
from . import qsa_decode_v2 as _V2  # the decode window that qsa_decode_v2 / qsa_decode_tkg call (module attribute)

try:  # whole-block HBM gather kernel of the dense decode window (kernels/kv_window.py); module level, as qsa_decode_tkg
    from .kernels.kv_window import kv_window_tkg as _kv_window_tkg
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config as _get_lnc

    _LNC = int(_get_lnc())
    _KVW = _wrap_nki(_kv_window_tkg)[_LNC]
except Exception:  # pragma: no cover - CPU without the kernel stack
    _LNC, _KVW = 1, None

ENABLED = os.environ.get("QWEN4_EXP_POOLED_KEYS", "1") != "0"
_KVW_SUB_BYTES = 16384  # layers._KV_WINDOW_MAX_BLOCK_BYTES: one SBUF partition row per sub-block
_ORIG: dict = {}


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def pool_keys(ix, raw4: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """raw4 ``[B, n, r, D]`` -> pooled ``[B, n, D]`` (raw4's dtype): the lines of ``layers._qsa_cheap_scores`` (fp32
    mean, back to the raw dtype, k_layernorm, partial RoPE at the block's first position ``first`` ``[B, n]``)."""
    pooled = raw4.float().mean(dim=2).to(raw4.dtype)
    pooled = ix.k_layernorm(pooled)
    cos, sin = L.rope_cos_sin(ix.config, first, raw4.dtype)
    return L.apply_partial_rope_no_concat(pooled.unsqueeze(2), cos, sin).squeeze(2)


def new_pk_cache(idx_cache: torch.Tensor, r: int) -> torch.Tensor:
    nbk, _, bs, d = idx_cache.shape
    return torch.zeros(nbk, bs // r, d, dtype=idx_cache.dtype, device=idx_cache.device)


def read_pk(pk: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The pooled rows of the table's blocks ``[B, nblk * bs / r, D]`` (bit-exact copy in either form): on the device
    kv_window_tkg (<= 128 whole 16 KB sub-blocks per indirect DMA; 0.585 vs 5.579 ms for ``index_select`` per 12
    layers at the 20,480 bucket), else ``pk.index_select``."""
    nbk, per, d = pk.shape
    b, nblk = table.shape
    sub = max(1, (per * d * pk.element_size()) // _KVW_SUB_BYTES)
    if _KVW is not None and pk.device.type != "cpu" and per % sub == 0 and (b * nblk * sub) % _LNC == 0:
        st = (table.reshape(b, nblk, 1) * sub + torch.arange(sub, device=table.device).view(1, 1, sub)).reshape(-1, 1)
        w = _KVW(cache=pk.view(nbk * sub, (per // sub) * d), table=st.to(torch.int32))
        return w.reshape(b, nblk * per, d)
    return pk.index_select(0, table.reshape(-1)).reshape(b, nblk * per, d)


def _block_rows(cache: torch.Tensor, blk: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
    """Rows ``loc`` ``[B, n]`` (within the block) of indexer block ``blk`` ``[B]``: a whole-block gather, then a row
    pick on chip. ``[B, n, D]``."""
    b, n = loc.shape
    bs, d = cache.shape[2], cache.shape[3]
    w = cache.index_select(0, blk.reshape(-1)).view(b, bs, d)
    return w.gather(1, loc.clamp(0, bs - 1).unsqueeze(-1).expand(b, n, d))


def _write_touched(attn, raw_at, positions, idx_meta, start, t: int):
    """Write the pooled rows of the 4-token blocks that positions ``start .. start + t - 1`` touch.
    ``raw_at(qp)`` gives their raw keys ``[B, nc, r, D]`` for positions ``qp`` ``[B, nc, r]`` (the original window's
    values: the cache before start, this step's keys, 0 past the valid tokens)."""
    ix = attn.indexer
    r = ix.ratio
    b = positions.shape[0]
    bs = attn.idx_cache.shape[2]
    pk = attn.pk_cache
    d = pk.shape[2]
    per = bs // r
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]
    st = start.reshape(b, 1).long()
    nc = (t + r - 2) // r + 1  # 4-token blocks touched by st .. st + t - 1 (any st % r)
    jab = st // r + torch.arange(nc, device=positions.device).view(1, nc)  # [B, nc]
    qp = jab.unsqueeze(-1) * r + torch.arange(r, device=positions.device).view(1, 1, r)
    pc = pool_keys(ix, raw_at(qp), jab * r)  # [B, nc, D]
    first = jab * r
    pb = table.gather(1, (first // bs).clamp(max=nblk - 1))
    prow = torch.where(first < nblk * bs, pb * per + (first % bs) // r, torch.zeros_like(pb))  # outside: null block
    pk.view(-1, d)[prow.reshape(-1)] = pc.reshape(-1, d).to(pk.dtype)


# ── patched writers / reader ───────────────────────────────────────────────────────────────────────────────────────
def cheap_window_pk(attn, x, positions, idx_meta, start, num_valid):
    """``layers._qsa_cheap_window`` (its lines: raw write first, raw window) + the pooled rows of the touched blocks,
    pooled from that window."""
    iq, win = _ORIG[("L", "_qsa_cheap_window")](attn, x, positions, idx_meta, start, num_valid)
    b, s, d = win.shape
    t = x.shape[1]

    def raw_at(qp):
        nc, r = qp.shape[1], qp.shape[2]
        row = qp.clamp(max=s - 1) + s * torch.arange(b, device=x.device).view(b, 1, 1)
        return win.reshape(b * s, d).index_select(0, row.reshape(-1)).view(b, nc, r, d)

    _write_touched(attn, raw_at, positions, idx_meta, start, t)
    return iq, win


def token_mask_pk(attn, x, positions, idx_meta, start, num_valid):
    """``layers._qsa_token_mask`` (its lines) + the pooled rows of the touched blocks."""
    b, t, _ = x.shape
    iq, ik = attn.indexer.project(x, positions)
    cache = attn.idx_cache  # [blocks, 1, block, D]
    bs, dc = cache.shape[2], ik.shape[-1]
    slots = idx_meta["slot_mapping"].long()
    L.kv_write(cache, L.kv_rows(slots, cache), ik.reshape(b * t, 1, -1))
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    win = cache.index_select(0, table.flatten()).view(b, table.shape[1] * bs, -1)[..., :dc]
    s_ctx = win.shape[1]
    rel = torch.arange(s_ctx, device=x.device).view(1, s_ctx) - start  # [B, S]
    n_new = num_valid.view(b, 1) if num_valid is not None else t
    new = ik.to(win.dtype).gather(1, rel.clamp(0, t - 1).unsqueeze(-1).expand(b, s_ctx, dc))
    win = torch.where((rel < 0).unsqueeze(-1), win,
                      torch.where(((rel >= 0) & (rel < n_new)).unsqueeze(-1), new, torch.zeros_like(win)))
    win = win.to(ik.dtype)

    def raw_at(qp):
        nc, r = qp.shape[1], qp.shape[2]
        row = qp.clamp(max=s_ctx - 1) + s_ctx * torch.arange(b, device=x.device).view(b, 1, 1)
        return win.reshape(b * s_ctx, dc).index_select(0, row.reshape(-1)).view(b, nc, r, dc)

    _write_touched(attn, raw_at, positions, idx_meta, start, t)
    return attn.indexer.select(iq, win, positions)


def window_decode_pooled(attn, x, positions, idx_meta):
    """``qsa_decode_v2.window_decode`` (T = 1, no num_valid) -> ``(iq, pooled [B, nb, 1, D])``."""
    b = x.shape[0]
    ix = attn.indexer
    r = ix.ratio
    iq, ik = ix.project(x, positions)
    cache, pk = attn.idx_cache, attn.pk_cache
    bs, d = cache.shape[2], cache.shape[3]
    per = bs // r
    pos = positions.long().reshape(b, 1)
    off = pos % r
    cur = pos // r
    rows = L.kv_rows(idx_meta["slot_mapping"].long(), cache).reshape(b, 1)  # this position's row (padding: 0)
    kt = ik.reshape(b, 1, d).to(cache.dtype)
    L.kv_write(cache, rows.reshape(b), kt)  # the first op on the indexer cache (as today)
    i = torch.arange(r, device=x.device).view(1, r)
    craw = _block_rows(cache, rows // bs, (rows % bs) - off + i)  # [B, r, D]: rows of the open block
    raw4 = torch.where((i < off).unsqueeze(-1), craw, torch.where((i == off).unsqueeze(-1), kt, 0.0))
    pc = pool_keys(ix, raw4.view(b, 1, r, d).to(ik.dtype), cur * r)  # [B, 1, D]
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    j = torch.arange(table.shape[1] * per, device=x.device).view(1, -1)
    pk.view(-1, d)[((rows // bs) * per + (rows % bs) // r).reshape(b)] = pc.reshape(b, d).to(pk.dtype)  # first op on pk
    past = read_pk(pk, table).to(ik.dtype)  # [B, nb, D]
    pooled = torch.where((j < cur).unsqueeze(-1), past, torch.where((j == cur).unsqueeze(-1), pc, 0.0))
    return iq, pooled.unsqueeze(2)


def cheap_scores_dispatch(ix, q, raw_k, positions):
    """``layers._qsa_cheap_scores``: a 4-D pooled window (decode) is scored without pooling (its score lines); a 3-D
    raw window runs the original."""
    if raw_k.dim() != 4:
        return _ORIG[("L", "_qsa_cheap_scores")](ix, q, raw_k, positions)
    pooled = raw_k.squeeze(2)
    nb = pooled.shape[1]
    scores = torch.einsum("bthd,bjd->btjh", q.float(), pooled.float()).relu().sum(-1)
    scores = scores / ix.head_dim**0.5  # [B, T, nb]
    complete = (positions.long() + 1) // ix.ratio
    valid = torch.arange(nb, device=pooled.device).view(1, 1, nb) < complete.unsqueeze(-1)
    return torch.where(valid, scores, float("-inf")), complete, nb


def dense_short_pk(attn, x, positions, meta, num_valid=None, idx_meta=None):
    """``layers._paged_prefill_dense_short`` (its lines) + the pooled rows of the touched blocks."""
    b, t, _ = x.shape
    # The raw indexer keys of this chunk, as _qsa_cheap_window writes them.
    _, ik = attn.indexer.project(x, positions)
    icache = attn.idx_cache
    L.kv_write(icache, L.kv_rows(idx_meta["slot_mapping"].long(), icache), ik.reshape(b * t, 1, -1))
    st = positions[:, :1].long()
    ibs, di = icache.shape[2], icache.shape[3]
    itable = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    n_new = num_valid.reshape(b, 1, 1).long() if num_valid is not None else t
    r = attn.indexer.ratio
    # raw rows of the block that straddles st (positions < st): whole-block gather after the write, rows picked
    head = _block_rows(icache, itable.gather(1, (st // ibs).clamp(max=itable.shape[1] - 1)).reshape(b),
                       ((st // r) * r) % ibs + torch.arange(r, device=x.device).view(1, r))  # [B, r, D]
    src = torch.cat([ik.to(icache.dtype).reshape(b * t, di), icache.new_zeros(1, di)], dim=0)

    def raw_at(qp):
        nc = qp.shape[1]
        rel = qp - st.unsqueeze(-1)
        row = rel.clamp(0, t - 1) + t * torch.arange(b, device=x.device).view(b, 1, 1)
        row = torch.where((rel >= 0) & (rel < n_new), row, torch.full_like(row, b * t))
        new = src.index_select(0, row.reshape(-1)).view(b, nc, r, di)
        return torch.where((rel < 0).unsqueeze(-1), head.view(b, 1, r, di), new).to(ik.dtype)

    _write_touched(attn, raw_at, positions, idx_meta, st, t)
    # The dense prefill (_paged_prefill_dense_tiled without its attn.dense test).
    tile = L._DENSE_PREFILL_QTILE
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = L.kv_rows(slots, attn.k_cache)
    L.kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    L.kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start
    kc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), kc, 0.0), k_new], dim=2)
    vc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), vc, 0.0), v_new], dim=2)
    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)
    if num_valid is not None:
        own = own & (i.view(1, 1, t) < num_valid.view(b, 1, 1))
    mask = torch.cat([past.view(b, -1, s_ctx).expand(b, t, s_ctx), own.expand(b, t, t)], dim=-1)
    qt, kq, vq = q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype)
    if t <= tile:
        out = F.scaled_dot_product_attention(qt, kq, vq, attn_mask=mask[:, None], scale=attn.head_dim**-0.5, enable_gqa=True)
    else:
        out = torch.cat([F.scaled_dot_product_attention(qt[:, :, a:a + tile], kq, vq, attn_mask=mask[:, None, a:a + tile],
                                                        scale=attn.head_dim**-0.5, enable_gqa=True)
                         for a in range(0, t, tile)], dim=2)
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return L.all_reduce(attn.o_proj(out), attn.tp)


def _mask_paged_unreachable(self, *a, **k):
    raise RuntimeError("pooled keys on: Qwen4ExpAttention._qsa_mask_paged does not write the pooled cache")


# ── binding ───────────────────────────────────────────────────────────────────────────────────────────────────────
def bind_pk_caches(attns) -> int:
    """Allocate ``pk_cache`` next to every bound QSA indexer cache (idempotent per cache). Returns the bytes."""
    n = 0
    for attn in attns:
        c = getattr(attn, "idx_cache", None)
        if attn.dense or c is None:
            continue
        pk = getattr(attn, "pk_cache", None)
        if pk is None or pk.shape[0] != c.shape[0] or pk.device != c.device:
            attn.pk_cache = new_pk_cache(c, attn.indexer.ratio)
        n += attn.pk_cache.numel() * attn.pk_cache.element_size()
    return n


def _wrap_bind(cls, attns_of):
    orig = cls.bind_kv_cache
    if getattr(orig, "_pk_wrapped", False):
        return

    def bind_kv_cache(self, kv_caches):
        out = orig(self, kv_caches)
        import logging

        n = bind_pk_caches(attns_of(self))
        logging.getLogger(__name__).warning("POOLED_KEYS pid=%d %s: pooled-key side caches %.1f MiB",
                                            os.getpid(), cls.__name__, n / 2**20)
        return out

    bind_kv_cache._pk_wrapped = True
    _ORIG[(cls, "bind_kv_cache")] = orig
    cls.bind_kv_cache = bind_kv_cache


# ── install ─────────────────────────────────────────────────────────────────────────────────────────────────────────
_LAYER_PATCHES = {
    "_qsa_cheap_window": cheap_window_pk,
    "_qsa_cheap_scores": cheap_scores_dispatch,
    "_qsa_token_mask": token_mask_pk,
    "_paged_prefill_dense_short": dense_short_pk,
}


def _apply() -> None:
    if _ORIG:
        return
    for name, fn in _LAYER_PATCHES.items():
        _ORIG[("L", name)] = getattr(L, name)
        setattr(L, name, fn)
    _ORIG[("attn", "_qsa_mask_paged")] = L.Qwen4ExpAttention._qsa_mask_paged
    L.Qwen4ExpAttention._qsa_mask_paged = _mask_paged_unreachable
    _ORIG[(_V2, "window_decode")] = _V2.window_decode
    _V2.window_decode = window_decode_pooled
    _wrap_bind(_MB.Qwen4ExpForCausalLM, lambda self: [a for _, a in self._attention_layers()])
    _wrap_bind(_MTP.Qwen4ExpMTP, lambda self: [self.layers[0].self_attn])


def install() -> bool:
    """Patch every indexer-cache writer and the decode reader when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    _apply()
    return True


def uninstall() -> None:
    """Restore the originals (CPU tests switch between the two worlds in one process)."""
    for (owner, name), fn in list(_ORIG.items()):
        if owner == "L":
            setattr(L, name, fn)
        elif owner == "attn":
            setattr(L.Qwen4ExpAttention, name, fn)
        else:
            setattr(owner, name, fn)
    _ORIG.clear()

