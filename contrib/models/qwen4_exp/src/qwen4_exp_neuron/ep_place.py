# SPDX-License-Identifier: Apache-2.0
"""Static expert placement: which TP rank holds which routed expert of each main-model layer.

On by default; ``QWEN4_EXP_EP_PLACE`` (read at import):

  unset / "1"          on, table chosen at load time: the shipped ``placements/ep_L<L>_E<E>_R<R>.npz`` (key ``ep_g``)
                       whose L, E, R equal the main-model layers, the experts and the TP size. No such table: the
                       original loader, unchanged, and one log line per process ("ep_place: no table for ...").
  "0"                  off (nothing is patched)
  "<path>.npz:<key>"   this table, for every model; a malformed value or table raises ValueError at install

A table is rank-of-expert, integer, [L, E]: ``table[l, e]`` = the rank that holds checkpoint expert ``e`` of layer
``l``. Every rank holds E / R experts (R = max + 1); kernel slot ``s = r * E / R + j`` of layer ``l`` holds the j-th
smallest expert id with rank r (``perm_of``). The decode / verify MoE time of a layer is set by the rank with the most
routed experts (the MoE output is all-reduced right after the kernel); the shipped tables move experts that are often
routed together in a T-token verify window onto different ranks (tools/ep_place in this model's directory).

  file                 model                 TP   trained for
  ep_L48_E512_R8.npz   Qwen3.8-Flash-Next     8   T = 4 (MTP 3)
  ep_L48_E512_R32.npz  Qwen3.8-Flash-Next    32   T = 4 (MTP 3)
  ep_L40_E256_R8.npz   Qwen4-35B-A3B          8   T = 3 (MTP 2)
  ep_L40_E256_R32.npz  Qwen4-35B-A3B         32   T = 3 (MTP 2)

What changes: ONE module attribute, ``model_bf16._load_per_expert`` (host load code). Both callers look it up at call
time (``Qwen4ExpForCausalLM.load_weights``: module global; ``Qwen4ExpMTP.load_weights``: imported inside the method).
For a main-model prefix ``model.layers.<l>.mlp.experts`` the placed loader
  1. renames the checkpoint items of expert perm[s] to slot s and calls the ORIGINAL loader (its FP8 block-dequant ->
     row-requant runs unchanged; each rank still reads only its E / R experts);
  2. reads the checkpoint router rows and returns ``<layer>.mlp.gate.weight`` = rows[perm] (cast to the loader dtype,
     as the plain-tensor pass does); load_weights merges it after the plain-tensor pass;
  3. self-checks, and raises RuntimeError on any mismatch (never serve with a wrong permutation):
     a. model shape: table L > l, E == router rows, R == tp.size, E / R == local experts of the parameter;
     b. slot names: for each local slot s the checkpoint tensor names handed to the original loader are exactly the
        names of expert perm[s], and table[perm[s]] == rank (the slot block of this rank);
     c. router: two fp64 row checksums (plain sum, position-weighted sum) of the returned rows equal those of
        checkpoint rows perm[s], for all E slots;
     d. value probe, every local slot j: for one row of each of gate / up / down (row index varies with l and j),
        the per-output-channel FP8 scale returned by the original loader equals the scale recomputed here from that
        row of checkpoint expert perm[base + j] (its FP8 codes x its block scale, amax / 240, the same fp32
        arithmetic as fp8_row_quantize: bit-equal); a BF16 checkpoint compares the row of the loaded weight itself.
After the last table layer it logs one summary line per process ("ep_place: self-check ok ...").
Every consumer reads the returned tensors or copies that load_state_dict post-hooks make from them (``_wio_t``,
``_mbf_router_wt``, ``_mbf_gu_scale_t``), so router logits, top-k ids, the rank blocks, the prefill blockwise mapping
and the decode kernels all live in slot space; wio_free frees ``gate.weight`` after load_weights returns, that is
after those copies are filled. MTP prefixes (no ``model.`` prefix) go to the original loader unchanged. No traced
code, shape or dtype changes: the NEFF keys are the same with the switch on or off.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time

import numpy as np
import torch

from . import model_bf16 as MB
from .layers import FP8_E4M3_TRN2_MAX

ENV = "QWEN4_EXP_EP_PLACE"
VALUE = os.environ.get(ENV, "1").strip()
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "placements")
TABLE_KEY = "ep_g"

_LAYER = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts$")
_CK_EXPERT = re.compile(r"\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
_ORIG: dict = {}
_log = logging.getLogger(__name__)


def parse(value: str):
    """``<path>:<key>`` -> (path, key, rank_of [L, E] int64, table md5). Raises ValueError on any malformed input."""
    path, sep, key = value.rpartition(":")
    if not sep or not path or not key:
        raise ValueError(f"{ENV}={value!r}: use <path to .npz>:<key>")
    if not os.path.isfile(path):
        raise ValueError(f"{ENV}: no file {path!r}")
    try:
        with np.load(path, allow_pickle=False) as z:
            files = list(z.files)
            t = z[key] if key in files else None
    except Exception as e:  # noqa: BLE001  (not an npz, truncated, pickled, ...)
        raise ValueError(f"{ENV}: cannot read {path!r}: {type(e).__name__}: {e}") from e
    if t is None:
        raise ValueError(f"{ENV}: key {key!r} not in {path} (keys {files})")
    if t.dtype.kind not in "iu":
        raise ValueError(f"{ENV}: table {key!r} dtype {t.dtype} is not integer")
    if t.ndim != 2 or t.shape[0] < 1 or t.shape[1] < 1:
        raise ValueError(f"{ENV}: table {key!r} shape {t.shape} is not [L, E]")
    t = t.astype(np.int64)
    n_l, n_e = t.shape
    if t.min() < 0:
        raise ValueError(f"{ENV}: table {key!r} has a negative rank")
    n_r = int(t.max()) + 1
    if n_e % n_r:
        raise ValueError(f"{ENV}: table {key!r}: E = {n_e} is not a multiple of R = {n_r} ranks")
    per = n_e // n_r
    for l in range(n_l):
        cnt = np.bincount(t[l], minlength=n_r)
        if not (cnt == per).all():
            bad = np.nonzero(cnt != per)[0][:4].tolist()
            raise ValueError(f"{ENV}: table {key!r} layer {l}: not {per} experts per rank (ranks {bad} hold "
                             f"{cnt[bad].tolist()}), so the slot table is not a permutation")
    md5 = hashlib.md5(np.ascontiguousarray(t).tobytes() + repr(t.shape).encode()).hexdigest()
    return path, key, t, md5


def table_name(n_l: int, n_e: int, n_r: int) -> str:
    return f"ep_L{n_l}_E{n_e}_R{n_r}.npz"


def shipped(n_l: int, n_e: int, n_r: int, table_dir: str | None = None):
    """The shipped table for (L, E, R) as ``parse`` returns it, or None. A shipped file whose contents do not match
    its name raises RuntimeError."""
    path = os.path.join(table_dir or TABLE_DIR, table_name(n_l, n_e, n_r))
    if not os.path.isfile(path):
        return None
    found = parse(f"{path}:{TABLE_KEY}")
    t = found[2]
    if t.shape != (n_l, n_e) or int(t.max()) + 1 != n_r:
        raise RuntimeError(f"ep_place: {path} holds a [{t.shape[0]}, {t.shape[1]}] table of {int(t.max()) + 1} ranks")
    return found


def perm_of(rank_of: np.ndarray) -> np.ndarray:
    """rank-of-expert [L, E] -> slot -> checkpoint expert [L, E]: rank-major, ascending expert id within a rank."""
    n_r = int(rank_of.max()) + 1
    return np.stack([np.concatenate([np.sort(np.nonzero(row == r)[0]) for r in range(n_r)]) for row in rank_of])


def permuted_layers(rank_of: np.ndarray) -> int:
    """Layers whose placement is not the contiguous one (expert e on rank e // (E / R))."""
    n_e = rank_of.shape[1]
    per = n_e // (int(rank_of.max()) + 1)
    return int(sum((row != np.arange(n_e) // per).any() for row in rank_of))


def _row_checksums(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = w.to(torch.float64)
    pos = 1.0 + torch.arange(d.shape[1], dtype=torch.float64) / d.shape[1]
    return d.sum(1), (d * pos).sum(1)


def _fail(msg: str):
    raise RuntimeError(f"ep_place self-check failed: {msg}. Refusing to serve with this placement.")


def make_loader(orig, rank_of: np.ndarray, md5: str):
    """Placed drop-in for model_bf16._load_per_expert. ``rank_of`` [L, E] int64 (validated by ``parse``)."""
    P = perm_of(rank_of)
    n_l, n_e = rank_of.shape
    n_r = int(rank_of.max()) + 1
    wmap_cache: dict = {}
    st = {"layers": set(), "router_rows": 0, "slots": 0, "probes": 0, "extra_s": 0.0, "orig_s": 0.0, "rank": None,
          "passthrough": 0}

    def _load_per_expert_placed(checkpoint_path, prefix, items, params, config, dtype):
        m = _LAYER.match(prefix)
        if m is None:  # MTP / anything else: the original layout
            st["passthrough"] += 1
            return orig(checkpoint_path, prefix, items, params, config, dtype)
        t0 = time.perf_counter()
        l = int(m.group(1))
        tp = config.tp
        gate = prefix[: -len(".experts")] + ".gate.weight"
        dn_name = prefix + ".down_proj"
        n_loc = params[dn_name].shape[0]
        # a. the table fits the model
        if l >= n_l:
            _fail(f"layer {l} is not in the table (L = {n_l})")
        if gate not in params:
            _fail(f"{gate} is not a parameter")
        if params[gate].shape[0] != n_e or n_r != tp.size or n_e // n_r != n_loc:
            _fail(f"table E={n_e} R={n_r} ({n_e // n_r}/rank) vs model E={params[gate].shape[0]} tp={tp.size} "
                  f"local={n_loc}")
        perm = P[l]
        slot_of = np.empty_like(perm)
        slot_of[perm] = np.arange(n_e)
        items2 = [(int(slot_of[e]), proj, kind, name, file) for e, proj, kind, name, file in items]
        base = tp.rank * n_loc
        # b. slot names (what the original loader will read for each local slot)
        by_e: dict = {}
        for e, _p, _k, name, _f in items:
            by_e.setdefault(e, set()).add(name)
        by_s: dict = {}
        for s, _p, _k, name, _f in items2:
            if base <= s < base + n_loc:
                by_s.setdefault(s, set()).add(name)
        for s in range(base, base + n_loc):
            e = int(perm[s])
            names = by_s.get(s, set())
            if not names or names != by_e.get(e) or any(int(_CK_EXPERT.search(nm).group(1)) != e for nm in names):
                _fail(f"layer {l} slot {s}: checkpoint names {sorted(names)[:2]} are not those of expert {e}")
            if int(rank_of[l, e]) != s // n_loc or s // n_loc != tp.rank:
                _fail(f"layer {l} slot {s}: expert {e} belongs to rank {int(rank_of[l, e])}, slot block of rank "
                      f"{s // n_loc}, this rank {tp.rank}")
        t1 = time.perf_counter()
        out = orig(checkpoint_path, prefix, items2, params, config, dtype)
        t2 = time.perf_counter()
        # router rows
        from safetensors import safe_open

        if checkpoint_path not in wmap_cache:
            wmap_cache[checkpoint_path] = MB.Qwen4ExpForCausalLM._weight_map(checkpoint_path)
        wm = wmap_cache[checkpoint_path]
        ck0 = items[0][3]
        ck_gate = ck0[: ck0.index(".mlp.experts.")] + ".mlp.gate.weight"
        with safe_open(os.path.join(checkpoint_path, wm[ck_gate]), framework="pt") as f:
            w = f.get_tensor(ck_gate).to(dtype)  # [E, H]; the loader dtype, as the plain-tensor pass (the meta parameter is fp32)
        if tuple(w.shape) != tuple(params[gate].shape):
            _fail(f"{ck_gate} {tuple(w.shape)} vs parameter {tuple(params[gate].shape)}")
        if gate in out:
            _fail(f"the original loader returned {gate}: the model changed, re-check ep_place")
        routed = w[torch.from_numpy(perm)].contiguous()
        if routed.dtype != dtype:
            _fail(f"{gate}: router dtype {routed.dtype} is not the loader dtype {dtype}")
        out[gate] = routed
        # c. router checksums (computed on the checkpoint rows and on the returned tensor separately)
        c1, c2 = _row_checksums(w)
        r1, r2 = _row_checksums(out[gate])
        pt = torch.from_numpy(perm)
        if not (torch.equal(r1, c1[pt]) and torch.equal(r2, c2[pt])):
            bad = torch.nonzero((r1 != c1[pt]) | (r2 != c2[pt])).flatten()[:4].tolist()
            _fail(f"layer {l}: router rows {bad} do not match checkpoint rows {[int(perm[b]) for b in bad]}")
        # d. value probe of every local slot: one row of gate / up / down each
        fp8 = params[prefix + ".gate_up_proj"].dtype in MB._FP8_DTYPES
        block = tuple(config.fp8_block_size or (128, 128))
        i_ = params[prefix + ".gate_up_proj"].shape[2] // 2
        handles: dict = {}
        try:
            for j in range(n_loc):
                e = int(perm[base + j])
                nm = {(p_, k_): (n_, f_) for ee, p_, k_, n_, f_ in items if ee == e}
                for pi, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                    qn, qf = nm[(proj, "weight")]
                    if qf not in handles:
                        handles[qf] = safe_open(os.path.join(checkpoint_path, qf), framework="pt").__enter__()
                    sl = handles[qf].get_slice(qn)
                    rows = sl.get_shape()[0]
                    rho = (7 * l + 13 * j + 101 * pi) % rows
                    q_row = sl[rho:rho + 1]
                    if fp8:
                        sn, sf = nm[(proj, "weight_scale_inv")]
                        if sf not in handles:
                            handles[sf] = safe_open(os.path.join(checkpoint_path, sf), framework="pt").__enter__()
                        sc = handles[sf].get_tensor(sn)
                        sfr = sc[rho // block[0]].float().repeat_interleave(block[1])[: q_row.shape[1]]
                        amax = (q_row.float() * sfr).abs().amax(dim=1)
                        want = torch.where(amax > 0, amax / FP8_E4M3_TRN2_MAX, torch.ones_like(amax))
                        got = (out[prefix + ".gate_up_scale"][j, 0, rho] if proj == "gate_proj" else
                               out[prefix + ".gate_up_scale"][j, 0, i_ + rho] if proj == "up_proj" else
                               out[prefix + ".down_scale"][j, 0, rho]).reshape(1)
                    else:
                        want = q_row.to(dtype)
                        got = (out[prefix + ".gate_up_proj"][j, :, (0 if proj == "gate_proj" else i_) + rho] if proj != "down_proj"
                               else out[dn_name][j, :, rho]).reshape(1, -1)
                    if not torch.equal(got, want):
                        _fail(f"layer {l} slot {base + j} {proj} row {rho}: loaded values are not those of checkpoint "
                              f"expert {e}")
        finally:
            for h in handles.values():
                h.__exit__(None, None, None)
        t3 = time.perf_counter()
        st["layers"].add(l)
        st["router_rows"] += n_e
        st["slots"] += n_loc
        st["probes"] += 3 * n_loc
        st["extra_s"] += (t1 - t0) + (t3 - t2)
        st["orig_s"] += t2 - t1
        st["rank"] = tp.rank
        if len(st["layers"]) == n_l:
            _log.warning("ep_place: self-check ok pid=%d rank=%d/%d md5=%s layers=%d permuted=%d router_rows=%d "
                         "slot_names=%d value_probes=%d passthrough=%d extra_s=%.2f orig_s=%.2f", os.getpid(),
                         tp.rank, tp.size, md5, len(st["layers"]), permuted_layers(rank_of), st["router_rows"],
                         st["slots"], st["probes"], st["passthrough"], st["extra_s"], st["orig_s"])
            st["layers"] = set()
            st["router_rows"] = st["slots"] = st["probes"] = 0
            st["extra_s"] = st["orig_s"] = 0.0
        return out

    _load_per_expert_placed.ep_md5 = md5
    _load_per_expert_placed.ep_stats = st
    return _load_per_expert_placed


def make_auto_loader(orig, table_dir: str | None = None):
    """Drop-in for model_bf16._load_per_expert that picks the shipped table of (main-model layers, experts, TP size)
    at the first main-model expert prefix (one choice per (L, E, R), one log line each)."""
    chosen: dict = {}

    def _load_per_expert_auto(checkpoint_path, prefix, items, params, config, dtype):
        if _LAYER.match(prefix) is None:
            return orig(checkpoint_path, prefix, items, params, config, dtype)
        key = (int(config.num_hidden_layers), int(config.num_experts), int(config.tp.size))
        if key not in chosen:
            found = shipped(*key, table_dir=table_dir)
            if found is None:
                chosen[key] = None
                _log.warning("ep_place: no table for L=%d E=%d R=%d (pid=%d): contiguous experts", *key, os.getpid())
            else:
                path, tkey, t, md5 = found
                chosen[key] = make_loader(orig, t, md5)
                _log.warning("ep_place: table %s:%s md5=%s L=%d E=%d R=%d permuted_layers=%d (pid=%d)",
                             os.path.basename(path), tkey, md5, *key, permuted_layers(t), os.getpid())
        fn = chosen[key] or orig
        return fn(checkpoint_path, prefix, items, params, config, dtype)

    _load_per_expert_auto.ep_chosen = chosen
    return _load_per_expert_auto


def install(value: str | None = None) -> bool:
    """Rebind model_bf16._load_per_expert unless the switch is "0". ``value`` overrides the switch (tests)."""
    v = VALUE if value is None else value.strip()
    if v == "0":
        return False
    cur = MB._load_per_expert
    if "load" not in _ORIG:
        if getattr(cur, "__module__", "") != MB.__name__ or cur.__name__ != "_load_per_expert":
            raise RuntimeError(f"model_bf16._load_per_expert is {cur!r}, not the model's: another module rebinds it")
        _ORIG["load"] = cur
    if v in ("", "1"):
        MB._load_per_expert = make_auto_loader(_ORIG["load"])
        _log.info("ep_place: on, table chosen at load time from %s", TABLE_DIR)
        return True
    path, key, table, md5 = parse(v)
    MB._load_per_expert = make_loader(_ORIG["load"], table, md5)
    _log.warning("ep_place: table %s:%s md5=%s shape=%s permuted_layers=%d (pid=%d)", path, key, md5,
                 "x".join(map(str, table.shape)), permuted_layers(table), os.getpid())
    return True


def uninstall() -> None:
    """Test helper: restore the original loader."""
    if "load" in _ORIG:
        MB._load_per_expert = _ORIG.pop("load")
