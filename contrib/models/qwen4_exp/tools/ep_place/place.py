# SPDX-License-Identifier: Apache-2.0
"""Train a static expert placement (rank of each routed expert, per layer) from routing censuses.

  place.py --ranks R --tokens T --experts E --cost kernel_cost.json [--arm dynamic] --out <table .npz>
           docs=<route .pt> code=<route .pt> c4=<route .pt> chat=<route .pt>

Inputs are route_census.py outputs (ROUTE int16 [chunks, L, 1024, k]). Each chunk is cut into windows of T
consecutive tokens (T = MTP draft tokens + 1, the tokens of one verify step); a window activates the union of its
T x k routed experts, and with a placement rank r then runs n_r of them. The MoE output is all-reduced right after the
kernel, so the slowest rank sets the layer's time. Objective per layer, over the training windows:

  mean t(n_max) + 0.5 mean n_max + 1e-3 mean sum_r n_r^2

t = the decode MoE kernel time vs routed experts on a rank (``--cost``, arm ``--arm``; linear beyond the table).
Search: start from the contiguous placement (expert e on rank e // (E / R)); per sweep, for the E / 2 most often
routed experts u, try swapping u with 24 random experts v of other ranks and keep the best improving swap; at most 6
sweeps, numpy Generator seed 641. Every rank keeps E / R experts.

  corpus  train chunks   held-out chunks
  docs    0..3           4..7
  code    0..1           2..3
  c4      0..2           3..5
  chat    0..2           3..5

Output: ``ep_g`` = rank of expert, uint8 [L, E], compressed npz (the format of the shipped tables, named
``ep_L<L>_E<E>_R<R>.npz``). Reported per held-out set: n_max mean, P(n_max >= 4), its histogram and E[t(n_max)] for the
contiguous and the trained placement, and the estimated change per verify step (L layers), also for a census skewed
x 1.5 (mean + 1.5 (n_max - mean)). Prints PLACE_DONE.
"""

import argparse
import json
import time

import numpy as np
import torch

CORPORA = ("docs", "code", "c4", "chat")  # training windows are concatenated in this order
TRAIN = {"docs": [0, 1, 2, 3], "code": [0, 1], "c4": [0, 1, 2], "chat": [0, 1, 2]}
TEST = {"docs": [4, 5, 6, 7], "code": [2, 3], "c4": [3, 4, 5], "chat": [3, 4, 5]}
SEED, SWEEPS, CANDIDATES = 641, 6, 24


def cost_vector(table: dict, nmax: int = 40) -> np.ndarray:
    m = {int(n): float(v) for n, v in table.items()}
    ns = sorted(m)
    sl = (m[ns[-1]] - m[ns[-2]]) / (ns[-1] - ns[-2])
    return np.array([m[n] if n in m else (np.interp(n, ns, [m[x] for x in ns]) if n < ns[-1]
                                          else m[ns[-1]] + sl * (n - ns[-1])) for n in range(nmax)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--arm", default="dynamic")
    ap.add_argument("--out", required=True)
    ap.add_argument("routes", nargs=4, metavar="corpus=route.pt")
    a = ap.parse_args()
    paths = dict(r.split("=", 1) for r in a.routes)
    if sorted(paths) != sorted(CORPORA):
        ap.error(f"give one route file for each of {CORPORA}")
    NR, T, E = a.ranks, a.tokens, a.experts
    if E % NR:
        ap.error(f"E = {E} is not a multiple of R = {NR}")
    if NR > 255:
        ap.error("at most 255 ranks (uint8 table)")
    R = {k: torch.load(paths[k])["ROUTE"].long().numpy() for k in CORPORA}
    for k, v in R.items():
        print(f"{k}: ROUTE {v.shape}", flush=True)
        assert max(TRAIN[k] + TEST[k]) < v.shape[0], (k, v.shape)
        assert int(v.max()) < E, (k, int(v.max()), E)
    L = R["docs"].shape[1]
    K = R["docs"].shape[3]
    assert all(v.shape[1] == L and v.shape[3] == K for v in R.values())
    TV = cost_vector(json.load(open(a.cost))["arms"][a.arm])
    print(f"place: R={NR} T={T} E={E} K={K} L={L} local={E // NR} arm={a.arm}", flush=True)
    rng = np.random.default_rng(SEED)

    def act(Rr, chunks, l):
        W = Rr.shape[2] // T
        x = Rr[chunks, l, : W * T].reshape(len(chunks) * W, T * K)
        m = np.zeros((x.shape[0], E), bool)
        np.put_along_axis(m, x, True, axis=1)
        return m

    def search(A, tobj):
        Ai = A.astype(np.int32)
        pl = np.repeat(np.arange(NR), E // NR)
        Lr = np.zeros((A.shape[0], NR), np.int32)
        for r in range(NR):
            Lr[:, r] = Ai[:, pl == r].sum(1)

        def obj(Lm):
            mx = Lm.max(1)
            return tobj[mx].mean() + 0.5 * mx.mean() + 1e-3 * (Lm.astype(np.float64) ** 2).sum(1).mean()

        cur = obj(Lr)
        freq = Ai.mean(0)
        for _ in range(SWEEPS):
            improved = 0
            for u in np.argsort(-freq)[: E // 2]:
                ru = pl[u]
                best, bv, bL = None, cur, None
                for v in rng.choice(E, CANDIDATES, replace=False):
                    rv = pl[v]
                    if rv == ru:
                        continue
                    d = Ai[:, v] - Ai[:, u]
                    Lt = Lr.copy()
                    Lt[:, ru] += d
                    Lt[:, rv] -= d
                    o = obj(Lt)
                    if o < bv - 1e-9:
                        best, bv, bL = v, o, Lt
                if best is not None:
                    pl[u], pl[best] = pl[best], pl[u]
                    Lr, cur = bL, bv
                    improved += 1
            if not improved:
                break
        return pl

    t0 = time.time()
    PLG = []
    for l in range(L):
        A = np.concatenate([act(R[k], TRAIN[k], l) for k in CORPORA])
        PLG.append(search(A, TV))
        if l % 10 == 0:
            print(f"  layer {l} done ({time.time() - t0:.0f} s, {A.shape[0]} training windows)", flush=True)
    PLG = np.stack(PLG)
    for l in range(L):
        assert (np.bincount(PLG[l], minlength=NR) == E // NR).all()
    np.savez_compressed(a.out, ep_g=PLG.astype(np.uint8))
    print(f"saved {a.out} ep_g {PLG.shape} (file name of the shipped table: ep_L{L}_E{E}_R{NR}.npz)", flush=True)
    summary = {}
    for name in CORPORA:
        print(f"== {name} held-out chunks {TEST[name]}")
        res = {}
        for lay in ("contiguous", "trained"):
            nm, sk = [], []
            for l in range(L):
                A = act(R[name], TEST[name], l)
                pl = np.repeat(np.arange(NR), E // NR) if lay == "contiguous" else PLG[l]
                it = A.astype(np.int32) @ np.eye(NR, dtype=np.int32)[pl]
                mx, mean = it.max(1), it.mean(1)
                nm.append(mx)
                sk.append(mean + 1.5 * (mx - mean))
            nm, sk = np.concatenate(nm), np.concatenate(sk)
            hist = {int(k): round(float(v) / len(nm), 4) for k, v in enumerate(np.bincount(nm)) if v}
            print(f"  {lay}: n_max mean {nm.mean():.3f} P(n_max>=4) {float((nm >= 4).mean()):.4f} hist {hist}")
            res[lay] = (TV[nm].mean(), np.interp(sk, np.arange(len(TV)), TV).mean())
        b = res["contiguous"]
        for lay, (t, ts) in res.items():
            d, ds = L * (t - b[0]) / 1e3, L * (ts - b[1]) / 1e3
            summary[(name, lay)] = (d, ds)
            print(f"    {lay:10s}: E[t] {t:6.1f} us  step {d:+.3f} ms | skew x1.5 {ts:6.1f} us  step {ds:+.3f} ms")
    print(f"SUMMARY step ms vs contiguous (census / skew x1.5), arm {a.arm}: "
          + " | ".join(f"{n} {summary[(n, 'trained')][0]:+.3f}/{summary[(n, 'trained')][1]:+.3f}" for n in CORPORA))
    print(f"total {time.time() - t0:.0f} s")
    print("PLACE_DONE")


if __name__ == "__main__":
    main()
