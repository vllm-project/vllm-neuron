# SPDX-License-Identifier: Apache-2.0
"""Routing census on CPU: the router's top-k expert ids of every token of every main-model layer, on real text.

  route_census.py --model <checkpoint dir> --corpus docs|code|c4|chat --chunks N --out <route .pt>
                  [--layers L] [--seed S] [--text-dir <dir of c4.jsonl / chat.jsonl>]
                  [--source-tree <vllm-neuron checkout>] [--threads N] [--trust-remote-code]

Model: the FP8 checkpoint (block-128 scales), run with transformers' Qwen4ExpTextModel truncated to the first L layers
(default: all). The routed experts are not held in RAM: each layer's FP8 codes and block scales are read from the
safetensors files at forward time and dequantised to bf16 (the same arithmetic as every other FP8 weight here); the
FP8 n-gram table stays FP8 and only the looked-up rows are dequantised. Host RAM peak: about 70 GiB for
Qwen3.8-Flash-Next, 31 GiB for Qwen4-35B-A3B.

Text: the records of the corpus are shuffled with ``1000 + seed`` and joined by blank lines until enough tokens; each
of the N chunks is 1024 tokens from a random offset (``Random(seed)``), after a short random header line.
  docs  the vllm-neuron documentation (``<source tree>/docs/**/*.md``), one record per file
  code  the vllm_neuron Python source (``<source tree>/vllm_neuron/**/*.py``), one record per file
  c4    ``<text dir>/c4.jsonl`` (extract_text.py)
  chat  ``<text dir>/chat.jsonl``, each conversation rendered with the model's chat template
One forward per chunk; per layer the top-k ids are recomputed from the router logits as the HF router does (softmax
fp32, top-k). Output: ``torch.save({"ROUTE": int16 [N, L, 1024, k], "L", "NCH", "SEED", "CORPUS"})``. With all layers
the next-token top-1 accuracy of each chunk is printed as a check of the loaded weights. Prints ROUTE_CENSUS_DONE.
"""

import argparse
import glob
import json
import random
import time

import torch
from safetensors import safe_open

T = 1024  # tokens per chunk
PRE = "model.language_model."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True, choices=("docs", "code", "c4", "chat"))
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=0, help="first L layers (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-dir")
    ap.add_argument("--source-tree")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--trust-remote-code", action="store_true", help="tokenizer with remote code (Qwen4-35B-A3B)")
    a = ap.parse_args()
    if a.corpus in ("docs", "code") and not a.source_tree:
        ap.error(f"--corpus {a.corpus} needs --source-tree")
    if a.corpus in ("c4", "chat") and not a.text_dir:
        ap.error(f"--corpus {a.corpus} needs --text-dir")
    M, NCH, SEED = a.model, a.chunks, a.seed
    torch.set_num_threads(a.threads)
    t0 = time.time()

    from transformers import AutoConfig, AutoTokenizer
    from transformers.initialization import no_init_weights
    from transformers.models.qwen4_exp import modeling_qwen4_exp as MQ

    from qwen4_exp_neuron import qwen4_moe

    qwen4_moe.register_hf_configs()  # the qwen4_moe config class, if transformers does not have it
    cfg = AutoConfig.from_pretrained(M)
    tc = cfg.text_config
    L = a.layers or tc.num_hidden_layers
    FULL = L == tc.num_hidden_layers
    tc.num_hidden_layers = L
    tc.layer_types = tc.layer_types[:L]
    tc._attn_implementation = "eager"
    K = tc.num_experts_per_tok
    print(f"census: model_type={cfg.model_type} L={L} E={tc.num_experts} K={K} corpus={a.corpus} chunks={NCH} "
          f"seed={SEED}", flush=True)
    with no_init_weights():
        torch.set_default_dtype(torch.bfloat16)
        model = MQ.Qwen4ExpTextModel(tc)
        torch.set_default_dtype(torch.float32)
    model.eval()

    class FP8Experts(torch.nn.Module):
        """gate / up / down as FP8 codes + block scales, read at forward time and dequantised to bf16."""

        def __init__(self, E, I, H, act):
            super().__init__()
            self.E, self.I, self.H, self.act_fn = E, I, H, act
            self.src = {}  # (e, proj) -> (file, key, scale file, scale key)

        def _read(self):
            E, I, H = self.E, self.I, self.H
            gu_q = torch.empty(E, 2 * I, H, dtype=torch.float8_e4m3fn)
            gu_s = torch.empty(E, 2 * ((I + 127) // 128), (H + 127) // 128, dtype=torch.float32)
            d_q = torch.empty(E, H, I, dtype=torch.float8_e4m3fn)
            d_s = torch.empty(E, (H + 127) // 128, (I + 127) // 128, dtype=torch.float32)
            nb = (I + 127) // 128
            byf = {}
            for (e, proj), (f, k, sf, sk) in self.src.items():
                byf.setdefault(f, []).append((e, proj, k, sf, sk))
            for f, lst in byf.items():
                with safe_open(f"{M}/{f}", framework="pt") as h:
                    for e, proj, k, sf, sk in lst:
                        w = h.get_tensor(k)
                        if sf == f:
                            s = h.get_tensor(sk)
                        else:
                            with safe_open(f"{M}/{sf}", framework="pt") as h2:
                                s = h2.get_tensor(sk)
                        if proj == "gate_proj":
                            gu_q[e, :I] = w
                            gu_s[e, :nb] = s.float()
                        elif proj == "up_proj":
                            gu_q[e, I:] = w
                            gu_s[e, nb:] = s.float()
                        else:
                            d_q[e] = w
                            d_s[e] = s.float()
            assert len(self.src) == 3 * E, len(self.src)
            return gu_q, gu_s, d_q, d_s

        def forward(self, hidden_states, top_k_index, top_k_weights):
            """Materialise this layer's bf16 experts (64-expert groups), then run the HF experts forward."""
            E, I, H = self.E, self.I, self.H
            gu_q, gu_s, d_q, d_s = self._read()
            gu = torch.empty(E, 2 * I, H, dtype=torch.bfloat16)
            dn = torch.empty(E, H, I, dtype=torch.bfloat16)
            for e0 in range(0, E, 64):
                e1 = min(E, e0 + 64)
                sf = gu_s[e0:e1].repeat_interleave(128, 1)[:, :2 * I].repeat_interleave(128, 2)[:, :, :H]
                gu[e0:e1] = (gu_q[e0:e1].float() * sf).to(torch.bfloat16)
                sf = d_s[e0:e1].repeat_interleave(128, 1)[:, :H].repeat_interleave(128, 2)[:, :, :I]
                dn[e0:e1] = (d_q[e0:e1].float() * sf).to(torch.bfloat16)
                del sf
            T_ = TPL[0]
            T_.gate_up_proj.data = gu
            T_.down_proj.data = dn
            try:
                return T_(hidden_states, top_k_index, top_k_weights)
            finally:
                T_.gate_up_proj.data = torch.empty(0, dtype=torch.bfloat16)
                T_.down_proj.data = torch.empty(0, dtype=torch.bfloat16)

    FP8X, TPL = {}, []
    for li, lay in enumerate(model.layers):
        old = lay.mlp.experts
        FP8X[li] = FP8Experts(tc.num_experts, tc.moe_intermediate_size, tc.hidden_size, old.act_fn)
        lay.mlp.experts = FP8X[li]
        if li == 0:  # one HF experts module runs every layer's forward
            old.gate_up_proj.data = torch.empty(0, dtype=torch.bfloat16)
            old.down_proj.data = torch.empty(0, dtype=torch.bfloat16)
            TPL.append(old)
            print(f"experts implementation: {old.config._experts_implementation}", flush=True)
        del old

    class NG8Emb(torch.nn.Module):
        """The n-gram table as FP8 bytes; looked-up rows dequantised as (w.float() * scale).to(bf16)."""

        def __init__(self, n, d):
            super().__init__()
            self.q = torch.empty(n, d, dtype=torch.uint8)
            self.scale = None
            self.weight = torch.empty(0, dtype=torch.bfloat16)  # the HF forward reads .weight.device only

        def forward(self, ids):
            return (self.q[ids].view(torch.float8_e4m3fn).float() * self.scale).to(torch.bfloat16)

    NG8 = {}
    for n, m in list(model.named_modules()):
        if n.endswith(".ngram_embedding") or n == "ngram_embedding":
            par = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
            w = m.weight
            NG8[n + ".weight"] = NG8Emb(*w.shape)
            setattr(par, n.rsplit(".", 1)[-1], NG8[n + ".weight"])
            del w
    NG8_SHAPE = {k: v.q.shape for k, v in NG8.items()}
    sd_names = dict(model.named_parameters())
    sd_names.update(dict(model.named_buffers()))

    wm = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]

    def want(k):
        if not k.startswith(PRE):
            return False
        r = k[len(PRE):]
        return int(r.split(".")[1]) < L if r.startswith("layers.") else True

    files = {}
    for k in wm:
        if want(k) and not k.endswith("weight_scale_inv"):
            files.setdefault(wm[k], []).append(k)

    def deq(w, s):  # fp8 [out, in] x scale_inv [ceil(out/128), ceil(in/128)] -> bf16
        o, i = w.shape
        sf = s.float().repeat_interleave(128, 0)[:o].repeat_interleave(128, 1)[:, :i]
        return (w.float() * sf).to(torch.bfloat16)

    loaded, ng_rows, ngs = set(), {}, {}

    def ng_scale(pm):
        if pm not in ngs:
            sk = PRE + pm.replace(".weight", ".weight_scale")
            with safe_open(f"{M}/{wm[sk]}", framework="pt") as h2:
                ngs[pm] = h2.get_tensor(sk).float()
            assert ngs[pm].numel() == 1, ngs[pm].shape
        return ngs[pm]

    with torch.no_grad():
        for f, ks in sorted(files.items()):
            with safe_open(f"{M}/{f}", framework="pt") as h:
                names = set(h.keys())
                for k in ks:
                    r = k[len(PRE):]
                    if ".ngram_embedding." in r:  # FP8 row shards + one per-tensor weight_scale
                        if r.endswith(".weight_scale"):
                            continue
                        pm = r.split(".ngram_embedding.")[0] + ".ngram_embedding.weight"
                        si = int(r.split(".shard_")[1].split(".")[0])
                        w = h.get_tensor(k)
                        tgt = NG8[pm]
                        n = w.shape[0]
                        tgt.q[si * n:(si + 1) * n].copy_(w.view(torch.uint8))
                        tgt.scale = ng_scale(pm)
                        ng_rows[pm] = ng_rows.get(pm, 0) + n
                        continue
                    sk = k + "_scale_inv"
                    if ".mlp.experts." in r:
                        assert h.get_slice(k).get_dtype() == "F8_E4M3", k
                        parts = r.split(".")
                        li, e, proj = int(parts[1]), int(parts[4]), parts[5]
                        FP8X[li].src[(e, proj)] = (f, k, wm[sk], sk)
                        continue
                    w = h.get_tensor(k)
                    if w.dtype == torch.float8_e4m3fn:
                        if sk in names:
                            s = h.get_tensor(sk)
                        else:  # scale in another shard
                            with safe_open(f"{M}/{wm[sk]}", framework="pt") as h2:
                                s = h2.get_tensor(sk)
                        w = deq(w, s)
                    if r not in sd_names:
                        print("UNEXPECTED", r, tuple(w.shape), flush=True)
                        continue
                    tgt = sd_names[r]
                    assert tuple(tgt.shape) == tuple(w.shape), (r, tgt.shape, w.shape)
                    tgt.data.copy_(w.to(tgt.dtype))
                    loaded.add(r)
    miss_exp = [li for li, X in FP8X.items() if len(X.src) != 3 * tc.num_experts]
    for pm, nr in ng_rows.items():  # every row of the n-gram table must come from a shard
        assert nr == NG8_SHAPE[pm][0], (pm, nr, NG8_SHAPE[pm])
        loaded.add(pm)
    plain = {n for n, _ in model.named_parameters() if ".mlp.experts." not in n}
    miss = sorted(plain - loaded)
    print(f"weights loaded in {time.time() - t0:.1f}s missing_params={miss[:10]} n_missing={len(miss)} "
          f"layers_missing_experts={miss_exp}", flush=True)
    assert not miss and not miss_exp, "missing weights"

    lm_w = None
    if FULL:  # check of the loaded weights: next-token top-1 accuracy of the full model on each chunk
        with safe_open(f"{M}/{wm['lm_head.weight']}", framework="pt") as h:
            lm_w = h.get_tensor("lm_head.weight")
        assert lm_w.dtype == torch.bfloat16, lm_w.dtype

    tok = AutoTokenizer.from_pretrained(M, trust_remote_code=a.trust_remote_code)
    if a.corpus in ("docs", "code"):
        pat = a.source_tree + ("/docs/**/*.md" if a.corpus == "docs" else "/vllm_neuron/**/*.py")
        recs = [open(p, errors="ignore").read() for p in sorted(glob.glob(pat, recursive=True))]
    else:
        recs = [json.loads(line) for line in open(f"{a.text_dir}/{a.corpus}.jsonl")]
    assert recs, f"no {a.corpus} records"
    random.Random(1000 + SEED).shuffle(recs)
    parts, ntok = [], 0
    for r in recs:
        t_ = tok.apply_chat_template(r, tokenize=False) if a.corpus == "chat" else r
        parts.append(t_)
        ntok += len(t_) // 3
        if ntok > (NCH + 2) * T * 6:
            break
    ids = tok("\n\n".join(parts))["input_ids"]
    print(f"corpus {a.corpus}: records used {len(parts)} of {len(recs)}, text tokens {len(ids)}", flush=True)
    rnd = random.Random(SEED)
    ROUTE = torch.zeros(NCH, L, T, K, dtype=torch.int16)
    for c in range(NCH):
        s = rnd.randrange(0, len(ids) - T)
        head = tok(f"Run {rnd.random()}.\n")["input_ids"]
        x = torch.tensor([(head + ids[s:s + T])[:T]])
        t1 = time.time()
        with torch.no_grad():
            out = model(input_ids=x, output_router_logits=True, use_cache=False)
            acc = ""
            if lm_w is not None:
                pred = (out.last_hidden_state[0, :-1].to(torch.bfloat16) @ lm_w.T).argmax(-1)
                acc = f" next-token top1 acc {(pred == x[0, 1:]).float().mean().item():.3f}"
        rl = out.router_logits
        assert len(rl) == L, len(rl)
        for li, lg in enumerate(rl):
            assert lg.shape == (T, tc.num_experts), lg.shape
            ROUTE[c, li] = torch.topk(torch.softmax(lg.float(), -1), K, -1).indices.to(torch.int16)
        print(f"chunk {c}: forward {time.time() - t1:.1f}s{acc}", flush=True)
    torch.save({"ROUTE": ROUTE, "L": L, "NCH": NCH, "SEED": SEED, "CORPUS": a.corpus}, a.out)
    import resource

    print(f"saved {a.out} ROUTE {tuple(ROUTE.shape)}; peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)
    print(f"ROUTE_CENSUS_DONE total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
