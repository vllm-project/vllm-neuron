# SPDX-License-Identifier: Apache-2.0
"""K/V scales of the FP8 KV cache (``--kv-cache-dtype fp8``).

The Qwen3.5 FP8 checkpoints ship no KV scales, and a unit scale would cast K and
V straight into e4m3 (Trn2 range 240), which wastes most of the range or clips,
depending on the layer. So the FP8 cache needs a calibrated profile: one
safetensors file with, per full-attention layer ``i``,

    model.language_model.layers.{i}.self_attn.k_scale   fp32 scalar
    model.language_model.layers.{i}.self_attn.v_scale   fp32 scalar

holding *dequantization* scales ``d`` (``x ~= fp8 * d``, ``d = absmax / 240``)
of K after the q/k norm and the partial RoPE and of V, which is what the cache
stores. The metadata records ``target_fp8_max`` and per-layer fingerprints of
the attention norms, so a profile cannot be applied to another checkpoint by
accident. An MTP draft layer is one more layer index (60 on 397B-A17B).

The profile is found at ``$QWEN3_5_KV_SCALES``, else
``<checkpoint>/kv_scales.safetensors``, else the profile in this folder's
``kv_profiles/`` (next to this module) whose fingerprints match the checkpoint.
``QWEN3_5_KV_SCALES=unit`` forces scale 1.0 (testing only).

Calibrate one on the served model (BF16 KV cache, prefill only) with

    python kv_scales.py calibrate <checkpoint> <samples.json> <out.safetensors> [vllm args as JSON]

``samples.json`` is a list of token-id lists that fit the KV pool together
(each slot is written once). The absmax of each layer is taken over the cache
slots the run changed, and the maximum over the TP ranks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

PROFILE_FORMAT = "qwen3_5-kv-scale-profile/v1"
PROFILE_ENV = "QWEN3_5_KV_SCALES"
PROFILE_FILE = "kv_scales.safetensors"
BUNDLED = Path(__file__).resolve().parent / "kv_profiles"
_KEY = "model.language_model.layers.{}.self_attn.{}"
_MTP_KEY = "mtp.layers.{}.self_attn.{}"


def _ckpt_key(layer: int, name: str, num_hidden_layers: int) -> str:
    """Checkpoint name of a layer's tensor; layers past the stack are MTP layers."""
    if layer >= num_hidden_layers:
        return _MTP_KEY.format(layer - num_hidden_layers, name)
    return _KEY.format(layer, name)


def fingerprints(ckpt_dir: str, layers: list[int], num_hidden_layers: int) -> list[str]:
    """Per layer: sha256 of its q_norm and k_norm weights (identical in the FP8 and converted checkpoints)."""
    index = Path(ckpt_dir, "model.safetensors.index.json")
    weight_map = json.loads(index.read_text())["weight_map"]
    handles, out = {}, []
    for i in layers:
        h = hashlib.sha256()
        for name in ("q_norm.weight", "k_norm.weight"):
            key = _ckpt_key(i, name, num_hidden_layers)
            f = weight_map[key]
            if f not in handles:
                handles[f] = safe_open(os.path.join(ckpt_dir, f), "pt")
            h.update(key.encode())
            h.update(handles[f].get_tensor(key).float().contiguous().numpy().tobytes())
        out.append(h.hexdigest()[:16])
    return out


def save_profile(path: str, layers: list[int], k_absmax, v_absmax, fp8_max: float, meta: dict) -> None:
    from safetensors.torch import save_file

    tensors = {}
    for i, ka, va in zip(layers, k_absmax, v_absmax, strict=True):
        for name, a in (("k_scale", ka), ("v_scale", va)):
            if not (math.isfinite(a) and a > 0):
                raise ValueError(f"layer {i} {name}: absmax {a} is not finite and positive")
            tensors[_KEY.format(i, name)] = torch.tensor(a / fp8_max, dtype=torch.float32)
    meta = {k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()}
    meta.update(format=PROFILE_FORMAT, target_fp8_max=str(fp8_max), layers=json.dumps(layers))
    save_file(tensors, path, metadata=meta)


def _read(path: str) -> tuple[dict, dict]:
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != PROFILE_FORMAT:
            raise ValueError(f"{path}: not a {PROFILE_FORMAT} file")
        return {k: float(f.get_tensor(k).float().reshape(())) for k in f.keys()}, meta


def _matches(meta: dict, layers, have: list[str]) -> bool:
    want = dict(zip(json.loads(meta.get("layers", "[]")), json.loads(meta.get("fingerprints", "[]"))))
    return all(want.get(i) == h for i, h in zip(layers, have))


def load_kv_scales(
    ckpt_dir: str, layers: list[int], num_hidden_layers: int, fp8_max: float
) -> tuple[dict[int, tuple[float, float]], str]:
    """``{layer: (k_dequant, v_dequant)}`` for ``layers`` and the profile it came from."""
    path = os.environ.get(PROFILE_ENV)
    if path == "unit":
        return {i: (1.0, 1.0) for i in layers}, "unit"
    have = fingerprints(ckpt_dir, layers, num_hidden_layers)
    if path is None:
        candidates = [os.path.join(ckpt_dir, PROFILE_FILE)]
        candidates += sorted(str(p) for p in BUNDLED.glob("*.safetensors")) if BUNDLED.is_dir() else []
        for c in candidates:
            if os.path.isfile(c) and _matches(_read(c)[1], layers, have):
                path = c
                break
        if path is None:
            raise ValueError(
                f"The FP8 KV cache needs a K/V scale profile for {ckpt_dir}: set ${PROFILE_ENV}, put "
                f"{PROFILE_FILE} in the checkpoint directory, or calibrate one (python kv_scales.py "
                "calibrate); none of the bundled profiles matches this checkpoint."
            )
    scales, meta = _read(path)
    if float(meta["target_fp8_max"]) != fp8_max:
        raise ValueError(f"{path}: calibrated for FP8 max {meta['target_fp8_max']}, this platform clamps at {fp8_max}")
    if not _matches(meta, layers, have):
        raise ValueError(f"{path}: the attention norms differ from {ckpt_dir}; calibrate a profile for it")
    out = {}
    for i in layers:
        pair = tuple(scales.get(_KEY.format(i, n)) for n in ("k_scale", "v_scale"))
        if None in pair:
            raise KeyError(f"{path}: no K/V scales for layer {i}")
        out[i] = pair
    return out, path


# ── calibration (runs on the device, through vLLM) ─────────────────────────


def _attention_layers(worker):
    model = worker.model_runner.model
    model = getattr(model, "_orig_mod", model)
    return [m for m in model.modules() if getattr(m, "k_cache", None) is not None and hasattr(m, "layer_idx")]


def _slots(cache):
    x = cache.detach().cpu()  # [blocks, kv_heads, block, head_dim]
    return x.transpose(1, 2).reshape(-1, x.shape[1] * x.shape[3])


def _signature(x):
    x = x.to(torch.float64)
    return torch.stack([x.sum(-1), x.abs().sum(-1)], -1)


def _snapshot(worker):
    worker._kv_calib = {
        a.layer_idx: [_signature(_slots(c)) for c in (a.k_cache, a.v_cache)] for a in _attention_layers(worker)
    }
    worker._kv_absmax = {}
    return len(worker._kv_calib)


def _accumulate(worker):
    """Fold the cache slots changed since the last call into the running per-layer absmax.

    Called after every sample: freed blocks are reused by the next request, so
    one pass over all samples would only see the last ones.
    Returns the slots this sample changed (first layer).
    """
    slots = 0
    for a in _attention_layers(worker):
        acc = worker._kv_absmax.setdefault(a.layer_idx, [0.0, 0.0])
        for j, c in enumerate((a.k_cache, a.v_cache)):
            x = _slots(c)
            sig = _signature(x)
            changed = (sig != worker._kv_calib[a.layer_idx][j]).any(-1)
            worker._kv_calib[a.layer_idx][j] = sig
            if changed.any():
                acc[j] = max(acc[j], float(x[changed].float().abs().max()))
            slots = slots or int(changed.sum())
    return slots


def _absmax(worker):
    return worker._kv_absmax


def calibrate(ckpt: str, samples_path: str, out: str, engine_args: dict) -> None:
    from vllm import LLM, SamplingParams

    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    samples = json.load(open(samples_path))
    if isinstance(samples, dict):
        samples = samples["samples"]
    llm = LLM(model=ckpt, kv_cache_dtype="auto", **engine_args)
    llm.collective_rpc(_snapshot)
    written = 0
    for s in samples:
        llm.generate([{"prompt_token_ids": s}], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
        written += llm.collective_rpc(_accumulate)[0]
    per_rank = llm.collective_rpc(_absmax)
    layers = sorted(per_rank[0])
    k = [max(r[i][0] for r in per_rank) for i in layers]
    v = [max(r[i][1] for r in per_rank) for i in layers]
    tokens = sum(map(len, samples))
    if written < 0.95 * tokens:
        raise RuntimeError(f"only {written} of {tokens} sample tokens changed a cache slot")
    hf = json.loads(Path(ckpt, "config.json").read_text())
    n = hf.get("text_config", hf)["num_hidden_layers"]
    save_profile(out, layers, k, v, FP8_CLAMP_MAX, {
        "fingerprints": fingerprints(ckpt, layers, n),
        "k_absmax": k, "v_absmax": v,
        "calibration": {"samples": len(samples), "tokens": tokens, "slots_written": written},
        "method": "absmax over the BF16 KV cache slots written by a prefill-only run, max over TP ranks",
    })
    for i, ka, va in zip(layers, k, v):
        print(f"layer {i:3d} k_absmax {ka:9.4f} v_absmax {va:9.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) in (5, 6) and sys.argv[1] == "calibrate":
        # The worker callables travel through collective_rpc pickled.
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        calibrate(*sys.argv[2:5], json.loads(sys.argv[5]) if len(sys.argv) == 6 else {})
    else:
        sys.exit(__doc__)
