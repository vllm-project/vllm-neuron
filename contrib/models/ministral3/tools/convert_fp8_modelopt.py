# SPDX-License-Identifier: Apache-2.0
"""Convert the Ministral 3 FP8 checkpoint to the static-FP8 layout that vllm-neuron's Llama 3 path loads.

The FP8 release (``mistralai/Ministral-3-8B-Instruct-2512``, ``quant_method: fp8``) stores per-tensor scalar scales
under HF FineGrainedFP8 names:

    <proj>.weight            float8_e4m3fn
    <proj>.weight_scale_inv  bf16 scalar, dequantization multiplier (w ~= w_fp8 * weight_scale_inv)
    <proj>.activation_scale  bf16 scalar, static input scale

vllm-neuron's static FP8 (``vllm_neuron/model/llama3/model_static_fp8.py``) reads ``<proj>.weight_scale`` /
``<proj>.input_scale`` (fp32 scalars, the ModelOpt / llm-compressor convention, same meaning). This tool writes a new
directory with the scales renamed to fp32 and a ModelOpt ``quantization_config``. The tokenizer and config files are
copied. Only the text decoder is written (``language_model.*``), so serve the result with ``--language-model-only``.

    python contrib/models/ministral3/tools/convert_fp8_modelopt.py --src <fp8 checkpoint> --dst <output dir>
"""

import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 4 << 30


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="FP8 checkpoint directory (quant_method fp8)")
    p.add_argument("--dst", required=True, help="output directory")
    a = p.parse_args()

    cfg = json.load(open(os.path.join(a.src, "config.json")))
    q = cfg.get("quantization_config") or {}
    if str(q.get("quant_method", "")).lower() != "fp8":
        raise SystemExit(f"{a.src}: expected quantization_config.quant_method 'fp8', got {q.get('quant_method')!r}")

    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.src):
        if f.endswith(".safetensors") or f.endswith(".index.json") or f in ("params.json", "consolidated.safetensors"):
            continue
        if os.path.isfile(os.path.join(a.src, f)):
            shutil.copy(os.path.join(a.src, f), a.dst)
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        # The Llama 3 path requires kv_cache_quant_algo FP8. The checkpoint has no k/v scales, so an FP8 KV cache
        # (--kv-cache-dtype fp8_e4m3) uses 1.0; the BF16 KV cache ignores this.
        "quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head"]},
    }
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=2)

    out, n_scale = {}, 0
    files = sorted(glob.glob(os.path.join(a.src, "model*.safetensors")))
    if not files:
        raise SystemExit(f"{a.src}: no model*.safetensors files")
    for fn in files:
        with safe_open(fn, "pt") as s:
            for k in s.keys():
                if not k.startswith("language_model."):
                    continue
                t = s.get_tensor(k)
                if k.endswith(".weight_scale_inv"):
                    k = k[: -len("_inv")]
                    t = t.to(torch.float32).reshape(())
                    n_scale += 1
                elif k.endswith(".activation_scale"):
                    k = k[: -len("activation_scale")] + "input_scale"
                    t = t.to(torch.float32).reshape(())
                    n_scale += 1
                out[k] = t

    shards, cur, size = [], {}, 0
    for k in sorted(out):
        cur[k] = out[k]
        size += out[k].numel() * out[k].element_size()
        if size > SHARD_BYTES:
            shards.append(cur)
            cur, size = {}, 0
    if cur:
        shards.append(cur)
    weight_map = {}
    for i, sh in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, os.path.join(a.dst, name), metadata={"format": "pt"})
        weight_map.update({k: name for k in sh})
    with open(os.path.join(a.dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    print(f"wrote {a.dst}: {len(out)} tensors, {n_scale} scales, {len(shards)} shards")


if __name__ == "__main__":
    main()
