# SPDX-License-Identifier: Apache-2.0
"""Produce ``kv_scales.json`` for the optimized Muse-Glimmer FP8 KV cache.

The FP8 KV cache of ``src/optimized`` (``--kv-cache-dtype fp8``) needs one V scale per decoder
layer, read from the file in ``MUSE_GLIMMER_KV_SCALES``. K needs no calibration: the model stores K
after its weightless Q/K RMSNorm (and RoPE on the sliding-window layers), so ``|k| <= sqrt(head_dim)``
and the kernel uses that analytic bound. The script also records the K maximum and checks the bound.

How it works: it runs the Hugging Face transformers model (BF16, eager attention) on calibration
prompts and hooks the attention function. The key and value tensors passed to attention are
exactly what the Neuron model writes to its KV cache. For each layer it records the absolute
maximum of V over all prompt and generated tokens. ``src/optimized/kv_fp8.py`` reads
``layers[i]["v_absmax"]`` and multiplies it by ``MUSE_GLIMMER_KV_V_MARGIN`` (default 2.0) to get
the FP8 V scale.

The default prompts are 28 general text prompts and 4 synthetic images. Use ``--prompts`` with a
JSON list of strings to calibrate on text from your own workload instead (recommended when it
differs a lot from chat text).

Runs on CPU (no Neuron device needed). The 30B BF16 model needs about 70 GB of host memory and
takes roughly an hour on a large CPU instance; ``--no-images`` and fewer ``--gen`` tokens make it
faster.

Usage:
    pip install "transformers>=5.17" pillow numpy
    python tools/calibrate_kv_scales.py --model meta-models/Muse-Glimmer-30B --out kv_scales.json
    MUSE_GLIMMER_KV_SCALES=$PWD/kv_scales.json vllm serve ...   # see README.md

    # Check an existing file against the bound and the model's layer count:
    python tools/calibrate_kv_scales.py --model meta-models/Muse-Glimmer-30B --check kv_scales.json
"""

import argparse
import json
import os
import time

import numpy as np
import torch

DEFAULT_TEXT = [
    "Explain how photosynthesis works to a ten-year-old.",
    "What are the main differences between TCP and UDP? Give an example use case for each.",
    "Write a short poem about autumn leaves falling in a quiet park.",
    "Translate into French: 'The meeting has been moved to Thursday afternoon because the "
    "manager is travelling.'",
    "Summarize the causes of the French Revolution in five bullet points.",
    "I have 3 apples, give away 1, buy 5 more, then eat 2. How many apples do I have? "
    "Explain step by step.",
    "Write a SQL query that returns the top 5 customers by total order value from tables "
    "customers(id, name) and orders(id, customer_id, amount).",
    "What is the difference between a list and a tuple in Python?",
    "Give me a three-day itinerary for a first visit to Kyoto.",
    "Explain the concept of entropy in thermodynamics and in information theory.",
    "Draft a polite email asking a colleague to review my pull request by Friday.",
    "Implement binary search in C and explain its time complexity.",
    "What were the key findings of the Michelson-Morley experiment?",
    "List ten common English idioms and what they mean.",
    "How does a transformer neural network use attention? Keep it under 200 words.",
    "Write a bash one-liner that finds the 10 largest files under the current directory.",
    "Compare the economic policies of mercantilism and free trade.",
    "Describe the water cycle, including evaporation, condensation and precipitation.",
    "Write a JavaScript function that debounces another function.",
    "What should I consider when choosing a mortgage?",
    "Tell me a short story about a robot who learns to paint.",
    "Explain the rules of chess for the knight and the bishop.",
    "What is the Pythagorean theorem? Prove it in one paragraph.",
    "Give a recipe for a vegetarian lasagna with a shopping list.",
    "Explain what a Kubernetes pod is and how it differs from a container.",
    "Rewrite this sentence in a formal tone: 'hey, can u send me that report asap, thx'.",
    "Discuss the pros and cons of remote work for software teams.",
    "Here is a log excerpt:\n"
    + "\n".join(
        f"2026-03-0{i % 9 + 1} 12:{i:02d}:07 worker-{i % 7} INFO processed job {1000 + i} "
        f"in {37 + (i * 13) % 90} ms"
        for i in range(120)
    )
    + "\nWhich worker processed the most jobs, and what is the slowest job?",
]

DEFAULT_IMAGES = [
    ((640, 480, 101), "What shapes do you see in this picture?"),
    ((512, 512, 102), "Describe the colors in this image."),
    ((800, 448, 103), "Is there anything unusual in this image?"),
    ((448, 704, 104), "Count the circles and describe their positions."),
]


def synth_image(w: int, h: int, seed: int):
    """A deterministic gradient image with a few filled circles."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack(
        [
            (xx * 255 // max(w - 1, 1)),
            (yy * 255 // max(h - 1, 1)),
            ((xx + yy) * 127 // max(w + h, 1)),
        ],
        -1,
    ).astype(np.uint8)
    for _ in range(8):
        cx, cy, r = (
            rng.integers(0, w),
            rng.integers(0, h),
            rng.integers(h // 12, h // 5),
        )
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = rng.integers(0, 255, 3)
    return Image.fromarray(img)


def check(path: str, num_layers: int, head_dim: int) -> None:
    js = json.load(open(path))
    layers = js["layers"]
    assert len(layers) == num_layers, (
        f"{path}: {len(layers)} layers, model has {num_layers}"
    )
    assert all(float(lay["v_absmax"]) > 0 for lay in layers), (
        "v_absmax must be positive"
    )
    kmax = max(float(lay.get("k_absmax", 0.0)) for lay in layers)
    assert kmax <= head_dim**0.5 * 1.01, f"k_absmax {kmax} exceeds sqrt(head_dim)"
    vs = [float(lay["v_absmax"]) for lay in layers]
    print(
        f"OK {path}: {num_layers} layers, v_absmax [{min(vs):.3f}, {max(vs):.3f}], k_absmax max {kmax:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model", required=True, help="HF model id or local checkpoint directory"
    )
    ap.add_argument("--out", help="output JSON path")
    ap.add_argument(
        "--check", metavar="JSON", help="validate an existing kv_scales.json and exit"
    )
    ap.add_argument(
        "--prompts",
        help="JSON file with a list of text prompts (replaces the defaults)",
    )
    ap.add_argument(
        "--no-images", action="store_true", help="skip the synthetic image prompts"
    )
    ap.add_argument(
        "--gen", type=int, default=16, help="greedy tokens generated per prompt"
    )
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 96))
    args = ap.parse_args()

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(args.model).text_config
    num_layers, head_dim = cfg.num_hidden_layers, cfg.head_dim
    if args.check:
        check(args.check, num_layers, head_dim)
        return
    if not args.out:
        ap.error("--out is required unless --check is given")

    torch.set_num_threads(args.threads)
    import transformers.models.muse_glimmer.modeling_muse_glimmer as mg
    from transformers import AutoModelForImageTextToText, AutoProcessor

    stats: dict[int, dict[str, list[float]]] = {}
    eager = mg.eager_attention_forward

    def recording_attention(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kw
    ):
        if isinstance(module, mg.MuseGlimmerTextAttention):
            s = stats.setdefault(module.layer_idx, {"k": [], "v": []})
            s["k"].append(float(key.detach().float().abs().max()))
            s["v"].append(float(value.detach().float().abs().max()))
        return eager(module, query, key, value, attention_mask, scaling, dropout, **kw)

    # Eager attention looks the function up in the module at call time.
    mg.eager_attention_forward = recording_attention

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    proc = AutoProcessor.from_pretrained(args.model)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    texts = json.load(open(args.prompts)) if args.prompts else DEFAULT_TEXT
    requests = [[{"role": "user", "content": t}] for t in texts]
    if not args.no_images:
        for (w, h, seed), q in DEFAULT_IMAGES:
            requests.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": synth_image(w, h, seed)},
                            {"type": "text", "text": q},
                        ],
                    }
                ]
            )

    with torch.inference_mode():
        for i, msgs in enumerate(requests):
            inp = proc.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inp = {
                k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v)
                for k, v in dict(inp).items()
            }
            t = time.time()
            model.generate(**inp, max_new_tokens=args.gen, do_sample=False)
            print(
                f"prompt {i + 1}/{len(requests)}: {inp['input_ids'].shape[1]} tokens, {time.time() - t:.0f} s",
                flush=True,
            )

    layers = [
        {"layer": li, "v_absmax": max(stats[li]["v"]), "k_absmax": max(stats[li]["k"])}
        for li in range(num_layers)
    ]
    out = {
        "model": os.path.basename(os.path.normpath(args.model)),
        "num_prompts": len(requests),
        "gen_tokens": args.gen,
        "head_dim": head_dim,
        "k_bound_sqrt_d": head_dim**0.5,
        "layers": layers,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    check(args.out, num_layers, head_dim)


if __name__ == "__main__":
    main()
