# SPDX-License-Identifier: Apache-2.0
"""Integration accuracy test for the optimized Muse-Glimmer implementation (Trn2).

Serves the real checkpoint with ``MUSE_GLIMMER_IMPL=optimized`` and the README
recipe (FP8 MLP, FP8 KV cache, TP=4 at LNC=2 on a trn2.3xlarge). It then checks
two things:

1. Greedy tokens against Hugging Face transformers (BF16) on 10 prompts: text,
   tools, a 3k-token needle prompt, synthetic images and synthetic videos
   (``data/hf_greedy_goldens.json``). Each prompt must reproduce at least its
   first ``MIN_EXACT`` HF tokens. After that a divergence is accepted only where
   HF's own top-two margin is below ``NEAR_TIE``: FP8 rounding can flip a token
   there, and the rest of that prompt is then not compared.
2. The known answers of the reference integration test (text, image count,
   image color, video).

Install the package and the FP8 KV scales, then:

    pip install -e contrib/models/muse_glimmer
    MUSE_GLIMMER_KV_SCALES=/path/to/kv_scales.json NEURON_LOGICAL_NC_CONFIG=2 \\
        pytest contrib/models/muse_glimmer/test/integration/test_model_optimized.py -v -s --timeout=7200

``kv_scales.json`` comes from ``tools/calibrate_kv_scales.py``. Without it the
test runs with a BF16 KV cache. The first run compiles the graphs (about an
hour on a trn2.3xlarge).
"""

import glob
import json
import os
import pathlib

import numpy as np
import pytest
from PIL import Image, ImageDraw

MODEL_PATH = os.environ.get("MUSE_GLIMMER_MODEL_PATH", "meta-models/Muse-Glimmer-30B")
KV_SCALES = os.environ.get("MUSE_GLIMMER_KV_SCALES", "")
GOLDENS = pathlib.Path(__file__).parent / "data" / "hf_greedy_goldens.json"
MIN_EXACT = 4
NEAR_TIE = 1.0

pytestmark = pytest.mark.skipif(
    not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)"
)


def synth_image(w: int, h: int, seed: int) -> Image.Image:
    """Deterministic test image: gradients and filled circles."""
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
    for _ in range(6):
        cx, cy, r = (
            rng.integers(0, w),
            rng.integers(0, h),
            rng.integers(h // 12, h // 5),
        )
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = rng.integers(0, 255, 3)
    return Image.fromarray(img)


VIDEOS = {
    "video_short": dict(num_frames=32, w=448, h=252, fps=4.0, seed=0),
    "video_tiny": dict(num_frames=12, w=448, h=252, fps=3.0, seed=1),
}


def synth_video(name: str):
    """Deterministic test video (moving shapes on a drifting gradient) and its metadata."""
    num_frames, w, h, fps, seed = (
        VIDEOS[name][k] for k in ("num_frames", "w", "h", "fps", "seed")
    )
    rng = np.random.default_rng(1000 + seed)
    yy, xx = np.mgrid[0:h, 0:w]
    shapes = [
        dict(
            x0=float(rng.uniform(0, w)),
            y0=float(rng.uniform(0, h)),
            vx=float(rng.uniform(-0.12, 0.12) * w),
            vy=float(rng.uniform(-0.12, 0.12) * h),
            r=int(rng.integers(h // 12, h // 5)),
            color=rng.integers(0, 255, 3).astype(np.uint8),
            square=bool(rng.integers(0, 2)),
        )
        for _ in range(5)
    ]
    frames = np.empty((num_frames, h, w, 3), dtype=np.uint8)
    for i in range(num_frames):
        t = i / fps
        shift = int(round(20 * t))
        img = np.stack(
            [
                ((xx + shift) * 255 // max(w - 1, 1)) % 256,
                (yy * 255 // max(h - 1, 1)),
                ((xx + yy + 3 * shift) * 127 // max(w + h, 1)) % 256,
            ],
            -1,
        ).astype(np.uint8)
        for k, s in enumerate(shapes):
            cx = (s["x0"] + s["vx"] * t) % w
            cy = (s["y0"] + s["vy"] * t) % h
            if s["square"]:
                mask = (np.abs(xx - cx) < s["r"]) & (np.abs(yy - cy) < s["r"])
            else:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < s["r"] ** 2
            img[mask] = np.roll(s["color"], (i // 4 + k) % 3)
        frames[i] = img
    meta = {
        "fps": float(fps),
        "total_num_frames": int(num_frames),
        "duration": num_frames / fps,
        "frames_indices": list(range(num_frames)),
    }
    return frames, meta


def _mm_data(media):
    imgs = [synth_image(*m[1]) for m in media if m[0] == "synth"]
    vids = [synth_video(m[1]) for m in media if m[0] == "video"]
    d = {}
    if imgs:
        d["image"] = imgs[0] if len(imgs) == 1 else imgs
    if vids:
        d["video"] = vids[0] if len(vids) == 1 else vids
    return d


@pytest.fixture(scope="module")
def llm():
    os.environ["MUSE_GLIMMER_IMPL"] = "optimized"
    os.environ.setdefault("MUSE_GLIMMER_FP8", "mlp")
    os.environ.setdefault("VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION", "0.15")
    os.environ.setdefault("VLLM_NEURON_BARRIER_TIMEOUT", "28800")
    os.environ.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")
    import muse_glimmer_neuron

    muse_glimmer_neuron.register()
    from vllm import LLM

    return LLM(
        model=MODEL_PATH,
        tensor_parallel_size=4,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        kv_cache_dtype="fp8" if KV_SCALES else "auto",
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs={"max_image_tokens": 1024},
        media_io_kwargs={"video": {"num_frames": -1}},
        allowed_local_media_path="/",
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [1024, 4096, 8192],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "encoder_attention_block_size": 4096,
                # Up to 2048 merged tokens per item: the 16-frame test video needs 1152.
                "num_encoder_input_buckets": [4096, 8192],
                "encoder_cache_num_blocks": 8193,
                "tp_size": 4,
            },
        },
    )


def _check_tokens(name, got, want, margins):
    for i, (g, w) in enumerate(zip(got, want)):
        if g == w:
            continue
        assert i >= MIN_EXACT, (
            f"{name}: token {i} differs from HF ({g} != {w}) within the first {MIN_EXACT}"
        )
        assert margins[i] < NEAR_TIE, (
            f"{name}: token {i} differs from HF ({g} != {w}) and HF's top-two margin {margins[i]:.3f} "
            f">= {NEAR_TIE} is not a near-tie"
        )
        return f"diverged at {i} (near-tie, HF margin {margins[i]:.3f})"
    return "all equal"


def test_greedy_matches_hf(llm):
    from vllm import SamplingParams

    goldens = json.load(open(GOLDENS))["prompts"]
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    reqs = []
    for g in goldens.values():
        req = {"prompt": g["prompt"]}
        if g["media"]:
            req["multi_modal_data"] = _mm_data(g["media"])
        reqs.append(req)
    outs = llm.generate(reqs, sp, use_tqdm=False)
    for (name, g), out in zip(goldens.items(), outs):
        status = _check_tokens(
            name, list(out.outputs[0].token_ids), g["tokens"], g["hf_margins"]
        )
        print(f"{name}: {status}")


def _answer(text: str) -> str:
    return text.rsplit("to=user", 1)[-1].strip().lower()


def _ask(llm, content, max_tokens=256):
    from vllm import SamplingParams

    out = llm.chat(
        [[{"role": "user", "content": content}]],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
        chat_template_kwargs={"reasoning_strength": "low"},
    )
    return _answer(out[0].outputs[0].text)


def _red_circles(n: int) -> Image.Image:
    img = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(img)
    for i in range(n):
        x = 60 + i * 130
        draw.ellipse((x, 170, x + 100, 270), fill="red")
    return img


def test_text(llm):
    assert "paris" in _ask(llm, "What is the capital of France? Answer in one word.")


def test_image_count(llm):
    answer = _ask(
        llm,
        [
            {"type": "image_pil", "image_pil": _red_circles(3)},
            {
                "type": "text",
                "text": "How many red circles are in the image? Answer with a number.",
            },
        ],
    )
    assert "3" in answer or "three" in answer


def test_image_color(llm):
    answer = _ask(
        llm,
        [
            {
                "type": "image_pil",
                "image_pil": Image.new("RGB", (640, 480), (0, 160, 0)),
            },
            {"type": "text", "text": "What color is this image? Answer in one word."},
        ],
    )
    assert "green" in answer


def test_video(llm):
    from vllm.assets.video import VideoAsset

    path = os.path.abspath(VideoAsset("baby_reading").video_path)
    answer = _ask(
        llm,
        [
            {"type": "video_url", "video_url": {"url": f"file://{path}"}},
            {"type": "text", "text": "Who is in this video? Answer in a few words."},
        ],
    )
    assert any(w in answer for w in ("baby", "child", "toddler", "kid", "infant"))
