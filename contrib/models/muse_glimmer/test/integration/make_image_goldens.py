# SPDX-License-Identifier: Apache-2.0
"""Make the HF CPU goldens that ``test_logits.py::test_image_logits`` reads.

Two image prompts (one user turn: the image, then a question; chat template with
``reasoning_effort="low"``): a 448x448 drawing made here, and COCO val2017 image 39769
(640x480, two cats; CC BY-SA 2.0). For each, the FP32 model decodes 32 greedy steps, then the
BF16 model is teacher-forced along those tokens (as
``vllm_neuron.accuracy.goldens.reference_logits.generate_three_way_reference_logits`` does for
text). Needs a transformers with Muse-Glimmer 1.5 vision support (PR #52262) and about
2 x 120 GB of host memory; takes about an hour on 96 cores.

    python contrib/models/muse_glimmer/test/integration/make_image_goldens.py \\
        --model /path/to/Muse-Glimmer-1.5-30B --out /path/to/vision_goldens
    MUSE_GLIMMER_VISION_GOLDENS=/path/to/vision_goldens/goldens.pt pytest ...

``goldens.pt`` holds per prompt: ``names``, ``prompts`` (rendered template text),
``images`` (paths), ``input_ids`` ([[ids]], image tokens expanded), ``pixel_values``,
``image_grid_thw``, ``fp32_logits`` and ``dtype_logits`` ([32, 1, vocab]).
"""

import argparse
import os
import urllib.request

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
)

OUTPUT_LENGTH = 32
COCO_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def _draw_shapes(path):
    img = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 200, 200], fill=(220, 30, 30))
    d.ellipse([250, 40, 420, 210], fill=(30, 80, 220))
    d.polygon([(120, 420), (40, 260), (200, 260)], fill=(30, 170, 60))
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 110
        )
    except OSError:
        font = ImageFont.load_default()
    d.text((255, 270), "42", fill="black", font=font)
    img.save(path)


def _cache(out):
    cache = getattr(out, "cache", None)
    return cache if cache is not None else out.past_key_values


def _run(model, enc, dtype, teacher=None):
    """Prefill (with the image) + OUTPUT_LENGTH - 1 decode steps; logits [steps, vocab]."""
    with torch.inference_mode():
        feats = model.model.get_image_features(
            enc["pixel_values"].to(dtype), enc["image_grid_thw"], return_dict=True
        )
        out = model(
            input_ids=enc["input_ids"],
            mm_encoder_outputs={"image": feats},
            use_cache=True,
            return_dict=True,
        )
        cache = _cache(out)
        steps = [out.logits[0, -1].float()]
        tokens = [int(steps[0].argmax())]
        for s in range(1, OUTPUT_LENGTH):
            nxt = tokens[-1] if teacher is None else teacher[s - 1]
            out = model(
                input_ids=torch.tensor([[nxt]]),
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = _cache(out)
            steps.append(out.logits[0, -1].float())
            tokens.append(int(steps[-1].argmax()))
    return torch.stack(steps), tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/images", exist_ok=True)
    shapes = f"{args.out}/images/shapes_448.png"
    coco = f"{args.out}/images/coco_val2017_000000039769.jpg"
    _draw_shapes(shapes)
    if not os.path.exists(coco):
        urllib.request.urlretrieve(COCO_URL, coco)
    cases = [
        ("img_shapes", shapes, "Describe the shapes, their colors, and the number in this image."),
        ("img_coco_cats", coco, "What animals are in this picture, and what are they doing?"),
    ]
    proc = AutoProcessor.from_pretrained(args.model)
    encs = []
    for _, path, question in cases:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        ]
        text = proc.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
            current_date="2026-12-19",
        )
        image = Image.open(path).convert("RGB")
        # the template text already starts with the BOS token
        enc = proc(text=[text], images=[image], return_tensors="pt", add_special_tokens=False)
        encs.append((text, enc))

    fp32_logits, fp32_tokens, dtype_logits = [], [], []
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    for (name, _, _), (_, enc) in zip(cases, encs):
        logits, tokens = _run(model, enc, torch.float32)
        print(name, "fp32:", proc.tokenizer.decode(tokens), flush=True)
        fp32_logits.append(logits.unsqueeze(1))
        fp32_tokens.append(tokens)
    del model
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    for (_, enc), tokens in zip(encs, fp32_tokens):
        logits, _ = _run(model, enc, torch.bfloat16, teacher=tokens)
        dtype_logits.append(logits.unsqueeze(1))
    torch.save(
        {
            "names": [name for name, _, _ in cases],
            "prompts": [text for text, _ in encs],
            "images": [path for _, path, _ in cases],
            "input_ids": [[enc["input_ids"][0].tolist()] for _, enc in encs],
            "pixel_values": [enc["pixel_values"].float() for _, enc in encs],
            "image_grid_thw": [enc["image_grid_thw"] for _, enc in encs],
            "fp32_logits": fp32_logits,
            "dtype_logits": dtype_logits,
        },
        f"{args.out}/goldens.pt",
    )


if __name__ == "__main__":
    main()
