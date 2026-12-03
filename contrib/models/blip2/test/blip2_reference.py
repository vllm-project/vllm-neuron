# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the BLIP-2 tests: the checkpoint, the test image, the
transformers references and a tiny random checkpoint.

The references use the transformers ``Blip2ForConditionalGeneration`` (eager
attention) and do not use the code in ``src/``. A BF16 load of that class
runs every module in BF16, the Q-Former and the query tokens included (its
``_keep_in_fp32_modules`` applies to FP16 loads only), as the model of
``src/`` does.
"""

from __future__ import annotations

import gc
import hashlib
import os

import torch

#: The checkpoint and the revision that the tests and the README pin.
MODEL_ID = "Salesforce/blip2-opt-2.7b"
REVISION = "59a1ef6c1e5117b3f65523d1c6066825bcf315e3"
#: A local snapshot of ``REVISION``. Without it the tests download ``REVISION``.
CHECKPOINT_ENV = "BLIP2_CHECKPOINT_PATH"

#: The architecture string of the checkpoint.
ARCHITECTURE = "Blip2ForConditionalGeneration"
NUM_QUERY_TOKENS = 32
IMAGE_TOKEN_ID = 50265
BOS_TOKEN_ID = 2

#: ``config.json`` of the checkpoint at ``REVISION``.
PINNED_CONFIG = {
    "architectures": ["Blip2ForConditionalGeneration"],
    "image_text_hidden_size": 256,
    "image_token_index": 50265,
    "initializer_factor": 1.0,
    "initializer_range": 0.02,
    "model_type": "blip-2",
    "num_query_tokens": 32,
    "qformer_config": {"classifier_dropout": None, "model_type": "blip_2_qformer"},
    "text_config": {
        "_name_or_path": "facebook/opt-2.7b",
        "activation_dropout": 0.0,
        "architectures": ["OPTForCausalLM"],
        "eos_token_id": 50118,
        "ffn_dim": 10240,
        "hidden_size": 2560,
        "model_type": "opt",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "prefix": "</s>",
        "torch_dtype": "float16",
        "vocab_size": 50304,
        "word_embed_proj_dim": 2560,
    },
    "torch_dtype": "float32",
    "transformers_version": "4.47.0.dev0",
    "use_decoder_only_language_model": True,
    "vision_config": {
        "dropout": 0.0,
        "initializer_factor": 1.0,
        "model_type": "blip_2_vision_model",
        "num_channels": 3,
        "projection_dim": 512,
    },
}

#: The side of the test image. The processor resizes it to 224 x 224.
IMAGE_SIZE = 224


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the pinned checkpoint.

    ``BLIP2_CHECKPOINT_PATH`` wins. Without it, the function downloads
    ``REVISION`` from the Hugging Face Hub (about 15 GB of FP32 safetensors).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path} has no config.json. Point it at a local "
                f"snapshot of {MODEL_ID} at revision {REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    )


def make_image():
    """Return the 224 x 224 RGB test image, drawn in code.

    A red disc and a yellow square on a blue background. The pixels do not
    depend on the platform: only axis-aligned shapes and a disc of integer
    coordinates.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (40, 90, 200))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 40, 120, 130), fill=(220, 30, 30))
    draw.rectangle((130, 120, 200, 190), fill=(240, 220, 40))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image pixels (the golden cache key)."""
    return hashlib.sha256(image.tobytes()).hexdigest()


def expand_prompt(
    ids: list[int],
    num_query_tokens: int = NUM_QUERY_TOKENS,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> list[int]:
    """Return the prompt ids with the image tokens, in the BLIP-2 layout.

    vLLM's BLIP-2 processor and the transformers ``Blip2Processor`` put the
    ``num_query_tokens`` image tokens first, then the tokenized prompt (BOS,
    then the text).

    Example:
        >>> expand_prompt([2, 100], num_query_tokens=2)
        [50265, 50265, 2, 100]
    """
    return [image_token_id] * num_query_tokens + list(ids)


def pixel_values(checkpoint: str, image) -> torch.Tensor:
    """Return the FP32 ``[1, 3, 224, 224]`` pixels of the checkpoint processor."""
    from transformers import BlipImageProcessor

    processor = BlipImageProcessor.from_pretrained(checkpoint)
    return processor(images=image, return_tensors="pt")["pixel_values"].to(
        torch.float32
    )


def load_hf_model(checkpoint: str, dtype: torch.dtype):
    """Load the transformers BLIP-2 model with eager attention."""
    from transformers import Blip2ForConditionalGeneration as HFBlip2

    model = HFBlip2.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


def _next_logits(model, ids: list[int], pixels: torch.Tensor | None) -> torch.Tensor:
    """Return the logits after ``ids`` (no KV cache), ``[seq_len, vocab]`` FP32."""
    ids_t = torch.tensor([ids])
    mask = torch.ones_like(ids_t)
    if pixels is None:
        out = model.language_model(
            input_ids=ids_t, attention_mask=mask, use_cache=False
        )
    else:
        out = model(
            input_ids=ids_t, pixel_values=pixels, attention_mask=mask, use_cache=False
        )
    return out.logits[0].float()


def greedy_logits(
    model, ids: list[int], pixels: torch.Tensor | None, output_length: int
) -> torch.Tensor:
    """Greedy-decode ``output_length`` tokens. Return ``[output_length, 1, vocab]``.

    A text prompt (``pixels`` None) runs the OPT language model of the
    checkpoint. An image prompt runs the whole BLIP-2 model on the pixels.
    """
    ids = list(ids)
    steps = []
    with torch.no_grad():
        for _ in range(output_length):
            step = _next_logits(model, ids, pixels)[-1]
            steps.append(step)
            ids.append(int(step.argmax()))
    return torch.stack(steps).unsqueeze(1)


def teacher_forced_logits(
    model, ids: list[int], pixels: torch.Tensor | None, teacher: list[int]
) -> torch.Tensor:
    """Run one forward over the prompt and ``teacher[:-1]``. Return
    ``[len(teacher), 1, vocab]``: row ``i`` gives the logits that select token
    ``i``."""
    with torch.no_grad():
        logits = _next_logits(model, list(ids) + list(teacher[:-1]), pixels)
    return logits[len(ids) - 1 :].unsqueeze(1)


def make_compute_fn(items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    Args:
        items: One dict per prompt with ``ids`` (the prompt ids, with the image
            tokens for an image prompt) and, for an image prompt,
            ``pixel_values`` (FP32).

    The FP32 model gives the greedy baseline (``fp32_logits``). A model in the
    target dtype, teacher-forced along the FP32 greedy tokens, gives
    ``dtype_logits``. Each model is freed before the next one loads.
    """

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        del tokenizer
        assert len(prompts) == len(items)
        model = load_hf_model(model_checkpoint, torch.float32)
        fp32_logits = [
            greedy_logits(model, item["ids"], item.get("pixel_values"), output_length)
            for item in items
        ]
        del model
        gc.collect()

        teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
        model = load_hf_model(model_checkpoint, dtype)
        dtype_logits = []
        for item, teacher in zip(items, teachers):
            pixels = item.get("pixel_values")
            if pixels is not None:
                pixels = pixels.to(dtype)
            dtype_logits.append(
                teacher_forced_logits(model, item["ids"], pixels, teacher)
            )
        del model
        gc.collect()
        return {
            "input_ids": [[list(item["ids"])] for item in items],
            "fp32_logits": fp32_logits,
            "dtype_logits": dtype_logits,
        }

    return compute_fn


# =============================================================================
# Tiny random checkpoint (CPU unit tests)
# =============================================================================

#: Tiny geometry with the head dimensions of the real model: text head_dim 80
#: (4 heads, so TP 2 gives 2 heads on each rank as TP 16 does on the 32-head
#: checkpoint) and vision head_dim 88 (2 heads, 1 on each rank at TP 2, as at
#: TP 16 on the 16-head tower).
TINY_TEXT = {
    "vocab_size": 256,
    "hidden_size": 320,
    "num_hidden_layers": 2,
    "ffn_dim": 640,
    "num_attention_heads": 4,
    "max_position_embeddings": 256,
    "word_embed_proj_dim": 320,
    "bos_token_id": 2,
    "eos_token_id": 2,
    "pad_token_id": 1,
}
TINY_VISION = {
    "hidden_size": 176,
    "intermediate_size": 352,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "image_size": 28,
    "patch_size": 14,
}
TINY_QFORMER = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 128,
}
TINY_NUM_QUERY_TOKENS = 8
TINY_IMAGE_TOKEN_ID = 250


def _tiny_tokenizer():
    """A word-level tokenizer with the OPT special tokens and ``<image>``."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for i in range(4, TINY_IMAGE_TOKEN_ID):
        vocab[f"w{i}"] = i
    vocab["<image>"] = TINY_IMAGE_TOKEN_ID
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="</s> $A", special_tokens=[("</s>", 2)]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="</s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.add_special_tokens({"additional_special_tokens": ["<image>"]})
    return fast


def tiny_hf_config():
    """Return the transformers ``Blip2Config`` of the tiny checkpoint."""
    from transformers import Blip2Config, OPTConfig
    from transformers.models.blip_2.configuration_blip_2 import (
        Blip2QFormerConfig,
        Blip2VisionConfig,
    )

    return Blip2Config(
        vision_config=Blip2VisionConfig(**TINY_VISION).to_dict(),
        qformer_config=Blip2QFormerConfig(**TINY_QFORMER).to_dict(),
        text_config=OPTConfig(**TINY_TEXT).to_dict(),
        num_query_tokens=TINY_NUM_QUERY_TOKENS,
        image_token_index=TINY_IMAGE_TOKEN_ID,
    )


def save_tiny_checkpoint(path: str, seed: int = 0) -> str:
    """Save a random-weight tiny BLIP-2 checkpoint with its processor.

    The weights are FP32, as in the real checkpoint. The LayerNorm weights and
    biases and the zero-initialized parameters get random values too, so that
    a wrong mapping of any of them changes the logits.
    """
    from transformers import BlipImageProcessor, Blip2Processor
    from transformers import Blip2ForConditionalGeneration as HFBlip2

    torch.manual_seed(seed)
    config = tiny_hf_config()
    config.architectures = [ARCHITECTURE]
    model = HFBlip2(config).to(torch.float32).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() == 1 and "norm" in name.lower() and name.endswith("weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif param.dim() == 1:
                param.copy_(0.05 * torch.randn_like(param))
            else:
                param.copy_(0.08 * torch.randn_like(param))
    model.save_pretrained(path, safe_serialization=True)

    image_processor = BlipImageProcessor(
        size={"height": TINY_VISION["image_size"], "width": TINY_VISION["image_size"]},
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
    )
    processor = Blip2Processor(
        image_processor=image_processor,
        tokenizer=_tiny_tokenizer(),
        num_query_tokens=TINY_NUM_QUERY_TOKENS,
    )
    processor.save_pretrained(path)
    return path
