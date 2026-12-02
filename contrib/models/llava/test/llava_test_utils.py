# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the LLaVA-1.5 tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: ``transformers`` ``LlavaForConditionalGeneration``
  and ``LlavaProcessor``. This module does not use the model code in ``src/``.
- The test image: a picture drawn in code, so that the folder needs no binary
  asset.
- A tiny random checkpoint for the CPU tests, in the key layout of the pinned
  checkpoint or in the layout that ``save_pretrained`` of transformers 5 writes.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
# The HF revision that the tests and the README pin.
HF_REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
# A local snapshot of HF_REVISION. When it is unset, the helpers download the
# files of HF_REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "LLAVA_CHECKPOINT_PATH"

ARCHITECTURE = "LlavaForConditionalGeneration"
IMAGE_TOKEN_ID = 32000
NUM_IMAGE_TOKENS = 576

# The tokenizer, processor and chat template files, which the tiny checkpoint
# reuses, and the index of the weight shards.
PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)
INDEX_FILE = "model.safetensors.index.json"

#: The ``config.json`` of the checkpoint at HF_REVISION.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "ignore_index": -100,
    "image_token_index": IMAGE_TOKEN_ID,
    "model_type": "llava",
    "pad_token_id": 32001,
    "projector_hidden_act": "gelu",
    "text_config": {
        "_name_or_path": "lmsys/vicuna-7b-v1.5",
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": 4096,
        "model_type": "llama",
        "rms_norm_eps": 1e-05,
        "torch_dtype": "float16",
        "vocab_size": 32064,
    },
    "tie_word_embeddings": False,
    "torch_dtype": "float16",
    "transformers_version": "4.36.0.dev0",
    "vision_config": {
        "hidden_size": 1024,
        "image_size": 336,
        "intermediate_size": 4096,
        "model_type": "clip_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "projection_dim": 768,
        "vocab_size": 32000,
    },
    "vision_feature_layer": -2,
    "vision_feature_select_strategy": "default",
    "vocab_size": 32064,
}


# ============================================================================
# Checkpoint access
# ============================================================================


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, INDEX_FILE)):
        raise RuntimeError(
            f"{CHECKPOINT_ENV}={path} has no {INDEX_FILE}. Point it to a "
            f"snapshot of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def resolve_checkpoint() -> str:
    """Return a local directory with the configs, tokenizer and weights of HF_REVISION.

    Without ``LLAVA_CHECKPOINT_PATH``, this downloads HF_REVISION (about
    14 GB) from the HuggingFace Hub.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "tokenizer.model"],
    )


def resolve_processor_dir() -> str:
    """Return a local directory with the config, tokenizer, processor and index files.

    Without ``LLAVA_CHECKPOINT_PATH``, this downloads these small files of
    HF_REVISION, and no weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["config.json", INDEX_FILE, *PROCESSOR_FILES],
    )


def read_json(directory: str, name: str) -> dict:
    """Return a JSON file of a checkpoint directory as a dict."""
    with open(os.path.join(directory, name)) as f:
        return json.load(f)


# ============================================================================
# HF reference
# ============================================================================


def load_hf_model(
    checkpoint_dir: str, dtype: torch.dtype, attn_implementation: str = "sdpa"
):
    """Load the HF LLaVA model of a checkpoint directory on CPU, in eval mode.

    ``attn_implementation="eager"`` computes the softmax in FP32 and rounds the
    attention weights to ``dtype`` before the product with the values, as the
    torch paths of the plugin's attention functions do.
    """
    from transformers import LlavaForConditionalGeneration

    model = LlavaForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation=attn_implementation
    )
    return model.eval()


def load_processor(checkpoint_dir: str):
    """Return the HF ``LlavaProcessor`` of a checkpoint directory."""
    from transformers import LlavaProcessor

    return LlavaProcessor.from_pretrained(checkpoint_dir)


def chat_text(processor, question: str, with_image: bool) -> str:
    """Return the chat-template text of one user turn, with or without an image."""
    content = [{"type": "image"}] if with_image else []
    content.append({"type": "text", "text": question})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode_image_prompt(processor, question: str, image) -> dict:
    """Run the HF processor on one chat turn with one image.

    Returns:
        A dict with ``ids`` (the prompt ids with the 576 image tokens) and
        ``pixel_values`` (``[1, 3, 336, 336]``, float32).
    """
    out = processor(
        text=[chat_text(processor, question, True)],
        images=[image],
        return_tensors="pt",
    )
    return {
        "ids": out["input_ids"][0].tolist(),
        "pixel_values": out["pixel_values"].to(torch.float32),
    }


def collapse_image_runs(ids: list[int]) -> list[int]:
    """Collapse each run of image tokens to one image token.

    The HF processor expands one ``<image>`` into 576 image tokens. vLLM expands
    the placeholder again, so a prompt for vLLM holds one image token.

    Example:
        >>> collapse_image_runs([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2])
        [1, 32000, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == IMAGE_TOKEN_ID and out and out[-1] == IMAGE_TOKEN_ID:
            continue
        out.append(t)
    return out


def hf_image_features(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Return the projected image features of the HF model, ``[N, 576, text_hidden]``.

    The features are the output of vision layer -2 without the class token,
    after the multimodal projector, as HF LLaVA computes them.
    """
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        out = model.model.vision_tower(
            pixel_values.to(dtype), output_hidden_states=True
        )
        selected = out.hidden_states[model.config.vision_feature_layer][:, 1:]
        return model.model.multi_modal_projector(selected)


def hf_logits(
    model,
    ids: list[int],
    output_length: int,
    pixel_values: torch.Tensor | None = None,
    teacher: list[int] | None = None,
) -> torch.Tensor:
    """Run a prompt through the HF model with its KV cache.

    The model generates ``output_length`` tokens greedily, or follows
    ``teacher`` (teacher forcing). The pixel values go to the prefill step.

    Returns:
        ``[output_length, vocab]`` float32 logits: row ``i`` selects generated
        token ``i``.
    """
    dtype = next(model.parameters()).dtype
    kwargs = {}
    if pixel_values is not None:
        kwargs = {"pixel_values": pixel_values.to(dtype)}
    input_ids = torch.tensor([ids], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    logits = []
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=mask,
            use_cache=True,
            return_dict=True,
            **kwargs,
        )
        for step in range(output_length):
            step_logits = out.logits[0, -1, :].float()
            logits.append(step_logits)
            if step == output_length - 1:
                break
            if teacher is not None:
                token = torch.tensor([[teacher[step]]], dtype=torch.long)
            else:
                token = step_logits.argmax().view(1, 1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = model(
                input_ids=token,
                attention_mask=mask,
                past_key_values=out.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    return torch.stack(logits, dim=0)


def patchify(pixel_values: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split ``[N, C, H, W]`` pixels into ``[N, num_patches, C * P * P]`` rows.

    The rows use ``(C, P, P)`` order, the order of the patch Conv2d weight.
    """
    n, c, h, w = pixel_values.shape
    gh, gw, p = h // patch_size, w // patch_size, patch_size
    return (
        pixel_values.reshape(n, c, gh, p, gw, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n, gh * gw, c * p * p)
    )


# ============================================================================
# Test image
# ============================================================================


def make_image(width: int = 640, height: int = 480):
    """Draw the test picture: a red barn, a green tree and the sun over a field.

    The picture is not square, so the processor's resize and center crop run.
    It uses no font, so it does not depend on the fonts of the host.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    horizon = int(height * 0.6)
    for y in range(height):
        if y < horizon:
            t = y / horizon
            color = (int(80 + 90 * t), int(140 + 70 * t), 240)
        else:
            t = (y - horizon) / max(height - horizon, 1)
            color = (int(80 - 30 * t), int(170 - 60 * t), int(50 - 20 * t))
        draw.line([(0, y), (width, y)], fill=color)
    s = width / 640
    draw.ellipse([500 * s, 40 * s, 590 * s, 130 * s], fill=(255, 210, 0))
    draw.rectangle([120 * s, 190 * s, 320 * s, 330 * s], fill=(190, 30, 30))
    draw.polygon(
        [(100 * s, 195 * s), (220 * s, 110 * s), (340 * s, 195 * s)],
        fill=(90, 50, 30),
    )
    draw.rectangle([195 * s, 250 * s, 245 * s, 330 * s], fill=(240, 240, 240))
    draw.rectangle([420 * s, 220 * s, 445 * s, 320 * s], fill=(100, 70, 40))
    draw.ellipse([375 * s, 140 * s, 490 * s, 250 * s], fill=(20, 120, 40))
    return image


# ============================================================================
# Tiny random checkpoint (CPU tests)
# ============================================================================

#: The text config of the tiny checkpoint: 2 Llama layers with 4 Q heads and
#: 4 KV heads (MHA, as in the 7B model) of head_dim 64, and the real vocabulary.
TINY_TEXT_CONFIG = {
    "model_type": "llama",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "vocab_size": 32064,
    "tie_word_embeddings": False,
}
#: The vision config of the tiny checkpoint: 3 CLIP layers (the feature layer
#: -2 reads 2 of them), 4 heads of head_dim 32, and the 336 x 336 image of
#: 14 x 14 patches of the 7B model, so 576 image tokens.
TINY_VISION_CONFIG = {
    "model_type": "clip_vision_model",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_hidden_layers": 3,
    "image_size": 336,
    "patch_size": 14,
    "projection_dim": 64,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-05,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` of the tiny checkpoint."""
    config = {
        key: value
        for key, value in PINNED_CONFIG.items()
        if key not in ("text_config", "vision_config", "transformers_version")
    }
    config["text_config"] = dict(TINY_TEXT_CONFIG)
    config["vision_config"] = dict(TINY_VISION_CONFIG)
    return config


def hf_config(config: dict):
    """Return the HF ``LlavaConfig`` of a ``config.json`` dict."""
    from transformers import LlavaConfig

    raw = {k: v for k, v in config.items() if k != "architectures"}
    return LlavaConfig(**raw)


#: The HF state-dict prefixes of transformers 5 and the prefixes of the pinned
#: checkpoint.
_HF_TO_PINNED = (
    ("model.language_model.", "language_model.model."),
    ("model.vision_tower.", "vision_tower.vision_model."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
    ("lm_head.", "language_model.lm_head."),
)


def pinned_key(name: str) -> str:
    """Map an HF state-dict key to the key name of the pinned checkpoint.

    Example:
        >>> pinned_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
        >>> pinned_key("model.vision_tower.post_layernorm.bias")
        'vision_tower.vision_model.post_layernorm.bias'
    """
    for new, old in _HF_TO_PINNED:
        if name.startswith(new):
            return old + name[len(new) :]
    return name


def _random_state(model, seed: int) -> dict[str, torch.Tensor]:
    """Draw random float16 weights for every tensor of the HF state dict.

    A matrix gets the scale ``1 / sqrt(fan_in)``, so the activations keep
    their size through the layers. A norm weight gets a value near 1 and every
    other vector a small random value, so that every norm and bias changes
    its input.
    """
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for name, tensor in model.state_dict().items():
        noise = torch.randn(tensor.shape, generator=gen, dtype=torch.float32)
        if tensor.dim() >= 2:
            value = noise / tensor[0].numel() ** 0.5
        elif ("norm" in name or "layrnorm" in name) and name.endswith("weight"):
            value = 1.0 + 0.1 * noise
        else:
            value = 0.1 * noise
        state[name] = value.to(torch.float16).contiguous()
    return state


def save_tiny_checkpoint(path: str, layout: str = "pinned", seed: int = 42) -> str:
    """Save a tiny random LLaVA checkpoint (float16) with the processor files.

    Args:
        path: The output directory.
        layout: ``"pinned"`` writes the key names of the pinned checkpoint in
            one ``model.safetensors`` file. ``"save_pretrained"`` writes the
            checkpoint with ``save_pretrained`` of the installed transformers.
        seed: The seed of the random weights.

    Returns:
        ``path``.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import LlavaForConditionalGeneration

    config = tiny_config_json()
    model = LlavaForConditionalGeneration(hf_config(config)).eval()
    state = _random_state(model, seed)
    os.makedirs(path, exist_ok=True)
    if layout == "pinned":
        save_file(
            {pinned_key(k): v for k, v in state.items()},
            os.path.join(path, "model.safetensors"),
            metadata={"format": "pt"},
        )
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
    elif layout == "save_pretrained":
        model.load_state_dict({k: v.float() for k, v in state.items()})
        model.to(torch.float16).save_pretrained(path)
    else:
        raise ValueError(f"Unknown layout {layout!r}.")
    processor_dir = resolve_processor_dir()
    for name in PROCESSOR_FILES:
        shutil.copy(os.path.join(processor_dir, name), os.path.join(path, name))
    return path


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
