# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint access and independent references for the Phi-3-Vision tests.

The references do not import the code in ``src/``. They use these sources:

- Text decoder: the ``Phi3ForCausalLM`` built into ``transformers``. The
  helper builds its ``Phi3Config`` from the raw ``config.json`` of the
  checkpoint, because the checkpoint's remote ``modeling_phi3_v.py`` targets
  an older ``transformers``. The text decoder of Phi-3-Vision is the Phi-3
  architecture with LongRoPE ("su").
- Image encoder: ``Phi3ImageEmbedding`` of the checkpoint's own
  ``image_embedding_phi3_v.py`` (CLIP, HD transform and projector). The helper
  checks the SHA-256 of the file before it imports it.
- Prompt ids and pixels: the checkpoint's remote ``Phi3VProcessor``.

Set ``PHI3V_CHECKPOINT_DIR`` to a local snapshot of
microsoft/Phi-3-vision-128k-instruct at ``REVISION``. Without it, the helpers
download the pinned revision from the HuggingFace Hub: only the config, code
and tokenizer files for the unit tests, and the weights too for the
integration test.

The tiny-checkpoint helpers at the end build a random checkpoint with the key
layout of the real one, for the CPU unit tests.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import torch

MODEL_ID = "microsoft/Phi-3-vision-128k-instruct"
#: The HF revision that the tests and the README pin.
REVISION = "ed2772fabe9dc9acd0caad54b62761d92520cc44"
#: Environment variable with a local snapshot of ``REVISION``.
CHECKPOINT_ENV = "PHI3V_CHECKPOINT_DIR"
#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Phi3VForCausalLM"

REFERENCE_IMAGE_FILE = "image_embedding_phi3_v.py"
REFERENCE_IMAGE_SHA256 = (
    "a4a3ab2c86448b34e1402b7dac3ea17d074a7c5f86ad46c0047f2db6267808b2"
)

#: vLLM replaces each image placeholder with this token id. The HF processor
#: marks image tokens with negative ids instead.
IMAGE_TOKEN_ID = 32044
VOCAB_SIZE = 32064
HF_TEXT_PREFIX = "model"
HF_VISION_PREFIX = "model.vision_embed_tokens"
#: The CLIP tower inside the image embedding, as the checkpoint stores it.
_CLIP_NESTED = "img_processor.vision_model."
_CLIP_FLAT = "img_processor."

#: The config, code, processor and tokenizer files (no weights).
SMALL_FILE_PATTERNS = ["*.json", "*.py"]
CHECKPOINT_PATTERNS = ["*.json", "*.py", "*.safetensors"]


# =============================================================================
# Checkpoint access
# =============================================================================


def local_checkpoint_dir() -> str | None:
    """Return ``PHI3V_CHECKPOINT_DIR`` when it names a directory, else None."""
    path = os.environ.get(CHECKPOINT_ENV)
    if path and os.path.isdir(path):
        return path
    return None


def _snapshot(patterns: list[str]) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=patterns)


def resolve_config_dir() -> str:
    """Return a directory with the config, code and tokenizer files."""
    return local_checkpoint_dir() or _snapshot(SMALL_FILE_PATTERNS)


def resolve_checkpoint_dir() -> str:
    """Return a directory with the full checkpoint, weights included."""
    return local_checkpoint_dir() or _snapshot(CHECKPOINT_PATTERNS)


def read_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Return the tensor name -> safetensors file map of a checkpoint."""
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open

    with safe_open(
        os.path.join(checkpoint_dir, "model.safetensors"), framework="pt"
    ) as f:
        return {name: "model.safetensors" for name in f.keys()}


def read_tensors(
    checkpoint_dir: str, names: list[str], dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Read the named tensors from the safetensors files, cast to ``dtype``."""
    from safetensors import safe_open

    weight_map = read_weight_map(checkpoint_dir)
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    tensors = {}
    for shard, shard_names in by_file.items():
        with safe_open(os.path.join(checkpoint_dir, shard), framework="pt") as f:
            for name in shard_names:
                tensor = f.get_tensor(name)
                tensors[name] = tensor if dtype is None else tensor.to(dtype)
    return tensors


def _read_prefixed(
    checkpoint_dir: str, prefix: str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    names = [k for k in read_weight_map(checkpoint_dir) if k.startswith(prefix + ".")]
    tensors = read_tensors(checkpoint_dir, names, dtype)
    return {k[len(prefix) + 1 :]: v for k, v in tensors.items()}


# =============================================================================
# Text reference (transformers Phi3ForCausalLM)
# =============================================================================


def build_hf_text_config(raw: dict, dtype: torch.dtype = torch.bfloat16):
    """Build a transformers ``Phi3Config`` from a raw phi3_v ``config.json`` dict.

    The checkpoint's sliding window (131072) is larger than every test
    sequence, so the window has no effect. The reference disables it.
    """
    from transformers import Phi3Config

    scaling = raw["rope_scaling"]
    config = Phi3Config(
        vocab_size=raw["vocab_size"],
        hidden_size=raw["hidden_size"],
        intermediate_size=raw["intermediate_size"],
        num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw["num_key_value_heads"],
        hidden_act=raw["hidden_act"],
        max_position_embeddings=raw["max_position_embeddings"],
        original_max_position_embeddings=raw["original_max_position_embeddings"],
        rms_norm_eps=raw["rms_norm_eps"],
        rope_scaling={
            "rope_type": "longrope",
            "rope_theta": raw.get("rope_theta", 10000.0),
            "short_factor": list(scaling["short_factor"]),
            "long_factor": list(scaling["long_factor"]),
            "original_max_position_embeddings": raw["original_max_position_embeddings"],
        },
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
        bos_token_id=raw["bos_token_id"],
        eos_token_id=raw["eos_token_id"],
        attention_dropout=0.0,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        sliding_window=None,
    )
    config.torch_dtype = dtype
    config._attn_implementation = "eager"
    return config


def load_hf_text_model(checkpoint_dir: str, dtype: torch.dtype):
    """Build ``Phi3ForCausalLM`` and load every text weight with ``strict=True``."""
    from transformers import Phi3ForCausalLM
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    config = build_hf_text_config(read_config(checkpoint_dir), dtype)
    with torch.device("meta"):
        model = Phi3ForCausalLM(config)
    names = [
        k
        for k in read_weight_map(checkpoint_dir)
        if not k.startswith(HF_VISION_PREFIX + ".")
    ]
    state = read_tensors(checkpoint_dir, names, dtype)
    model.load_state_dict(state, strict=True, assign=True)
    # The rotary buffers are not in the checkpoint. Build them on the CPU.
    model.model.rotary_emb = Phi3RotaryEmbedding(config=config)
    return model.eval()


# =============================================================================
# Image reference (the checkpoint's image_embedding_phi3_v.py)
# =============================================================================


def load_reference_image_module(checkpoint_dir: str):
    """Import the checkpoint's ``image_embedding_phi3_v.py`` after a SHA-256 check."""
    path = os.path.join(checkpoint_dir, REFERENCE_IMAGE_FILE)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != REFERENCE_IMAGE_SHA256:
        raise AssertionError(
            f"{REFERENCE_IMAGE_FILE} has SHA-256 {digest}. The tests need "
            f"{REFERENCE_IMAGE_SHA256}, the file at revision {REVISION}."
        )
    name = "contrib_phi3_v_reference_image_embedding"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _to_reference_clip_keys(state: dict, reference_keys: set[str]) -> dict:
    """Rename the nested checkpoint CLIP keys when the reference module is flat.

    The checkpoint stores ``img_processor.vision_model.<name>``. Some
    ``transformers`` versions give ``CLIPVisionModel`` the flat layout
    ``img_processor.<name>``. A key is renamed only when the reference has the
    flat key and not the nested one.
    """
    out = {}
    for key, value in state.items():
        if key.startswith(_CLIP_NESTED) and key not in reference_keys:
            flat = _CLIP_FLAT + key[len(_CLIP_NESTED) :]
            if flat in reference_keys:
                key = flat
        out[key] = value
    return out


def to_checkpoint_clip_keys(state: dict) -> dict:
    """Rename flat reference CLIP keys to the nested checkpoint layout."""
    out = {}
    for key, value in state.items():
        if key.startswith(_CLIP_FLAT) and not key.startswith(_CLIP_NESTED):
            key = _CLIP_NESTED + key[len(_CLIP_FLAT) :]
        out[key] = value
    return out


def new_reference_image_embedding(
    checkpoint_dir: str, wte, clip_layers: int | None = None
):
    """Build the reference ``Phi3ImageEmbedding`` with fresh weights.

    The config selects eager CLIP attention: the FA2 attention of the file
    needs ``flash_attn``, and the math is the same.

    Args:
        checkpoint_dir: A directory with ``config.json`` and the reference file.
        wte: The token embedding, or None.
        clip_layers: Build CLIP with this many layers instead of 24, for the
            tiny CPU tests. The geometry of each layer stays ViT-L/14-336.
    """
    module = load_reference_image_module(checkpoint_dir)
    raw = read_config(checkpoint_dir)
    config = SimpleNamespace(
        hidden_size=raw["hidden_size"],
        embd_pdrop=0.0,
        img_processor=raw["img_processor"],
        _attn_implementation="eager",
        vocab_size=raw["vocab_size"],
    )
    embd = dict(raw["embd_layer"])
    embd.pop("embedding_cls", None)
    original = module.CLIP_VIT_LARGE_PATCH14_336_CONFIG
    if clip_layers is not None:
        clip_config = copy.deepcopy(original)
        clip_config.num_hidden_layers = clip_layers
        module.CLIP_VIT_LARGE_PATCH14_336_CONFIG = clip_config
    try:
        return module.Phi3ImageEmbedding(config, wte=wte, **embd)
    finally:
        module.CLIP_VIT_LARGE_PATCH14_336_CONFIG = original


def build_reference_image_embedding(
    checkpoint_dir: str, wte, dtype: torch.dtype, clip_layers: int | None = None
):
    """Build the reference ``Phi3ImageEmbedding`` with the checkpoint weights."""
    reference = new_reference_image_embedding(checkpoint_dir, wte, clip_layers)
    state = _read_prefixed(checkpoint_dir, HF_VISION_PREFIX, dtype)
    state = _to_reference_clip_keys(state, set(reference.state_dict()))
    missing, unexpected = reference.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("wte.") for k in missing):
        raise AssertionError(
            f"The reference image embedding did not load. Missing: {missing}. "
            f"Unexpected: {unexpected}."
        )
    return reference.to(dtype).eval()


# =============================================================================
# Prompts and images
# =============================================================================


def chat_text(question: str, num_images: int = 1) -> str:
    """Return the Phi-3-Vision chat prompt of the checkpoint's chat template."""
    tags = "".join(f"<|image_{i + 1}|>\n" for i in range(num_images))
    return f"<|user|>\n{tags}{question}<|end|>\n<|assistant|>\n"


def load_processor(config_dir: str, num_crops: int | None = None):
    """Load the checkpoint's remote ``Phi3VProcessor``."""
    from transformers import AutoProcessor

    kwargs = {} if num_crops is None else {"num_crops": num_crops}
    return AutoProcessor.from_pretrained(config_dir, trust_remote_code=True, **kwargs)


def encode_image_prompt(processor, question: str, image) -> dict:
    """Return the HF processor output and the ids before the image expansion.

    Returns:
        A dict with ``input_ids`` (``[1, L]`` HF ids, negative at the image
        tokens), ``pixel_values``, ``image_sizes`` and ``prompt_token_ids``
        (the tokenizer ids of the chat text, with the ``<|image_1|>`` text that
        vLLM expands).
    """
    text = chat_text(question, 1)
    inputs = processor(text, images=[image], return_tensors="pt")
    return {
        "input_ids": inputs["input_ids"],
        "pixel_values": inputs["pixel_values"],
        "image_sizes": inputs["image_sizes"],
        "prompt_token_ids": list(processor.tokenizer(text).input_ids),
    }


def to_vllm_ids(ids: list[int]) -> list[int]:
    """Map the negative HF image ids to the vLLM image token id."""
    return [IMAGE_TOKEN_ID if i < 0 else int(i) for i in ids]


#: The test image: a 640 x 480 scene drawn in code. The checkpoint's processor
#: (num_crops 16) resizes it to 1344 x 1008, a 3 x 4 grid of 336-pixel crops.
TEST_IMAGE_SIZE = (640, 480)


def make_test_image():
    """Draw the test image: a red square, a green circle and a blue triangle."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", TEST_IMAGE_SIZE, (235, 240, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 120, 220, 280], fill=(220, 30, 30))
    draw.ellipse([260, 110, 420, 270], fill=(30, 160, 60))
    draw.polygon([(460, 280), (620, 280), (540, 120)], fill=(40, 70, 210))
    draw.rectangle([0, 380, 640, 480], fill=(120, 90, 60))
    return image


def image_digest(image) -> str:
    """Return the SHA-256 of the image size and RGB pixels."""
    rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.size}".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


# =============================================================================
# Reference logits
# =============================================================================


def reference_embeds(text_model, image_embedding, input_ids, pixel_values, sizes):
    """Return the prompt embeddings: token embeddings with the image rows merged."""
    with torch.inference_mode():
        if pixel_values is None:
            return text_model.model.embed_tokens(input_ids)
        dtype = text_model.dtype
        return image_embedding(input_ids.clone(), pixel_values.to(dtype), sizes)


def reference_logits(text_model, embeds, output_length: int, teacher=None):
    """Greedy or teacher-forced decode with a KV cache. Returns ``[N, 1, V]`` FP32."""
    from transformers import DynamicCache

    steps = []
    with torch.inference_mode():
        out = text_model(
            inputs_embeds=embeds, past_key_values=DynamicCache(), use_cache=True
        )
        for step in range(output_length):
            last = out.logits[:, -1, :].float()
            steps.append(last)
            if step == output_length - 1:
                break
            if teacher is not None:
                token = teacher[step].view(1, 1)
            else:
                token = last.argmax(-1, keepdim=True)
            out = text_model(
                inputs_embeds=text_model.model.embed_tokens(token),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    return torch.stack(steps, dim=0)


def three_way_goldens(
    checkpoint_dir: str, target_dtype: torch.dtype, output_length: int, inputs
) -> dict:
    """Compute the FP32 greedy logits and the teacher-forced target-dtype logits.

    Args:
        inputs: One dict per prompt with ``input_ids`` ``[1, L]`` (HF ids) and,
            for an image prompt, ``pixel_values`` and ``image_sizes``.

    Returns:
        ``{"input_ids", "fp32_logits", "dtype_logits"}`` in the format of
        ``multi_prompt_logit_validation``. The ids use the vLLM image token id.
    """
    results = {"input_ids": [], "fp32_logits": [], "dtype_logits": []}
    teachers = []
    for dtype in (torch.float32, target_dtype):
        text_model = load_hf_text_model(checkpoint_dir, dtype)
        image_embedding = None
        if any(item.get("pixel_values") is not None for item in inputs):
            image_embedding = build_reference_image_embedding(
                checkpoint_dir, text_model.model.embed_tokens, dtype
            )
        for index, item in enumerate(inputs):
            embeds = reference_embeds(
                text_model,
                image_embedding,
                item["input_ids"],
                item.get("pixel_values"),
                item.get("image_sizes"),
            )
            if dtype == torch.float32:
                logits = reference_logits(text_model, embeds, output_length)
                teachers.append(logits.argmax(dim=-1).view(-1))
                results["fp32_logits"].append(logits)
                results["input_ids"].append(
                    [to_vllm_ids(item["input_ids"][0].tolist())]
                )
            else:
                logits = reference_logits(
                    text_model, embeds, output_length, teachers[index]
                )
                results["dtype_logits"].append(logits)
        del image_embedding, text_model
        gc.collect()
    return results


# =============================================================================
# Tiny checkpoint for the CPU unit tests
# =============================================================================

#: The text decoder of the tiny checkpoint: 2 layers with the head dimension
#: of the real model (96), 4 Q heads and 4 KV heads. At TP 2 each rank holds
#: 2 Q heads and 2 KV heads, the per-rank head split of the real model at
#: TP 16. The vocabulary, RoPE and image settings are the real ones.
TINY_TEXT_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 384,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
}
#: CLIP layers of the tiny checkpoint. The model runs the first 2
#: (``layer_idx = -2``). Each layer has the ViT-L/14-336 geometry.
TINY_CLIP_LAYERS = 3


def tiny_config_json(config_dir: str) -> dict:
    """Return the real ``config.json`` with the tiny text decoder."""
    raw = read_config(config_dir)
    raw.update(TINY_TEXT_CONFIG)
    raw.pop("_attn_implementation", None)
    return raw


def save_tiny_checkpoint(path: str, config_dir: str, seed: int = 42) -> str:
    """Write a random tiny checkpoint with the key layout of the real one.

    The text tensors are random. The image tensors come from a fresh reference
    ``Phi3ImageEmbedding`` with ``TINY_CLIP_LAYERS`` CLIP layers, and the
    separators get random values (their default is zero). The function copies
    the code and processor files of ``config_dir``.

    Returns:
        ``path``.
    """
    import shutil

    from safetensors.torch import save_file

    raw = tiny_config_json(config_dir)
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape, std=0.02):
        return torch.randn(*shape, generator=generator) * std

    hidden = raw["hidden_size"]
    heads, kv_heads = raw["num_attention_heads"], raw["num_key_value_heads"]
    head_dim = hidden // heads
    inter = raw["intermediate_size"]
    vocab = raw["vocab_size"]
    p = HF_TEXT_PREFIX
    tensors = {
        f"{p}.embed_tokens.weight": randn(vocab, hidden),
        f"{p}.norm.weight": 1.0 + randn(hidden, std=0.1),
        "lm_head.weight": randn(vocab, hidden),
    }
    for i in range(raw["num_hidden_layers"]):
        layer = f"{p}.layers.{i}"
        tensors.update(
            {
                f"{layer}.self_attn.qkv_proj.weight": randn(
                    (heads + 2 * kv_heads) * head_dim, hidden
                ),
                f"{layer}.self_attn.o_proj.weight": randn(hidden, heads * head_dim),
                f"{layer}.mlp.gate_up_proj.weight": randn(2 * inter, hidden),
                f"{layer}.mlp.down_proj.weight": randn(hidden, inter),
                f"{layer}.input_layernorm.weight": 1.0 + randn(hidden, std=0.1),
                f"{layer}.post_attention_layernorm.weight": 1.0
                + randn(hidden, std=0.1),
            }
        )

    torch.manual_seed(seed)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(raw, f, indent=2)
    for name in os.listdir(config_dir):
        if name.endswith(".py") or (
            name.endswith(".json")
            and name not in ("config.json", "model.safetensors.index.json")
        ):
            shutil.copy(os.path.join(config_dir, name), os.path.join(path, name))
    reference = new_reference_image_embedding(path, None, TINY_CLIP_LAYERS)
    with torch.no_grad():
        reference.glb_GN.normal_(0.0, 0.5, generator=generator)
        reference.sub_GN.normal_(0.0, 0.5, generator=generator)
    vision = to_checkpoint_clip_keys(reference.state_dict())
    tensors.update(
        {
            f"{HF_VISION_PREFIX}.{k}": v
            for k, v in vision.items()
            if not k.startswith("wte.")
        }
    )
    tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()}
    save_file(tensors, os.path.join(path, "model.safetensors"))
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
