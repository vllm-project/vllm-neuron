# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the LLaVA-OneVision tests.

- The pinned checkpoint and its local resolution.
- The tensor names and shapes of the pinned checkpoint, read from the
  safetensors headers (a local snapshot, or the Hub metadata without the
  weights).
- A tiny random checkpoint with the key layout of the pinned checkpoint, and
  its HF ``LlavaOnevisionForConditionalGeneration`` reference, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import json
import os

import torch

MODEL_ID = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
# The HF revision that the tests and the README pin.
REVISION = "0d50680527681998e456c7b78950205bedd8a068"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "LLAVA_ONEVISION_CHECKPOINT_PATH"

ARCHITECTURE = "LlavaOnevisionForConditionalGeneration"
# Checkpoint key prefixes. The language model keys start with
# "language_model."; the other keys are the SigLIP vision tower, the projector
# and the image_newline vector, which this text-input model does not load.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
NON_TEXT_PREFIXES = ("vision_tower.", "multi_modal_projector.", "image_newline")

# The files that the reference and the tests read: the configs, the tokenizer
# and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt"]
# The tokenizer files of the checkpoint.
TOKENIZER_FILES = [
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set it to a local "
            f"snapshot of {MODEL_ID} at revision {REVISION}."
        )
    return path


def checkpoint_file(name: str) -> str:
    """Return the local path of one small checkpoint file, such as config.json."""
    local = local_checkpoint_dir()
    if local is not None:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, tokenizer and weights of REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def read_index_keys() -> list[str]:
    """Return the tensor names of ``model.safetensors.index.json``."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return list(json.load(f)["weight_map"])


def checkpoint_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return ``{tensor name: shape}`` of the pinned checkpoint.

    A local snapshot gives the safetensors headers of its files. Without one,
    the Hub metadata of REVISION gives the same headers, without a download of
    the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        from safetensors import safe_open

        with open(os.path.join(local, "model.safetensors.index.json")) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        shapes = {}
        for name in files:
            with safe_open(os.path.join(local, name), framework="pt") as f:
                for key in f.keys():
                    shapes[key] = tuple(f.get_slice(key).get_shape())
        return shapes
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    return {
        name: tuple(info.shape)
        for file_metadata in metadata.files_metadata.values()
        for name, info in file_metadata.tensors.items()
    }


def tokenizer_dir(directory: str) -> str:
    """Copy the tokenizer files of the pinned checkpoint into ``directory``."""
    import shutil

    os.makedirs(directory, exist_ok=True)
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(directory, name))
    return directory


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The text geometry of the 7B checkpoint at TP 4, with 2 layers: head_dim 128,
# 2 Q heads and 1 KV head per rank (8 and 4 in total), and the per-rank MLP
# width of the 7B model at TP 4 (4736 columns, 2 chunks of 2432 with 128 zero
# pad columns each). The vocabulary is small and the LM head is untied, as in
# the 7B checkpoint. The vision tower is tiny: the model does not load it, but
# the checkpoint holds its tensors, as the real checkpoint does.
TINY_TP = 4
TINY_TEXT_CONFIG = {
    "hidden_size": 1024,
    "intermediate_size": 4 * 4736,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    # The 7B ids (151643, 151645) are outside the tiny vocabulary.
    "bos_token_id": 1022,
    "eos_token_id": 1023,
}
TINY_VISION_CONFIG = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "image_size": 28,
    "patch_size": 14,
    "vision_use_head": False,
}


def tiny_config(**text_overrides):
    """Return an HF ``LlavaOnevisionConfig`` with a tiny decoder and vision tower."""
    from transformers import LlavaOnevisionConfig, Qwen2Config, SiglipVisionConfig

    text = {**TINY_TEXT_CONFIG, **text_overrides}
    vocab = text["vocab_size"]
    config = LlavaOnevisionConfig(
        text_config=Qwen2Config(**text).to_dict(),
        vision_config=SiglipVisionConfig(**TINY_VISION_CONFIG).to_dict(),
        image_grid_pinpoints=[[28, 28]],
        tie_word_embeddings=False,
        image_token_index=vocab - 4,
        video_token_index=vocab - 3,
    )
    config.architectures = [ARCHITECTURE]
    return config


def _checkpoint_key(name: str) -> str:
    """Map an HF state-dict name to the key layout of the pinned checkpoint.

    transformers 5 names the tensors ``model.language_model.*``,
    ``lm_head.weight``, ``model.vision_tower.*``,
    ``model.multi_modal_projector.*`` and ``model.image_newline``. The pinned
    checkpoint uses ``language_model.model.*``, ``language_model.lm_head.*``,
    ``vision_tower.vision_model.*``, ``multi_modal_projector.*`` and
    ``image_newline``, and transformers maps them back when it loads.
    """
    for ours, theirs in (
        ("model.language_model.", f"{HF_TEXT_PREFIX}."),
        ("lm_head.", "language_model.lm_head."),
        ("model.vision_tower.", "vision_tower.vision_model."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
        ("model.image_newline", "image_newline"),
    ):
        if name.startswith(ours):
            return theirs + name[len(ours) :]
    raise KeyError(f"Unexpected HF tensor name {name!r}")


def build_tiny_reference(seed: int = 42, **text_overrides):
    """Return a tiny HF ``LlavaOnevisionForConditionalGeneration`` in FP32.

    The weights are random, with nonzero Q, K and V biases and RMSNorm weights
    away from 1, so a missing bias or a wrong norm shows in the logits. Each
    value is a BF16 value that FP16 holds exactly, so the FP16 checkpoint,
    the BF16 model and the FP32 reference all hold the same weights.
    """
    from transformers import LlavaOnevisionForConditionalGeneration

    config = tiny_config(**text_overrides)
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = LlavaOnevisionForConditionalGeneration(config).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                value = 1.0 + 0.1 * torch.randn_like(p)
            elif name.endswith(".bias"):
                value = 0.1 * torch.randn_like(p)
            else:
                value = 0.02 * torch.randn_like(p)
            # Round to BF16, then flush the values below the FP16 normal range.
            value = value.to(torch.bfloat16).float()
            value = torch.where(value.abs() < 2**-14, torch.zeros_like(value), value)
            p.copy_(value)
    return model


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint in FP16 with the pinned key layout.

    The checkpoint is one ``model.safetensors`` file plus its index file, and
    its ``config.json`` says ``float16``, as the pinned checkpoint does.
    """
    from safetensors.torch import save_file

    model = build_tiny_reference(seed, **text_overrides)
    tensors = {
        _checkpoint_key(name): tensor.to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"), {"format": "pt"})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")},
            f,
        )
    config = copy.deepcopy(model.config)
    config.dtype = torch.float16
    config.save_pretrained(path)
    return path


def load_tiny_reference(path: str, dtype: torch.dtype):
    """Load the HF model of a tiny checkpoint in ``dtype`` with eager attention."""
    from transformers import LlavaOnevisionForConditionalGeneration

    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    return model.to(dtype).eval()


# ============================================================================
# Attention metadata
# ============================================================================


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
    cached_seq_len: int | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
        cached_seq_len: Tokens already in the cache (segmented prefill).
        kv_segment_size: KV segment size of a segmented prefill, else None.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    if kv_segment_size:
        entry["cached_seq_len"] = torch.tensor([[cached_seq_len]], dtype=torch.int32)
        entry["kv_segment_size"] = kv_segment_size
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
