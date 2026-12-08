# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Qwen2-Audio tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference: ``transformers``
  ``Qwen2AudioForConditionalGeneration`` and ``Qwen2AudioProcessor``.
- The test clip: a short melody made in code, so that the folder needs no
  binary asset, and the chat prompt that asks about it.
- A tiny random checkpoint with the Qwen2-Audio key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"
# The HF revision that the tests and the README pin.
REVISION = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "QWEN2_AUDIO_CHECKPOINT_DIR"

ARCHITECTURE = "Qwen2AudioForConditionalGeneration"
HF_TEXT_PREFIX = "language_model.model"
HF_AUDIO_PREFIX = "audio_tower"
HF_PROJECTOR_PREFIX = "multi_modal_projector"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"

# The files that the reference and the tests read: the configs, the tokenizer
# and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt"]
# The tokenizer and processor files, which the tiny checkpoint reuses.
PROCESSOR_FILES = (
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

# The audio placeholder of the checkpoint's tokenizer.
AUDIO_TOKEN = "<|AUDIO|>"
AUDIO_TOKEN_ID = 151646
SAMPLING_RATE = 16000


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


def read_weight_map() -> dict[str, str]:
    """Return the tensor-to-file map of the pinned checkpoint's safetensors index."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors of a single-file checkpoint on CPU."""
    from safetensors import safe_open

    out = {}
    path = os.path.join(checkpoint_dir, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        for name in names:
            out[name] = f.get_tensor(name).to(dtype)
    return out


# ============================================================================
# HF reference
# ============================================================================


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF Qwen2-Audio model of a checkpoint on CPU, in eval mode."""
    from transformers import Qwen2AudioForConditionalGeneration

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.eval()


def load_processor(checkpoint_dir: str):
    """Return the HF ``Qwen2AudioProcessor`` of a checkpoint directory."""
    from transformers import Qwen2AudioProcessor

    return Qwen2AudioProcessor.from_pretrained(checkpoint_dir)


def audio_prompt(processor, audio: np.ndarray, instruction: str) -> dict:
    """Return the HF inputs of one chat turn with one clip and an instruction.

    The processor's chat template puts ``Audio 1: <|audio_bos|><|AUDIO|>
    <|audio_eos|>`` before the instruction, and the processor expands the
    ``<|AUDIO|>`` token to one token for each audio embedding.

    Returns:
        ``{"ids": list[int], "input_features": [1, 128, 3000] float32,
        "feature_attention_mask": [1, 3000]}``.
    """
    messages = [
        {
            "role": "user",
            "content": [{"type": "audio"}, {"type": "text", "text": instruction}],
        }
    ]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    out = processor(
        text=[text], audio=[audio], sampling_rate=SAMPLING_RATE, return_tensors="pt"
    )
    return {
        "ids": out["input_ids"][0].tolist(),
        "input_features": out["input_features"].to(torch.float32),
        "feature_attention_mask": out["feature_attention_mask"],
    }


def collapse_audio_runs(ids: list[int]) -> list[int]:
    """Collapse each run of ``<|AUDIO|>`` tokens to one ``<|AUDIO|>`` token.

    vLLM expands one ``<|AUDIO|>`` token to the placeholder run of the clip.

    Example:
        >>> collapse_audio_runs([1, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 2])
        [1, 151646, 2]
    """
    out: list[int] = []
    for t in ids:
        if t == AUDIO_TOKEN_ID and out and out[-1] == AUDIO_TOKEN_ID:
            continue
        out.append(t)
    return out


# ============================================================================
# Test clip
# ============================================================================

# Four notes of 1 second each (C4, E4, G4, C5), each with two overtones and a
# short attack and release, at 16 kHz. 4 seconds give 400 mel frames, 200
# encoder tokens and 100 audio embeddings, in one 30-second window.
CLIP_NOTES_HZ = (261.63, 329.63, 392.00, 523.25)
CLIP_NOTE_SECONDS = 1.0
CLIP_SECONDS = len(CLIP_NOTES_HZ) * CLIP_NOTE_SECONDS
CLIP_AUDIO_TOKENS = 100


def make_audio_clip(sampling_rate: int = SAMPLING_RATE) -> np.ndarray:
    """Return the test clip as a float32 waveform in [-1, 1].

    Example:
        >>> make_audio_clip().shape
        (64000,)
    """
    n = int(CLIP_NOTE_SECONDS * sampling_rate)
    t = np.arange(n, dtype=np.float64) / sampling_rate
    envelope = np.minimum(1.0, np.minimum(t, CLIP_NOTE_SECONDS - t) / 0.05)
    notes = []
    for freq in CLIP_NOTES_HZ:
        tone = sum(
            weight * np.sin(2 * np.pi * k * freq * t)
            for k, weight in ((1, 1.0), (2, 0.4), (3, 0.2))
        )
        notes.append(0.25 * envelope * tone)
    return np.concatenate(notes).astype(np.float32)


def audio_digest(audio: np.ndarray) -> str:
    """Return the SHA-256 of a float32 waveform, for the golden cache key."""
    return hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float32)).hexdigest()


# ============================================================================
# Tiny checkpoint
# ============================================================================

# The tiny checkpoint keeps the head geometry and the intermediate sizes of the
# real one (text: 32 Q heads, 32 KV heads, head_dim 128, intermediate 11008;
# audio: 20 heads of head_dim 64, d_model 1280, ffn 5120, the 1500 positions
# of one clip), with a text hidden size of 256 and 2 layers on each side. At
# TP 4 and encoder TP 4 a rank then has 8 Q heads, 8 KV heads, a 2752-column
# MLP shard (padded to 2816) and 5 audio heads, as on the device. The
# vocabulary is the real one, so the checkpoint works with the real tokenizer
# and processor.
TINY_TEXT_CONFIG = {
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 11008,
    "max_position_embeddings": 8192,
    "model_type": "qwen2",
    "num_attention_heads": 32,
    "num_hidden_layers": 2,
    "num_key_value_heads": 32,
    "head_dim": 128,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "vocab_size": 156032,
    "torch_dtype": "bfloat16",
}
TINY_AUDIO_CONFIG = {
    "activation_function": "gelu",
    "d_model": 1280,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "encoder_layers": 2,
    "max_source_positions": 1500,
    "model_type": "qwen2_audio_encoder",
    "num_mel_bins": 128,
    "scale_embedding": False,
}


def tiny_config_json() -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    return {
        "architectures": [ARCHITECTURE],
        "audio_config": dict(TINY_AUDIO_CONFIG),
        "audio_token_index": AUDIO_TOKEN_ID,
        "model_type": "qwen2_audio",
        "text_config": dict(TINY_TEXT_CONFIG),
        "vocab_size": TINY_TEXT_CONFIG["vocab_size"],
    }


# The module names of the transformers model, and the tensor names of the
# checkpoint that hold them.
_CHECKPOINT_PREFIXES = (
    ("model.audio_tower.", f"{HF_AUDIO_PREFIX}."),
    ("model.multi_modal_projector.", f"{HF_PROJECTOR_PREFIX}."),
    ("model.language_model.", f"{HF_TEXT_PREFIX}."),
    ("lm_head.", "language_model.lm_head."),
)


def checkpoint_key(module_name: str) -> str:
    """Return the checkpoint tensor name of a transformers parameter name.

    Example:
        >>> checkpoint_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
    """
    for prefix, stored in _CHECKPOINT_PREFIXES:
        if module_name.startswith(prefix):
            return stored + module_name[len(prefix) :]
    raise KeyError(f"No checkpoint prefix for {module_name!r}")


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random Qwen2-Audio checkpoint (BF16) with the processor files.

    The HF model draws the weight layout. The norm weights get random values
    near 1, so that every norm changes its input, and every other tensor gets
    small random values. The tensors have the names of the real checkpoint
    (``checkpoint_key``), and the audio ``k_proj`` has no bias, as there. The
    tokenizer and processor files come from the pinned checkpoint.
    """
    import shutil

    from safetensors.torch import save_file
    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

    config = tiny_config_json()
    hf_config = Qwen2AudioConfig(
        audio_config=dict(config["audio_config"]),
        text_config=dict(config["text_config"]),
        audio_token_index=AUDIO_TOKEN_ID,
    )
    torch.manual_seed(seed)
    model = Qwen2AudioForConditionalGeneration(hf_config).eval()
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm" in name and name.endswith("weight"):
            tensor = 1.0 + 0.1 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[checkpoint_key(name)] = tensor.to(torch.bfloat16).contiguous()
    assert f"{HF_AUDIO_PREFIX}.layers.0.self_attn.k_proj.bias" not in state
    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in PROCESSOR_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))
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
