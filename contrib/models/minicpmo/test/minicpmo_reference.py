# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the MiniCPM-o tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: ``transformers``'
  ``Qwen2ForCausalLM`` with the ``llm.*`` tensors of the checkpoint. The HF
  ``MiniCPMO`` class keeps its text decoder as a ``Qwen2ForCausalLM`` under
  ``llm`` and, for a text-only prompt, runs it on the token embeddings, which
  is what this reference computes. The checkpoint's modeling code does not
  import in the vLLM Neuron 0.32 image: it imports ``soundfile``, which the
  image does not have, and ``WHISPER_ATTENTION_CLASSES``, which transformers 5
  removed. It would also build the vision, audio and TTS parts.
- Tiny random checkpoints with the MiniCPM-o key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "openbmb/MiniCPM-o-2_6"
# The HF revision that the tests and the README pin.
REVISION = "cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MINICPMO_CHECKPOINT_DIR"

ARCHITECTURE = "MiniCPMO"
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"
# The top-level prefixes of the checkpoint parts that the text model does not
# load: the SigLIP vision tower, the resampler, the Whisper audio tower, the
# audio projector and the TTS head.
OTHER_PREFIXES = ("vpm", "resampler", "apm", "audio_projection_layer", "tts")

# The files that the engine and the reference read: the config and its code,
# the tokenizer and its code, and the safetensors shards. The checkpoint also
# has example media and speech-output assets, which the text path does not use.
CHECKPOINT_PATTERNS = [
    "*.py",
    "config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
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
    """Return a local directory with the configs, tokenizer and weights of REVISION.

    The text decoder tensors are in all four safetensors shards, so the
    snapshot holds the whole checkpoint (about 17 GB).
    """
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
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the safetensors index weight map of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the text decoder and its lm_head."""
    return sorted(k for k in weight_map if k.startswith("llm."))


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the transformers ``Qwen2Config`` of the MiniCPM-o text decoder.

    Args:
        config_source: A checkpoint directory or a ``config.json`` dict.
        attn_implementation: The attention backend of the reference.
    """
    from transformers import Qwen2Config

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(os.fspath(config_source), "config.json")) as f:
            config_source = json.load(f)
    cfg = config_source
    qwen2 = Qwen2Config(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        hidden_act=cfg["hidden_act"],
        max_position_embeddings=cfg["max_position_embeddings"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
        tie_word_embeddings=cfg.get("tie_word_embeddings", False),
        use_sliding_window=cfg.get("use_sliding_window", False),
        bos_token_id=cfg.get("bos_token_id"),
        eos_token_id=cfg.get("eos_token_id"),
    )
    qwen2._attn_implementation = attn_implementation
    return qwen2


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors shards of a checkpoint."""
    from safetensors import safe_open

    weight_map = weight_map_of(checkpoint_dir)
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    out = {}
    for shard, shard_names in by_file.items():
        with safe_open(
            os.path.join(checkpoint_dir, shard), framework="pt", device="cpu"
        ) as f:
            for name in shard_names:
                out[name] = f.get_tensor(name).to(dtype)
    return out


def load_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None, attn_implementation="sdpa"
):
    """Load the HF ``Qwen2ForCausalLM`` reference with the ``llm.*`` tensors.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads ``config.json`` of the checkpoint. The loader reads every ``llm.*``
    tensor with ``strict=True``, so a missing or extra tensor fails the load.
    """
    from transformers import Qwen2ForCausalLM

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    qwen2_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(qwen2_config)

    tensors = read_tensors(
        checkpoint_dir, text_keys(weight_map_of(checkpoint_dir)), dtype
    )
    state = {name[len("llm.") :]: tensor for name, tensor in tensors.items()}
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=qwen2_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of MiniCPM-o 2.6 (28 Q heads, 4 KV heads, head_dim 128,
# hidden size 3584) with 2 layers and a small vocabulary. The intermediate size
# gives 3264 columns per rank at TP 4, which the model pads to two chunks of
# 1664 columns.
TINY_TEXT_CONFIG = {
    "hidden_size": 3584,
    "intermediate_size": 4 * 3264,
    "num_hidden_layers": 2,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "use_sliding_window": False,
}


def tiny_config_json(**text_overrides) -> dict:
    """Return a ``config.json`` dict with the MiniCPM-o layout and a tiny decoder."""
    config = {
        "architectures": [ARCHITECTURE],
        "model_type": "minicpmo",
        "torch_dtype": "bfloat16",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "query_num": 64,
        "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 32},
        "audio_config": {"model_type": "whisper", "d_model": 32},
    }
    config.update(TINY_TEXT_CONFIG)
    config.update(text_overrides)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the MiniCPM-o key layout and return the path.

    The weights are random with nonzero biases. The checkpoint holds the
    ``llm.*`` tensors in BF16, plus one tensor of each other part of the
    checkpoint (vision, resampler, audio, audio projector, TTS), which the
    model must skip.
    """
    from safetensors.torch import save_file
    from transformers import Qwen2ForCausalLM

    config = tiny_config_json(**text_overrides)
    torch.manual_seed(seed)
    reference = Qwen2ForCausalLM(hf_text_config(config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {
        f"llm.{name}": tensor.to(torch.bfloat16).contiguous()
        for name, tensor in reference.state_dict().items()
        if not name.endswith("rotary_emb.inv_freq")
    }
    for prefix in OTHER_PREFIXES:
        tensors[f"{prefix}.unused.weight"] = torch.ones(8, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")},
            f,
        )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return path


# The code files that the checkpoint's config class needs:
# configuration_minicpm.py imports the vision config of modeling_navit_siglip.py.
CONFIG_CODE_FILES = ("configuration_minicpm.py", "modeling_navit_siglip.py")


def save_tiny_engine_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint that vLLM loads like the pinned one.

    The weights are those of ``save_tiny_checkpoint``. The ``config.json`` is
    the one of the pinned revision with the tiny text decoder fields, and the
    directory holds the config code files of the revision, so vLLM builds the
    checkpoint's own ``MiniCPMOConfig`` with ``trust_remote_code=True``. There
    is no tokenizer, so the engine runs with ``skip_tokenizer_init=True``.
    """
    import shutil

    save_tiny_checkpoint(path, seed=seed, **text_overrides)
    with open(os.path.join(path, "config.json")) as f:
        tiny = json.load(f)
    config = read_config_json()
    for key in (*TINY_TEXT_CONFIG, *text_overrides):
        config[key] = tiny[key]
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in CONFIG_CODE_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))
    return path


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
