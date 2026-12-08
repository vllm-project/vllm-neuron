# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Ultravox tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: the HF ``LlamaForCausalLM``
  built from the text config of the checkpoint, with the text decoder tensors
  of the checkpoint that holds them. The checkpoint's own modeling code is
  remote code, and for text input (no ``<|audio|>`` token) the Ultravox
  forward is the forward of its text decoder: the remote model embeds the
  tokens and calls the language model on them. So the reference builds only
  the text decoder and loads it with ``strict=True``.
- Two tiny random checkpoints with the Ultravox layouts, for CPU tests: one
  that holds the text decoder under ``language_model.*``, and one whose
  ``text_model_id`` names a separate Llama checkpoint with tied embeddings.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "fixie-ai/ultravox-v0_4"
# The HF revision that the tests and the README pin.
REVISION = "335521c44228935b20fd87e43b4453ae93f30658"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "ULTRAVOX_CHECKPOINT_DIR"

ARCHITECTURE = "UltravoxModel"
# The prefix of the text decoder in an Ultravox checkpoint that holds it.
BUNDLED_TEXT_PREFIX = "language_model."
# The prefix of the projector tensors, which the text model does not read.
HF_PROJECTOR_PREFIX = "multi_modal_projector."

# The files that the reference and the tests read: the configs, the tokenizer
# and the safetensors shards. The checkpoint's modeling code is not needed.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors"]

# Keys of a raw text config that the reference handles itself.
_TEXT_DROP_KEYS = (
    "architectures",
    "torch_dtype",
    "dtype",
    "rope_scaling",
    "rope_parameters",
    "rope_theta",
    "_name_or_path",
)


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


def config_dir() -> str:
    """Return a local directory with the configs and the tokenizer of REVISION.

    The directory has no weights unless ``CHECKPOINT_ENV`` points at a full
    snapshot.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    patterns = [p for p in CHECKPOINT_PATTERNS if p != "*.safetensors"]
    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=patterns)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, tokenizer and weights of REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def read_config_json(checkpoint_dir: str | None = None) -> dict:
    """Return the ``config.json`` of a checkpoint directory or of the pinned one."""
    path = (
        os.path.join(checkpoint_dir, "config.json")
        if checkpoint_dir
        else checkpoint_file("config.json")
    )
    with open(path) as f:
        return json.load(f)


def read_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the tensor-to-file map of a local checkpoint directory.

    A checkpoint with one ``model.safetensors`` and no index maps every tensor
    of that file.
    """
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open

    with safe_open(
        os.path.join(checkpoint_dir, "model.safetensors"), framework="pt"
    ) as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def text_keys(weight_map, prefix: str, tie_word_embeddings: bool) -> list[str]:
    """Return the checkpoint keys of the text decoder and the lm_head."""
    keys = [
        k
        for k in weight_map
        if k.startswith(f"{prefix}model.") and not k.endswith("rotary_emb.inv_freq")
    ]
    if not tie_word_embeddings:
        keys.append(f"{prefix}lm_head.weight")
    return keys


def vllm_hf_config(source: str):
    """Return the top-level config as vLLM loads it.

    vLLM has its own ``UltravoxConfig`` for the ``ultravox`` model type, so it
    does not run the checkpoint's remote config code. It builds
    ``text_config`` from the inline ``text_config`` or from the config of
    ``text_model_id``, and the audio config from ``audio_model_id``.
    """
    from vllm.transformers_utils.config import get_config

    return get_config(source, trust_remote_code=False)


def load_tokenizer(checkpoint_dir: str):
    """Return the tokenizer of a checkpoint directory.

    ``AutoTokenizer`` reads ``config.json`` to find the tokenizer, and the
    installed transformers knows the ``ultravox`` model type only from the
    checkpoint's remote code. vLLM's config loader registers vLLM's
    ``UltravoxConfig`` with ``AutoConfig``, as it does in the engine, so the
    tokenizer loads without remote code.
    """
    from transformers import AutoTokenizer

    vllm_hf_config(checkpoint_dir)
    return AutoTokenizer.from_pretrained(checkpoint_dir)


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def text_source(checkpoint_dir: str) -> tuple[str, str, dict]:
    """Return where the text decoder of a checkpoint is.

    Returns:
        ``(text_dir, prefix, raw_text_config)``: the local directory that holds
        the text decoder tensors, their key prefix, and the raw text config.
        For a checkpoint with ``text_model_id``, ``text_dir`` is that
        checkpoint (downloaded when it is a Hub id).
    """
    raw = read_config_json(checkpoint_dir)
    text_model_id = raw.get("text_model_id")
    if not text_model_id:
        return checkpoint_dir, BUNDLED_TEXT_PREFIX, raw["text_config"]
    text_dir = text_model_id
    if not os.path.isdir(text_dir):
        from huggingface_hub import snapshot_download

        text_dir = snapshot_download(text_model_id, allow_patterns=CHECKPOINT_PATTERNS)
    return text_dir, "", read_config_json(text_dir)


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF ``LlamaConfig`` of the text decoder.

    Args:
        config_source: An Ultravox checkpoint directory, or the raw text config
            dict.
        attn_implementation: The HF attention backend.
    """
    from transformers import LlamaConfig

    if isinstance(config_source, (str, os.PathLike)):
        _, _, raw_text = text_source(os.fspath(config_source))
    else:
        raw_text = config_source
    if raw_text.get("model_type", "llama") != "llama":
        raise ValueError(
            f"The text model type is {raw_text.get('model_type')!r}. The "
            "reference supports Llama text decoders only."
        )
    rope = dict(raw_text.get("rope_scaling") or raw_text.get("rope_parameters") or {})
    if "type" in rope and "rope_type" not in rope:
        rope["rope_type"] = rope.pop("type")
    rope.setdefault("rope_type", "default")
    rope.setdefault("rope_theta", raw_text.get("rope_theta", 10000.0))
    text = {k: v for k, v in raw_text.items() if k not in _TEXT_DROP_KEYS}
    # transformers 5 reads RoPE from rope_parameters.
    text["rope_parameters"] = rope
    config = LlamaConfig(**text)
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors files of a checkpoint."""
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
    """Load the HF text decoder reference with all layers and the lm_head.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads the text config of the checkpoint. The loader reads every text
    decoder tensor (and the separate ``lm_head`` when the embeddings are not
    tied) with ``strict=True``, so a missing or extra tensor fails the load.
    The tensors are cast to ``dtype``.
    """
    from transformers import LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_dir, prefix, _ = text_source(checkpoint_dir)
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = LlamaForCausalLM(text_config)

    tied = bool(text_config.tie_word_embeddings)
    names = text_keys(weight_map_of(text_dir), prefix, tied)
    tensors = read_tensors(text_dir, names, dtype)
    state = {name[len(prefix) :]: tensor for name, tensor in tensors.items()}
    if tied:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = LlamaRotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoints
# ============================================================================

# The head geometry of the Llama-3.1-8B text decoder of ultravox-v0_4 (32 Q
# heads, 8 KV heads, head_dim 128, hidden size 4096) with 2 layers, a small
# vocabulary and a small intermediate size, so that TP 8 gives each rank 4 Q
# heads and 1 KV head. The RoPE fields have the form of the checkpoint's
# text_config, with the llama3 frequency scaling.
TINY_TEXT_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_size": 4096,
    "intermediate_size": 8 * 128,
    "max_position_embeddings": 131072,
    "model_type": "llama",
    "num_attention_heads": 32,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-5,
    "rope_scaling": {
        "factor": 8.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    },
    "rope_theta": 500000.0,
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
}

# The head geometry of Llama-3.2-1B (32 Q heads, 8 KV heads, head_dim 64,
# hidden size 2048, tied embeddings, llama3 scaling factor 32) with 1 layer,
# for the checkpoint layout with ``text_model_id``.
TINY_TIED_TEXT_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8 * 128,
    "max_position_embeddings": 131072,
    "model_type": "llama",
    "num_attention_heads": 32,
    "num_hidden_layers": 1,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-5,
    "rope_scaling": {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    },
    "rope_theta": 500000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
}

# A one-layer Whisper config. vLLM's UltravoxConfig parses it, and the text
# model ignores it.
TINY_AUDIO_CONFIG = {
    "model_type": "whisper",
    "d_model": 64,
    "encoder_layers": 1,
    "encoder_attention_heads": 2,
    "encoder_ffn_dim": 128,
    "decoder_layers": 1,
    "decoder_attention_heads": 2,
    "decoder_ffn_dim": 128,
    "num_mel_bins": 80,
    "max_source_positions": 1500,
    "vocab_size": 128,
}


def tiny_config_json(text_config: dict | None, text_model_id: str | None) -> dict:
    """Return an Ultravox ``config.json`` dict with a tiny text decoder.

    The keys follow ``config.json`` of ultravox-v0_4; the audio config is
    inline (``audio_model_id`` null), so vLLM parses it without a download.
    """
    config = {
        "architectures": [ARCHITECTURE],
        "audio_config": dict(TINY_AUDIO_CONFIG),
        "audio_model_id": None,
        "audio_token_index": 1023,
        "hidden_size": 256,
        "ignore_index": -100,
        "model_type": "ultravox",
        "norm_init": 0.4,
        "projector_act": "swiglu",
        "stack_factor": 8,
        "text_model_id": text_model_id,
        "torch_dtype": "bfloat16",
        "vocab_size": (text_config or TINY_TIED_TEXT_CONFIG)["vocab_size"],
    }
    if text_config is not None:
        config["text_config"] = dict(text_config)
    return config


def _random_llama_tensors(text_config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Return random BF16 tensors of a Llama checkpoint (``model.*``, lm_head)."""
    from transformers import LlamaForCausalLM

    torch.manual_seed(seed)
    reference = LlamaForCausalLM(hf_text_config(text_config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name == "lm_head.weight" and text_config.get("tie_word_embeddings"):
            continue
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
    return tensors


def _projector_tensors() -> dict[str, torch.Tensor]:
    """Return projector tensors that the text model must skip."""
    return {
        f"{HF_PROJECTOR_PREFIX}ln_pre.weight": torch.ones(512, dtype=torch.bfloat16),
        f"{HF_PROJECTOR_PREFIX}linear_1.weight": torch.zeros(
            256, 512, dtype=torch.bfloat16
        ),
    }


def _save(path: str, tensors: dict[str, torch.Tensor], config: dict) -> str:
    from safetensors.torch import save_file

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


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny Ultravox checkpoint that holds its text decoder.

    The text decoder tensors are under ``language_model.*`` with a separate
    ``language_model.lm_head.weight``, as in ultravox-v0_4, plus projector
    tensors that the model must skip. The tensors are BF16, as in the real
    checkpoint.
    """
    tensors = {
        f"{BUNDLED_TEXT_PREFIX}{name}": tensor
        for name, tensor in _random_llama_tensors(TINY_TEXT_CONFIG, seed).items()
    }
    tensors.update(_projector_tensors())
    return _save(path, tensors, tiny_config_json(TINY_TEXT_CONFIG, None))


def save_tiny_text_model_id_checkpoint(path: str, seed: int = 7) -> str:
    """Save a tiny Ultravox checkpoint whose ``text_model_id`` names a text checkpoint.

    ``path/text`` is a Llama checkpoint with tied embeddings (``model.*``
    only, as Llama-3.2-1B), and ``path/ultravox`` is the Ultravox checkpoint
    with projector tensors only and ``text_model_id`` set to ``path/text``.

    Returns:
        The Ultravox checkpoint directory.
    """
    text_dir = os.path.join(path, "text")
    _save(
        text_dir,
        _random_llama_tensors(TINY_TIED_TEXT_CONFIG, seed),
        dict(TINY_TIED_TEXT_CONFIG),
    )
    return _save(
        os.path.join(path, "ultravox"),
        _projector_tensors(),
        tiny_config_json(None, text_dir),
    )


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
