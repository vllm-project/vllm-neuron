# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Fun-ASR-Nano tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: the HF ``Qwen3ForCausalLM``
  built from the flat ``config.json`` of the checkpoint (``model_type``
  ``qwen3``), with the ``llm.model.*`` tensors and the ``lm_head`` tied to the
  embedding (``tie_word_embeddings`` is true). The installed transformers has
  no class for ``FunASRForConditionalGeneration``. For text input, the
  Fun-ASR-Nano forward is the forward of its Qwen3 text decoder and its
  ``lm_head``, so the reference builds only these parts.
- A tiny random checkpoint with the Fun-ASR-Nano key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "allendou/Fun-ASR-Nano-2512-vllm"
# The HF revision that the tests and the README pin.
REVISION = "e718b36e2578203ec893e9b488239225f8d668e2"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "FUN_ASR_CHECKPOINT_DIR"

ARCHITECTURE = "FunASRForConditionalGeneration"
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"
WEIGHTS_FILE = "model.safetensors"

# The files that the reference and the tests read: the configs, the tokenizer
# and the safetensors file. The audio examples and images are not needed.
CHECKPOINT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "merges.txt",
    "vocab.json",
]

# Keys of the flat config.json that the HF Qwen3Config does not take: the
# audio encoder entries, and the RoPE and dtype keys that the reference sets
# itself.
_TEXT_DROP_KEYS = (
    "architectures",
    "audio_encoder",
    "audio_encoder_conf",
    "max_source_positions",
    "decoder_start_token_id",
    "torch_dtype",
    "dtype",
    "rope_scaling",
    "rope_theta",
    "transformers_version",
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


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return ``{tensor name: file name}`` of a local checkpoint directory.

    The pinned checkpoint has one ``model.safetensors`` file and no index.
    """
    from safetensors import safe_open

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(
        os.path.join(checkpoint_dir, WEIGHTS_FILE), framework="pt", device="cpu"
    ) as f:
        return dict.fromkeys(f.keys(), WEIGHTS_FILE)


def read_tensor_names() -> list[str]:
    """Return the tensor names of the pinned checkpoint.

    With ``CHECKPOINT_ENV`` set, the names come from the local file. Otherwise
    they come from the safetensors header on the HuggingFace Hub, which needs
    no download of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return sorted(weight_map_of(local))
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    names = []
    for file_metadata in metadata.files_metadata.values():
        names.extend(file_metadata.tensors)
    return sorted(names)


def text_keys(names) -> list[str]:
    """Return the checkpoint keys of the text decoder (``llm.model.*``)."""
    return sorted(
        k
        for k in names
        if k.startswith(f"{HF_TEXT_PREFIX}.") and not k.endswith("rotary_emb.inv_freq")
    )


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF ``Qwen3Config`` of the text decoder.

    Args:
        config_source: A checkpoint directory, or the raw ``config.json`` dict.
        attn_implementation: The HF attention backend.
    """
    from transformers import Qwen3Config

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(config_source, "config.json")) as f:
            raw = json.load(f)
    else:
        raw = config_source
    if raw.get("rope_scaling"):
        raise ValueError(
            "The config has rope_scaling. The reference supports the default RoPE only."
        )
    text = {k: v for k, v in raw.items() if k not in _TEXT_DROP_KEYS}
    # transformers 5 reads RoPE from rope_parameters.
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": raw.get("rope_theta", 1000000.0),
    }
    text.setdefault("tie_word_embeddings", True)
    config = Qwen3Config(**text)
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
    """Load the HF text decoder reference with all layers and the tied lm_head.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads the config of the checkpoint. The loader reads every
    ``llm.model.*`` tensor and fails on a missing or extra one. With
    ``tie_word_embeddings`` the ``lm_head`` is the embedding, as in
    HuggingFace transformers. Otherwise it reads ``llm.lm_head.weight``.
    """
    from transformers import Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(text_config)

    tied = bool(text_config.tie_word_embeddings)
    names = text_keys(weight_map_of(checkpoint_dir))
    if not tied:
        names.append(HF_LM_HEAD_KEY)
    tensors = read_tensors(checkpoint_dir, names, dtype)
    state = {}
    for name, tensor in tensors.items():
        if name == HF_LM_HEAD_KEY:
            state["lm_head.weight"] = tensor
        else:
            state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    result = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in result.missing_keys if not (tied and k == "lm_head.weight")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"The reference load has missing keys {missing[:4]} and unexpected "
            f"keys {result.unexpected_keys[:4]}."
        )
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Qwen3RotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of Fun-ASR-Nano-2512 (hidden size 1024, 16 Q heads, 8 KV
# heads, head_dim 128, intermediate size 3072, tied lm_head) with 2 layers and
# a small vocabulary, so that TP 8 gives each rank 2 Q heads and 1 KV head.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_bias": False,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "max_position_embeddings": 4096,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "rope_scaling": None,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
    "vocab_size": 1024,
    "audio_encoder": "SenseVoiceEncoderSmall",
    "audio_encoder_conf": {"output_size": 512, "attention_heads": 4},
}


def tiny_config_json(**overrides) -> dict:
    """Return a flat Fun-ASR-Nano ``config.json`` dict whose decoder is tiny."""
    return dict(TINY_CONFIG, **overrides)


def save_tiny_checkpoint(path: str, seed: int = 42, **overrides) -> str:
    """Save a tiny random checkpoint with the Fun-ASR-Nano key layout.

    The weights are random, with norm weights near 1. The file holds the
    ``llm.model.*`` decoder tensors in BF16, an ``llm.lm_head.weight`` that is
    NOT equal to the embedding (so a model that reads it instead of the tied
    embedding fails the logit check), and two audio tensors that the model
    must skip.

    Returns:
        ``path``.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config = tiny_config_json(**overrides)
    torch.manual_seed(seed)
    text_config = hf_text_config(config)
    text_config.tie_word_embeddings = False
    reference = Qwen3ForCausalLM(text_config).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name == "lm_head.weight":
            key = HF_LM_HEAD_KEY
        elif name.startswith("model."):
            key = f"{HF_TEXT_PREFIX}.{name[len('model.') :]}"
        else:
            continue
        if key.endswith("rotary_emb.inv_freq"):
            continue
        tensors[key] = tensor.to(torch.bfloat16).contiguous()
    assert not torch.equal(
        tensors[HF_LM_HEAD_KEY], tensors[f"{HF_TEXT_PREFIX}.embed_tokens.weight"]
    )
    tensors["audio_encoder.after_norm.weight"] = torch.ones(512, dtype=torch.bfloat16)
    tensors["audio_adaptor.linear1.bias"] = torch.zeros(2048, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, WEIGHTS_FILE))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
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
