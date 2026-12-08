# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the OpenCUA tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text path: the transformers ``Qwen2ForCausalLM``
  class with the checkpoint's ``text_config`` and its ``language_model.*``
  tensors. For a text-only input, the checkpoint's ``OpenCUAForConditionalGeneration``
  (remote code) embeds the tokens with ``language_model`` and runs
  ``language_model``, a ``Qwen2ForCausalLM``, on them, so the two compute the
  same logits.
- A tiny random checkpoint with the OpenCUA key layout and config, for CPU
  tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os
import shutil

import torch

MODEL_ID = "xlangai/OpenCUA-7B"
# The HF revision that the tests and the README pin.
REVISION = "a2efb7d2b104d477a4a2666a357e79550a28aafc"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "OPENCUA_CHECKPOINT_DIR"

ARCHITECTURE = "OpenCUAForConditionalGeneration"

# The checkpoint prefix of the text path.
TEXT_PREFIX = "language_model."
# The suffix of the RoPE buffers that the checkpoint stores in each layer.
INV_FREQ = ".self_attn.rotary_emb.inv_freq"

# The files that the reference and the tests read: the configs, the remote
# config and tokenizer code, the tokenizer and the safetensors shards.
CHECKPOINT_PATTERNS = ["*.json", "*.py", "*.safetensors", "tiktoken.model"]
# The small files of the pinned checkpoint that a tiny checkpoint copies, so
# that it loads with the same remote config and tokenizer code.
METADATA_FILES = [
    "configuration_opencua.py",
    "tokenization_opencua.py",
    "tokenizer_config.json",
    "tiktoken.model",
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


def read_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def _safetensors_files(checkpoint_dir: str) -> list[str]:
    return [
        os.path.join(checkpoint_dir, name)
        for name in sorted(os.listdir(checkpoint_dir))
        if name.endswith(".safetensors")
    ]


def tensor_names(checkpoint_dir: str) -> set[str]:
    """Return the tensor names in the safetensors files of a checkpoint."""
    from safetensors import safe_open

    names: set[str] = set()
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            names.update(f.keys())
    return names


def read_tensors(checkpoint_dir: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors from the safetensors files of a checkpoint."""
    from safetensors import safe_open

    out = {}
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in names:
                    out[name] = f.get_tensor(name)
    missing = sorted(set(names) - set(out))
    if missing:
        raise KeyError(f"The checkpoint has no tensor {missing[:4]}.")
    return out


# ============================================================================
# HuggingFace reference of the text path
# ============================================================================


def text_config_of(checkpoint_dir: str, config=None):
    """Return the transformers ``Qwen2Config`` of the text decoder.

    Args:
        checkpoint_dir: The checkpoint directory. Its ``config.json`` is read
            when ``config`` is None.
        config: The top-level OpenCUA config (a ``PretrainedConfig`` with a
            ``text_config``), or None.
    """
    from transformers import Qwen2Config

    if config is not None and getattr(config, "text_config", None) is not None:
        text = config.text_config
        text = text.to_dict() if hasattr(text, "to_dict") else dict(text)
    else:
        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            text = json.load(f)["text_config"]
    text = {k: v for k, v in text.items() if k not in ("architectures", "auto_map")}
    return Qwen2Config.from_dict(text)


def load_text_reference(
    checkpoint_dir: str,
    dtype: torch.dtype,
    config=None,
    attn_implementation: str = "sdpa",
):
    """Load the HF ``Qwen2ForCausalLM`` of the checkpoint's text path.

    The signature is the ``model_loader`` signature of
    ``vllm_neuron.accuracy.get_cached_reference_goldens``, which loads its
    references with SDPA attention. The model is built on the meta device and
    takes the ``language_model.*`` tensors of the checkpoint (with the prefix
    removed), so no random initialization runs. The vision tower tensors are
    not read.

    Raises:
        RuntimeError: If a text parameter has no tensor in the checkpoint.
    """
    from safetensors import safe_open
    from transformers import Qwen2ForCausalLM

    text_config = text_config_of(checkpoint_dir, config)
    with torch.device("meta"):
        model = Qwen2ForCausalLM._from_config(
            text_config, attn_implementation=attn_implementation, dtype=dtype
        )

    # The checkpoint also stores a RoPE inv_freq buffer in each layer, which
    # the transformers class does not have. It computes RoPE from rope_theta.
    state = {}
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(TEXT_PREFIX) and not name.endswith(INV_FREQ):
                    state[name[len(TEXT_PREFIX) :]] = f.get_tensor(name).to(dtype)
    if text_config.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing = sorted(set(model.state_dict()) - set(state))
    if missing:
        raise RuntimeError(
            f"The checkpoint has no tensor for {missing[:4]} of the text decoder."
        )
    model.load_state_dict(state, strict=True, assign=True)

    # The RoPE buffers are not in the checkpoint. Rebuild them on the CPU, in
    # float32 as from_pretrained makes them.
    rotary_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rotary_cls(config=text_config)
    return model.eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The layer geometry of OpenCUA-7B (hidden size 3584, 28 Q heads, 4 KV heads,
# head_dim 128, MLP 18944), with 2 layers and a small vocabulary. TP 4 gives
# each rank 7 Q heads, 1 KV head and 4736 MLP columns, which the MLP splits
# into chunks of 4096 and 640, as with the 7B checkpoint.
TINY_TEXT_CONFIG = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 2,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "model_type": "qwen2",
    "torch_dtype": "bfloat16",
}

# Vision tower tensors that the text model must skip. The tiny checkpoint has
# a few tensors with the checkpoint's vision key names, not a working tower.
TINY_VISION_TENSORS = {
    "vision_tower.patch_embed.proj.weight": (16, 3, 2, 14, 14),
    "vision_tower.blocks.0.attn.qkv.weight": (48, 16),
    "vision_tower.merger.ln_q.weight": (16,),
}


def tiny_config_dict(pinned_config: dict, **text_overrides) -> dict:
    """Return an OpenCUA ``config.json`` dict with the tiny text decoder.

    The top level and ``vision_config`` come from the pinned checkpoint, so
    the dict has the same layout and the same remote config class.
    """
    config = json.loads(json.dumps(pinned_config))
    text = dict(TINY_TEXT_CONFIG, **text_overrides)
    config["text_config"] = text
    config["vocab_size"] = text["vocab_size"]
    config["tie_word_embeddings"] = text["tie_word_embeddings"]
    return config


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random BF16 checkpoint in the OpenCUA layout and return its path.

    The text decoder is a transformers ``Qwen2ForCausalLM`` with random
    weights (nonzero biases, norm weights near 1), saved under the
    ``language_model.`` prefix of the checkpoint, next to a RoPE buffer in
    each layer and a few ``vision_tower.*`` tensors, as in the pinned
    checkpoint. ``config.json`` is the pinned one with a tiny
    ``text_config``, and the remote config and tokenizer files of the pinned
    revision are copied next to it.
    """
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = tiny_config_dict(read_config_json(), **text_overrides)
    text = config["text_config"]
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(Qwen2Config.from_dict(text)).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    state = {
        TEXT_PREFIX + name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
    }
    if text["tie_word_embeddings"]:
        state.pop(TEXT_PREFIX + "lm_head.weight", None)
    # The pinned checkpoint stores a RoPE inv_freq buffer in each layer.
    inv_freq = model.model.rotary_emb.inv_freq.to(torch.bfloat16)
    for layer in range(text["num_hidden_layers"]):
        state[f"{TEXT_PREFIX}model.layers.{layer}{INV_FREQ}"] = inv_freq.clone()
    for name, shape in TINY_VISION_TENSORS.items():
        state[name] = (0.02 * torch.randn(shape)).to(torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in METADATA_FILES:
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
