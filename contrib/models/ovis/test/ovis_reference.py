# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Ovis2 tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: ``transformers``'
  ``Qwen2ForCausalLM`` built from the ``llm_config`` of the checkpoint, with
  the ``llm.*`` tensors. The checkpoint's own ``modeling_ovis.py`` is remote
  code for an older ``transformers`` release, so the reference does not import
  it. For a text-only prompt the Ovis model runs its ``llm`` on the token
  embeddings, which is what this reference computes.
- A tiny random checkpoint with the Ovis2 key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "AIDC-AI/Ovis2-1B"
# The HF revision that the tests and the README pin.
REVISION = "642d0807bf09b89ed52ea97230ceab26c9a6ed2d"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "OVIS2_CHECKPOINT_DIR"

ARCHITECTURE = "Ovis"
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"
# The visual tokenizer tensors of the checkpoint, which the text path skips.
HF_VISUAL_PREFIXES = ("visual_tokenizer.", "vte.")

# The files that the reference and the tests read: the configs, the tokenizer
# and the weights. The Python files of the checkpoint are not needed.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json"]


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


def _local_tensor_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Return the name and shape of each tensor of a local checkpoint."""
    from safetensors import safe_open

    shapes = {}
    for name in sorted(os.listdir(checkpoint_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                shapes[key] = tuple(f.get_slice(key).get_shape())
    return shapes


def checkpoint_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return the name and shape of each tensor of the pinned checkpoint.

    A local snapshot is read from its safetensors headers. Otherwise the
    headers are read from the Hub, without a download of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return _local_tensor_shapes(local)
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    shapes = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            shapes[name] = tuple(info.shape)
    return shapes


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_qwen2_config(llm_config: dict, attn_implementation: str = "sdpa"):
    """Return the ``transformers`` Qwen2 config of an Ovis ``llm_config`` dict."""
    from transformers import Qwen2Config

    if llm_config.get("model_type") != "qwen2":
        raise ValueError(
            f"Expected a qwen2 llm_config, got {llm_config.get('model_type')!r}"
        )
    config = Qwen2Config(
        vocab_size=llm_config["vocab_size"],
        hidden_size=llm_config["hidden_size"],
        intermediate_size=llm_config["intermediate_size"],
        num_hidden_layers=llm_config["num_hidden_layers"],
        num_attention_heads=llm_config["num_attention_heads"],
        num_key_value_heads=llm_config["num_key_value_heads"],
        hidden_act=llm_config.get("hidden_act", "silu"),
        max_position_embeddings=llm_config["max_position_embeddings"],
        rms_norm_eps=llm_config["rms_norm_eps"],
        tie_word_embeddings=llm_config.get("tie_word_embeddings", True),
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(llm_config.get("rope_theta", 1_000_000.0)),
        },
        use_sliding_window=False,
        attention_dropout=0.0,
        bos_token_id=llm_config.get("bos_token_id"),
        eos_token_id=llm_config.get("eos_token_id"),
    )
    config.torch_dtype = torch.bfloat16
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, prefix: str, dtype: torch.dtype) -> dict:
    """Read every tensor whose name starts with ``prefix``, in ``dtype``."""
    from safetensors import safe_open

    out = {}
    for name in sorted(os.listdir(checkpoint_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    out[key] = f.get_tensor(key).to(dtype)
    if not out:
        raise ValueError(f"{checkpoint_dir} has no tensor with the prefix {prefix!r}.")
    return out


def load_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None, attn_implementation="sdpa"
):
    """Load the HF Qwen2ForCausalLM of the Ovis2 text decoder.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads ``llm_config`` from the checkpoint. The loader reads every
    ``llm.model.*`` tensor with ``strict=True``, so a missing or extra tensor
    fails the load. The head is tied to the embedding, as in the checkpoint
    config; the checkpoint's ``llm.lm_head.weight`` holds the same values.
    """
    from transformers import Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        llm_config = json.load(f)["llm_config"]
    text_config = hf_qwen2_config(llm_config, attn_implementation)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(text_config)

    tensors = read_tensors(checkpoint_dir, "llm.", dtype)
    state = {}
    for name, tensor in tensors.items():
        if name == HF_LM_HEAD_KEY:
            continue
        state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    embed = state["model.embed_tokens.weight"]
    if text_config.tie_word_embeddings:
        state["lm_head.weight"] = embed
    else:
        state["lm_head.weight"] = tensors[HF_LM_HEAD_KEY]
    model.load_state_dict(state, strict=True, assign=True)
    if text_config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The decoder geometry of Ovis2-1B (hidden size 896, 14 Q heads, 2 KV heads,
# head_dim 64, intermediate size 4864, a tied head) with 2 layers and a small
# vocabulary. TP 2 gives each rank 7 Q heads and 1 KV head.
TINY_LLM_CONFIG = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 4096,
    "num_attention_heads": 14,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_scaling": None,
    "sliding_window": None,
    "use_sliding_window": False,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "vocab_size": 2048,
}


def tiny_ovis_config(**llm_overrides) -> dict:
    """Return an Ovis ``config.json`` dict whose decoder is tiny."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "ovis",
        "hidden_size": TINY_LLM_CONFIG["hidden_size"],
        "llm_config": dict(TINY_LLM_CONFIG, **llm_overrides),
        "visual_tokenizer_config": {
            "model_type": "aimv2_visual_tokenizer",
            "vocab_size": 64,
            "hidden_stride": 2,
            "tokenize_function": "softmax",
            "backbone_config": {"model_type": "aimv2", "hidden_size": 32},
        },
        "torch_dtype": "bfloat16",
    }


def save_tiny_checkpoint(path: str, seed: int = 42, **llm_overrides) -> str:
    """Save a tiny random checkpoint with the Ovis2 key layout and return the path.

    The weights are random with nonzero biases. The checkpoint holds the
    ``llm.model.*`` tensors and ``llm.lm_head.weight`` in BF16 (a copy of the
    embedding when the head is tied, as in Ovis2-1B), plus two visual
    tokenizer tensors that the text model must skip.
    """
    from safetensors.torch import save_file
    from transformers import Qwen2ForCausalLM

    config = tiny_ovis_config(**llm_overrides)
    torch.manual_seed(seed)
    reference = Qwen2ForCausalLM(hf_qwen2_config(config["llm_config"])).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name == "lm_head.weight":
            key = HF_LM_HEAD_KEY
        else:
            key = f"{HF_TEXT_PREFIX}.{name[len('model.') :]}"
        tensors[key] = tensor.to(torch.bfloat16).clone().contiguous()
    if config["llm_config"]["tie_word_embeddings"]:
        tensors[HF_LM_HEAD_KEY] = tensors[
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        ].clone()
    tensors["vte.weight"] = torch.ones(64, 896, dtype=torch.bfloat16)
    tensors["visual_tokenizer.head.0.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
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
