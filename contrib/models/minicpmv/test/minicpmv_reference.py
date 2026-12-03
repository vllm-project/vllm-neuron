# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the MiniCPM-V tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the text decoder: ``transformers``'
  ``LlamaForCausalLM`` with the ``llm.*`` tensors of the checkpoint. The HF
  ``MiniCPMV`` class of MiniCPM-V 4 keeps its text decoder as a
  ``LlamaForCausalLM(config)`` under ``llm``, where ``config`` is the
  checkpoint's ``MiniCPMVConfig``, a ``LlamaConfig`` subclass. For a text-only
  prompt it runs that decoder on the token embeddings, which is what this
  reference computes. The reference builds a ``LlamaConfig`` from the Llama
  fields of ``config.json``, so it runs no code of the checkpoint and does not
  build the vision tower and the resampler.
- Tiny random checkpoints with the MiniCPM-V key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "openbmb/MiniCPM-V-4"
# The HF revision that the tests and the README pin.
REVISION = "c0d840f2874630f618bb5e6b23c697de4d76f055"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MINICPMV_CHECKPOINT_DIR"

ARCHITECTURE = "MiniCPMV"
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"
# The top-level prefixes of the checkpoint parts that the text model does not
# load: the SigLIP vision tower and the resampler.
OTHER_PREFIXES = ("vpm", "resampler")

# The files that the engine and the reference read: the config and its code,
# the tokenizer and its code, and the safetensors shards. The image processor
# files come with the code files; the text path does not use them.
CHECKPOINT_PATTERNS = [
    "*.py",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
]

# The fields of config.json that the Llama text decoder reads.
_LLAMA_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "max_position_embeddings",
    "rms_norm_eps",
    "attention_bias",
    "mlp_bias",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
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


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, tokenizer and weights of REVISION.

    The text decoder tensors are in both safetensors shards, so the snapshot
    holds the whole checkpoint (about 8.1 GB).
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


def read_weight_index() -> dict:
    """Return the safetensors index of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the safetensors weight map of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the text decoder and its lm_head."""
    return sorted(k for k in weight_map if k.startswith("llm."))


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def rope_parameters_of(config_dict: dict) -> dict:
    """Return the transformers 5 ``rope_parameters`` of a MiniCPM-V config dict.

    ``config.json`` keeps the LongRoPE settings in ``rope_scaling``; the
    transformers 5 configs keep them, with ``rope_theta``, in
    ``rope_parameters``.
    """
    rope = dict(
        config_dict.get("rope_parameters")
        or config_dict.get("rope_scaling")
        or {"rope_type": "default"}
    )
    rope.setdefault("rope_type", rope.pop("type", "default"))
    rope.setdefault("rope_theta", float(config_dict.get("rope_theta", 10000.0)))
    return rope


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the transformers ``LlamaConfig`` of the MiniCPM-V text decoder.

    Args:
        config_source: A checkpoint directory or a ``config.json`` dict.
        attn_implementation: The attention backend of the reference.
    """
    from transformers import LlamaConfig

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(os.fspath(config_source), "config.json")) as f:
            config_source = json.load(f)
    fields = {k: config_source[k] for k in _LLAMA_FIELDS if k in config_source}
    llama = LlamaConfig(
        **fields,
        rope_parameters=rope_parameters_of(config_source),
        dtype=config_source.get("torch_dtype", "bfloat16"),
    )
    llama.architectures = ["LlamaForCausalLM"]
    llama._attn_implementation = attn_implementation
    return llama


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
    """Load the HF ``LlamaForCausalLM`` reference with the ``llm.*`` tensors.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads ``config.json`` of the checkpoint. The loader reads every ``llm.*``
    tensor with ``strict=True``, so a missing or extra tensor fails the load.
    """
    from transformers import LlamaForCausalLM

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    llama_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = LlamaForCausalLM(llama_config)

    tensors = read_tensors(
        checkpoint_dir, text_keys(weight_map_of(checkpoint_dir)), dtype
    )
    state = {name[len("llm.") :]: tensor for name, tensor in tensors.items()}
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=llama_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of MiniCPM-V 4 (32 Q heads, 2 KV heads, head_dim 128,
# hidden size 2560) with 2 layers, a small vocabulary and 1280 MLP columns per
# rank at TP 4. The LongRoPE settings are those of config.json, with long
# factors that differ from the short ones, so a model that used the wrong list
# would show up.
TINY_TEXT_CONFIG = {
    "hidden_size": 2560,
    "intermediate_size": 4 * 1280,
    "num_hidden_layers": 2,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 1024,
}


def tiny_config_json(**text_overrides) -> dict:
    """Return the pinned ``config.json`` with a tiny text decoder.

    The tiny config keeps every other field of the pinned revision (the
    LongRoPE settings, ``version``, ``vision_config``, ``query_num``). Its
    long factors are twice the short factors.
    """
    config = read_config_json()
    config.update(TINY_TEXT_CONFIG)
    rope = dict(config["rope_scaling"])
    rope["long_factor"] = [2.0 * x for x in rope["short_factor"]]
    config["rope_scaling"] = rope
    config.update(text_overrides)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the MiniCPM-V key layout and return the path.

    The checkpoint holds the ``llm.*`` tensors in BF16, plus one tensor of
    each other part of the checkpoint (vision tower, resampler), which the
    model must skip. The RMSNorm weights are random around 1, so that a
    missing or a wrong norm weight shows up in the outputs.
    """
    from safetensors.torch import save_file
    from transformers import LlamaForCausalLM

    config = tiny_config_json(**text_overrides)
    torch.manual_seed(seed)
    reference = LlamaForCausalLM(hf_text_config(config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {
        f"llm.{name}": tensor.to(torch.bfloat16).contiguous()
        for name, tensor in reference.state_dict().items()
        if "rotary_emb" not in name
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


def save_tiny_engine_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint that vLLM loads with no checkpoint code.

    The weights and ``config.json`` are those of ``save_tiny_checkpoint``,
    except that ``model_type`` is ``llama`` and there is no ``auto_map``. vLLM
    then reads the config with the transformers ``LlamaConfig``, the base
    class of the checkpoint's ``MiniCPMVConfig``, and keeps the MiniCPM-V
    fields (``architectures``, ``version``, ``vision_config``, ``query_num``)
    as attributes. There is no tokenizer, so the engine runs with
    ``skip_tokenizer_init=True``.
    """
    save_tiny_checkpoint(path, seed=seed, **text_overrides)
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    config["model_type"] = "llama"
    config.pop("auto_map", None)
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
