# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Kanana-1.5-V tests.

- The pinned checkpoint and its local resolution.
- The HF reference of the text decoder: ``transformers``' ``LlamaForCausalLM``
  with the ``language_model.*`` tensors of the checkpoint (the decoder under
  ``language_model.model.*`` and the untied ``language_model.lm_head``). For a
  text-only prompt the checkpoint's own ``KananaVForConditionalGeneration``
  calls ``language_model.generate`` on the token ids, and its
  ``language_model`` is a ``LlamaForCausalLM`` of the ``text_config``, which is
  what this reference computes.
- A tiny random checkpoint with the Kanana-1.5-V key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import json
import os

import torch

MODEL_ID = "kakaocorp/kanana-1.5-v-3b-instruct"
# The HF revision that the tests and the README pin.
REVISION = "2e00ef13ccec2e99459a8eada18a1bfd05bff44b"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "KANANA_V_CHECKPOINT_DIR"

ARCHITECTURE = "KananaVForConditionalGeneration"
MODEL_TYPE = "kanana-1.5-v"
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD = "language_model.lm_head.weight"
# The prefixes of the tensors that the text model does not load.
HF_VISION_PREFIXES = ("vision_model.", "abstractor.")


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

    The vision encoder tensors are in the same safetensors files as the text
    tensors, so the snapshot holds the whole BF16 checkpoint (about 7.3 GB).
    The checkpoint's Python files (remote code) are not downloaded.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


def read_config_json(checkpoint_dir: str | None = None) -> dict:
    """Return the ``config.json`` of the pinned checkpoint (or of a directory)."""
    path = (
        os.path.join(checkpoint_dir, "config.json")
        if checkpoint_dir is not None
        else checkpoint_file("config.json")
    )
    with open(path) as f:
        return json.load(f)


def checkpoint_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return the name and shape of each tensor of the pinned checkpoint.

    A local snapshot is read from its safetensors headers. Otherwise the
    headers are read from the Hub, without a download of the weights.
    """
    local = local_checkpoint_dir()
    if local is not None:
        from safetensors import safe_open

        shapes = {}
        for name in sorted(os.listdir(local)):
            if not name.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(local, name), framework="pt") as f:
                for key in f.keys():
                    shapes[key] = tuple(f.get_slice(key).get_shape())
        return shapes
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=REVISION)
    shapes = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            shapes[name] = tuple(info.shape)
    return shapes


def register_config_class() -> None:
    """Register this folder's ``kanana-1.5-v`` config class with AutoConfig.

    ``plugin.register()`` does the same in every vLLM process. A test that
    parses the config outside vLLM (for example the tokenizer load, which
    reads ``config.json``) calls this first.
    """
    from transformers import AutoConfig

    from_src = _src_module("hf_config")
    AutoConfig.register(
        from_src.KananaVHFConfig.model_type,
        from_src.KananaVHFConfig,
        exist_ok=True,
    )


def _src_module(name: str):
    """Return ``src/<name>.py`` through ``test/_local_src.py``."""
    import importlib.util
    import pathlib
    import sys

    local_name = "contrib_kanana_v_local_src"
    if local_name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(local_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[local_name] = module
        spec.loader.exec_module(module)
    return sys.modules[local_name].load(name)


# ============================================================================
# HF reference of the text decoder
# ============================================================================


def hf_llama_config(text_config: dict, attn_implementation: str = "sdpa"):
    """Return the ``transformers`` Llama config of a ``text_config`` dict.

    Only unscaled RoPE is supported, as in the model of this folder.
    """
    from transformers import LlamaConfig

    if text_config.get("rope_scaling"):
        raise ValueError("The reference supports unscaled RoPE only.")
    config = LlamaConfig(
        vocab_size=text_config["vocab_size"],
        hidden_size=text_config["hidden_size"],
        intermediate_size=text_config["intermediate_size"],
        num_hidden_layers=text_config["num_hidden_layers"],
        num_attention_heads=text_config["num_attention_heads"],
        num_key_value_heads=text_config["num_key_value_heads"],
        head_dim=text_config["head_dim"],
        hidden_act=text_config["hidden_act"],
        max_position_embeddings=text_config["max_position_embeddings"],
        rms_norm_eps=text_config["rms_norm_eps"],
        tie_word_embeddings=text_config["tie_word_embeddings"],
        attention_bias=text_config["attention_bias"],
        mlp_bias=text_config["mlp_bias"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(text_config["rope_theta"]),
        },
        bos_token_id=text_config.get("bos_token_id"),
        eos_token_id=text_config.get("eos_token_id"),
        pad_token_id=text_config.get("pad_token_id"),
        attention_dropout=0.0,
    )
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


def load_hf_text_model(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HF ``LlamaForCausalLM`` of a checkpoint's text decoder.

    The signature is the ``model_loader`` contract of
    ``get_cached_reference_goldens``. ``config`` is not used: the Llama
    config comes from the ``text_config`` of the checkpoint's ``config.json``.
    The loader reads every ``language_model.*`` tensor and fails on a missing
    or an extra one.
    """
    from transformers import LlamaForCausalLM

    text_config = read_config_json(model_checkpoint)["text_config"]
    model = LlamaForCausalLM(hf_llama_config(text_config))
    state = {}
    for name, tensor in read_tensors(
        model_checkpoint, "language_model.", dtype
    ).items():
        # language_model.model.* -> model.*, language_model.lm_head.* -> lm_head.*
        state[name[len("language_model.") :]] = tensor
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected text tensors: {unexpected[:8]}"
    tied = bool(text_config["tie_word_embeddings"])
    allowed_missing = {"lm_head.weight"} if tied else set()
    assert set(missing) <= allowed_missing, f"Missing text tensors: {missing[:8]}"
    del state
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The text decoder geometry of kanana-1.5-v-3b-instruct (hidden size 2048, 32
# Q heads, 8 KV heads, head_dim 128, so a 4096-wide Q projection, intermediate
# size 9216, an untied head, RoPE theta 8e6) with 2 layers and a small
# vocabulary. The vocabulary (2051) is not a multiple of the TP size, as the
# checkpoint's 128,259 is not, so the embedding and the head pad the shard of
# the last rank. TP 4 gives each rank 8 Q heads and 2 KV heads, as at the TP
# of the integration test.
TINY_TEXT_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "kanana-1.5-3b-instruct",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 9216,
    "max_position_embeddings": 4096,
    "mlp_bias": False,
    "num_attention_heads": 32,
    "num_hidden_layers": 2,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 8000000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 2051,
}

# Small vision encoder and projector configs, so that the config parses as a
# kanana-1.5-v config. The tiny checkpoint has two vision tensors, which the
# text model must skip.
TINY_VISION_CONFIG = {
    "model_type": "kanana-1.5-v-visual-encoder",
    "depth": 1,
    "embed_dim": 32,
    "encoder_type": "qwen2-vl-ve",
    "hidden_act": "quick_gelu",
    "hidden_size": 32,
    "num_heads": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "torch_dtype": "bfloat16",
}
TINY_PROJECTOR_CONFIG = {
    "model_type": "kanana-1.5-v-visual_projector",
    "depth": 2,
    "encoder_hidden_size": 32,
    "hidden_size": 32,
    "merge_size": 2,
    "mlp_depth": 2,
    "output_hidden_size": TINY_TEXT_CONFIG["hidden_size"],
    "pos_emb": True,
    "pos_emb_size": 4,
    "projector_type": "dynamic-c-abs",
}


def tiny_kanana_v_config(**text_overrides) -> dict:
    """Return a kanana-1.5-v ``config.json`` dict whose text decoder is tiny.

    The top-level fields are those of the pinned checkpoint, including its
    ``auto_map`` entry for the remote config class.
    """
    return {
        "architectures": [ARCHITECTURE],
        "auto_map": {
            "AutoConfig": "configuration.KananaVConfig",
            "AutoModelForVision2Seq": "modeling.KananaVForConditionalGeneration",
        },
        "model_type": MODEL_TYPE,
        "plora_config": None,
        "projector_config": copy.deepcopy(TINY_PROJECTOR_CONFIG),
        "text_config": dict(TINY_TEXT_CONFIG, **text_overrides),
        "torch_dtype": "bfloat16",
        "vision_config": copy.deepcopy(TINY_VISION_CONFIG),
    }


def load_tiny_text_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF ``LlamaForCausalLM`` of a tiny checkpoint, in ``dtype``."""
    return load_hf_text_model(checkpoint_dir, dtype)


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the Kanana-1.5-V key layout and return the path.

    The weights are random BF16 tensors, as in the pinned checkpoint. The text
    decoder is under ``language_model.model.*`` and the head is
    ``language_model.lm_head.weight``. The checkpoint also holds one vision
    encoder tensor and one projector tensor, which the text model must skip.
    """
    from safetensors.torch import save_file
    from transformers import LlamaForCausalLM

    config = tiny_kanana_v_config(**text_overrides)
    torch.manual_seed(seed)
    reference = LlamaForCausalLM(hf_llama_config(config["text_config"])).float()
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
        if name == "lm_head.weight" and config["text_config"]["tie_word_embeddings"]:
            continue
        tensors[f"language_model.{name}"] = (
            tensor.to(torch.bfloat16).clone().contiguous()
        )
    tensors["vision_model.patch_embed.proj.weight"] = torch.ones(
        32, 3, 2, 14, 14, dtype=torch.bfloat16
    )
    tensors["abstractor.pos_emb"] = torch.ones(1, 4, 32, dtype=torch.bfloat16)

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
