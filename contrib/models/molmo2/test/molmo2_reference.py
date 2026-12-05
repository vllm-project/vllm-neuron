# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Molmo2 tests.

- The pinned checkpoint and its local resolution. The checkpoint's Python
  files (remote code) are never downloaded or run.
- The HF reference of the text decoder: ``transformers``' ``Qwen3ForCausalLM``
  with the text tensors of the checkpoint, remapped to the Qwen3 names, and the
  full ``cat[wte.embedding, wte.new_embedding]`` token embedding. For token ids
  without ``token_type_ids`` (a text prompt), the checkpoint's own
  ``Molmo2ForConditionalGeneration`` runs its text decoder with the causal
  mask: a Qwen3 decoder (per-head QK RMSNorm before RoPE, SwiGLU MLP, pre-norm
  RMSNorm blocks, unscaled RoPE) with fused ``[Q | K | V]`` and ``[up | gate]``
  tensors, which is what this reference computes.
- A tiny random checkpoint with the Molmo2 key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import copy
import json
import os

import torch

MODEL_ID = "allenai/Molmo2-8B"
# The HF revision that the tests and the README pin.
REVISION = "e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MOLMO2_CHECKPOINT_DIR"

ARCHITECTURE = "Molmo2ForConditionalGeneration"
MODEL_TYPE = "molmo2"
HF_TEXT_PREFIX = "model.transformer"
HF_LM_HEAD = "lm_head.weight"
# The prefix of the tensors that the text model does not load (the vision
# encoder, the pooling and the projector).
HF_VISION_PREFIXES = ("model.vision_backbone.",)
# The file patterns of a snapshot: configs, tokenizer, chat template and
# weights. The ``*.py`` remote code files are left out.
SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja"]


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

    The vision tensors are in the same safetensors files as the text tensors,
    so the snapshot holds the whole FP32 checkpoint (about 35 GB).
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=SNAPSHOT_PATTERNS
    )


def resolve_tokenizer_dir() -> str:
    """Return a local directory with the config and tokenizer files of REVISION.

    The weights are not downloaded.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.jinja"]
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
    """Register this folder's ``molmo2`` config class with AutoConfig.

    ``plugin.register()`` does the same in every vLLM process. A test that
    parses the config outside vLLM (for example the tokenizer load, which can
    read ``config.json``) calls this first.
    """
    from transformers import AutoConfig

    from_src = _src_module("hf_config")
    AutoConfig.register(
        from_src.Molmo2HFConfig.model_type,
        from_src.Molmo2HFConfig,
        exist_ok=True,
    )


def _src_module(name: str):
    """Return ``src/<name>.py`` through ``test/_local_src.py``."""
    import importlib.util
    import pathlib
    import sys

    local_name = "contrib_molmo2_local_src"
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


def hf_qwen3_config(text_config: dict, attn_implementation: str = "sdpa"):
    """Return the ``transformers`` Qwen3 config of a Molmo2 ``text_config`` dict.

    Only the variant of this folder is supported: pre-norm blocks, the per-head
    QK RMSNorm, no projection bias and unscaled RoPE.
    """
    from transformers import Qwen3Config

    if (
        text_config.get("rope_scaling")
        or text_config.get("rope_scaling_layers")
        or text_config.get("norm_after")
        or text_config.get("qkv_bias")
        or not text_config.get("use_qk_norm", True)
        or text_config.get("qk_norm_type", "qwen3") != "qwen3"
    ):
        raise ValueError("The reference supports the Molmo2-8B text decoder only.")
    num_layers = text_config["num_hidden_layers"]
    config = Qwen3Config(
        vocab_size=text_config["vocab_size"],
        hidden_size=text_config["hidden_size"],
        intermediate_size=text_config["intermediate_size"],
        num_hidden_layers=num_layers,
        num_attention_heads=text_config["num_attention_heads"],
        num_key_value_heads=text_config["num_key_value_heads"],
        head_dim=text_config["head_dim"],
        hidden_act=text_config["hidden_act"],
        max_position_embeddings=text_config["max_position_embeddings"],
        rms_norm_eps=text_config["layer_norm_eps"],
        tie_word_embeddings=False,
        attention_bias=False,
        use_sliding_window=False,
        sliding_window=None,
        layer_types=["full_attention"] * num_layers,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(text_config["rope_theta"]),
        },
        attention_dropout=0.0,
    )
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, prefixes: tuple[str, ...], dtype) -> dict:
    """Read every tensor whose name starts with one of ``prefixes``, in ``dtype``."""
    from safetensors import safe_open

    out = {}
    for name in sorted(os.listdir(checkpoint_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefixes):
                    out[key] = f.get_tensor(key).to(dtype)
    if not out:
        raise ValueError(f"{checkpoint_dir} has no tensor with a prefix in {prefixes}.")
    return out


def text_tensor_prefixes() -> tuple[str, ...]:
    """Return the name prefixes of the text decoder tensors of a checkpoint."""
    return (f"{HF_TEXT_PREFIX}.", HF_LM_HEAD)


def remap_text_tensors(tensors: dict, text_config: dict) -> dict:
    """Map the Molmo2 text tensors to the ``Qwen3ForCausalLM`` state dict names.

    ``att_proj`` splits into ``q_proj``, ``k_proj`` and ``v_proj``, and
    ``ff_proj`` into ``up_proj`` (first half) and ``gate_proj`` (second half).
    The two embedding parts are concatenated. Every input tensor is used once.

    Raises:
        AssertionError: If a text tensor is missing or not used.
    """
    tensors = dict(tensors)
    num_layers = text_config["num_hidden_layers"]
    q = text_config["num_attention_heads"] * text_config["head_dim"]
    kv = text_config["num_key_value_heads"] * text_config["head_dim"]
    inter = text_config["intermediate_size"]
    p = HF_TEXT_PREFIX
    state = {
        "model.embed_tokens.weight": torch.cat(
            [tensors.pop(f"{p}.wte.embedding"), tensors.pop(f"{p}.wte.new_embedding")]
        ),
        "model.norm.weight": tensors.pop(f"{p}.ln_f.weight"),
        "lm_head.weight": tensors.pop(HF_LM_HEAD),
    }
    for i in range(num_layers):
        hf, ours = f"{p}.blocks.{i}", f"model.layers.{i}"
        qkv = tensors.pop(f"{hf}.self_attn.att_proj.weight")
        assert qkv.shape[0] == q + 2 * kv, f"att_proj of layer {i} is {qkv.shape}"
        state[f"{ours}.self_attn.q_proj.weight"] = qkv[:q]
        state[f"{ours}.self_attn.k_proj.weight"] = qkv[q : q + kv]
        state[f"{ours}.self_attn.v_proj.weight"] = qkv[q + kv :]
        state[f"{ours}.self_attn.o_proj.weight"] = tensors.pop(
            f"{hf}.self_attn.attn_out.weight"
        )
        for norm in ("q_norm", "k_norm"):
            state[f"{ours}.self_attn.{norm}.weight"] = tensors.pop(
                f"{hf}.self_attn.{norm}.weight"
            )
        state[f"{ours}.input_layernorm.weight"] = tensors.pop(f"{hf}.attn_norm.weight")
        state[f"{ours}.post_attention_layernorm.weight"] = tensors.pop(
            f"{hf}.ff_norm.weight"
        )
        ff = tensors.pop(f"{hf}.mlp.ff_proj.weight")
        assert ff.shape[0] == 2 * inter, f"ff_proj of layer {i} is {ff.shape}"
        state[f"{ours}.mlp.up_proj.weight"] = ff[:inter]
        state[f"{ours}.mlp.gate_proj.weight"] = ff[inter:]
        state[f"{ours}.mlp.down_proj.weight"] = tensors.pop(f"{hf}.mlp.ff_out.weight")
    assert not tensors, f"Text tensors not used by the reference: {sorted(tensors)[:8]}"
    return state


def load_hf_text_model(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HF ``Qwen3ForCausalLM`` of a Molmo2 checkpoint's text decoder.

    The signature is the ``model_loader`` contract of
    ``get_cached_reference_goldens``. ``config`` is not used: the Qwen3
    config comes from the ``text_config`` of the checkpoint's ``config.json``.
    The FP32 tensors of the checkpoint are cast to ``dtype``. The token
    embedding is replaced by an ``nn.Embedding`` of all its rows
    (``vocab_size + additional_vocab_size``), as in the checkpoint's model.

    Only the parameters are cast. The RoPE inverse frequencies
    (``rotary_emb.inv_freq``) stay FP32, as in the checkpoint's model loaded
    with ``from_pretrained(dtype=...)`` and in the Neuron model. A BF16
    ``inv_freq`` is off by up to 2**-8 of its value, which moves the RoPE
    angle of position 30 by up to 0.035 rad.
    """
    from transformers import Qwen3ForCausalLM

    raw = read_config_json(model_checkpoint)
    if raw.get("tie_word_embeddings"):
        raise ValueError("The reference supports an untied lm_head only.")
    text_config = raw["text_config"]
    model = Qwen3ForCausalLM(hf_qwen3_config(text_config))
    rows = text_config["vocab_size"] + text_config.get("additional_vocab_size", 0)
    model.model.embed_tokens = torch.nn.Embedding(rows, text_config["hidden_size"])
    tensors = read_tensors(model_checkpoint, text_tensor_prefixes(), dtype)
    state = remap_text_tensors(tensors, text_config)
    del tensors
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected text tensors: {unexpected[:8]}"
    assert not missing, f"Missing text tensors: {missing[:8]}"
    del state
    for param in model.parameters():
        param.data = param.data.to(dtype)
    return model.eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The text decoder of Molmo2-8B (head_dim 128, Q width equal to the hidden
# size, 4 Q heads for each KV head, an untied head, RoPE theta 1e6, the QK
# norm, a fused [Q | K | V] and [up | gate] layout and two embedding parts)
# with 2 layers, hidden size 1024, 8 Q heads, 2 KV heads, intermediate size
# 2048 and a vocabulary of 2048 + 16 rows. TP 4 gives each rank 2 Q heads and
# 1 KV head that 2 ranks share, as TP 16 does for Molmo2-8B (32 Q heads, 8 KV
# heads). The embedding has 2064 rows, so each rank holds 516 of them.
TINY_TEXT_CONFIG = {
    "additional_vocab_size": 16,
    "attention_dropout": 0.0,
    "attn_implementation": "sdpa",
    "embedding_dropout": 0.0,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 2048,
    "layer_norm_eps": 1e-06,
    "max_position_embeddings": 4096,
    "model_type": "molmo2_text",
    "norm_after": False,
    "num_attention_heads": 8,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "qk_norm_type": "qwen3",
    "qkv_bias": False,
    "residual_dropout": 0.0,
    "rope_scaling": None,
    "rope_scaling_layers": None,
    "rope_theta": 1000000.0,
    "use_cache": True,
    "use_qk_norm": True,
    "vocab_size": 2048,
}

# Small vision encoder and adapter configs, so that the config parses as a
# molmo2 config. The tiny checkpoint has one vision tensor, which the text
# model must skip.
TINY_VIT_CONFIG = {
    "head_dim": 16,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 32,
    "image_default_input_size": [378, 378],
    "image_num_pos": 729,
    "image_patch_size": 14,
    "intermediate_size": 48,
    "layer_norm_eps": 1e-06,
    "model_type": "molmo2",
    "num_attention_heads": 2,
    "num_hidden_layers": 3,
    "num_key_value_heads": 2,
}
TINY_ADAPTER_CONFIG = {
    "float32_attention": True,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 48,
    "model_type": "molmo2",
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "pooling_attention_mask": True,
    "text_hidden_size": 1024,
    "vit_layers": [-3, -9],
}


def tiny_molmo2_config(**text_overrides) -> dict:
    """Return a molmo2 ``config.json`` dict whose text decoder is tiny.

    The top-level fields are those of the pinned checkpoint, including its
    ``auto_map`` entry for the remote config class, with the image token ids
    moved into the additional rows of the tiny vocabulary.
    """
    text = dict(TINY_TEXT_CONFIG, **text_overrides)
    base = text["vocab_size"]
    return {
        "adapter_config": copy.deepcopy(TINY_ADAPTER_CONFIG),
        "architectures": [ARCHITECTURE],
        "auto_map": {
            "AutoConfig": "configuration_molmo2.Molmo2Config",
            "AutoModelForImageTextToText": (
                "modeling_molmo2.Molmo2ForConditionalGeneration"
            ),
        },
        "dtype": "float32",
        "frame_end_token_id": base + 8,
        "frame_start_token_id": base + 7,
        "image_col_id": base + 3,
        "image_end_token_id": base + 1,
        "image_high_res_id": base + 2,
        "image_low_res_id": base + 6,
        "image_patch_id": base + 2,
        "image_start_token_id": base,
        "initializer_range": 0.02,
        "low_res_image_start_token_id": base + 4,
        "model_type": MODEL_TYPE,
        "text_config": text,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_frame_special_tokens": False,
        "vit_config": copy.deepcopy(TINY_VIT_CONFIG),
    }


def load_tiny_text_reference(checkpoint_dir: str, dtype: torch.dtype):
    """Load the HF ``Qwen3ForCausalLM`` of a tiny checkpoint, in ``dtype``."""
    return load_hf_text_model(checkpoint_dir, dtype)


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the Molmo2 key layout and return the path.

    The weights are random FP32 tensors, as in the pinned checkpoint. The text
    decoder is under ``model.transformer.*``, with the fused ``att_proj`` and
    ``ff_proj`` tensors and the two embedding parts, and the head is
    ``lm_head.weight``. The checkpoint also holds one vision tensor, which the
    text model must skip.
    """
    from safetensors.torch import save_file

    config = tiny_molmo2_config(**text_overrides)
    text = config["text_config"]
    hidden, inter = text["hidden_size"], text["intermediate_size"]
    head_dim = text["head_dim"]
    q = text["num_attention_heads"] * head_dim
    kv = text["num_key_value_heads"] * head_dim
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=0.02):
        return scale * torch.randn(*shape, generator=generator)

    def norm(size):
        return 1.0 + 0.1 * torch.randn(size, generator=generator)

    p = HF_TEXT_PREFIX
    tensors = {
        f"{p}.wte.embedding": randn(text["vocab_size"], hidden),
        f"{p}.wte.new_embedding": randn(text["additional_vocab_size"], hidden),
        f"{p}.ln_f.weight": norm(hidden),
        HF_LM_HEAD: randn(text["vocab_size"], hidden),
        "model.vision_backbone.image_vit.patch_embedding.weight": torch.ones(32, 588),
    }
    for i in range(text["num_hidden_layers"]):
        hf = f"{p}.blocks.{i}"
        tensors[f"{hf}.self_attn.att_proj.weight"] = randn(q + 2 * kv, hidden)
        tensors[f"{hf}.self_attn.attn_out.weight"] = randn(hidden, q)
        tensors[f"{hf}.self_attn.q_norm.weight"] = norm(head_dim)
        tensors[f"{hf}.self_attn.k_norm.weight"] = norm(head_dim)
        tensors[f"{hf}.attn_norm.weight"] = norm(hidden)
        tensors[f"{hf}.ff_norm.weight"] = norm(hidden)
        tensors[f"{hf}.mlp.ff_proj.weight"] = randn(2 * inter, hidden)
        tensors[f"{hf}.mlp.ff_out.weight"] = randn(hidden, inter)

    os.makedirs(path, exist_ok=True)
    save_file(
        {k: v.float().contiguous() for k, v in tensors.items()},
        os.path.join(path, "model.safetensors"),
    )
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
