# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Molmo tests.

- The pinned checkpoint and its local resolution.
- The HF reference of the text decoder: the ``Molmo`` module of the
  checkpoint's own ``modeling_molmo.py`` (its remote code), built with the
  config that the checkpoint's ``MolmoForCausalLM`` builds, without the vision
  backbone, and loaded with the ``model.*`` tensors of the decoder. For a
  text-only prompt the checkpoint's model runs exactly this module. A thin
  wrapper passes the positions and the attention mask of each step, which the
  module needs for a KV-cached decode.
- A tiny random checkpoint with the Molmo key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os
import shutil
from types import SimpleNamespace

import torch
from torch import nn

MODEL_ID = "allenai/Molmo-7B-D-0924"
# The HF revision that the tests and the README pin.
REVISION = "cab33fb7f1a40091911f81165f8481920621948f"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "MOLMO_CHECKPOINT_PATH"

ARCHITECTURE = "MolmoForCausalLM"
HF_TEXT_PREFIX = "model.transformer"
# The tensors that the text model does not load: the vision backbone and the
# 128 extra embedding rows of the image tokens.
HF_VISION_PREFIX = "model.vision_backbone."
HF_NEW_EMBEDDING = "model.transformer.wte.new_embedding"
# The remote code of the checkpoint that the reference runs.
REMOTE_CODE_FILES = ("config_molmo.py", "modeling_molmo.py")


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
    """Return a local directory with the configs, code, tokenizer and weights of REVISION.

    The vision backbone tensors are in the same safetensors files as the text
    tensors, so the snapshot holds the whole FP32 checkpoint (about 32 GB).
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.py"],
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


# ============================================================================
# HF reference of the text decoder (the checkpoint's remote code)
# ============================================================================


def remote_code_dir(checkpoint_dir: str | None = None) -> str:
    """Return a directory with the checkpoint's ``config_molmo.py`` and ``modeling_molmo.py``.

    A directory that has both files is used as is. Otherwise the files of
    REVISION are downloaded from the Hub.
    """
    for candidate in (checkpoint_dir, local_checkpoint_dir()):
        if candidate is not None and all(
            os.path.isfile(os.path.join(candidate, name)) for name in REMOTE_CODE_FILES
        ):
            return candidate
    from huggingface_hub import hf_hub_download

    paths = [
        hf_hub_download(MODEL_ID, name, revision=REVISION) for name in REMOTE_CODE_FILES
    ]
    return os.path.dirname(paths[0])


def remote_class(name: str, code_dir: str):
    """Return the class ``name`` of the remote ``modeling_molmo.py`` in ``code_dir``."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(f"modeling_molmo.{name}", code_dir)


def full_molmo_config(config_json: dict, code_dir: str):
    """Return the ``FullMolmoConfig`` that HF ``MolmoForCausalLM`` builds, without vision.

    The values are those of ``MolmoForCausalLM.__init__`` in the remote
    ``modeling_molmo.py``. ``vision_backbone=None`` leaves out the vision
    backbone, which a text-only prompt does not run.
    """
    full_cls = remote_class("FullMolmoConfig", code_dir)
    return full_cls(
        image_padding_embed="pad_and_partial_pad",
        image_pooling_2d="attention-meanq",
        attention_layer_norm=config_json.get("attention_layer_norm", False),
        rope_impl="llama",
        vocab_size=config_json["vocab_size"],
        max_sequence_length=config_json["max_position_embeddings"],
        qkv_bias=config_json["qkv_bias"],
        norm_after=config_json.get("norm_after", False),
        embedding_size=config_json["embedding_size"],
        attention_type="sdpa",
        embedding_dropout=0,
        attention_dropout=0,
        residual_dropout=0,
        rope=True,
        weight_tying=False,
        include_bias=False,
        d_model=config_json["hidden_size"],
        mlp_hidden_size=config_json["intermediate_size"],
        n_layers=config_json["num_hidden_layers"],
        additional_vocab_size=128,
        n_heads=config_json["num_attention_heads"],
        n_kv_heads=config_json["num_key_value_heads"],
        rope_theta=config_json["rope_theta"],
        layer_norm_eps=config_json["layer_norm_eps"],
        layer_norm_type=config_json["layer_norm_type"],
        vit_layers=[-2, -9],
        vision_backbone=None,
    )


def read_tensors(
    checkpoint_dir: str, prefix: str, dtype: torch.dtype, exclude: tuple = ()
) -> dict:
    """Read every tensor whose name starts with ``prefix`` and no ``exclude`` prefix."""
    from safetensors import safe_open

    out = {}
    for name in sorted(os.listdir(checkpoint_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix) and not key.startswith(exclude):
                    out[key] = f.get_tensor(key).to(dtype)
    if not out:
        raise ValueError(f"{checkpoint_dir} has no tensor with the prefix {prefix!r}.")
    return out


class MolmoTextReference(nn.Module):
    """The remote ``Molmo`` module with the call contract of the golden helpers.

    ``vllm_neuron.accuracy`` calls ``model(input_ids, past_key_values=...,
    cache_position=..., return_dict=True, use_cache=True)`` and reads
    ``.logits`` and ``.past_key_values``. Without an attention mask, the remote
    module derives the positions of a step from the step's own tokens, so a
    cached decode step would get position 0, and its causal bias would not
    cover the cached keys. This wrapper passes the absolute positions and a
    mask over the cached and the new tokens, as the checkpoint's own
    ``generate_from_batch`` does.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        cache_position: torch.Tensor | None = None,
        return_dict: bool = True,
        use_cache: bool = True,
        **kwargs,
    ):
        del cache_position, return_dict, kwargs
        batch, seq = input_ids.shape
        past = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        position_ids = torch.arange(past, past + seq, dtype=torch.long).expand(
            batch, seq
        )
        attention_mask = torch.ones(batch, past + seq, dtype=torch.bool)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return SimpleNamespace(logits=out.logits, past_key_values=out.attn_key_values)


def load_hf_text_model(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HF reference of the Molmo text decoder, in ``dtype``.

    The signature is the ``model_loader`` contract of
    ``get_cached_reference_goldens``. ``config`` is not used: the module
    config comes from the checkpoint's ``config.json``, as in the remote
    ``MolmoForCausalLM``. The loader reads every ``model.*`` tensor except the
    vision backbone ones and fails on a missing or an extra one.
    """
    config_json = read_config_json(model_checkpoint)
    code_dir = remote_code_dir(model_checkpoint)
    molmo_cls = remote_class("Molmo", code_dir)
    with torch.device("meta"):
        model = molmo_cls(full_molmo_config(config_json, code_dir), init_params=False)
    state = {
        name[len("model.") :]: tensor
        for name, tensor in read_tensors(
            model_checkpoint, "model.", dtype, exclude=(HF_VISION_PREFIX,)
        ).items()
    }
    model.load_state_dict(state, strict=True, assign=True)
    del state
    return MolmoTextReference(model.eval()).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The decoder of Molmo-7B-D-0924 (head_dim 128, 4 KV heads, a QKV bias, an
# intermediate size of 37888, so 18944 columns per SwiGLU branch, RoPE theta
# 1e6, an untied head) with 2 layers, 8 Q heads (hidden size 1024) and a small
# vocabulary. TP 4 gives each rank 2 Q heads and 1 KV head, and a 4736-column
# MLP shard in 2 kernel chunks (4096 and 640), as the checkpoint at TP 4.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_layer_norm": False,
    "auto_map": {
        "AutoConfig": "config_molmo.MolmoConfig",
        "AutoModelForCausalLM": "modeling_molmo.MolmoForCausalLM",
    },
    "clip_qkv": None,
    "embedding_size": 1024,
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 37888,
    "layer_norm_eps": 1e-06,
    "layer_norm_type": "rms",
    "max_position_embeddings": 4096,
    "model_type": "molmo",
    "norm_after": False,
    "num_attention_heads": 8,
    "num_hidden_layers": 2,
    "num_key_value_heads": 4,
    "qkv_bias": True,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
    "use_cache": True,
    "use_position_ids": True,
    "vocab_size": 1024,
    "weight_tying": False,
}


def save_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Save a tiny random checkpoint with the Molmo key layout and return the path.

    The weights are random FP32 tensors, as in the pinned checkpoint. The
    decoder is under ``model.transformer.*``, with the 128 extra embedding
    rows in ``wte.new_embedding``. The checkpoint also holds one vision
    backbone tensor. The text model must skip both. The directory also gets
    the checkpoint's remote code, so that ``AutoConfig`` and the reference
    load from it.
    """
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    code_dir = remote_code_dir()
    for name in REMOTE_CODE_FILES:
        shutil.copyfile(os.path.join(code_dir, name), os.path.join(path, name))

    molmo_cls = remote_class("Molmo", path)
    with torch.device("meta"):
        model = molmo_cls(full_molmo_config(TINY_CONFIG, path), init_params=False)
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, param in model.named_parameters():
        if name.endswith("norm.weight") or name.endswith("ln_f.weight"):
            value = 1.0 + 0.1 * torch.randn(param.shape, generator=generator)
        else:
            value = 0.02 * torch.randn(param.shape, generator=generator)
        tensors[f"model.{name}"] = value.float().contiguous()
    tensors[f"{HF_VISION_PREFIX}image_projector.w1.weight"] = torch.ones(8, 16)

    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(TINY_CONFIG, f, indent=2)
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
