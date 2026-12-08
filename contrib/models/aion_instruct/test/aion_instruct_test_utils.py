# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers of the Aion Instruct contrib tests.

Load this module through ``_local_src.helper("aion_instruct_test_utils")``.
"""

import json
import os

ARCHITECTURE = "AionInstructForCausalLM"

MODEL_ID = "microsoft/Aion-1.0-Instruct-2.3B"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "c29e95f3e7ad3df7f539aba7c362d3f654091563"
# A local snapshot of HF_REVISION. Without it, the tests download HF_REVISION.
CHECKPOINT_ENV = "AION_INSTRUCT_CHECKPOINT_PATH"

# The tensor-parallel degree of the device test: 24 Q heads and 8 KV heads
# give 3 Q heads and 1 KV head per rank.
DEVICE_TP = 8

_SLIDING = "sliding_attention"
_FULL = "full_attention"

# config.json of the checkpoint at HF_REVISION.
PINNED_CONFIG = {
    "architectures": ["AionInstructForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_aion_instruct.AionInstructConfig",
        "AutoModel": "modeling_aion_instruct.AionInstructModel",
        "AutoModelForCausalLM": "modeling_aion_instruct.AionInstructForCausalLM",
    },
    "model_type": "aion_instruct",
    "vocab_size": 200029,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 28,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 32768,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-06,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "pad_token_id": 199999,
    "bos_token_id": 199999,
    "eos_token_id": 200020,
    "layer_types": (
        [_SLIDING] * 2
        + [_FULL] * 3
        + [_SLIDING] * 4
        + [_FULL]
        + [_SLIDING] * 3
        + [_FULL, _SLIDING, _FULL, _FULL]
        + [_SLIDING] * 11
    ),
    "sliding_window": 2048,
    "rope_parameters": {
        "full_attention": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "original_max_position_embeddings": 2048,
            "rope_theta": 32000,
            "rope_type": "yarn",
        },
        "sliding_attention": {"rope_type": "default", "rope_theta": 32000},
    },
    "use_cache": True,
    "dtype": "bfloat16",
    "transformers_version": "5.9.0",
}

# Number of tensors in model.safetensors at HF_REVISION.
NUM_CHECKPOINT_KEYS = 310

# The tensors of one decoder layer in the checkpoint.
LAYER_TENSORS = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)


def checkpoint_keys(num_layers: int = 28, tie_word_embeddings: bool = True) -> set[str]:
    """Return the tensor names of the published checkpoint layout.

    Each decoder layer has 11 tensors, and the model has the embedding and the
    final norm outside the layers. A tied checkpoint has no ``lm_head.weight``.
    """
    keys = {"model.embed_tokens.weight", "model.norm.weight"}
    if not tie_word_embeddings:
        keys.add("lm_head.weight")
    for i in range(num_layers):
        keys |= {f"model.layers.{i}.{n}" for n in LAYER_TENSORS}
    return keys


def pinned_file(name: str) -> str:
    """Return a local path of one file of the checkpoint at HF_REVISION.

    ``AION_INSTRUCT_CHECKPOINT_PATH`` gives a local snapshot. Without it, the
    file is downloaded from the HuggingFace Hub (no weight file is downloaded).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        full = os.path.join(path, name)
        if not os.path.isfile(full):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no {name}. Set it to a local "
                f"snapshot of {MODEL_ID} at revision {HF_REVISION}."
            )
        return full
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=HF_REVISION)


def pinned_config() -> dict:
    """Return config.json of the checkpoint at HF_REVISION as a dict."""
    with open(pinned_file("config.json")) as f:
        return json.load(f)


def pinned_tensor_shapes() -> dict[str, tuple[list[int], str]]:
    """Return ``{name: (shape, dtype)}`` of every tensor of the checkpoint.

    The function reads the safetensors header only: from the local snapshot,
    or with ranged requests to the HuggingFace Hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        from safetensors import safe_open

        result = {}
        with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
            for name in f.keys():
                tensor_slice = f.get_slice(name)
                result[name] = (
                    list(tensor_slice.get_shape()),
                    tensor_slice.get_dtype(),
                )
        return result
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    result = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            result[name] = (list(info.shape), info.dtype)
    return result


def resolve_checkpoint() -> str:
    """Return a local directory with the checkpoint at HF_REVISION.

    ``AION_INSTRUCT_CHECKPOINT_PATH`` points at a local snapshot. Without it,
    download HF_REVISION from the HuggingFace Hub (about 4.6 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set it to a local "
                f"snapshot of {MODEL_ID} at revision {HF_REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def checkpoint_classes(checkpoint: str):
    """Return the checkpoint's own config class and causal LM class.

    The classes come from ``configuration_aion_instruct.py`` and
    ``modeling_aion_instruct.py`` of ``checkpoint`` (the code that the
    ``auto_map`` of config.json names). They are loaded by name, so a config
    class registered with ``AutoConfig`` does not replace them.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_class = get_class_from_dynamic_module(
        PINNED_CONFIG["auto_map"]["AutoConfig"], checkpoint
    )
    model_class = get_class_from_dynamic_module(
        PINNED_CONFIG["auto_map"]["AutoModelForCausalLM"], checkpoint
    )
    return config_class, model_class
