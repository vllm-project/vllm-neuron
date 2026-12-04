# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers of the Cohere Compass contrib tests.

Load this module through ``_local_src.helper("cohere_compass_test_utils")``.
"""

import json
import os

ARCHITECTURE = "CohereCompassForConditionalGeneration"

MODEL_ID = "CohereLabs/North-Micro-Vision-Instruct"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40"
# A local snapshot of HF_REVISION. Without it, the tests download HF_REVISION.
CHECKPOINT_ENV = "COHERE_COMPASS_CHECKPOINT_PATH"

# The tensor-parallel degree of the device test: 16 Q heads and 8 KV heads
# give 2 Q heads and 1 KV head per rank.
DEVICE_TP = 8

# The text_config of config.json at HF_REVISION (the vision_config is left out,
# because this model does not use it).
PINNED_TEXT_CONFIG = {
    "architectures": None,
    "output_hidden_states": False,
    "return_dict": True,
    "dtype": "bfloat16",
    "chunk_size_feed_forward": 0,
    "is_encoder_decoder": False,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
    "label2id": {"LABEL_0": 0, "LABEL_1": 1},
    "problem_type": None,
    "vocab_size": 262144,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "logit_scale": 0.25,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "hidden_act": "silu",
    "max_position_embeddings": 500000,
    "initializer_range": 0.02,
    "layer_norm_eps": 1e-05,
    "use_cache": True,
    "pad_token_id": 0,
    "bos_token_id": 2,
    "eos_token_id": 255001,
    "tie_word_embeddings": True,
    "rope_parameters": {
        "sliding_attention": {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
            "rope_theta": 50000,
        },
        "full_attention": None,
    },
    "attention_bias": False,
    "attention_dropout": 0.0,
    "sliding_window": 4096,
    "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 7,
    "score_shift_a": None,
    "score_shift_b": None,
    "pooling": None,
    "head_dim": 128,
    "_name_or_path": "",
    "model_type": "cohere_compass_text",
    "output_attentions": False,
}

# The single model.safetensors at HF_REVISION holds 577 tensors: 226 of the
# text decoder (8 in each of the 28 layers, the embedding and the final norm;
# the LM head is tied to the embedding) and 351 of the vision tower.
NUM_CHECKPOINT_TENSORS = 577
NUM_TEXT_TENSORS = 226
TEXT_LAYER_TENSORS = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)


def pinned_file(name: str) -> str:
    """Return a local path of one file of the checkpoint at HF_REVISION.

    ``COHERE_COMPASS_CHECKPOINT_PATH`` gives a local snapshot. Without it, the
    file is downloaded from the HuggingFace Hub.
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


def checkpoint_tensor_shapes() -> dict[str, list[int]]:
    """Return the name and shape of every tensor of the pinned checkpoint.

    Only the safetensors header is read: from the local snapshot of
    ``COHERE_COMPASS_CHECKPOINT_PATH``, or from the Hub by HTTP range request.
    No weight data is downloaded.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        from safetensors import safe_open

        with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
            return {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    shapes = {}
    for file_metadata in metadata.files_metadata.values():
        shapes.update({k: list(v.shape) for k, v in file_metadata.tensors.items()})
    return shapes


def resolve_checkpoint() -> str:
    """Return a local directory with the checkpoint at HF_REVISION.

    ``COHERE_COMPASS_CHECKPOINT_PATH`` points at a local snapshot. Without it,
    download HF_REVISION from the HuggingFace Hub (about 5 GB).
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


def reference_config(checkpoint: str):
    """Return the HF config that the golden reference model loads with.

    The serving dtype is BF16. ``fusion_config`` is removed: with it, each
    ``from_pretrained`` of this model type registers a patch-embedding
    conversion, and the second load in one process (the golden reference
    loads the model in FP32 and then in BF16) raises a conflict with the
    first registration. The fusion changes only the vision patch embedding,
    which a text prompt does not reach
    (``test_tiny_e2e.py::test_reference_config_matches_fused_load``).
    """
    import torch
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint)
    config.torch_dtype = torch.bfloat16
    config.fusion_config = None
    return config
