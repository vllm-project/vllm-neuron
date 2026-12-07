# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers of the EXAONE 4.5 contrib tests.

Load this module through ``_local_src.helper("exaone4_5_test_utils")``.
"""

import json
import os

ARCHITECTURE = "Exaone4_5_ForConditionalGeneration"

MODEL_ID = "LGAI-EXAONE/EXAONE-4.5-33B"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "570aa4b15a4f45ba1133072b45f50198f6e3b4fd"
# A local snapshot of HF_REVISION. Without it, the tests download HF_REVISION.
CHECKPOINT_ENV = "EXAONE4_5_CHECKPOINT_PATH"

# The tensor-parallel degree of the device test: 40 Q heads and 8 KV heads
# give 5 Q heads and 1 KV head per rank.
DEVICE_TP = 8

# The text_config of config.json at HF_REVISION (the vision_config is left out,
# because this model does not use it).
PINNED_TEXT_CONFIG = {
    "_num_mtp_layers": 1,
    "architectures": ["Exaone4ForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "dtype": "bfloat16",
    "eos_token_id": 53,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 27392,
    "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 16,
    "max_position_embeddings": 262144,
    "num_nextn_predict_layers": 1,
    "mtp_loss_scaling_factor": 0.05,
    "mtp_share_layers": True,
    "model_type": "exaone4_5_text",
    "num_attention_heads": 40,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "factor": 16.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_theta": 1000000.0,
        "rope_type": "llama3",
    },
    "sliding_window": 4096,
    "sliding_window_pattern": "LLLG",
    "use_cache": True,
    "vocab_size": 153600,
}

# Number of tensors in model.safetensors.index.json at HF_REVISION.
NUM_CHECKPOINT_KEYS = 1064


def checkpoint_keys(num_layers: int = 64, num_vision_blocks: int = 28) -> set[str]:
    """Return the tensor names of the published checkpoint layout.

    The text decoder has 11 tensors in each layer and 3 outside the layers.
    The vision tower has 12 tensors in each block and 6 outside the blocks,
    and the multi-token-prediction head has one decoder layer and 4 more
    tensors.
    """
    layer_names = (
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "post_attention_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.k_norm.weight",
        "self_attn.k_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.q_proj.weight",
        "self_attn.v_proj.weight",
    )
    keys = {
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    for i in range(num_layers):
        keys |= {f"model.language_model.layers.{i}.{n}" for n in layer_names}
    block_names = (
        "attn.proj.bias",
        "attn.proj.weight",
        "attn.qkv.bias",
        "attn.qkv.weight",
        "mlp.down_proj.bias",
        "mlp.down_proj.weight",
        "mlp.gate_proj.bias",
        "mlp.gate_proj.weight",
        "mlp.up_proj.bias",
        "mlp.up_proj.weight",
        "norm1.weight",
        "norm2.weight",
    )
    for i in range(num_vision_blocks):
        keys |= {f"model.visual.blocks.{i}.{n}" for n in block_names}
    keys |= {
        "model.visual.merger.ln_q.weight",
        "model.visual.merger.mlp.0.bias",
        "model.visual.merger.mlp.0.weight",
        "model.visual.merger.mlp.2.bias",
        "model.visual.merger.mlp.2.weight",
        "model.visual.patch_embed.proj.weight",
    }
    keys |= {f"mtp.layers.0.{n}" for n in layer_names}
    keys |= {
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }
    return keys


def pinned_file(name: str) -> str:
    """Return a local path of one file of the checkpoint at HF_REVISION.

    ``EXAONE4_5_CHECKPOINT_PATH`` gives a local snapshot. Without it, the file
    is downloaded from the HuggingFace Hub (no weight file is downloaded).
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


def resolve_checkpoint() -> str:
    """Return a local directory with the checkpoint at HF_REVISION.

    ``EXAONE4_5_CHECKPOINT_PATH`` points at a local snapshot. Without it,
    download HF_REVISION from the HuggingFace Hub (about 69 GB).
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
