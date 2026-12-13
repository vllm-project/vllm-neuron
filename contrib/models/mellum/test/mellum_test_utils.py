# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers of the Mellum contrib tests.

Load this module through ``_local_src.helper("mellum_test_utils")``.
"""

import os

ARCHITECTURE = "MellumForCausalLM"

MODEL_ID = "JetBrains/Mellum2.1-12B-A2.5B-Thinking"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "92ddae9fc7665e9f801d141d2e5a6b2caf2460c4"
# A local snapshot of HF_REVISION. Without it, the tests download HF_REVISION.
CHECKPOINT_ENV = "MELLUM_CHECKPOINT_PATH"

# The tensor-parallel degree of the device test. Expert parallelism runs over
# the same 16 ranks.
DEVICE_TP = 16

# config.json of JetBrains/Mellum2.1-12B-A2.5B-Thinking at HF_REVISION.
PINNED_CONFIG = {
    "architectures": ["MellumForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "dtype": "bfloat16",
    "eos_token_id": 28,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2304,
    "initializer_range": 0.02,
    "intermediate_size": 7168,
    "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 7,
    "mlp_layer_types": ["sparse"] * 28,
    "max_position_embeddings": 131072,
    "max_window_layers": 0,
    "model_type": "mellum",
    "moe_intermediate_size": 896,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "output_router_logits": False,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "full_attention": {
            "rope_type": "yarn",
            "rope_theta": 500000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 8192,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.2772588722239782,
        },
        "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
    },
    "router_aux_loss_coef": 0.001,
    "sliding_window": 1024,
    "tie_word_embeddings": False,
    "transformers_version": "5.8.1",
    "use_cache": True,
    "vocab_size": 98304,
    "use_sliding_window": True,
}

# Number of tensors in model.safetensors.index.json at HF_REVISION: 3 for the
# embedding, the final norm and the LM head, and for each of the 28 layers 9
# attention and norm tensors plus 3 tensors for each of the 64 experts.
NUM_CHECKPOINT_KEYS = 3 + 28 * (9 + 3 * 64)


def checkpoint_keys(num_layers: int, num_experts: int) -> set[str]:
    """Return the tensor names of the published checkpoint layout.

    Each expert has its own ``gate_proj``, ``up_proj`` and ``down_proj``
    tensor, and the router is ``mlp.gate``.
    """
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys |= {
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.mlp.gate.weight",
        }
        for e in range(num_experts):
            keys |= {
                f"{p}.mlp.experts.{e}.{proj}.weight"
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
    return keys


def hf_config(**overrides):
    """Return the pinned config as a transformers ``MellumConfig``."""
    from transformers import MellumConfig

    cfg = dict(PINNED_CONFIG)
    cfg.update(overrides)
    return MellumConfig(**cfg)


def resolve_checkpoint() -> str:
    """Return a local directory with the checkpoint at HF_REVISION.

    ``MELLUM_CHECKPOINT_PATH`` points at a local snapshot. Without it, download
    HF_REVISION from the HuggingFace Hub (about 24 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} is not a directory. Set it to a "
                f"local snapshot of {MODEL_ID} at revision {HF_REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)
