# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GraniteMoe contrib tests.

- The checkpoint id, the pinned revision and the checkpoint environment
  variable of the integration test.
- The pinned ``config.json`` of ``ibm-granite/granite-3.0-1b-a400m-base``, so
  that the config and mapping tests need no download.
- A random-weight tiny checkpoint with the attention geometry of the reference
  checkpoint (16 Q heads and 8 KV heads of size 64, hidden size 1024), 2
  layers and 8 experts (top-2). Its 8 KV heads give 2 KV heads on each rank at
  TP 4 (the decode path of the integration test), 4 at TP 2 and 8 at TP 1.
"""

import json
import os

import torch

MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-base"
HF_REVISION = "d91cbed802d85eb1b32374623331f6ab2b37403a"
CHECKPOINT_ENV = "GRANITEMOE_CHECKPOINT_DIR"
ARCHITECTURE = "GraniteMoeForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["GraniteMoeForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_multiplier": 0.015625,
    "bos_token_id": 0,
    "embedding_multiplier": 12.0,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 512,
    "logits_scaling": 6.0,
    "max_position_embeddings": 4096,
    "model_type": "granitemoe",
    "num_attention_heads": 16,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "num_local_experts": 32,
    "output_router_logits": False,
    "pad_token_id": 0,
    "residual_multiplier": 0.22,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 10000,
    "router_aux_loss_coef": 0.001,
    "tie_word_embeddings": True,
    "transformers_version": "4.45.0.dev0",
    "use_cache": True,
    "vocab_size": 49152,
}

# Tensor names of the pinned checkpoint (model.safetensors.index.json of
# MODEL_ID at HF_REVISION, 219 tensors): 3 outside the layers and 9 in each of
# the 24 layers. The checkpoint stores lm_head.weight, but the config ties the
# LM head to the embedding, so the model loads model.embed_tokens.weight for it
# (as HF does) and does not read lm_head.weight.
PINNED_TOP_LEVEL_TENSORS = (
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.norm.weight",
)
PINNED_LAYER_TENSORS = (
    "block_sparse_moe.input_linear.weight",
    "block_sparse_moe.output_linear.weight",
    "block_sparse_moe.router.layer.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)
PINNED_NUM_TENSORS = 219
PINNED_UNUSED_TENSORS = {"lm_head.weight"}


def pinned_checkpoint_names() -> set[str]:
    """Return the 219 tensor names of the pinned checkpoint."""
    names = set(PINNED_TOP_LEVEL_TENSORS)
    for layer in range(PINNED_CONFIG["num_hidden_layers"]):
        names.update(f"model.layers.{layer}.{n}" for n in PINNED_LAYER_TENSORS)
    return names


def checkpoint_names(checkpoint: str) -> set[str]:
    """Return the tensor names of the safetensors files in a checkpoint directory."""
    from pathlib import Path

    from safetensors import safe_open

    names = set()
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            names.update(f.keys())
    return names


TINY_OVERRIDES = {
    "num_hidden_layers": 2,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 256,
    "vocab_size": 512,
    "max_position_embeddings": 256,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``GRANITEMOE_CHECKPOINT_DIR`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the Hugging Face Hub
    (about 5.5 GB of float32 safetensors, plus the tokenizer).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a directory with the checkpoint."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def tiny_hf_config(**overrides):
    """Return the HF ``GraniteMoeConfig`` of the tiny checkpoint."""
    from transformers import GraniteMoeConfig as HFConfig

    values = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("architectures", "model_type", "transformers_version")
    }
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFConfig(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny GraniteMoe checkpoint in BF16.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights are normal with a
    standard deviation of 0.05.
    """
    from transformers import GraniteMoeForCausalLM as HFModel

    torch.manual_seed(seed)
    model = HFModel(tiny_hf_config(**overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.normal_(0.0, 0.05)
    model.to(torch.bfloat16).save_pretrained(directory)
    return directory
