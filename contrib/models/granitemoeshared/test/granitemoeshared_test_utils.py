# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GraniteMoeShared contrib tests.

- The checkpoint id, the pinned revision and the checkpoint environment
  variable of the integration test.
- The pinned ``config.json`` of ``ibm-research/moe-7b-1b-active-shared-experts``,
  so that the config and mapping tests need no download.
- A random-weight tiny checkpoint with the attention geometry of the reference
  checkpoint (12 Q heads and 4 KV heads of size 128, hidden size 1536), 2
  layers, 8 routed experts (top-2) and a shared expert. Its 4 KV heads give 1
  KV head on each rank at TP 4 (the decode path of the integration test), 2
  at TP 2 and 4 at TP 1. Its vocabulary (509) does not divide by 2 or 4, as
  50257 does not, so the padded LM head path runs.
"""

import json
import os

import torch

MODEL_ID = "ibm-research/moe-7b-1b-active-shared-experts"
HF_REVISION = "6194d7218c3e792b939b535f5640f9c32be9b442"
CHECKPOINT_ENV = "GRANITEMOESHARED_CHECKPOINT_DIR"
ARCHITECTURE = "GraniteMoeSharedForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["GraniteMoeSharedForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0,
    "attention_multiplier": 0.0078125,
    "bos_token_id": 0,
    "embedding_multiplier": 12,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 1536,
    "initializer_range": 0.1,
    "intermediate_size": 512,
    "logits_scaling": 6,
    "max_position_embeddings": 4096,
    "model_type": "granitemoeshared",
    "num_attention_heads": 12,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 40,
    "num_key_value_heads": 4,
    "num_local_experts": 62,
    "output_router_logits": False,
    "pad_token_id": 0,
    "residual_multiplier": 0.22,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000,
    "router_aux_loss_coef": 0.0,
    "shared_intermediate_size": 1024,
    "tie_word_embeddings": True,
    "transformers_version": "4.49.0.dev0",
    "use_cache": True,
    "vocab_size": 50257,
}

# Tensor names of the pinned checkpoint (model.safetensors.index.json of
# MODEL_ID at HF_REVISION, 442 tensors): 2 outside the layers and 11 in each
# of the 40 layers. The LM head is tied to the embedding and is not stored.
PINNED_TOP_LEVEL_TENSORS = ("model.embed_tokens.weight", "model.norm.weight")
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
    "shared_mlp.input_linear.weight",
    "shared_mlp.output_linear.weight",
)
PINNED_NUM_TENSORS = 442


def pinned_checkpoint_names() -> set[str]:
    """Return the 442 tensor names of the pinned checkpoint."""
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
    "shared_intermediate_size": 512,
    "vocab_size": 509,
    "max_position_embeddings": 256,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``GRANITEMOESHARED_CHECKPOINT_DIR`` points at a checkpoint that is already
    on disk. Without it, download the pinned revision from the HuggingFace hub
    (about 25.5 GB of float32 safetensors).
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
    """Return the HF ``GraniteMoeSharedConfig`` of the tiny checkpoint."""
    from transformers import GraniteMoeSharedConfig as HFConfig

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
    """Save a random-weight tiny GraniteMoeShared checkpoint in BF16.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights are normal with a
    standard deviation of 0.05.
    """
    from transformers import GraniteMoeSharedForCausalLM as HFModel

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
