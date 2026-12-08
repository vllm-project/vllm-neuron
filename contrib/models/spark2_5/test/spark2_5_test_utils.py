# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Spark2.5 contrib tests.

Two configs are used:

* ``PINNED_CONFIG``, the ``config.json`` of ``XHToken/Spark-X2.5-4B`` at the
  pinned revision, so that the config and weight-map tests need no download,
  and
* ``TINY_CONFIG``, a random-weight model with the same layout, which
  :func:`make_tiny_checkpoint` saves in seconds for the CPU tests.

The reference side is ``spark2_5_reference.py``, an independent torch
transcription of the checkpoint's modeling code. It does not import the code
in ``src/``.
"""

import copy
import json
import os

import torch

MODEL_ID = "XHToken/Spark-X2.5-4B"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "0bcb35678590218655dff3765b9e61c83b35e9c4"
# A local snapshot of HF_REVISION. Without it the tests download HF_REVISION.
CHECKPOINT_ENV = "SPARK2_5_CHECKPOINT_PATH"
ARCHITECTURE = "Spark2_5ForCausalLM"

_LAYER_PATTERN = ["sliding_attention"] * 3 + ["full_attention"]

# ``config.json`` of XHToken/Spark-X2.5-4B at HF_REVISION. Only
# ``transformers_version`` is left out.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_spark.Spark2_5Config",
        "AutoModel": "modeling_spark.Spark2_5Model",
        "AutoModelForCausalLM": "modeling_spark.Spark2_5ForCausalLM",
    },
    "bos_token_id": 0,
    "dtype": "bfloat16",
    "eos_token_id": 1,
    "gate_attn_act_mode": "sigmoid",
    "head_dim": 256,
    "headwise_attn_output_gate": True,
    "hidden_act": "gelu",
    "hidden_size": 2560,
    "initializer_range": 0.01976,
    "intermediate_size": 10240,
    "layer_types": _LAYER_PATTERN * 9,
    "max_position_embeddings": 1048576,
    "mlp_bias": False,
    "model_type": "spark2_5",
    "num_attention_heads": 16,
    "num_hidden_layers": 36,
    "num_key_value_heads": 4,
    "pad_token_id": 2,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
        "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000},
    },
    "sliding_window": 512,
    "tie_word_embeddings": True,
    "use_cache": True,
    "vocab_size": 131072,
}

# A 4-layer model with the Spark2.5 layout: three sliding-window layers, then
# one full-attention layer; GQA with head_dim 256 (4 Q heads and 2 KV heads);
# the head-wise gate; partial RoPE (25%) on the full layer; exact GELU; tied
# embeddings; BF16 weights. The 32-token window is shorter than the CPU
# prompts, so prefill and decode of the sliding layers cross it. The
# vocabulary (512) and the MLP (512) divide by the TP sizes of the CPU tests.
TINY_SLIDING_WINDOW = 32
TINY_CONFIG = {
    **PINNED_CONFIG,
    "hidden_size": 256,
    "intermediate_size": 512,
    "layer_types": list(_LAYER_PATTERN),
    "max_position_embeddings": 4096,
    "num_attention_heads": 4,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "sliding_window": TINY_SLIDING_WINDOW,
    "vocab_size": 512,
    "pad_token_id": 2,
}


def checkpoint_keys(num_layers: int) -> set[str]:
    """Return the tensor names of a Spark2.5 checkpoint with ``num_layers`` layers.

    The LM head is tied to ``model.embedding.weight``, so the checkpoint has
    no ``lm_head.weight``.
    """
    keys = {"model.embedding.weight", "model.norm.weight"}
    for i in range(num_layers):
        prefix = f"model.layers.{i}"
        keys |= {
            f"{prefix}.self_attn.q_k_v_proj.weight",
            f"{prefix}.self_attn.g_proj.weight",
            f"{prefix}.self_attn.out_proj.weight",
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
        }
    return keys


def checkpoint_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    """Return the shape of each checkpoint tensor for ``config``."""
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    q_rows = config["num_attention_heads"] * head_dim
    kv_rows = config["num_key_value_heads"] * head_dim
    inter = config["intermediate_size"]
    shapes = {
        "model.embedding.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    }
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}"
        shapes[f"{prefix}.self_attn.q_k_v_proj.weight"] = (q_rows + 2 * kv_rows, hidden)
        shapes[f"{prefix}.self_attn.g_proj.weight"] = (
            config["num_attention_heads"],
            hidden,
        )
        shapes[f"{prefix}.self_attn.out_proj.weight"] = (hidden, q_rows)
        shapes[f"{prefix}.input_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.mlp.gate_proj.weight"] = (inter, hidden)
        shapes[f"{prefix}.mlp.up_proj.weight"] = (inter, hidden)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (hidden, inter)
    return shapes


def make_tiny_checkpoint(model_dir: str, seed: int = 42) -> str:
    """Save a random-weight BF16 checkpoint with ``TINY_CONFIG`` to ``model_dir``.

    The tensor names and shapes are those of the published checkpoint. The
    norm weights are ``1 + 0.1 * randn``, so a norm that reads the wrong
    weight changes the output. The gate weights are scaled up, so the gate
    values spread over (0, 1) and a wrong gate is visible. The tied
    embedding is ``0.05 * randn``, which keeps the logits of a 256-wide
    hidden state in a few units, as in a trained model.
    """
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, shape in sorted(checkpoint_shapes(TINY_CONFIG).items()):
        if name.endswith("norm.weight"):
            value = 1.0 + 0.1 * torch.randn(shape, generator=generator)
        elif name == "model.embedding.weight":
            value = 0.05 * torch.randn(shape, generator=generator)
        else:
            fan_in = shape[-1]
            value = torch.randn(shape, generator=generator) / fan_in**0.5
            if name.endswith("g_proj.weight"):
                value = 4.0 * value
        tensors[name] = value.to(torch.bfloat16).contiguous()
    os.makedirs(model_dir, exist_ok=True)
    save_file(tensors, os.path.join(model_dir, "model.safetensors"))
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(copy.deepcopy(TINY_CONFIG), f, indent=2)
    return model_dir


def checkpoint_dir() -> str:
    """Return a local directory with the pinned checkpoint.

    ``SPARK2_5_CHECKPOINT_PATH`` points at a local snapshot of HF_REVISION.
    Without it the pinned revision is downloaded (about 8.2 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)
