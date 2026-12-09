# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny random-weight Aion Instruct checkpoints for the CPU tests.

Load this module through ``_local_src.helper("aion_instruct_tiny")``.

The tiny decoder keeps the layout of the 2.3B checkpoint at a small size:
sliding-window and full-attention layers in an uneven order, YaRN on the
full-attention layers and the default RoPE on the sliding layers, a per-head
QK norm, a tied LM head, and 3 Q heads and 1 KV head per rank at TP 2 (the
2.3B checkpoint has 3 Q heads and 1 KV head per rank at TP 8). The vocabulary
size is odd, so the vocabulary pads at TP 2, as 200,029 pads at TP 8. The
sliding window is 256 tokens, so prompts of a few hundred tokens cross it.
config.json keeps the ``auto_map`` of the checkpoint, without its code files.
"""

import copy
import json
import os

import torch

NUM_LAYERS = 4
SLIDING_WINDOW = 256
VOCAB_SIZE = 1031
MAX_POSITIONS = 4096
LAYER_TYPES = [
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
]

_CONFIG = {
    "architectures": ["AionInstructForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_aion_instruct.AionInstructConfig",
        "AutoModel": "modeling_aion_instruct.AionInstructModel",
        "AutoModelForCausalLM": "modeling_aion_instruct.AionInstructForCausalLM",
    },
    "model_type": "aion_instruct",
    "vocab_size": VOCAB_SIZE,
    "hidden_size": 768,
    "intermediate_size": 1536,
    "num_hidden_layers": NUM_LAYERS,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": MAX_POSITIONS,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-06,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "layer_types": LAYER_TYPES,
    "sliding_window": SLIDING_WINDOW,
    # YaRN with factor 16 over 256 original positions: the 4,096 positions of
    # the tiny model are 16x the original length, as 32,768 are 16x 2,048.
    "rope_parameters": {
        "full_attention": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "original_max_position_embeddings": 256,
            "rope_theta": 32000,
            "rope_type": "yarn",
        },
        "sliding_attention": {"rope_type": "default", "rope_theta": 32000},
    },
    "use_cache": True,
    "dtype": "bfloat16",
}


def tiny_config_dict() -> dict:
    """Return the tiny config.json as a dict."""
    return copy.deepcopy(_CONFIG)


def random_weights(module: torch.nn.Module, seed: int) -> None:
    """Give ``module`` seeded random weights.

    The norms get weights around 1, so that a norm in the wrong place changes
    the output. The other weights are small, so that the logits stay in a
    normal range.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            noise = torch.randn(param.shape, generator=gen)
            if "norm" in name:
                param.copy_(1.0 + 0.1 * noise)
            else:
                param.copy_(0.05 * noise)


def write_tiny_checkpoint(model_dir: str, reference, seed: int = 42) -> str:
    """Write a random-weight tiny BF16 checkpoint to ``model_dir``.

    Args:
        model_dir: The output directory.
        reference: The ``aion_instruct_reference`` helper module.
        seed: The seed of the weights.
    """
    from safetensors.torch import save_file

    config = tiny_config_dict()
    model = reference.build_reference(config)
    random_weights(model, seed)
    state = {
        name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    os.makedirs(model_dir, exist_ok=True)
    save_file(
        state, os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"}
    )
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return model_dir
