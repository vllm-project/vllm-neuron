# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny random-weight EXAONE 4.5 checkpoints for the CPU tests.

Load this module through ``_local_src.helper("exaone4_5_tiny")``.

The tiny text decoder keeps the layout of the 33B checkpoint at a small size:
the ``LLLG`` pattern of three sliding layers and one full layer, the llama3
RoPE of the checkpoint, a per-head QK norm, post-norm layers, an untied LM
head, and 5 Q heads and 1 KV head per rank at TP 2 (the 33B checkpoint has 5
Q heads and 1 KV head per rank at TP 8). The sliding window is 256 tokens, so
prompts of a few hundred tokens cross it. The checkpoint also has a one-block
vision tower, because the HF class has one; the text decoder does not load it.
"""

import os

import torch

NUM_LAYERS = 4
SLIDING_WINDOW = 256
VOCAB_SIZE = 1024
MAX_POSITIONS = 16384


def tiny_config_dict() -> dict:
    """Return the tiny ``Exaone4_5_Config`` keyword arguments."""
    return {
        "architectures": ["Exaone4_5_ForConditionalGeneration"],
        "text_config": {
            "model_type": "exaone4",
            "vocab_size": VOCAB_SIZE,
            "hidden_size": 1280,
            "intermediate_size": 2048,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 10,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": MAX_POSITIONS,
            "sliding_window": SLIDING_WINDOW,
            "sliding_window_pattern": "LLLG",
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            "hidden_act": "silu",
            "bos_token_id": 1,
            "eos_token_id": 3,
            "pad_token_id": 0,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
        },
        "vision_config": {
            "model_type": "exaone4_5_vision",
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "num_key_value_heads": 1,
            "out_hidden_size": 1280,
            "fullatt_block_indexes": [0],
            "window_size": 112,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "image_token_id": 67,
        "video_token_id": 68,
        "vision_start_token_id": 73,
        "vision_end_token_id": 74,
        "tie_word_embeddings": False,
    }


def write_tiny_checkpoint(model_dir: str, seed: int = 42) -> str:
    """Write a random-weight tiny BF16 checkpoint to ``model_dir``.

    The norms get random weights around 1, so that a norm in the wrong place
    changes the logits.
    """
    from transformers import Exaone4_5_Config, Exaone4_5_ForConditionalGeneration

    torch.manual_seed(seed)
    model = Exaone4_5_ForConditionalGeneration(Exaone4_5_Config(**tiny_config_dict()))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    os.makedirs(model_dir, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    return model_dir
