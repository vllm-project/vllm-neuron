# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny random-weight Cohere Compass checkpoints for the CPU tests.

Load this module through ``_local_src.helper("cohere_compass_tiny")``.

The tiny text decoder keeps the layout of the North-Micro checkpoint at a
small size: three sliding layers with M-RoPE and one full layer with NoPE,
the RoPE parameters of the checkpoint (theta 50000, M-RoPE sections
[24, 20, 20], head_dim 128), a parallel-residual LayerNorm layer, a tied LM
head with ``logit_scale`` 0.25, and 2 Q heads and 1 KV head per rank at TP 2
(the North-Micro checkpoint has 2 Q heads and 1 KV head per rank at TP 8). The
sliding window is 256 tokens, so prompts of a few hundred tokens cross it.
The checkpoint also has a one-block vision tower, because the HF class has
one; the text decoder does not load it.
"""

import os

import torch

NUM_LAYERS = 4
SLIDING_WINDOW = 256
VOCAB_SIZE = 1024
MAX_POSITIONS = 16384
LAYER_TYPES = ["sliding_attention"] * 3 + ["full_attention"]


def tiny_config_dict(fusion_config: dict | None = None) -> dict:
    """Return the tiny ``CohereCompassConfig`` keyword arguments."""
    config = {
        "architectures": ["CohereCompassForConditionalGeneration"],
        "text_config": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_norm_eps": 1e-5,
            "logit_scale": 0.25,
            "max_position_embeddings": MAX_POSITIONS,
            "sliding_window": SLIDING_WINDOW,
            "layer_types": list(LAYER_TYPES),
            "rope_parameters": {
                "sliding_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [24, 20, 20],
                    "rope_type": "default",
                    "rope_theta": 50000.0,
                },
                "full_attention": None,
            },
            "hidden_act": "silu",
            "bos_token_id": 2,
            "eos_token_id": 3,
            "pad_token_id": 0,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 512,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0],
        },
        "image_token_id": 1000,
        "video_token_id": 1001,
        "vision_start_token_id": 1002,
        "vision_end_token_id": 1003,
        "tie_word_embeddings": True,
    }
    if fusion_config is not None:
        config["fusion_config"] = fusion_config
    return config


def write_tiny_checkpoint(
    model_dir: str, seed: int = 42, fusion_config: dict | None = None
) -> str:
    """Write a random-weight tiny BF16 checkpoint to ``model_dir``.

    The norms get random weights around 1, so that a norm in the wrong place
    changes the logits. ``fusion_config`` is written into ``config.json`` when
    it is given (the published checkpoint has ``{"patch_embeddings": True}``).
    """
    from transformers import CohereCompassConfig, CohereCompassForConditionalGeneration

    torch.manual_seed(seed)
    model = CohereCompassForConditionalGeneration(
        CohereCompassConfig(**tiny_config_dict())
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    if fusion_config is not None:
        model.config.fusion_config = fusion_config
    os.makedirs(model_dir, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    return model_dir
