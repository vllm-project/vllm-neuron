# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the SmolVLM contrib tests.

The HuggingFace reference side uses the built-in ``transformers`` SmolVLM
classes and does not import the code in ``src/``. The Neuron side builds the
classes in ``src/`` through ``_local_src``.

Two configs are used:

* ``REAL_CONFIG``, the ``config.json`` of
  ``HuggingFaceTB/SmolVLM2-2.2B-Instruct`` at the pinned revision, so that the
  config, RoPE and weight-map tests need no download (the checkpoint stores
  about 9 GB of FP32 weights), and
* ``TINY_CONFIG``, a random-weight model with the same layout, which
  :func:`make_tiny_checkpoint` saves in seconds for the CPU end-to-end test.
"""

import copy

import torch

from _local_src import src_module

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
HF_REVISION = "be92141c8d0ceb98596a923c308ac2bbb4a7c466"
CHECKPOINT_ENV = "SMOLVLM_CHECKPOINT_PATH"
ARCHITECTURE = "SmolVLMForConditionalGeneration"

# ``config.json`` of HuggingFaceTB/SmolVLM2-2.2B-Instruct at HF_REVISION. The
# keys that transformers does not read for this architecture
# (``_name_or_path``, the text config's ``perceiver_config``,
# ``transformers.js_config`` and training flags) are left out. The text
# config sets no ``num_attention_heads`` or ``num_key_value_heads``, so the
# Llama defaults apply: 32 query heads and 32 KV heads.
REAL_CONFIG = {
    "architectures": [ARCHITECTURE],
    "image_token_id": 49190,
    "model_type": "smolvlm",
    "pad_token_id": 128002,
    "scale_factor": 3,
    "text_config": {
        "architectures": ["VLlama3ForCausalLM"],
        "head_dim": 64,
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "max_position_embeddings": 8192,
        "model_type": "llama",
        "num_hidden_layers": 24,
        "pad_token_id": 2,
        "rms_norm_eps": 1e-05,
        "rope_theta": 130000,
        "torch_dtype": "bfloat16",
        "vocab_size": 49280,
    },
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
    "use_cache": False,
    "vision_config": {
        "image_size": 384,
        "intermediate_size": 4304,
        "max_image_size": {"longest_edge": 384},
        "model_type": "smolvlm_vision",
        "num_hidden_layers": 27,
        "patch_size": 14,
        "size": {"longest_edge": 1920},
        "tie_word_embeddings": False,
    },
    "vocab_size": 49280,
}

# A 2-layer text decoder with the SmolVLM2 layout: multi-head attention (as
# many KV heads as query heads, 4 of each) with head_dim 64, the default RoPE
# with theta 130000, a separate (untied) LM head and FP32 weights. The vision
# tower is the smallest the HF class builds (one 28 x 28 tile of 4 patches);
# the Neuron model does not load it. The vocabulary (512) divides by the TP
# size of the CPU test.
TINY_CONFIG = {
    **REAL_CONFIG,
    "image_token_id": 500,
    "scale_factor": 2,
    "text_config": {
        **REAL_CONFIG["text_config"],
        "hidden_size": 256,
        # A wider init than the HF default (0.02) gives logits that spread
        # over several units, so the greedy tokens change from step to step.
        "initializer_range": 0.08,
        "intermediate_size": 512,
        "max_position_embeddings": 512,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 4,
        "vocab_size": 512,
    },
    "vision_config": {
        "hidden_size": 32,
        "image_size": 28,
        "intermediate_size": 64,
        "model_type": "smolvlm_vision",
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "patch_size": 14,
    },
    "pad_token_id": 2,
    "vocab_size": 512,
}


def hf_config_from_dict(config_dict: dict):
    """Build the transformers ``SmolVLMConfig`` the way ``from_pretrained`` does.

    transformers 5 moves the text config's ``rope_theta`` into its
    ``rope_parameters`` dict, as it does for the checkpoint's ``config.json``.
    """
    from transformers import SmolVLMConfig

    return SmolVLMConfig.from_dict(copy.deepcopy(config_dict))


def src_config(hf_config):
    """Return the ``src/`` config for ``hf_config``."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    SmolVLMConfig = src_module("config").SmolVLMConfig
    return SmolVLMConfig.from_configs(hf_config, NeuronConfig())


def make_tiny_checkpoint(model_dir: str, seed: int = 42) -> str:
    """Save a random-weight FP32 checkpoint with ``TINY_CONFIG`` to ``model_dir``.

    The HF init sets every RMSNorm weight to one, so they are replaced with
    ``1 + 0.1 * randn``: a norm that reads the wrong weight changes the
    output. The weights stay FP32, as in the real checkpoint, so the load path
    casts them to the BF16 served dtype.
    """
    from transformers import SmolVLMForConditionalGeneration as HFSmolVLM

    torch.manual_seed(seed)
    model = HFSmolVLM(hf_config_from_dict(TINY_CONFIG))
    with torch.no_grad():
        for name, param in model.model.text_model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    model.to(torch.float32).save_pretrained(model_dir)
    return model_dir
