# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiniCPM-V 4.7 (text stack) contrib tests.

- The pinned ``config.json`` of ``openbmb/MiniCPM-V-4.7-35B-A3B``, so that the
  config and geometry tests need no download.
- The HF reference of the text stack: ``Qwen3_5MoeForCausalLM`` from
  transformers, which implements the ``qwen3_5_moe_text`` architecture of the
  ``text_config``. The checkpoint keeps the text stack under
  ``model.language_model.``; the loader maps it to ``model.`` and skips the
  vision tower and the merger.
- A random-weight tiny checkpoint in the layout of the real one (the outer
  ``minicpmv4_7`` config, the ``model.language_model.`` prefix, fused expert
  tensors and a vision-tower tensor that the loader must skip). It keeps the
  paths of the real model: GDN layers before and after a gated attention
  layer, two V heads for each K head, QK-norm, partial M-RoPE, a sigmoid
  output gate, top-k MoE with a sigmoid-gated shared expert.
"""

import copy
import json
import os

import torch

MODEL_ID = "openbmb/MiniCPM-V-4.7-35B-A3B"
HF_REVISION = "98e79ba972b586ac6146d3505771ce1467e199ba"
CHECKPOINT_ENV = "MINICPMV4_7_CHECKPOINT"
ARCHITECTURE = "MiniCPMV4_7ForConditionalGeneration"
TEXT_PREFIX = "model.language_model."

# The tensor-parallel degree of the integration test. The text stack has 16
# query heads and 2 KV heads (TP 16: 1 query head, and each KV head on 8
# ranks), 16 GDN key heads and 32 GDN value heads (1 and 2 on each rank), and
# 256 experts (EP 16: 16 experts on each rank with the full intermediate dim
# of 512).
DEVICE_TP = 16

# text_config of MODEL_ID at HF_REVISION, verbatim.
_LAYER_TYPES = [
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
]
PINNED_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "layer_types": _LAYER_TYPES,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_router_logits": False,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "vocab_size": 248144,
    "model_type": "qwen3_5_moe_text",
    "tie_word_embeddings": False,
}

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "dtype": "bfloat16",
    "model_type": "minicpmv4_7",
    "tie_word_embeddings": False,
    "transformers_version": "5.18.0",
    "use_cache": True,
    "text_config": PINNED_TEXT_CONFIG,
    "insert_layer_id": 6,
    "downsample_mode": "16x",
    "mrope_mode": "canvas",
    "vision_config": {
        "attention_dropout": 0.0,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "image_size": 980,
        "intermediate_size": 4304,
        "layer_norm_eps": 1e-06,
        "model_type": "minicpmv4_7_vision",
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 27,
        "patch_size": 14,
    },
    "image_token_id": 248056,
    "video_token_id": 248057,
    "image_start_id": 248078,
    "image_end_id": 248079,
    "slice_start_id": 248088,
    "slice_end_id": 248089,
    "newline_id": 198,
    "version": 4.7,
}

# The tiny checkpoint. At TP 2: 2 query heads and 1 KV head of head_dim 256
# (the head_dim and the M-RoPE sections of the real model, 64 rotary dims),
# 1 GDN key head and 2 GDN value heads of dim 32 (128 conv channels), and 8
# experts with an intermediate dim of 64 (32 on each rank without EP, 4
# experts on each rank with EP). Layers 0, 1 and 3 are GDN layers and layer 2
# is the attention layer.
TINY_TEXT_OVERRIDES = {
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "mtp_num_hidden_layers": 0,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
}
TINY_TP = 2
VISION_TENSOR = "model.vision_tower.patch_embed.weight"


# =============================================================================
# Configs and checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the checkpoint of the integration test.

    ``MINICPMV4_7_CHECKPOINT`` points at a local directory with the pinned
    revision. Without it, download the JSON, tokenizer and safetensors files
    of the pinned revision from the HuggingFace Hub (about 71 GB).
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
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


def write_config(directory: str, text_overrides: dict | None = None) -> str:
    """Write a ``config.json`` in the layout of the pinned one into ``directory``."""
    config = copy.deepcopy(PINNED_CONFIG)
    config["text_config"].update(copy.deepcopy(text_overrides or {}))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def hf_text_config(text_overrides: dict | None = None):
    """Return the transformers ``Qwen3_5MoeTextConfig`` of the pinned text stack."""
    from transformers import Qwen3_5MoeTextConfig

    values = copy.deepcopy(PINNED_TEXT_CONFIG)
    values.update(copy.deepcopy(text_overrides or {}))
    values.pop("model_type")
    return Qwen3_5MoeTextConfig(**values)


def load_text_stack_reference(model_checkpoint, dtype, config=None):
    """Load the text stack of a MiniCPM-V 4.7 checkpoint as ``Qwen3_5MoeForCausalLM``.

    transformers 5.17 has no ``minicpmv4_7`` model class, and the checkpoint
    ships no remote code. The ``text_config`` is a ``qwen3_5_moe_text``
    config, which transformers implements as ``Qwen3_5MoeForCausalLM``. The
    loader maps the checkpoint prefix ``model.language_model.`` to ``model.``.
    The vision-tower and merger tensors are not loaded.

    This is the ``model_loader`` of ``get_cached_reference_goldens``.
    """
    from transformers import AutoConfig, Qwen3_5MoeForCausalLM

    if config is None:
        config = AutoConfig.from_pretrained(model_checkpoint)
    text_config = copy.deepcopy(config.get_text_config())
    text_config._attn_implementation = "sdpa"
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        model_checkpoint,
        config=text_config,
        dtype=dtype,
        key_mapping={r"^model\.language_model\.": "model."},
    )
    model.eval()
    return model


def make_tiny_checkpoint(directory: str, seed: int = 42, **text_overrides) -> str:
    """Save a random-weight tiny checkpoint in BF16 into ``directory``.

    The checkpoint has the outer ``minicpmv4_7`` config and the tensor names
    and layouts of the real checkpoint, plus one vision-tower tensor. The
    ``text_overrides`` change fields of the tiny ``text_config``. The
    ``1 + w`` norms get small random weights and the GDN output norm gets
    weights around 1, so that a missing or a wrong norm weight shows up in
    the outputs. The router weights have a large scale, so that the expert
    choice has clear margins. The other weights have a larger scale than the
    HF init, which gives logits with clear margins.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeForCausalLM

    overrides = {**copy.deepcopy(TINY_TEXT_OVERRIDES), **text_overrides}
    torch.manual_seed(seed)
    model = Qwen3_5MoeForCausalLM(hf_text_config(overrides))
    tensors = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif "norm" in name:
                param.normal_(0.0, 0.1)
            elif name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
            elif name.endswith("dt_bias"):
                param.normal_(0.0, 0.5)
            elif name.endswith("conv1d.weight"):
                param.normal_(0.0, 0.3)
            elif name.endswith("mlp.gate.weight"):
                # Large router logits keep the top-k choice clear of near
                # ties, so that BF16 rounding does not change an expert.
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.05)
            key = (
                name
                if name == "lm_head.weight"
                else TEXT_PREFIX + name[len("model.") :]
            )
            tensors[key] = param.detach().to(torch.bfloat16).contiguous()
    # A tensor of the vision tower, which the text stack must not read.
    tensors[VISION_TENSOR] = torch.zeros(8, 8, dtype=torch.bfloat16)
    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    write_config(directory, overrides)
    return directory
