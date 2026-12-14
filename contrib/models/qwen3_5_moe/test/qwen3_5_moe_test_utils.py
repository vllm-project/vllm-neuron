# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Qwen3.5 MoE (text model) contrib tests.

- The pinned ``config.json`` of ``Qwen/Qwen3.5-35B-A3B``, so that the config
  and geometry tests need no download.
- The HF reference of the text model: ``Qwen3_5MoeForCausalLM`` from
  transformers, which implements the ``qwen3_5_moe_text`` architecture of the
  ``text_config``. The checkpoint keeps the text model under
  ``model.language_model.``; the loader maps it to ``model.`` and skips the
  vision tower and the MTP head.
- A random-weight tiny checkpoint in the layout of the real one (the outer
  ``qwen3_5_moe`` config, the ``model.language_model.`` prefix, fused expert
  tensors, and a vision-tower and an MTP tensor that the loader must skip).
  It keeps the paths of the real model: GDN layers before and after a gated
  attention layer, two V heads for each K head, QK-norm, partial M-RoPE, a
  sigmoid output gate, top-k MoE with a sigmoid-gated shared expert.
"""

import copy
import json
import os

import torch

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
HF_REVISION = "2508b2437e382c605eb0fc52b83f5545960f6b4a"
CHECKPOINT_ENV = "QWEN3_5_MOE_CHECKPOINT"
ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
TEXT_PREFIX = "model.language_model."

# The tensor-parallel degree of the integration test. The text model has 16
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
    "dtype": "bfloat16",
    "eos_token_id": 248044,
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
    "max_position_embeddings": 262144,
    "mlp_only_layers": [],
    "model_type": "qwen3_5_moe_text",
    "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "use_cache": True,
    "vocab_size": 248320,
    "mamba_ssm_dtype": "float32",
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
}

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "image_token_id": 248056,
    "model_type": "qwen3_5_moe",
    "text_config": PINNED_TEXT_CONFIG,
    "tie_word_embeddings": False,
    "transformers_version": "4.57.0.dev0",
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_5_moe",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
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
}
TINY_TP = 2
# Tensors of the vision tower and of the MTP head, which the text model must
# not read.
SKIPPED_TENSORS = ("model.visual.patch_embed.proj.weight", "mtp.fc.weight")


# =============================================================================
# Configs and checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the checkpoint of the integration test.

    ``QWEN3_5_MOE_CHECKPOINT`` points at a local directory with the pinned
    revision. Without it, download the JSON, tokenizer and safetensors files
    of the pinned revision from the HuggingFace Hub (about 72 GB).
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
    """Return the transformers ``Qwen3_5MoeTextConfig`` of the pinned text model."""
    from transformers import Qwen3_5MoeTextConfig

    values = copy.deepcopy(PINNED_TEXT_CONFIG)
    values.update(copy.deepcopy(text_overrides or {}))
    values.pop("model_type")
    return Qwen3_5MoeTextConfig(**values)


def load_text_stack_reference(model_checkpoint, dtype, config=None):
    """Load the text model of a Qwen3.5 MoE checkpoint as ``Qwen3_5MoeForCausalLM``.

    The ``text_config`` is a ``qwen3_5_moe_text`` config, which transformers
    implements as ``Qwen3_5MoeForCausalLM``. The loader maps the checkpoint
    prefix ``model.language_model.`` to ``model.``. The vision-tower and MTP
    tensors are not loaded. The weights load directly in ``dtype``, so the
    FP32 reference keeps the FP32 tensors of the checkpoint (``A_log`` and
    the GDN output norm) at full precision.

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

    The checkpoint has the outer ``qwen3_5_moe`` config and the tensor names
    and layouts of the real checkpoint, plus one vision-tower tensor and one
    MTP tensor. ``A_log`` and the GDN output norm weight are FP32, as in the
    real checkpoint. The ``text_overrides`` change fields of the tiny
    ``text_config``. The ``1 + w`` norms get small random weights and the GDN
    output norm gets weights around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The router weights have a large scale, so
    that the expert choice has clear margins. The other weights have a larger
    scale than the HF init, which gives logits with clear margins.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeForCausalLM

    overrides = {**copy.deepcopy(TINY_TEXT_OVERRIDES), **text_overrides}
    torch.manual_seed(seed)
    model = Qwen3_5MoeForCausalLM(hf_text_config(overrides))
    tensors = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            dtype = torch.bfloat16
            if name.endswith("linear_attn.norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
                dtype = torch.float32
            elif "norm" in name:
                param.normal_(0.0, 0.1)
            elif name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
                dtype = torch.float32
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
            tensors[key] = param.detach().to(dtype).contiguous()
    for key in SKIPPED_TENSORS:
        tensors[key] = torch.zeros(8, 8, dtype=torch.bfloat16)
    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    write_config(directory, overrides)
    return directory
