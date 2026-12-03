# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Qwen3-Next contrib tests.

- The pinned ``config.json`` of ``Qwen/Qwen3-Coder-Next``, so that the config
  and geometry tests need no download.
- The HF reference: ``Qwen3NextForCausalLM`` from transformers.
- The checkpoint tensor names of the real model, built from the HF model on
  the meta device: transformers keeps the routed experts as fused 3-D
  tensors, and the checkpoint stores one ``gate_proj``, ``up_proj`` and
  ``down_proj`` tensor for each expert.
- A random-weight tiny checkpoint in the layout of the real one. It keeps the
  paths of the real model: GDN layers before and after a gated attention
  layer, two value heads for each key head (``in_proj_qkvz`` and
  ``in_proj_ba`` grouped by key head), QK-norm, partial RoPE, a sigmoid output
  gate, top-k MoE with per-expert tensors and a sigmoid-gated shared expert.
"""

import copy
import json
import os
import re

import torch

MODEL_ID = "Qwen/Qwen3-Coder-Next"
HF_REVISION = "a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb"
CHECKPOINT_ENV = "QWEN3_NEXT_CHECKPOINT"
ARCHITECTURE = "Qwen3NextForCausalLM"

# The tensor-parallel degree of the integration test. The model has 16 query
# heads and 2 KV heads (TP 16: 1 query head, and each KV head on 8 ranks), 16
# GDN key heads and 32 GDN value heads (1 and 2 on each rank), and 512
# experts (EP 16: 32 experts on each rank with the full intermediate dim of
# 512).
DEVICE_TP = 16
# The Logical NeuronCore degree of the integration test.
DEVICE_LNC = 2

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_bias": False,
    "attention_dropout": 0,
    "bos_token_id": 151643,
    "decoder_sparse_step": 1,
    "eos_token_id": 151645,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 5120,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "mlp_only_layers": [],
    "model_type": "qwen3_next",
    "moe_intermediate_size": 512,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "output_router_logits": False,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 5000000,
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.57.0.dev0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

# The tiny checkpoint. At TP 2: 2 query heads and 1 KV head of head_dim 256
# (the head_dim and the partial RoPE of the real model, 64 rotary dims), 1
# GDN key head and 2 GDN value heads of dim 32 (128 conv channels), and 8
# experts with an intermediate dim of 128 (64 on each rank without EP; 4
# experts with the full 128 on each rank with EP, which takes the MoE kernel
# paths). The hidden size of 512 is the smallest that the moe_cte kernel
# takes (it reads the hidden dim in tiles of 512). Layers 0, 1 and 3 are GDN
# layers and layer 2 is the attention layer.
TINY_OVERRIDES = {
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "full_attention_interval": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 64,
    "intermediate_size": 256,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    # Special token ids inside the tiny vocabulary.
    "bos_token_id": 1,
    "eos_token_id": 2,
}
TINY_LAYER_TYPES = [
    "linear_attention",
    "linear_attention",
    "full_attention",
    "linear_attention",
]
TINY_TP = 2


# =============================================================================
# Configs and checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the checkpoint of the integration test.

    ``QWEN3_NEXT_CHECKPOINT`` points at a local directory with the pinned
    revision. Without it, download the JSON, tokenizer and safetensors files
    of the pinned revision from the HuggingFace Hub (about 160 GB).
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


def config_dict(**overrides) -> dict:
    """Return the pinned ``config.json`` with ``overrides`` applied."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(copy.deepcopy(overrides))
    return config


def write_config(directory: str, **overrides) -> str:
    """Write a ``config.json`` in the layout of the pinned one into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict(**overrides), f, indent=2)
    return directory


def tiny_overrides(**overrides) -> dict:
    """Return the overrides of the tiny checkpoint, with the tiny layer types."""
    values = {**copy.deepcopy(TINY_OVERRIDES), **copy.deepcopy(overrides)}
    values.setdefault("layer_types", list(TINY_LAYER_TYPES))
    return values


def hf_config(**overrides):
    """Return the transformers ``Qwen3NextConfig`` of the pinned config.json."""
    from transformers import Qwen3NextConfig

    values = config_dict(**overrides)
    for key in ("architectures", "model_type", "transformers_version"):
        values.pop(key)
    return Qwen3NextConfig(**values)


_FUSED_EXPERT = re.compile(r"^(.*\.mlp\.experts)\.(gate_up_proj|down_proj)$")


def checkpoint_tensors(hf_state: dict, num_experts: int) -> dict:
    """Return the checkpoint tensors of an HF ``Qwen3NextForCausalLM`` state dict.

    transformers keeps the routed experts of a layer in two fused tensors,
    ``experts.gate_up_proj`` ``[E, 2 * I, H]`` and ``experts.down_proj``
    ``[E, H, I]``. The checkpoint stores ``experts.<e>.gate_proj.weight``
    ``[I, H]``, ``experts.<e>.up_proj.weight`` ``[I, H]`` and
    ``experts.<e>.down_proj.weight`` ``[H, I]``. The other tensors keep their
    names.
    """
    out = {}
    for name, tensor in hf_state.items():
        match = _FUSED_EXPERT.match(name)
        if match is None:
            out[name] = tensor
            continue
        prefix, kind = match.groups()
        for expert in range(num_experts):
            if kind == "down_proj":
                out[f"{prefix}.{expert}.down_proj.weight"] = tensor[expert]
                continue
            gate, up = tensor[expert].chunk(2, dim=0)
            out[f"{prefix}.{expert}.gate_proj.weight"] = gate
            out[f"{prefix}.{expert}.up_proj.weight"] = up
    return out


def checkpoint_tensor_names(**overrides) -> set[str]:
    """Return the tensor names of the checkpoint, from the HF model on meta."""
    from transformers import Qwen3NextForCausalLM

    config = hf_config(**overrides)
    with torch.device("meta"):
        model = Qwen3NextForCausalLM(config)
    return set(checkpoint_tensors(model.state_dict(), config.num_experts))


def load_reference(model_checkpoint, dtype, config=None):
    """Load a Qwen3-Next checkpoint as the transformers ``Qwen3NextForCausalLM``."""
    from transformers import Qwen3NextForCausalLM

    model = Qwen3NextForCausalLM.from_pretrained(
        model_checkpoint, config=config, dtype=dtype, attn_implementation="sdpa"
    )
    model.eval()
    return model


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny checkpoint in BF16 into ``directory``.

    The checkpoint has the tensor names and layouts of the real checkpoint.
    The ``overrides`` change fields of the tiny config. The ``1 + w`` norms
    get small random weights and the GDN output norm gets weights around 1,
    so that a missing or a wrong norm weight shows up in the outputs. The
    router weights have a large scale, so that the expert choice has clear
    margins. The other weights have a larger scale than the HF init, which
    gives logits with clear margins.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3NextForCausalLM

    values = tiny_overrides(**overrides)
    config = hf_config(**values)
    torch.manual_seed(seed)
    model = Qwen3NextForCausalLM(config)
    state = {}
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
            state[name] = param.detach().to(torch.bfloat16)
    tensors = {
        name: tensor.contiguous()
        for name, tensor in checkpoint_tensors(state, config.num_experts).items()
    }
    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    write_config(directory, **values)
    return directory
