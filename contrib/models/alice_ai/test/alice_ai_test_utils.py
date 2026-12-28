# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the AliceAI contrib tests.

- The pinned ``config.json`` of ``yandex/AliceAI-Foundation-80B-A3B-Base``
  and the checkpoint key layout and tensor shapes of its first linear
  attention layer and first full attention layer, so that the config and
  loading tests need no download.
- A random-weight tiny checkpoint in the HF key layout that keeps the AliceAI
  paths: two blocks of four layers (three KDA layers and one gated full
  attention layer each), two query heads over one KV head, four KDA heads,
  top-2 routing over eight experts with a correction bias, and a shared
  expert. Its config loads through ``configuration_alice_ai.py`` with
  ``trust_remote_code=True``, as the real checkpoint does.
"""

import json
import math
import os
import shutil
from pathlib import Path

import torch

MODEL_ID = "yandex/AliceAI-Foundation-80B-A3B-Base"
HF_REVISION = "6feae06f7971c4e3c739c9630f3d22a058030643"
ARCHITECTURE = "AliceAIForCausalLM"

# The tensor-parallel degree and the Logical NeuronCore degree of the
# integration test. AliceAI has 16 query heads, 2 KV heads and 32 KDA heads:
# TP 16 gives 1 query head, a copy of its KV head and 2 KDA heads on each
# rank, and 32 of the 512 experts. vLLM needs a TP size that divides the 16
# query heads. At LNC 2 each rank has 24 GiB of HBM for its 10.1 GB of
# weights.
DEVICE_TP = 16
DEVICE_LNC = 2

_LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["AliceAIForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "auto_map": {
        "AutoConfig": "configuration_alice_ai.AliceAIConfig",
        "AutoModelForCausalLM": "modeling_alice_ai.AliceAIForCausalLM",
    },
    "block_attn_res_block_size": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "kda_allow_negative_eigenvalues": False,
    "layer_types": _LAYER_TYPES * 12,
    "eos_token_id": 2,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 32,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "model_type": "alice_ai",
    "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "num_attention_heads": 16,
    "number_of_conv_states": 3,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "output_router_logits": False,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "router_bias_correction": True,
    "router_score_function": "sigmoid",
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": False,
    "transformers_version": "5.16.1",
    "use_cache": True,
    "vocab_size": 129024,
}

# Tensor shapes of the checkpoint at HF_REVISION (safetensors headers of
# model-00001 and model-00003): the global tensors, layer 0 (KDA) and layer 3
# (full attention). Every tensor is bfloat16. Layers after 0 also have
# ``attn_res_proj.weight`` [1, 2048] and ``attn_res_norm_weight`` [2048].
PINNED_GLOBAL_SHAPES = {
    "model.embed_tokens.weight": (129024, 2048),
    "lm_head.weight": (129024, 2048),
    "model.norm.weight": (2048,),
    "model.attnres_final.res_proj.weight": (1, 2048),
    "model.attnres_final.res_norm_weight": (2048,),
}
PINNED_MLP_SHAPES = {
    "input_layernorm.weight": (2048,),
    "post_attention_layernorm.weight": (2048,),
    "mlp_res_proj.weight": (1, 2048),
    "mlp_res_norm_weight": (2048,),
    "mlp.gate.weight": (512, 2048),
    "mlp.gate.e_score_correction_bias": (512,),
    "mlp.experts.gate_up_proj": (512, 1024, 2048),
    "mlp.experts.down_proj": (512, 2048, 512),
    "mlp.shared_expert.gate_proj.weight": (512, 2048),
    "mlp.shared_expert.up_proj.weight": (512, 2048),
    "mlp.shared_expert.down_proj.weight": (2048, 512),
    "mlp.shared_expert_gate.weight": (1, 2048),
}
PINNED_KDA_SHAPES = {
    "linear_attn.q_proj.weight": (4096, 2048),
    "linear_attn.k_proj.weight": (4096, 2048),
    "linear_attn.v_proj.weight": (4096, 2048),
    "linear_attn.q_conv1d.weight": (4096, 1, 4),
    "linear_attn.k_conv1d.weight": (4096, 1, 4),
    "linear_attn.v_conv1d.weight": (4096, 1, 4),
    "linear_attn.f_a_proj.weight": (128, 2048),
    "linear_attn.f_b_proj.weight": (4096, 128),
    "linear_attn.g_a_proj.weight": (128, 2048),
    "linear_attn.g_b_proj.weight": (4096, 128),
    "linear_attn.b_proj.weight": (32, 2048),
    "linear_attn.a_log_bias": (32,),
    "linear_attn.dt_bias": (4096,),
    "linear_attn.o_norm.weight": (128,),
    "linear_attn.o_proj.weight": (2048, 4096),
}
PINNED_ATTENTION_SHAPES = {
    "self_attn.q_proj.weight": (8192, 2048),
    "self_attn.k_proj.weight": (512, 2048),
    "self_attn.v_proj.weight": (512, 2048),
    "self_attn.o_proj.weight": (2048, 4096),
    "self_attn.q_norm.weight": (256,),
    "self_attn.k_norm.weight": (256,),
}
PINNED_RESIDUAL_SHAPES = {
    "attn_res_proj.weight": (1, 2048),
    "attn_res_norm_weight": (2048,),
}

# Tiny geometry with the structure of the full model: 8 layers give two
# attention-residual blocks and two full attention layers. At TP 2, each rank
# has one query head, a copy of the KV head and two KDA heads, as each rank of
# the full model at TP 16.
TINY_TP = 2
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "alice_ai",
    "auto_map": {"AutoConfig": "configuration_alice_ai.AliceAIConfig"},
    "vocab_size": 256,
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "block_attn_res_block_size": 4,
    "router_score_function": "sigmoid",
    "router_bias_correction": True,
    "kda_allow_negative_eigenvalues": False,
    "max_position_embeddings": 512,
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "layer_types": _LAYER_TYPES * 2,
    "tie_word_embeddings": False,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}

_CONFIG_MODULE = Path(__file__).resolve().parent / "configuration_alice_ai.py"


def checkpoint_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Return the HF checkpoint key and shape of each tensor for ``cfg``.

    The multi-token prediction head (``mtp.*``) is left out.
    """
    h, v = cfg["hidden_size"], cfg["vocab_size"]
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    lh, kd, vd = (
        cfg["linear_num_key_heads"],
        cfg["linear_key_head_dim"],
        cfg["linear_value_head_dim"],
    )
    kernel = cfg["linear_conv_kernel_dim"]
    e, i, si = (
        cfg["num_experts"],
        cfg["moe_intermediate_size"],
        cfg["shared_expert_intermediate_size"],
    )
    shapes = {
        "model.embed_tokens.weight": (v, h),
        "lm_head.weight": (v, h),
        "model.norm.weight": (h,),
        "model.attnres_final.res_proj.weight": (1, h),
        "model.attnres_final.res_norm_weight": (h,),
    }
    for layer, layer_type in enumerate(cfg["layer_types"]):
        p = f"model.layers.{layer}"
        per_layer = {
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
            "mlp_res_proj.weight": (1, h),
            "mlp_res_norm_weight": (h,),
            "mlp.gate.weight": (e, h),
            "mlp.gate.e_score_correction_bias": (e,),
            "mlp.experts.gate_up_proj": (e, 2 * i, h),
            "mlp.experts.down_proj": (e, h, i),
            "mlp.shared_expert.gate_proj.weight": (si, h),
            "mlp.shared_expert.up_proj.weight": (si, h),
            "mlp.shared_expert.down_proj.weight": (h, si),
            "mlp.shared_expert_gate.weight": (1, h),
        }
        if layer != 0:
            per_layer["attn_res_proj.weight"] = (1, h)
            per_layer["attn_res_norm_weight"] = (h,)
        if layer_type == "linear_attention":
            per_layer.update(
                {
                    "linear_attn.q_proj.weight": (lh * kd, h),
                    "linear_attn.k_proj.weight": (lh * kd, h),
                    "linear_attn.v_proj.weight": (lh * vd, h),
                    "linear_attn.q_conv1d.weight": (lh * kd, 1, kernel),
                    "linear_attn.k_conv1d.weight": (lh * kd, 1, kernel),
                    "linear_attn.v_conv1d.weight": (lh * vd, 1, kernel),
                    "linear_attn.f_a_proj.weight": (vd, h),
                    "linear_attn.f_b_proj.weight": (lh * kd, vd),
                    "linear_attn.g_a_proj.weight": (vd, h),
                    "linear_attn.g_b_proj.weight": (lh * vd, vd),
                    "linear_attn.b_proj.weight": (lh, h),
                    "linear_attn.a_log_bias": (lh,),
                    "linear_attn.dt_bias": (lh * kd,),
                    "linear_attn.o_norm.weight": (vd,),
                    "linear_attn.o_proj.weight": (h, lh * vd),
                }
            )
        else:
            per_layer.update(
                {
                    "self_attn.q_proj.weight": (2 * nh * d, h),
                    "self_attn.k_proj.weight": (nkv * d, h),
                    "self_attn.v_proj.weight": (nkv * d, h),
                    "self_attn.o_proj.weight": (h, nh * d),
                    "self_attn.q_norm.weight": (d,),
                    "self_attn.k_norm.weight": (d,),
                }
            )
        shapes.update({f"{p}.{k}": s for k, s in per_layer.items()})
    return shapes


def random_tensor(name: str, shape: tuple[int, ...], gen) -> torch.Tensor:
    """Return a random value for one checkpoint tensor.

    Each weight gets a scale that keeps the activations near unit size. The
    HF init sets the residual projections to zero and uses a small std. That
    hides the depth mixing and most of the numerics.
    """
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "a_log_bias":
        return torch.empty(shape).uniform_(1.0, 16.0, generator=gen).log()
    if leaf == "dt_bias":
        dt = torch.exp(
            torch.rand(shape, generator=gen) * (math.log(0.1) - math.log(1e-3))
            + math.log(1e-3)
        ).clamp_min(1e-4)
        return dt + torch.log(-torch.expm1(-dt))
    if "embed_tokens" in name:
        return torch.randn(shape, generator=gen)
    if leaf == "e_score_correction_bias" or len(shape) == 1:
        return 0.1 * torch.randn(shape, generator=gen)
    return torch.randn(shape, generator=gen) * shape[-1] ** -0.5


def tiny_state_dict(cfg: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random bfloat16 weights of ``cfg`` in the HF key layout."""
    gen = torch.Generator().manual_seed(seed)
    return {
        name: random_tensor(name, shape, gen).to(torch.bfloat16)
        for name, shape in checkpoint_shapes(cfg).items()
    }


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny AliceAI checkpoint (bfloat16) into ``directory``."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    cfg = {**TINY_CONFIG, **overrides}
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy(_CONFIG_MODULE, os.path.join(directory, "configuration_alice_ai.py"))
    save_file(
        {k: v.contiguous() for k, v in tiny_state_dict(cfg, seed).items()},
        os.path.join(directory, "model.safetensors"),
    )
    return directory
