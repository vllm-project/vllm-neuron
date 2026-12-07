# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Configs and a seeded tiny checkpoint for the Step-3.5-Flash CPU tests.

``published_config()`` rebuilds the ``config.json`` of the pinned checkpoint
revision (every field that the model or the HF reference reads), so the
config tests run without a download. ``TINY_CONFIG`` keeps the structure of
that config at a small size: one MTP entry at the end of each per-layer list,
full attention at layer ``i % 4 == 0`` with partial RoPE and llama3 scaling,
sliding layers with more query heads, dense layers first and MoE layers after,
and SwiGLU clamps on the last layers. ``write_tiny_checkpoint`` writes seeded
random weights in the checkpoint layout: stacked ``[E, I, H]`` routed expert
tensors, a bf16 router weight, an fp32 router bias, and the tensors of the MTP
layer, which the decoder does not read.
"""

import copy
import json
from pathlib import Path

import torch

ARCHITECTURE = "Step3p5ForCausalLM"
MODEL_ID = "stepfun-ai/Step-3.5-Flash"


def _per_layer_lists(num_layers: int, mtp: int, clamp_layers, shared_clamp_layers):
    n = num_layers + mtp
    full = [i % 4 == 0 for i in range(n)]
    return {
        "layer_types": ["full_attention" if f else "sliding_attention" for f in full],
        "rope_theta": [5000000.0 if f else 10000.0 for f in full],
        "partial_rotary_factors": [0.5 if f else 1.0 for f in full],
        "swiglu_limits": [7 if i in clamp_layers else 0.0 for i in range(n)],
        "swiglu_limits_shared": [
            16 if i in shared_clamp_layers else 0.0 for i in range(n)
        ],
    }


def published_config() -> dict:
    """Return the fields of the published ``config.json`` (pinned revision)."""
    cfg = {
        "architectures": [ARCHITECTURE],
        "model_type": "step3p5",
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        "yarn_only_types": ["full_attention"],
        "hidden_size": 4096,
        "intermediate_size": 11264,
        "num_hidden_layers": 45,
        "max_seq_len": 262144,
        "vocab_size": 128896,
        "torch_dtype": "bfloat16",
        "use_qk_norm": True,
        "moe_layers_enum": ",".join(str(i) for i in range(3, 45)),
        "num_attention_heads": 64,
        "num_attention_groups": 8,
        "head_dim": 128,
        "use_moe": True,
        "moe_num_experts": 288,
        "moe_top_k": 8,
        "moe_intermediate_size": 1280,
        "share_expert_dim": 1280,
        "moe_layer_offset": 0,
        "moe_every_n_layer": 1,
        "norm_expert_weight": True,
        "moe_router_activation": "sigmoid",
        "moe_router_scaling_factor": 3.0,
        "att_impl_type": "GQA",
        "tie_word_embeddings": False,
        "use_head_wise_attn_gate": True,
        "sliding_window": 512,
        "use_moe_router_bias": True,
        "need_fp32_gate": True,
        "sink": False,
        "use_rope_layers": [],
        "num_nextn_predict_layers": 3,
        "eos_token_id": [1, 2, 128007],
        "bos_token_id": 0,
        "attention_other_setting": {
            "attention_type": "sliding_attention",
            "num_attention_heads": 96,
            "num_attention_groups": 8,
            "head_dim": 128,
            "true_head_dim": 128,
        },
        "zero_centered": True,
        "max_position_embeddings": 262144,
    }
    cfg.update(_per_layer_lists(45, 3, {43, 44}, {44}))
    return cfg


def tiny_config() -> dict:
    """Return a small config with the structure of the published one."""
    cfg = published_config()
    cfg.update(
        {
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 2.0,
                # Small enough that the llama3 rule scales some frequencies.
                "original_max_position_embeddings": 64,
                "low_freq_factor": 1.0,
                "high_freq_factor": 32.0,
            },
            "hidden_size": 256,
            "intermediate_size": 192,
            "num_hidden_layers": 5,
            "max_seq_len": 256,
            "max_position_embeddings": 256,
            "vocab_size": 512,
            "moe_layers_enum": "2,3,4",
            "num_attention_heads": 8,
            "num_attention_groups": 4,
            "head_dim": 64,
            "moe_num_experts": 8,
            "moe_top_k": 2,
            "moe_intermediate_size": 64,
            "share_expert_dim": 64,
            "sliding_window": 16,
            "num_nextn_predict_layers": 1,
            "eos_token_id": [1],
            "attention_other_setting": {
                "attention_type": "sliding_attention",
                "num_attention_heads": 12,
                "num_attention_groups": 4,
                "head_dim": 64,
                "true_head_dim": 64,
            },
        }
    )
    cfg.update(_per_layer_lists(5, 1, {3, 4}, {4}))
    return cfg


# A read-only copy for the sizes. The config classes of vLLM and transformers
# can change a nested dict of the dict they get, so give each one a fresh
# tiny_config() or published_config().
TINY_CONFIG = tiny_config()


def _heads(cfg: dict, layer: int) -> int:
    if cfg["layer_types"][layer] == "sliding_attention":
        return cfg["attention_other_setting"]["num_attention_heads"]
    return cfg["num_attention_heads"]


def tiny_state_dict(cfg: dict | None = None, seed: int = 42) -> dict:
    """Return seeded random tensors in the checkpoint layout."""
    cfg = TINY_CONFIG if cfg is None else cfg
    gen = torch.Generator().manual_seed(seed)
    h, d = cfg["hidden_size"], cfg["head_dim"]
    kv = cfg["num_attention_groups"]
    e, i_moe = cfg["moe_num_experts"], cfg["moe_intermediate_size"]
    moe = {int(x) for x in cfg["moe_layers_enum"].split(",")}

    def rand(*shape, std=0.05, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * std).to(dtype)

    state = {
        "model.embed_tokens.weight": rand(cfg["vocab_size"], h, std=1.0),
        "model.norm.weight": rand(h, std=0.1),
        "lm_head.weight": rand(cfg["vocab_size"], h),
    }
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        nh = _heads(cfg, layer)
        state[f"{p}.input_layernorm.weight"] = rand(h, std=0.1)
        state[f"{p}.post_attention_layernorm.weight"] = rand(h, std=0.1)
        a = f"{p}.self_attn"
        state[f"{a}.q_proj.weight"] = rand(nh * d, h)
        state[f"{a}.k_proj.weight"] = rand(kv * d, h)
        state[f"{a}.v_proj.weight"] = rand(kv * d, h)
        state[f"{a}.o_proj.weight"] = rand(h, nh * d)
        state[f"{a}.g_proj.weight"] = rand(nh, h, std=0.2)
        state[f"{a}.q_norm.weight"] = rand(d, std=0.1)
        state[f"{a}.k_norm.weight"] = rand(d, std=0.1)
        if layer in moe:
            m = f"{p}.moe"
            state[f"{m}.gate.weight"] = rand(e, h, std=0.1)
            state[f"{m}.router_bias"] = rand(e, std=0.05, dtype=torch.float32)
            state[f"{m}.gate_proj.weight"] = rand(e, i_moe, h)
            state[f"{m}.up_proj.weight"] = rand(e, i_moe, h)
            state[f"{m}.down_proj.weight"] = rand(e, h, i_moe)
            s = f"{p}.share_expert"
            dim = cfg["share_expert_dim"]
            state[f"{s}.gate_proj.weight"] = rand(dim, h)
            state[f"{s}.up_proj.weight"] = rand(dim, h)
            state[f"{s}.down_proj.weight"] = rand(h, dim)
        else:
            m = f"{p}.mlp"
            dim = cfg["intermediate_size"]
            state[f"{m}.gate_proj.weight"] = rand(dim, h)
            state[f"{m}.up_proj.weight"] = rand(dim, h)
            state[f"{m}.down_proj.weight"] = rand(h, dim)
    # One MTP layer in the checkpoint layout. The decoder reads none of it.
    mtp = f"model.layers.{cfg['num_hidden_layers']}"
    state[f"{mtp}.eh_proj.weight"] = rand(h, 2 * h)
    state[f"{mtp}.enorm.weight"] = rand(h, std=0.1)
    state[f"{mtp}.hnorm.weight"] = rand(h, std=0.1)
    return state


def write_tiny_checkpoint(path: str, cfg: dict | None = None, seed: int = 42) -> str:
    """Write the tiny checkpoint as two shards with an index. Return ``path``."""
    from safetensors.torch import save_file

    cfg = tiny_config() if cfg is None else copy.deepcopy(cfg)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    state = tiny_state_dict(cfg, seed)
    keys = sorted(state)
    shards = {
        "model-00001.safetensors": keys[: len(keys) // 2],
        "model-00002.safetensors": keys[len(keys) // 2 :],
    }
    weight_map = {}
    for name, shard_keys in shards.items():
        save_file({k: state[k].contiguous() for k in shard_keys}, str(root / name))
        weight_map.update({k: name for k in shard_keys})
    with open(root / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    with open(root / "config.json", "w") as f:
        json.dump(cfg, f)
    return str(root)
