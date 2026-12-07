# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the ERNIE 4.5 MoE (baidu/ERNIE-4.5-21B-A3B-PT) contrib tests.

The tests load this file with ``_local_src.load_helper("ernie_moe_utils")``.
It holds the checkpoint constants, the ``config.json`` of the pinned revision,
a writer for a tiny random-weight checkpoint in the layout of the hub
checkpoint, and the ``MPExecutor`` model loaders of the CPU load tests.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import ModuleType

import torch

MODEL_ID = "baidu/ERNIE-4.5-21B-A3B-PT"
# The HF revision that the tests and the README pin.
REVISION = "87db95487941cb39592ee0abca3b9155a6d19c5c"
# A local snapshot of REVISION. When unset, the integration test downloads it.
CHECKPOINT_ENV = "ERNIE45_MOE_CHECKPOINT_DIR"
# The architecture string in config.json. vLLM resolves the model class by it.
ARCHITECTURE = "Ernie4_5_MoeForCausalLM"

# config.json of baidu/ERNIE-4.5-21B-A3B-PT at REVISION.
CHECKPOINT_CONFIG = {
    "architectures": [ARCHITECTURE],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "max_position_embeddings": 131072,
    "model_type": "ernie4_5_moe",
    "moe_intermediate_size": 1536,
    "moe_k": 6,
    "moe_layer_end_index": 27,
    "moe_layer_interval": 1,
    "moe_layer_start_index": 1,
    "moe_norm_min": 1e-12,
    "moe_num_experts": 64,
    "moe_num_shared_experts": 2,
    "num_attention_heads": 20,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "num_nextn_predict_layers": 1,
    "output_router_logits": False,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 500000.0,
    "router_aux_loss_coef": 0.001,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.54.0.dev0",
    "use_bias": False,
    "use_cache": True,
    "vocab_size": 103424,
}

_LOCAL_SRC_NAME = "contrib_ernie4_5_moe_local_src"


def _src(name: str) -> ModuleType:
    """Return a module of ``src/`` through the loaded ``_local_src`` helper."""
    return sys.modules[_LOCAL_SRC_NAME].load(name)


def interleave_to_half_perm(head_dim: int) -> list[int]:
    """Return the expected column order of a permuted Q/K head.

    Even channels first, then odd channels. This is written out here so that
    the tests do not use the permutation helper of ``src/model.py``.
    """
    return [c for c in range(head_dim) if c % 2 == 0] + [
        c for c in range(head_dim) if c % 2 == 1
    ]


# =============================================================================
# Tiny random-weight checkpoint in the layout of the hub checkpoint
# =============================================================================

# A 3-layer ERNIE 4.5 MoE: layer 0 is dense, layers 1 and 2 are MoE. The
# shapes keep the kernel constraints of the real model: head_dim 128, a hidden
# size that is a multiple of 128 (the router kernel), at least 8 experts and
# top-k at most 8. At TP 4 each rank holds 2 query heads and 1 KV head, as the
# real model at TP 4 holds 5 query heads and 1 KV head.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "ernie4_5_moe",
    "vocab_size": 512,
    "hidden_size": 1024,
    "intermediate_size": 1024,
    "num_hidden_layers": 3,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "hidden_act": "silu",
    "use_bias": False,
    "tie_word_embeddings": True,
    "moe_num_experts": 16,
    "moe_k": 4,
    "moe_intermediate_size": 256,
    "moe_num_shared_experts": 2,
    "moe_layer_start_index": 1,
    "moe_layer_end_index": 2,
    "moe_layer_interval": 1,
    "moe_norm_min": 1e-12,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "torch_dtype": "bfloat16",
}


def tiny_checkpoint_tensors(config: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Return random tensors with the key names, shapes and dtypes of the hub checkpoint.

    The experts are separate ``mlp.experts.<e>.{gate,up,down}_proj.weight``
    keys, as in ``baidu/ERNIE-4.5-21B-A3B-PT``. The router weight
    (``mlp.gate.weight``) and the correction bias are FP32, the other tensors
    BF16. The norm weights are random around 1, so a norm in the wrong place
    changes the logits. The correction bias is large enough to change the
    top-k selection of some tokens.
    """
    gen = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim") or hidden // heads
    n_exp = config["moe_num_experts"]
    moe_inter = config["moe_intermediate_size"]
    shared_inter = moe_inter * config["moe_num_shared_experts"]
    end = config["moe_layer_end_index"]
    end = config["num_hidden_layers"] - 1 if end in (None, -1) else end

    def rand(*shape, std=0.02, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * std).to(dtype)

    def norm():
        return (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16)

    tensors = {"model.embed_tokens.weight": rand(config["vocab_size"], hidden)}
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = norm()
        tensors[f"{p}.post_attention_layernorm.weight"] = norm()
        # Larger Q/K weights make the attention scores position sensitive, so
        # a RoPE layout error shows in the logits.
        tensors[f"{p}.self_attn.q_proj.weight"] = rand(
            heads * head_dim, hidden, std=0.08
        )
        tensors[f"{p}.self_attn.k_proj.weight"] = rand(
            kv_heads * head_dim, hidden, std=0.08
        )
        tensors[f"{p}.self_attn.v_proj.weight"] = rand(kv_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.o_proj.weight"] = rand(hidden, heads * head_dim)
        is_moe = (i + 1) % config["moe_layer_interval"] == 0 and config[
            "moe_layer_start_index"
        ] <= i <= end
        if not is_moe:
            inter = config["intermediate_size"]
            tensors[f"{p}.mlp.gate_proj.weight"] = rand(inter, hidden)
            tensors[f"{p}.mlp.up_proj.weight"] = rand(inter, hidden)
            tensors[f"{p}.mlp.down_proj.weight"] = rand(hidden, inter)
            continue
        tensors[f"{p}.mlp.gate.weight"] = rand(
            n_exp, hidden, std=0.05, dtype=torch.float32
        )
        tensors[f"{p}.mlp.moe_statics.e_score_correction_bias"] = (
            torch.randn(1, n_exp, generator=gen) * 0.02
        ).to(torch.float32)
        for e in range(n_exp):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = rand(moe_inter, hidden)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = rand(moe_inter, hidden)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = rand(hidden, moe_inter)
        s = f"{p}.mlp.shared_experts"
        tensors[f"{s}.gate_proj.weight"] = rand(shared_inter, hidden)
        tensors[f"{s}.up_proj.weight"] = rand(shared_inter, hidden)
        tensors[f"{s}.down_proj.weight"] = rand(hidden, shared_inter)
    tensors["model.norm.weight"] = norm()
    return tensors


def write_tiny_checkpoint(path: str, config: dict | None = None, seed: int = 0) -> str:
    """Write a tiny random-weight checkpoint in the hub layout to ``path``.

    The directory gets ``config.json``, ``model.safetensors`` and
    ``model.safetensors.index.json``. The HF ``Ernie4_5_MoeForCausalLM`` of
    transformers loads it through the same key conversion as the hub
    checkpoint (per-expert keys merged into its fused expert tensors).
    """
    from safetensors.torch import save_file

    config = dict(TINY_CONFIG if config is None else config)
    tensors = tiny_checkpoint_tensors(config, seed)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    save_file(
        tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"}
    )
    index = {
        "metadata": {},
        "weight_map": {name: "model.safetensors" for name in sorted(tensors)},
    }
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    return path


def read_tensors(checkpoint: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors from a checkpoint directory with a weight index."""
    from safetensors import safe_open

    with open(Path(checkpoint) / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    tensors = {}
    for file, file_names in by_file.items():
        with safe_open(str(Path(checkpoint) / file), framework="pt", device="cpu") as f:
            for name in file_names:
                tensors[name] = f.get_tensor(name)
    return tensors


# =============================================================================
# MPExecutor model_load for the layer load test
# =============================================================================


class LayerProbe(torch.nn.Module):
    """Hold the attention and the MoE block of one layer for a load check.

    ``forward`` returns copies of the loaded shards of this rank, for one
    expert, and a flag that is 1 when every parameter is loaded and finite.
    """

    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        model = _src("model")
        self.self_attn = model.Ernie45Attention(cfg, layer_idx=layer_idx)
        self.mlp = model.Ernie45SparseMoeBlock(cfg, layer_idx=layer_idx)

    def forward(self, expert_idx: torch.Tensor):
        e = int(expert_idx.item())
        healthy = all(
            p.device.type != "meta" and bool(torch.isfinite(p.float()).all())
            for p in self.parameters()
        )
        return (
            self.self_attn.qkv_proj_weight.detach().clone(),
            self.self_attn.o_proj_weight.detach().clone(),
            self.mlp.router_weight.detach().clone(),
            self.mlp.e_score_correction_bias.detach().clone(),
            self.mlp.gate_up_proj_weight[e].detach().clone(),
            self.mlp.down_proj_weight[e].detach().clone(),
            self.mlp.shared_experts.gate_proj_weight.detach().clone(),
            self.mlp.shared_experts.up_proj_weight.detach().clone(),
            self.mlp.shared_experts.down_proj_weight.detach().clone(),
            torch.tensor([1.0 if healthy else 0.0]),
        )


def load_layer_probe(checkpoint_dir: str, layer_idx: int, device: str):
    """Load one MoE layer of the checkpoint on this rank with the model's loaders.

    This is a top-level function so that ``functools.partial`` of it can be
    sent to a forked ``MPExecutor`` worker.
    """
    import torch.distributed as dist

    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    cfg = _src("config").Ernie45MoeConfig.from_configs(
        os.path.join(checkpoint_dir, "config.json"), NeuronConfig()
    )
    probe = LayerProbe(cfg, layer_idx)
    prefix = f"model.layers.{layer_idx}."
    mappings = {
        k[len(prefix) :]: v
        for k, v in _src("model").ernie45_weight_mappings(cfg).items()
        if k.startswith(prefix)
    }
    checkpoint = SafetensorsCheckpoint(checkpoint_dir, None)
    shards = checkpoint.load_sharded(
        dist.get_rank(), dist.get_world_size(), probe, mappings, device
    )
    probe.load_state_dict(shards.state_dict, strict=False, assign=True)
    return probe
