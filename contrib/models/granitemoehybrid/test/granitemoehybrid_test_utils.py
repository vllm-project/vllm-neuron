# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GraniteMoeHybrid contrib tests.

- The pinned ``config.json`` of ``ibm-granite/granite-4.0-tiny-preview``, so
  that the config tests need no download.
- A random-weight tiny checkpoint in the HF key layout of the pinned
  checkpoint. It keeps the GraniteMoeHybrid paths: Mamba layers 0, 2 and 3 and
  attention layer 1, NoPE attention with 4 KV heads, a 4-tap conv, one B/C
  group, top-2 routing over 8 experts, a shared MLP, the four scalar
  multipliers and tied embeddings.
- A fake TP group, so that the CPU tests can build one rank of a TP model.
- The checkpoint resolver of the integration test.
"""

import json
import os
from types import SimpleNamespace

import torch

MODEL_ID = "ibm-granite/granite-4.0-tiny-preview"
HF_REVISION = "4ec5f963443b2e15e9be82595289e96ff082e280"
CHECKPOINT_ENV = "GRANITE_4_TINY_PREVIEW_CHECKPOINT"
ARCHITECTURE = "GraniteMoeHybridForCausalLM"

_LAYER_TYPES = (
    ["mamba"] * 5 + ["attention"] + (["mamba"] * 9 + ["attention"]) * 3 + ["mamba"] * 4
)

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["GraniteMoeHybridForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_multiplier": 0.0078125,
    "bos_token_id": 0,
    "embedding_multiplier": 12,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 1536,
    "init_method": "mup",
    "initializer_range": 0.1,
    "intermediate_size": 512,
    "layer_types": _LAYER_TYPES,
    "logits_scaling": 6,
    "logits_to_keep": 1,
    "mamba_chunk_size": 256,
    "mamba_conv_bias": True,
    "mamba_d_conv": 4,
    "mamba_d_head": 64,
    "mamba_d_state": 128,
    "mamba_expand": 2,
    "mamba_n_groups": 1,
    "mamba_n_heads": 48,
    "mamba_proj_bias": False,
    "max_position_embeddings": 131072,
    "model_type": "granitemoehybrid",
    "normalization_function": "rmsnorm",
    "num_attention_heads": 12,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 40,
    "num_key_value_heads": 4,
    "num_local_experts": 62,
    "output_router_logits": False,
    "pad_token_id": 0,
    "position_embedding_type": "nope",
    "residual_multiplier": 0.22,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000,
    "router_aux_loss_coef": 0.0,
    "shared_intermediate_size": 1024,
    "tie_word_embeddings": True,
    "transformers_version": "4.51.0.dev0",
    "use_cache": True,
    "vocab_size": 49160,
}
# The pinned checkpoint has 586 tensors: the embedding, the final norm, 7 MoE
# and norm tensors in each of the 40 layers, 8 tensors in each of the 36
# Mamba layers and 4 in each of the 4 attention layers.
PINNED_NUM_TENSORS = 586
PINNED_ATTENTION_LAYERS = (5, 15, 25, 35)

# The tensor-parallel degree of the integration test. 12 Q heads, 4 KV heads
# and 48 Mamba heads: TP 2 gives 6 Q heads, 2 KV heads and 24 Mamba heads
# (1792 conv channels) on each rank.
DEVICE_TP = 2

# The tiny checkpoint. TP 2 gives 2 Q heads, 2 KV heads and 4 Mamba heads on
# each rank, as the decode kernel needs at least 2 KV heads on a rank.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "granitemoehybrid",
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "layer_types": ["mamba", "attention", "mamba", "mamba"],
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "attention_multiplier": 0.015625,
    "attention_bias": False,
    "position_embedding_type": "nope",
    "mamba_n_heads": 8,
    "mamba_d_head": 64,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_n_groups": 1,
    "mamba_chunk_size": 256,
    "mamba_conv_bias": True,
    "mamba_proj_bias": False,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 128,
    "shared_intermediate_size": 256,
    "hidden_act": "silu",
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-05,
    "embedding_multiplier": 12,
    "residual_multiplier": 0.22,
    "logits_scaling": 6,
    "tie_word_embeddings": True,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "pad_token_id": 0,
    "torch_dtype": "bfloat16",
}
TINY_TP = 2


def checkpoint_keys(cfg: dict) -> set[str]:
    """Return the tensor names of a checkpoint with the config ``cfg``."""
    keys = {"model.embed_tokens.weight", "model.norm.weight"}
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        keys |= {
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.block_sparse_moe.input_linear.weight",
            f"{p}.block_sparse_moe.output_linear.weight",
            f"{p}.block_sparse_moe.router.layer.weight",
            f"{p}.shared_mlp.input_linear.weight",
            f"{p}.shared_mlp.output_linear.weight",
        }
        if kind == "attention":
            keys |= {f"{p}.self_attn.{n}_proj.weight" for n in "qkvo"}
        else:
            keys |= {
                f"{p}.mamba.{n}"
                for n in (
                    "A_log",
                    "D",
                    "conv1d.bias",
                    "conv1d.weight",
                    "dt_bias",
                    "in_proj.weight",
                    "norm.weight",
                    "out_proj.weight",
                )
            }
    return keys


def mamba_tensors(cfg: dict, prefix: str, gen: torch.Generator) -> dict:
    """Return random float32 Mamba-2 mixer tensors in the HF key layout.

    ``A_log``, ``dt_bias`` and ``D`` follow the Mamba-2 init ranges.
    """
    H = cfg["hidden_size"]
    nh, hd = cfg["mamba_n_heads"], cfg["mamba_d_head"]
    ds, K = cfg["mamba_d_state"], cfg["mamba_d_conv"]
    inter = cfg["mamba_expand"] * H
    conv_dim = inter + 2 * cfg["mamba_n_groups"] * ds
    assert nh * hd == inter

    def randn(*shape, std):
        return torch.randn(*shape, generator=gen) * std

    dt = torch.exp(
        torch.rand(nh, generator=gen) * (torch.log(torch.tensor(0.1)) + 6.9) - 6.9
    )
    return {
        f"{prefix}.in_proj.weight": randn(inter + conv_dim + nh, H, std=0.05),
        f"{prefix}.conv1d.weight": randn(conv_dim, 1, K, std=0.3),
        f"{prefix}.conv1d.bias": randn(conv_dim, std=0.1),
        f"{prefix}.A_log": torch.log(1.0 + 15.0 * torch.rand(nh, generator=gen)),
        f"{prefix}.dt_bias": dt + torch.log(-torch.expm1(-dt)),
        f"{prefix}.D": 1.0 + randn(nh, std=0.1),
        f"{prefix}.norm.weight": 1.0 + randn(inter, std=0.1),
        f"{prefix}.out_proj.weight": randn(H, inter, std=0.05),
    }


def tiny_state_dict(cfg: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random bfloat16 weights in the HF key layout of the checkpoint."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, std=0.05):
        return torch.randn(*shape, generator=gen) * std

    H, V = cfg["hidden_size"], cfg["vocab_size"]
    E = cfg["num_local_experts"]
    Ie, Is = cfg["intermediate_size"], cfg["shared_intermediate_size"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = H // nq
    sd = {
        "model.embed_tokens.weight": randn(V, H, std=0.1),
        "model.norm.weight": 1.0 + randn(H, std=0.1),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = 1.0 + randn(H, std=0.1)
        sd[f"{p}.post_attention_layernorm.weight"] = 1.0 + randn(H, std=0.1)
        sd[f"{p}.block_sparse_moe.input_linear.weight"] = randn(E, 2 * Ie, H)
        sd[f"{p}.block_sparse_moe.output_linear.weight"] = randn(E, H, Ie)
        sd[f"{p}.block_sparse_moe.router.layer.weight"] = randn(E, H, std=0.2)
        sd[f"{p}.shared_mlp.input_linear.weight"] = randn(2 * Is, H)
        sd[f"{p}.shared_mlp.output_linear.weight"] = randn(H, Is)
        if kind == "attention":
            sd[f"{p}.self_attn.q_proj.weight"] = randn(nq * hd, H, std=0.1)
            sd[f"{p}.self_attn.k_proj.weight"] = randn(nkv * hd, H, std=0.1)
            sd[f"{p}.self_attn.v_proj.weight"] = randn(nkv * hd, H)
            sd[f"{p}.self_attn.o_proj.weight"] = randn(H, nq * hd)
        else:
            sd.update(mamba_tensors(cfg, f"{p}.mamba", gen))
    return {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny checkpoint (bfloat16) into ``directory``."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    cfg = {**TINY_CONFIG, **overrides}
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    save_file(
        tiny_state_dict(cfg, seed),
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    return directory


def hf_reference(directory: str, dtype: torch.dtype):
    """Load the transformers ``GraniteMoeHybridForCausalLM`` in ``dtype``."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype)
    return model.eval()


class FakeTPGroup:
    """The ``get_tp_group()`` fields that the model reads, for one rank."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        # The MoE block mapping reads the rank as a tensor.
        self.rank_in_group_tensor = torch.tensor(rank, dtype=torch.int32)
        self.device_group = None


def patch_tp_group(monkeypatch, module, world_size: int, rank: int = 0) -> None:
    """Make ``module.get_tp_group`` return a fake group of ``world_size`` ranks."""
    monkeypatch.setattr(module, "get_tp_group", lambda: FakeTPGroup(world_size, rank))


def vllm_config_stub(hf_config, tp_size: int) -> SimpleNamespace:
    """Return the ``vllm_config`` fields that the factory state hooks read."""
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


def resolve_checkpoint(revision: str = HF_REVISION) -> str:
    """Return the local directory of the checkpoint at ``revision``.

    ``GRANITE_4_TINY_PREVIEW_CHECKPOINT`` points at a copy of the pinned
    revision that is already on disk. Without it, download ``revision`` from
    the HuggingFace Hub (about 13.3 GB of bfloat16 weights).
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
        revision=revision,
        allow_patterns=["*.json", "*.safetensors"],
    )
