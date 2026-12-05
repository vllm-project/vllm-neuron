# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the PLaMo-2 contrib tests.

- The pinned ``config.json`` of ``pfnet/plamo-2-1b``, so that the config tests
  need no download.
- A random-weight tiny checkpoint in the HF key layout that keeps the PLaMo-2
  paths: Mamba layers 0 and 2 and attention layers 1 and 3, 128-wide heads,
  one KV head, a 64-wide SSM state, a 4-tap conv, the offset norms and tied
  embeddings. Its config loads through ``configuration_plamo2.py`` with
  ``trust_remote_code=True``, as the real checkpoint does.
- The checkpoint resolver of the integration test.
"""

import json
import os
import shutil
from pathlib import Path

import torch

MODEL_ID = "pfnet/plamo-2-1b"
HF_REVISION = "92c75fd6eea9018bcb9c33ee8921589febe071fa"
CHECKPOINT_ENV = "PLAMO2_1B_CHECKPOINT"
ARCHITECTURE = "Plamo2ForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["Plamo2ForCausalLM"],
    "attention_window_size": 2048,
    "auto_map": {
        "AutoConfig": "modeling_plamo.Plamo2Config",
        "AutoModelForCausalLM": "modeling_plamo.Plamo2ForCausalLM",
    },
    "bos_token_id": 1,
    "capacity_factor": 1.0,
    "eos_token_id": 2,
    "eval_attention_n_bit": None,
    "eval_mlp_n_bit": None,
    "expert_dropout": 0.0,
    "fp8_accum_dtype": "bfloat16",
    "group_size": 1024,
    "hidden_size": 2048,
    "hidden_size_per_head": 128,
    "image_feature_size": None,
    "image_proj_type": "linear",
    "image_token_id": None,
    "intermediate_size": 8192,
    "k_expert": None,
    "linear_type": "fp8",
    "mamba_chunk_size": 256,
    "mamba_d_conv": 4,
    "mamba_d_state": 64,
    "mamba_enabled": True,
    "mamba_num_heads": 32,
    "mamba_step": 2,
    "max_position_embeddings": 10485760,
    "model_type": "plamo2",
    "n_expert": None,
    "num_attention_heads": 16,
    "num_hidden_layers": 16,
    "num_key_value_heads": 1,
    "rms_norm_eps": 1e-06,
    "shared_intermediate_size": None,
    "sliding_window": 2048,
    "sparse_intermediate_size": None,
    "sparse_step": None,
    "tokenizer_class": "Plamo2Tokenizer",
    "torch_dtype": "float32",
    "transformers_version": "4.44.2",
    "use_cache": True,
    "use_predefined_initial_state": False,
    "vocab_size": 100000,
}

# The tensor-parallel degree of the integration test. PLaMo-2 1B has 16 Q
# heads, 1 KV head and 32 Mamba heads: TP 8 gives 2 Q heads, the replicated KV
# head and 4 Mamba heads (512 conv channels) on each rank.
DEVICE_TP = 8
# The attention block of the integration test. At TP 8 a Mamba state page is
# 137,216 bytes (a [512, 3] conv state and a [4, 128, 64] SSM state, both
# float32), and one attention token is 512 bytes (K and V of one 128-wide head
# in bfloat16). A 512-token block holds one state page.
DEVICE_BLOCK_SIZE = 512

# The tiny checkpoint. 4 Q heads and 4 Mamba heads give 2 of each on a rank at
# TP 2, the even Q head count that the decode kernel needs. One KV head is
# replicated on both ranks, as in PLaMo-2 1B at TP 8. A 256-token block holds
# one state page at TP 2 (68,608 bytes).
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "auto_map": {"AutoConfig": "configuration_plamo2.Plamo2Config"},
    "model_type": "plamo2",
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "hidden_size_per_head": 128,
    "attention_window_size": 2048,
    "rope_local_theta": 10000,
    "mamba_d_state": 64,
    "mamba_d_conv": 4,
    "mamba_num_heads": 4,
    "mamba_step": 2,
    "mamba_enabled": True,
    "intermediate_size": 512,
    "vocab_size": 512,
    "rms_norm_eps": 1e-06,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
}
TINY_TP = 2
TINY_BLOCK_SIZE = 256

_CONFIG_MODULE = Path(__file__).resolve().parent / "configuration_plamo2.py"

# The tensors of one layer in the HF key layout. The pinned checkpoint has 218
# tensors: 17 for each of the 8 Mamba layers, 10 for each of the 8 attention
# layers, the embedding and the final norm (the LM head is tied).
_NORMS = ("pre_mixer_norm", "post_mixer_norm", "pre_mlp_norm", "post_mlp_norm")
_MAMBA_TENSORS = (
    "in_proj.weight",
    "conv1d.weight",
    "bcdt_proj.weight",
    "dt_proj.weight",
    "A_log",
    "D",
    "dt_bias",
    "dt_norm_weight",
    "B_norm_weight",
    "C_norm_weight",
    "out_proj.weight",
)
_ATTENTION_TENSORS = ("qkv_proj.weight", "q_weight", "k_weight", "o_proj.weight")
PINNED_NUM_TENSORS = 218


def checkpoint_keys(cfg: dict) -> list[str]:
    """Return the tensor names of a PLaMo-2 checkpoint with the config ``cfg``."""
    keys = ["model.embed_tokens.weight", "model.norm.weight"]
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.layers.{i}"
        keys += [f"{p}.{norm}.weight" for norm in _NORMS]
        keys += [f"{p}.mlp.gate_up_proj.weight", f"{p}.mlp.down_proj.weight"]
        mixer = (
            _MAMBA_TENSORS
            if is_mamba(i, cfg["num_hidden_layers"], cfg["mamba_step"])
            else _ATTENTION_TENSORS
        )
        keys += [f"{p}.mixer.{name}" for name in mixer]
    return keys


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned PLaMo-2 1B checkpoint.

    ``PLAMO2_1B_CHECKPOINT`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace Hub (about
    5.2 GB of float32 weights).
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
        allow_patterns=["*.json", "*.safetensors", "*.py", "tokenizer.jsonl"],
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def is_mamba(i: int, num_layers: int, step: int) -> bool:
    """HF ``is_mamba``, written out for the tests."""
    if num_layers <= step // 2:
        return i != num_layers - 1
    return (i % step) != (step // 2)


def tiny_state_dict(cfg: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random float32 weights in the HF key layout of PLaMo-2.

    The norm weights are small random values around 0 (the model adds an
    offset), so that a missing or a wrong norm weight shows up. ``A_log``,
    ``dt_bias`` and ``D`` follow the HF init ranges.
    """
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, std=0.05):
        return torch.randn(*shape, generator=gen) * std

    H = cfg["hidden_size"]
    Dh = cfg["hidden_size_per_head"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    nh, N, K = cfg["mamba_num_heads"], cfg["mamba_d_state"], cfg["mamba_d_conv"]
    C = nh * Dh
    dt_dim = max(64, H // 16)
    inter = cfg["intermediate_size"]
    sd = {
        "model.embed_tokens.weight": randn(cfg["vocab_size"], H, std=0.15),
        "model.norm.weight": randn(H, std=0.1),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.layers.{i}"
        for norm in (
            "pre_mixer_norm",
            "post_mixer_norm",
            "pre_mlp_norm",
            "post_mlp_norm",
        ):
            sd[f"{p}.{norm}.weight"] = randn(H, std=0.1)
        sd[f"{p}.mlp.gate_up_proj.weight"] = randn(2 * inter, H)
        sd[f"{p}.mlp.down_proj.weight"] = randn(H, inter)
        m = f"{p}.mixer"
        if is_mamba(i, cfg["num_hidden_layers"], cfg["mamba_step"]):
            sd[f"{m}.in_proj.weight"] = randn(2 * C, H)
            sd[f"{m}.conv1d.weight"] = randn(C, 1, K, std=0.5)
            sd[f"{m}.bcdt_proj.weight"] = randn(2 * N + dt_dim, C)
            sd[f"{m}.dt_proj.weight"] = randn(nh, dt_dim, std=0.1)
            sd[f"{m}.A_log"] = torch.log(1.0 + 15.0 * torch.rand(nh, generator=gen))
            dt = torch.exp(
                torch.rand(nh, generator=gen) * (torch.log(torch.tensor(0.1)) + 6.9)
                - 6.9
            )
            sd[f"{m}.dt_bias"] = dt + torch.log(-torch.expm1(-dt))
            sd[f"{m}.D"] = 1.0 + randn(nh, std=0.1)
            sd[f"{m}.dt_norm_weight"] = 1.0 + randn(dt_dim, std=0.1)
            sd[f"{m}.B_norm_weight"] = 1.0 + randn(N, std=0.1)
            sd[f"{m}.C_norm_weight"] = 1.0 + randn(N, std=0.1)
            sd[f"{m}.out_proj.weight"] = randn(H, C)
        else:
            sd[f"{m}.qkv_proj.weight"] = randn((nq + 2 * nkv) * Dh, H)
            sd[f"{m}.q_weight"] = 1.0 + randn(nq, Dh, std=0.1)
            sd[f"{m}.k_weight"] = 1.0 + randn(nkv, Dh, std=0.1)
            sd[f"{m}.o_proj.weight"] = randn(H, nq * Dh)
    return sd


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny PLaMo-2 checkpoint (float32) into ``directory``."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    cfg = {**TINY_CONFIG, **overrides}
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy(_CONFIG_MODULE, os.path.join(directory, "configuration_plamo2.py"))
    save_file(
        {k: v.contiguous() for k, v in tiny_state_dict(cfg, seed).items()},
        os.path.join(directory, "model.safetensors"),
    )
    return directory
