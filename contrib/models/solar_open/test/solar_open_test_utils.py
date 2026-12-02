# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Solar-Open (upstage/Solar-Open-100B) contrib tests.

This file travels with the model. The test modules load it by file location
through ``test/_local_src.py`` (``_local_src.helper("solar_open_test_utils")``),
and they reach the implementation under ``src/`` the same way.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), its ``config.json``
  and a fingerprint of the tensor names in its ``model.safetensors.index.json``.
  ``SOLAR_OPEN_CHECKPOINT_DIR`` points at a local copy. Without it,
  ``resolve_checkpoint`` downloads the pinned revision from the Hugging Face
  Hub (about 205 GB).
- A tiny random-weight checkpoint in the layout of the real one (one
  ``gate_proj`` / ``up_proj`` / ``down_proj`` tensor per expert, an FP32
  ``e_score_correction_bias``). At TP 2 it has 2 query heads and 1 KV head per
  rank, as the real model has at TP 32. The CPU tests use it, so they need no
  download.
- The ``SolarOpenForCausalLM`` of transformers as the independent reference.
  It does not use the code under ``src/``.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch

MODEL_ID = "upstage/Solar-Open-100B"
HF_REVISION = "1f591439b14055004d1a5d1a975608953a022fea"
CHECKPOINT_ENV = "SOLAR_OPEN_CHECKPOINT_DIR"
ARCHITECTURE = "SolarOpenForCausalLM"
# The golden cache key of the integration test includes the pinned revision.
GOLDEN_VARIANT = f"rev-{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "model_type": "solar_open",
    "architectures": ["SolarOpenForCausalLM"],
    "pad_token_id": 2,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "partial_rotary_factor": 1.0,
    "hidden_size": 4096,
    "num_hidden_layers": 48,
    "num_attention_heads": 64,
    "head_dim": 128,
    "num_key_value_heads": 8,
    "vocab_size": 196608,
    "intermediate_size": 10240,
    "moe_intermediate_size": 1280,
    "rms_norm_eps": 1e-05,
    "rope_theta": 1000000,
    "max_position_embeddings": 131072,
    "n_routed_experts": 128,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.0,
    "num_experts_per_tok": 8,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "first_k_dense_replace": 0,
    "use_cache": True,
    "transformers_version": "4.57.1",
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 65536,
    },
}

# The tensor names of model.safetensors.index.json at HF_REVISION: their
# count, and the SHA-256 of the sorted names joined with "\n". 48 layers of
# 11 attention / norm / router / shared-expert tensors and 3 * 128 expert
# tensors, plus the embedding, the final norm and the LM head.
NUM_CHECKPOINT_TENSORS = 18963
CHECKPOINT_NAMES_SHA256 = (
    "7831e9b8d8f1b5ef6a93d79b42b8df8bf6e8d928ac31fd70a003dfbbdeb07d86"
)

# The tiny checkpoint. 4 query heads and 2 KV heads with head_dim 128 give 2
# query heads and 1 KV head per rank at TP 2. With EP 2 each rank holds 4
# complete experts of the 8. The YaRN scaling of the real config stays, with
# original_max_position_embeddings at half of max_position_embeddings.
TINY_OVERRIDES = {
    "hidden_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "moe_intermediate_size": 128,
    "intermediate_size": 512,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 2048,
    },
}
TINY_TP = 2
# Standard deviation of the tiny router weight. With RMS-normalized inputs of
# size 256 it gives router logits of about 1, where the sigmoid is not flat,
# so the top-k choice is clear of near-ties that BF16 rounding could flip.
TINY_ROUTER_STD = 0.08
# Standard deviation of the tiny selection bias. It moves the choice of a few
# experts, so a bias that the implementation drops shows up.
TINY_BIAS_STD = 0.05

COLLECT_TIMEOUT_S = 1800.0


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``SOLAR_OPEN_CHECKPOINT_DIR`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the Hugging Face Hub
    (about 205 GB).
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
        allow_patterns=["*.json", "*.safetensors", "*.jinja"],
    )


def write_config(directory: str, config: dict) -> str:
    """Write ``config`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    return write_config(directory, PINNED_CONFIG)


def names_fingerprint(names) -> tuple[int, str]:
    """Return ``(count, sha256)`` of a set of tensor names, as pinned above."""
    names = sorted(names)
    return len(names), hashlib.sha256("\n".join(names).encode()).hexdigest()


def tiny_raw_config(**overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    config = dict(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def load_hf_config(checkpoint: str):
    """Load the HF config of a checkpoint directory with eager attention."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(checkpoint)
    hf_config._attn_implementation = "eager"
    return hf_config


def _random_hf_model(config_dir: str, seed: int):
    """Return an HF ``SolarOpenForCausalLM`` with random weights in FP32.

    The RMSNorm weights are random too (HF initializes them to 1), so a norm in
    the wrong place shows up in the outputs.
    """
    from transformers import SolarOpenForCausalLM as HFSolarOpenForCausalLM

    torch.manual_seed(seed)
    model = HFSolarOpenForCausalLM(load_hf_config(config_dir))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("mlp.gate.weight"):
                param.copy_(TINY_ROUTER_STD * torch.randn_like(param))
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.copy_(TINY_BIAS_STD * torch.randn_like(buffer))
    return model.eval()


def hub_layout_state_dict(model) -> dict[str, torch.Tensor]:
    """Return the state dict of an HF model in the layout of the Hub checkpoint.

    transformers keeps the experts of a layer as two fused tensors
    (``experts.gate_up_proj`` ``[E, 2 * I, H]`` with the gate rows first, and
    ``experts.down_proj`` ``[E, H, I]``). The Hub checkpoint stores one
    ``gate_proj``, ``up_proj`` and ``down_proj`` tensor per expert, which is
    the layout that the implementation loads.
    """
    out = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("mlp.experts.gate_up_proj"):
            prefix = name[: -len("gate_up_proj")]
            inter = tensor.shape[1] // 2
            for e in range(tensor.shape[0]):
                out[f"{prefix}{e}.gate_proj.weight"] = tensor[e, :inter]
                out[f"{prefix}{e}.up_proj.weight"] = tensor[e, inter:]
        elif name.endswith("mlp.experts.down_proj"):
            prefix = name[: -len("down_proj")]
            for e in range(tensor.shape[0]):
                out[f"{prefix}{e}.down_proj.weight"] = tensor[e]
        else:
            out[name] = tensor
    return {k: v.detach().contiguous().clone() for k, v in out.items()}


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Solar-Open checkpoint into ``directory``.

    The file has the tensor names of the Hub checkpoint (see
    ``hub_layout_state_dict``), BF16 weights and an FP32 selection bias, as
    the Hub checkpoint has, and a ``config.json`` with the pinned keys and
    ``TINY_OVERRIDES``.
    """
    from safetensors.torch import save_file

    write_config(directory, tiny_raw_config(**overrides))
    model = _random_hf_model(directory, seed)
    tensors = {}
    for name, tensor in hub_layout_state_dict(model).items():
        dtype = torch.float32 if "e_score_correction_bias" in name else torch.bfloat16
        tensors[name] = tensor.to(dtype)
    save_file(
        tensors, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"}
    )
    return directory


def read_checkpoint_tensors(checkpoint: str, names=None) -> dict[str, torch.Tensor]:
    """Read tensors from the tiny single-file checkpoint with safetensors only."""
    from safetensors import safe_open

    with safe_open(
        os.path.join(checkpoint, "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        keys = list(f.keys()) if names is None else list(names)
        return {k: f.get_tensor(k) for k in keys}


def load_hf_reference(checkpoint: str, dtype: torch.dtype):
    """Build the HF ``SolarOpenForCausalLM`` from the tiny checkpoint tensors.

    The checkpoint tensors go into the fused HF expert layout by hand, so the
    reference does not depend on the checkpoint conversion of
    ``from_pretrained``. The selection bias stays in FP32, as
    ``from_pretrained`` keeps it (``_keep_in_fp32_modules_strict``).
    """
    from transformers import SolarOpenForCausalLM as HFSolarOpenForCausalLM

    hf_config = load_hf_config(checkpoint)
    tensors = read_checkpoint_tensors(checkpoint)
    state = {k: v for k, v in tensors.items() if ".mlp.experts." not in k}
    for layer in range(hf_config.num_hidden_layers):
        p = f"model.layers.{layer}.mlp.experts."
        experts = range(hf_config.n_routed_experts)
        state[p + "gate_up_proj"] = torch.stack(
            [
                torch.cat(
                    [
                        tensors[f"{p}{e}.gate_proj.weight"],
                        tensors[f"{p}{e}.up_proj.weight"],
                    ]
                )
                for e in experts
            ]
        )
        state[p + "down_proj"] = torch.stack(
            [tensors[f"{p}{e}.down_proj.weight"] for e in experts]
        )
    # Build on CPU, not on the meta device: the RoPE inv_freq buffer is not in
    # the state dict.
    model = HFSolarOpenForCausalLM(hf_config)
    model.load_state_dict(state, strict=True)
    model = model.to(dtype).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            gate = layer.mlp.gate
            key = f"model.layers.{layer.self_attn.layer_idx}.mlp.gate.e_score_correction_bias"
            gate.e_score_correction_bias = tensors[key].float()
    return model
