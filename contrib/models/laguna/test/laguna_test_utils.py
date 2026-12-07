# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Laguna (poolside/Laguna-M.1) contrib tests.

This file travels with the model. It sits at the ``test/`` root because
``test/unit`` and ``test/integration`` both use it. The tests load it by file
location through ``_local_src.load_test_utils()``. It does not import the
implementation under ``src/``.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), its ``config.json``
  and a fingerprint of the tensor names in its ``model.safetensors.index.json``.
  ``LAGUNA_CHECKPOINT_DIR`` points at a local copy. Without it,
  ``resolve_checkpoint`` downloads the pinned revision from the Hugging Face
  Hub (about 452 GB).
- A tiny random-weight checkpoint in the layout of the real one (one
  ``gate_proj`` / ``up_proj`` / ``down_proj`` tensor per expert, the
  correction bias under ``mlp.experts``, the shared expert under
  ``mlp.shared_expert``). It keeps head_dim 128, the per-element gate, the
  YaRN RoPE and the dense/sparse layer mix. At TP 2 it has 1 Q head and 1 KV
  head per rank, as the real model has at TP 64, and more routed experts per
  token than experts per rank. The CPU tests use it, so they need no download.
- The transformers ``LagunaForCausalLM`` as the independent reference, with
  the transformers ``LagunaConfig``. It does not use the code under ``src/``.
- A mock of vLLM's current config for ``MPExecutor`` ranks, which run without
  a vLLM engine.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch

MODEL_ID = "poolside/Laguna-M.1"
HF_REVISION = "2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6"
CHECKPOINT_ENV = "LAGUNA_CHECKPOINT_DIR"
ARCHITECTURE = "LagunaForCausalLM"
# The golden cache key of the integration test: the reference class and the
# pinned revision.
GOLDEN_VARIANT = f"transformers-laguna-rev-{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION. The two per-layer lists are written
# as list products; PINNED_CONFIG_SHA256 is the SHA-256 of
# json.dumps(config, sort_keys=True) of the file.
PINNED_CONFIG = {
    "architectures": ["LagunaForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_laguna.LagunaConfig",
        "AutoModelForCausalLM": "modeling_laguna.LagunaForCausalLM",
    },
    "model_type": "laguna",
    "vocab_size": 100352,
    "hidden_size": 4096,
    "intermediate_size": 16384,
    "num_hidden_layers": 70,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 262144,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "rms_norm_eps": 1e-06,
    "num_experts": 256,
    "num_experts_per_tok": 16,
    "moe_intermediate_size": 1024,
    "shared_expert_intermediate_size": 1024,
    "norm_topk_prob": True,
    "router_aux_loss_coef": 0.0,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [0, 1, 2],
    "bos_token_id": 2,
    "eos_token_id": [2, 24],
    "pad_token_id": 9,
    "tie_word_embeddings": False,
    "use_cache": True,
    "torch_dtype": "bfloat16",
    "gating": "per-element",
    "sliding_window": 0,
    "rope_parameters": {
        "full_attention": {
            "rope_theta": 500000.0,
            "rope_type": "yarn",
            "factor": 64.0,
            "original_max_position_embeddings": 4096,
            "beta_slow": 1.0,
            "beta_fast": 64.0,
            "attention_factor": 1.4158883083359672,
            "partial_rotary_factor": 1.0,
        }
    },
    "moe_apply_router_weight_on_input": False,
    "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 67,
    "gating_types": ["per_element"] * 70,
    "moe_routed_scaling_factor": 1.0,
}
PINNED_CONFIG_SHA256 = (
    "dbbcb426b115f8b05690375b01b03c71fc96a867f7e124c72ee07777726770be"
)

# The tensor names of model.safetensors.index.json at HF_REVISION: their
# count, and the SHA-256 of the sorted names joined with "\n". 70 layers of
# attention and norm tensors, 3 dense MLPs, and 67 MoE layers with 3 * 256
# expert tensors, a router, a correction bias and a shared expert each, plus
# the embedding, the final norm and the LM head.
NUM_CHECKPOINT_TENSORS = 52433
CHECKPOINT_NAMES_SHA256 = (
    "0a19521fe4c0b203f5ca14ffc66efbbe76620ce7d2030c1d5bd8e7d5c4e5d171"
)

# The tiny checkpoint. hidden_size is a multiple of 256, as the decode MoE
# kernel needs. 2 Q heads and 1 KV head give 1 Q head and 1 KV head per rank
# at TP 2 (the KV head is replicated). At EP 2 each rank holds 4 complete
# experts, fewer than the 6 experts that each token selects. The RoPE is YaRN
# with the attention factor of the real checkpoint.
TINY_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "max_position_embeddings": 65536,
    "num_experts": 8,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 256,
    "shared_expert_intermediate_size": 128,
    "mlp_only_layers": [0],
    "mlp_layer_types": ["dense", "sparse", "sparse"],
    "gating_types": ["per_element"] * 3,
    "rope_parameters": {
        "full_attention": {
            "rope_theta": 500000.0,
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 4096,
            "beta_slow": 1.0,
            "beta_fast": 64.0,
            "attention_factor": 1.4158883083359672,
            "partial_rotary_factor": 1.0,
        }
    },
    # Special-token ids at the top of the tiny vocabulary, apart from the
    # random prompt ids of the tests.
    "bos_token_id": 510,
    "eos_token_id": [511],
    "pad_token_id": 509,
}
TINY_TP = 2
# Standard deviation of the tiny router weight. With inputs of size ~1 it
# gives router logits of about 2, so the top-k choice is clear of near-ties
# that BF16 rounding could flip.
TINY_ROUTER_STD = 0.2
# Standard deviation of the tiny correction bias. The sigmoid scores lie in
# (0, 1), so a bias of this size changes which experts a token selects.
TINY_BIAS_STD = 0.5

COLLECT_TIMEOUT_S = 3600.0


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``LAGUNA_CHECKPOINT_DIR`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the Hugging Face Hub (about
    452 GB).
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


def config_sha256(config: dict) -> str:
    """Return the SHA-256 of ``json.dumps(config, sort_keys=True)``."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def names_fingerprint(names) -> tuple[int, str]:
    """Return ``(count, sha256)`` of a set of tensor names, as pinned above."""
    names = sorted(names)
    return len(names), hashlib.sha256("\n".join(names).encode()).hexdigest()


def native_config_class():
    """Return the transformers ``LagunaConfig`` class (not the plugin subclass)."""
    from transformers.models.laguna.configuration_laguna import LagunaConfig

    return LagunaConfig


def native_config(source: str | dict, **overrides):
    """Build the transformers ``LagunaConfig`` from a directory or a dict.

    The ``auto_map`` entry is dropped: the reference never runs the remote
    code of the checkpoint.
    """
    if isinstance(source, str):
        with open(os.path.join(source, "config.json")) as f:
            values = json.load(f)
    else:
        values = dict(source)
    values.update(overrides)
    values.pop("auto_map", None)
    return native_config_class().from_dict(values)


def tiny_config_dict(**overrides) -> dict:
    """Return the config.json dict of the tiny checkpoint."""
    config = dict(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def _random_hf_model(seed: int, **overrides):
    """Return a transformers ``LagunaForCausalLM`` with random weights in FP32.

    The RMSNorm weights and the correction bias are random too (transformers
    initializes them to 1 and 0), so a norm in the wrong place or a bias that
    is not applied shows up in the outputs.
    """
    from transformers.models.laguna.modeling_laguna import (
        LagunaForCausalLM as HFLagunaForCausalLM,
    )

    torch.manual_seed(seed)
    model = HFLagunaForCausalLM(native_config(tiny_config_dict(**overrides)))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("mlp.gate.weight"):
                param.copy_(TINY_ROUTER_STD * torch.randn_like(param))
            elif name.endswith("e_score_correction_bias"):
                param.copy_(TINY_BIAS_STD * torch.randn_like(param))
    return model.eval()


def hub_layout_state_dict(model) -> dict[str, torch.Tensor]:
    """Return the state dict of a transformers model in the Hub checkpoint layout.

    transformers keeps the experts of a layer as two fused tensors
    (``experts.gate_up_proj`` ``[E, 2 * I, H]`` with the gate rows first, and
    ``experts.down_proj`` ``[E, H, I]``), the correction bias under
    ``mlp.gate`` and the shared expert under ``mlp.shared_experts``. The Hub
    checkpoint stores one ``gate_proj``, ``up_proj`` and ``down_proj`` tensor
    per expert, ``mlp.experts.e_score_correction_bias`` and
    ``mlp.shared_expert``, which is the layout that the implementation loads.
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
        elif name.endswith("mlp.gate.e_score_correction_bias"):
            out[name.replace(".mlp.gate.", ".mlp.experts.")] = tensor
        elif ".mlp.shared_experts." in name:
            out[name.replace(".mlp.shared_experts.", ".mlp.shared_expert.")] = tensor
        else:
            out[name] = tensor
    return {k: v.detach().contiguous().clone() for k, v in out.items()}


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Laguna checkpoint in BF16 into ``directory``.

    The file has the tensor names of the Hub checkpoint (see
    ``hub_layout_state_dict``) and a ``config.json`` with the pinned keys and
    ``TINY_OVERRIDES``.
    """
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    model = _random_hf_model(seed, **overrides)
    tensors = {k: v.to(torch.bfloat16) for k, v in hub_layout_state_dict(model).items()}
    save_file(
        tensors, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"}
    )
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(tiny_config_dict(**overrides), f, indent=2)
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
    """Build the transformers ``LagunaForCausalLM`` from the tiny checkpoint tensors.

    The BF16 checkpoint tensors go into the fused transformers layout by hand,
    so the reference does not depend on the checkpoint conversion of
    ``from_pretrained``. Eager attention.
    """
    from transformers.models.laguna.modeling_laguna import (
        LagunaForCausalLM as HFLagunaForCausalLM,
    )

    config = native_config(checkpoint)
    config._attn_implementation = "eager"
    tensors = read_checkpoint_tensors(checkpoint)
    state = {}
    for name, tensor in tensors.items():
        if ".mlp.experts." in name and "e_score_correction_bias" not in name:
            continue
        name = name.replace(
            ".mlp.experts.e_score_correction_bias", ".mlp.gate.e_score_correction_bias"
        )
        name = name.replace(".mlp.shared_expert.", ".mlp.shared_experts.")
        state[name] = tensor
    for layer, mlp_type in enumerate(config.mlp_layer_types):
        if mlp_type != "sparse":
            continue
        p = f"model.layers.{layer}.mlp.experts."
        experts = range(config.num_experts)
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
    # Build on CPU, not on the meta device: the RoPE buffers are not in the
    # state dict. The FP32 parameters take the BF16 values exactly.
    model = HFLagunaForCausalLM(config)
    model.load_state_dict(state, strict=True)
    return model.to(dtype).eval()


class NativeLagunaReference:
    """``model_loader`` of the integration test: the transformers Laguna model.

    ``vllm_neuron.accuracy.goldens.reference_model.init_hf_model`` loads
    through ``AutoModelForCausalLM`` with ``trust_remote_code=True``. The
    checkpoint's ``auto_map`` names its own modeling file, which imports
    transformers internals with relative imports and does not load from a
    checkpoint directory. This loader calls the transformers
    ``LagunaForCausalLM`` class directly with the transformers
    ``LagunaConfig``, and otherwise does what ``init_hf_model`` does: a BF16
    ``from_pretrained`` with SDPA attention, then a cast to ``dtype``.
    ``from_pretrained`` applies the transformers conversion of the per-expert
    checkpoint tensors.
    """

    def __call__(self, model_checkpoint: str, dtype: torch.dtype, config=None):
        from transformers.models.laguna.modeling_laguna import (
            LagunaForCausalLM as HFLagunaForCausalLM,
        )

        if config is None:
            config = native_config(model_checkpoint)
        model = HFLagunaForCausalLM.from_pretrained(
            model_checkpoint,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if dtype != torch.bfloat16:
            model = model.to(dtype)
        model.eval()
        print(f"[RefModel] Loaded transformers LagunaForCausalLM, dtype={dtype}")
        return model


# =============================================================================
# MPExecutor ranks
# =============================================================================


def set_mock_vllm_config(ep_enabled: bool) -> None:
    """Make ``vllm.config.get_current_vllm_config`` return a config with EP set.

    ``MPExecutor`` ranks run without a vLLM engine, and the MoE block reads
    ``parallel_config.enable_expert_parallel`` and
    ``parallel_config.data_parallel_size`` from the current vLLM config. Call
    this in the rank process, before the model is built.
    """
    from unittest.mock import MagicMock

    import vllm.config as vllm_config_module

    mock_config = MagicMock()
    mock_config.parallel_config.enable_expert_parallel = ep_enabled
    mock_config.parallel_config.data_parallel_size = 1
    mock_config.cache_config.cache_dtype = "auto"
    vllm_config_module.get_current_vllm_config = lambda: mock_config
