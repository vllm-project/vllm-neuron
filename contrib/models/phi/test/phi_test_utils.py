# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers for the Phi (microsoft/phi-2) tests.

It sits at the ``test/`` root because ``test/unit`` and ``test/integration``
both import it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``test/_local_src.py``.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), its ``config.json``
  and its geometry. ``PHI_CHECKPOINT_PATH`` points at a local copy.
- Random-weight tiny checkpoints in float16, the dtype of microsoft/phi-2, so
  the CPU tests need no download. They keep head_dim 80 and the 0.4 partial
  rotary factor (rotary dim 32).
- A fake TP group for the single-process component tests, and a picklable
  ``model_load`` function for the ``MPExecutor`` MLP test.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import torch

MODEL_ID = "microsoft/phi-2"
# Revision of the checkpoint that the tests validate. The golden cache key of
# the integration test includes it, so another revision cannot reuse a stale
# golden.
HF_REVISION = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
CHECKPOINT_ENV = "PHI_CHECKPOINT_PATH"
ARCHITECTURE = "PhiForCausalLM"

# 32 query heads and 32 KV heads (MHA). TP 8 gives 4 query heads and 4 KV heads
# on each rank. TP 8 is the tensor-parallel size of the integration test, on
# one trn2.48xlarge.
TP_SIZE = 8
# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, set explicitly by the
# integration test and the serve command. Each of the 8 ranks is one physical
# NeuronCore with 12 GiB of HBM, and holds about 0.7 GiB of the BF16 weights.
LOGICAL_NC_CONFIG = 1

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "_name_or_path": "microsoft/phi-2",
    "architectures": ["PhiForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 50256,
    "embd_pdrop": 0.0,
    "eos_token_id": 50256,
    "hidden_act": "gelu_new",
    "hidden_size": 2560,
    "initializer_range": 0.02,
    "intermediate_size": 10240,
    "layer_norm_eps": 1e-05,
    "max_position_embeddings": 2048,
    "model_type": "phi",
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 32,
    "partial_rotary_factor": 0.4,
    "qk_layernorm": False,
    "resid_pdrop": 0.1,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "float16",
    "transformers_version": "4.37.0",
    "use_cache": True,
    "vocab_size": 51200,
}

NUM_LAYERS = 32
NUM_HEADS = 32
HEAD_DIM = 80
ROTARY_DIM = 32
# The decode kernel RoPE width that the head-channel permutation targets.
ROPE_SPAN = 64
HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 10240
VOCAB_SIZE = 51200
# 5 global tensors (embedding, final LayerNorm weight and bias, lm_head weight
# and bias) and 14 tensors in each layer: q/k/v/dense, fc1/fc2 and
# input_layernorm, each with a weight and a bias.
NUM_CHECKPOINT_TENSORS = 5 + 14 * NUM_LAYERS

# A tiny checkpoint with the per-head geometry of microsoft/phi-2: hidden 1280
# and 16 heads give head_dim 80, and partial_rotary_factor 0.4 gives rotary_dim
# 32. At TP 2 a rank holds 8 heads and 1280 MLP channels.
TINY_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 1280,
    "intermediate_size": 2560,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "max_position_embeddings": 256,
    "resid_pdrop": 0.0,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
TINY_TP = 2

_LOCAL_SRC_NAME = "contrib_phi_local_src"


# =============================================================================
# The src/ package
# =============================================================================


def local_src() -> ModuleType:
    """Return ``test/_local_src.py``, loaded by file location under a unique name.

    A plain ``import _local_src`` would resolve to whichever contrib model
    pytest collected first, so the helper is loaded under a name that is unique
    to this model.
    """
    if _LOCAL_SRC_NAME not in sys.modules:
        path = Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(_LOCAL_SRC_NAME, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_LOCAL_SRC_NAME] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[_LOCAL_SRC_NAME]
            raise
    return sys.modules[_LOCAL_SRC_NAME]


def src_package() -> ModuleType:
    """Return this model's ``src`` package."""
    return local_src().src_package()


def src_module(name: str) -> ModuleType:
    """Return a module of this model's ``src`` package, for example ``"model"``."""
    return local_src().src_module(name)


# =============================================================================
# Checkpoints
# =============================================================================


def local_checkpoint() -> str | None:
    """Return the directory in ``PHI_CHECKPOINT_PATH``, or None if unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
            f"{CHECKPOINT_ENV} to a directory with the checkpoint."
        )
    return path


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``PHI_CHECKPOINT_PATH`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace Hub (about
    5.6 GB).
    """
    path = local_checkpoint()
    if path is not None:
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def tiny_hf_config(overrides: dict):
    """Return the HF ``PhiConfig`` of a tiny checkpoint."""
    from transformers import PhiConfig as HFPhiConfig

    values = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k
        not in (
            "_name_or_path",
            "architectures",
            "model_type",
            "transformers_version",
            "torch_dtype",
        )
    }
    values.update(overrides)
    config = HFPhiConfig(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, overrides: dict, seed: int = 42) -> str:
    """Save a random-weight tiny Phi checkpoint in float16 into ``directory``.

    The biases and the LayerNorm parameters are random too, so that a missing
    bias or a wrong LayerNorm shows in the logits. A larger lm_head scale
    spreads the logits, so that the greedy token is clear of a near tie.
    """
    from transformers import PhiForCausalLM as HFPhiForCausalLM

    torch.manual_seed(seed)
    model = HFPhiForCausalLM(tiny_hf_config(overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.normal_(0.0, 0.05)
            elif "layernorm" in name and name.endswith("weight"):
                param.normal_(1.0, 0.1)
        model.lm_head.weight.mul_(8.0)
    model.to(torch.float16).save_pretrained(directory)
    return directory


# =============================================================================
# Single-process and MPExecutor helpers
# =============================================================================


class FakeTPGroup:
    """The attributes of a vLLM TP group that ``src/model.py`` reads."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def patch_tp_group(monkeypatch, world_size: int, rank: int) -> None:
    """Make ``get_tp_group()`` in ``src/model.py`` return a fake TP group."""
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )


MLP_HIDDEN = 512
MLP_INTERMEDIATE = 2048


def mlp_reference_weights():
    """Return ``(fc1_w, fc1_b, fc2_w, fc2_b)`` in the HF ``[out, in]`` layout."""
    gen = torch.Generator().manual_seed(42)
    fc1_w = torch.randn(MLP_INTERMEDIATE, MLP_HIDDEN, generator=gen) * 0.05
    fc1_b = torch.randn(MLP_INTERMEDIATE, generator=gen) * 0.1
    fc2_w = torch.randn(MLP_HIDDEN, MLP_INTERMEDIATE, generator=gen) * 0.05
    fc2_b = torch.randn(MLP_HIDDEN, generator=gen) * 0.1
    return fc1_w, fc1_b, fc2_w, fc2_b


def load_phi_mlp(world_size: int):
    """``model_load`` for ``MPExecutor``: build the ``PhiMLP`` shard of a rank."""
    import torch.distributed as dist

    config_module = src_module("config")
    rank = dist.get_rank()
    cfg = config_module.PhiConfig(
        hidden_size=MLP_HIDDEN, intermediate_size=MLP_INTERMEDIATE
    )
    mlp = src_module("model").PhiMLP(cfg)
    fc1_w, fc1_b, fc2_w, fc2_b = mlp_reference_weights()
    shard = MLP_INTERMEDIATE // world_size
    cols = slice(rank * shard, (rank + 1) * shard)
    state = {
        "fc1_weight": fc1_w.T[:, cols].contiguous(),
        "fc1_bias": fc1_b[cols].unsqueeze(0),
        "fc2_weight": fc2_w.T[cols, :].contiguous(),
        "fc2_bias": fc2_b.unsqueeze(0),
    }
    state = {k: v.to(config_module.PHI_COMPUTE_DTYPE) for k, v in state.items()}
    mlp.load_state_dict(state, strict=True, assign=True)
    return mlp
