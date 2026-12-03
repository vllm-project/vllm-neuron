# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the IQuest Loop Coder tests.

This file holds the checkpoint helpers, the tiny random checkpoints and the
weight-loader drivers that the tests in this folder share. It sits at the
``test/`` root because ``test/unit`` and ``test/integration`` both import it
(``test/conftest.py`` puts this directory on ``sys.path``). The implementation
under ``src/`` is reached through ``_local_src``; the reference model is in
``loopcoder_reference.py``.

Checkpoint resolution:

* ``IQUESTLOOPCODER_CHECKPOINT_PATH`` points at a local copy of the pinned
  revision. Without it, the integration test downloads the pinned revision
  (about 80 GB).
* The CPU tests read only the checkpoint metadata (``config.json``, the weight
  index, the tokenizer and the remote config, tokenizer and modeling code,
  about 1.5 MB). Without the variable, they download those files of the
  pinned revision from the HuggingFace hub, and they skip when the hub cannot
  be reached.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from torch import nn

MODEL_ID = "IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "61e8589747f6987ec7725e4ffe205f7a84561bd2"
ARCHITECTURE = "IQuestLoopCoderForCausalLM"
CHECKPOINT_ENV = "IQUESTLOOPCODER_CHECKPOINT_PATH"

# The goldens come from the reference in ``loopcoder_reference.py``, not from
# the remote modeling code. The variant ties the cached goldens to that
# reference and to the pinned checkpoint revision.
GOLDEN_VARIANT = f"loopcoder_reference_v1_rev_{HF_REVISION[:12]}"

# Geometry of the pinned checkpoint.
NUM_LAYERS = 80
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 27648
NUM_Q_HEADS = 40
NUM_KV_HEADS = 8
HEAD_DIM = 128
VOCAB_SIZE = 76800
LOOP_WINDOW = 64
# 80 layers x 9 tensors, 80 loop gates x 2 tensors, the embedding, the final
# norm and the LM head.
NUM_CHECKPOINT_KEYS = 883

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]


# =============================================================================
# Checkpoint resolution
# =============================================================================


def _checked(path: str) -> str:
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def metadata_path() -> str:
    """Return a directory with the checkpoint metadata of the pinned revision.

    The directory holds ``config.json``, ``model.safetensors.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Skip the
    calling test when ``IQUESTLOOPCODER_CHECKPOINT_PATH`` is not set and the
    hub cannot be reached.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
        )
    except Exception as e:  # noqa: BLE001 - any hub failure skips the test
        pytest.skip(
            f"Cannot download the {MODEL_ID} metadata ({type(e).__name__}: {e}). "
            f"Set {CHECKPOINT_ENV} to a local copy of the checkpoint."
        )


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``IQUESTLOOPCODER_CHECKPOINT_PATH`` if
    set, otherwise the pinned revision from the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=_METADATA_PATTERNS + ["*.safetensors"],
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read ``config.json`` of a checkpoint as a dictionary."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def read_weight_map(checkpoint: str) -> dict[str, str]:
    """Return the tensor-name to file-name map of the sharded checkpoint."""
    with open(Path(checkpoint) / "model.safetensors.index.json") as f:
        return json.load(f)["weight_map"]


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer with its remote code."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def integration_test_module():
    """Load ``test/integration/test_model.py`` as a module.

    The unit tests use its prompt builder and its ``_full_vocab_generate_fn``,
    so they check the code that the integration test runs.
    """
    import importlib.util

    path = Path(__file__).resolve().parent / "integration" / "test_model.py"
    spec = importlib.util.spec_from_file_location(
        "iquestloopcoder_integration_test_model", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =============================================================================
# Tiny random checkpoints
# =============================================================================


def tiny_config(**overrides) -> dict:
    """Return a small IQuest Loop Coder config dictionary.

    The default geometry has 6 Q heads, 2 KV heads and head_dim 128: at TP 2
    each rank has 3 real Q heads in its KV group, padded to 4 (the 40-head
    checkpoint at TP 8 has 5, padded to 6). The window is 8 tokens.
    """
    config = {
        "vocab_size": 256,
        "hidden_size": 768,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "loop_num": 2,
        "loop_window_size": 8,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    config.update(overrides)
    return config


def random_state(cfg: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return random BF16 weights with the HF key names for ``cfg``."""
    gen = torch.Generator().manual_seed(seed)
    hidden, inter, vocab = (
        cfg["hidden_size"],
        cfg["intermediate_size"],
        cfg["vocab_size"],
    )
    head_dim = cfg["head_dim"]
    n_q, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]

    def w(*shape, scale=0.02):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    def norm(n):
        return (1.0 + 0.1 * torch.randn(n, generator=gen)).to(torch.bfloat16)

    state = {
        "model.embed_tokens.weight": w(vocab, hidden, scale=1.0),
        "model.norm.weight": norm(hidden),
        "lm_head.weight": w(vocab, hidden),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        state.update(
            {
                f"{p}.input_layernorm.weight": norm(hidden),
                f"{p}.post_attention_layernorm.weight": norm(hidden),
                f"{p}.self_attn.q_proj.weight": w(n_q * head_dim, hidden),
                f"{p}.self_attn.k_proj.weight": w(n_kv * head_dim, hidden),
                f"{p}.self_attn.v_proj.weight": w(n_kv * head_dim, hidden),
                f"{p}.self_attn.o_proj.weight": w(hidden, n_q * head_dim),
                f"{p}.mlp.gate_proj.weight": w(inter, hidden),
                f"{p}.mlp.up_proj.weight": w(inter, hidden),
                f"{p}.mlp.down_proj.weight": w(hidden, inter),
                # A large gate weight gives gate values away from 0.5, so a
                # defect in the global or in the local branch changes the output.
                f"model.gate_projections.{i}.weight": w(n_q, head_dim, scale=0.5),
                f"model.gate_projections.{i}.bias": w(n_q, scale=0.5),
            }
        )
    return state


def write_tiny_checkpoint(
    model_dir: str, cfg: dict, remote_code_dir: str | None = None
) -> dict[str, torch.Tensor]:
    """Write a random-weight checkpoint with ``cfg`` into ``model_dir``.

    With ``remote_code_dir``, the remote config code of the checkpoint is
    copied in and named in ``auto_map``, so that vLLM can load the config
    with ``trust_remote_code``.

    Returns:
        The written tensors.
    """
    from safetensors.torch import save_file

    os.makedirs(model_dir, exist_ok=True)
    config = {"architectures": [ARCHITECTURE], "model_type": "iquestloopcoder", **cfg}
    if remote_code_dir is not None:
        real = read_raw_config(remote_code_dir)
        auto_config = real["auto_map"]["AutoConfig"]
        code_file = auto_config.split(".")[0] + ".py"
        shutil.copy(
            os.path.join(remote_code_dir, code_file), os.path.join(model_dir, code_file)
        )
        config["auto_map"] = {"AutoConfig": auto_config}
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    state = random_state(cfg)
    save_file(
        state, os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"}
    )
    index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in state}}
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    return state


# =============================================================================
# Weight-loader drivers
# =============================================================================


class FakeSafeSlice:
    """Stand-in for a safetensors ``PySafeSlice`` backed by a ``torch.Tensor``.

    The weight-loader transforms take checkpoint slices. This class lets a test
    drive them without a checkpoint file. It supports slicing and the shape and
    dtype queries only.
    """

    __slots__ = ("_t",)

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def __getitem__(self, idx):
        return self._t[idx]

    def get_shape(self):
        return list(self._t.shape)

    def get_dtype(self):
        return str(self._t.dtype).replace("torch.", "")


def load_weights_from_slices(
    module: nn.Module,
    tensors: dict[str, torch.Tensor],
    mappings: dict,
    rank: int,
) -> dict[str, torch.Tensor]:
    """Run the weight loader of each parameter of ``module`` on HF tensors.

    ``mappings`` maps the parameter names of ``module`` to HF keys. Returns
    the rank-local state dict of ``module``.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    state_dict: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        keys = mappings.get(name, name)
        if not isinstance(keys, list):
            keys = [keys]
        slices = [FakeSafeSlice(tensors[k]) for k in keys]
        state_dict[name] = get_weight_loader(param).load(slices, rank)
    return state_dict
