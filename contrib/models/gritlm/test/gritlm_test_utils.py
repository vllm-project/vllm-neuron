# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GritLM-7B (``parasail-ai/GritLM-7B-vllm``) contrib tests.

This file sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

It holds:

* the pinned checkpoint id, revision and ``config.json`` (copied here, so the
  CPU tests need no download), and the checkpoint resolution of the
  integration test (``GRITLM_CHECKPOINT_PATH``, or a download of the pinned
  revision);
* the HF reference loader. The checkpoint's ``auto_map`` points at remote
  modeling code written for transformers 4.37; the tests load the built-in
  transformers ``MistralForCausalLM`` instead, which reads the same weights
  (``model_type`` is ``mistral``);
* a tiny random-weight checkpoint with the GritLM layout for the CPU tests;
* a stand-in for a safetensors slice and a stub of the TP groups, so that the
  CPU tests can build the model and run its weight loaders in one process.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from _local_src import src_module

MODEL_ID = "parasail-ai/GritLM-7B-vllm"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "d6ec7afefec5032020b47db967a86e556312c957"
ARCHITECTURE = "GritLM"
# The factory class that the tests register under ARCHITECTURE.
FACTORY_CLASS = "GritLMForCausalLM"
# Namespaces the cached HF goldens: the built-in transformers Mistral class
# at the pinned revision.
GOLDEN_VARIANT = f"transformers_builtin_mistral_rev_{HF_REVISION[:12]}"

CHECKPOINT_ENV = "GRITLM_CHECKPOINT_PATH"

# config.json of the pinned revision.
PINNED_CONFIG = {
    "_name_or_path": "GritLM/GritLM-7B",
    "model_type": "mistral",
    "architectures": ["GritLM"],
    "auto_map": {
        "AutoModel": "modeling_gritlm7b.MistralModel",
        "AutoModelForCausalLM": "modeling_gritlm7b.MistralForCausalLM",
        "AutoModelForSequenceClassification": (
            "modeling_gritlm7b.MistralForSequenceClassification"
        ),
    },
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "id2label": {"0": "LABEL_0"},
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "label2id": {"LABEL_0": 0},
    "max_position_embeddings": 32768,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.37.2",
    "use_cache": True,
    "vocab_size": 32000,
}

# Keys of config.json that are not MistralConfig arguments.
_NON_CONFIG_KEYS = ("auto_map", "_name_or_path", "transformers_version")

# A tiny GritLM layout for the CPU tests. At TP 2 each rank has 4 query heads
# and 1 KV head of size 128, the per-rank attention geometry of GritLM-7B at
# TP 8.
TINY_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 1024,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 4096,
}


def hf_config(**overrides):
    """Return the transformers ``MistralConfig`` of the pinned config.json.

    ``AutoConfig`` reads the same ``config.json`` into this class: the
    ``auto_map`` has no config entry, and ``model_type`` is ``mistral``.
    """
    from transformers import MistralConfig

    config_dict = {k: v for k, v in PINNED_CONFIG.items() if k not in _NON_CONFIG_KEYS}
    config_dict.update(overrides)
    return MistralConfig(**config_dict)


def load_hf_mistral(model_checkpoint, dtype, config=None):
    """Load the HF reference with the ``MistralForCausalLM`` of transformers.

    The ``model_loader`` of ``get_cached_reference_goldens``. The checkpoint's
    ``auto_map`` points at remote modeling code written for transformers 4.37;
    the reference uses the built-in class of the installed transformers
    instead. It implements the same Mistral architecture and reads the same
    weights (the safetensors files; the checkpoint also has ``.bin`` copies).
    """
    from transformers import MistralForCausalLM

    kwargs = {"dtype": dtype, "attn_implementation": "sdpa"}
    if config is not None:
        kwargs["config"] = config
    model = MistralForCausalLM.from_pretrained(model_checkpoint, **kwargs)
    model.eval()
    return model


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    ``GRITLM_CHECKPOINT_PATH`` if set, otherwise the pinned revision from the
    HuggingFace hub (about 15 GB of safetensors).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not (Path(path) / "config.json").is_file():
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
                f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
    )


def write_pinned_config(model_dir: str) -> str:
    """Write the pinned ``config.json`` into ``model_dir`` and return the path."""
    path = Path(model_dir) / "config.json"
    path.write_text(json.dumps(PINNED_CONFIG, indent=2))
    return str(path)


def make_tiny_checkpoint(model_dir: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny GritLM checkpoint (BF16) in ``model_dir``.

    The checkpoint has the GritLM layout: ``architectures`` ``["GritLM"]``,
    ``model_type`` ``mistral``, the ``auto_map`` of the real checkpoint (with
    no remote code next to it), the 4096-token sliding window, the Mistral
    tensor names and an untied LM head. The norm weights are random so that a
    misplaced norm changes the logits, and the Q/K weights are scaled up so
    that the attention scores depend on the position.
    """
    from transformers import MistralForCausalLM

    config = hf_config(**{**TINY_OVERRIDES, **overrides})
    torch.manual_seed(seed)
    model = MistralForCausalLM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(("q_proj.weight", "k_proj.weight")):
                param.mul_(4.0)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    # save_pretrained writes the class name; use the GritLM architecture string
    # and the auto_map of the real checkpoint (vLLM must not need its remote
    # code).
    config_path = Path(model_dir) / "config.json"
    saved = json.loads(config_path.read_text())
    saved["architectures"] = [ARCHITECTURE]
    saved["auto_map"] = PINNED_CONFIG["auto_map"]
    config_path.write_text(json.dumps(saved, indent=2))
    return model_dir


# =============================================================================
# Single-process stubs
# =============================================================================

_NEURON_PARALLEL_STATE = "vllm_neuron.parallel.neuron_parallel_state"


class FakeSafeSlice:
    """Stand-in for a safetensors ``PySafeSlice`` backed by a ``torch.Tensor``.

    The weight-loader transforms take checkpoint slices. This class lets a test
    drive them without a checkpoint file.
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


def _group(world_size: int, rank: int) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        device_group=None,
        rank_in_group_tensor=torch.tensor(rank),
    )


@contextlib.contextmanager
def stub_tp(world_size: int, rank: int):
    """Give the model a TP group of ``world_size`` without a process group.

    The attention, MLP, embedding and LM head use the TP group. The data
    parallel and decode context parallel groups have size 1.
    """
    tp = _group(world_size, rank)
    one = _group(1, 0)
    groups = {
        "get_neuron_attention_dp_group": one,
        "get_neuron_attention_tp_group": tp,
        "get_neuron_mlp_tp_group": tp,
        "get_neuron_mlp_dp_group": one,
        "get_neuron_embedding_tp_group": tp,
        "get_neuron_embedding_dp_group": one,
        "get_neuron_lm_head_tp_group": tp,
        "get_neuron_lm_head_dp_group": one,
    }
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(src_module("model"), "get_tp_group", return_value=tp)
        )
        stack.enter_context(
            patch("vllm.distributed.parallel_state.get_dcp_group", return_value=one)
        )
        for name, value in groups.items():
            stack.enter_context(
                patch(f"{_NEURON_PARALLEL_STATE}.{name}", return_value=value)
            )
        stack.enter_context(
            patch(
                f"{_NEURON_PARALLEL_STATE}.get_neuron_attention_dp_rank",
                return_value=0,
            )
        )
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=world_size)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield
