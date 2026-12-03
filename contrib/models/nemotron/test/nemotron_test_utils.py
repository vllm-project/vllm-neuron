# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Nemotron (nvidia/Minitron-8B-Base) contrib tests.

This file travels with the model. It sits at the ``test/`` root because
``test/unit`` and ``test/integration`` both import it (``test/conftest.py``
puts this directory on ``sys.path``). The implementation under ``src/`` is
reached through ``_local_src``.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), its
  ``config.json`` and its geometry.
- ``resolve_checkpoint``: ``MINITRON_CHECKPOINT_PATH`` points at a local copy
  of the checkpoint. Without it, the function downloads the pinned revision
  from the HuggingFace Hub (about 16.5 GB; the ``nemo/`` folder of the
  repository is not downloaded).
- ``pinned_metadata_dir``: the ``config.json`` and tokenizer files of the
  pinned revision, from ``MINITRON_CHECKPOINT_PATH`` or the Hub.
- ``checkpoint_or_skip``: the checkpoint path, or a pytest skip when
  ``MINITRON_CHECKPOINT_PATH`` is not set. The real-checkpoint CPU tests use
  it, so a run without the checkpoint does not download 16.5 GB.
- Picklable ``model_load`` functions for ``MPExecutor``.
"""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from _local_src import src_module, src_package

MODEL_ID = "nvidia/Minitron-8B-Base"
HF_REVISION = "e2c30f2d4c8751f21b33be2b403d10d5f373ffc1"
CHECKPOINT_ENV = "MINITRON_CHECKPOINT_PATH"
ARCHITECTURE = "NemotronForCausalLM"

# The single-node TP of the integration test. 48 query heads and 8 KV heads
# give 6 query heads and 1 KV head on each of the 8 ranks.
TP_SIZE = 8

# config.json of MODEL_ID at HF_REVISION, without "_name_or_path".
PINNED_CONFIG = {
    "architectures": ["NemotronForCausalLM"],
    "bos_token_id": 2,
    "eos_token_id": 3,
    "hidden_act": "relu2",
    "hidden_size": 4096,
    "initializer_range": 0.0134,
    "intermediate_size": 16384,
    "max_position_embeddings": 4096,
    "model_type": "nemotron",
    "num_attention_heads": 48,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "norm_eps": 1e-05,
    "rope_theta": 10000,
    "partial_rotary_factor": 0.5,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.44.0",
    "use_cache": True,
    "vocab_size": 256000,
    "head_dim": 128,
}

# Minitron-8B-Base geometry (from PINNED_CONFIG).
HIDDEN = 4096
INTERMEDIATE = 16384
NUM_LAYERS = 32
NUM_Q_HEADS = 48
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROTARY_DIM = 64
VOCAB_SIZE = 256000
ROPE_THETA = 10000.0
NORM_EPS = 1e-5

# The checkpoint files that the model reads. The repository also has a
# ``nemo/`` folder with a second 16.5 GB copy of the weights; skip it.
CHECKPOINT_PATTERNS = ["*.json", "*.bin", "*.model", "*.txt"]

# The config and tokenizer files, without the weights.
METADATA_PATTERNS = ["*.json", "*.model"]


def resolve_checkpoint() -> str:
    """Return a local directory with the pinned Minitron-8B-Base checkpoint.

    Set ``MINITRON_CHECKPOINT_PATH`` to use a local copy. Otherwise download
    the pinned revision from the HuggingFace Hub.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local} has no config.json. Set the variable "
                "to a Minitron-8B-Base checkpoint directory."
            )
        return local

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def pinned_metadata_dir() -> str:
    """Return a directory with the config and tokenizer files of the pinned revision.

    The directory is ``MINITRON_CHECKPOINT_PATH`` when it is set. Otherwise
    the function downloads only ``config.json`` and the tokenizer files at
    ``HF_REVISION`` (about 23 MB), never the weights.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=METADATA_PATTERNS
    )


def checkpoint_or_skip() -> str:
    """Return ``MINITRON_CHECKPOINT_PATH``, or skip the calling test."""
    if not os.environ.get(CHECKPOINT_ENV):
        pytest.skip(
            f"Set {CHECKPOINT_ENV} to a local Minitron-8B-Base checkpoint "
            "(16.5 GB) to run the real-checkpoint CPU tests."
        )
    return resolve_checkpoint()


# =============================================================================
# MPExecutor model loads (top-level, so that functools.partial can pickle them)
# =============================================================================


class FullModelProbe(nn.Module):
    """Give the parent process selected parts of one loaded rank."""

    def __init__(self, model: nn.Module, coverage: torch.Tensor):
        super().__init__()
        self.model = model
        self.coverage = coverage

    @torch.no_grad()
    def forward(self, op: str, x: torch.Tensor):
        layers = self.model.model.layers
        if op == "coverage":
            return self.coverage
        if op == "weights":
            attn = layers[0].self_attn
            last = layers[len(layers) - 1].self_attn
            embed = self.model.model.embed_tokens.weight
            lm_head = self.model.lm_head.weight
            return (
                attn.qkv_proj_weight,
                last.qkv_proj_weight,
                attn.o_proj_weight,
                layers[0].mlp.up_proj_weight,
                layers[0].mlp.down_proj_weight,
                layers[0].input_layernorm.weight,
                layers[0].input_layernorm.bias,
                self.model.model.norm.weight,
                torch.cat((embed[:16], embed[-16:])),
                torch.cat((lm_head[:16], lm_head[-16:])),
            )
        if op == "norm":
            return layers[0].input_layernorm(x)
        if op == "mlp_prefill":
            return layers[0].mlp(x, is_prefill=True)
        if op == "mlp_decode":
            return layers[0].mlp(x, is_prefill=False)
        raise ValueError(f"Unknown probe op {op!r}.")


def full_model_load(checkpoint_path: str) -> nn.Module:
    """Build the full model on one rank, load its shard and wrap it in a probe.

    The coverage tensor holds ``[num_params, num_meta_or_empty,
    num_nonfinite, num_unexpected_checkpoint_keys]``.
    """
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_package().NemotronForCausalLM
    impl_cls = src_module("model").NemotronForCausalLM
    open_checkpoint = src_module("checkpoints").open_checkpoint

    hf_config = AutoConfig.from_pretrained(checkpoint_path)
    model = factory.from_configs(hf_config, NeuronConfig())
    assert type(model) is impl_cls
    num_layers = hf_config.num_hidden_layers
    assert len(model.model.layers) == num_layers
    model.load_weights(checkpoint_path, torch.device("cpu"), None)

    mappings = model.checkpoint_mappings(num_layers)
    referenced = set()
    num_params = num_meta = num_nonfinite = 0
    for name, param in model.named_parameters():
        num_params += 1
        keys = mappings.get(name, name)
        referenced.update(keys if isinstance(keys, list) else [keys])
        if param.is_meta or param.numel() == 0:
            num_meta += 1
        elif not torch.isfinite(param.float()).all():
            num_nonfinite += 1
    names = open_checkpoint(checkpoint_path).get_tensor_names()
    num_unexpected = len(names - referenced)
    coverage = torch.tensor([num_params, num_meta, num_nonfinite, num_unexpected])
    return FullModelProbe(model, coverage)
