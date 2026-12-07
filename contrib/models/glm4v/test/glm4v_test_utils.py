# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GLM-4.6V (zai-org/GLM-4.6V-Flash) contrib tests.

Checkpoint resolution:

* ``GLM4V_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
  The integration test reads the weights (about 20 GB) from it, or downloads
  the pinned revision when it is not set.
* Without it, the CPU tests that read only the checkpoint metadata
  (``config.json``, ``model.safetensors.index.json`` and the tokenizer files)
  download those files of the pinned revision from the HuggingFace Hub. They
  skip when the Hub cannot be reached.

Example::

    utils = _local_src.helper("glm4v_test_utils")
    config_dict = utils.load_config_dict(utils.metadata_path())
"""

from __future__ import annotations

import json
import os

import pytest
import torch

MODEL_ID = "zai-org/GLM-4.6V-Flash"
#: The pinned checkpoint revision of every test in this folder.
HF_REVISION = "411bb4d77144a3f03accbf4b780f5acb8b7cde4e"
#: The architecture string in the checkpoint's config.json.
ARCHITECTURE = "Glm4vForConditionalGeneration"
#: A local snapshot of HF_REVISION.
CHECKPOINT_ENV = "GLM4V_CHECKPOINT_PATH"

_METADATA_PATTERNS = ["*.json", "tokenizer*"]
#: The files that the engine and the reference read: the configs, the
#: tokenizer, the chat template and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "tokenizer*"]


def _checked(path: str) -> str:
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def metadata_path() -> str:
    """Return a directory with the checkpoint metadata of the pinned revision.

    The directory holds ``config.json``, ``model.safetensors.index.json`` and
    the tokenizer files, and possibly the weights. Skip the calling test when
    ``GLM4V_CHECKPOINT_PATH`` is not set and the Hub cannot be reached.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
        )
    except Exception as e:  # noqa: BLE001 - any Hub failure skips the test
        pytest.skip(
            f"Cannot download the {MODEL_ID} metadata ({type(e).__name__}: {e}). "
            f"Set {CHECKPOINT_ENV} to a local copy of the checkpoint."
        )


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``GLM4V_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace Hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def load_config_dict(checkpoint_path: str) -> dict:
    with open(os.path.join(checkpoint_path, "config.json")) as f:
        return json.load(f)


def load_weight_index(checkpoint_path: str) -> dict[str, str]:
    """Return the checkpoint ``weight_map`` (tensor name -> shard file)."""
    with open(os.path.join(checkpoint_path, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


class MockSlice:
    """Mock checkpoint slice with ``__getitem__`` and ``get_shape``."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return list(self.tensor.shape)
