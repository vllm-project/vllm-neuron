# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the HunYuan Dense V1 (tencent/Hunyuan-7B-Instruct) tests.

This file travels with the model, so nothing outside
``contrib/models/hunyuan_v1_dense/`` is needed. It sits at the ``test/`` root
because ``test/unit`` and ``test/integration`` both import it
(``test/conftest.py`` puts this directory on ``sys.path``).

The checkpoint comes from one of two sources:

1. ``HUNYUAN_7B_CHECKPOINT_PATH``, a local directory that holds the checkpoint.
   The directory itself or its ``files/`` subdirectory is accepted.
2. Without it, ``huggingface_hub.snapshot_download`` at the pinned revision.

The checkpoint is about 15 GB, so the unit tests never download it: they
call :func:`local_checkpoint_or_skip` and skip when
``HUNYUAN_7B_CHECKPOINT_PATH`` is not set. Only the integration test, which
needs Neuron hardware anyway, calls :func:`resolve_checkpoint`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

MODEL_ID = "tencent/Hunyuan-7B-Instruct"
# Every test pins this HuggingFace revision of MODEL_ID.
HF_REVISION = "6fd6ecb05e76589bc43b79f49e3619445c6b4593"
ARCHITECTURE = "HunYuanDenseV1ForCausalLM"
CHECKPOINT_ENV = "HUNYUAN_7B_CHECKPOINT_PATH"

# The TP degree of the device test and of the TP 8 loading test. 32 Q heads
# and 8 KV heads give 4 Q heads and 1 KV head on each rank.
WORLD_SIZE = 8

_REQUIRED_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def missing_files(path: Path) -> list[str]:
    """Return the names of the checkpoint files that are not in ``path``."""
    missing = [name for name in _REQUIRED_FILES if not (path / name).is_file()]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        with open(index) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        missing += [s for s in shards if not (path / s).is_file()]
    return missing


def _complete_dir(root: Path) -> tuple[Path | None, list[str]]:
    """Return the complete checkpoint directory under ``root``, and the notes."""
    notes = []
    for candidate in (root, root / "files"):
        if not candidate.is_dir():
            notes.append(f"{candidate}: directory does not exist")
            continue
        missing = missing_files(candidate)
        if not missing:
            return candidate, notes
        notes.append(f"{candidate}: missing {missing[:6]}")
    return None, notes


def _checkpoint_from_env() -> str | None:
    """Return the checkpoint in ``HUNYUAN_7B_CHECKPOINT_PATH``, or None if unset.

    Raises:
        RuntimeError: If the variable is set but holds no complete checkpoint.
    """
    value = os.environ.get(CHECKPOINT_ENV, "").strip()
    if not value:
        return None
    found, notes = _complete_dir(Path(value))
    if found is None:
        raise RuntimeError(
            f"{CHECKPOINT_ENV}={value!r} holds no complete {MODEL_ID} checkpoint: "
            f"{notes}. Set it to a snapshot of revision {HF_REVISION}."
        )
    return str(found)


def local_checkpoint_or_skip() -> str:
    """Return the local checkpoint, or skip the test if none is configured."""
    import pytest

    path = _checkpoint_from_env()
    if path is None:
        pytest.skip(
            f"Set {CHECKPOINT_ENV} to a local snapshot of {MODEL_ID} at revision "
            f"{HF_REVISION} (about 15 GB) to run this test."
        )
    return path


def resolve_checkpoint() -> str:
    """Return a local directory that holds the pinned checkpoint.

    Use ``HUNYUAN_7B_CHECKPOINT_PATH`` if it is set. Otherwise download the
    pinned revision from the HuggingFace hub (about 15 GB).
    """
    path = _checkpoint_from_env()
    if path is not None:
        return path

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )
    found, notes = _complete_dir(Path(path))
    if found is None:
        raise RuntimeError(
            f"The download of {MODEL_ID} at revision {HF_REVISION} is not "
            f"complete: {notes}"
        )
    return str(found)


# The BOS token of the checkpoint's tokenizer. The chat template opens every
# user turn with it, and the ``hunyuan_v1_dense`` tokenizer mode adds it.
BOS_TOKEN = "<|startoftext|>"


def write_tiny_tokenizer(path: str | Path, vocab_size: int) -> int:
    """Save a word-level tokenizer with the checkpoint's BOS token to ``path``.

    Like the checkpoint's ``tokenizer.json``, it adds no special token when it
    encodes. The words ``w3`` to ``w<vocab_size - 1>`` map to their own ids.

    Returns:
        The id of the BOS token.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, BOS_TOKEN: 1, "<|eos|>": 2}
    vocab.update({f"w{i}": i for i in range(3, vocab_size)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token="<|eos|>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(str(path))
    return vocab[BOS_TOKEN]
