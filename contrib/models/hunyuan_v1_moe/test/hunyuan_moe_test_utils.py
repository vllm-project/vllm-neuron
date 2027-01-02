# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the HunYuan-MoE-V1 (tencent/Hunyuan-A13B-Instruct) tests.

This file travels with the model, so nothing outside
``contrib/models/hunyuan_v1_moe/`` is needed. It sits at the ``test/`` root
because ``test/unit`` and ``test/integration`` both import it
(``test/conftest.py`` puts this directory on ``sys.path``).

The checkpoint is about 161 GB, so the unit tests never load it. They use
:data:`CHECKPOINT_CONFIG`, a copy of the checkpoint's ``config.json`` at the
pinned revision, and tiny random-weight checkpoints that they write
themselves. Only the integration test, which needs Neuron hardware anyway,
calls :func:`resolve_checkpoint`. It takes the checkpoint from one of two
sources:

1. ``HUNYUAN_A13B_CHECKPOINT_PATH``, a local directory that holds the
   checkpoint. The directory itself or its ``files/`` subdirectory is
   accepted.
2. Without it, ``huggingface_hub.snapshot_download`` at the pinned revision.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

MODEL_ID = "tencent/Hunyuan-A13B-Instruct"
# Every test pins this HuggingFace revision of MODEL_ID.
HF_REVISION = "290ddb9a56ed23c2c83a1c8081533e58925df952"
ARCHITECTURE = "HunYuanMoEV1ForCausalLM"
CHECKPOINT_ENV = "HUNYUAN_A13B_CHECKPOINT_PATH"

# The TP degree of the device test. 32 Q heads and 8 KV heads give 2 Q heads
# and 1 KV head (each KV head on 2 ranks) on each rank. With expert
# parallelism over the TP group, each rank holds 4 of the 64 experts.
WORLD_SIZE = 16

# Fields of the checkpoint's config.json at HF_REVISION, with their values:
# every field that the model or the factory reads, and the token ids. The
# per-layer lists have one entry for each of the 32 layers. The vision fields
# of the file are null or unused (the checkpoint is text only) and are left
# out, apart from ``vit_type``.
_NUM_LAYERS = 32
CHECKPOINT_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "hunyuan_v1_moe",
    "attention_bias": False,
    "attention_head_dim": 128,
    "head_dim": 128,
    "bos_token_id": 1,
    "eos_token_id": 127960,
    "pad_token_id": 127961,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 3072,
    "max_position_embeddings": 32768,
    "mlp_bias": False,
    "moe_intermediate_size": [3072] * _NUM_LAYERS,
    "moe_topk": [8] * _NUM_LAYERS,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 64,
    "num_hidden_layers": _NUM_LAYERS,
    "num_key_value_heads": 8,
    "num_shared_expert": [1] * _NUM_LAYERS,
    "org_vocab_size": 128167,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "alpha": 1000.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "type": "dynamic",
    },
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_cla": False,
    "use_mixed_mlp_moe": True,
    "use_mla": False,
    "use_qk_norm": True,
    "vit_type": None,
    "vocab_size": 128167,
}


def write_checkpoint_config(path: str | Path) -> str:
    """Write :data:`CHECKPOINT_CONFIG` as ``config.json`` into ``path``.

    Returns:
        The directory, for ``AutoConfig.from_pretrained``.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "config.json", "w") as f:
        json.dump(CHECKPOINT_CONFIG, f)
    return str(path)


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


def resolve_checkpoint() -> str:
    """Return a local directory that holds the pinned checkpoint.

    Use ``HUNYUAN_A13B_CHECKPOINT_PATH`` if it is set. Otherwise download the
    pinned revision from the HuggingFace hub (about 161 GB).

    Raises:
        RuntimeError: The variable is set but holds no complete checkpoint, or
            the download is not complete.
    """
    value = os.environ.get(CHECKPOINT_ENV, "").strip()
    if value:
        found, notes = _complete_dir(Path(value))
        if found is None:
            raise RuntimeError(
                f"{CHECKPOINT_ENV}={value!r} holds no complete {MODEL_ID} "
                f"checkpoint: {notes}. Set it to a snapshot of revision "
                f"{HF_REVISION}."
            )
        return str(found)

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
# user turn with it, and the ``hunyuan_v1_moe`` tokenizer mode adds it.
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


def tiny_hf_config(**overrides):
    """Return a tiny ``transformers`` HunYuanMoEV1Config for the CPU tests.

    The shape keeps the constraints of the decode path at TP 2: 4 Q heads and
    2 KV heads give 2 Q heads and 1 KV head on each rank. The routed experts
    and the shared MLP have the same intermediate size, as in the checkpoint
    (the ``transformers`` class uses ``intermediate_size`` for both).
    """
    import torch
    from transformers import HunYuanMoEV1Config

    values = dict(
        vocab_size=257,
        hidden_size=512,
        intermediate_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=8,
        moe_topk=2,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        rope_parameters={
            "rope_type": "dynamic",
            "alpha": 1000.0,
            "factor": 1.0,
            "rope_theta": 10000.0,
        },
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        dtype=torch.bfloat16,
    )
    values.update(overrides)
    return HunYuanMoEV1Config(**values)
