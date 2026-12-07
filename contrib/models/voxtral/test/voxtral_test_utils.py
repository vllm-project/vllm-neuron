# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Voxtral contrib tests.

The CPU tests never need the weights of ``mistralai/Voxtral-Mini-3B-2507``:

* ``config_dir`` gives a directory with the checkpoint's JSON files
  (``config.json`` and ``model.safetensors.index.json``). It downloads only
  the JSON files of the pinned revision.
* ``make_tiny_checkpoint`` writes a random-weight tiny checkpoint with the
  tensor names, the file layout and the config layout of the real one.

Set ``VOXTRAL_CHECKPOINT_PATH`` to a local copy of the pinned revision to run
every test without network access.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
# The Hugging Face revision that the tests and the README pin.
HF_REVISION = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
# A local copy of HF_REVISION. When it is set, the tests read it instead of the
# Hub.
CHECKPOINT_ENV = "VOXTRAL_CHECKPOINT_PATH"
ARCHITECTURE = "VoxtralForConditionalGeneration"

# The single-node tensor-parallel size of the integration test, which the
# weight-shard unit test also uses. The text decoder has 32 Q heads and 8 KV
# heads, so TP 8 gives 4 Q heads and 1 KV head per rank.
TENSOR_PARALLEL_SIZE = 8

INDEX_FILE = "model.safetensors.index.json"


def _checkpoint_override() -> str | None:
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not (Path(path) / "config.json").exists():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set it to a local "
            f"copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def resolve_checkpoint() -> str:
    """Return a local directory with the files that the tests and vLLM read.

    Uses ``VOXTRAL_CHECKPOINT_PATH`` when set. Otherwise downloads the JSON
    files, ``tekken.json`` and the two HuggingFace safetensors shards of the
    pinned revision (about 9 GB), and not ``consolidated.safetensors``.
    """
    override = _checkpoint_override()
    if override:
        return override

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "model-*.safetensors"],
    )


def config_dir() -> str:
    """Return a local directory with the JSON files of the checkpoint, no weights.

    Example:
        >>> os.path.exists(os.path.join(config_dir(), "config.json"))
        True
    """
    override = _checkpoint_override()
    if override:
        return override

    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION, allow_patterns=["*.json"])


def read_json(path: str, name: str) -> dict:
    with open(os.path.join(path, name)) as f:
        return json.load(f)


# =============================================================================
# Tiny checkpoint with the layout of the real one
# =============================================================================


def tiny_hf_config(**text_overrides):
    """Return a tiny HF ``VoxtralConfig`` with the head layout of the 3B model.

    The text decoder keeps the properties of Voxtral-Mini-3B-2507 that the
    kernels and the sharding see: 4 Q heads for each KV head, head_dim 128
    (so the Q width is larger than the hidden size), rope_theta 1e8, no bias
    and an untied head. At TP 2 a rank gets 4 Q heads and 1 KV head, as a
    rank of the 3B model at TP 8 does. The audio encoder is tiny, because the
    model of this folder does not read it.
    """
    from transformers import VoxtralConfig

    text_config = dict(
        model_type="llama",
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        num_hidden_layers=2,
        vocab_size=512,
        max_position_embeddings=512,
        rope_theta=1e8,
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    text_config.update(text_overrides)
    config = VoxtralConfig(
        audio_config=dict(
            hidden_size=64,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            num_hidden_layers=1,
            num_mel_bins=16,
            max_source_positions=8,
        ),
        text_config=text_config,
        audio_token_id=24,
        projector_hidden_act="gelu",
    )
    config.architectures = [ARCHITECTURE]
    return config


def checkpoint_key(name: str) -> str:
    """Map a transformers ``state_dict`` name to the checkpoint tensor name.

    transformers keeps the decoder as ``model.language_model.*`` and the head
    as ``lm_head.*``. The checkpoint stores them as ``language_model.model.*``
    and ``language_model.lm_head.*``, and the audio parts without the
    ``model.`` prefix.

    Example:
        >>> checkpoint_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
    """
    if name.startswith("model.language_model."):
        return "language_model.model." + name[len("model.language_model.") :]
    if name.startswith("lm_head."):
        return "language_model." + name
    if name.startswith("model."):
        return name[len("model.") :]
    raise KeyError(f"Unexpected state_dict name {name!r}")


def make_tiny_checkpoint(model_dir: str, seed: int = 42, std: float = 0.08) -> None:
    """Write a random-weight tiny Voxtral checkpoint in the real file layout.

    The directory gets ``config.json``, two BF16 shards with the checkpoint
    tensor names, ``model.safetensors.index.json`` that names them, and
    ``consolidated.safetensors``: a file that the index does not name, with
    the same tensor names and wrong shapes. A loader that reads it fails.
    """
    from safetensors.torch import save_file
    from transformers import VoxtralForConditionalGeneration

    config = tiny_hf_config()
    torch.manual_seed(seed)
    model = VoxtralForConditionalGeneration(config)
    # A larger weight scale than the HF init gives logits with clear margins.
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, std)
    state = {
        checkpoint_key(k): v.detach().to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
    }
    config.save_pretrained(model_dir)

    names = sorted(state)
    shards = {
        "model-00001-of-00002.safetensors": names[: len(names) // 2],
        "model-00002-of-00002.safetensors": names[len(names) // 2 :],
    }
    weight_map = {}
    for file_name, keys in shards.items():
        save_file(
            {k: state[k] for k in keys},
            os.path.join(model_dir, file_name),
            metadata={"format": "pt"},
        )
        weight_map.update({k: file_name for k in keys})
    with open(os.path.join(model_dir, INDEX_FILE), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)

    decoy = {k: torch.zeros(3, dtype=torch.bfloat16) for k in names}
    save_file(decoy, os.path.join(model_dir, "consolidated.safetensors"))
