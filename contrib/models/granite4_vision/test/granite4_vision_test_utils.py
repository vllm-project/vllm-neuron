# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Granite 4 Vision contrib tests.

The CPU tests never need the weights of ``ibm-granite/granite-vision-4.1-4b``:

* ``config_dir`` gives a directory with the checkpoint's JSON files
  (``config.json``, ``model.safetensors.index.json`` and the tokenizer files).
  It downloads only the JSON files of the pinned revision.
* ``make_tiny_checkpoint`` writes a random-weight tiny checkpoint with the
  tensor names, the file layout and the config layout of the real one.

Set ``GRANITE4_VISION_CHECKPOINT_PATH`` to a local copy of the pinned revision
to run every test without network access.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "ibm-granite/granite-vision-4.1-4b"
# The Hugging Face revision that the tests and the README pin.
HF_REVISION = "12e928afb004ac65a44effbf50ca3a70375fa0bd"
# A local copy of HF_REVISION. When it is set, the tests read it instead of the
# Hub.
CHECKPOINT_ENV = "GRANITE4_VISION_CHECKPOINT_PATH"
ARCHITECTURE = "Granite4VisionForConditionalGeneration"

# The single-node tensor-parallel size of the integration test, which the
# weight-shard unit test also uses. The text decoder has 40 Q heads and 8 KV
# heads, so TP 8 gives each rank 5 Q heads and 1 KV head.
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

    Uses ``GRANITE4_VISION_CHECKPOINT_PATH`` when set. Otherwise downloads the
    JSON files, the chat template and the two safetensors shards of the pinned
    revision (about 8.0 GB).
    """
    override = _checkpoint_override()
    if override:
        return override

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.jinja", "model-*.safetensors"],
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

#: The vocabulary of the tiny checkpoint. It does not divide by the TP size of
#: the tiny test, so the ``lm_head`` pads its shards.
TINY_VOCAB_SIZE = 511


def tiny_hf_config(**text_overrides):
    """Return a tiny HF ``Granite4VisionConfig``.

    The text decoder keeps the properties of granite-vision-4.1-4b that the
    kernels and the sharding see: head_dim 64, 10 Q heads and 2 KV heads (5 Q
    heads and 1 KV head on each rank at TP 2, as 40 and 8 at TP 8), a
    vocabulary that does not divide by the TP size, tied embeddings and the
    four Granite multipliers of the real checkpoint. The vision tower and the
    projectors are tiny, because the model of this folder does not read them.
    """
    from transformers import Granite4VisionConfig

    text_config = dict(
        model_type="granite",
        hidden_size=640,
        intermediate_size=512,
        num_attention_heads=10,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=TINY_VOCAB_SIZE,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": 10000000, "rope_type": "default"},
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        attention_multiplier=0.015625,
        embedding_multiplier=12.0,
        residual_multiplier=0.22,
        logits_scaling=10.0,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    text_config.update(text_overrides)
    config = Granite4VisionConfig(
        text_config=text_config,
        vision_config=dict(
            model_type="siglip_vision_model",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=32,
            patch_size=8,
        ),
        downsample_rate="2/4",
        deepstack_layer_map=[[-1, 0]],
        spatial_target_layers=[1, 1, 1, 1],
        image_token_index=TINY_VOCAB_SIZE - 1,
        image_grid_pinpoints=[[32, 32], [32, 64]],
        vision_feature_select_strategy="full",
        tie_word_embeddings=True,
    )
    config.architectures = [ARCHITECTURE]
    config.dtype = torch.bfloat16
    return config


def make_tiny_checkpoint(model_dir: str, seed: int = 42, std: float = 0.05) -> None:
    """Write a random-weight tiny Granite 4 Vision checkpoint in the real layout.

    The directory gets ``config.json``, two BF16 shards with the checkpoint
    tensor names and ``model.safetensors.index.json`` that names them. The
    checkpoint names are the transformers ``state_dict`` names. As in the real
    checkpoint, there is no ``lm_head`` tensor: the head is tied to the
    embedding.
    """
    from safetensors.torch import save_file
    from transformers import Granite4VisionForConditionalGeneration

    config = tiny_hf_config()
    torch.manual_seed(seed)
    model = Granite4VisionForConditionalGeneration(config)
    # A larger weight scale than the HF init gives logits with clear margins.
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, std)
    state = {
        k: v.detach().to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("lm_head.")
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
