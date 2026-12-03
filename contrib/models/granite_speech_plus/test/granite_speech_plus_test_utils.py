# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Granite Speech Plus contrib tests.

The CPU tests never need the weights of
``ibm-granite/granite-speech-4.1-2b-plus``:

* ``config_dir`` gives a directory with the checkpoint's JSON files
  (``config.json``, ``model.safetensors.index.json`` and the tokenizer files).
  It downloads only the JSON files of the pinned revision.
* ``make_tiny_checkpoint`` writes a random-weight tiny checkpoint with the
  tensor names, the file layout and the config layout of the real one.

Set ``GRANITE_SPEECH_PLUS_CHECKPOINT_PATH`` to a local copy of the pinned
revision to run every test without network access.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "ibm-granite/granite-speech-4.1-2b-plus"
# The Hugging Face revision that the tests and the README pin.
HF_REVISION = "1454e6e1e33845ca9280ff65f52cf1141ba6e6e2"
# A local copy of HF_REVISION. When it is set, the tests read it instead of the
# Hub.
CHECKPOINT_ENV = "GRANITE_SPEECH_PLUS_CHECKPOINT_PATH"
ARCHITECTURE = "GraniteSpeechPlusForConditionalGeneration"

# The single-node tensor-parallel size of the integration test, which the
# weight-shard unit test also uses. The text decoder has 16 Q heads and 4 KV
# heads, so TP 16 gives each rank 1 Q head and 1 KV head (each KV head on 4
# ranks).
TENSOR_PARALLEL_SIZE = 16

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

    Uses ``GRANITE_SPEECH_PLUS_CHECKPOINT_PATH`` when set. Otherwise downloads
    the JSON files, the chat template and the three safetensors shards of the
    pinned revision (about 4.2 GB).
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


def tiny_hf_config(**text_overrides):
    """Return a tiny HF ``GraniteSpeechPlusConfig``.

    The text decoder keeps the properties of granite-speech-4.1-2b-plus that
    the kernels and the sharding see: head_dim 128, fewer KV heads than the
    TP size of the tiny test (1 KV head at TP 2, as 4 KV heads at TP 16), a
    vocabulary that does not divide by the TP size, tied embeddings and the
    four Granite multipliers of the real checkpoint. The audio encoder and the
    projector are tiny, because the model of this folder does not read them.
    """
    from transformers.models.granite_speech_plus.configuration_granite_speech_plus import (
        GraniteSpeechPlusConfig,
    )

    text_config = dict(
        model_type="granite",
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=2,
        vocab_size=511,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": 10000, "rope_type": "default"},
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        attention_multiplier=0.0078125,
        embedding_multiplier=12.0,
        residual_multiplier=0.22,
        logits_scaling=8.0,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    text_config.update(text_overrides)
    config = GraniteSpeechPlusConfig(
        text_config=text_config,
        encoder_config=dict(
            input_dim=160,
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            dim_head=32,
            output_dim=32,
            context_size=8,
            max_pos_emb=16,
            cat_hidden_layers=[1],
        ),
        projector_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=2,
            num_hidden_layers=1,
            encoder_hidden_size=128,
        ),
        audio_token_index=510,
        has_lora_adapter=False,
    )
    config.architectures = [ARCHITECTURE]
    config.dtype = torch.bfloat16
    return config


def checkpoint_key(name: str) -> str:
    """Map a transformers ``state_dict`` name to the checkpoint tensor name.

    transformers keeps the decoder as ``model.language_model.*``, the audio
    parts as ``model.encoder.*`` and ``model.projector.*``, and the head as
    ``lm_head.*``. The checkpoint stores them as ``language_model.model.*``,
    ``encoder.*``, ``projector.*`` and ``language_model.lm_head.*``.

    Example:
        >>> checkpoint_key("model.language_model.norm.weight")
        'language_model.model.norm.weight'
    """
    if name.startswith("model.language_model."):
        return "language_model.model." + name[len("model.language_model.") :]
    if name.startswith("lm_head."):
        return "language_model." + name
    if name.startswith(("model.encoder.", "model.projector.")):
        return name[len("model.") :]
    raise KeyError(f"Unexpected state_dict name {name!r}")


def make_tiny_checkpoint(model_dir: str, seed: int = 42, std: float = 0.05) -> None:
    """Write a random-weight tiny Granite Speech Plus checkpoint in the real layout.

    The directory gets ``config.json``, two BF16 shards with the checkpoint
    tensor names and ``model.safetensors.index.json`` that names them. As in
    the real checkpoint, there is no ``lm_head`` tensor: the head is tied to
    the embedding.
    """
    from safetensors.torch import save_file
    from transformers.models.granite_speech_plus.modeling_granite_speech_plus import (
        GraniteSpeechPlusForConditionalGeneration,
    )

    config = tiny_hf_config()
    torch.manual_seed(seed)
    model = GraniteSpeechPlusForConditionalGeneration(config)
    # A larger weight scale than the HF init gives logits with clear margins.
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, std)
    state = {
        checkpoint_key(k): v.detach().to(torch.bfloat16).contiguous()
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
