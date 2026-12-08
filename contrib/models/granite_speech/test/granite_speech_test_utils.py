# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Granite Speech contrib tests.

The CPU tests never need the weights of ``ibm-granite/granite-speech-3.3-8b``:

* ``config_dir`` gives a directory with the checkpoint's JSON files
  (``config.json``, ``model.safetensors.index.json`` and the tokenizer files).
  It downloads only the JSON files of the pinned revision.
* ``make_tiny_checkpoint`` writes a random-weight tiny checkpoint with the
  tensor names, the file layout and the config layout of the real one.

Set ``GRANITE_SPEECH_CHECKPOINT_PATH`` to a local copy of the pinned revision
to run every test without network access.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "ibm-granite/granite-speech-3.3-8b"
# The Hugging Face revision that the tests and the README pin.
HF_REVISION = "5670dcfae4a296e6993ac53eb25f638c6aaa54d0"
# A local copy of HF_REVISION. When it is set, the tests read it instead of the
# Hub.
CHECKPOINT_ENV = "GRANITE_SPEECH_CHECKPOINT_PATH"
ARCHITECTURE = "GraniteSpeechForConditionalGeneration"

# The single-node tensor-parallel size of the integration test, which the
# weight-shard unit test also uses. The text decoder has 32 Q heads and 8 KV
# heads, so TP 8 gives each rank 4 Q heads and 1 KV head.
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

    Uses ``GRANITE_SPEECH_CHECKPOINT_PATH`` when set. Otherwise downloads the
    JSON files, the chat template and the nine safetensors shards of the
    pinned revision (about 17.3 GB). The LoRA adapter files
    (``adapter_config.json``, ``adapter_model.safetensors``) are not
    downloaded: the text decoder does not read them, and without them the HF
    reference also runs the base weights, as HF does for a text prompt.
    """
    override = _checkpoint_override()
    if override:
        return override

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.jinja", "*.txt", "model-*.safetensors"],
        ignore_patterns=["adapter_*"],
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

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.txt"],
        ignore_patterns=["adapter_*"],
    )


def read_json(path: str, name: str) -> dict:
    with open(os.path.join(path, name)) as f:
        return json.load(f)


# =============================================================================
# Tiny checkpoint with the layout of the real one
# =============================================================================

# The tiny vocabulary divides by the TP size of the tiny test.
TINY_VOCAB_SIZE = 512


def tiny_hf_config(**text_overrides):
    """Return a tiny HF ``GraniteSpeechConfig``.

    The text decoder keeps the properties of granite-speech-3.3-8b that the
    kernels and the sharding see: head_dim 128, 4 Q heads to each KV head (8
    Q heads and 2 KV heads, so TP 2 gives each rank the 4 Q heads and 1 KV
    head that TP 8 gives on the real checkpoint), tied embeddings and the four
    Granite multipliers of the real checkpoint. The audio encoder and the
    projector are tiny, because the model of this folder does not read them.
    """
    from transformers.models.granite_speech.configuration_granite_speech import (
        GraniteSpeechConfig,
    )

    text_config = dict(
        model_type="granite",
        hidden_size=1024,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=TINY_VOCAB_SIZE,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        attention_multiplier=0.0078125,
        embedding_multiplier=12.0,
        residual_multiplier=0.22,
        logits_scaling=16.0,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
    )
    text_config.update(text_overrides)
    config = GraniteSpeechConfig(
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
        ),
        projector_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=2,
            num_hidden_layers=1,
            encoder_hidden_size=64,
        ),
        audio_token_index=TINY_VOCAB_SIZE - 1,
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
    """Write a random-weight tiny Granite Speech checkpoint in the real layout.

    The directory gets ``config.json``, two BF16 shards with the checkpoint
    tensor names and ``model.safetensors.index.json`` that names them. As in
    the real checkpoint, there is no ``lm_head`` tensor: the head is tied to
    the embedding.
    """
    from safetensors.torch import save_file
    from transformers.models.granite_speech.modeling_granite_speech import (
        GraniteSpeechForConditionalGeneration,
    )

    config = tiny_hf_config()
    torch.manual_seed(seed)
    model = GraniteSpeechForConditionalGeneration(config)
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
