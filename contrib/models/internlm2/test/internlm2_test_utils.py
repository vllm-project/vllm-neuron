# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the InternLM2 (internlm/internlm2-7b) tests.

This file holds the checkpoint helpers, the tokenizer loader and the
random-weight tiny checkpoint that the tests in this folder share. It sits at
the ``test/`` root because ``test/unit`` and ``test/integration`` both import
it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``_local_src``, and the
golden reference is in ``internlm2_reference.py``.

Checkpoint resolution
---------------------
``INTERNLM2_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the integration test downloads the pinned revision (about 15.5
GB), and the CPU tests download only the metadata of the pinned revision
(``config.json``, the weight index, the tokenizer files and the remote config,
tokenizer and modeling code, about 1.6 MB).

Tokenizer
---------
The checkpoint ships a SentencePiece tokenizer as remote code
(``tokenization_internlm2.InternLM2Tokenizer``) and no ``tokenizer.json``. On
transformers 5.17, ``AutoTokenizer`` builds the fast tokenizer by converting
that model, and the result splits words in the wrong places (``"the sky"``
becomes the pieces of ``"thes ky"``). :func:`load_tokenizer` loads the remote
SentencePiece class directly. It gives the ids of the SentencePiece model with
the ``<s>`` (BOS) token first, as the checkpoint was trained.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch

MODEL_ID = "internlm/internlm2-7b"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "8fbef1b948aa2f021030c942308f123e9ffe58bf"
ARCHITECTURE = "InternLM2ForCausalLM"
CHECKPOINT_ENV = "INTERNLM2_CHECKPOINT_PATH"

# The goldens come from the pure-torch transcription in internlm2_reference.py
# and the prompt ids from the SentencePiece tokenizer class. The variant ties
# the cached goldens to both and to the pinned checkpoint revision.
REFERENCE_IMPL = "torch_reference_sp_tokenizer"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["InternLM2ForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_internlm2.InternLM2Config",
        "AutoModelForCausalLM": "modeling_internlm2.InternLM2ForCausalLM",
        "AutoModel": "modeling_internlm2.InternLM2ForCausalLM",
    },
    "bias": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "max_position_embeddings": 32768,
    "model_type": "internlm2",
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "pad_token_id": 2,
    "rms_norm_eps": 1e-05,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.41.0",
    "use_cache": True,
    "vocab_size": 92544,
    "pretraining_tp": 1,
}

# 7 tensors in each layer (wqkv, wo, w1, w2, w3, 2 RMSNorms) and 3 outside the
# layers (embedding, final RMSNorm, output head).
TENSORS_PER_LAYER = 7
TOP_LEVEL_TENSORS = 3
# total_size of pytorch_model.bin.index.json at HF_REVISION.
CHECKPOINT_TOTAL_SIZE = 15475417088
# Number of ids that the checkpoint tokenizer can decode. It is vocab_size.
TOKENIZER_SIZE = 92544

# The tensor-parallel degree of the integration test: 32 query heads and 8 KV
# heads give each rank 4 query heads and 1 KV head.
DEVICE_TP = 8

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

# The tiny checkpoint keeps head_dim 128, the RoPE base of the checkpoint, the
# untied output head and the GQA ratio of 4. At TP 2 each rank holds 4 query
# heads, 1 KV head and an MLP intermediate dim of 1792: the per-rank shapes of
# internlm2-7b at TP 8, apart from the hidden size. The hidden size is a
# multiple of 256 for the NKI kernels.
TINY_OVERRIDES = {
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 512,
}
TINY_TP = 2

COLLECT_TIMEOUT_S = 3600.0


# =============================================================================
# Checkpoints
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

    The directory holds ``config.json``, ``pytorch_model.bin.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Without
    ``INTERNLM2_CHECKPOINT_PATH``, download those files (about 1.6 MB) from
    the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
    )


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``INTERNLM2_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 15.5 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=[*_METADATA_PATTERNS, "pytorch_model*.bin"],
    )


def read_raw_config(checkpoint: str) -> dict:
    """Return ``config.json`` of a checkpoint directory as a dict."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def read_weight_index(checkpoint: str) -> dict:
    """Return ``pytorch_model.bin.index.json`` of a checkpoint directory."""
    with open(Path(checkpoint) / "pytorch_model.bin.index.json") as f:
        return json.load(f)


def load_remote_config(checkpoint: str):
    """Load the checkpoint config with its remote code."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)


def load_tokenizer(checkpoint: str):
    """Load the remote SentencePiece tokenizer class of the checkpoint.

    See the module docstring for why this does not use ``AutoTokenizer``.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tokenizer_cls = get_class_from_dynamic_module(
        "tokenization_internlm2.InternLM2Tokenizer", checkpoint
    )
    tokenizer = tokenizer_cls.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# =============================================================================
# Tiny random-weight checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the pinned config with the tiny geometry and ``overrides``."""
    config = json.loads(json.dumps(PINNED_CONFIG))
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def random_internlm2_state(
    config: dict, seed: int = 42, dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """Return random InternLM2 tensors with the original names.

    The scales give logits with a standard deviation of about 1 to 2, so that a
    wrong weight layout changes the logits by much more than the BF16 noise.
    """
    gen = torch.Generator().manual_seed(seed)
    h = config["hidden_size"]
    inter = config["intermediate_size"]
    heads = config["num_attention_heads"]
    kv = config["num_key_value_heads"]
    d = h // heads
    qkv_rows = kv * (heads // kv + 2) * d

    def rnd(*shape, std):
        return (torch.randn(*shape, generator=gen) * std).to(dtype)

    def norm_w():
        return (1.0 + 0.1 * torch.randn(h, generator=gen)).to(dtype)

    state = {
        "model.tok_embeddings.weight": rnd(config["vocab_size"], h, std=1.0),
        "model.norm.weight": norm_w(),
        "output.weight": rnd(config["vocab_size"], h, std=0.08),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        state[p + "attention.wqkv.weight"] = rnd(qkv_rows, h, std=h**-0.5)
        state[p + "attention.wo.weight"] = rnd(h, h, std=h**-0.5)
        state[p + "attention_norm.weight"] = norm_w()
        state[p + "ffn_norm.weight"] = norm_w()
        state[p + "feed_forward.w1.weight"] = rnd(inter, h, std=h**-0.5)
        state[p + "feed_forward.w3.weight"] = rnd(inter, h, std=h**-0.5)
        state[p + "feed_forward.w2.weight"] = rnd(h, inter, std=inter**-0.5)
    return state


def make_tiny_checkpoint(
    directory: str,
    seed: int = 42,
    num_shards: int = 2,
    fmt: str = "bin",
    **overrides,
) -> str:
    """Write a tiny random InternLM2 checkpoint in the format of the published one.

    The tensors go into ``num_shards`` ``pytorch_model-*.bin`` files with a
    ``pytorch_model.bin.index.json`` (``fmt="bin"``), or into
    ``model-*.safetensors`` files (``fmt="safetensors"``). The directory also
    gets ``config.json`` and the remote ``configuration_internlm2.py`` of the
    pinned revision, so that ``AutoConfig(trust_remote_code=True)`` loads the
    config as it does for the published checkpoint.

    Returns:
        ``directory``.
    """
    config = tiny_config_dict(**overrides)
    os.makedirs(directory, exist_ok=True)
    state = random_internlm2_state(config, seed=seed)
    names = sorted(state)
    shards = [names[i::num_shards] for i in range(num_shards)]
    weight_map = {}
    for idx, shard in enumerate(shards, start=1):
        if fmt == "bin":
            file_name = f"pytorch_model-{idx:05d}-of-{num_shards:05d}.bin"
            torch.save({k: state[k] for k in shard}, os.path.join(directory, file_name))
        else:
            from safetensors.torch import save_file

            file_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            save_file(
                {k: state[k].contiguous() for k in shard},
                os.path.join(directory, file_name),
                metadata={"format": "pt"},
            )
        weight_map.update({k: file_name for k in shard})
    index_name = (
        "pytorch_model.bin.index.json"
        if fmt == "bin"
        else "model.safetensors.index.json"
    )
    with open(os.path.join(directory, index_name), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    shutil.copy(
        os.path.join(metadata_path(), "configuration_internlm2.py"),
        os.path.join(directory, "configuration_internlm2.py"),
    )
    return directory
