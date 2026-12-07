# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GPT-NeoX tests.

Checkpoint resolution:

- ``GPT_NEOX_20B_CHECKPOINT`` points at a local directory of the pinned
  revision of ``EleutherAI/gpt-neox-20b`` (``config.json``, the tokenizer files
  and the ``*.safetensors`` files).
- Otherwise the tests download what they need of the pinned revision
  ``HF_REVISION`` from the Hugging Face Hub: the integration test downloads the
  configs, the tokenizer and the safetensors files (about 41 GB; the
  repository also has a ``pytorch_model*.bin`` copy of the weights that is not
  needed), and the unit tests download only the small JSON and text files.
  The unit tests read the safetensors headers through the Hub's HTTP range
  API, so they never download the weights.
"""

import glob
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import torch

ARCHITECTURE = "GPTNeoXForCausalLM"
MODEL_ID = "EleutherAI/gpt-neox-20b"
# The pinned revision of the checkpoint. Its config.json stores float16.
HF_REVISION = "c292233c833e336628618a88a648727eb3dff0a7"

# Set this variable to a local checkpoint directory to skip the download.
CHECKPOINT_ENV = "GPT_NEOX_20B_CHECKPOINT"

# The tensor-parallel degree of the device tests on one trn2.48xlarge. The
# 64 Q heads and 64 KV heads give 8 of each per rank.
TP = 8

# The files of the pinned revision that the model and the tests read.
_SMALL_FILES = ["*.json", "*.txt"]
_CHECKPOINT_FILES = [*_SMALL_FILES, "*.safetensors"]

# Small GPT-NeoX geometry for the CPU tests. It keeps the 20B head size (96)
# and rotary fraction (0.25), so the tests cover the zero padding of each head
# to 128 dims and the partial-RoPE row permutation. hidden_size % 256 == 0.
TINY = dict(
    vocab_size=256,
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=1,
    num_attention_heads=8,
    max_position_embeddings=512,
    layer_norm_eps=1e-5,
    hidden_act="gelu_fast",
    use_parallel_residual=True,
    attention_bias=True,
    tie_word_embeddings=False,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
)


def _local_checkpoint() -> str | None:
    path = os.environ.get(CHECKPOINT_ENV, "")
    if not path:
        return None
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            "to a Hugging Face checkpoint directory."
        )
    return path


def get_checkpoint() -> str:
    """Return a local directory with the full pinned checkpoint (about 41 GB).

    Example:
        >>> path = get_checkpoint()
        >>> (Path(path) / "config.json").exists()
        True
    """
    local = _local_checkpoint()
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_CHECKPOINT_FILES
    )


def get_config_dir() -> str:
    """Return a local directory with the configs and the tokenizer files only.

    This uses ``GPT_NEOX_20B_CHECKPOINT`` when it is set. Otherwise it
    downloads about 4 MB.
    """
    local = _local_checkpoint()
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_SMALL_FILES
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read config.json without the transformers config classes."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def checkpoint_key_shapes() -> dict[str, tuple[list[int], str]]:
    """Return ``{key: (shape, dtype)}`` of every checkpoint tensor.

    With ``GPT_NEOX_20B_CHECKPOINT`` set, this reads the headers of the local
    safetensors files. Otherwise it reads the headers of the pinned revision
    through the Hub's HTTP range API. It reads no tensor data in either case.
    """
    local = _local_checkpoint()
    result = {}
    if local:
        from safetensors import safe_open

        files = sorted(glob.glob(os.path.join(local, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"No *.safetensors files in {local}.")
        for path in files:
            with safe_open(path, framework="pt") as f:
                for key in f.keys():
                    s = f.get_slice(key)
                    result[key] = (list(s.get_shape()), s.get_dtype())
        return result

    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    for file_metadata in metadata.files_metadata.values():
        for key, info in file_metadata.tensors.items():
            result[key] = (list(info.shape), info.dtype)
    return result


class FakeSafeSlice:
    """Stand-in for a safetensors ``PySafeSlice`` backed by a ``torch.Tensor``.

    The weight-loader transforms take checkpoint slices. This class lets a test
    drive them without a checkpoint file. It supports slicing and the shape and
    dtype queries only.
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


def mock_tp_group(world_size: int, rank: int = 0) -> MagicMock:
    """Return a TP group stand-in for model construction without collectives."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = None
    return group


def tiny_hf_config():
    """Return the HF ``GPTNeoXConfig`` of ``TINY`` with eager attention."""
    from transformers import GPTNeoXConfig as HFConfig

    config = HFConfig(**TINY)
    config._attn_implementation = "eager"
    return config


def causal_mask(seq_len: int, dtype: torch.dtype) -> torch.Tensor:
    """Return a [1, 1, T, T] additive causal mask."""
    mask = torch.triu(
        torch.full((seq_len, seq_len), torch.finfo(torch.float32).min), diagonal=1
    )
    return mask.unsqueeze(0).unsqueeze(0).to(dtype)


def prefill_metadata(
    seq_len: int, block_size: int, num_blocks: int, first_block: int = 1
) -> dict:
    """Return the attention metadata of one prefill request at positions 0..T-1.

    Block 0 is the null block, so the request uses blocks from ``first_block``.
    """
    used = (seq_len + block_size - 1) // block_size
    blocks = torch.arange(first_block, first_block + used, dtype=torch.int32)
    table = torch.full((1, num_blocks), -1, dtype=torch.int32)
    table[0, :used] = blocks
    slots = torch.arange(seq_len, dtype=torch.int64) + first_block * block_size
    return {
        "max_query_len": seq_len,
        "decode_token_threshold": 1,
        "slot_mapping": slots,
        "block_size": block_size,
        "block_table_tensor": table,
        "cached_seq_len": None,
        "kv_segment_size": None,
    }


def decode_metadata(
    position: int, block_size: int, num_blocks: int, first_block: int = 1
) -> dict:
    """Return the attention metadata of one decode token at ``position``."""
    used = position // block_size + 1
    table = torch.full((1, num_blocks), -1, dtype=torch.int32)
    table[0, :used] = torch.arange(first_block, first_block + used, dtype=torch.int32)
    return {
        "max_query_len": 1,
        "decode_token_threshold": 1,
        "slot_mapping": torch.tensor(
            [position + first_block * block_size], dtype=torch.int64
        ),
        "block_size": block_size,
        "block_table_tensor": table,
        "cached_seq_len": None,
        "kv_segment_size": None,
    }
