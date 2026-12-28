# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
InternLM2 checkpoint reader
===========================

<-- MODEL-SPECIFIC: The published InternLM2 checkpoints store PyTorch
``pytorch_model-*.bin`` shards, and they keep Q, K and V of each layer in one
grouped ``attention.wqkv.weight`` tensor. ``SafetensorsCheckpoint`` of the
plugin reads only ``.safetensors`` files, so this module reads the checkpoint
itself and gives the model's weight loaders the same slice interface
(``SliceView`` of ``vllm_neuron.utils.weight_loader``).

- ``InternLM2Checkpoint`` maps each tensor name to its tensor. A ``.bin`` shard
  is memory-mapped (``torch.load(mmap=True)``), so a rank reads only the pages
  of the slices it loads. A ``.safetensors`` checkpoint with the same tensor
  names is read through ``safe_open``.
- ``split_wqkv`` splits the grouped ``wqkv`` weight into Q, K and V.
- ``resolve_checkpoint_dir`` downloads the weight files of the engine's
  ``--revision`` for a Hub id.

The ``wqkv`` layout comes from the remote ``modeling_internlm2.py``::

    qkv_states = rearrange(qkv_states, "b q (h gs d) -> b q h gs d",
                           gs=2 + num_key_value_groups, d=head_dim)
    query_states = qkv_states[..., :num_key_value_groups, :]   # head = h * groups + g
    key_states = qkv_states[..., -2, :]
    value_states = qkv_states[..., -1, :]
"""

import logging
import os

import torch

from vllm_neuron.utils.weight_loader import SliceView

logger = logging.getLogger(__name__)

# The grouped Q/K/V weight of each layer.
WQKV_SUFFIX = "attention.wqkv.weight"

# Buffers that some checkpoints store. The model computes them again.
IGNORED_SUFFIXES = ("attention.rotary_emb.inv_freq",)

# Files that a Hub download needs: the config and the weight index, and the
# weights of one format.
_METADATA_PATTERN = "*.json"
_SAFETENSORS_PATTERN = "*.safetensors"
_BIN_PATTERN = "pytorch_model*.bin"


def split_wqkv(
    wqkv: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the grouped InternLM2 ``wqkv`` weight into Q, K and V weights.

    Args:
        wqkv: Weight with shape ``[num_kv_heads * (groups + 2) * head_dim, H]``.
        num_heads: Number of query heads.
        num_kv_heads: Number of key-value heads.
        head_dim: Size of one head.

    Returns:
        The Q weight ``[num_heads * head_dim, H]``, the K weight
        ``[num_kv_heads * head_dim, H]`` and the V weight
        ``[num_kv_heads * head_dim, H]``. All three are contiguous. Query head
        ``kv * groups + g`` reads KV head ``kv``, as in the Llama GQA layout.

    Raises:
        ValueError: The head counts do not divide, or the shape of ``wqkv``
            does not match them.

    Example:
        >>> q, k, v = split_wqkv(torch.zeros(6144, 4096), 32, 8, 128)
        >>> q.shape, k.shape, v.shape
        (torch.Size([4096, 4096]), torch.Size([1024, 4096]), torch.Size([1024, 4096]))
    """
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({num_heads}) is not a multiple of "
            f"num_key_value_heads ({num_kv_heads}). Use a valid InternLM2 config."
        )
    groups = num_heads // num_kv_heads
    expected_rows = num_kv_heads * (groups + 2) * head_dim
    if wqkv.dim() != 2 or wqkv.shape[0] != expected_rows:
        raise ValueError(
            f"wqkv shape {tuple(wqkv.shape)} does not match the config. "
            f"Expected {expected_rows} rows for {num_heads} heads, "
            f"{num_kv_heads} KV heads and head_dim {head_dim}."
        )
    hidden = wqkv.shape[1]
    grouped = wqkv.reshape(num_kv_heads, groups + 2, head_dim, hidden)
    q = grouped[:, :groups].reshape(num_heads * head_dim, hidden).contiguous()
    k = grouped[:, groups].reshape(num_kv_heads * head_dim, hidden).contiguous()
    v = grouped[:, groups + 1].reshape(num_kv_heads * head_dim, hidden).contiguous()
    return q, k, v


def weight_files(checkpoint_dir: str) -> list[str]:
    """Return the weight files of a checkpoint directory, safetensors first.

    Raises:
        FileNotFoundError: The directory has no ``*.safetensors`` and no
            ``pytorch_model*.bin`` file.
    """
    names = sorted(os.listdir(checkpoint_dir))
    safetensors = [n for n in names if n.endswith(".safetensors")]
    if safetensors:
        return safetensors
    bins = [
        n
        for n in names
        if n.startswith("pytorch_model") and n.endswith(".bin") and "training" not in n
    ]
    if not bins:
        raise FileNotFoundError(
            f"No .safetensors or pytorch_model*.bin files are in {checkpoint_dir}. "
            "Give a directory that holds the InternLM2 weights."
        )
    return bins


def _engine_revision() -> str | None:
    """Return the ``--revision`` of the engine in this process, or None."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "revision", None)


def resolve_checkpoint_dir(
    checkpoint_path: str, cache_dir: str | None, revision: str | None = None
) -> str:
    """Return a local directory with the checkpoint weights.

    A local directory is returned unchanged. For a Hub id, download the config
    files and the weights of one format (``*.safetensors`` when the revision
    has them, else ``pytorch_model*.bin``) at ``revision``, which defaults to
    the engine's ``--revision``. vLLM reads the config and the tokenizer at
    that revision, so the weights then match them.

    Args:
        checkpoint_path: The model path or Hub id that vLLM gives
            ``load_weights``.
        cache_dir: The download directory (``--download-dir``), or None for
            the HF cache.
        revision: The Hub revision. None reads the engine's ``--revision``.

    Returns:
        The local checkpoint directory.
    """
    if os.path.isdir(checkpoint_path):
        return checkpoint_path
    from huggingface_hub import list_repo_files, snapshot_download

    revision = revision or _engine_revision()
    files = list_repo_files(checkpoint_path, revision=revision)
    weights = (
        _SAFETENSORS_PATTERN
        if any(f.endswith(".safetensors") and "/" not in f for f in files)
        else _BIN_PATTERN
    )
    logger.info(
        "Downloading %s (%s) at revision %s.", checkpoint_path, weights, revision
    )
    return snapshot_download(
        checkpoint_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=[_METADATA_PATTERN, weights],
    )


def _load_bin(path: str) -> dict[str, torch.Tensor]:
    """Return the tensors of a ``.bin`` shard, memory-mapped when possible."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except RuntimeError:
        # A shard in the legacy (non-zip) format cannot be memory-mapped.
        logger.warning("%s is not in the zip format; reading it into memory.", path)
        return torch.load(path, map_location="cpu", weights_only=True)


class InternLM2Checkpoint:
    """Lazy access to the tensors of a local InternLM2 checkpoint directory.

    Args:
        checkpoint_dir: A directory with ``pytorch_model*.bin`` shards (or
            ``*.safetensors`` files) with the InternLM2 tensor names.

    Example:
        >>> ckpt = InternLM2Checkpoint("/path/to/internlm2-7b")
        >>> ckpt.get_slice("model.norm.weight").get_shape()
        (4096,)
    """

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.files = weight_files(checkpoint_dir)
        self._bin_tensors: dict[str, torch.Tensor] = {}
        self._safetensors: dict[str, object] = {}
        for name in self.files:
            path = os.path.join(checkpoint_dir, name)
            if name.endswith(".safetensors"):
                from safetensors import safe_open

                handle = safe_open(path, framework="pt", device="cpu")
                for key in handle.keys():
                    self._safetensors[key] = handle
            else:
                self._bin_tensors.update(_load_bin(path))

    def keys(self) -> set[str]:
        """Return the tensor names of the checkpoint."""
        return set(self._bin_tensors) | set(self._safetensors)

    def __contains__(self, name: str) -> bool:
        return name in self._bin_tensors or name in self._safetensors

    def get_slice(self, name: str):
        """Return a lazy slice object (``get_shape()`` and ``__getitem__``)."""
        if name in self._bin_tensors:
            return SliceView(self._bin_tensors[name])
        if name in self._safetensors:
            return self._safetensors[name].get_slice(name)
        raise KeyError(
            f"Checkpoint tensor {name!r} is not in {self.checkpoint_dir}. Use a "
            f"complete InternLM2ForCausalLM checkpoint."
        )

    def get_tensor(self, name: str) -> torch.Tensor:
        """Return the whole tensor."""
        if name in self._bin_tensors:
            return self._bin_tensors[name]
        if name in self._safetensors:
            return self._safetensors[name].get_tensor(name)
        raise KeyError(
            f"Checkpoint tensor {name!r} is not in {self.checkpoint_dir}. Use a "
            f"complete InternLM2ForCausalLM checkpoint."
        )

    def qkv_slices(
        self, name: str, num_heads: int, num_kv_heads: int, head_dim: int
    ) -> list[SliceView]:
        """Return the Q, K and V slices of the grouped ``wqkv`` tensor ``name``."""
        q, k, v = split_wqkv(self.get_tensor(name), num_heads, num_kv_heads, head_dim)
        return [SliceView(q), SliceView(k), SliceView(v)]
