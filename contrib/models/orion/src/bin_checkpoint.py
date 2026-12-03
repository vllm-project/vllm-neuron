# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sharded weight loading from PyTorch ``.bin`` checkpoint files.

Adapted from ``SafetensorsCheckpoint.load_sharded`` in
``vllm_neuron/utils/checkpoints.py`` (vLLM Neuron 0.32.0.1.3.0), which reads
only ``.safetensors`` files. Orion-14B-Base ships its weights only as
``pytorch_model-*.bin`` shards, so this module gives the same per-parameter
load over those files: for each model parameter it looks up the checkpoint
key(s) in ``mappings``, gives the slices to the parameter's weight loader
(``vllm_neuron.utils.weight_loader``), and moves the result to the device.

Each file is opened with ``torch.load(..., mmap=True, weights_only=True)``, so
a rank reads only the bytes of the slices that it uses, and no pickled code
runs. The slice objects have the two methods that the weight loaders call on
a safetensors slice: ``get_shape()`` and ``__getitem__``.
"""

from __future__ import annotations

import json
import logging
import os

import torch

from vllm_neuron.utils.checkpoints import CheckpointLoadResult
from vllm_neuron.utils.weight_loader import get_weight_loader

logger = logging.getLogger(__name__)

BIN_PREFIX = "pytorch_model"
BIN_INDEX = "pytorch_model.bin.index.json"


class _TensorSlice:
    """Slice view of one CPU tensor with the safetensors slice interface."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self._tensor.shape)

    def __getitem__(self, key) -> torch.Tensor:
        # Copy the selection, so the result does not keep the memory-mapped
        # file alive, as a safetensors read does not.
        return self._tensor[key].clone()


def _open_bin_file(file_path: str) -> dict[str, torch.Tensor]:
    """Memory-map one ``.bin`` state-dict file. Return its tensors by name."""
    state_dict = torch.load(file_path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"{file_path} does not hold a state dict (it holds a "
            f"{type(state_dict).__name__}). Use a {BIN_PREFIX}*.bin weight file."
        )
    return {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}


def bin_file_names(checkpoint_dir: str) -> list[str]:
    """Return the ``.bin`` weight files of a checkpoint directory.

    The files that ``pytorch_model.bin.index.json`` lists, or without an index,
    every ``pytorch_model*.bin`` file.

    Raises:
        FileNotFoundError: The directory has no such file.

    Example:
        >>> bin_file_names("/path/to/Orion-14B-Base")  # doctest: +SKIP
        ['pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin']
    """
    index = os.path.join(checkpoint_dir, BIN_INDEX)
    if os.path.isfile(index):
        with open(index) as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
    else:
        names = sorted(
            f
            for f in os.listdir(checkpoint_dir)
            if f.startswith(BIN_PREFIX) and f.endswith(".bin")
        )
    if not names:
        raise FileNotFoundError(
            f"{checkpoint_dir} has no {BIN_PREFIX}*.bin weight files. Use a "
            f"checkpoint with PyTorch .bin shards, as Orion-14B-Base has."
        )
    return names


def resolve_checkpoint_dir(
    model_name_or_path: str, cache_dir: str | None, revision: str | None
) -> str:
    """Return a local directory with the ``.bin`` weight files.

    A local directory is returned as is. A HuggingFace model id is downloaded
    (or found in the cache) at ``revision``, with the weight files and the
    index only.
    """
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_name_or_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=[f"{BIN_PREFIX}*.bin", BIN_INDEX],
    )


class TorchBinCheckpoint:
    """The tensors of a sharded PyTorch ``.bin`` checkpoint, opened lazily.

    Args:
        checkpoint_dir: Local directory with the ``pytorch_model*.bin`` files.

    Example:
        >>> ckpt = TorchBinCheckpoint("/path/to/Orion-14B-Base")  # doctest: +SKIP
        >>> result = ckpt.load_sharded(rank, model, mappings, device)  # doctest: +SKIP
        >>> model.load_state_dict(result.state_dict, strict=False, assign=True)
    """

    def __init__(self, checkpoint_dir: str):
        self._tensors: dict[str, torch.Tensor] = {}
        for file_name in bin_file_names(checkpoint_dir):
            self._tensors.update(
                _open_bin_file(os.path.join(checkpoint_dir, file_name))
            )

    def get_tensor_names(self) -> set[str]:
        """Return the names of the tensors in the checkpoint."""
        return set(self._tensors)

    def get_slice(self, name: str) -> _TensorSlice:
        """Return a slice view of the named tensor."""
        return _TensorSlice(self._tensors[name])

    def load_sharded(
        self,
        rank: int,
        model: torch.nn.Module,
        mappings: dict[str, str | list[str]],
        device: torch.device,
        strict: bool = True,
    ) -> CheckpointLoadResult:
        """Load the weights of this rank for every parameter of ``model``.

        Args:
            rank: Tensor-parallel rank of this process.
            model: Model whose parameters define what to load. The weight loader
                attached to each parameter shards and fuses the checkpoint
                tensors.
            mappings: Parameter name to checkpoint key, or to a list of keys
                that the weight loader fuses. A parameter that is not in the
                dict loads from the key with its own name.
            device: Target device of the loaded tensors.
            strict: If True, raise when a mapped checkpoint key is missing. If
                False, leave the parameter out and list it in ``missing_keys``.

        Returns:
            CheckpointLoadResult with the state dict of this rank, the
            parameters that were not loaded, and the checkpoint keys that no
            parameter uses.

        Raises:
            RuntimeError: ``strict`` is True and a checkpoint key is missing.
        """
        state_dict: dict[str, torch.Tensor] = {}
        missing_keys: list[str] = []
        referenced: set[str] = set()

        for name, param in model.named_parameters():
            keys = mappings.get(name, name)
            keys = keys if isinstance(keys, list) else [keys]
            referenced.update(keys)
            missing = [k for k in keys if k not in self._tensors]
            if missing:
                if strict:
                    raise RuntimeError(
                        f"Checkpoint key(s) not found for parameter '{name}': "
                        f"{missing}. Use strict=False to skip missing keys."
                    )
                missing_keys.append(name)
                continue
            tensor = get_weight_loader(param).load(
                [self.get_slice(k) for k in keys], rank
            )
            state_dict[name] = tensor.to(device)

        unexpected_keys = sorted(k for k in self._tensors if k not in referenced)
        return CheckpointLoadResult(state_dict, missing_keys, unexpected_keys)
