# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint loader for ``pytorch_model*.bin`` files, built on the plugin's loader.

``nvidia/Minitron-8B-Base`` has no ``.safetensors`` file. Its weights are in
one ``pytorch_model.bin`` file. vLLM Neuron 0.32.0.1.3.0 loads only
safetensors checkpoints (``vllm_neuron.utils.checkpoints.SafetensorsCheckpoint``),
so this module adds two pieces and nothing else:

- ``PytorchBinCheckpoint``: the load interface of ``SafetensorsCheckpoint``
  for ``pytorch_model*.bin`` files.
- ``open_checkpoint``: selects ``SafetensorsCheckpoint`` when the checkpoint
  has ``.safetensors`` files, and ``PytorchBinCheckpoint`` otherwise.

Both reuse the checkpoint sources (local directory or HuggingFace Hub) and the
per-parameter weight loaders of the plugin, so each rank reads only its shard.
"""

import os

import torch

from vllm_neuron.utils.checkpoints import (
    CheckpointLoadResult,
    SafetensorsCheckpoint,
    _get_checkpoint_source,
)
from vllm_neuron.utils.weight_loader import SliceView, get_weight_loader


class PytorchBinCheckpoint:
    """Loads sharded parameters from PyTorch ``.bin`` checkpoint files.

    Use this class for a checkpoint that has no ``.safetensors`` files. The
    class reads each ``pytorch_model*.bin`` file with ``torch.load`` and
    ``mmap=True``. It wraps each tensor in a ``SliceView``, so the
    ``SafetensorsWeightLoader`` of each parameter reads only its shard.

    The class has the same load interface as ``SafetensorsCheckpoint``. The
    load is sequential and does not use the page-cache pipeline.

    Args:
        model_name_or_path: HuggingFace model name or local directory that
            contains the ``.bin`` files.
        cache_dir: Cache directory for HuggingFace downloads.

    Example:
        >>> checkpoint = PytorchBinCheckpoint("/path/to/ckpt")
        >>> result = checkpoint.load_sharded_pipelined(
        ...     rank=rank, world_size=world_size, model=model,
        ...     mappings={}, device=torch.device("neuron")
        ... )
        >>> model.load_state_dict(result.state_dict, strict=False, assign=True)
    """

    def __init__(self, model_name_or_path: str, cache_dir: str | None = None):
        self._source = _get_checkpoint_source(model_name_or_path, ".bin", cache_dir)
        self._bin_file_names = [
            f
            for f in self._source.get_file_names()
            if os.path.basename(f).startswith("pytorch_model")
        ]
        if not self._bin_file_names:
            raise FileNotFoundError(
                f"No pytorch_model*.bin files found for {model_name_or_path}. "
                "Supply a checkpoint with .safetensors or pytorch_model*.bin files."
            )
        self._tensors: dict[str, torch.Tensor] | None = None

    def _ensure_indexed(self) -> None:
        """Open each ``.bin`` file with mmap and index its tensors."""
        if self._tensors is not None:
            return
        tensors: dict[str, torch.Tensor] = {}
        for file_name in self._bin_file_names:
            self._source.download_file(file_name)
            file_path = self._source.get_file_path(file_name)
            loaded = torch.load(
                file_path, map_location="cpu", mmap=True, weights_only=True
            )
            for key, value in loaded.items():
                if isinstance(value, torch.Tensor):
                    tensors[key] = value
        self._tensors = tensors

    def get_tensor_names(self) -> set[str]:
        """Return the set of tensor names in the checkpoint.

        Returns:
            The checkpoint tensor names.

        Example:
            >>> names = PytorchBinCheckpoint("/path/to/ckpt").get_tensor_names()
        """
        self._ensure_indexed()
        return set(self._tensors.keys())

    def get_num_files(self) -> int:
        """Return the number of ``.bin`` weight files in the checkpoint.

        Returns:
            The number of ``pytorch_model*.bin`` files.

        Example:
            >>> num_files = PytorchBinCheckpoint("/path/to/ckpt").get_num_files()
        """
        return len(self._bin_file_names)

    def load_sharded(
        self,
        rank: int,
        world_size: int,
        model: torch.nn.Module,
        mappings: dict,
        device: torch.device,
        dtype_override: dict[str, torch.dtype] | None = None,
        strict: bool = True,
    ) -> CheckpointLoadResult:
        """Load the shard of each model parameter for one rank.

        Args:
            rank: Tensor parallel rank for this process.
            world_size: Total tensor parallel world size.
            model: Model whose parameters define what to load.
            mappings: Dict that maps parameter names to checkpoint key(s).
            device: Target device for the loaded tensors.
            dtype_override: Optional dict that maps parameter names to target
                dtypes. The other parameters use the model parameter dtype.
            strict: If True, raise RuntimeError when a checkpoint key is not
                found. If False, return the parameter in missing_keys.

        Returns:
            CheckpointLoadResult with state_dict, missing_keys, and unexpected_keys.

        Example:
            >>> result = PytorchBinCheckpoint("/path/to/ckpt").load_sharded(
            ...     rank=0, world_size=1, model=model, mappings={},
            ...     device=torch.device("cpu"),
            ... )
        """
        self._ensure_indexed()
        dtype_override = dtype_override or {}
        state_dict: dict[str, torch.Tensor] = {}
        missing_keys: list[str] = []
        referenced_checkpoint_keys: set[str] = set()

        for name, param in model.named_parameters():
            checkpoint_keys = mappings.get(name, name)
            if not isinstance(checkpoint_keys, list):
                checkpoint_keys = [checkpoint_keys]
            referenced_checkpoint_keys.update(checkpoint_keys)

            missing = [k for k in checkpoint_keys if k not in self._tensors]
            if missing:
                if strict:
                    raise RuntimeError(
                        f"Checkpoint key(s) not found for parameter '{name}': "
                        f"{missing}. Use strict=False to skip missing keys."
                    )
                missing_keys.append(name)
                continue

            weight_loader = get_weight_loader(param)
            tensor = weight_loader.load(
                [SliceView(self._tensors[k]) for k in checkpoint_keys], rank
            )
            # Copy the shard into new contiguous CPU memory. A shard can be a
            # view with a storage offset into the mmap file of the checkpoint.
            # A device move must not receive such a view.
            tensor = tensor.clone(memory_format=torch.contiguous_format)
            target_dtype = dtype_override.get(name, param.dtype)
            if tensor.dtype != target_dtype:
                tensor = tensor.to(target_dtype)
            state_dict[name] = tensor.to(device)

        unexpected_keys = [
            k for k in self._tensors if k not in referenced_checkpoint_keys
        ]
        return CheckpointLoadResult(state_dict, missing_keys, unexpected_keys)

    def load_sharded_pipelined(
        self,
        rank: int,
        world_size: int,
        model: torch.nn.Module,
        mappings: dict,
        device: torch.device,
        dtype_override: dict[str, torch.dtype] | None = None,
        strict: bool = True,
    ) -> CheckpointLoadResult:
        """Load the shards with the ``SafetensorsCheckpoint`` interface.

        A ``.bin`` file has no lazy slice reader, so this method calls
        :meth:`load_sharded`. The arguments and the result are the same.

        Example:
            >>> result = PytorchBinCheckpoint("/path/to/ckpt").load_sharded_pipelined(
            ...     rank=rank, world_size=world_size, model=model,
            ...     mappings={}, device=torch.device("neuron"),
            ... )
        """
        return self.load_sharded(
            rank, world_size, model, mappings, device, dtype_override, strict
        )


def open_checkpoint(
    model_name_or_path: str, cache_dir: str | None = None
) -> "SafetensorsCheckpoint | PytorchBinCheckpoint":
    """Open a checkpoint in the safetensors format or in the ``.bin`` format.

    The function selects ``SafetensorsCheckpoint`` when ``.safetensors``
    files exist. Otherwise it selects ``PytorchBinCheckpoint``.

    Args:
        model_name_or_path: HuggingFace model name or local directory path.
        cache_dir: Cache directory for HuggingFace downloads.

    Returns:
        A checkpoint object with the ``load_sharded_pipelined`` interface.

    Example:
        >>> checkpoint = open_checkpoint("nvidia/Minitron-8B-Base")
        >>> isinstance(checkpoint, PytorchBinCheckpoint)
        True
    """
    source = _get_checkpoint_source(model_name_or_path, ".safetensors", cache_dir)
    if source.get_file_names():
        return SafetensorsCheckpoint(model_name_or_path, cache_dir)
    return PytorchBinCheckpoint(model_name_or_path, cache_dir)
