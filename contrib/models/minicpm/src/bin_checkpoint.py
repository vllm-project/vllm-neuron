# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loading for checkpoints in the PyTorch ``pytorch_model*.bin`` format.

``openbmb/MiniCPM-2B-sft-bf16`` ships its weights as one
``pytorch_model.bin`` file and has no ``.safetensors`` file. The plugin's
``vllm_neuron.utils.checkpoints.SafetensorsCheckpoint`` reads only
safetensors files, so this module adds:

- ``TorchBinCheckpoint``: the ``load_sharded`` / ``load_sharded_pipelined``
  interface of ``SafetensorsCheckpoint`` for ``pytorch_model*.bin`` files.
- ``open_checkpoint``: selects ``SafetensorsCheckpoint`` when the checkpoint
  has ``.safetensors`` files, and ``TorchBinCheckpoint`` otherwise.

Each file is opened with ``torch.load(mmap=True, weights_only=True)``. The
per-parameter weight loaders of the plugin (``SliceView`` over the mapped
tensor) then read only the rows and columns of each rank's shard.
"""

import os

import torch

from vllm_neuron.utils.checkpoints import CheckpointLoadResult, SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SliceView, get_weight_loader

_BIN_PREFIX = "pytorch_model"
_BIN_SUFFIX = ".bin"


def _is_bin_file(name: str) -> bool:
    return name.startswith(_BIN_PREFIX) and name.endswith(_BIN_SUFFIX)


def _repo_files(model_name_or_path: str, revision: str | None) -> list[str]:
    """Return the top-level file names of a local directory or a Hub repository."""
    if os.path.isdir(model_name_or_path):
        return sorted(os.listdir(model_name_or_path))
    from huggingface_hub import list_repo_files

    return sorted(
        f
        for f in list_repo_files(model_name_or_path, revision=revision)
        if "/" not in f
    )


def _engine_revision() -> str | None:
    """Return the ``--revision`` of the running engine, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "revision", None)


class TorchBinCheckpoint:
    """Load sharded parameters from PyTorch ``pytorch_model*.bin`` files.

    The class has the load interface of ``SafetensorsCheckpoint``. Each rank
    maps the files itself and loads its shards one parameter at a time. The
    ranks on one host share the OS page cache of the mapped files.

    Args:
        model_name_or_path: HuggingFace model name, or a local directory that
            contains the ``pytorch_model*.bin`` files.
        cache_dir: Cache directory for HuggingFace downloads.
        revision: Hub revision of ``model_name_or_path``. Ignored for a local
            directory.

    Example:
        >>> checkpoint = TorchBinCheckpoint("/path/to/MiniCPM-2B-sft-bf16")
        >>> result = checkpoint.load_sharded(
        ...     rank=0, world_size=2, model=model, mappings={}, device="cpu"
        ... )
        >>> model.load_state_dict(result.state_dict, strict=False, assign=True)
    """

    def __init__(
        self,
        model_name_or_path: str,
        cache_dir: str | None = None,
        revision: str | None = None,
    ):
        self._model_name_or_path = model_name_or_path
        self._cache_dir = cache_dir
        self._revision = revision
        self._file_names = [
            f for f in _repo_files(model_name_or_path, revision) if _is_bin_file(f)
        ]
        if not self._file_names:
            raise FileNotFoundError(
                f"No {_BIN_PREFIX}*{_BIN_SUFFIX} files found for "
                f"{model_name_or_path}. Supply a checkpoint that has .safetensors "
                f"or {_BIN_PREFIX}*{_BIN_SUFFIX} weight files."
            )
        self._tensors: dict[str, torch.Tensor] | None = None

    def _file_path(self, file_name: str) -> str:
        if os.path.isdir(self._model_name_or_path):
            return os.path.join(self._model_name_or_path, file_name)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            self._model_name_or_path,
            file_name,
            revision=self._revision,
            cache_dir=self._cache_dir,
        )

    def _ensure_indexed(self) -> dict[str, torch.Tensor]:
        """Map each ``.bin`` file and index its tensors by name."""
        if self._tensors is None:
            tensors: dict[str, torch.Tensor] = {}
            for file_name in self._file_names:
                state = torch.load(
                    self._file_path(file_name),
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
                tensors.update(
                    (k, v) for k, v in state.items() if isinstance(v, torch.Tensor)
                )
            self._tensors = tensors
        return self._tensors

    def get_tensor_names(self) -> set[str]:
        """Return the set of tensor names in the checkpoint.

        Example:
            >>> names = TorchBinCheckpoint("/path/to/ckpt").get_tensor_names()
        """
        return set(self._ensure_indexed())

    def get_num_files(self) -> int:
        """Return the number of ``pytorch_model*.bin`` files in the checkpoint.

        Example:
            >>> TorchBinCheckpoint("/path/to/MiniCPM-2B-sft-bf16").get_num_files()
            1
        """
        return len(self._file_names)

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

        The weight loader of each parameter makes the shard. The method then
        casts the shard to the parameter dtype, or to the dtype in
        ``dtype_override``.

        Args:
            rank: Tensor parallel rank of this process.
            world_size: Tensor parallel world size.
            model: Model whose parameters define what to load.
            mappings: Dict that maps parameter names to checkpoint key(s).
            device: Target device of the loaded tensors.
            dtype_override: Optional dict that maps parameter names to dtypes.
            strict: If True, raise RuntimeError when a checkpoint key is
                missing. If False, list the parameter in ``missing_keys``.

        Returns:
            CheckpointLoadResult with state_dict, missing_keys and
            unexpected_keys.

        Example:
            >>> result = TorchBinCheckpoint("/path/to/ckpt").load_sharded(
            ...     rank=0, world_size=1, model=model, mappings={}, device="cpu"
            ... )
        """
        tensors = self._ensure_indexed()
        dtype_override = dtype_override or {}
        state_dict: dict[str, torch.Tensor] = {}
        missing_keys: list[str] = []
        referenced: set[str] = set()

        for name, param in model.named_parameters():
            checkpoint_keys = mappings.get(name, name)
            if not isinstance(checkpoint_keys, list):
                checkpoint_keys = [checkpoint_keys]
            referenced.update(checkpoint_keys)

            missing = [k for k in checkpoint_keys if k not in tensors]
            if missing:
                if strict:
                    raise RuntimeError(
                        f"Checkpoint key(s) not found for parameter '{name}': "
                        f"{missing}. Use strict=False to skip missing keys."
                    )
                missing_keys.append(name)
                continue

            tensor = get_weight_loader(param).load(
                [SliceView(tensors[k]) for k in checkpoint_keys], rank
            )
            # Copy the shard out of the memory map before the device move.
            tensor = tensor.clone(memory_format=torch.contiguous_format)
            target_dtype = dtype_override.get(name, param.dtype)
            if tensor.dtype != target_dtype:
                tensor = tensor.to(target_dtype)
            state_dict[name] = tensor.to(device)

        unexpected_keys = [k for k in tensors if k not in referenced]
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

        The memory map already reads only the bytes of each shard, so this
        method calls :meth:`load_sharded` with the same arguments.

        Example:
            >>> result = TorchBinCheckpoint("/path/to/ckpt").load_sharded_pipelined(
            ...     rank, world_size, model, mappings, torch.device("neuron")
            ... )
        """
        return self.load_sharded(
            rank, world_size, model, mappings, device, dtype_override, strict
        )


def open_checkpoint(
    model_name_or_path: str,
    cache_dir: str | None = None,
    revision: str | None = None,
) -> "SafetensorsCheckpoint | TorchBinCheckpoint":
    """Open a checkpoint in the safetensors format or in the ``.bin`` format.

    Inside an engine, ``revision`` defaults to the engine's ``--revision``.

    Args:
        model_name_or_path: HuggingFace model name or local directory.
        cache_dir: Cache directory for HuggingFace downloads.
        revision: Hub revision. None reads the engine's revision, if any.

    Returns:
        ``SafetensorsCheckpoint`` when the checkpoint has ``.safetensors``
        files, ``TorchBinCheckpoint`` otherwise.

    Example:
        >>> checkpoint = open_checkpoint("/path/to/MiniCPM-2B-sft-bf16")
        >>> isinstance(checkpoint, TorchBinCheckpoint)
        True
    """
    if revision is None:
        revision = _engine_revision()
    names = _repo_files(model_name_or_path, revision)
    if any(f.endswith(".safetensors") for f in names):
        return SafetensorsCheckpoint(model_name_or_path, cache_dir)
    return TorchBinCheckpoint(model_name_or_path, cache_dir, revision)
