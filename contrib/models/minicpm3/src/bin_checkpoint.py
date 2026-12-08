# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sharded loader for ``pytorch_model*.bin`` checkpoints, adapted from ``SafetensorsCheckpoint.load_sharded`` in ``vllm_neuron/utils/checkpoints.py``.

The published MiniCPM3-4B checkpoint has one ``pytorch_model.bin`` and no
``.safetensors`` file, and ``SafetensorsCheckpoint`` reads only
``.safetensors`` files. This module adds the two pieces that the model needs
for such a checkpoint and nothing else:

* :func:`torch_bin_files` decides which loader applies. It returns None when
  the checkpoint has ``.safetensors`` files or vLLM selects
  ``--load-format dummy``; ``SafetensorsCheckpoint`` handles both cases.
* :func:`load_torch_bin_sharded` opens each file with
  ``torch.load(mmap=True, weights_only=True)``, wraps each tensor in the
  plugin's ``SliceView`` and calls the weight loader of each parameter, as
  ``load_sharded`` does for a safetensors slice. The tensor data stays in the
  memory-mapped file until a loader reads its shard. ``weights_only=True``
  refuses a pickle that holds anything other than tensors and plain
  containers.
"""

import logging
import os

import torch
from torch import nn

from vllm_neuron.utils.weight_loader import SliceView, get_weight_loader

logger = logging.getLogger(__name__)

# File name prefix and extension of a PyTorch pickle weight file. The prefix
# keeps other pickles of a checkpoint (``training_args.bin``) out.
TORCH_BIN_PREFIX = "pytorch_model"
TORCH_BIN_EXTENSION = ".bin"
_SAFETENSORS_EXTENSION = ".safetensors"


def _current_load_settings() -> tuple[str | None, bool]:
    """Return the ``--revision`` and whether ``--load-format dummy`` is set.

    Outside a vLLM engine (no current config) the result is ``(None, False)``.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None, False
    model_config = getattr(vllm_config, "model_config", None)
    revision = getattr(model_config, "revision", None)
    load_config = getattr(vllm_config, "load_config", None)
    is_dummy = getattr(load_config, "load_format", None) == "dummy"
    return revision, is_dummy


def _is_torch_bin(name: str) -> bool:
    return name.startswith(TORCH_BIN_PREFIX) and name.endswith(TORCH_BIN_EXTENSION)


def torch_bin_files(
    model_name_or_path: str, cache_dir: str | None = None
) -> list[str] | None:
    """Return the local paths of the ``pytorch_model*.bin`` files to load.

    Args:
        model_name_or_path: A local checkpoint directory or a HuggingFace id.
            A HuggingFace id lists and downloads the top-level files at the
            ``--revision`` of the engine (the default branch without one).
        cache_dir: HuggingFace download cache (``--download-dir``).

    Returns:
        The sorted local file paths, or None when ``SafetensorsCheckpoint``
        applies: the checkpoint has a ``.safetensors`` file, or the load
        format is ``dummy``.

    Raises:
        FileNotFoundError: The checkpoint has neither kind of weight file.

    Example:
        >>> torch_bin_files("/path/to/MiniCPM3-4B")
        ['/path/to/MiniCPM3-4B/pytorch_model.bin']
    """
    revision, is_dummy = _current_load_settings()
    if is_dummy:
        return None

    if os.path.isdir(model_name_or_path):
        names = sorted(os.listdir(model_name_or_path))
    else:
        from huggingface_hub import list_repo_files

        names = sorted(
            name
            for name in list_repo_files(model_name_or_path, revision=revision)
            if "/" not in name
        )
    if any(name.endswith(_SAFETENSORS_EXTENSION) for name in names):
        return None
    bin_names = [name for name in names if _is_torch_bin(name)]
    if not bin_names:
        raise FileNotFoundError(
            f"No {_SAFETENSORS_EXTENSION} or {TORCH_BIN_PREFIX}*{TORCH_BIN_EXTENSION} "
            f"files found for {model_name_or_path}."
        )
    logger.info(
        "Checkpoint %s has no %s files. Load %s.",
        model_name_or_path,
        _SAFETENSORS_EXTENSION,
        bin_names,
    )
    if os.path.isdir(model_name_or_path):
        return [os.path.join(model_name_or_path, name) for name in bin_names]

    from huggingface_hub import hf_hub_download

    return [
        hf_hub_download(
            model_name_or_path, name, revision=revision, cache_dir=cache_dir
        )
        for name in bin_names
    ]


def _open_torch_bin(file_path: str) -> dict[str, torch.Tensor]:
    """Memory-map one ``torch.save`` state dict and return its tensors.

    ``mmap=True`` needs the zip format of ``torch.save`` (the default since
    PyTorch 1.6).
    """
    state_dict = torch.load(file_path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Checkpoint file {file_path} does not contain a state dict "
            f"(type {type(state_dict).__name__}). Save the file with "
            f"torch.save(model.state_dict(), path)."
        )
    return {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}


def load_torch_bin_sharded(
    file_paths: list[str],
    rank: int,
    model: nn.Module,
    mappings: dict[str, str | list[str]],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Build this rank's state dict from ``pytorch_model*.bin`` files.

    Each parameter reads the checkpoint key(s) that ``mappings`` gives (its
    own name when it has no entry) through its weight loader, the same
    contract as ``SafetensorsCheckpoint.load_sharded``. The result has the
    parameter's dtype, on ``device``.

    Args:
        file_paths: Local paths of the weight files.
        rank: Tensor-parallel rank that selects the shard.
        model: Model whose parameters define what to load.
        mappings: Parameter name -> checkpoint key, or list of keys to fuse.
        device: Device of the returned tensors.

    Returns:
        Parameter name -> tensor, for ``load_state_dict(..., assign=True)``.

    Raises:
        RuntimeError: A mapped checkpoint key is not in the files.

    Example:
        >>> files = torch_bin_files("/path/to/MiniCPM3-4B")
        >>> state = load_torch_bin_sharded(files, rank, model, mappings, device)
        >>> model.load_state_dict(state, strict=False, assign=True)
    """
    tensors: dict[str, torch.Tensor] = {}
    for file_path in file_paths:
        tensors.update(_open_torch_bin(file_path))

    state_dict: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        missing = [k for k in keys if k not in tensors]
        if missing:
            raise RuntimeError(
                f"Checkpoint key(s) not found for parameter '{name}': {missing}."
            )
        tensor = get_weight_loader(param).load(
            [SliceView(tensors[k]) for k in keys], rank
        )
        # copy=True gives each parameter its own storage, also on the CPU,
        # instead of a view of the memory-mapped file.
        state_dict[name] = tensor.to(device=device, dtype=param.dtype, copy=True)
    return state_dict
