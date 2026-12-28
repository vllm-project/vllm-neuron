# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint reader for PyTorch ``.bin`` checkpoints.

The ``facebook/opt-*`` checkpoints on the Hugging Face Hub have only
``pytorch_model*.bin`` files and no ``.safetensors`` files. The checkpoint
loader of vLLM Neuron 0.32.0.1.3.0 (``vllm_neuron.utils.checkpoints.
SafetensorsCheckpoint``) reads only safetensors, so this module adds
``TorchBinCheckpoint``, a reader with the same loading interface, and
``has_safetensors_files``, which selects between the two.

The reader uses the plugin's checkpoint-source resolution (a local directory or
a Hugging Face Hub id) and its weight loaders, so the sharding, fusion and bias
transforms of the model run unchanged on a ``.bin`` checkpoint.
"""

import torch

from vllm_neuron.utils.checkpoints import CheckpointLoadResult, _get_checkpoint_source
from vllm_neuron.utils.weight_loader import SliceView, get_weight_loader


class TorchBinCheckpoint:
    """
    Load tensors from PyTorch ``.bin`` checkpoint files.

    Some HuggingFace checkpoints have only ``pytorch_model*.bin`` files and no
    ``.safetensors`` files. This class gives the same loading interface as
    ``SafetensorsCheckpoint``. Each parameter weight loader receives a
    ``SliceView`` of the checkpoint tensor, so the sharding, fusion and bias
    loaders operate without changes.

    The class opens each file with ``torch.load(mmap=True, weights_only=True)``.
    The memory map reads only the tensor regions that a rank uses, and
    ``weights_only`` prevents the execution of pickled code.

    Args:
        model_name_or_path: HuggingFace model name or directory path that contains
            ``.bin`` files.
        cache_dir: Cache directory for HF downloads. Only a HuggingFace model name
            uses this value.

    Example:
        >>> checkpoint = TorchBinCheckpoint("facebook/opt-125m")
        >>> model = Model(...)
        >>> result = checkpoint.load_sharded_pipelined(
        ...     rank=rank, world_size=world_size, model=model,
        ...     mappings={}, device=torch.device("neuron")
        ... )
        >>> model.load_state_dict(result.state_dict, strict=False, assign=True)
    """

    def __init__(self, model_name_or_path: str, cache_dir: str | None = None):
        self._source = _get_checkpoint_source(model_name_or_path, ".bin", cache_dir)
        # Keep only weight files. A training artifact such as training_args.bin
        # is not a state dict.
        self._bin_file_names = [
            f for f in self._source.get_file_names() if f.startswith("pytorch_model")
        ]
        if len(self._bin_file_names) == 0:
            raise FileNotFoundError(
                f"No pytorch_model*.bin files found for {model_name_or_path}. "
                "Use SafetensorsCheckpoint for a .safetensors checkpoint."
            )
        self._tensors: dict[str, torch.Tensor] = {}
        self._indexed = False

    def _ensure_indexed(self) -> None:
        """Open each ``.bin`` file and build the tensor name index."""
        if self._indexed:
            return
        for file_name in self._bin_file_names:
            self._source.download_file(file_name)
            file_path = self._source.get_file_path(file_name)
            state_dict = torch.load(
                file_path, map_location="cpu", mmap=True, weights_only=True
            )
            for key, tensor in state_dict.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                self._tensors[key] = tensor
        self._indexed = True

    def load_sharded(
        self,
        rank: int,
        world_size: int,
        model: torch.nn.Module,
        mappings: dict,
        device: torch.device,
        strict: bool = True,
        dtype_override: dict[str, torch.dtype] | None = None,
    ) -> CheckpointLoadResult:
        """
        Load the rank shard of each model parameter from the checkpoint.

        The semantics of ``mappings`` and ``strict`` are the same as in
        ``SafetensorsCheckpoint.load_sharded``. Each loaded tensor gets the dtype
        of its model parameter, or the dtype in ``dtype_override``.

        Args:
            rank: Tensor parallel rank for this process.
            world_size: Total tensor parallel world size.
            model: Model whose parameters define what to load.
            mappings: Dict mapping parameter names to checkpoint key(s).
            device: Target device for loaded tensors.
            strict: If True, raise RuntimeError when a checkpoint key in the
                mappings is missing. If False, return the missing parameters in
                the result.
            dtype_override: Optional dict mapping parameter names to target dtypes.

        Returns:
            CheckpointLoadResult with state_dict, missing_keys, and unexpected_keys.

        Example:
            >>> checkpoint = TorchBinCheckpoint("/path/to/opt-125m")
            >>> result = checkpoint.load_sharded(0, 1, model, {}, torch.device("cpu"))
            >>> result.missing_keys
            []
        """
        self._ensure_indexed()
        dtype_override = dtype_override or {}
        state_dict: dict[str, torch.Tensor] = {}
        missing_keys: list[str] = []
        referenced_checkpoint_keys: set[str] = set()

        for name, param in model.named_parameters():
            checkpoint_keys = mappings.get(name, name)
            checkpoint_keys = (
                checkpoint_keys
                if isinstance(checkpoint_keys, list)
                else [checkpoint_keys]
            )
            referenced_checkpoint_keys.update(checkpoint_keys)

            missing = [k for k in checkpoint_keys if k not in self._tensors]
            if missing:
                if strict:
                    raise RuntimeError(
                        f"Checkpoint key(s) not found for parameter '{name}': {missing}. "
                        f"Use strict=False to skip missing keys."
                    )
                missing_keys.append(name)
                continue

            weight_loader = get_weight_loader(param)
            tensor = weight_loader.load(
                [self._get_slice(k) for k in checkpoint_keys], rank
            )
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
        """
        Load the rank shard of each model parameter from the checkpoint.

        This method has the same signature as
        ``SafetensorsCheckpoint.load_sharded_pipelined``, so a model can select
        the checkpoint class from the file format. A ``.bin`` file has no lazy
        per-tensor reader, so this method calls ``load_sharded``. The memory map
        keeps the host memory usage small.

        Args:
            rank: Tensor parallel rank for this process.
            world_size: Total tensor parallel world size.
            model: Model whose parameters define what to load.
            mappings: Dict mapping parameter names to checkpoint key(s).
            device: Target device for loaded tensors.
            dtype_override: Optional dict mapping parameter names to target dtypes.
            strict: If True, raise RuntimeError when a checkpoint key in the
                mappings is missing.

        Returns:
            CheckpointLoadResult with state_dict, missing_keys, and unexpected_keys.

        Example:
            >>> checkpoint = TorchBinCheckpoint("facebook/opt-125m")
            >>> result = checkpoint.load_sharded_pipelined(
            ...     rank=0, world_size=1, model=model, mappings={},
            ...     device=torch.device("cpu"))
        """
        return self.load_sharded(
            rank,
            world_size,
            model,
            mappings,
            device,
            strict=strict,
            dtype_override=dtype_override,
        )

    def get_tensor_names(self) -> set[str]:
        """
        Return the set of tensor names in the checkpoint.

        Example:
            >>> names = TorchBinCheckpoint("/path/to/opt-125m").get_tensor_names()
        """
        self._ensure_indexed()
        return set(self._tensors.keys())

    def get_tensor(self, name: str) -> torch.Tensor:
        """
        Return the full checkpoint tensor with the given name.

        Example:
            >>> w = TorchBinCheckpoint("/path/to/opt-125m").get_tensor(
            ...     "decoder.embed_tokens.weight")
        """
        self._ensure_indexed()
        return self._tensors[name]

    def get_num_files(self) -> int:
        """
        Return the number of ``pytorch_model*.bin`` files in the checkpoint.

        Example:
            >>> num_files = TorchBinCheckpoint("/path/to/opt-125m").get_num_files()
        """
        return len(self._bin_file_names)

    def _get_slice(self, name: str) -> SliceView:
        """Return a lazy ``SliceView`` of a checkpoint tensor."""
        return SliceView(self._tensors[name])


def has_safetensors_files(
    model_name_or_path: str, cache_dir: str | None = None
) -> bool:
    """
    Report whether a checkpoint has ``.safetensors`` files.

    Use the result to select ``SafetensorsCheckpoint`` or ``TorchBinCheckpoint``.

    Args:
        model_name_or_path: HuggingFace model name or local directory path.
        cache_dir: Cache directory for HF downloads.

    Returns:
        True if the checkpoint has one or more ``.safetensors`` files.

    Example:
        >>> cls = (SafetensorsCheckpoint if has_safetensors_files(path)
        ...        else TorchBinCheckpoint)
    """
    source = _get_checkpoint_source(model_name_or_path, ".safetensors", cache_dir)
    return len(source.get_file_names()) > 0
