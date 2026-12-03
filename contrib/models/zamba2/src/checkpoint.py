# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint reader that loads only the safetensors shards of the index.

``vllm_neuron.utils.checkpoints.SafetensorsCheckpoint`` reads every
``*.safetensors`` file of a checkpoint. The Zamba2-7B-Instruct repository has
two shard sets: the ``*-of-00003`` set that ``model.safetensors.index.json``
names, and a ``*-of-00004`` set with other tensor names and an
``lm_head.weight``. HF ``from_pretrained`` reads only the indexed set, so this
reader does the same:

- A Hub id resolves to a local snapshot of the requested revision with the
  index and the shards it names (``huggingface_hub.snapshot_download``).
- The list of files that the base class reads keeps only the shards that the
  index names. A checkpoint without an index keeps all its files.
"""

import json
import os

from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

INDEX_NAME = "model.safetensors.index.json"


def indexed_shards(index_path: str) -> set[str] | None:
    """Return the shard file names that a safetensors index names.

    Returns:
        The shard names, or None if the file does not exist or has no
        ``weight_map``.
    """
    if not os.path.isfile(index_path):
        return None
    with open(index_path) as f:
        weight_map = json.load(f).get("weight_map") or {}
    return set(weight_map.values()) or None


def _dummy_load_format() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return vllm_config is not None and vllm_config.load_config.load_format == "dummy"


def resolve_checkpoint_dir(
    model: str, revision: str | None = None, cache_dir: str | None = None
) -> str:
    """Return a local directory with the indexed shards of ``model``.

    A local directory is returned as it is. A Hub id downloads (or finds in
    the cache) the index and the shards it names at ``revision``.
    """
    if os.path.isdir(model):
        return model
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        index = hf_hub_download(
            model, INDEX_NAME, revision=revision, cache_dir=cache_dir
        )
    except EntryNotFoundError:
        patterns = ["*.safetensors"]
    else:
        patterns = [INDEX_NAME, *sorted(indexed_shards(index) or ["*.safetensors"])]
    return snapshot_download(
        model, revision=revision, cache_dir=cache_dir, allow_patterns=patterns
    )


class IndexedSafetensorsCheckpoint(SafetensorsCheckpoint):
    """``SafetensorsCheckpoint`` over the shards that the index names.

    Args:
        model_name_or_path: Hub id or local checkpoint directory.
        cache_dir: HF cache directory for a Hub id.
        revision: Revision of a Hub id. None selects the default branch.

    Raises:
        FileNotFoundError: The index names a shard that the directory lacks.
    """

    def __init__(
        self,
        model_name_or_path: str,
        cache_dir: str | None = None,
        revision: str | None = None,
    ):
        if not _dummy_load_format():
            model_name_or_path = resolve_checkpoint_dir(
                model_name_or_path, revision, cache_dir
            )
        super().__init__(model_name_or_path, cache_dir)
        if self.is_dummy:
            return
        shards = indexed_shards(os.path.join(model_name_or_path, INDEX_NAME))
        if shards is None:
            return
        missing = sorted(shards - set(self._safetensor_file_names))
        if missing:
            raise FileNotFoundError(
                f"The safetensors index of {model_name_or_path} names the shards "
                f"{missing}, which the directory does not have. Download the "
                "complete checkpoint."
            )
        # The base class reads every file in this list.
        self._safetensor_file_names = [
            name for name in self._safetensor_file_names if name in shards
        ]
