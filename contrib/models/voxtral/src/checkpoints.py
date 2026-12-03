# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Safetensors checkpoint that reads only the files of the checkpoint index, built on ``vllm_neuron/utils/checkpoints.py`` (vLLM Neuron 0.32.0.1.3.0).

The shared ``SafetensorsCheckpoint`` reads every ``.safetensors`` file of a
checkpoint. ``mistralai/Voxtral-Mini-3B-2507`` holds the two HuggingFace
shards that ``model.safetensors.index.json`` names, and also
``consolidated.safetensors``, a second copy of the weights in the Mistral
layout (about 9 GB) that the index does not name. The shared class would
download that copy for a Hub id and read it into the page cache, although no
model parameter maps to its tensor names.

``IndexedSafetensorsCheckpoint`` is the shared class with one change: after
the shared constructor lists the files, it keeps only the files that the index
names, in its own file list and in the file list of its checkpoint source (the
pipelined loader reads the files of the source into the page cache).
``filter_indexed_safetensors_files`` has the same rule as
``filter_duplicate_safetensors_files`` in upstream vLLM.
"""

import json
import logging
import os

from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

logger = logging.getLogger(__name__)

SAFETENSORS_INDEX_FILE_NAME = "model.safetensors.index.json"


def filter_indexed_safetensors_files(
    file_names: list[str], index_path: str | None
) -> list[str]:
    """Keep only the safetensors files that the checkpoint index refers to.

    Args:
        file_names: Safetensors file names in the checkpoint.
        index_path: Local path of ``model.safetensors.index.json``, or None
            if the checkpoint has no index.

    Returns:
        The file names that the index refers to, in the input order. If there
        is no index, or the index refers to none of the files, the input list.

    Example:
        >>> filter_indexed_safetensors_files(
        ...     ["consolidated.safetensors",
        ...      "model-00001-of-00002.safetensors",
        ...      "model-00002-of-00002.safetensors"],
        ...     "/path/to/model/model.safetensors.index.json",
        ... )
        ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
    """
    if index_path is None or not os.path.isfile(index_path):
        return file_names
    with open(index_path) as f:
        weight_map = json.load(f).get("weight_map", {})
    indexed = set(weight_map.values())
    kept = [name for name in file_names if name in indexed]
    if not kept:
        return file_names
    dropped = [name for name in file_names if name not in indexed]
    if dropped:
        logger.info(
            "Safetensors files %s are not in %s. The loader ignores them.",
            dropped,
            SAFETENSORS_INDEX_FILE_NAME,
        )
    return kept


def _index_path(model_name_or_path: str, cache_dir: str | None) -> str | None:
    """Return the local path of the checkpoint index, or None without an index.

    A local directory gives its own index path. A HuggingFace model id
    downloads the index, as the shared HuggingFace source downloads the
    shards.
    """
    if os.path.isdir(model_name_or_path):
        return os.path.join(model_name_or_path, SAFETENSORS_INDEX_FILE_NAME)

    from huggingface_hub import hf_hub_download, list_repo_files

    if SAFETENSORS_INDEX_FILE_NAME not in list_repo_files(model_name_or_path):
        return None
    return hf_hub_download(
        model_name_or_path, SAFETENSORS_INDEX_FILE_NAME, cache_dir=cache_dir
    )


class _IndexedSource:
    """A checkpoint source that lists only the given files.

    Every other attribute (``download_file``, ``get_file_path``) is the one
    of the wrapped source.
    """

    def __init__(self, source, file_names: list[str]):
        self._source = source
        self._file_names = list(file_names)

    def get_file_names(self) -> list[str]:
        return list(self._file_names)

    def __getattr__(self, name):
        return getattr(self._source, name)


class IndexedSafetensorsCheckpoint(SafetensorsCheckpoint):
    """``SafetensorsCheckpoint`` over the files of the checkpoint index only.

    Example:
        >>> checkpoint = IndexedSafetensorsCheckpoint("/path/to/Voxtral-Mini-3B-2507")
        >>> result = checkpoint.load_sharded_pipelined(
        ...     rank, world_size, model, mappings, device
        ... )
    """

    def __init__(self, model_name_or_path: str, cache_dir: str | None = None):
        super().__init__(model_name_or_path, cache_dir)
        if self.is_dummy:
            return
        kept = filter_indexed_safetensors_files(
            self._safetensor_file_names, _index_path(model_name_or_path, cache_dir)
        )
        self._safetensor_file_names = kept
        self._source = _IndexedSource(self._source, kept)
