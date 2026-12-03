# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Safetensors checkpoint that reads only the files of its index.

The Mamba-Codestral repository holds the weights twice: the HuggingFace shards
that ``model.safetensors.index.json`` names, and a second copy in the Mistral
format, ``consolidated.safetensors`` (14.6 GB, other tensor names).
``SafetensorsCheckpoint`` reads every ``.safetensors`` file of a folder or a
Hub repository, so it would also download and read the second copy. This
subclass keeps only the files that the weight map of the index names. A
checkpoint without an index (a single ``model.safetensors``) keeps all files.
"""

import json
import os

from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

INDEX_FILE = "model.safetensors.index.json"


def indexed_file_names(model_name_or_path: str, cache_dir: str | None) -> set | None:
    """Return the file names in the weight map of the index, or None.

    Args:
        model_name_or_path: Local checkpoint directory or HuggingFace Hub id.
        cache_dir: HuggingFace cache directory for a Hub id.

    Returns:
        The set of shard file names, or None when the checkpoint has no index.
    """
    if os.path.isdir(model_name_or_path):
        path = os.path.join(model_name_or_path, INDEX_FILE)
        if not os.path.isfile(path):
            return None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            path = hf_hub_download(model_name_or_path, INDEX_FILE, cache_dir=cache_dir)
        except EntryNotFoundError:
            return None
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    return set(weight_map.values())


class IndexedSafetensorsCheckpoint(SafetensorsCheckpoint):
    """``SafetensorsCheckpoint`` restricted to the shards of the index."""

    def __init__(self, model_name_or_path: str, cache_dir: str | None = None):
        super().__init__(model_name_or_path, cache_dir)
        if self.is_dummy:
            return
        names = indexed_file_names(model_name_or_path, cache_dir)
        if names is None:
            return
        kept = [f for f in self._safetensor_file_names if f in names]
        missing = names.difference(kept)
        if missing:
            raise FileNotFoundError(
                f"{model_name_or_path} has no file {sorted(missing)} that "
                f"{INDEX_FILE} names. Download every shard of the index."
            )
        self._safetensor_file_names = kept
