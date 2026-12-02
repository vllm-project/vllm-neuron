# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The HuggingFace-format shards of a Mistral-Small-3.1 checkpoint.

The checkpoint repository holds two copies of the weights: the HuggingFace
layout (``model-0000N-of-00010.safetensors``, listed in
``model.safetensors.index.json``) and the Mistral layout in
``consolidated.safetensors``, which the index does not list. The plugin's
``SafetensorsCheckpoint`` reads every ``.safetensors`` file of a directory
(or of a Hub repository), so it would also read the second copy.

``hf_shard_dir`` gives ``SafetensorsCheckpoint`` a directory that holds the
index shards only, through the public loader API: for a local directory that
also has ``consolidated.safetensors``, a temporary directory of symbolic links
to the index shards; for a Hub id, a download of the index shards at the
engine's ``--revision``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator

logger = logging.getLogger(__name__)

#: The index of the HuggingFace-format shards.
INDEX_FILE = "model.safetensors.index.json"
#: The Mistral-format copy of the weights, which the index does not list.
CONSOLIDATED_FILE = "consolidated.safetensors"


def index_shards(checkpoint_dir: str) -> list[str]:
    """Return the shard file names of the index of a local checkpoint.

    A checkpoint without an index has a single ``model.safetensors`` file.

    Raises:
        FileNotFoundError: If the directory has neither an index nor a
            ``model.safetensors`` file.

    Example:
        >>> index_shards("/path/to/Mistral-Small-3.1-24B-Instruct-2503")  # doctest: +SKIP
        ['model-00001-of-00010.safetensors', ..., 'model-00010-of-00010.safetensors']
    """
    index_path = os.path.join(checkpoint_dir, INDEX_FILE)
    if os.path.isfile(index_path):
        with open(index_path) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    if os.path.isfile(os.path.join(checkpoint_dir, "model.safetensors")):
        return ["model.safetensors"]
    raise FileNotFoundError(
        f"{checkpoint_dir} has no {INDEX_FILE} and no model.safetensors. Supply "
        "a checkpoint in the HuggingFace format."
    )


def _current_revision() -> str | None:
    """Return the ``--revision`` of the engine in this process, or None."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "revision", None)


def _dummy_load_format() -> bool:
    """Return True when the engine runs with ``--load-format dummy``."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    load_config = getattr(vllm_config, "load_config", None)
    return getattr(load_config, "load_format", None) == "dummy"


@contextlib.contextmanager
def hf_shard_dir(
    model_name_or_path: str,
    cache_dir: str | None = None,
    revision: str | None = None,
) -> Iterator[str]:
    """Yield a local directory whose ``.safetensors`` files are the index shards.

    Args:
        model_name_or_path: A local checkpoint directory or a Hub id.
        cache_dir: The download directory for a Hub id (vLLM's
            ``--download-dir``), or None for the default cache.
        revision: The Hub revision. None reads the ``--revision`` of the engine
            in this process.

    Yields:
        The directory to give ``SafetensorsCheckpoint``. With
        ``--load-format dummy`` it is ``model_name_or_path`` unchanged, because
        the loader then reads no file.

    Example:
        >>> with hf_shard_dir("/path/to/checkpoint") as path:  # doctest: +SKIP
        ...     checkpoint = SafetensorsCheckpoint(path)
    """
    if _dummy_load_format():
        yield model_name_or_path
        return

    if os.path.isdir(model_name_or_path):
        local_dir = model_name_or_path
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        revision = revision or _current_revision()
        index_path = hf_hub_download(
            model_name_or_path, INDEX_FILE, revision=revision, cache_dir=cache_dir
        )
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        local_dir = snapshot_download(
            model_name_or_path,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=[INDEX_FILE, *shards],
        )

    shards = index_shards(local_dir)
    present = sorted(f for f in os.listdir(local_dir) if f.endswith(".safetensors"))
    if present == shards:
        yield local_dir
        return

    missing = sorted(set(shards) - set(present))
    if missing:
        raise FileNotFoundError(
            f"{local_dir} lacks the index shards {missing[:3]}. Download the full "
            "checkpoint."
        )
    view_dir = tempfile.mkdtemp(prefix="mistral3-shards-")
    try:
        for name in shards:
            os.symlink(os.path.join(local_dir, name), os.path.join(view_dir, name))
        logger.info(
            "Reading the %d index shards of %s; skipping %s.",
            len(shards),
            local_dir,
            sorted(set(present) - set(shards)),
        )
        yield view_dir
    finally:
        shutil.rmtree(view_dir, ignore_errors=True)
