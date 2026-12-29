# SPDX-License-Identifier: Apache-2.0
"""Build the SNAC decoder from a checkpoint folder."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import SnacConfig
from .model import SnacDecoder


def load_snac_decoder(folder: str | Path) -> SnacDecoder:
    """Load ``config.json`` and ``pytorch_model.bin`` of a SNAC checkpoint.

    The weights file is a pickle, so it is read with ``weights_only=True``.

    Example:
        >>> from huggingface_hub import snapshot_download  # doctest: +SKIP
        >>> load_snac_decoder(snapshot_download("hubertsiuzdak/snac_24khz"))  # doctest: +SKIP
    """
    folder = Path(folder)
    config = SnacConfig.from_dict(json.loads((folder / "config.json").read_text()))
    state = torch.load(
        folder / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    return SnacDecoder.from_checkpoint(config, state)
