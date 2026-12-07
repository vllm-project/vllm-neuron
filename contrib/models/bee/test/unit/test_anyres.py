# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Anyres image layout of the Bee contrib model. CPU only.

The vision graph packs the image rows with a 4-tap gather that the host builds
(``src/anyres.py``). These tests check the plan against two independent
sources, for image sizes that cover the three cases of the layout (no unpad,
unpad of rows or of columns, and the ``anyres_max_6`` bilinear downscale):

1. ``test_gather_matches_reference_pack``: the gather of random tile features
   gives the rows of ``bee_reference.pack_image_features``, which follows the
   ``pack_image_features`` code of the checkpoint (``view``, ``permute``,
   ``unpad_image``, ``F.interpolate`` and the newline column).
2. ``test_image_token_count_matches_vllm``: the row count of each image is the
   placeholder count of vLLM's ``BeeProcessingInfo``, which expands the
   ``<image>`` token in the prompt.
3. ``test_max_tiles_per_image``: the largest pinpoint of the pinned config
   needs 37 tiles.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bee/test/unit -v
"""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_bee_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bee_reference")
anyres = _local_src.load("anyres")

TILE = 384
GRID = 27
MAX_NUM_PATCHES = 6

# (height, width), with the case of the layout that each one covers.
IMAGE_SIZES = [
    (384, 768),  # 1 x 2 grid, no unpad, no downscale
    (480, 640),  # 2 x 2 grid, unpad of rows
    (600, 800),  # 2 x 3 grid, unpad of columns
    (720, 1280),  # 2 x 4 grid, unpad of columns, just under the downscale ratio
    (900, 1200),  # 3 x 4 grid, downscale without unpad
    (1080, 1920),  # 3 x 5 grid, unpad of rows and downscale
    (2304, 384),  # 6 x 1 grid, the tallest pinpoint
]


@pytest.fixture(scope="module")
def pinpoints():
    return _reference.pinned_config()["image_grid_pinpoints"]


@pytest.mark.parametrize("image_size", IMAGE_SIZES)
def test_gather_matches_reference_pack(image_size, pinpoints):
    """The 4-tap gather gives the rows of the reference anyres pack."""
    tiles = anyres.get_num_tiles(image_size, pinpoints, TILE)
    dim = 16
    generator = torch.Generator().manual_seed(sum(image_size))
    features = torch.randn(tiles, GRID * GRID, dim, generator=generator)
    newline = torch.randn(dim, generator=generator)

    expected = _reference.pack_image_features(
        features, image_size, pinpoints, TILE, GRID, MAX_NUM_PATCHES, newline
    )

    grid = anyres.get_packed_grid(image_size, pinpoints, TILE, GRID, MAX_NUM_PATCHES)
    idx, weight = anyres.build_image_gather(grid, 0, GRID)
    num_rows = tiles * GRID * GRID
    idx = anyres.resolve_gather_sentinels(idx, num_rows)
    rows = torch.cat(
        [features.reshape(num_rows, dim), newline[None], torch.zeros(1, dim)]
    )
    packed = sum(
        rows[idx[tap]] * weight[tap][:, None] for tap in range(anyres.NUM_TAPS)
    )

    assert packed.shape == expected.shape
    assert expected.shape[0] == anyres.get_num_image_tokens(
        image_size, pinpoints, TILE, GRID, MAX_NUM_PATCHES
    )
    torch.testing.assert_close(packed, expected, rtol=1e-5, atol=1e-5)


def _vllm_processing_info(pinpoints):
    """Return vLLM's ``BeeProcessingInfo`` with the pinned config and no context."""
    from transformers import SiglipVisionConfig
    from vllm.model_executor.models.bee import BeeProcessingInfo

    config = _reference.pinned_config()
    vision = {
        k: v
        for k, v in config["vision_config"].items()
        if k not in ("auto_map", "model_type", "torch_dtype")
    }
    hf_config = SimpleNamespace(
        vision_config=SiglipVisionConfig(**vision),
        image_grid_pinpoints=pinpoints,
        vision_feature_select_strategy=config["vision_feature_select_strategy"],
        vision_feature_layer=config["vision_feature_layer"],
        vision_aspect_ratio=config["vision_aspect_ratio"],
    )
    info = object.__new__(BeeProcessingInfo)
    info.get_hf_config = lambda: hf_config
    return info


@pytest.mark.parametrize("image_size", IMAGE_SIZES)
def test_image_token_count_matches_vllm(image_size, pinpoints):
    """The packed row count is the placeholder count of vLLM's processor."""
    info = _vllm_processing_info(pinpoints)
    height, width = image_size
    expected = info.get_num_image_tokens(image_width=width, image_height=height)
    assert (
        anyres.get_num_image_tokens(image_size, pinpoints, TILE, GRID, MAX_NUM_PATCHES)
        == expected
    )


def test_max_tiles_per_image(pinpoints):
    """The largest pinpoint (2304 x 2304) needs a 6 x 6 grid and the base tile."""
    assert anyres.max_tiles_per_image(pinpoints, TILE) == 37
    assert anyres.get_num_tiles((2304, 2304), pinpoints, TILE) == 37
