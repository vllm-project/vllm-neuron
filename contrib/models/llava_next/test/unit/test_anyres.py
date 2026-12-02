# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The anyres image layout of ``src/anyres.py`` against transformers. CPU only.

These tests check:

1. ``plan_image_layout`` gives the crop grid, the crop count and the image
   token count of transformers (``get_anyres_image_grid_shape``,
   ``image_size_to_num_patches``) and of the HF processor of the pinned
   checkpoint, for images of many sizes.
2. The token order of the layout, applied to random crop features, is the
   ``pack_image_features`` output of transformers (base crop, unpad,
   ``image_newline`` at the end of each row).
3. ``compute_write_indices`` scatters the encoder rows to the cache rows of the
   layout and sends the unused rows to the scratch row.
4. The crop bucket, call grouping and pixel-value split helpers.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next/test/unit -v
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
    name = "contrib_llava_next_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_reference")
anyres = _local_src.load("anyres")

PINPOINTS = _reference.PINNED_CONFIG["image_grid_pinpoints"]
CROP = 336
SIDE = 24
PATCHES = SIDE * SIDE

# (height, width): the two test images, squares, wide and tall images, small
# and large images, and the pinpoints themselves.
IMAGE_SIZES = [
    (480, 640),
    (320, 600),
    (336, 336),
    (512, 512),
    (300, 1000),
    (1000, 300),
    (50, 80),
    (2000, 1500),
    (777, 333),
    *[tuple(p) for p in PINPOINTS],
]


@pytest.mark.parametrize("size", IMAGE_SIZES)
def test_layout_matches_transformers_grid(size):
    """The crop grid and crop count are those of transformers."""
    from transformers.models.llava_next.modeling_llava_next import (
        get_anyres_image_grid_shape,
        image_size_to_num_patches,
    )

    layout = anyres.plan_image_layout(size, PINPOINTS, CROP, SIDE)
    assert anyres.anyres_grid_shape(size, PINPOINTS, CROP) == tuple(
        get_anyres_image_grid_shape(size, PINPOINTS, CROP)
    )
    assert layout.num_crops == image_size_to_num_patches(size, PINPOINTS, CROP)
    assert layout.num_crops <= anyres.max_crops_per_image(PINPOINTS, CROP)
    assert layout.num_tokens <= anyres.max_image_tokens(PINPOINTS, CROP, SIDE)


def test_token_counts_match_hf_processor():
    """The image token count of each size is that of the HF processor."""
    from PIL import Image

    processor = _reference.load_processor(_reference.resolve_processor_dir())
    for height, width in IMAGE_SIZES:
        image = Image.new("RGB", (width, height), (120, 80, 40))
        out = processor(text=["<image>"], images=[image], return_tensors="pt")
        hf_tokens = out["input_ids"][0].tolist().count(_reference.IMAGE_TOKEN_ID)
        assert tuple(out["image_sizes"][0].tolist()) == (height, width)
        assert anyres.num_image_tokens((height, width), PINPOINTS, CROP, SIDE) == (
            hf_tokens
        ), (height, width)
        assert (
            out["pixel_values"].shape[1]
            >= anyres.plan_image_layout(
                (height, width), PINPOINTS, CROP, SIDE
            ).num_crops
        )
    # The integration test image (640 x 480) and the CPU test image (600 x 320).
    assert anyres.num_image_tokens((480, 640), PINPOINTS) == 2340
    assert anyres.num_image_tokens((320, 600), PINPOINTS) == 1704
    assert anyres.max_image_tokens(PINPOINTS) == 2928


def _pack_hf(features: torch.Tensor, size, newline: torch.Tensor) -> torch.Tensor:
    from transformers import LlavaNextConfig
    from transformers.models.llava_next.modeling_llava_next import LlavaNextModel

    config = LlavaNextConfig(
        vision_config={"image_size": CROP, "patch_size": 14},
        image_grid_pinpoints=PINPOINTS,
    )
    packed, _ = LlavaNextModel.pack_image_features(
        SimpleNamespace(config=config),
        [features],
        image_sizes=torch.tensor([list(size)]),
        vision_feature_select_strategy="default",
        image_newline=newline,
    )
    # transformers returns one tensor per image.
    if isinstance(packed, (list, tuple)):
        (packed,) = packed
    return packed


@pytest.mark.parametrize("size", IMAGE_SIZES)
def test_layout_order_matches_pack_image_features(size):
    """The layout's token order gives the transformers anyres merge."""
    layout = anyres.plan_image_layout(size, PINPOINTS, CROP, SIDE)
    generator = torch.Generator().manual_seed(0)
    dim = 8
    features = torch.randn(layout.num_crops, PATCHES, dim, generator=generator)
    newline = torch.randn(dim, generator=generator)

    expected = _pack_hf(features, size, newline)
    flat = features.reshape(-1, dim)
    ours = torch.stack(
        [flat[src] if src >= 0 else newline for src in layout.sources], dim=0
    )
    assert ours.shape == expected.shape
    assert torch.equal(ours, expected)


def test_write_indices_scatter_layout_to_cache_rows():
    """Each feature and newline lands on its cache row; the rest on scratch."""
    sizes = [(480, 640), (320, 600)]
    layouts = [anyres.plan_image_layout(s, PINPOINTS, CROP, SIDE) for s in sizes]
    num_crops = 16
    generator = torch.Generator().manual_seed(1)
    dim = 4
    features = torch.randn(num_crops, PATCHES, dim, generator=generator)
    newline = torch.randn(dim, generator=generator)

    total = sum(layout.num_tokens for layout in layouts)
    # Shuffled cache rows, so the test does not depend on contiguous rows.
    perm = torch.randperm(total, generator=generator).tolist()
    rows, start = [], 0
    for layout in layouts:
        rows.append(perm[start : start + layout.num_tokens])
        start += layout.num_tokens
    scratch = total

    write, newline_rows = anyres.compute_write_indices(
        layouts, rows, num_crops, PATCHES, SIDE, scratch
    )
    assert write.shape == (num_crops * PATCHES,)
    assert newline_rows.shape == (num_crops * SIDE,)
    cache = torch.zeros(total + 1, dim)
    cache[newline_rows] = newline
    cache[write] = features.reshape(-1, dim)

    crop = 0
    for layout, size, image_rows in zip(layouts, sizes, rows):
        expected = _pack_hf(features[crop : crop + layout.num_crops], size, newline)
        assert torch.equal(cache[image_rows], expected)
        crop += layout.num_crops
    # The crops after the images and the dropped unpad features write scratch.
    used = sum(layout.num_crops for layout in layouts)
    assert bool((write[used * PATCHES :] == scratch).all())

    with pytest.raises(ValueError, match="bucket holds"):
        anyres.compute_write_indices(layouts, rows, 7, PATCHES, SIDE, scratch)
    with pytest.raises(ValueError, match="cache rows"):
        anyres.compute_write_indices(
            layouts, [rows[0][:-1], rows[1]], num_crops, PATCHES, SIDE, scratch
        )


def test_bucket_and_call_helpers():
    """The crop count of a bucket, the call grouping and the bucket choice."""
    # 10240 tokens at block 640 give 16 blocks; DP rounds them up.
    assert anyres.crops_for_bucket(10240, 640, 16) == 16
    assert anyres.crops_for_bucket(10240, 640, 1) == 16
    assert anyres.crops_for_bucket(3200, 640, 1) == 5
    assert anyres.crops_for_bucket(3200, 640, 2) == 6
    assert anyres.group_images_into_calls([5, 5, 3, 1], 8) == [[0], [1, 2], [3]]
    assert anyres.group_images_into_calls([5, 3], 16) == [[0, 1]]
    with pytest.raises(ValueError, match="largest encoder bucket"):
        anyres.group_images_into_calls([5], 4)
    assert anyres.pick_bucket_crops(6, [4, 8, 16]) == 8
    assert anyres.pick_bucket_crops(16, [16]) == 16
    with pytest.raises(ValueError, match="do not fit"):
        anyres.pick_bucket_crops(17, [16])


def test_split_pixel_values():
    """A 5D tensor, a 4D tensor of one image, and a list split per image."""
    split = anyres.split_pixel_values
    assert [p.shape[0] for p in split(torch.zeros(2, 5, 3, 4, 4), 2)] == [5, 5]
    assert [p.shape[0] for p in split(torch.zeros(3, 3, 4, 4), 1)] == [3]
    parts = split([torch.zeros(5, 3, 4, 4), torch.zeros(3, 3, 4, 4)], 2)
    assert [p.shape[0] for p in parts] == [5, 3]
    with pytest.raises(ValueError, match="image_sizes"):
        split([torch.zeros(5, 3, 4, 4)], 2)
    with pytest.raises(ValueError, match="5D"):
        split(torch.zeros(3, 3, 4, 4), 2)
