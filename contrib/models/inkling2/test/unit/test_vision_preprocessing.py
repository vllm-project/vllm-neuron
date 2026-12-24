# SPDX-License-Identifier: Apache-2.0
"""``vision_preprocessing`` against Hugging Face's ``Inkling2ImageProcessor`` / ``Inkling2Processor`` (transformers
5.27+, the test imports ``transformers.models.inkling2``; the vendored module does not)."""

import io

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
PIL = pytest.importorskip("PIL.Image")
try:
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.processing_inkling2 import Inkling2Processor
except ImportError:  # pragma: no cover
    pytest.skip("transformers without inkling2", allow_module_level=True)

from inkling2_neuron import vision_preprocessing as VP  # noqa: E402

SIZES = [(39, 41), (40, 40), (130, 95), (400, 120)]  # (width, height) as PIL takes them


def rgb(w, h, seed):
    return PIL.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def rgba_png(w=53, h=37, seed=7):
    a = np.random.default_rng(seed).integers(0, 256, (h, w, 4), dtype=np.uint8)
    a[:5, :, 3] = 0  # fully transparent strip
    a[5:9, :, 3] = 255
    buf = io.BytesIO()
    PIL.fromarray(a, "RGBA").save(buf, format="PNG")
    buf.seek(0)
    return PIL.open(buf)


@pytest.fixture(scope="module")
def hf():
    return Inkling2ImageProcessor()


def check(hf, img):
    ref = hf(images=[img], return_tensors="pt")
    px, grid = VP.preprocess_image(img)
    assert px.dtype == torch.float32
    assert tuple(px.shape) == tuple(ref["pixel_values"].shape)
    assert ref["image_grid_thw"].tolist() == [[1, *grid]]
    torch.testing.assert_close(px, ref["pixel_values"].float(), atol=1e-6, rtol=0)
    return px, grid


@pytest.mark.parametrize("w,h", SIZES)
def test_rgb_vs_hf(hf, w, h):
    px, grid = check(hf, rgb(w, h, w * h))
    assert grid == (-(-h // 40), -(-w // 40))
    assert VP.num_image_tokens(h, w) == px.shape[0] == grid[0] * grid[1]


def test_numpy_input_vs_hf(hf):
    arr = np.random.default_rng(3).integers(0, 256, (95, 130, 3), dtype=np.uint8)
    ref = hf(images=[PIL.fromarray(arr)], return_tensors="pt")["pixel_values"]
    torch.testing.assert_close(VP.preprocess_image(arr)[0], ref.float(), atol=1e-6, rtol=0)


def test_rgba_png_vs_hf(hf):
    img = rgba_png()
    assert img.mode == "RGBA" and img.has_transparency_data
    px, _ = check(hf, img)
    # transparent pixels show the checkerboard: (204 - 127.5) / 127.5 at (0, 0)
    assert abs(px[0, 0, 0, 0].item() - (204 - 127.5) / 127.5) < 1e-6


def test_padding_value(hf):
    px, grid = check(hf, rgb(41, 39, 0))
    assert grid == (1, 2)
    assert torch.all(px[1, :, 1:] == (-1 - 127.5) / 127.5)  # columns 41..79 are padding


def test_batch_matches_hf(hf):
    imgs = [rgb(w, h, i) for i, (w, h) in enumerate(SIZES)]
    ref = hf(images=imgs, return_tensors="pt")
    px, grids = VP.preprocess_images(imgs)
    torch.testing.assert_close(px, ref["pixel_values"].float(), atol=1e-6, rtol=0)
    assert [[1, r, c] for r, c in grids] == ref["image_grid_thw"].tolist()


def test_expand_image_tokens_matches_hf_processor(hf):
    imgs = [rgb(130, 95, 1), rgb(400, 120, 2)]
    grid_thw = hf(images=imgs, return_tensors="pt")["image_grid_thw"]
    pad, marker = VP.IMAGE_TOKEN_ID, VP.IMAGE_MARKER_ID
    ids = [1, 2, marker, pad, 3, marker, pad, 4, 5]
    out = VP.expand_image_tokens(ids, [(int(r), int(c)) for _, r, c in grid_thw])
    # HF: replace_image_token gives image_token * prod(grid_thw) for image i
    n = [int(Inkling2Processor.replace_image_token(type("P", (), {"image_token": "x"})(), {"image_grid_thw": grid_thw}, i)
             .count("x")) for i in range(2)]
    assert n == [3 * 4, 3 * 10]
    assert out == [1, 2, marker] + [pad] * n[0] + [3, marker] + [pad] * n[1] + [4, 5]
    assert out.count(marker) == 2
    with pytest.raises(ValueError):
        VP.expand_image_tokens(ids, [(1, 1)])
