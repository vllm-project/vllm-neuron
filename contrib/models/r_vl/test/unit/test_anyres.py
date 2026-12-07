# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The anyres layout of R-4B against three independent sources. CPU only.

For image sizes that cover each grid pinpoint, a wide and a tall unpad, and
the 384 x 384 picture of the integration test:

1. ``test_layout_matches_checkpoint_code``: the grid, the crop count and the
   packed token order of ``src/anyres.py`` equal those of
   ``pack_image_features`` in the checkpoint's model code (``modeling_r.py``
   of the pinned revision), and the grid selection equals transformers'
   ``select_best_resolution``.
2. ``test_token_count_matches_processors``: the packed token count equals the
   image token count of the checkpoint's processor and of vLLM's processor
   for the architecture (the count that vLLM's prompt expansion uses).
3. ``test_crop_patches_match_patch_convolution``: the patch rows of
   ``crops_to_patches`` times the flattened patch weight equal the patch
   convolution.
4. ``test_test_picture_prompt``: the test picture of the integration test
   gives 3 crops, 1512 image tokens and a 1529-token prompt.

The tests read the configuration, processor and remote code files of the
pinned revision (no weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/r_vl/test/unit -v
"""

import importlib
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_r_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("r_vl_reference")
_anyres = _local_src.load("anyres")

TILE = 384
SIDE = 27
BLOCK_SIZE = 768

# (height, width) sizes that cover each grid pinpoint, a wide unpad, a tall
# unpad and a square image.
LAYOUT_SIZES = [
    (384, 384),
    (480, 640),
    (640, 480),
    (10, 1000),
    (1000, 10),
    (384, 768),
    (768, 384),
    (300, 1100),
    (1200, 900),
]


@pytest.fixture(scope="module")
def hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(
        _reference.resolve_config_dir(), trust_remote_code=True
    )


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        _reference.resolve_config_dir(), trust_remote_code=True
    )


def _pinpoints(hf_config):
    return [list(p) for p in hf_config.image_grid_pinpoints]


def _checkpoint_packing(hf_config, image_size, first_block):
    """The source rows of the packed tokens from the checkpoint's model code."""
    rmodel_cls = _reference.remote_class("modeling_r.RModel")
    module = importlib.import_module(rmodel_cls.__module__)
    num_crops = module.image_size_to_num_patches(
        image_size=image_size,
        grid_pinpoints=hf_config.image_grid_pinpoints,
        patch_size=hf_config.vision_config.image_size,
    )
    # Each feature value is its flat source row, so the packed output gives
    # the order of the rows.
    rows = (first_block + torch.arange(num_crops, dtype=torch.float64))[
        :, None
    ] * BLOCK_SIZE + torch.arange(SIDE * SIDE, dtype=torch.float64)[None, :]
    newline_row = 10**6
    packed, lens = rmodel_cls.pack_image_features(
        SimpleNamespace(config=hf_config),
        [rows[..., None]],
        torch.tensor([image_size]),
        image_newline=torch.tensor([float(newline_row)], dtype=torch.float64),
        vision_aspect_ratio=hf_config.vision_aspect_ratio,
    )
    return num_crops, packed[0][:, 0].to(torch.int64), int(lens[0]), newline_row


def test_layout_matches_checkpoint_code(hf_config):
    from transformers.image_processing_utils import select_best_resolution

    pinpoints = _pinpoints(hf_config)
    first_block = 3
    for size in LAYOUT_SIZES:
        assert _anyres.select_best_resolution(size, pinpoints) == tuple(
            select_best_resolution(size, pinpoints)
        ), size
        layout = _anyres.compute_anyres_layout(size, pinpoints, TILE, SIDE)
        num_crops, ref_rows, ref_len, newline_row = _checkpoint_packing(
            hf_config, size, first_block
        )
        assert layout.num_crops == num_crops, size
        assert layout.num_tokens == ref_len, size
        ours = _anyres.packed_source_rows(
            layout, first_block, BLOCK_SIZE, SIDE, newline_row
        )
        assert torch.equal(ours, ref_rows), f"Packed order differs for {size}"
        # The packed tokens fit in the encoder blocks of the crops.
        assert layout.num_tokens <= layout.num_crops * BLOCK_SIZE


def test_token_count_matches_processors(hf_config, processor):
    from PIL import Image
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    model_config = ModelConfig(
        model=_reference.resolve_config_dir(),
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
    )
    vllm_info = MULTIMODAL_REGISTRY.create_processor(model_config).info
    pinpoints = _pinpoints(hf_config)
    for h, w in LAYOUT_SIZES:
        layout = _anyres.compute_anyres_layout((h, w), pinpoints, TILE, SIDE)
        image = Image.new("RGB", (w, h), color=(120, 60, 30))
        ids, image_inputs = _reference.image_prompt(processor, "Describe it.", image)
        assert ids.count(_reference.IMAGE_TOKEN_ID) == layout.num_tokens, (h, w)
        assert tuple(image_inputs["image_sizes"][0].tolist()) == (h, w)
        assert image_inputs["pixel_values"].shape[1] >= layout.num_crops
        assert (
            vllm_info.get_num_image_tokens(image_width=w, image_height=h)
            == layout.num_tokens
        ), (h, w)

    # Counts of the image sizes in the docs of this folder.
    assert (
        _anyres.compute_anyres_layout((384, 384), pinpoints, TILE, SIDE).num_tokens
        == 1512
    )
    assert (
        _anyres.compute_anyres_layout((480, 640), pinpoints, TILE, SIDE).num_tokens
        == 2929
    )


def test_crop_patches_match_patch_convolution():
    gen = torch.Generator().manual_seed(0)
    crops = torch.randn(2, 3, TILE, TILE, generator=gen)
    weight = torch.randn(16, 3, 14, 14, generator=gen)
    patches = _anyres.crops_to_patches(crops, 14)
    assert patches.shape == (2, SIDE * SIDE, 588)
    ours = patches @ weight.reshape(16, -1).T
    conv = F.conv2d(crops, weight, stride=14).flatten(2).transpose(1, 2)
    torch.testing.assert_close(ours, conv, atol=1e-3, rtol=1e-4)


def test_test_picture_prompt(processor):
    image = _reference.make_image()
    assert image.size == (384, 384)
    ids, image_inputs = _reference.image_prompt(
        processor, "Describe the shapes in the picture.", image
    )
    assert tuple(image_inputs["pixel_values"].shape[:2]) == (
        1,
        _reference.NUM_IMAGE_CROPS,
    )
    assert ids.count(_reference.IMAGE_TOKEN_ID) == _reference.NUM_IMAGE_TOKENS
    assert len(ids) == 1529
    collapsed = _reference.collapse_image_runs(ids)
    assert collapsed.count(_reference.IMAGE_TOKEN_ID) == 1
    assert len(collapsed) == len(ids) - _reference.NUM_IMAGE_TOKENS + 1
    # The digest keys the golden cache, so it must not change between runs.
    assert _reference.image_digest(image) == _reference.image_digest(
        _reference.make_image()
    )
