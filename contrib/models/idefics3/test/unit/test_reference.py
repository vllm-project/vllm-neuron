# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The patch positions of the HuggingFace reference. CPU only.

``idefics3_reference.load_hf_model`` computes the patch position coordinates
of the vision embeddings in FP32 in both reference passes. These tests check
the two facts that the reference relies on:

1. With FP32 coordinates, the position ids equal those of the transformers
   embeddings in FP32, for a full tile and for a tile with padding, so the
   FP32 reference is unchanged.
2. The transformers BF16 path rounds the coordinates and gives other ids for
   a full tile, which the BF16 reference therefore does not use.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/idefics3/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_idefics3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("idefics3_reference")

SIDE = 26  # patches along one side of a 364 x 364 tile


def _hf_embeddings(dtype):
    from transformers import Idefics3VisionConfig
    from transformers.models.idefics3.modeling_idefics3 import (
        Idefics3VisionEmbeddings,
    )

    torch.manual_seed(0)
    config = Idefics3VisionConfig(**_reference.TINY_VISION_CONFIG)
    return Idefics3VisionEmbeddings(config).to(dtype).eval()


def _masks():
    full = torch.ones(1, SIDE, SIDE, dtype=torch.bool)
    padded = torch.zeros(1, SIDE, SIDE, dtype=torch.bool)
    padded[:, :20, :13] = True
    return {"full": full, "padded": padded}


@pytest.mark.parametrize("mask_name", ["full", "padded"])
def test_fp32_positions_equal_transformers_fp32(mask_name):
    """FP32 coordinates give the transformers FP32 embeddings exactly."""
    mask = _masks()[mask_name]
    emb = _hf_embeddings(torch.float32)
    pixels = torch.randn(1, 3, 364, 364)
    with torch.no_grad():
        expected = emb(pixels, mask)
        _reference.use_fp32_patch_positions(emb)
        got = emb(pixels, mask)
    assert torch.equal(got, expected)
    if mask_name == "full":
        ids = _reference.fp32_patch_position_ids(mask, SIDE)
        assert torch.equal(ids[0], torch.arange(SIDE * SIDE))


def test_bf16_coordinates_round_into_other_buckets():
    """The BF16 cast of transformers moves 10 of 26 coordinates of each axis."""
    boundaries = torch.arange(1 / SIDE, 1.0, 1 / SIDE)
    coords = torch.clamp(torch.arange(SIDE, dtype=torch.float32) / SIDE, max=1 - 1e-6)
    fp32 = torch.bucketize(coords, boundaries, right=True)
    bf16 = torch.bucketize(coords.to(torch.bfloat16), boundaries, right=True)
    assert torch.equal(fp32, torch.arange(SIDE))
    assert int((bf16 != fp32).sum()) == 10

    # The transformers BF16 embeddings then add other position rows than the
    # FP32 ones for a full tile.
    emb = _hf_embeddings(torch.bfloat16)
    pixels = torch.zeros(1, 3, 364, 364, dtype=torch.bfloat16)
    mask = _masks()["full"]
    with torch.no_grad():
        hf = emb(pixels, mask)[0]
        identity = (
            emb.patch_embedding(pixels).flatten(2).transpose(1, 2)[0]
            + emb.position_embedding.weight
        )
    differs = (hf != identity).any(dim=-1)
    assert int(differs.sum()) == SIDE * SIDE - (SIDE - 10) ** 2


def test_test_image_is_deterministic():
    """The image is drawn in code at 728 x 728, and its digest is stable."""
    first = _reference.make_image()
    second = _reference.make_image()
    assert first.size == (_reference.LONGEST_EDGE, _reference.LONGEST_EDGE)
    assert _reference.image_digest(first) == _reference.image_digest(second)
