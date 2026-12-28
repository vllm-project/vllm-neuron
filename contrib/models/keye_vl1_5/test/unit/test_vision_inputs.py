# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU-side inputs of the vision encoder and the text M-RoPE. CPU only.

1. ``test_window_order``: ``raster_to_window`` puts the 4 patches of each 2 x 2
   window together, in the row-major order that the projector merges.
2. ``test_position_embedding_matches_interpolate``: the 4-corner blend with
   the FP32 weights of ``keye_position_indices_and_weights`` equals
   ``F.interpolate(mode="bilinear", align_corners=False)`` of a random table,
   for grids smaller than, equal to and larger than the table, in window
   order.
3. ``test_vision_rope_matches_reference``: the window-order RoPE tables equal
   the raster-order tables of the reference, reordered.
4. ``test_mrope_positions_match_reference``: the M-RoPE positions of prompts
   with zero, one and two images equal the reference positions, and the
   decode delta continues after the largest position.
5. ``test_text_rope_sections_match_reference``: the chunked M-RoPE of the text
   rotary module equals the reference's split of the doubled frequencies.
6. ``test_cache_scatter_indices_with_partial_blocks``: the merged rows of two
   images map to their own cache blocks, densely, when a cache block holds
   more rows than an image; the padding rows map to the scratch block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/keye_vl1_5/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_keye_vl1_5_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("keye_vl1_5_reference")
_inputs = _local_src.load("vision_inputs")
_packing = _local_src.load("vision_packing")

MERGE = 2


def test_window_order():
    h, w = 4, 6
    order = _inputs.raster_to_window(torch.arange(h * w), 1, h, w, MERGE)
    # Window (0, 0), then window (0, 1): rows 0 and 1, columns 0-1 then 2-3.
    assert order[:8].tolist() == [0, 1, 6, 7, 2, 3, 8, 9]
    assert sorted(order.tolist()) == list(range(h * w))
    with pytest.raises(ValueError, match="not divisible"):
        _inputs.raster_to_window(torch.arange(15), 1, 3, 5, MERGE)


@pytest.mark.parametrize("grid", [(1, 32, 32), (1, 20, 36), (1, 8, 6), (1, 2, 4)])
def test_position_embedding_matches_interpolate(grid):
    side, dim = 27, 8
    gen = torch.Generator().manual_seed(0)
    table = torch.randn(side * side, dim, generator=gen)
    idx, weight = _inputs.keye_position_indices_and_weights(
        torch.tensor([grid]), side, MERGE
    )
    assert idx.dtype == torch.int32 and weight.dtype == torch.float32
    ours = (weight[:, :, None] * table[idx.long()]).sum(0)

    t, h, w = grid
    pos = table.reshape(1, side, side, dim).permute(0, 3, 1, 2)
    pos = F.interpolate(pos, size=(h, w), mode="bilinear", align_corners=False)
    expected = pos.permute(0, 2, 3, 1).reshape(h * w, dim).repeat(t, 1)
    expected = _inputs.raster_to_window(expected, t, h, w, MERGE)
    # FP32 weights: only the summation order differs from F.interpolate.
    torch.testing.assert_close(ours, expected, atol=1e-5, rtol=1e-5)


def test_vision_rope_matches_reference():
    grids = [(1, 32, 32), (1, 20, 36), (1, 6, 4)]
    head_dim = 72
    cos, sin = _inputs.compute_rotary_pos_emb(
        torch.tensor(grids), head_dim, MERGE, theta=10000.0
    )
    exp_cos, exp_sin = [], []
    for t, h, w in grids:
        c, s = _reference.vision_rope_cos_sin(h, w, head_dim, 10000.0)
        exp_cos.append(_inputs.raster_to_window(c.repeat(t, 1), t, h, w, MERGE))
        exp_sin.append(_inputs.raster_to_window(s.repeat(t, 1), t, h, w, MERGE))
    assert cos.dtype == torch.float32
    torch.testing.assert_close(cos, torch.cat(exp_cos), atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, torch.cat(exp_sin), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "length, images",
    [
        (9, []),
        (5 + 256 + 7, [(5, (1, 32, 32))]),
        (3 + 24 + 4 + 9 + 2, [(3, (1, 8, 12)), (3 + 24 + 4, (1, 6, 6))]),
        (24 + 3, [(0, (1, 8, 12))]),
    ],
)
def test_mrope_positions_match_reference(length, images):
    items = [(offset, t, h // MERGE, w // MERGE) for offset, (t, h, w) in images]
    positions, delta = _inputs.compute_mrope_positions([0] * length, items)
    expected = _reference.rope_index(length, images, MERGE)
    assert positions.dtype == torch.int64
    assert torch.equal(positions, expected)
    assert delta == int(expected.max()) + 1 - length
    if not images:
        assert torch.equal(positions, torch.arange(length).expand(3, -1))


def test_mrope_positions_reject_overlapping_images():
    with pytest.raises(ValueError, match="inside the previous image"):
        _inputs.compute_mrope_positions([0] * 20, [(2, 1, 2, 2), (4, 1, 2, 2)])


def test_text_rope_sections_match_reference():
    model = _local_src.load("model")
    config = _local_src.load("config").KeyeVL1_5Config.from_configs(
        _reference.tiny_config_json()
    )
    rotary = model.KeyeTextRotaryEmbedding(config.text_config)
    gen = torch.Generator().manual_seed(1)
    positions = torch.randint(0, 4000, (3, 50), generator=gen)
    cos, sin = rotary(positions, dtype=torch.float32)
    ours_cos = torch.cat([cos, cos], dim=-1)
    ours_sin = torch.cat([sin, sin], dim=-1)

    # The reference's RoPE reads only these three attributes, so the test
    # builds it without checkpoint weights.
    text = object.__new__(_reference.TextReference)
    text.dtype = torch.float32
    text.mrope_section = config.text_config.mrope_section
    text.inv_freq = 1.0 / (
        config.text_config.rope_theta
        ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128)
    )
    exp_cos, exp_sin = text._cos_sin(positions)
    torch.testing.assert_close(ours_cos, exp_cos, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours_sin, exp_sin, atol=1e-5, rtol=1e-5)

    # Text positions (equal axes) give the 1D RoPE.
    flat = torch.arange(50)
    cos_1d, _ = rotary(flat, dtype=torch.float32)
    cos_3d, _ = rotary(flat.expand(3, -1), dtype=torch.float32)
    torch.testing.assert_close(cos_1d, cos_3d, atol=0, rtol=0)
    freqs = flat.float()[:, None] * text.inv_freq[None, :]
    torch.testing.assert_close(cos_1d, freqs.cos(), atol=1e-6, rtol=0)


def test_cache_scatter_indices_with_partial_blocks():
    # Two images of 96 and 36 patches (24 and 9 merged rows) in two attention
    # blocks of 128 patches, and cache blocks of 128 rows.
    tokens = [96, 36]
    bucket, assignment = _packing.pack_vision_run(tokens, [128], [256])
    assert (bucket, assignment.num_blocks) == (256, 2)
    cache_block_size, scratch = 128, 9
    blocks = [[3], [5]]
    idx = _packing.compute_cache_scatter_indices(
        tokens, assignment, blocks, MERGE, cache_block_size, scratch
    )
    assert idx.shape == (2 * 128 // 4,)
    rows = idx.tolist()
    written = sorted(r for r in rows if r // cache_block_size != scratch)
    expected = [3 * 128 + k for k in range(24)] + [5 * 128 + k for k in range(9)]
    assert written == expected
    assert sum(1 for r in rows if r // cache_block_size == scratch) == 64 - 33

    # Cache blocks of 8 rows: image 0 takes 3 full blocks, image 1 one full
    # block and one block with 1 row.
    dense = [min(8, n - j * 8) for n in (24, 9) for j in range(-(-n // 8))]
    assert dense == [8, 8, 8, 8, 1]
    idx = _packing.compute_cache_scatter_indices(
        tokens, assignment, [[0, 1, 2], [4, 6]], MERGE, 8, scratch
    )
    written = sorted(r for r in idx.tolist() if r // 8 != scratch)
    assert written == list(range(24)) + list(range(32, 40)) + [48]


def test_packing_rejects_an_image_larger_than_every_block():
    with pytest.raises(ValueError, match="more than the largest encoder"):
        _packing.pack_vision_run([1600], [1024], [1024])
    runs = _packing.split_items_for_bucket([[1024], [1024], [1024]], [1024], [2048])
    assert runs == [[0, 1], [2]]
