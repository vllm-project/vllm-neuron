# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Host preprocessing of the PaddleOCR-VL contrib model against HF. CPU only.

These tests check the functions of ``src/vision_preprocessing.py`` and the
text M-RoPE of ``src/model.py`` against the transformers classes and
``F.interpolate``:

1. The merge-order permutation groups each 2 x 2 window in adjacent rows.
2. The half-pixel position-grid weights give ``F.interpolate`` with
   ``align_corners=False`` (and differ from ``align_corners=True``).
3. The vision 2D RoPE equals the transformers vision rotary embedding, in
   merge order.
4. The attention bounds of one image per block.
5. The 3D M-RoPE positions of an OCR prompt equal the transformers
   ``get_rope_index``, and the chunked M-RoPE cos and sin equal the
   transformers text rotary embedding, also at a decode position.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/paddleocr_vl/test/unit -v
"""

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
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("paddleocr_vl_reference")
_pre = _local_src.load("vision_preprocessing")


def test_merge_order_permutation():
    """Each group of 4 rows is one 2 x 2 window, windows in raster order."""
    perm = _pre.compute_merge_order_permutation(torch.tensor([[1, 2, 4], [1, 2, 2]]), 2)
    assert perm.tolist() == [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 10, 11]


@pytest.mark.parametrize("grid_hw", [(32, 32), (20, 36)], ids=["32x32", "20x36"])
def test_position_grid_matches_half_pixel_interpolate(grid_hw):
    """The 4-corner weights give ``F.interpolate(align_corners=False)``."""
    torch.manual_seed(42)
    h, w = grid_hw
    n, dim = 27, 64
    table = torch.randn(n * n, dim, dtype=torch.float64)
    grid = torch.tensor([[1, h, w]])
    perm = _pre.compute_merge_order_permutation(grid, 2)

    def resized(align_corners):
        out = F.interpolate(
            table.view(n, n, dim).permute(2, 0, 1)[None],
            size=(h, w),
            mode="bilinear",
            align_corners=align_corners,
        )[0]
        return out.permute(1, 2, 0).reshape(h * w, dim).index_select(0, perm)

    idx, weight = _pre.compute_half_pixel_indices_and_weights(grid, n, 2)
    assert idx.dtype == torch.int32 and weight.dtype == torch.float32
    actual = (table[idx.long()] * weight.double()[..., None]).sum(0)
    torch.testing.assert_close(actual, resized(False), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(actual, resized(True), atol=1e-3)


def test_vision_rope_matches_hf():
    """The 2D RoPE equals the transformers vision rotary embedding (merge order)."""
    from transformers import AutoConfig
    from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
        PaddleOCRVisionRotaryEmbedding,
    )
    from transformers.vision_utils import get_vision_position_ids

    config_dir = str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)
    vision_config = AutoConfig.from_pretrained(config_dir).vision_config
    grid = torch.tensor([[1, 32, 32], [1, 20, 36]])
    hf_rope = PaddleOCRVisionRotaryEmbedding(vision_config)
    # transformers runs the encoder in raster order (merge size 1).
    hf_cos, hf_sin = hf_rope(torch.zeros(1), get_vision_position_ids(grid, 1))
    perm = _pre.compute_merge_order_permutation(grid, 2)

    head_dim = vision_config.hidden_size // vision_config.num_attention_heads
    cos, sin = _pre.compute_rotary_pos_emb(
        grid, head_dim, 2, theta=vision_config.rope_parameters["rope_theta"]
    )
    assert cos.shape == (grid.prod(dim=1).sum().item(), head_dim)
    torch.testing.assert_close(cos, hf_cos.index_select(0, perm), atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, hf_sin.index_select(0, perm), atol=1e-6, rtol=0)


def test_block_bounds_one_image_per_block():
    bound_min, bound_max = _pre.compute_block_bounds([3, 0, 4], 4)
    assert bound_min.shape == (3, 4, 1) and bound_min.dtype == torch.int32
    assert not bound_min.any()
    assert bound_max[:, :, 0].tolist() == [[3, 3, 3, 0], [0, 0, 0, 0], [4, 4, 4, 4]]
    with pytest.raises(ValueError, match="more than the block size"):
        _pre.compute_block_bounds([5], 4)


def test_text_mrope_matches_hf(tiny_checkpoint):
    """The M-RoPE positions and the chunked cos and sin equal transformers."""
    from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
        PaddleOCRRotaryEmbedding,
        PaddleOCRVLModel,
    )

    model_mod = _local_src.load("model")
    config_cls = _local_src.load().PaddleOCRVLConfig

    processor = _reference.load_processor(tiny_checkpoint)
    # A 448 x 308 image: 32 x 22 patches, 16 x 11 image tokens.
    image = _reference.make_ocr_image().resize((448, 308))
    inputs = _reference.chat_inputs(processor, _reference.OCR_INSTRUCTION, image)
    ids = inputs["input_ids"]
    grid = inputs["image_grid_thw"]
    assert grid.tolist() == [[1, 22, 32]]

    hf_config = _reference.hf_config(tiny_checkpoint)
    with torch.device("meta"):
        hf_model = PaddleOCRVLModel(hf_config)
    hf_pos, hf_delta = hf_model.get_rope_index(
        ids, inputs["mm_token_type_ids"], image_grid_thw=grid
    )

    tokens = ids[0].tolist()
    feature = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(offset=tokens.index(_reference.IMAGE_TOKEN_ID)),
        data={"image_grid_thw": SimpleNamespace(data=grid[0])},
    )
    pos, delta = _pre.compute_mrope_positions(tokens, [feature], 2)
    torch.testing.assert_close(pos, hf_pos[:, 0].to(torch.int64), atol=0, rtol=0)
    assert delta == int(hf_delta.item())

    # The cos and sin of the prompt positions and of the first decode position.
    cfg = config_cls.from_configs(_reference.read_config_json())
    rope = model_mod.PaddleOCRVLTextRotaryEmbedding(cfg.text_config)
    all_pos = torch.cat([pos, pos[:, -1:] + 1], dim=1)
    cos, sin = rope(all_pos, dtype=torch.float32)
    hf_rope = PaddleOCRRotaryEmbedding(hf_config.text_config)
    hf_cos, hf_sin = hf_rope(torch.zeros(1), all_pos[:, None, :])
    half = cos.shape[-1]
    torch.testing.assert_close(cos, hf_cos[0, :, :half], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin, hf_sin[0, :, :half], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(hf_cos[0, :, half:], hf_cos[0, :, :half])

    # A video input is rejected.
    video = SimpleNamespace(modality="video", mm_position=SimpleNamespace(offset=0))
    with pytest.raises(ValueError, match="image inputs only"):
        _pre.compute_mrope_positions(tokens, [video], 2)
