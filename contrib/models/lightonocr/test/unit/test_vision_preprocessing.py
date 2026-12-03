# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Vision preprocessing and projector of the LightOnOCR contrib model. CPU only.

The vision encoder runs one image in one attention block, with the patches in
merge-window order (``src/vision_preprocessing.py``). These tests check the
host-side pieces against HF on the test page (1176 x 1540 pixels, 84 x 110
patches), the size of the integration test:

1. The merge-window order holds every patch once, and each group of four
   rows is one 2 x 2 window.
2. The flat patches times the loaded patch weight give the HF ``Conv2d``
   patch embedding.
3. The 2D rope tables match the HF Pixtral rotary embedding.
4. The projector (RMSNorm, 2 x 2 merge, two-layer GELU MLP) matches the HF
   LightOnOCR projector.
5. The block inputs bound attention to the real patches, and an image with an
   odd patch grid or with more patches than the block is rejected.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/lightonocr/test/unit -v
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
    name = "contrib_lightonocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("lightonocr_reference")

PATCH = 14
H_PATCHES = _reference.PAGE_HEIGHT // PATCH  # 110
W_PATCHES = _reference.PAGE_WIDTH // PATCH  # 84


def _pre():
    return _local_src.load("vision_preprocessing")


@pytest.fixture(scope="module")
def hf_config():
    """The HF LightOnOCR config of the pinned checkpoint."""
    return _reference.hf_config(_reference.read_config_json())


@pytest.fixture(scope="module")
def page_pixels():
    """The HF pixel values of the test page, ``[1, 3, 1540, 1176]``."""
    processor = _reference.load_processor(_reference.resolve_processor_dir())
    pixel_values, sizes = _reference.preprocess_image(
        processor, _reference.make_page_image()
    )
    assert sizes.tolist() == [[_reference.PAGE_HEIGHT, _reference.PAGE_WIDTH]]
    return pixel_values


def test_merge_window_order_covers_every_patch():
    """Every patch appears once, and each four rows form one 2 x 2 window."""
    order, num_merged = _pre().merge_window_patch_order(5, 7, 2)
    assert num_merged == 2 * 3
    flat = (order[:, 0] * 7 + order[:, 1]).tolist()
    assert sorted(flat) == list(range(35))
    windows = order[: 4 * num_merged].view(num_merged, 4, 2)
    # (row, column) of the top-left patch, then (0, 1), (1, 0), (1, 1) offsets.
    offsets = windows - windows[:, :1]
    assert offsets[0].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert torch.equal(offsets, offsets[:1].expand_as(offsets))
    assert torch.all(windows[:, 0] % 2 == 0)


def test_patchify_matches_hf_conv(page_pixels, hf_config):
    """Flat patches times the loaded patch weight give the HF Conv2d output."""
    pre = _pre()
    torch.manual_seed(42)
    hidden = hf_config.vision_config.hidden_size
    conv = torch.nn.Conv2d(3, hidden, kernel_size=PATCH, stride=PATCH, bias=False)
    with torch.no_grad():
        ref = conv(page_pixels).flatten(2)[0].T  # [N, hidden], row-major patches
    order, num_merged = pre.merge_window_patch_order(H_PATCHES, W_PATCHES, 2)
    assert order.shape[0] == H_PATCHES * W_PATCHES == 9240
    assert num_merged == 2310
    patches = pre.patchify_image(page_pixels[0], PATCH, order)
    # The loader stores the conv weight as reshape(hidden, -1).T.
    ours = patches @ conv.weight.detach().reshape(hidden, -1).T
    flat = order[:, 0] * W_PATCHES + order[:, 1]
    torch.testing.assert_close(ours, ref[flat], atol=1e-4, rtol=1e-4)


def test_vision_rope_matches_hf(hf_config):
    """The 2D rope tables match the HF Pixtral rotary embedding."""
    from transformers.models.pixtral import modeling_pixtral

    vcfg = hf_config.vision_config
    order, _ = _pre().merge_window_patch_order(H_PATCHES, W_PATCHES, 2)
    head_dim = vcfg.hidden_size // vcfg.num_attention_heads
    theta = getattr(vcfg, "rope_theta", None) or vcfg.rope_parameters["rope_theta"]
    cos, sin = _pre().pixtral_rope_cos_sin(order, head_dim, theta)
    x = torch.zeros(1, order.shape[0], vcfg.hidden_size)
    if hasattr(modeling_pixtral, "PixtralVisionRotaryEmbedding"):
        # position_ids are [N, 2] (row, column).
        rope = modeling_pixtral.PixtralVisionRotaryEmbedding(vcfg)
        ref_cos, ref_sin = rope(x, order)
    else:
        # position_ids are flat indices row * max_width + column.
        rope = modeling_pixtral.PixtralRotaryEmbedding(vcfg)
        max_width = vcfg.image_size // vcfg.patch_size
        ref_cos, ref_sin = rope(x, order[:, 0] * max_width + order[:, 1])
    torch.testing.assert_close(cos, ref_cos.reshape(cos.shape).float())
    torch.testing.assert_close(sin, ref_sin.reshape(sin.shape).float())


def test_projector_matches_hf(hf_config):
    """The projector of src/vision_encoder.py matches the HF projector."""
    from transformers.models.lighton_ocr.modeling_lighton_ocr import (
        LightOnOcrMultiModalProjector,
    )

    torch.manual_seed(42)
    ref = LightOnOcrMultiModalProjector(hf_config).float().eval()
    with torch.no_grad():
        for prm in ref.parameters():
            prm.normal_(0, 0.02)
        ref.norm.weight.add_(1.0)

    LightOnOCRConfig = _local_src.load("config").LightOnOCRConfig
    vc = LightOnOCRConfig.from_configs(_reference.read_config_json()).vision_config
    vc.torch_dtype = torch.float32
    ours = _local_src.load("vision_encoder").LightOnOCRProjector(vc).eval()
    with torch.no_grad():
        ours.norm.weight.copy_(ref.norm.weight)
        ours.merging_weight.copy_(ref.patch_merger.merging_layer.weight.T)
        ours.linear_1_weight.copy_(ref.linear_1.weight.T)
        ours.linear_2_weight.copy_(ref.linear_2.weight.T)

    feats = torch.randn(H_PATCHES * W_PATCHES, vc.hidden_size)  # row-major patches
    order, num_merged = _pre().merge_window_patch_order(H_PATCHES, W_PATCHES, 2)
    window_feats = feats[order[:, 0] * W_PATCHES + order[:, 1]]
    with torch.no_grad():
        expected = ref(feats, [(_reference.PAGE_HEIGHT, _reference.PAGE_WIDTH)])
        actual = ours(window_feats[None])[0]
    assert actual.shape == expected.shape == (num_merged, vc.out_hidden_size)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_block_inputs_bound_attention(page_pixels):
    """The page fits one 12288-row block, and attention stops at its patches."""
    inp = _pre().build_vision_block_inputs(page_pixels[0], PATCH, 2, 64, 1e4, 12288)
    assert inp.num_patches == 9240
    assert inp.num_merged == 2310
    assert inp.pixel_patches.shape == (1, 12288, 3 * PATCH * PATCH)
    assert torch.all(inp.pixel_patches[0, 9240:] == 0)
    assert torch.all(inp.bound_min == 0)
    assert torch.all(inp.bound_max == 9240)


def test_block_inputs_reject_bad_images():
    """An odd patch grid or an image larger than the block is rejected."""
    build = _pre().build_vision_block_inputs
    with pytest.raises(ValueError, match="not a multiple of 2"):
        build(torch.zeros(3, PATCH * 3, PATCH * 4), PATCH, 2, 64, 1e4, 128)
    with pytest.raises(ValueError, match="more than the encoder block size"):
        build(torch.zeros(3, PATCH * 12, PATCH * 12), PATCH, 2, 64, 1e4, 128)
