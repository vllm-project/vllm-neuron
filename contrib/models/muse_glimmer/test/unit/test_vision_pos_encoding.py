# SPDX-License-Identifier: Apache-2.0
"""The host-side vision metadata reproduces the HF patch embedder (no device needed).

``precompute_vision_kwargs`` computes the position-table interpolation on the host; the HF
``MuseGlimmerVisionPatchEmbedder`` uses it as is when it is passed in. Without it, HF computes
the interpolation itself: at ``(w, h)`` for Muse-Glimmer 1.0 and at ``(h, w)`` when
``use_ij_pos_encoding`` is set (Muse-Glimmer 1.5). Both paths must give the same embeddings,
for square and non-square grids.

The reference is the transformers that runs the test. The ``use_ij_pos_encoding=True`` cases
need one with that field (transformers PR #52262); the 1.0 cases need one that reads the 1.0
table at ``(w, h)`` (transformers PR #50847; 5.17, for example, reads it at ``(h, w)``, and those
cases are skipped there). Without vLLM installed, run
it on its own: ``pytest --noconftest contrib/models/muse_glimmer/test/unit/test_vision_pos_encoding.py``.
"""

import importlib.util
import inspect
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

mg = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
from transformers.models.muse_glimmer.configuration_muse_glimmer import (  # noqa: E402
    MuseGlimmerVisionConfig,
)

_EMBEDDER_SRC = inspect.getsource(mg.MuseGlimmerVisionPatchEmbedder)
# transformers PR #52262 (Muse-Glimmer 1.5) adds use_ij_pos_encoding.
HF_HAS_IJ = "use_ij_pos_encoding" in _EMBEDDER_SRC
# transformers PR #50847 resamples the 1.0 table at (w, h), the order the model was trained
# with; earlier releases (for example 5.17) read it at (h, w).
HF_HAS_XY_FOR_1_0 = "[0, 2, 1]" in _EMBEDDER_SRC


def _vision_encoder_module():
    try:
        from muse_glimmer_neuron import vision_encoder_bf16
    except ImportError:  # loaded without the vLLM plugin (pytest --noconftest)
        src = pathlib.Path(__file__).resolve().parents[2] / "src"
        pkg = importlib.util.spec_from_file_location(
            "muse_glimmer_neuron",
            src / "__init__.py",
            submodule_search_locations=[str(src)],
        )
        sys.modules["muse_glimmer_neuron"] = importlib.util.module_from_spec(pkg)
        pkg.loader.exec_module(sys.modules["muse_glimmer_neuron"])
        from muse_glimmer_neuron import vision_encoder_bf16
    return vision_encoder_bf16


def _tower(use_ij: bool):
    cfg = MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    cfg.use_ij_pos_encoding = use_ij
    torch.manual_seed(0)
    embedder = mg.MuseGlimmerVisionPatchEmbedder(cfg)
    # the MuseGlimmerVisionModel attributes that precompute_vision_kwargs reads
    return SimpleNamespace(
        config=cfg,
        patch_embedder=embedder,
        spatial_merge_size=1,
        patch_size=cfg.patch_size,
        window_size=cfg.pos_emb_height * cfg.patch_size,
        merge_size=cfg.merge_size,
    )


@pytest.mark.parametrize("use_ij", [False, True])
@pytest.mark.parametrize("grid", [(1, 32, 32), (1, 34, 46), (1, 48, 34)])
def test_position_embedding_matches_hf(use_ij, grid):
    if use_ij and not HF_HAS_IJ:
        pytest.skip("this transformers has no use_ij_pos_encoding")
    if not use_ij and not HF_HAS_XY_FOR_1_0:
        pytest.skip("this transformers reads the 1.0 table at (h, w) (before PR #50847)")
    venc = _vision_encoder_module()
    tower = _tower(use_ij)
    grid_thw = torch.tensor([grid])
    n = grid[0] * grid[1] * grid[2]
    pixels = torch.randn(n, tower.patch_embedder.patch_embedding.in_features)
    meta = venc.precompute_vision_kwargs(tower, grid_thw)

    with torch.no_grad():
        expected = tower.patch_embedder(pixels, grid_thw)
        actual = tower.patch_embedder(
            pixels,
            grid_thw,
            interp_indices=meta["interp_indices"],
            interp_weights=meta["interp_weights"],
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_orientation_matters_for_non_square_grids():
    """The two orders differ on a non-square grid, so the test above can tell them apart."""
    venc = _vision_encoder_module()
    grid_thw = torch.tensor([(1, 34, 46)])
    xy = venc.precompute_vision_kwargs(_tower(False), grid_thw)["interp_indices"]
    ij = venc.precompute_vision_kwargs(_tower(True), grid_thw)["interp_indices"]
    assert not torch.equal(xy, ij)
