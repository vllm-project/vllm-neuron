# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The vision RoPE helpers of ``src/vision_rope.py`` against the HF code. CPU only.

1. ``build_patch_positions`` gives the patch positions of the checkpoint's
   processor code (merge-window order).
2. ``vision_rope_cos_sin(permute=False)`` gives the tables of the
   checkpoint's ``VisionRotaryEmbedding``.
3. The split rotate_half on the permuted Q and K channels, with the permuted
   tables, gives the attention scores of the checkpoint's interleaved
   ``apply_rotary_pos_emb``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mage_vl/test/unit -v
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
    name = "contrib_mage_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mage_vl_reference")
_rope = _local_src.load("vision_rope")

#: The vision head size and RoPE base of the checkpoint.
HEAD_DIM = 64
THETA = 10000.0
GRIDS = [(1, 28, 28), (1, 6, 10), (1, 2, 2)]


@pytest.fixture(scope="module")
def remote():
    path = _reference.code_dir()
    return SimpleNamespace(
        modeling=_reference.remote_module(path, "modeling_mage_vl", "MageVLModel"),
        video=_reference.remote_module(
            path, "video_processing_mage_vl", "MageVLVideoProcessor"
        ),
    )


def _positions(grids):
    return torch.cat([_rope.build_patch_positions(t, h, w, 2) for t, h, w in grids])


def test_patch_positions_match_the_processor(remote):
    ours = _positions(GRIDS)
    theirs = remote.video.build_patch_positions(
        torch.tensor(GRIDS), spatial_merge_size=2
    )
    assert torch.equal(ours, theirs)


def test_rope_tables_match_the_checkpoint_code(remote):
    config = SimpleNamespace(hidden_size=1024, num_attention_heads=16, rope_theta=THETA)
    rotary = remote.modeling.VisionRotaryEmbedding(config)
    positions = _positions(GRIDS)
    freqs = rotary.forward_from_positions(positions)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = _rope.vision_rope_cos_sin(positions, HEAD_DIM, THETA, permute=False)
    assert torch.equal(cos, emb.cos())
    assert torch.equal(sin, emb.sin())


def test_permuted_split_rope_gives_the_interleaved_scores(remote):
    """Scores of the permuted split form equal those of the HF interleaved form."""
    positions = _positions(GRIDS[1:])
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, 2, positions.shape[0], HEAD_DIM, generator=gen)
    k = torch.randn(1, 2, positions.shape[0], HEAD_DIM, generator=gen)

    config = SimpleNamespace(hidden_size=1024, num_attention_heads=16, rope_theta=THETA)
    freqs = remote.modeling.VisionRotaryEmbedding(config).forward_from_positions(
        positions
    )
    emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(0)
    q_hf, k_hf = remote.modeling.apply_rotary_pos_emb(q, k, emb)
    scores_hf = q_hf @ k_hf.transpose(-1, -2)

    perm = _rope.rope_channel_permutation(HEAD_DIM)
    cos, sin = _rope.vision_rope_cos_sin(positions, HEAD_DIM, THETA)

    def split_rope(x):
        x = x[..., perm]
        half = HEAD_DIM // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

    scores_ours = split_rope(q) @ split_rope(k).transpose(-1, -2)
    torch.testing.assert_close(scores_ours, scores_hf, rtol=1e-5, atol=1e-4)
