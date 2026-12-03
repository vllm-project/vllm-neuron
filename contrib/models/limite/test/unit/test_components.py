# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Limite component tests (CPU).

1. ``test_rms_norm_matches_hf``: the gain-free RMS norm of ``src/model.py``
   against the ``rms_norm`` of the checkpoint code, in BF16 and in FP32.
2. ``test_rope_matches_hf``: the cos/sin tables and the interleaved rotation
   against the ``LimiteRotaryEmbedding`` and ``apply_rotary`` of the
   checkpoint code, at positions up to 131071 (the 131072 positions of the
   config).
3. ``test_paged_decode_attention``: the decode attention core of
   ``src/paged_decode_kernel.py`` against an independent float32 reference
   that reads each visible key one position at a time from the paged cache.
   The inputs have the geometry of one TP 2 rank (5 query heads, 1 KV head,
   head dim 128, block size 32, scale 0.1), and a second case has 2 KV heads
   (TP 1), so that the KV-head fold of the wrapper runs. Sequence A has 1280
   cache keys, so the 1025-key window of a local layer removes keys. Sequence
   B has 640 cache keys and a null tail in its block table. The cache slots
   that no query can see hold random values, so a mask error changes the
   output. Each case runs through the ``attention_tkg`` kernel in the NKI
   simulator (``NKI_SIMULATOR=1``) and through the torch fallback.

Tests 1 and 2 download the config and the modeling code of the pinned
checkpoint revision (about 70 kB, no weights), or read them from
``LIMITE_CHECKPOINT_PATH``. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/limite/test/unit/test_components.py -v
"""

import pytest
import torch

from _local_src import src_module
from limite_test_utils import PINNED_CONFIG, hf_code_dir, import_hf_limite

SEED = 42
HEAD_DIM = 128
BLOCK_SIZE = 32
SCALE = PINNED_CONFIG["attention_softmax_scale"]
NUM_BLOCKS = 64
# Query heads for each KV head: 10 query heads and 2 KV heads.
GROUP = 5
# A local layer sees 0 <= q - k <= 1024, so 1025 keys.
LOCAL_WINDOW_KEYS = PINNED_CONFIG["sliding_window"] + 1
# (cache keys, first block) of each sequence.
SEQUENCES = ((1280, 1), (640, 42))
TABLE_WIDTH = SEQUENCES[0][0] // BLOCK_SIZE + 1
# Tolerances for a BF16 output against a float32 reference. The outputs have
# magnitudes of about 0.05 (a BF16 ULP of about 2.4e-4), so ATOL is about 16
# ULP there.
ATOL = 4e-3
RTOL = 1e-2
MIN_COSINE = 0.9999


@pytest.fixture(scope="module")
def hf_modules():
    return import_hf_limite(hf_code_dir())


# =============================================================================
# 1. RMS norm
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rms_norm_matches_hf(hf_modules, dtype):
    _, modeling = hf_modules
    generator = torch.Generator().manual_seed(SEED)
    x = (3.0 * torch.randn(64, 1280, generator=generator)).to(dtype)
    got = src_module("model").limite_rms_norm(x)
    want = modeling.rms_norm(x)
    assert got.dtype == want.dtype == dtype
    torch.testing.assert_close(
        got, want, atol=0, rtol=1e-2 if dtype == torch.bfloat16 else 1e-6
    )


# =============================================================================
# 2. RoPE
# =============================================================================


def test_rope_matches_hf(hf_modules):
    configuration, modeling = hf_modules
    model = src_module("model")
    hf_config = configuration.LimiteConfig.from_dict(dict(PINNED_CONFIG))
    hf_rope = modeling.LimiteRotaryEmbedding(hf_config)
    config = src_module("config").LimiteConfig.from_configs(dict(PINNED_CONFIG))
    rope = model.limite_rope_frequency(config)

    positions = torch.cat(
        [torch.arange(0, 131072, 61), torch.tensor([1023, 1024, 1025, 131071])]
    )
    cos, sin = model.limite_rope_cos_sin(positions, rope, torch.bfloat16)
    hf_cos, hf_sin = hf_rope(positions[None])
    assert cos.dtype == hf_cos.dtype == torch.bfloat16
    torch.testing.assert_close(cos, hf_cos[0, :, 0], atol=0, rtol=0)
    torch.testing.assert_close(sin, hf_sin[0, :, 0], atol=0, rtol=0)

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(positions.shape[0], 5, HEAD_DIM, generator=generator).to(
        torch.bfloat16
    )
    got = model.limite_apply_rotary(x, cos[:, None, :], sin[:, None, :])
    want = modeling.apply_rotary(x, hf_cos[0], hf_sin[0])
    torch.testing.assert_close(got, want, atol=0, rtol=0)


# =============================================================================
# 3. Paged decode attention core
# =============================================================================


def _decode_inputs(kv_heads: int):
    generator = torch.Generator().manual_seed(SEED)
    batch = len(SEQUENCES)
    q_heads = kv_heads * GROUP

    def randn(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    q = randn(batch, 1, q_heads, HEAD_DIM)
    k_active = randn(batch, 1, kv_heads, HEAD_DIM)
    v_active = randn(batch, 1, kv_heads, HEAD_DIM)
    k_cache = randn(NUM_BLOCKS, kv_heads, BLOCK_SIZE, HEAD_DIM)
    v_cache = randn(NUM_BLOCKS, kv_heads, BLOCK_SIZE, HEAD_DIM)
    block_table = torch.full((batch, TABLE_WIDTH), -1, dtype=torch.int64)
    for row, (tokens, first_block) in enumerate(SEQUENCES):
        used = tokens // BLOCK_SIZE + 1
        block_table[row, :used] = torch.arange(first_block, first_block + used)
    positions = torch.tensor([[tokens] for tokens, _ in SEQUENCES], dtype=torch.int64)
    return q, k_active, v_active, k_cache, v_cache, block_table, positions


def _reference(q, k_active, v_active, k_cache, v_cache, block_table, positions, window):
    """Return the float32 attention output. Read each visible key one at a time."""
    batch, _, q_heads, _ = q.shape
    kv_heads = k_cache.shape[1]
    group = q_heads // kv_heads
    out = torch.zeros(batch, 1, q_heads, HEAD_DIM, dtype=torch.float32)
    for b in range(batch):
        position = int(positions[b, 0])
        first = 0 if window is None else max(0, position - (window - 1))
        keys, values = [], []
        for key_pos in range(first, position):
            block = int(block_table[b, key_pos // BLOCK_SIZE])
            assert block >= 0, f"Key position {key_pos} maps to a null block."
            keys.append(k_cache[block, :, key_pos % BLOCK_SIZE].float())
            values.append(v_cache[block, :, key_pos % BLOCK_SIZE].float())
        keys.append(k_active[b, 0].float())
        values.append(v_active[b, 0].float())
        k_all = torch.stack(keys, dim=1)  # [kv_heads, keys, D]
        v_all = torch.stack(values, dim=1)
        for h in range(q_heads):
            scores = (k_all[h // group] @ q[b, 0, h].float()) * SCALE
            out[b, 0, h] = torch.softmax(scores, dim=0) @ v_all[h // group]
    return out


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
@pytest.mark.parametrize("kv_heads", [1, 2], ids=["kvh1", "kvh2"])
@pytest.mark.parametrize(
    "window", [LOCAL_WINDOW_KEYS, None], ids=["local_window", "global"]
)
def test_paged_decode_attention(monkeypatch, nki_simulator, kv_heads, window):
    monkeypatch.setenv("NKI_SIMULATOR", nki_simulator)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    kernel = src_module("paged_decode_kernel")
    inputs = _decode_inputs(kv_heads)
    q, _, _, k_cache = inputs[:4]
    uses_kernel = kernel._can_use_paged_decode_kernel(q, k_cache, BLOCK_SIZE, window)
    assert uses_kernel == (nki_simulator == "1")

    expected = _reference(*inputs, window)
    actual = kernel.paged_decode_attention(*inputs, scale=SCALE, sliding_window=window)
    assert actual.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    actual = actual.float()
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    ).item()
    max_abs = (actual - expected).abs().max().item()
    print(f"kernel={uses_kernel} max_abs={max_abs:.3e} cosine={cosine:.6f}")
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    assert cosine >= MIN_COSINE
    if window is not None:
        # The window removes keys of sequence A: the output differs from full
        # causal attention.
        full = _reference(*inputs, None)
        assert (full[0] - expected[0]).abs().max().item() > 10 * ATOL
