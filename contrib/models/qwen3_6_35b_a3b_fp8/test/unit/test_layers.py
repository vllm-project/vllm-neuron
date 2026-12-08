# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The PyTorch building blocks of ``src/layers.py`` against transformers. CPU only.

Each test runs one function of ``src/layers.py`` (the CPU path of the model)
and the matching function or module of the transformers
``modeling_qwen3_5_moe``, in FP32, at the head sizes of the published
checkpoint:

- The kernel-order RoPE: ``rope_head_ranges`` reorders the q and k dims of a
  256-dim head, and ``rope_cos_sin`` rotates the pairs (i, i + 128). The
  attention scores and the values equal those of the HF partial RoPE on the
  first 64 dims.
- The chunked gated delta rule (prefill, with an initial state) and one
  recurrent step (decode) against ``torch_chunk_gated_delta_rule`` and
  ``torch_recurrent_gated_delta_rule``. A prefill that ends on a chunk
  boundary and then continues gives the output of one longer prefill.
- The causal depthwise convolution with history against ``F.conv1d``.
- The gated output norm and the ``(1 + w)`` RMSNorm against the HF modules.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_6_35b_a3b_fp8/test/unit/test_layers.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_qwen3_6_35b_a3b_fp8_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("qwen36_test_utils")
layers = _local_src.load("layers")

HEAD_DIM = 256
ROTARY_DIM = 64
THETA = 10000000.0
KEY_DIM = VALUE_DIM = 128
VALUE_HEADS = 2
CHUNK = 64


def _hf():
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    return modeling_qwen3_5_moe


def _hf_text_config():
    from transformers import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig.from_dict(dict(utils.PINNED_TEXT_CONFIG))


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def test_rope_head_ranges_is_a_permutation():
    order = layers.rope_head_ranges(ROTARY_DIM, HEAD_DIM)
    assert order == [(0, 32), (64, 160), (32, 64), (160, 256)]
    dims = torch.cat([torch.arange(a, b) for a, b in order])
    assert sorted(dims.tolist()) == list(range(HEAD_DIM))


@pytest.mark.parametrize("start", [0, 1000])
def test_kernel_order_rope_matches_hf_scores(start):
    """Scores of the reordered, fully rotated heads equal the HF partial RoPE."""
    hf = _hf()
    tokens = 24
    gen = _gen(start)
    q = torch.randn(1, 1, tokens, HEAD_DIM, generator=gen)
    k = torch.randn(1, 1, tokens, HEAD_DIM, generator=gen)
    positions = torch.arange(start, start + tokens)

    rotary = hf.Qwen3_5MoeTextRotaryEmbedding(_hf_text_config())
    cos, sin = rotary(q, positions.view(1, 1, -1).expand(3, 1, -1))
    q_hf, k_hf = hf.apply_rotary_pos_emb(q, k, cos, sin)
    hf_scores = q_hf[0, 0] @ k_hf[0, 0].T

    order = layers.rope_head_ranges(ROTARY_DIM, HEAD_DIM)
    perm = torch.cat([torch.arange(a, b) for a, b in order])
    cos_k, sin_k = layers.rope_cos_sin(
        positions, ROTARY_DIM, THETA, torch.float32, HEAD_DIM
    )

    def kernel_rope(x):
        x = x[0, 0][:, perm]
        half = HEAD_DIM // 2
        rotated = torch.cat((-x[:, half:], x[:, :half]), dim=-1)
        return x * cos_k + rotated * sin_k

    scores = kernel_rope(q) @ kernel_rope(k).T
    torch.testing.assert_close(scores, hf_scores, rtol=1e-4, atol=1e-4)


def _gdn_inputs(seed, tokens, heads=VALUE_HEADS):
    gen = _gen(seed)
    q = torch.randn(heads, tokens, KEY_DIM, generator=gen)
    k = torch.randn(heads, tokens, KEY_DIM, generator=gen)
    v = torch.randn(heads, tokens, VALUE_DIM, generator=gen)
    g = -torch.rand(heads, tokens, generator=gen) * 0.5
    beta = torch.rand(heads, tokens, generator=gen)
    state = torch.randn(heads, KEY_DIM, VALUE_DIM, generator=gen) * 0.1
    return q, k, v, g, beta, state


def _hf_chunk(q, k, v, g, beta, state):
    """HF chunked rule on [H, T, D] inputs (it l2-normalizes and scales q)."""
    out, final = _hf().torch_chunk_gated_delta_rule(
        *(x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)),
        g=g.transpose(0, 1).unsqueeze(0),
        beta=beta.transpose(0, 1).unsqueeze(0),
        chunk_size=CHUNK,
        initial_state=state.unsqueeze(0),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    return out[0].transpose(0, 1), final[0]


def _ours_chunk(q, k, v, g, beta, state):
    q = layers.l2norm(q) * KEY_DIM**-0.5
    k = layers.l2norm(k)
    return layers.chunk_gated_delta_rule(q, k, v, g, beta, state, CHUNK)


def test_chunk_gated_delta_rule_matches_hf():
    inputs = _gdn_inputs(0, 2 * CHUNK)
    out, final = _ours_chunk(*inputs)
    hf_out, hf_final = _hf_chunk(*inputs)
    torch.testing.assert_close(out, hf_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(final, hf_final, rtol=1e-4, atol=1e-4)


def test_chunked_prefill_continues_from_saved_state():
    """Two prefills split on a chunk boundary give the output of one prefill."""
    q, k, v, g, beta, state = _gdn_inputs(1, 3 * CHUNK)
    full, full_state = _ours_chunk(q, k, v, g, beta, state)
    split = CHUNK
    first, mid = _ours_chunk(
        q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta[:, :split], state
    )
    second, last = _ours_chunk(
        q[:, split:], k[:, split:], v[:, split:], g[:, split:], beta[:, split:], mid
    )
    torch.testing.assert_close(
        torch.cat((first, second), 1), full, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(last, full_state, rtol=1e-4, atol=1e-4)


def test_recurrent_step_matches_hf():
    batch = 3
    gen = _gen(2)
    q = torch.randn(batch, VALUE_HEADS, KEY_DIM, generator=gen)
    k = torch.randn(batch, VALUE_HEADS, KEY_DIM, generator=gen)
    v = torch.randn(batch, VALUE_HEADS, VALUE_DIM, generator=gen)
    g = -torch.rand(batch, VALUE_HEADS, generator=gen)
    beta = torch.rand(batch, VALUE_HEADS, generator=gen)
    state = torch.randn(batch, VALUE_HEADS, KEY_DIM, VALUE_DIM, generator=gen) * 0.1

    out, new_state = layers.recurrent_gated_delta_step(
        layers.l2norm(q) * KEY_DIM**-0.5, layers.l2norm(k), v, g, beta, state
    )
    hf_out, hf_state = _hf().torch_recurrent_gated_delta_rule(
        q.unsqueeze(1),
        k.unsqueeze(1),
        v.unsqueeze(1),
        g=g.unsqueeze(1),
        beta=beta.unsqueeze(1),
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(out, hf_out[:, 0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(new_state, hf_state, rtol=1e-4, atol=1e-4)


def test_causal_conv_with_history_matches_conv1d():
    channels, tokens, kernel = 16, 10, 4
    gen = _gen(3)
    x = torch.randn(channels, tokens, generator=gen)
    history = torch.randn(channels, kernel - 1, generator=gen)
    weight = torch.randn(channels, kernel, generator=gen)
    out = layers.causal_depthwise_conv(x, history, weight)
    full = torch.cat((history, x), dim=-1).unsqueeze(0)
    expected = F.silu(F.conv1d(full, weight.unsqueeze(1), groups=channels))[0]
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_gated_rms_norm_matches_hf():
    gen = _gen(4)
    x = torch.randn(6, VALUE_DIM, generator=gen)
    z = torch.randn(6, VALUE_DIM, generator=gen)
    norm = _hf().Qwen3_5MoeRMSNormGated(VALUE_DIM, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(VALUE_DIM, generator=gen))
        expected = norm(x, gate=z)
    out = layers.gated_rms_norm(x, z, norm.weight.detach(), 1e-6)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_offset_rms_norm_matches_hf():
    gen = _gen(5)
    x = torch.randn(4, 64, generator=gen)
    hf_norm = _hf().Qwen3_5MoeRMSNorm(64, eps=1e-6)
    ours = layers.OffsetRMSNorm(64, 1e-6, torch.float32)
    with torch.no_grad():
        w = 0.2 * torch.randn(64, generator=gen)
        hf_norm.weight.copy_(w)
        ours.weight.copy_(w)
        torch.testing.assert_close(ours(x), hf_norm(x), rtol=1e-5, atol=1e-5)
