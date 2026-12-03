# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The latent attention NKI kernels of ``src/kernels/`` in the NKI CPU simulator.

Each case runs ``latent_attention.latent_attn_scores`` and
``latent_attention.latent_attn_softmax_pv`` with the simulator on
(``NKI_SIMULATOR=1``), asserts that the kernel path is taken, and compares the
result with the torch reference of the kernel file. One case has the per-rank
shape of the latent head at TP 8 (a head slice of 512 and 512 latents) with
fewer heads and tokens. The last test checks that shapes outside the kernel
limits take the torch path.

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nv_embed/test/unit/test_latent_kernels.py -v
"""

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_module


@pytest.fixture(autouse=True)
def nki_simulator(monkeypatch):
    """Run the NKI kernels in the CPU simulator for the length of one test."""
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NKI_PRECISE_FP", "1")
    # The simulator needs a platform target on a host without Neuron devices.
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


# (heads, tokens, head slice, latents, dtype)
CASES = [
    (2, 128, 256, 256, torch.float16),
    (2, 256, 512, 512, torch.float16),
    (2, 256, 128, 512, torch.bfloat16),
]

# One unit in the last place of the output dtype at magnitude 1. The scores are
# float32 sums of the same products, so only the summation order differs.
OUTPUT_ATOL = {torch.float16: 1e-3, torch.bfloat16: 8e-3}


@pytest.mark.parametrize("heads, tokens, head_slice, latents, dtype", CASES)
def test_kernels_match_torch_reference(heads, tokens, head_slice, latents, dtype):
    attn = src_module("latent_attention")
    kernels = src_module("kernels.latent_attn")
    torch.manual_seed(0)
    q = torch.randn(heads, tokens, head_slice, dtype=dtype)
    k_t = torch.randn(heads, head_slice, latents, dtype=dtype)
    v = torch.randn(heads, latents, head_slice, dtype=dtype)
    scale = 4096**-0.5

    assert attn.can_use_latent_scores_kernel(q, k_t)
    scores = attn.latent_attn_scores(q, k_t)
    scores_ref = kernels.latent_attn_scores_torch(q.transpose(1, 2), k_t)
    assert scores.dtype == torch.float32
    assert scores.shape == (heads, tokens, latents)
    torch.testing.assert_close(scores, scores_ref, atol=1e-3, rtol=1e-5)

    assert attn.can_use_latent_softmax_pv_kernel(scores_ref, v)
    out = attn.latent_attn_softmax_pv(scores_ref, v, scale)
    out_ref = kernels.latent_attn_softmax_pv_torch(scores_ref, v, scale)
    assert out.dtype == dtype
    assert out.shape == (heads, tokens, head_slice)
    torch.testing.assert_close(
        out.float(), out_ref.float(), atol=OUTPUT_ATOL[dtype], rtol=0
    )


def test_unsupported_shapes_take_the_torch_path():
    attn = src_module("latent_attention")
    kernels = src_module("kernels.latent_attn")
    dtype = torch.float16
    torch.manual_seed(0)

    # 100 tokens is not a multiple of 128.
    q = torch.randn(2, 100, 256, dtype=dtype)
    k_t = torch.randn(2, 256, 256, dtype=dtype)
    assert not attn.can_use_latent_scores_kernel(q, k_t)
    torch.testing.assert_close(
        attn.latent_attn_scores(q, k_t),
        kernels.latent_attn_scores_torch(q.transpose(1, 2), k_t),
    )
    # 640 latents is more than one PSUM bank holds.
    assert not attn.can_use_latent_scores_kernel(
        torch.randn(2, 128, 256, dtype=dtype), torch.randn(2, 256, 640, dtype=dtype)
    )
    # A float32 query is not a kernel dtype.
    assert not attn.can_use_latent_scores_kernel(
        torch.randn(2, 128, 256), torch.randn(2, 256, 256)
    )
    # A head slice of 1024 is more than one PSUM bank holds.
    scores = torch.randn(2, 128, 256)
    v = torch.randn(2, 256, 1024, dtype=dtype)
    assert not attn.can_use_latent_softmax_pv_kernel(scores, v)
    torch.testing.assert_close(
        attn.latent_attn_softmax_pv(scores, v, 0.1),
        kernels.latent_attn_softmax_pv_torch(scores, v, 0.1),
    )
