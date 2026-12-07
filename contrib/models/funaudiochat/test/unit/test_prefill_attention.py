# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The prefill attention of ``src/prefill_attention.py`` against a float64 reference. CPU only.

``causal_flash_attention`` gives the softmax scale to the ``attention_cte``
kernel. The test runs it once through the kernel in the NKI simulator
(``NKI_SIMULATOR=1``, the device code path) and once through the torch
fallback (``NKI_SIMULATOR=0``), with the head layout of one rank of the 8B
model at TP 8 (4 Q heads of head_dim 128, after the KV head is repeated for
each of them), and checks:

- the kernel path runs in the simulator and the fallback runs without it,
- the output layout (``tp_q=False``, ``tp_out=True``, as the model calls it),
- causal attention: the output matches a float64 reference of
  ``softmax(scale * Q @ K^T + causal mask) @ V`` within a BF16 tolerance.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/funaudiochat/test/unit/test_prefill_attention.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_funaudiochat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

HEADS, TOKENS, HEAD_DIM = 4, 256, 128
# Largest absolute error against the float64 reference. The output values are
# averages of V rows with unit-variance entries, so a few BF16 ULPs.
ATOL = 2e-2


@pytest.fixture(scope="module", autouse=True)
def _require_cpu_mode():
    """Fail early outside CPU mode: the test runs the kernel in the simulator."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Run this test with VLLM_NEURON_CPU_MODE=1.")


def _reference(q, k, v, scale):
    """Causal attention in float64. q, k, v: ``[H, T, D]``. Returns ``[H, T, D]``."""
    q, k, v = q.double(), k.double(), v.double()
    scores = q @ k.transpose(1, 2) * scale
    tokens = q.shape[1]
    mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_causal_flash_attention_matches_reference(nki_simulator, monkeypatch):
    """The scale-in-kernel attention matches the float64 reference on both paths."""
    monkeypatch.setenv("NKI_SIMULATOR", nki_simulator)
    # The simulated kernel compiles for a platform target, and a host with no
    # Neuron device has none.
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    attention = _local_src.load("prefill_attention")

    torch.manual_seed(0)
    q = torch.randn(HEADS, TOKENS, HEAD_DIM).to(torch.bfloat16)
    k = torch.randn(HEADS, TOKENS, HEAD_DIM).to(torch.bfloat16)
    v = torch.randn(HEADS, TOKENS, HEAD_DIM).to(torch.bfloat16)
    scale = HEAD_DIM**-0.5

    assert attention.can_use_kernel(v) is (nki_simulator == "1")

    # The layout of the model call: q and k [H, D, T], v [H, T, D].
    out = attention.causal_flash_attention(
        q.transpose(1, 2), k.transpose(1, 2), v, scale, tp_q=False, tp_out=True
    )
    assert out.shape == (HEADS, HEAD_DIM, TOKENS)
    assert out.dtype == torch.bfloat16

    expected = _reference(q, k, v, scale)
    err = (out.double().transpose(1, 2) - expected).abs().max().item()
    print(f"{nki_simulator=}: max abs error {err:.5f}")
    assert err <= ATOL, f"max abs error {err:.5f} > {ATOL}"

    # The first query attends only to the first key, so its output is V[0].
    assert torch.allclose(out[:, :, 0].double(), v[:, 0, :].double(), atol=ATOL, rtol=0)
