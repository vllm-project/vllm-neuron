# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test: vLLM Neuron (CPU mode) against the PyTorch reference.

The checkpoint has random weights, the real tensor names and the real config
layout (``nemotron_parse_utils.write_tiny_checkpoint``): a 192 x 176 image gives
25 encoder rows, so each prompt starts with 25 image placeholders. The engine
runs the whole serving path: the config classes and the processor of this
folder, the RADIO encoder into the on-device encoder cache, the prefill merge
of the encoder rows, and the decode self-attention and cross-attention on the
shared KV cache. The NKI simulator runs the kernels of the device path.
Before the requests, each worker runs its encoder warmup on the synthetic
encoder inputs of the model.

Each case runs the engine in its own process (``test/tiny_engine_run.py``), so
that each engine gets a new distributed environment. The cases cover TP 1 and
TP 2, and a decode batch of 2 with 3 requests, so that the last request decodes
next to a padding row.

The reference is ``test/nemotron_parse_reference.py`` in FP32 (plain torch RADIO
and neck, ``transformers.MBartForCausalLM`` decoder). It scores the vLLM tokens
teacher-forced. Each vLLM token must be within ``MARGIN`` of the best reference
logit at its step, and the vLLM raw logits must be close to the reference
logits.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_parse/test/unit/test_tiny_e2e.py -v
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_TEST_DIR = Path(__file__).resolve().parents[1]


def _load_local_src():
    name = "contrib_nemotron_parse_local_src"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _TEST_DIR / "_local_src.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
U = _local_src.helper("nemotron_parse_utils")
R = _local_src.helper("nemotron_parse_reference")
RUNNER = _local_src.helper("tiny_engine_run")

# Logit units. With random weights the best logits are close together, so
# BF16 rounding alone can change the greedy token. A wrong token from a wrong
# model or a wrong weight mapping is typically 1 or more below the best.
MARGIN = 0.1
# The largest difference between the vLLM BF16 raw logits and the FP32
# reference logits, relative to the largest reference logit.
LOGIT_RTOL = 0.03
ENGINE_TIMEOUT_S = 1800

# CPU-mode engine settings: the engine core runs in the engine process, and
# the NKI simulator runs the kernels.
_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Write the tiny checkpoint and build the FP32 reference."""
    checkpoint = U.write_tiny_checkpoint(tmp_path_factory.mktemp("tiny_nemotron_parse"))
    reference = R.make_model_loader(U.tiny_image())(checkpoint, torch.float32)
    return checkpoint, reference


def _reference_logits(reference, tokens: list[int]) -> torch.Tensor:
    """Give the FP32 reference logits of each generated position, teacher-forced."""
    prompt = RUNNER.PROMPT
    with torch.inference_mode():
        out = reference(torch.tensor([prompt + tokens]), use_cache=False)
    return out.logits[0].float()[len(prompt) - 1 : len(prompt) - 1 + len(tokens)]


@pytest.mark.parametrize(
    "tp_size, batch_size, num_requests",
    [
        pytest.param(1, 1, 1, id="tp1-batch1"),
        pytest.param(1, 2, 3, id="tp1-batch2"),
        pytest.param(2, 2, 2, id="tp2-batch2"),
    ],
)
def test_tiny_matches_reference(tiny, tmp_path, tp_size, batch_size, num_requests):
    """vLLM's greedy tokens and raw logits match the reference at each step."""
    checkpoint, reference = tiny
    out = tmp_path / "outputs.pt"
    env = {**os.environ, **_ENV, "VLLM_NEURON_CPU_MODE": "1"}
    cmd = [sys.executable, "-P", RUNNER.__file__, checkpoint]
    cmd += [str(tp_size), str(batch_size), str(num_requests), str(out)]
    run = subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=ENGINE_TIMEOUT_S
    )
    assert run.returncode == 0, f"engine run failed:\n{run.stderr[-6000:]}"

    results = torch.load(out)
    assert len(results) == num_requests
    for i, result in enumerate(results):
        assert result["prompt_len"] == U.TINY_NUM_IMAGE_TOKENS + len(RUNNER.PROMPT)
        tokens = result["tokens"]
        assert len(tokens) == RUNNER.NEW_TOKENS
        ref = _reference_logits(reference, tokens)
        picked = ref[torch.arange(len(tokens)), torch.tensor(tokens)]
        margins = (ref.max(dim=-1).values - picked).tolist()
        print(f"request {i}: tokens {tokens}, margins {[round(m, 4) for m in margins]}")
        assert max(margins) <= MARGIN, (
            f"request {i}: a vLLM token is {max(margins):.3f} below the best "
            f"reference logit (margins {margins})"
        )
        logits = result["logits"]
        assert logits.shape == ref.shape and torch.isfinite(logits).all(), (
            f"request {i}: raw logits missing for some ids"
        )
        error = (logits - ref).abs().max().item() / ref.abs().max().item()
        print(f"request {i}: max relative logit error {error:.4f}")
        assert error <= LOGIT_RTOL, f"request {i}: relative logit error {error:.4f}"
