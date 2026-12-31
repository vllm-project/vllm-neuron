# SPDX-License-Identifier: Apache-2.0
"""Integration test for Gemma 4 31B, E4B and E2B (text), served through vLLM on Neuron (Trn2).

Serves the real checkpoints with the README configurations and the default flags (prefill attention kernel, head_dim 256
NKI decode attention, and at TP >= 8 the fused QKV projection, the LNC-split KV kernels and global-layer decode context
parallelism) and checks a factual answer, arithmetic, greedy determinism, long prompts (a passcode at 5 / 50 / 95 % of a
~6.5k-token prompt, as ``check_serving.py``) and strict-JSON structured output.

- ``GEMMA4_TEST_MODELS``: comma-separated variants, run one after the other in the same session; ``31b`` (default),
  ``e4b``, ``e2b``. Each variant's engine is shut down before the next one starts.
- ``GEMMA4_TEST_TP``: tensor parallel degree for 31B (default 4: one ``trn2.3xlarge``). 16 and 32 use the TP >= 8 recipe
  below on 4 / 8 Trainium2 devices of a ``trn2.48xlarge``; set ``NEURON_VISIBLE_DEVICES`` to the cores to use. E4B / E2B
  always run at TP=4.
- ``GEMMA4_MODEL_PATH`` / ``GEMMA4_E4B_MODEL_PATH`` / ``GEMMA4_E2B_MODEL_PATH``: local copies of the checkpoints
  (default: the Hub names).

Install the package so that the TP worker processes see the model too:

    pip install -e contrib/models/gemma4
    NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 GEMMA4_TEST_MODELS=31b,e4b,e2b \
        pytest contrib/models/gemma4/test/integration/test_model.py -v -s --timeout=7200

    # 31B at TP=16 on a trn2.48xlarge:
    NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 NEURON_VISIBLE_DEVICES=0-15 GEMMA4_TEST_TP=16 \
        pytest contrib/models/gemma4/test/integration/test_model.py -v -s --timeout=7200

Starting an engine compiles the graphs (31B at TP=4: about 9 to 10 minutes cold on a trn2.3xlarge with vLLM Neuron 0.32,
see the README). Use a fresh ``VLLM_CACHE_ROOT`` when switching ``GEMMA4_*`` flags.
"""

import gc
import glob
import json
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)"
)

sys.path.insert(
    0, os.path.dirname(os.path.abspath(__file__))
)  # check_serving.py (needle prompt)

TP = int(os.environ.get("GEMMA4_TEST_TP", "4"))
VARIANTS = [
    v.strip().lower()
    for v in os.environ.get("GEMMA4_TEST_MODELS", "31b").split(",")
    if v.strip()
]

# Minimal configuration of the README (one trn2.3xlarge, TP=4).
_MINIMAL = dict(
    max_model_len=12288,
    max_num_seqs=4,
    max_num_batched_tokens=512,
    gpu_memory_utilization=0.70,
    buckets=[512],
)
# TP >= 8 (trn2.48xlarge): 4096-token prefill chunks, the configuration the decode context parallelism was measured with.
_WIDE = dict(
    max_model_len=16384,
    max_num_seqs=4,
    max_num_batched_tokens=4096,
    gpu_memory_utilization=0.90,
    buckets=[4096],
)
# README "Gemma 4 E2B / E4B" configuration with 2048-token prefill chunks (and a 512 remainder bucket), as the serving guide
# runs them: a 2048-token chunk after the first one is where the window-512 sliding layers' prefill once lost rows (a
# 512-token chunk does not reach that case).
_E = dict(
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    gpu_memory_utilization=0.70,
    buckets=[512, 2048],
)

CONFIGS = {
    "31b": (
        os.environ.get("GEMMA4_MODEL_PATH", "google/gemma-4-31B-it"),
        TP,
        _MINIMAL if TP <= 4 else _WIDE,
    ),
    "e4b": (os.environ.get("GEMMA4_E4B_MODEL_PATH", "google/gemma-4-E4B-it"), 4, _E),
    "e2b": (os.environ.get("GEMMA4_E2B_MODEL_PATH", "google/gemma-4-E2B-it"), 4, _E),
}
unknown = set(VARIANTS) - set(CONFIGS)
if unknown:
    raise ValueError(
        f"GEMMA4_TEST_MODELS: unknown {sorted(unknown)}, use {sorted(CONFIGS)}"
    )


@pytest.fixture(scope="module", params=VARIANTS)
def llm(request):
    from vllm import LLM

    path, tp, cfg = CONFIGS[request.param]
    engine = LLM(
        model=path,
        tensor_parallel_size=tp,
        max_model_len=cfg["max_model_len"],
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        enable_prefix_caching=True,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "audio": 0},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": cfg["buckets"],
                "num_seqs_buckets": [1, 4],
                "enable_structured_outputs": True,
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    print(f"\n== {request.param}: {path}, TP={tp}, {cfg}")
    yield engine
    # The NeuronCores stay held until the engine processes exit; shut them down before the next variant starts.
    engine.llm_engine.engine_core.shutdown()
    del engine
    gc.collect()


def _chat(llm, prompt, max_tokens=64, **sp_kwargs):
    from vllm import SamplingParams

    out = llm.chat(
        [[{"role": "user", "content": prompt}]],
        SamplingParams(temperature=0.0, max_tokens=max_tokens, **sp_kwargs),
    )
    text = out[0].outputs[0].text.strip()
    print(f"Q: {prompt[:80]!r} -> {text!r}")
    return text


def test_capital(llm):
    assert (
        "paris"
        in _chat(llm, "What is the capital of France? Answer in one word.").lower()
    )


def test_arithmetic(llm):
    assert "56" in _chat(llm, "What is 7 times 8? Answer with the number only.")


def test_greedy_is_deterministic(llm):
    prompt = "List three primary colors, comma separated."
    assert _chat(llm, prompt) == _chat(llm, prompt)


def test_long_prompt_segmented_prefill(llm):
    # ~6.4k tokens: several 512-token (TP >= 8: 4096-token) prefill segments, crossing the sliding window.
    filler = " ".join(f"item{i}" for i in range(1500))
    prompt = (
        f"Here is a list: {filler}\nThe secret word is BANANA. What is the secret word?"
    )
    assert "banana" in _chat(llm, prompt, max_tokens=16).lower()


def test_needle_before_window(llm):
    # ~7k tokens with the answer at the start, far outside the sliding window: only the global layers see it, and every
    # configuration prefills it in several segments.
    filler = " ".join(f"item{i}" for i in range(1700))
    prompt = (
        f"The secret word is MANGO. Here is a list: {filler}\n"
        "What is the secret word? Answer in one word."
    )
    assert "mango" in _chat(llm, prompt, max_tokens=16).lower()


def _passcode_prompt(tokens, fraction):
    # check_serving.py's needle prompt (~14 tokens per filler sentence).
    from check_serving import needle_prompt

    return needle_prompt(tokens, fraction)


@pytest.mark.parametrize("fraction", [0.05, 0.50, 0.95])
def test_needle_multi_chunk(llm, fraction):
    # ~6.5k tokens (31B TP=4: 13 prefill chunks of 512; E2B / E4B: 4 of 2048; TP >= 8: 2 of 4096) with a passcode at
    # 5 / 50 / 95 %: a later chunk's sliding layers attend over the windowed prior. On the window-512 models a kernel that
    # drops part of a chunk with a prior loses the passcode (the serving check of the README, as in check_serving.py).
    from check_serving import PASSCODE

    text = _chat(llm, _passcode_prompt(6500, fraction), max_tokens=32)
    assert PASSCODE in text


def test_structured_json(llm):
    from vllm.sampling_params import StructuredOutputsParams

    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population_millions": {"type": "number"},
        },
        "required": ["city", "country", "population_millions"],
        "additionalProperties": False,
    }
    text = _chat(
        llm,
        "Give the city, country and population in millions of the capital of Japan as JSON.",
        max_tokens=128,
        structured_outputs=StructuredOutputsParams(json=schema),
    )
    data = json.loads(text)
    assert set(data) == {"city", "country", "population_millions"}
    assert "tokyo" in data["city"].lower()
