# SPDX-License-Identifier: Apache-2.0
"""Integration test for Google Gemma 3 12B (text) on the shared Gemma 3 / Gemma 4 definition, on Neuron (Trn2).

One Trainium2 chip, TP=4, logical NeuronCore config 2, with the README's tested Gemma 3 12B recipe. The head_dim
256 NKI decode attention runs on every layer by default (``GEMMA4_D256_DECODE``; ``0`` tests the PyTorch path).
Checks a factual answer, arithmetic, greedy determinism, a prompt that crosses the 1024-token sliding window and
several prefill segments, and an odd batch of 3 requests decoded together (each equal to the same request decoded
alone).

    pip install -e contrib/models/gemma4
    NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 \\
        pytest contrib/models/gemma4/test/integration/test_model_gemma3.py -v -s --timeout=7200

The checkpoint is gated on the Hugging Face Hub; set ``GEMMA3_MODEL_PATH`` to a local copy or log in first.
"""

import gc
import glob
import os
import sys

import pytest

sys.path.insert(
    0, os.path.dirname(os.path.abspath(__file__))
)  # check_serving.py (needle prompt)

MODEL_PATH = os.environ.get("GEMMA3_MODEL_PATH", "google/gemma-3-12b-it")

pytestmark = pytest.mark.skipif(
    not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)"
)


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    engine = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=4,
        max_model_len=8192,
        max_num_seqs=8,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [512],
                "num_seqs_buckets": [1, 4, 8],
                "enable_structured_outputs": True,
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    yield engine
    # The NeuronCores stay held until the engine processes exit; shut them down so that another test module can
    # start its engine in the same pytest session.
    engine.llm_engine.engine_core.shutdown()
    del engine
    gc.collect()


def _chat(llm, prompts, max_tokens=64):
    from vllm import SamplingParams

    single = isinstance(prompts, str)
    prompts = [prompts] if single else prompts
    out = llm.chat(
        [[{"role": "user", "content": p}] for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
    )
    texts = [o.outputs[0].text.strip() for o in out]
    for p, t in zip(prompts, texts):
        print(f"Q: {p[:80]!r} -> {t!r}")
    return texts[0] if single else texts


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


def _long_prompt(word, n=1500):
    filler = " ".join(f"item{i}" for i in range(n))
    return f"The secret word is {word}. Here is a list: {filler}\nWhat is the secret word? Answer in one word."


def test_long_prompt_crosses_window(llm):
    # ~3.5k tokens: the answer sits before the 1024-token window, so only the full-attention layers can see it.
    assert "banana" in _chat(llm, _long_prompt("BANANA"), max_tokens=16).lower()


@pytest.mark.parametrize("fraction", [0.05, 0.50, 0.95])
def test_needle_multi_chunk(llm, fraction):
    # check_serving.py's passcode at 5 / 50 / 95 % of a ~6.5k-token prompt: 13 prefill chunks, each later chunk's sliding
    # layers over the windowed prior.
    from check_serving import PASSCODE, needle_prompt

    assert PASSCODE in _chat(llm, needle_prompt(6500, fraction), max_tokens=32)


def test_odd_batch_matches_single(llm):
    # Three requests in one decode batch (an odd bucket), one of them past the window, each equal to it alone.
    prompts = [
        _long_prompt("MANGO", 1200),
        "Name the largest planet in the solar system.",
        "Write one sentence about the sea.",
    ]
    alone = [_chat(llm, p, max_tokens=48) for p in prompts]
    together = _chat(llm, prompts, max_tokens=48)
    assert together == alone
    assert "mango" in together[0].lower()
