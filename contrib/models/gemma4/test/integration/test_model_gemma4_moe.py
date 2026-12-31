# SPDX-License-Identifier: Apache-2.0
"""Integration test for Gemma 4 26B-A4B (text, mixture of experts), served through vLLM on Neuron (Trn2).

One Trainium2 chip, TP=4, logical NeuronCore config 2 (the MoE prefill kernel runs at LNC=2 only), with the README's
26B-A4B recipe and default flags: ``moe_cte`` prefill experts with a float32 sum over the routed experts, ``moe_tkg``
decode experts, head_dim 256 NKI decode attention. Checks a factual answer, arithmetic, greedy determinism, a prompt that
crosses the 1024-token sliding window and several prefill segments, and the first 12 greedy tokens of three chat-templated
prompts of the accuracy gate (README, "Gemma 4 26B-A4B accuracy") against the tokens recorded on Trn2.

    pip install -e contrib/models/gemma4
    NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 \\
        pytest contrib/models/gemma4/test/integration/test_model_gemma4_moe.py -v -s --timeout=7200

``GEMMA4_MOE_MODEL_PATH`` selects the checkpoint (default ``google/gemma-4-26B-A4B-it``). Use a fresh ``VLLM_CACHE_ROOT``
when switching ``GEMMA4_*`` flags.
"""

import gc
import glob
import os

import pytest

MODEL_PATH = os.environ.get("GEMMA4_MOE_MODEL_PATH", "google/gemma-4-26B-A4B-it")

pytestmark = pytest.mark.skipif(
    not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)"
)

# First 12 greedy tokens for "\nWrite a detailed, factual explanation of <topic>." in the model's chat template (prompts
# 0, 4 and 8 of the accuracy gate, 23 to 26 prompt tokens), recorded on Trn2 with the default kernels. The PyTorch MoE /
# attention paths and the bf16 expert sum give the same 12 tokens (they first differ at token 32 or later).
CHAT_PREFIXES = {
    "the history of the printing press": [
        818,
        4083,
        529,
        506,
        16386,
        2686,
        563,
        711,
        506,
        3925,
        529,
        496,
    ],
    "the life of Marie Curie": [
        66372,
        110077,
        568,
        236770,
        236828,
        236825,
        236832,
        236964,
        236770,
        236819,
        236800,
        236812,
    ],
    "how airplanes fly": [
        2021,
        3050,
        1217,
        614,
        32669,
        34386,
        236764,
        886,
        1921,
        1385,
        657,
        506,
    ],
}


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    engine = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=4,
        max_model_len=8192,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=True,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "audio": 0},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [512],
                "num_seqs_buckets": [1, 4],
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


def _chat(llm, prompt, max_tokens=64):
    from vllm import SamplingParams

    out = llm.chat(
        [[{"role": "user", "content": prompt}]],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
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


def test_long_prompt_crosses_window(llm):
    # ~3k tokens: several 512-token prefill segments (moe_cte) and the 1024-token sliding window.
    filler = " ".join(f"item{i}" for i in range(1500))
    prompt = f"The secret word is BANANA. Here is a list: {filler}\nWhat is the secret word? Answer in one word."
    assert "banana" in _chat(llm, prompt, max_tokens=16).lower()


def test_chat_greedy_prefix(llm):
    # Same prompt text as the accuracy gate: the chat template applied as text, its leading <bos> removed (the gate sends
    # text prompts to /v1/completions; 23 to 26 prompt tokens).
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    topics = list(CHAT_PREFIXES)
    prompts = []
    for t in topics:
        text = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"\nWrite a detailed, factual explanation of {t}.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(text.removeprefix(tok.bos_token))
    outs = llm.generate(
        prompts, SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True)
    )
    got = {t: list(o.outputs[0].token_ids)[:12] for t, o in zip(topics, outs)}
    for t, o in zip(topics, outs):
        print(
            f"{t!r}: {len(o.prompt_token_ids)} prompt tokens -> {o.outputs[0].text!r}"
        )
    assert got == CHAT_PREFIXES
