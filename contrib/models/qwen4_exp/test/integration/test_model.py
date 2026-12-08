# SPDX-License-Identifier: Apache-2.0
"""Integration test for Qwen3.8-Flash-Next (FP8), served through vLLM on Neuron (trn2, TP=8, MTP 2).

Serves the checkpoint with the README's TP=8 configuration and checks a factual answer, greedy determinism, batch
row independence in a batch, and GSM8K accuracy (chain of thought, 4-shot, greedy, the first 200 test questions).

    pip install -e contrib/models/qwen4_exp
    hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /models/Qwen3.8-Flash-Next-FP8
    QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
        pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600

The GSM8K test reads the test split from ``QWEN38_GSM8K_JSONL`` (the ``test.jsonl`` file of
https://github.com/openai/grade-school-math). If the variable is not set, the test downloads that file.
"""

import glob
import json
import os
import re
import urllib.request

import pytest

MODEL_PATH = os.environ.get("QWEN38_MODEL_PATH", "/models/Qwen3.8-Flash-Next-FP8")
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM8K_N = int(os.environ.get("QWEN38_GSM8K_N", "200"))
# Measured on trn2 (TP=8, Neuron 2.34): 190 / 200 = 0.950. The full test set gives 0.929.
GSM8K_MIN = 0.90

pytestmark = pytest.mark.skipif(not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)")

# The 4 first exemplars of the lm-evaluation-harness gsm8k_cot task.
FEWSHOT = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there "
     "will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been "
     "21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they "
     "had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason "
     "give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The "
     "answer is 8."),
]
# The checkpoint is a thinking model. The completions API applies no chat template, so each answer starts with a
# closed think block, as the chat template does when enable_thinking is false.
NO_THINK = "<think>\n\n</think>\n\n"

BASE = ("Trainium chips pair on-chip SRAM with high-bandwidth memory, and the compiler schedules the data movement "
        "between them ahead of time. ")


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=8,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        enable_prefix_caching=False,
        async_scheduling=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]}},
    )
    yield llm
    llm.llm_engine.engine_core.shutdown()


def greedy(llm, prompts, n=24, stop=None):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=n, stop=stop, ignore_eos=stop is None)
    return [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)]


def test_factual(llm):
    assert "Paris" in greedy(llm, ["Q: What is the capital of France?\n\nA: " + NO_THINK], 8)[0]


def test_greedy_is_deterministic(llm):
    p = [BASE * 8 + "In summary,"]
    assert greedy(llm, p) == greedy(llm, p)


def test_rows_are_independent(llm):
    # Each request has its own recurrent state slots. A row must give the same text whatever the other rows of the
    # batch contain. The prompts have the same token count, so both batches run the same prefill bucket and the same
    # decode graphs, and each row has the same position in both. Other buckets round differently and can change a
    # greedy token where two logits are almost equal, so they are not compared here.
    prompts = [f"[{i}] " + BASE * 8 + "In summary," for i in range(4)]
    tok = llm.get_tokenizer()
    assert len({len(tok(p)["input_ids"]) for p in prompts}) == 1
    mixed = greedy(llm, prompts)
    for i, p in enumerate(prompts):
        assert greedy(llm, [p] * 4)[i] == mixed[i]


def _gsm8k_docs():
    path = os.environ.get("QWEN38_GSM8K_JSONL")
    if path:
        with open(path) as f:
            lines = f.read().splitlines()
    else:
        with urllib.request.urlopen(GSM8K_URL, timeout=120) as r:
            lines = r.read().decode().splitlines()
    return [json.loads(line) for line in lines[:GSM8K_N]]


def _number(s):
    return s.replace(",", "").replace("$", "").rstrip(".")


def test_gsm8k(llm):
    shots = "".join(f"Q: {q}\n\nA: {NO_THINK} {a}\n\n" for q, a in FEWSHOT)
    docs = _gsm8k_docs()
    prompts = [f"{shots}Q: {d['question']}\n\nA: {NO_THINK}" for d in docs]
    outs = greedy(llm, prompts, n=256, stop=["Q:", "</s>", "<|im_end|>"])
    correct = 0
    for d, out in zip(docs, outs):
        m = re.search(r"The answer is (\-?[0-9\.\,]+)", out)
        correct += bool(m) and _number(m.group(1)) == _number(d["answer"].split("####")[-1].strip())
    score = correct / len(docs)
    print(f"GSM8K strict match {correct}/{len(docs)} = {score:.4f}")
    assert score >= GSM8K_MIN
