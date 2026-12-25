# SPDX-License-Identifier: Apache-2.0
"""Integration test for Qwen3.8-Flash-Next (FP8) and Qwen4-35B-A3B (FP8), served through vLLM on Neuron (trn2, TP=8,
MTP 2).

Serves each checkpoint with the README's TP=8 configuration and checks a factual answer, greedy determinism, batch
row independence in a batch, and GSM8K accuracy (chain of thought, 4-shot, greedy, the first 200 test questions).

    pip install -e contrib/models/qwen4_exp
    hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /models/Qwen3.8-Flash-Next-FP8
    QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
        pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k "not TestQwen4MoE"

    hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /models/Qwen4-35B-A3B-FP8
    QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-FP8 \
        pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k TestQwen4MoE

The Qwen4-35B-A3B tests run only when ``QWEN4_MODEL_PATH`` is set. Run the two models in separate pytest commands.

The long-context tests (TP=8, MTP 3, max_model_len 49152: needles of about 3K to 34K tokens, cold and from the prefix
cache, and GSM8K) run only when ``QWEN38_LONG=1`` is set. They serve a second engine with its own compile:

    QWEN38_LONG=1 QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
        pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k TestQwen38LongContext

The Qwen4-35B-A3B long-context tests (TP=8, MTP 2, max_model_len 49152, 2 requests: the same needles, cold and from
the prefix cache, one batch of two needles, and GSM8K) run only when ``QWEN4_LONG=1`` and ``QWEN4_MODEL_PATH`` are set:

    QWEN4_LONG=1 QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-FP8 \
        pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k TestQwen4LongContext

The GSM8K tests read the test split from ``QWEN38_GSM8K_JSONL`` (the ``test.jsonl`` file of
https://github.com/openai/grade-school-math). If the variable is not set, the tests download that file.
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
# Measured on trn2 (TP=8): 189 / 200 = 0.945 on Neuron 2.34.1 (190 / 200 with the long-context configuration),
# 190 / 200 = 0.950 on Neuron 2.34. The full test set gives 0.929 (Neuron 2.34).
GSM8K_MIN = 0.90

QWEN4_MODEL_PATH = os.environ.get("QWEN4_MODEL_PATH")
# Measured on trn2 (TP=8): 177 / 200 = 0.885 strict on Neuron 2.34.1, 171 / 200 = 0.855 on Neuron 2.34. The full test
# set gives 0.8506 strict and 0.9393 flexible (Neuron 2.34). The strict score is lower because the model often writes
# "The answer is $460.", which the strict pattern does not accept.
QWEN4_GSM8K_MIN = 0.80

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


SERVE_ARGS = dict(
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=8,
    enable_prefix_caching=False,
    async_scheduling=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]}},
)
_LIVE: list = []  # the engine that holds the Neuron cores (one model at a time)


def _serve(args=SERVE_ARGS, **kwargs):
    from vllm import LLM

    while _LIVE:
        _LIVE.pop().llm_engine.engine_core.shutdown()
    _LIVE.append(LLM(**args, **kwargs))
    return _LIVE[0]


def _stop(llm):
    if llm in _LIVE:
        _LIVE.remove(llm)
        llm.llm_engine.engine_core.shutdown()


@pytest.fixture(scope="module")
def llm():
    llm = _serve(model=MODEL_PATH)
    yield llm
    _stop(llm)


def greedy(llm, prompts, n=24, stop=None):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=n, stop=stop, ignore_eos=stop is None)
    return [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)]


def test_factual(llm):
    assert "Paris" in greedy(llm, ["Q: What is the capital of France?\n\nA: " + NO_THINK], 8)[0]


def test_greedy_is_deterministic(llm):
    p = [BASE * 8 + "In summary,"]
    assert greedy(llm, p) == greedy(llm, p)


# A greedy token may differ between two batches only where the two best tokens are this close (log-probability, nats).
NEAR_TIE = 1.0


def _rows(llm, prompts, n=24):
    """Greedy token ids and the top-5 log-probabilities of each step, for each prompt."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=5)
    outs = llm.generate(prompts, params, use_tqdm=False)
    return [(list(o.outputs[0].token_ids), o.outputs[0].logprobs) for o in outs]


def _same_or_near_tie(a, b):
    """None if the rows a and b (from _rows) are equal, or if at the first token where they differ, each row's token is
    in the other row's top 5 within NEAR_TIE of its best token. Else a message."""
    k = next((j for j, (x, y) in enumerate(zip(a[0], b[0])) if x != y), None)
    if k is None:
        return None if len(a[0]) == len(b[0]) else f"lengths {len(a[0])} and {len(b[0])}"
    for (_, lp), other in ((a, b[0][k]), (b, a[0][k])):
        top = max(v.logprob for v in lp[k].values())
        if other not in lp[k] or top - lp[k][other].logprob > NEAR_TIE:
            got = {t: round(v.logprob, 3) for t, v in lp[k].items()}
            return f"token {k}: {a[0][k]} vs {b[0][k]} is not a near tie (top 5 {got})"
    return None


def _check_rows_are_independent(llm):
    # Each request has its own recurrent state slots, so a row must not depend on the other rows of the batch. The
    # prompts have the same token count, so both batches run the same prefill bucket and the same decode graphs, and
    # each row has the same position in both. The MoE layers sum over a different set of routed tokens in each batch,
    # so the rounding differs, and a greedy token may change where the two best tokens are almost equal. A row that
    # reads another row's state gives other tokens, far from a tie.
    prompts = [f"[{i}] " + BASE * 8 + "In summary," for i in range(4)]
    tok = llm.get_tokenizer()
    assert len({len(tok(p)["input_ids"]) for p in prompts}) == 1
    mixed = _rows(llm, prompts)
    for i, p in enumerate(prompts):
        problem = _same_or_near_tie(_rows(llm, [p] * 4)[i], mixed[i])
        assert problem is None, f"prompt {i}: {problem}"


def test_rows_are_independent(llm):
    _check_rows_are_independent(llm)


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


# ── Qwen4-35B-A3B (model_type qwen4_moe) ───────────────────────────────────────────────────────────────────────────
def _chat_ids(tok, messages):
    """The prompt ids of the checkpoint's chat template, thinking off (the system turn "Reasoning effort is set to
    off." and an empty think block)."""
    out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                  enable_thinking=False)
    ids = list(out["input_ids"])
    return list(ids[0]) if ids and isinstance(ids[0], list) else ids


def _greedy_ids(llm, prompt_ids, n, stop=None):
    from vllm import SamplingParams, TokensPrompt

    params = SamplingParams(temperature=0.0, max_tokens=n, stop=stop)
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
    return [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)]


@pytest.mark.skipif(not QWEN4_MODEL_PATH, reason="set QWEN4_MODEL_PATH to the Qwen4-35B-A3B-FP8 checkpoint")
class TestQwen4MoE:
    @pytest.fixture(scope="class")
    def qwen4(self):
        from transformers import AutoTokenizer

        # The checkpoint's tokenizer (Qwen4Tokenizer) is remote code. It renders the chat itself.
        llm = _serve(model=QWEN4_MODEL_PATH, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(QWEN4_MODEL_PATH, trust_remote_code=True)
        yield llm, tok
        _stop(llm)

    def test_qwen4_factual(self, qwen4):
        llm, tok = qwen4
        ids = _chat_ids(tok, [{"role": "user", "content": "What is the capital of France?"}])
        assert "Paris" in _greedy_ids(llm, [ids], 16)[0]

    def test_qwen4_greedy_is_deterministic(self, qwen4):
        llm, _tok = qwen4
        p = [BASE * 8 + "In summary,"]
        assert greedy(llm, p) == greedy(llm, p)

    def test_qwen4_rows_are_independent(self, qwen4):
        llm, _tok = qwen4
        _check_rows_are_independent(llm)

    def test_qwen4_gsm8k(self, qwen4):
        _qwen4_gsm8k(*qwen4)


def _qwen4_gsm8k(llm, tok):
    # The few-shot examples are chat turns (lm-evaluation-harness --apply_chat_template --fewshot_as_multiturn).
    shots = []
    for q, a in FEWSHOT:
        shots += [{"role": "user", "content": f"Q: {q}\nA:"}, {"role": "assistant", "content": a}]
    docs = _gsm8k_docs()
    ids = [_chat_ids(tok, shots + [{"role": "user", "content": f"Q: {d['question']}\nA:"}]) for d in docs]
    outs = _greedy_ids(llm, ids, 512, stop=["Q:", "</s>", "<|im_end|>"])
    correct = 0
    for d, out in zip(docs, outs):
        m = re.search(r"The answer is (\-?[0-9\.\,]+)", out)
        correct += bool(m) and _number(m.group(1)) == _number(d["answer"].split("####")[-1].strip())
    score = correct / len(docs)
    print(f"Qwen4 GSM8K strict match {correct}/{len(docs)} = {score:.4f}")
    assert score >= QWEN4_GSM8K_MIN


# ── Qwen3.8-Flash-Next at long context (TP=8, MTP 3, max_model_len 49152) ─────────────────────────────────────────────
# The README's TP=8 long-context configuration. It runs the sparse-attention (QSA) prefill / decode / verify kernels and
# the prefill context buckets, which the 2048-token configuration above does not reach. A separate engine and compile.
LONG_SERVE_ARGS = dict(
    tensor_parallel_size=8,
    max_model_len=49152,
    max_num_batched_tokens=1024,
    max_num_seqs=1,
    gpu_memory_utilization=0.92,
    enable_prefix_caching=True,
    async_scheduling=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    additional_config={"neuron_config": {"num_batched_tokens_buckets": [1024],
                                         "decode_context_length_buckets": [8192, 20480]}},
)
LONG_ENV = {"VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": "0.142", "NEURON_RT_IO_RING_CACHE_SIZE": "16"}


def _haystack():
    root = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        root = os.path.dirname(root)
    files = sorted(glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True))
    words = "\n".join(open(f, errors="ignore").read() for f in files).split(" ")
    assert len(words) > 30000, f"too few words of text under {root}/docs"
    return words


def _long_engine(args, env, **kwargs):
    """A class fixture body: serve with ``env`` set during the engine's life, then restore the environment."""
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        llm = _serve(args, **kwargs)
        yield llm
        _stop(llm)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


NEEDLES = [(2000, 0.5), (9000, 0.1), (9000, 0.9), (24000, 0.5)]


def _needle(words, pos):
    """(text, code): a 7-digit code in a ``words``-word slice of the docs haystack at relative position ``pos``."""
    import random

    rnd = random.Random(words * 10 + int(pos * 10))
    w = _haystack()
    o = rnd.randrange(len(w) - words)
    w = w[o:o + words]
    code = str(rnd.randrange(10**6, 10**7))
    w.insert(int(len(w) * pos), f"\nThe secret launch code is {code}.\n")
    return " ".join(w), code


@pytest.mark.skipif(os.environ.get("QWEN38_LONG") != "1", reason="set QWEN38_LONG=1 for the long-context tests")
class TestQwen38LongContext:
    @pytest.fixture(scope="class")
    def long_llm(self):
        yield from _long_engine(LONG_SERVE_ARGS, LONG_ENV, model=MODEL_PATH)

    @pytest.mark.parametrize("words,pos", NEEDLES)
    def test_long_needle(self, long_llm, words, pos):
        """A code in a docs haystack (about 3K to 34K tokens): cold and cached (prefix cache) answers are equal and
        hold the code."""
        text, code = _needle(words, pos)
        q = (text + "\n\nQ: What is the secret launch code in the text above?\n\nA: " + NO_THINK
             + " The secret launch code is")
        cold, cached = greedy(long_llm, [q], n=12)[0], greedy(long_llm, [q], n=12)[0]
        print(f"needle {words} words at {pos}: want {code} cold {cold!r} cached {cached!r}")
        assert code in cold and cold == cached

    def test_long_gsm8k(self, long_llm):
        test_gsm8k(long_llm)


# ── Qwen4-35B-A3B at long context (TP=8, MTP 2, max_model_len 49152, 2 requests) ──────────────────────────────────────
# The README's TP=8 long-context configuration of this checkpoint. Block size 512: the decode context buckets are
# multiples of it (see the README). The KV cache share 0.24 holds two requests of 49,152 tokens.
QWEN4_LONG_SERVE_ARGS = dict(
    tensor_parallel_size=8,
    max_model_len=49152,
    max_num_batched_tokens=1024,
    max_num_seqs=2,
    block_size=512,
    gpu_memory_utilization=0.92,
    enable_prefix_caching=True,
    async_scheduling=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    additional_config={"neuron_config": {"num_batched_tokens_buckets": [1024],
                                         "decode_context_length_buckets": [8192, 20480, 32768]}},
)
QWEN4_LONG_ENV = {"VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": "0.24", "NEURON_RT_IO_RING_CACHE_SIZE": "16"}


def _qwen4_needle_ids(tok, words, pos):
    text, code = _needle(words, pos)
    content = text + "\n\nWhat is the secret launch code in the text above? Reply with the number only."
    return _chat_ids(tok, [{"role": "user", "content": content}]), code


@pytest.mark.skipif(not QWEN4_MODEL_PATH or os.environ.get("QWEN4_LONG") != "1",
                    reason="set QWEN4_LONG=1 and QWEN4_MODEL_PATH for the Qwen4-35B-A3B long-context tests")
class TestQwen4LongContext:
    @pytest.fixture(scope="class")
    def qwen4_long(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(QWEN4_MODEL_PATH, trust_remote_code=True)
        for llm in _long_engine(QWEN4_LONG_SERVE_ARGS, QWEN4_LONG_ENV, model=QWEN4_MODEL_PATH, trust_remote_code=True):
            yield llm, tok

    @pytest.mark.parametrize("words,pos", NEEDLES)
    def test_qwen4_long_needle(self, qwen4_long, words, pos):
        """Cold and cached (prefix cache) answers are equal and hold the code."""
        llm, tok = qwen4_long
        ids, code = _qwen4_needle_ids(tok, words, pos)
        cold, cached = _greedy_ids(llm, [ids], 16)[0], _greedy_ids(llm, [ids], 16)[0]
        print(f"qwen4 needle {words} words at {pos}: want {code} len {len(ids)} cold {cold!r} cached {cached!r}")
        assert code in cold and cold == cached

    def test_qwen4_long_two_requests(self, qwen4_long):
        """Two long requests in one batch (two KV cache requests of the configuration): each answer holds its code."""
        llm, tok = qwen4_long
        pairs = [_qwen4_needle_ids(tok, 9000, 0.1), _qwen4_needle_ids(tok, 24000, 0.5)]
        outs = _greedy_ids(llm, [ids for ids, _ in pairs], 16)
        print(f"qwen4 two requests: want {[c for _, c in pairs]} got {outs!r}")
        assert all(code in out for (_, code), out in zip(pairs, outs))

    def test_qwen4_long_gsm8k(self, qwen4_long):
        _qwen4_gsm8k(*qwen4_long)
