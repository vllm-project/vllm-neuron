# SPDX-License-Identifier: Apache-2.0
"""``kimi_k3_test_utils.full_vocab_generate_fn`` at the model-length limit.

After a divergence, ``multi_prompt_logit_validation`` re-prompts with the prompt
plus the expected tokens so far. When the prompt plus the output length fills the
model length (the Kimi-K3.1 sparse case: 4,080 + 16 = 4,096), the re-prompt leaves
fewer positions than the output length; ``generate_fn`` must ask for what fits and
still reject any other shortfall. A fake ``LLM`` stands in for vLLM; CPU only.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kimi_k3_test_utils as ref

VOCAB = 1024  # > the largest top-K (1000) of the default tolerances
PROMPT_LEN = 8
OUTPUT_LEN = 16


class _FakeLLM:
    """Greedy "model" over a fixed logit table: row ``j`` scores generated token ``j``.

    ``short_by`` returns that many fewer steps than requested (a real shortfall).
    """

    def __init__(self, logits: torch.Tensor, max_model_len: int, short_by: int = 0):
        self.logits, self.short_by = logits, short_by
        self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len))
        self.max_tokens = []

    def generate(self, prompts, params):
        self.max_tokens.append(params.max_tokens)
        outs = []
        for p in prompts:
            start = len(p["prompt_token_ids"]) - PROMPT_LEN  # generated tokens already in the input
            n = params.max_tokens - self.short_by
            rows = self.logits[start : start + n]
            logprobs = [{t: SimpleNamespace(logprob=float(r[t])) for t in range(VOCAB)} for r in rows]
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(
                logprobs=logprobs, token_ids=[int(r.argmax()) for r in rows])]))
        return outs


def _tables():
    """Expected logits ``[OUTPUT_LEN, 1, VOCAB]`` and device logits that diverge only at token 14.

    The re-prompt after a divergence at token ``d`` holds the expected tokens 0..d,
    so at ``d`` = 14 it leaves one position when prompt + output == max_model_len.
    """
    torch.manual_seed(0)
    expected = torch.randn(OUTPUT_LEN, 1, VOCAB)
    device = expected[:, 0].clone()
    row = device[OUTPUT_LEN - 2]
    top2 = row.topk(2).indices
    row[top2[1]] = row[top2[0]] + 1.0  # another argmax at token 14
    return expected, device


def test_reprompt_at_model_length_limit():
    """Divergence at token 14 with prompt + output == max_model_len: the re-prompt asks for 1 token."""
    from vllm_neuron.accuracy import multi_prompt_logit_validation

    expected, device = _tables()
    llm = _FakeLLM(device, max_model_len=PROMPT_LEN + OUTPUT_LEN)
    gen = ref.full_vocab_generate_fn(llm, OUTPUT_LEN, VOCAB)
    multi_prompt_logit_validation(
        prompts_input_ids=[[list(range(PROMPT_LEN))]],
        generate_fn=gen,
        prompts_expected_logits=[expected],
        colorize=False,
    )
    assert llm.max_tokens == [OUTPUT_LEN, 1]


def test_shortfall_still_raises():
    """A call that returns fewer steps than it asked for still fails."""
    _, device = _tables()
    llm = _FakeLLM(device, max_model_len=PROMPT_LEN + OUTPUT_LEN, short_by=1)
    gen = ref.full_vocab_generate_fn(llm, OUTPUT_LEN, VOCAB)
    with pytest.raises(RuntimeError, match="returned 15 logprob steps, expected 16"):
        gen([list(range(PROMPT_LEN))])


def test_no_room_raises():
    """An input that fills the model length leaves no step to generate."""
    _, device = _tables()
    llm = _FakeLLM(device, max_model_len=PROMPT_LEN)
    gen = ref.full_vocab_generate_fn(llm, OUTPUT_LEN, VOCAB)
    with pytest.raises(RuntimeError, match="leaves no position"):
        gen([list(range(PROMPT_LEN))])
