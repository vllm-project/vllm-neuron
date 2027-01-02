# SPDX-License-Identifier: Apache-2.0
"""Accuracy of the language model, served through vLLM on Neuron.

vLLM uses the built-in ``LlamaForCausalLM``. The test compares its logits with an FP32
reference and a BF16 reference, both from Hugging Face Transformers on the CPU.

The repo helpers take text prompts and ask for ``tokenizer.vocab_size`` logits. Here a
prompt has special tokens, and that number (128,000) leaves out the audio tokens, so
the test has its own reference and generate function.

    INDIC_SPEAK_PATH=/path/to/checkpoint pytest \
        contrib/models/indic_speak/test/integration/test_model.py -v -s
"""

import os

import pytest
import torch
from indic_speak_neuron import AudioTokens, build_prompt

MODEL_PATH = os.environ.get("INDIC_SPEAK_PATH", "bodhan-ai/indic-speak")
CASES = [
    ("नमस्ते, मैं आपकी कैसे मदद कर सकती हूँ?", "Kavya"),
    ("வணக்கம், நான் உங்களுக்கு எப்படி உதவலாம்?", "Anitha"),
    ("Your order will arrive by five thirty tomorrow evening.", "Amit"),
]
OUTPUT_LENGTH = 16
# If NEURON_VISIBLE_DEVICES is set, it must name exactly this many cores.
TENSOR_PARALLEL_SIZE = 8
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}


@pytest.fixture(scope="module")
def reference():
    """Prompts, FP32 logits and BF16 logits along the FP32 greedy tokens."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    ids = AudioTokens.from_tokenizer(tokenizer)
    prompts = [build_prompt(tokenizer, ids, text, speaker) for text, speaker in CASES]
    tokens, logits = [], {}
    for dtype in (torch.float32, torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=dtype).eval()
        logits[dtype] = []
        for i, prompt in enumerate(prompts):
            with torch.no_grad():
                if dtype == torch.float32:
                    out = model.generate(
                        torch.tensor([prompt]),
                        max_new_tokens=OUTPUT_LENGTH,
                        min_new_tokens=OUTPUT_LENGTH,
                        do_sample=False,
                    )
                    tokens.append(out[0].tolist())
                rows = model(
                    torch.tensor([tokens[i][:-1]]), logits_to_keep=OUTPUT_LENGTH
                ).logits
            logits[dtype].append(rows[0, :, None].float())
        del model
    return prompts, logits[torch.float32], logits[torch.bfloat16]


@pytest.mark.integration
@pytest.mark.parametrize("batch_size", [1, 4])
def test_model_accuracy(reference, batch_size):
    from vllm import LLM, SamplingParams, TokensPrompt

    from vllm_neuron.accuracy import multi_prompt_logit_validation

    prompts, fp32, bf16 = reference
    vocab_size = fp32[0].shape[-1]
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": 2,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [2048],
                "num_seqs_buckets": [batch_size],
            },
        },
    )

    def generate(input_ids):
        params = SamplingParams(
            temperature=0,
            max_tokens=OUTPUT_LENGTH,
            logprobs=vocab_size,
            ignore_eos=True,
            detokenize=False,
        )
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=list(x)) for x in input_ids], params
        )
        logits = torch.full((OUTPUT_LENGTH, len(outputs), vocab_size), float("nan"))
        for row, output in enumerate(outputs):
            for step, values in enumerate(output.outputs[0].logprobs):
                logits[step, row, list(values)] = torch.tensor(
                    [x.logprob for x in values.values()]
                )
        assert not logits.isnan().any(), (
            "the engine did not return the whole vocabulary"
        )
        return logits, torch.tensor([list(o.outputs[0].token_ids) for o in outputs])

    result = multi_prompt_logit_validation(
        prompts_input_ids=[[prompt] for prompt in prompts],
        generate_fn=generate,
        prompts_expected_logits=bf16,
        prompts_baseline_logits=fp32,
        replicate_to_batch_size=batch_size,
        tol_map=TOL_MAP,
    )
    llm.llm_engine.engine_core.shutdown()
    assert result.passed
