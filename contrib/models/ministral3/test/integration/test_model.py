# SPDX-License-Identifier: Apache-2.0
"""Integration test for Ministral 3: serve it through vLLM on Neuron and validate the logits against HuggingFace.

Uses the ``vllm_neuron.accuracy`` logit-validation API (see ``contrib/models/template/test/integration``): per-token
logits of the Neuron model against an FP32 HuggingFace golden and a same-dtype pass teacher-forced on it.

The contrib model registers itself through its ``vllm.general_plugins`` entry point, so install it first:

    pip install -e contrib/models/ministral3
    MINISTRAL3_MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16 \
        pytest contrib/models/ministral3/test/integration/test_model.py -v -s --timeout=7200

``MINISTRAL3_MODEL`` takes a local directory or a Hugging Face model id. ``MINISTRAL3_TP`` sets the tensor
parallel size (default 4, one Trn2 device at LNC=2).

The long-context case (``seq_len`` 20480 > ``original_max_position_embeddings`` 16384) runs the Llama 4 query
scaling (the fused decode kernel with ``q_scale``) on a prompt that crosses the 16k boundary.
"""

import os

import pytest
import torch

MODEL_PATH = os.environ.get("MINISTRAL3_MODEL", "mistralai/Ministral-3-8B-Instruct-2512-BF16")
TP = int(os.environ.get("MINISTRAL3_TP", "4"))

PROMPTS = [
    "The capital of France is",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences why the sky is blue.",
]
OUTPUT_LENGTH = 16

# The argmax (divergence) lower bound stays strict: a divergence is a real correctness issue. The per-K upper bounds
# are the bf16 dense-golden convention of the template.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

torch.manual_seed(42)


def _long_prompt(tokenizer, target_tokens: int) -> str:
    """A prompt of about ``target_tokens`` tokens that ends with a question about its start."""
    filler = "The quick brown fox jumps over the lazy dog. "
    n = max(1, target_tokens // max(1, len(tokenizer(filler)["input_ids"])))
    return "The secret word is 'orchid'. " + filler * n + "What is the secret word? The secret word is"


@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
        (1, 20480),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    model_config = AutoConfig.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS if seq_len <= 16384 else [_long_prompt(tokenizer, seq_len - OUTPUT_LENGTH - 512)]
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_PATH,
        model_checkpoint=MODEL_PATH,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
    )

    # Required by logit validation (see the template): max_logprobs=-1, logprobs_mode="raw_logits",
    # async_scheduling=False, greedy on-device sampling.
    # --config-format auto resolves to the HF config.json for this repository (the plugin does it).
    llm = LLM(
        model=MODEL_PATH,
        tokenizer_mode="mistral",
        language_model_only=True,
        tensor_parallel_size=TP,
        max_model_len=seq_len,
        max_num_batched_tokens=min(seq_len, 8192),
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [min(seq_len, 8192)],
                "num_seqs_buckets": [batch_size],
            }
        },
    )
    try:
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
        prompts_input_ids = [[list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]]
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, f"Logit validation failed for {batch_size=}, {seq_len=}"
    finally:
        llm.llm_engine.engine_core.shutdown()
