# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the MiMo-V2.5 contrib model, served through vLLM on Neuron.

Both tests serve ``MiMoV2ForCausalLM`` at TP=64 / EP=64 on one trn2.48xlarge
(LNC=2, 64 logical cores). The model is registered here (Option 1 in
``contrib/README.md``): the installed ``mimo_v2_5`` package if present, else this
folder's ``src/``.

* ``test_model_accuracy`` (MiMo-V2.5) compares per-token logits against a
  HuggingFace reference. The reference pass runs on the host (~1.25 TB of RAM for
  the FP32 pass) and is cached after the first run. If transformers refuses to
  dequantize the FP8 checkpoint on CPU, point ``MIMO_V2_5_REFERENCE_CHECKPOINT``
  at a BF16 re-export.
* ``test_model_greedy_smoke`` (any variant: V2.5, V2.5-Pro, V2.6-Flash-RL,
  V2.6-Pro-RL) checks that greedy answers to factual questions are right, not
  degenerate, and identical across two passes. It is the check for Pro-sized
  checkpoints, whose FP32 reference does not fit in host RAM.

    MIMO_V2_5_CHECKPOINT=/path/to/checkpoint \\
    pytest contrib/models/mimo_v2_5/test/integration/test_model.py -v -s --timeout=10800
"""

import importlib.util
import os
import sys

import pytest
import torch

MODEL_PATH = os.environ.get("MIMO_V2_5_CHECKPOINT", "XiaomiMiMo/MiMo-V2.5")
REFERENCE_PATH = os.environ.get("MIMO_V2_5_REFERENCE_CHECKPOINT", MODEL_PATH)

TENSOR_PARALLEL_SIZE = 64
EP_DEGREE = 64

PROMPTS = ["The capital of France is", "def fibonacci(n):"]
OUTPUT_LENGTH = 16
# The template's bf16 starting point; not tuned for this model.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# (prompt, substring the greedy answer must contain). Question/answer form, so
# the answer comes first.
SMOKE_PROMPTS = [
    ("Question: What is the capital of France?\nAnswer:", "paris"),
    ("Question: What is the capital of Japan?\nAnswer:", "tokyo"),
    ("Question: Water is made of hydrogen and which other element?\nAnswer:", "oxygen"),
]

_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")

torch.manual_seed(42)


def register_mimo_v2_5() -> None:
    """Register MiMoV2ForCausalLM with vLLM before ``LLM(...)`` is built."""
    if "mimo_v2_5" not in sys.modules:
        try:
            import mimo_v2_5  # noqa: F401  (installed package)
        except ImportError:
            spec = importlib.util.spec_from_file_location(
                "mimo_v2_5",
                os.path.join(_SRC_DIR, "__init__.py"),
                submodule_search_locations=[_SRC_DIR],
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules["mimo_v2_5"] = module
            spec.loader.exec_module(module)

    from vllm import ModelRegistry

    from mimo_v2_5 import ARCHITECTURE, MiMoV2ForCausalLM

    ModelRegistry.register_model(ARCHITECTURE, MiMoV2ForCausalLM)


def _text_only_overrides(config):
    """Drop ``quantization_config`` (vLLM would derive quantization="fp8", which
    the Neuron platform rejects) and ``vision_config`` (vLLM would rewrite the
    architecture to ``MiMoV2OmniForCausalLM``)."""
    for key in ("quantization_config", "vision_config"):
        if hasattr(config, key):
            delattr(config, key)
    return config


def _build_llm(batch_size: int, seq_len: int, **kwargs):
    register_mimo_v2_5()
    from vllm import LLM

    return LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
        trust_remote_code=True,
        hf_overrides=_text_only_overrides,
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        enable_prefix_caching=False,
        # One KV buffer per layer; see MiMoV2ForCausalLM.bind_kv_cache.
        disable_hybrid_kv_cache_manager=True,
        additional_config={
            "logical_nc_config": 2,
            "neuron_config": {
                "quantization": "bf16",
                "ep_degree": EP_DEGREE,
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
        **kwargs,
    )


def _reference_loader(model_checkpoint, dtype, config=None):
    # MiMo's attention sink column has no SDPA form: fall back to eager.
    from vllm_neuron.accuracy import init_hf_model

    return init_hf_model(
        model_checkpoint, dtype, config=config, eager_attn_fallback=True
    )


@pytest.mark.integration
@pytest.mark.parametrize("batch_size, seq_len", [(1, 1024)])
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    model_config = AutoConfig.from_pretrained(REFERENCE_PATH, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    goldens = get_cached_reference_goldens(
        model_id="XiaomiMiMo/MiMo-V2.5",
        model_checkpoint=REFERENCE_PATH,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        model_loader=_reference_loader,
    )

    # Full-vocabulary raw logits, synchronous scheduling: required by the
    # logit validation, not tuning.
    llm = _build_llm(
        batch_size,
        seq_len,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
    )
    try:
        result = multi_prompt_logit_validation(
            prompts_input_ids=[
                [list(ids) for ids in prompt] for prompt in goldens["input_ids"]
            ],
            generate_fn=create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH),
            prompts_expected_logits=goldens["dtype_logits"],
            prompts_baseline_logits=goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, f"Logit validation failed: {batch_size=}, {seq_len=}"
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.mark.integration
def test_model_greedy_smoke() -> None:
    from vllm import SamplingParams

    llm = _build_llm(batch_size=1, seq_len=1024)
    try:
        params = SamplingParams(temperature=0.0, max_tokens=32)
        prompts = [p for p, _ in SMOKE_PROMPTS]
        first = llm.generate(prompts, params)
        second = llm.generate(prompts, params)

        failures = []
        for (prompt, expected), a, b in zip(SMOKE_PROMPTS, first, second):
            text, ids = a.outputs[0].text, list(a.outputs[0].token_ids)
            print(f"{prompt!r} -> {text!r}")
            if expected not in text.lower():
                failures.append(f"{prompt!r}: {expected!r} not in {text!r}")
            if len(set(ids)) <= 1:
                failures.append(f"{prompt!r}: degenerate output {ids}")
            if ids != list(b.outputs[0].token_ids):
                failures.append(f"{prompt!r}: two greedy passes differ")
        assert not failures, "\n".join(failures)
    finally:
        llm.llm_engine.engine_core.shutdown()
