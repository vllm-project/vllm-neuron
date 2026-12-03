# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the IQuest Loop Coder implementation through vLLM, in CPU mode.

The test builds a two-layer random-weight checkpoint with the HF key names and
the remote config code of the pinned revision. It runs the whole vLLM pipeline
at TP 2: config resolution with ``trust_remote_code``, registration, model
build, weight loading with the padded head loaders, prefill, decode with the
in-kernel KV cache updates, both loops, the loop-1 window and both KV caches,
on-device greedy sampling and the full-vocabulary raw logits.

The geometry has 6 query heads and 2 KV heads of head_dim 128: at TP 2 each
rank has one KV head and 3 real query heads, padded to 4 (the 40B model at
TP 8 has 5, padded to 6). The window is 8 tokens, and the prompts have 40 and
33 tokens, so the window is in effect in prefill and in decode.

The reference in ``loopcoder_reference.py`` reads the same checkpoint. It is
teacher-forced on the vLLM tokens in FP32 and in BF16, and
``assert_close_three_way`` compares the vLLM logits with both. The batch-2
case runs both prompts in one engine, so the decode steps run as a batch of
two sequences at different positions.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the ``ModelRegistry`` registration
below is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/iquestloopcoder/test/unit/test_tiny_iquestloopcoder_e2e.py -v
"""

import os

import pytest
import torch

import loopcoder_reference as ref
from _local_src import src_package
from iquestloopcoder_test_utils import (
    ARCHITECTURE,
    metadata_path,
    tiny_config,
    write_tiny_checkpoint,
)

# The CPU-mode environment of this test:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the registration below is in effect there. The TP workers are still
#   separate processes, forked from this one.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP_SIZE = 2
OUTPUT_LEN = 8
MAX_MODEL_LEN = 256
PROMPT_LENS = (40, 33)
_CONFIG = tiny_config()


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment variables for the module, and restore them after."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    model_dir = str(tmp_path_factory.mktemp("tiny_iquestloopcoder"))
    write_tiny_checkpoint(model_dir, _CONFIG, remote_code_dir=metadata_path())
    return model_dir


def _prompts() -> list[list[int]]:
    gen = torch.Generator().manual_seed(42)
    return [
        torch.randint(3, _CONFIG["vocab_size"], (n,), generator=gen).tolist()
        for n in PROMPT_LENS
    ]


def _run_vllm(model_dir: str, prompts: list[list[int]]):
    """Return ``[(logits [OUTPUT_LEN, V], tokens)]`` for each prompt."""
    from vllm import LLM, ModelRegistry, SamplingParams

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    vocab = _CONFIG["vocab_size"]
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=len(prompts),
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=128,
        tensor_parallel_size=TP_SIZE,
        enforce_eager=True,
        # The V1 runner drops the logprobs under async scheduling.
        async_scheduling=False,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [128, MAX_MODEL_LEN],
                "num_seqs_buckets": [len(prompts)],
            }
        },
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                temperature=0.0, max_tokens=OUTPUT_LEN, logprobs=vocab, ignore_eos=True
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    results = []
    for output in outputs:
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == OUTPUT_LEN, f"vLLM emitted {len(tokens)} tokens"
        assert completion.logprobs, (
            "vLLM returned no logprobs. Disable async scheduling to get the raw logits."
        )
        assert len(completion.logprobs) == OUTPUT_LEN
        rows = []
        for step in completion.logprobs:
            assert len(step) == vocab
            row = torch.full((vocab,), -float("inf"))
            for token_id, lp in step.items():
                row[token_id] = lp.logprob
            rows.append(row)
        logits = torch.stack(rows)
        assert torch.isfinite(logits).all(), (
            "vLLM did not return a raw logit for each id"
        )
        results.append((logits, tokens))
    return results


def _teacher_forced(model, prompt: list[int], tokens: list[int]) -> torch.Tensor:
    """Reference logits ``[OUTPUT_LEN, V]`` (FP32) along the vLLM tokens."""
    cache = ref.LoopCoderCache()
    out = model(torch.tensor([prompt]), past_key_values=cache)
    rows = []
    for step in range(OUTPUT_LEN):
        rows.append(out.logits[0, -1].float())
        if step + 1 < OUTPUT_LEN:
            out = model(torch.tensor([[tokens[step]]]), past_key_values=cache)
    return torch.stack(rows)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_tiny_logits_tp2(tiny_checkpoint, batch_size: int):
    """TP 2: the vLLM logits match the reference, teacher-forced on the vLLM tokens."""
    from vllm_neuron.accuracy.testing import assert_close_three_way

    prompts = _prompts()[:batch_size]
    results = _run_vllm(tiny_checkpoint, prompts)
    fp32_model = ref.loopcoder_reference_loader(tiny_checkpoint, torch.float32)
    bf16_model = ref.loopcoder_reference_loader(tiny_checkpoint, torch.bfloat16)
    for i, (prompt, (actual, tokens)) in enumerate(zip(prompts, results)):
        fp32 = _teacher_forced(fp32_model, prompt, tokens)
        bf16 = _teacher_forced(bf16_model, prompt, tokens)
        assert_close_three_way(
            fp32, bf16, actual, name=f"tiny_logits_tp2/batch{batch_size}/prompt{i}"
        )
