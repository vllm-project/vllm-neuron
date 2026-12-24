# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests of DeepSeek-V4-Flash in CPU mode.

The tests run the full vLLM pipeline on the CPU with a random-weight tiny
checkpoint in the storage format of the real checkpoint (FP8 block weights,
FP4 routed experts, see ``dsv4f_test_utils.py``): engine start, the weight
loaders and their dequantization, prefill, decode and greedy sampling. The
reference is the HuggingFace ``DeepseekV4ForCausalLM`` with the same files,
dequantized by the HuggingFace routine (``hf_reference_model``).

The tiny model has a sliding layer, two CSA layers and one HCA layer. The
prompts have 200 tokens, so they cross the 32-token sliding window, give one
HCA entry (ratio 128) and 50 CSA entries (ratio 4), and the 8 decoded tokens
read all of them back from the KV cache.

Accuracy check: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing) and compares the full-vocabulary raw logits of every step
with ``assert_close_three_way`` (FP32 HF, BF16 HF, vLLM), with its default
bounds.

The engine runs at LNC 1 through the top-level ``logical_nc_config`` key of
``additional_config``, so the test runs the same way on any host. A trn2 host
exports its own ``NEURON_LOGICAL_NC_CONFIG`` (2 on a trn2.48xlarge), and
without the key the engine takes that degree. The NKI kernels then run in the
simulator at LNC 2, where the blockwise prefill MoE kernel transposes the
hidden states in tiles of 512 columns and reads past the 256 columns of the
tiny model. The integration test runs the full model (hidden size 4096) at
LNC 2.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the in-process registration of the
contrib class reaches every process that builds the model.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/deepseek_v4_flash/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch
from vllm import LLM, ModelRegistry, SamplingParams

from _local_src import src_package
from dsv4f_test_utils import (
    ARCHITECTURE,
    TINY_CONFIG,
    hf_reference_model,
    write_tiny_checkpoint,
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# The LNC degree of the engine (see the module docstring). The platform writes
# it into NEURON_LOGICAL_NC_CONFIG of this process, so the env fixture restores
# that variable at teardown.
LOGICAL_NC_CONFIG = 1
_LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"

MAX_MODEL_LEN = 256
BLOCK_SIZE = 32
PROMPT_TOKENS = 200
MAX_TOKENS = 8
VOCAB = TINY_CONFIG["vocab_size"]


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E tests. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in (*_ENV_OVERRIDES, _LNC_ENV)}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_dsv4f")))


def _prompts(n: int) -> list[list[int]]:
    gen = torch.Generator().manual_seed(42)
    return [
        torch.randint(2, VOCAB, (PROMPT_TOKENS,), generator=gen).tolist()
        for _ in range(n)
    ]


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int, batch: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=tp_size,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=batch,
        block_size=BLOCK_SIZE,
        num_gpu_blocks_override=batch * MAX_MODEL_LEN // BLOCK_SIZE + 1,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        # The model reads and dequantizes the FP8 and FP4 tensors itself, so
        # vLLM must not apply the checkpoint's quantization config.
        hf_overrides={"quantization_config": None},
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [batch],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm: LLM, prompts: list[list[int]]):
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=VOCAB,
            detokenize=False,
        ),
    )
    assert len(outputs) == len(prompts)
    results = []
    for out in outputs:
        completion = out.outputs[0]
        assert len(completion.token_ids) == MAX_TOKENS
        rows = []
        for step in completion.logprobs:
            assert len(step) == VOCAB
            row = torch.empty(VOCAB)
            row[torch.tensor(list(step))] = torch.tensor(
                [lp.logprob for lp in step.values()]
            )
            rows.append(row)
        results.append((list(completion.token_ids), torch.stack(rows)))
    return results


def _hf_logits(model_dir: str, prompt: list[int], tokens: list[int], dtype):
    """Return the HF logits that select each generated token (teacher forcing)."""
    model = hf_reference_model(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens[:-1]], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    return logits[len(prompt) - 1 :]


def _check(model_dir: str, prompt: list[int], tokens: list[int], got: torch.Tensor):
    from vllm_neuron.accuracy.testing import assert_close_three_way

    fp32 = _hf_logits(model_dir, prompt, tokens, torch.float32)
    bf16 = _hf_logits(model_dir, prompt, tokens, torch.bfloat16)
    assert fp32.shape == got.shape == (MAX_TOKENS, VOCAB)
    assert_close_three_way(fp32, bf16, got, name="tiny_dsv4f_logits")
    # Each greedy token must be the FP32 argmax, unless the top-2 margin of
    # FP32 is within twice the largest BF16 reference error (a near tie).
    bound = 2 * (bf16 - fp32).abs().max().item()
    for step, token in enumerate(tokens):
        top2 = torch.topk(fp32[step], 2)
        if (top2.values[0] - top2.values[1]).item() > bound:
            assert token == int(top2.indices[0]), f"step {step}: token {token}"


def test_batch_of_two_matches_hf(tiny_dir):
    """Two sequences at TP 2: one prefill per step and a batched decode."""
    prompts = _prompts(2)
    with _llm(tiny_dir, 2, batch=2) as llm:
        results = _generate(llm, prompts)
    for prompt, (tokens, got) in zip(prompts, results):
        _check(tiny_dir, prompt, tokens, got)


# TP 1 runs last: its worker runs in this process and keeps a TP group of
# size 1, which a later engine with TP 2 cannot replace.
@pytest.mark.parametrize("tp_size", [2, 1])
def test_logits_match_hf(tiny_dir, tp_size):
    """One sequence: the vLLM raw logits match HF in FP32 and BF16 (three-way)."""
    (prompt,) = _prompts(1)
    with _llm(tiny_dir, tp_size, batch=1) as llm:
        ((tokens, got),) = _generate(llm, [prompt])
    _check(tiny_dir, prompt, tokens, got)
