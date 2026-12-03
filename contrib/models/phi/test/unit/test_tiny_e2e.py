# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for Phi in CPU mode against the HF reference.

The test builds a random-weight Phi checkpoint with the per-head geometry of
microsoft/phi-2 (head_dim 80, rotary_dim 32, MHA) and stores it in float16,
the dtype of microsoft/phi-2, so the float16 to bfloat16 cast of the loader is
covered too. It runs the full vLLM pipeline (registration, load, prefill,
decode, on-device greedy sampling and the raw-logit return) on CPU at TP 2
with two prompts in one batch. It then compares the raw logits of each
generated step with an independent float32 HF ``PhiForCausalLM`` forward over
the same tokens (teacher forcing).

This test is a CPU check, not device coverage. CPU mode selects the torch
path of each operator, and decode attention runs in
``PhiAttention._forward_decode_torch``.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine. vLLM ships its own ``PhiForCausalLM``, so this
replaces the built-in entry. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the workers are forked from it, so
the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/phi/test/unit/test_tiny_e2e.py -v
"""

import os

import pytest
import torch

from vllm_neuron import envs

from phi_test_utils import (
    ARCHITECTURE,
    TINY_OVERRIDES,
    TINY_TP,
    make_tiny_checkpoint,
    src_package,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the V1 engine core subprocess hangs in
#   CPU mode. In-process mode prevents this. TP workers still start safely.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
NUM_GENERATED = 4
MAX_MODEL_LEN = 256
# A 37-token prompt and an 11-token prompt, decoded together.
PROMPT_TOKENS = [list(range(3, 40)), [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]]


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_phi_dir(tmp_path_factory) -> str:
    """Save a random-weight float16 tiny Phi checkpoint one time."""
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_phi_e2e")), TINY_OVERRIDES
    )


def _hf_reference_logits(model_dir: str, token_ids: list[int]) -> torch.Tensor:
    """Return the float32 HF logits for each position of ``token_ids``."""
    from transformers import PhiForCausalLM as HFPhiForCausalLM

    model = HFPhiForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor([token_ids], dtype=torch.long))
    return out.logits[0].float()


@pytest.mark.usefixtures("dist_cleanup")
def test_tiny_phi_tp2_logits_match_hf(tiny_phi_dir):
    """Prefill and decode logits at TP 2 agree with the float32 HF model."""
    from vllm import LLM, ModelRegistry, SamplingParams

    # Pass the class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, src_package().PhiForCausalLM)
    llm = LLM(
        model=tiny_phi_dir,
        dtype="bfloat16",
        max_num_seqs=len(PROMPT_TOKENS),
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=TINY_TP,
        distributed_executor_backend="mp",
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [len(PROMPT_TOKENS)],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt} for prompt in PROMPT_TOKENS],
            SamplingParams(
                temperature=0.0,
                max_tokens=NUM_GENERATED,
                ignore_eos=True,
                logprobs=VOCAB_SIZE,
            ),
            use_tqdm=False,
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    assert len(outputs) == len(PROMPT_TOKENS)
    for prompt, output in zip(PROMPT_TOKENS, outputs):
        completion = output.outputs[0]
        generated = list(completion.token_ids)
        assert len(generated) == NUM_GENERATED
        assert completion.logprobs is not None
        assert len(completion.logprobs) == NUM_GENERATED

        # Teacher-forced HF forward over the prompt and the generated tokens.
        # Position len(prompt) - 1 + i predicts generated token i.
        ref = _hf_reference_logits(tiny_phi_dir, prompt + generated[:-1])
        for step, logprob_dict in enumerate(completion.logprobs):
            assert sorted(logprob_dict) == list(range(VOCAB_SIZE)), (
                f"Step {step}: vLLM returned {len(logprob_dict)} logits, not all "
                f"{VOCAB_SIZE}. Check max_logprobs=-1."
            )
            actual = torch.tensor([logprob_dict[i].logprob for i in range(VOCAB_SIZE)])
            assert torch.isfinite(actual).all(), f"Step {step}: non-finite logits."
            expected = ref[len(prompt) - 1 + step]
            # The greedy token is the argmax of the HF logits.
            assert generated[step] == int(expected.argmax()), (
                f"Step {step}: the vLLM token {generated[step]} is not the HF "
                f"argmax {int(expected.argmax())}."
            )
            cos = torch.nn.functional.cosine_similarity(actual, expected, dim=0)
            max_err = (actual - expected).abs().max()
            scale = expected.abs().max()
            print(
                f"prompt len {len(prompt)} step {step}: cos={cos:.6f} "
                f"max_err={max_err:.4f} max_logit={scale:.4f}"
            )
            assert cos > 0.999, f"Step {step}: cosine similarity {cos:.5f}."
            assert max_err <= 0.05 * scale, (
                f"Step {step}: max abs error {max_err:.4f} is larger than 5% of "
                f"the largest logit {scale:.4f}."
            )
