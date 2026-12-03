# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test for Nemotron in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint in the ``pytorch_model.bin`` format (Minitron-8B-Base has no
safetensors file): model resolution, the ``.bin`` weight load through
``src/checkpoints.py``, prefill, decode and sampling, at TP 2. The HF
``NemotronForCausalLM`` built into transformers is the independent reference.

The tiny config keeps the Nemotron-specific paths and the per-rank attention
layout of the real checkpoint at TP 8:

- LayerNorm1P with a bias, partial RoPE (``partial_rotary_factor`` 0.5 with
  ``head_dim`` 128, so rotary dim 64), the non-gated squared-ReLU MLP and an
  untied LM head. The test gives every norm weight and bias a random value, so
  a dropped (1 + weight) fold or a dropped bias changes the logits.
- 4 query heads and 2 KV heads: TP 2 gives 2 query heads and 1 KV head per
  rank (the real model at TP 8 has 6 query heads and 1 KV head per rank).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, the default ``max_linf_ratio`` of ``assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, about one
BF16 ULP at the logit scale.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine, because a contrib model is not in the plugin's
registry and vLLM maps ``NemotronForCausalLM`` to its own class. The engine
core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP
workers are forked from it, so the registration is in effect everywhere the
model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/nemotron/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from _local_src import src_package
from nemotron_test_utils import ARCHITECTURE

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

TP_SIZE = 2
NUM_LAYERS = 2
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


def _tiny_config():
    from transformers import NemotronConfig

    # Set architectures explicitly: without it, vLLM resolves the model type,
    # picks a pooling runner and converts the model to an embedding model.
    return NemotronConfig(
        architectures=[ARCHITECTURE],
        vocab_size=512,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=512,
        norm_eps=1e-5,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        hidden_act="relu2",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        dtype="bfloat16",
    )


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
def tiny_nemotron_dir(tmp_path_factory):
    """Write a random-weight tiny Nemotron checkpoint as pytorch_model.bin."""
    from transformers import NemotronForCausalLM

    model_dir = tmp_path_factory.mktemp("tiny_nemotron")
    torch.manual_seed(42)
    model = NemotronForCausalLM(_tiny_config())
    # LayerNorm1P scales by (1 + weight). Random weights and biases make the
    # test sensitive to the fold and to the bias.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(0.1 * torch.randn_like(param))
    model = model.to(torch.bfloat16)
    model.config.save_pretrained(str(model_dir))
    torch.save(model.state_dict(), model_dir / "pytorch_model.bin")
    assert not list(model_dir.glob("*.safetensors"))
    return str(model_dir)


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM maps this architecture to its own class, so the contrib class
    # must replace that entry before the engine resolves it.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=256,
        block_size=128,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128, 256],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    from transformers import NemotronForCausalLM

    model = NemotronForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_tp2_logits_match_hf(tiny_nemotron_dir):
    """TP 2: the vLLM raw logits must match the HF reference (three-way)."""
    from vllm import SamplingParams

    with _llm(tiny_nemotron_dir, tp_size=TP_SIZE) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=TOP_LOGPROBS,
            ),
        )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(tiny_nemotron_dir, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_nemotron_dir, tokens, torch.bfloat16)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert token in ids
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        fp32 = ref_fp32[step, ids]
        bf16 = ref_bf16[step, ids]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: compare with the FP32 argmax when the margin is
        # larger than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )
