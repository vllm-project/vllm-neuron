# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""End-to-end tests for GPT-2 in CPU mode.

Each test runs the full vLLM pipeline on CPU at TP 2: registration, model
build, weight loading (FP32 checkpoint to BF16), prefill, decode, on-device
greedy sampling and the raw-logit return. HF ``GPT2LMHeadModel`` gives the
independent reference.

1. ``test_tiny_tp2_logits_match_hf``: a random-weight tiny GPT-2
   (``gpt2_test_utils.TINY``) that keeps the GPT-2 code paths: the fused
   Q|K|V with a bias, multi-head attention with 4 KV heads on each rank (so
   ``NF.attention_decode`` builds the per-head block table of the kernel), the
   V-bias term after the output projection, the non-gated tanh-GELU MLP with
   biases, LayerNorm with a bias, the learned position table and the tied LM
   head with a padded vocabulary (1000 ids, 1024 columns). It runs once
   through the NKI kernels in the simulator (``NKI_SIMULATOR=1``, the device
   code path) and once through the torch fallbacks of the plugin
   (``NKI_SIMULATOR=0``).
2. ``test_real_shape_layer_tp2_nki``: one random-weight layer at the shapes of
   ``openai-community/gpt2`` (hidden size 768, 12 heads of 64, MLP size 3072,
   vocabulary 50,257 padded to 50,304 columns) through the NKI kernels in the
   simulator. The test replaces each torch fallback of the plugin's fused
   kernels with an error, so it fails if a kernel call falls back.
3. ``test_checkpoint_tp2_batch2_logits_match_hf``: the pinned
   ``openai-community/gpt2`` checkpoint through the torch fallbacks, with the
   two prompts of the integration test in one batch of 2.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). On every vocabulary id, the error of vLLM against FP32 must
be at most 5x the BF16 reference error. The BF16 reference error has a floor
of 1% of the largest FP32 logit, which is about one BF16 ULP at the logit
scale.

The tests register the contrib architecture with vLLM's ``ModelRegistry``
before they build the engine (contrib/README.md, option 1). vLLM 0.32 ships
its own ``GPT2LMHeadModel``, so this replaces that entry. The engine core runs
in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gpt2/test/unit/test_e2e_cpu.py -v
"""

import contextlib
import importlib

import pytest
import torch

from vllm_neuron import envs

from gpt2_test_utils import (
    CPU_ENGINE_ENV,
    TINY,
    cpu_llm,
    get_checkpoint_dir,
    hf_logits,
    save_tiny_checkpoint,
    scoped_env,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# 37 prompt tokens: the prefill crosses a 32-token KV block, so the decode
# steps read two blocks.
TINY_PROMPT = list(range(3, 40))
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# The shapes of openai-community/gpt2, with one layer.
REAL_SHAPE = {
    "vocab_size": 50257,
    "n_positions": 1024,
    "n_embd": 768,
    "n_layer": 1,
    "n_head": 12,
    "activation_function": "gelu_new",
    "layer_norm_epsilon": 1e-5,
}

# The two prompts of the integration test.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@contextlib.contextmanager
def _no_torch_fallback():
    """Replace each torch fallback of the fused kernels with an error.

    The TP workers are forked from this process, so they inherit the
    replacement. The original functions come back at exit.
    """
    # ``vllm_neuron.functional`` exports functions with the names of some of
    # these modules, so take the modules from importlib, not from attributes.
    targets = [
        ("vllm_neuron.functional.mlp", "_torch_mlp_impl"),
        ("vllm_neuron.functional.attention.o_proj", "_torch_o_proj_impl"),
        ("vllm_neuron.functional.attention.qkv", "_torch_qkv_impl"),
        ("vllm_neuron.functional.attention.attention_cte", "_torch_attention_impl"),
        (
            "vllm_neuron.functional.attention.attention_decode",
            "_torch_attention_decode_impl",
        ),
    ]
    saved = []
    for module_name, name in targets:
        mod = importlib.import_module(module_name)
        saved.append((mod, name, getattr(mod, name)))

    def _fail(name):
        def fn(*args, **kwargs):
            raise AssertionError(f"{name} ran: a fused kernel fell back to torch.")

        return fn

    for mod, name, _ in saved:
        setattr(mod, name, _fail(name))
    try:
        yield
    finally:
        for mod, name, fn in saved:
            setattr(mod, name, fn)


def _check_logits(model_dir, prompt_ids, completion, vocab_size):
    """Check the vLLM raw logits of one completion against HF (teacher forced)."""
    tokens = list(completion.token_ids)
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    # Row i of the HF logits selects generated token i.
    start = len(prompt_ids) - 1
    ids = list(prompt_ids) + tokens
    ref_fp32 = hf_logits(model_dir, ids, torch.float32)[start:-1]
    ref_bf16 = hf_logits(model_dir, ids, torch.bfloat16)[start:-1]

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        assert sorted(step_logprobs) == list(range(vocab_size)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not the "
            f"{vocab_size} of the vocabulary. Check max_logprobs=-1 and the "
            "padding columns of the LM head."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in range(vocab_size)])
        fp32 = ref_fp32[step]
        bf16 = ref_bf16[step]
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
        top2 = torch.topk(fp32, 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )


def _generate(model_dir, prompts_ids, max_tokens, vocab_size, **llm_kwargs):
    from vllm import SamplingParams

    with cpu_llm(
        model_dir,
        max_model_len=128,
        max_num_seqs=len(prompts_ids),
        num_gpu_blocks_override=64,
        **llm_kwargs,
    ) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts_ids],
            SamplingParams(
                temperature=0.0,
                max_tokens=max_tokens,
                ignore_eos=True,
                logprobs=vocab_size,
            ),
        )
    assert len(outputs) == len(prompts_ids)
    for output in outputs:
        assert len(output.outputs[0].token_ids) == max_tokens
    return outputs


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_gpt2_e2e")))


@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tiny_tp2_logits_match_hf(tiny_checkpoint, nki_simulator):
    """The tiny model's raw logits of every vocabulary id match the HF reference."""
    with scoped_env({**CPU_ENGINE_ENV, "NKI_SIMULATOR": nki_simulator}):
        outputs = _generate(
            tiny_checkpoint,
            [TINY_PROMPT],
            max_tokens=4,
            vocab_size=TINY["vocab_size"],
            skip_tokenizer_init=True,
        )
    _check_logits(
        tiny_checkpoint, TINY_PROMPT, outputs[0].outputs[0], TINY["vocab_size"]
    )


def test_real_shape_layer_tp2_nki(tmp_path):
    """One layer at the GPT-2 shapes runs every fused kernel and matches HF."""
    model_dir = save_tiny_checkpoint(str(tmp_path), config_overrides=REAL_SHAPE)
    vocab_size = REAL_SHAPE["vocab_size"]
    with scoped_env({**CPU_ENGINE_ENV, "NKI_SIMULATOR": "1"}), _no_torch_fallback():
        outputs = _generate(
            model_dir,
            [TINY_PROMPT],
            max_tokens=3,
            vocab_size=vocab_size,
            skip_tokenizer_init=True,
        )
    _check_logits(model_dir, TINY_PROMPT, outputs[0].outputs[0], vocab_size)


def test_checkpoint_tp2_batch2_logits_match_hf():
    """The pinned checkpoint, with both integration prompts in one batch, matches HF."""
    from transformers import AutoTokenizer

    checkpoint = get_checkpoint_dir()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]
    assert [len(ids) for ids in prompts_ids] == [6, 11]
    vocab_size = tokenizer.vocab_size
    with scoped_env({**CPU_ENGINE_ENV, "NKI_SIMULATOR": "0"}):
        outputs = _generate(
            checkpoint, prompts_ids, max_tokens=8, vocab_size=vocab_size
        )
    for ids, output in zip(prompts_ids, outputs):
        _check_logits(checkpoint, ids, output.outputs[0], vocab_size)
