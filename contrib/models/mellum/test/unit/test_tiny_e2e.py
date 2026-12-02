# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of Mellum in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny Mellum
checkpoint: registration, model build, weight loading (``load_weights``),
prefill, decode and on-device sampling. The transformers
``MellumForCausalLM`` gives the independent reference. CPU mode runs the
PyTorch paths of the kernels, so this test checks the model code and the
weight layout, not the NKI kernels.

The tiny config keeps the Mellum-specific paths:

* One sliding-window layer (a 32-token window, default RoPE) and one
  full-attention layer (YaRN RoPE). The prompts have 100 and 70 tokens, so
  the prefill and every decode step of the sliding layer cross the window,
  and decode reads the block table that the model runner trims to the window.
* Per-head QK-norm before RoPE.
* A softmax router over 8 experts with top-2 and renormalization, and
  SiLU-gated experts without a shared expert.
* TP 2 with expert parallelism: 4 Q heads and 2 KV heads give 2 Q heads and
  1 KV head for each rank, and each rank holds 4 of the 8 experts. This is
  the per-rank layout of the device test (TP 16, EP 16) at a smaller size.
* LNC 2, as in serving.

The checkpoint is saved in the layout of the published checkpoint: one
``gate_proj``, ``up_proj`` and ``down_proj`` tensor for each expert.

Accuracy rule: the test feeds the vLLM tokens back into transformers in FP32
and in BF16 (teacher forcing). For each step, the largest error of the vLLM
logits against FP32 must be at most 5x the BF16 reference error. The BF16
reference error has a floor of 1% of the largest FP32 logit, which is about
one BF16 ULP at the logit scale.

A third test builds an engine whose token budget would split a prompt
without segmented prefill, and checks that the factory stops the build.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mellum/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_mellum_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mellum_test_utils")

ARCHITECTURE = utils.ARCHITECTURE

# CPU-mode engine settings:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_LOGICAL_NC_CONFIG=2: the LNC degree of the serving configuration
#   (README and integration test).
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_LOGICAL_NC_CONFIG": "2",
}

SLIDING_WINDOW = 32
NUM_EXPERTS = 8
TOP_K = 2
PROMPTS = [list(range(3, 103)), list(range(200, 270))]
MAX_TOKENS = 6
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
# A larger router weight than the transformers initializer gives clear gaps
# between the expert scores. Then BF16 rounding does not change the expert
# choice, and the three-way comparison measures the model code, not a routing
# tie.
ROUTER_SCALE = 25.0


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _tiny_config():
    from transformers import MellumConfig

    return MellumConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        norm_topk_prob=True,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        layer_types=["sliding_attention", "full_attention"],
        mlp_layer_types=["sparse", "sparse"],
        sliding_window=SLIDING_WINDOW,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 128,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.1,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
        bos_token_id=0,
        eos_token_id=28,
        pad_token_id=0,
    )


@pytest.fixture(scope="module")
def tiny_mellum_dir(tmp_path_factory):
    """Make a random-weight tiny Mellum checkpoint in BF16, one time."""
    from safetensors import safe_open
    from transformers import MellumForCausalLM

    model_dir = str(tmp_path_factory.mktemp("tiny_mellum"))
    torch.manual_seed(42)
    model = MellumForCausalLM(_tiny_config())
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Random norm weights make a wrong norm visible.
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            if name.endswith("mlp.gate.weight"):
                param.mul_(ROUTER_SCALE)
    model.to(torch.bfloat16).save_pretrained(model_dir)

    # The loader reads the per-expert layout of the published checkpoint.
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert keys == utils.checkpoint_keys(2, NUM_EXPERTS)
    return model_dir


def _make_llm(
    model_dir: str,
    tp_size: int,
    max_num_seqs: int,
    max_num_batched_tokens: int = 256,
):
    from vllm import LLM, ModelRegistry

    # vLLM maps MellumForCausalLM to its Transformers backend, so the contrib
    # class must replace that entry before the engine resolves the
    # architecture.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().MellumForCausalLM)
    return LLM(
        model=model_dir,
        max_num_seqs=max_num_seqs,
        max_model_len=256,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=32,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [max_num_seqs],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int, max_num_seqs: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir, tp_size, max_num_seqs)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompts):
    from vllm import SamplingParams

    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=TOP_LOGPROBS,
        ),
    )
    assert len(outputs) == len(prompts)
    return [o.outputs[0] for o in outputs]


def _hf_teacher_forced_logits(model_dir: str, prompt, tokens: list[int], dtype):
    from transformers import MellumForCausalLM

    model = MellumForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_completion(model_dir: str, prompt, completion):
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.bfloat16)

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
            f"prompt of {len(prompt)} tokens, step {step}: token={token} "
            f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
            f"ratio={tgt_err / base_err:.2f}"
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


def test_tp2_ep2_logits_match_hf_past_the_window(tiny_mellum_dir):
    """TP 2, EP 2, batch 1: a 100-token prompt, 3x the sliding window."""
    with _llm(tiny_mellum_dir, tp_size=2, max_num_seqs=1) as llm:
        (completion,) = _generate(llm, PROMPTS[:1])
    _check_completion(tiny_mellum_dir, PROMPTS[0], completion)


def test_tp2_ep2_batch2_logits_match_hf(tiny_mellum_dir):
    """TP 2, EP 2, batch 2: two prompts decode in one batch."""
    with _llm(tiny_mellum_dir, tp_size=2, max_num_seqs=2) as llm:
        completions = _generate(llm, PROMPTS)
    for prompt, completion in zip(PROMPTS, completions):
        _check_completion(tiny_mellum_dir, prompt, completion)


def test_engine_rejects_chunked_prefill_without_segments(tiny_mellum_dir):
    """The factory stops a build that would split a prompt without segmented prefill.

    A token budget of 128 is below the 256-token model length, and no segment
    size is set, so segmented prefill stays off. A prompt longer than 128
    tokens would then prefill in two steps, and the second step would not
    read the tokens of the first. The check runs when the engine builds the
    model, so it also shows that the factory sees the engine's vLLM config.
    """
    with pytest.raises(Exception, match="needs segmented prefill"):
        llm = _make_llm(
            tiny_mellum_dir, tp_size=1, max_num_seqs=1, max_num_batched_tokens=128
        )
        llm.llm_engine.engine_core.shutdown()
