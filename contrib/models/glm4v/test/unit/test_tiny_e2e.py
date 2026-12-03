# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the GLM-4.6V text decoder through vLLM, in CPU mode.

The test runs the whole vLLM pipeline on CPU with a random-weight tiny
``Glm4vForConditionalGeneration`` checkpoint (a text decoder and a small
vision tower): model build, weight loading (with the RoPE row permutation,
the fused QKV bias and the fused gate/up split), prefill, decode with the
in-kernel KV cache update, and on-device greedy sampling. The HF
``Glm4vForConditionalGeneration`` from transformers, with text-only input, is
the independent reference. The vision tensors of the checkpoint are not read.

The tiny config keeps the GLM-4.6V-specific paths of GLM-4.6V-Flash:

- Q, K and V biases (random, so the bias path matters), no output bias.
- Four RMSNorms in each layer (random weights, so each norm matters).
- Partial interleaved M-RoPE (``partial_rotary_factor`` 0.5 of head_dim 128,
  ``mrope_section`` [8, 12, 12]).
- The fused ``gate_up_proj`` checkpoint tensor and an untied LM head.
- GQA with 16 query heads and 2 KV heads. At TP 4 each rank has 4 query heads
  and 1 KV head, and each KV head is replicated on 2 ranks. Each rank then has
  the attention layout of the real model at TP 8 (32 query heads, 2 KV heads):
  4 query heads and 1 KV head. The MLP shard of a rank (1712) is the one of
  the real model at TP 8.

Accuracy check: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, with a floor of 1% of the largest FP32 logit for the BF16
error (about one BF16 ULP at the logit scale).

The second test checks the HF reference path of the integration test's
goldens for this architecture: the incremental decode with the KV cache
(``generate_reference_logits``) must give the logits of one full forward.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the ``ModelRegistry`` registration
below is in effect everywhere the model is built. vLLM ships its own class for
``Glm4vForConditionalGeneration``, and the registration replaces it.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/glm4v/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_glm4v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("glm4v_test_utils")

# The environment of the plugin's CPU-mode tests:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process; the
#   engine-core subprocess hangs in CPU mode. TP workers still start.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP_SIZE = 4
NUM_LAYERS = 2
# Two prompts of different lengths in one batch: batch-2 prefill and decode.
PROMPTS = [list(range(3, 40)), list(range(100, 117))]
MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
QK_WEIGHT_SCALE = 4.0


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E tests. Restore them at teardown."""
    if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
        pytest.skip("The tiny E2E test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).")
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _tiny_config():
    from transformers import Glm4vConfig

    return Glm4vConfig(
        text_config={
            "vocab_size": 512,
            "hidden_size": 2048,
            "intermediate_size": 1712 * TP_SIZE,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 500000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [8, 12, 12],
            },
            "pad_token_id": 0,
            "eos_token_id": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "num_heads": 2,
            "intermediate_size": 128,
            "out_hidden_size": 2048,
            "image_size": 56,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        image_token_id=500,
        video_token_id=501,
        image_start_token_id=502,
        image_end_token_id=503,
        video_start_token_id=504,
        video_end_token_id=505,
        tie_word_embeddings=False,
    )


@pytest.fixture(scope="module")
def tiny_glm4v_dir(tmp_path_factory):
    """Make a random-weight tiny GLM-4.6V checkpoint in BF16, one time."""
    from transformers import Glm4vForConditionalGeneration

    model_dir = str(tmp_path_factory.mktemp("tiny_glm4v"))
    torch.manual_seed(42)
    model = Glm4vForConditionalGeneration(_tiny_config())
    # HF initializes norm weights to 1 and biases to 0. Random values make a
    # wrong norm, a dropped bias or a bias in the wrong RoPE layout visible.
    # The default weight scale (std 0.02) gives near-uniform attention, which
    # hides a RoPE error; larger Q/K weights make the scores position
    # sensitive.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not name.startswith("model.language_model."):
                continue
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("_proj.bias"):
                param.copy_(0.5 * torch.randn_like(param))
            elif name.endswith(("q_proj.weight", "k_proj.weight")):
                param.mul_(QK_WEIGHT_SCALE)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    return model_dir


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM ships its own Glm4vForConditionalGeneration, so the contrib class
    # must replace that entry before the engine resolves the architecture.
    ModelRegistry.register_model(
        _utils.ARCHITECTURE, _local_src.load().Glm4vForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=2,
        max_model_len=256,
        max_num_batched_tokens=256,
        block_size=128,
        tensor_parallel_size=TP_SIZE,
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
                "num_seqs_buckets": [2],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_model(model_dir: str, dtype):
    from transformers import Glm4vForConditionalGeneration

    model = Glm4vForConditionalGeneration.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


def _hf_teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.timeout(1800)
def test_tiny_glm4v_logits_match_hf(tiny_glm4v_dir):
    """The vLLM raw logits of prefill and decode match the HF reference."""
    from vllm import SamplingParams

    with _llm(tiny_glm4v_dir) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt} for prompt in PROMPTS],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=TOP_LOGPROBS,
            ),
        )
    assert len(outputs) == len(PROMPTS)

    hf_fp32 = _hf_model(tiny_glm4v_dir, torch.float32)
    hf_bf16 = _hf_model(tiny_glm4v_dir, torch.bfloat16)
    for prompt, output in zip(PROMPTS, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        ref_fp32 = _hf_teacher_forced_logits(hf_fp32, prompt, tokens)
        ref_bf16 = _hf_teacher_forced_logits(hf_bf16, prompt, tokens)
        base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            ids = sorted(step_logprobs)
            assert token in ids
            got = torch.tensor([step_logprobs[i].logprob for i in ids])
            assert torch.isfinite(got).all(), f"Step {step}: non-finite logits {got}"
            fp32 = ref_fp32[step, ids]
            bf16 = ref_bf16[step, ids]
            tgt_err = (got - fp32).abs().max().item()
            base_err = max((bf16 - fp32).abs().max().item(), base_floor)
            print(
                f"prompt len {len(prompt)} step {step}: token={token} "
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


def test_hf_reference_incremental_decode_matches_full_forward(tiny_glm4v_dir):
    """The golden path's incremental HF decode gives the full-forward logits.

    ``get_cached_reference_goldens`` in the integration test runs
    ``generate_reference_logits``: one prefill, then one token at a time with
    the HF KV cache. For text-only input HF must then use the 1D positions of
    the sequence, which one full forward over the same tokens also uses.
    """
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
    )

    model = _hf_model(tiny_glm4v_dir, torch.float32)
    prompt = PROMPTS[0]
    steps = 6
    incremental = generate_reference_logits(
        model, torch.tensor([prompt], dtype=torch.long), steps
    )  # [steps, 1, vocab]
    tokens = incremental.argmax(dim=-1)[:, 0].tolist()
    full = _hf_teacher_forced_logits(model, prompt, tokens)
    torch.testing.assert_close(incremental[:, 0].float(), full, rtol=1e-4, atol=1e-4)
