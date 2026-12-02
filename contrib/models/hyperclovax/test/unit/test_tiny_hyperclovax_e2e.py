# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny E2E loading and inference test for HyperCLOVAX in CPU mode.

The test runs the full vLLM pipeline (model load, weight load and cast, forward,
NKI kernel calls in the simulator, sampling and output) on CPU. It uses a
1-layer random-weight checkpoint that ``save_pretrained()`` writes. It does not
need Neuron hardware or the real weights.

The test covers these HyperCLOVAX items:

- A float32 checkpoint, as in the released model. The loader casts it to
  bfloat16. A bfloat16 checkpoint also loads.
- The MuP multipliers, with values that are not 1.
- Peri-layer normalization (post_norm1 and post_norm2).
- GQA with separate q/k/v checkpoint tensors, fused at load.
- The untied LM head.
- The fp32-input O projection of ``src/o_proj.py`` in prefill.
- Segmented prefill: a 600-token prompt at a 512-token step budget prefills
  in two steps, and the second step attends to the K/V that the first step
  wrote to the paged cache.

Each inference case compares the logits of the first generated token with the
logits of the HuggingFace model (float32, on the same checkpoint) for the same
prompt. The segmented-prefill case also checks that its logits are much closer
to that reference than the logits of a pass over the second step's tokens
alone, which is what a prefill step that ignored the cached tokens would
compute. One more case checks that the factory refuses a step budget below
the model length when segmented prefill is off.

The tiny config keeps the NKI constraints: hidden_size % 256 == 0,
head_dim == 128 (512 / 4) and 2 KV heads (TP=2 gives 1 KV head on each rank).

Each case runs in its own spawned process (see ``_run_inference_in_new_process``),
which registers this folder's factory with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 of ``contrib/README.md``).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/hyperclovax/test/unit/test_tiny_hyperclovax_e2e.py -v
"""

import multiprocessing
import os

import pytest
import torch
from hyperclovax_test_utils import use_native_hf_classes
from hyperclovax_tiny_inference import (
    MAX_TOKENS,
    PROMPT_TOKEN_IDS,
    VOCAB_SIZE,
    run_inference_child,
)

# The environment the plugin's CPU-mode tests use. The spawned process
# inherits it.
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the V1 engine core subprocess stops in
#   CPU mode. The in-process mode prevents this, and the TP workers still start.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM, so the calculated
#   budget is almost zero.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker runs
#   the NKI kernels in the simulator for a known platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# The time limit for one inference run in its own process.
RUN_TIMEOUT_S = 1500
# The time limit for the process to stop after it sends the result.
EXIT_TIMEOUT_S = 120


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment variables for the tiny E2E tests. Restore them after."""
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
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        "hyperclovax",
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 100000000.0},
        tie_word_embeddings=False,
        attention_multiplier=0.0078125,
        embedding_multiplier=10.0,
        logits_scaling=0.125,
        residual_multiplier=0.5,
        use_post_norm=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return use_native_hf_classes(config)


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def tiny_hyperclovax_dir(request, tmp_path_factory):
    """Write a random-weight tiny HyperCLOVAX checkpoint in the given dtype."""
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, request.param)
    model_dir = str(tmp_path_factory.mktemp(f"tiny_hyperclovax_{request.param}"))
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_config(_tiny_config()).to(dtype)
    # Make the post norms different from the input norms, so that a wrong
    # mapping of the norm weights changes the output.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    model.save_pretrained(model_dir)
    return model_dir


def _run_inference_in_new_process(
    model_dir: str, tp_size: int, **kwargs
) -> tuple[list[int], torch.Tensor]:
    """Run run_inference in a new spawned process and return its result.

    All cases run in one pytest process. A TP=1 run puts the worker and its
    torch.distributed groups in that process, and the groups stay after the
    run. A later case then gets a group that is not registered. A new process
    for each case starts with no group. An assertion failure in the new process
    fails the test.
    """
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=run_inference_child,
        args=(child_conn, model_dir, tp_size),
        kwargs=kwargs,
    )
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(RUN_TIMEOUT_S):
            raise AssertionError(
                f"The TP={tp_size} inference process did not send a result in "
                f"{RUN_TIMEOUT_S} s (exit code {proc.exitcode}). Read the log."
            )
        status, value = parent_conn.recv()
    except EOFError:
        proc.join(EXIT_TIMEOUT_S)
        raise AssertionError(
            f"The TP={tp_size} inference process stopped with exit code "
            f"{proc.exitcode} before it sent a result. Read the log."
        ) from None
    finally:
        parent_conn.close()
        proc.join(EXIT_TIMEOUT_S)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if status != "ok":
        raise AssertionError(f"The TP={tp_size} inference process failed:\n{value}")
    token_ids, logits = value
    assert len(token_ids) == MAX_TOKENS
    logits = torch.tensor(logits)
    assert logits.shape == (MAX_TOKENS, VOCAB_SIZE)
    return token_ids, logits


@pytest.fixture(scope="module")
def hf_model(tiny_hyperclovax_dir):
    """Return the HuggingFace model of the tiny checkpoint, in float32."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        tiny_hyperclovax_dir, dtype=torch.float32
    )
    return model.eval()


def _hf_next_token_logits(hf_model, prompt: list[int], start: int = 0) -> torch.Tensor:
    """Return the HF logits after ``prompt[start:]``, at positions ``start`` on."""
    input_ids = torch.tensor([prompt[start:]])
    position_ids = torch.arange(start, len(prompt)).unsqueeze(0)
    with torch.no_grad():
        out = hf_model(input_ids=input_ids, position_ids=position_ids)
    return out.logits[0, -1].float()


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


# The largest allowed difference between the first-step logits of vLLM (BF16)
# and of HF (FP32), relative to the largest HF logit.
_LOGIT_RTOL = 0.05


def _assert_close_to_hf(logits: torch.Tensor, reference: torch.Tensor) -> float:
    diff = _max_abs_diff(logits[0], reference)
    bound = _LOGIT_RTOL * reference.abs().max().item()
    print(f"First-step logits: max |vLLM - HF| = {diff:.5f}, bound {bound:.5f}")
    assert diff <= bound, f"First-step logits differ from HF by {diff} (bound {bound})."
    return diff


def test_tp2(tiny_hyperclovax_dir, hf_model):
    """TP=2: sharded weight load (fused QKV and GQA) and two workers."""
    _, logits = _run_inference_in_new_process(tiny_hyperclovax_dir, tp_size=2)
    _assert_close_to_hf(logits, _hf_next_token_logits(hf_model, PROMPT_TOKEN_IDS))


def test_tp1(tiny_hyperclovax_dir, hf_model):
    """TP=1: the full pipeline on one worker."""
    _, logits = _run_inference_in_new_process(tiny_hyperclovax_dir, tp_size=1)
    _assert_close_to_hf(logits, _hf_next_token_logits(hf_model, PROMPT_TOKEN_IDS))


# A 600-token prompt with a 512-token step budget: 512 is a supported KV
# segment size and is smaller than the model length, so vLLM Neuron turns
# segmented prefill on, and the prompt prefills in two steps.
_SEGMENTED_PROMPT = [3 + (7 * i) % 250 for i in range(600)]
_SEGMENTED_BUDGET = 512


def test_tp2_segmented_prefill(tiny_hyperclovax_dir, hf_model):
    """TP=2: the second prefill step attends to the tokens of the first step."""
    _, logits = _run_inference_in_new_process(
        tiny_hyperclovax_dir,
        tp_size=2,
        prompt_token_ids=_SEGMENTED_PROMPT,
        max_model_len=1024,
        max_num_batched_tokens=_SEGMENTED_BUDGET,
    )
    reference = _hf_next_token_logits(hf_model, _SEGMENTED_PROMPT)
    diff = _assert_close_to_hf(logits, reference)
    # The logits of a pass over the second step's tokens alone.
    no_context = _hf_next_token_logits(
        hf_model, _SEGMENTED_PROMPT, start=_SEGMENTED_BUDGET
    )
    no_context_diff = _max_abs_diff(no_context, reference)
    print(f"Without the cached tokens: max |HF - HF| = {no_context_diff:.5f}")
    assert diff < 0.25 * no_context_diff, (
        f"The segmented-prefill logits differ from HF by {diff}, and a pass "
        f"without the cached tokens differs by {no_context_diff}."
    )


def test_tp1_rejects_chunked_prefill_without_segmented_prefill(tiny_hyperclovax_dir):
    """A 384-token step budget is not a KV segment size, so segmented prefill
    stays off, and the factory refuses the model length of 1024."""
    with pytest.raises(AssertionError, match="needs segmented prefill when"):
        _run_inference_in_new_process(
            tiny_hyperclovax_dir,
            tp_size=1,
            prompt_token_ids=_SEGMENTED_PROMPT,
            max_model_len=1024,
            max_num_batched_tokens=384,
        )
