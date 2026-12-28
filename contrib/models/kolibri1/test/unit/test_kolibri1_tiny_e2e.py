# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of Kolibri 1 through vLLM in CPU mode.

The test runs the full vLLM offline pipeline on CPU at TP 4 with expert
parallelism (``enable_expert_parallel=True``, EP 4) on a seeded random-weight
tiny checkpoint in the published block FP8 layout: the plugin's config class,
the ``quantization_config`` override, the factory checks, model build, weight
loading with the block FP8 dequantization (``load_weights`` through
``SafetensorsCheckpoint``), prefill with sequence parallelism, decode on the
paged KV cache, on-device greedy sampling and the raw-logit return, at batch 2
with two prompts of different lengths. ``test/reference_model.py``, loaded
from the same checkpoint, gives the independent reference.

The tiny config (``TINY_CONFIG`` in ``test/kolibri1_test_utils.py``) has one
sliding-window layer with a 16-token window and one full-attention layer. The
37-token prompt crosses the window in prefill, and the 11-token prompt
crosses it while it decodes 8 tokens. At TP 4 each rank holds 2 Q heads and
one KV head (2 ranks share each KV head) and 4 of the 16 experts. The router
bias of the tiny checkpoint selects the same 4 experts for every token with a
wide gap (``TINY_SELECTED_EXPERTS``), so a rounding difference cannot flip the
selection; the router weights still depend on the token. The test checks the
gap on the reference.

Accuracy rule: the test feeds the vLLM tokens back into the reference in FP32
and in BF16 (teacher forcing). For each step, the largest error of the vLLM
logits over the whole vocabulary against FP32 must be at most 5x the BF16
reference error. The BF16 reference error has a floor of 1% of the largest
FP32 logit, which is about one BF16 ULP at the logit scale. Greedy sampling
must pick the argmax of the returned logits.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the registration in this process is
in effect where the model is built. CPU mode runs the torch paths, so this
test checks the model code and the checkpoint layout, not device numerics.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/kolibri1/test/unit/test_kolibri1_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_kolibri1_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("kolibri1_test_utils")
reference = _local_src.helper("reference_model")

from vllm_neuron import envs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

ARCHITECTURE = utils.ARCHITECTURE

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

SEED = 42
TP = 4
MAX_MODEL_LEN = 256
PROMPTS = [list(range(3, 40)), list(range(300, 311))]
MAX_TOKENS = 8
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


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


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    """Write the seeded tiny checkpoint in the published layout, one time."""
    model_dir = str(tmp_path_factory.mktemp("tiny_kolibri1"))
    config = utils.write_tiny_checkpoint(model_dir, SEED)
    ckpt = reference._Checkpoint(model_dir)
    assert set(ckpt._weight_map) == utils.published_checkpoint_keys(config)
    assert ckpt.get("model.layers.0.mlp.experts.3.up_proj.weight").dtype == (
        torch.float8_e4m3fn
    )
    return model_dir


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # The plugin's register() in this process: the config class for
    # AutoConfig, and the architecture. Pass the class object: vLLM inspects a
    # "module:Class" string in a fresh interpreter, which cannot import the
    # package that _local_src loaded.
    _local_src.src_module("hf_config").register_hf_config()
    ModelRegistry.register_model(
        ARCHITECTURE, getattr(_local_src.src_package(), ARCHITECTURE)
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=len(PROMPTS),
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=TP,
        enable_expert_parallel=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        # The model dequantizes the block FP8 weights itself.
        hf_overrides={"quantization_config": {}},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [len(PROMPTS)],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def test_tp4_ep4_batch2_logits_match_reference(checkpoint):
    """TP 4, EP 4, batch 2: the vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    vocab = utils.TINY_CONFIG["vocab_size"]
    with _llm(checkpoint) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in PROMPTS],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=vocab,
            ),
        )
    assert len(outputs) == len(PROMPTS)

    ref_fp32 = reference.Kolibri1Reference(checkpoint, torch.float32)
    ref_bf16 = reference.Kolibri1Reference(checkpoint, torch.bfloat16)
    for prompt, output in zip(PROMPTS, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"
        # The prompt and its decode steps reach past the 16-token window.
        assert len(prompt) + MAX_TOKENS > utils.TINY_WINDOW

        ref_fp32.min_router_gap = float("inf")
        fp32 = ref_fp32.teacher_forced(prompt, tokens)
        bf16 = ref_bf16.teacher_forced(prompt, tokens)
        assert ref_fp32.min_router_gap > 1.0, ref_fp32.min_router_gap
        base_floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(vocab)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
                f"{vocab}. Check max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(vocab)])
            tgt_err = (got - fp32[step]).abs().max().item()
            base_err = max((bf16[step] - fp32[step]).abs().max().item(), base_floor)
            print(
                f"prompt of {len(prompt)} tokens, step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step}: vLLM max |error| vs FP32 is {tgt_err:.4f}, above "
                f"{LINF_RATIO}x the BF16 reference error {base_err:.4f}."
            )
            # Greedy sampling picks the largest raw logit.
            assert token == int(got.argmax()), f"Step {step}: token is not the argmax."


def test_reference_cache_matches_full_forward(checkpoint):
    """The reference's KV-cache decode (the golden path) equals one full forward."""
    model = reference.load_kolibri1_reference(checkpoint, torch.float32)
    prompt = PROMPTS[0]
    ids = torch.tensor([prompt])
    out = model(ids, cache_position=torch.arange(len(prompt)), use_cache=True)
    cache = out.past_key_values
    tokens = [int(out.logits[0, -1].argmax())]
    rows = [out.logits[0, -1]]
    for step in range(MAX_TOKENS - 1):
        pos = torch.tensor([len(prompt) + step])
        out = model(
            torch.tensor([[tokens[-1]]]),
            past_key_values=cache,
            cache_position=pos,
            use_cache=True,
        )
        cache = out.past_key_values
        rows.append(out.logits[0, -1])
        tokens.append(int(out.logits[0, -1].argmax()))
    incremental = torch.stack(rows)
    full = model.teacher_forced(prompt, tokens)
    torch.testing.assert_close(incremental, full, rtol=1e-4, atol=1e-4)
