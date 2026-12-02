# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the LLaVA-OneVision contrib model through vLLM. CPU only.

The test runs the whole vLLM pipeline in CPU mode at TP 4 (4 CPU ranks) on a
random-weight tiny LLaVA-OneVision checkpoint in FP16: the registration of the
factory in place of vLLM's own class, the encoder config that the plugin fills
in for a ``vision_config``, the model build and load, prefill, batch-2 decode,
on-device greedy sampling and the raw logits of every vocabulary id.

The tiny checkpoint has the 152,128-id vocabulary of the 7B model and the
tokenizer files of the pinned revision, so the test runs the integration
test's own ``_full_vocab_generate_fn`` on the integration test's ``PROMPTS``,
including the ids past the tokenizer's 151,646 tokens. Its decoder has the
geometry of ``test_tiny_model_cpu.py``: 2 layers, 8 Q heads and 4 KV heads of
head_dim 128 (2 Q heads and 1 KV head per rank, as the 7B model has 7 and 1 at
TP 4), and the per-rank MLP width of the 7B model at TP 4 (4736 columns in 2
chunks).

1. ``test_tp4_logits_match_hf``: the logits that vLLM returns for the two
   prompts (batch 2, ``OUTPUT_LENGTH`` greedy tokens each) are complete and
   finite for every vocabulary id, the greedy tokens are their argmax, and
   they match the HF ``LlavaOnevisionForConditionalGeneration`` with text
   input, teacher-forced along the vLLM tokens: per prompt, the L-inf and L2
   errors against FP32 are at most 5x and 3x those of the CPU BF16 reference
   (the hard guards of ``assert_close_three_way``), and each greedy token
   equals the FP32 argmax wherever the FP32 top-2 margin is more than twice
   the vLLM L-inf error.
2. ``test_image_input_is_refused``: a request with image data fails with
   vLLM's text-only error, because the factory does not implement vLLM's
   multimodal interface.

The distribution check of ``assert_close_three_way`` (Bhattacharyya
coefficient at least 0.99, or sigma-ratio at most 1.0) runs in
``test_tiny_model_cpu.py``, on 300- and 1000-token sequences of the same
decoder geometry with a 1024-id vocabulary. On the two short prompts of this test the measured
sigma-ratio is 1.2 to 1.24 (Bhattacharyya coefficient 0.989 to 0.992), at the
threshold of that check, so this test asserts the guards above.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the in-process registration is in
effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_onevision/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_llava_onevision_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _load_integration_test():
    """Load ``test/integration/test_model.py`` by file location, under a unique name."""
    name = "contrib_llava_onevision_integration_test_model"
    if name not in sys.modules:
        test_dir = pathlib.Path(__file__).resolve().parents[1]
        path = test_dir / "integration" / "test_model.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("llava_onevision_test_utils")
_integration = _load_integration_test()

TP = 4
VOCAB_SIZE = 152128
TINY_OVERRIDES = {
    "vocab_size": VOCAB_SIZE,
    # The special ids of the pinned tokenizer.
    "bos_token_id": 151643,
    "eos_token_id": 151645,
}
# The hard guards of assert_close_three_way: the vLLM error against FP32 over
# the CPU BF16 error against FP32, per prompt.
MAX_LINF_RATIO = 5.0
MAX_L2_RATIO = 3.0
MAX_MODEL_LEN = 128
OUTPUT_LENGTH = _integration.OUTPUT_LENGTH

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core runs in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM to budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}


@pytest.fixture(scope="module", autouse=True)
def _require_cpu_mode():
    """These tests run the CPU fallback paths of the kernels."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Run the unit tests with VLLM_NEURON_CPU_MODE=1.")


@contextlib.contextmanager
def _env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    """A tiny FP16 checkpoint with the full vocabulary and the pinned tokenizer."""
    from transformers import AutoTokenizer

    path = str(tmp_path_factory.mktemp("tiny_llava_onevision_e2e"))
    _utils.save_tiny_checkpoint(path, **TINY_OVERRIDES)
    _utils.tokenizer_dir(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    # The tokenizer is smaller than the vocabulary, as in the 7B model.
    assert len(tokenizer) < VOCAB_SIZE
    return path


@pytest.fixture(scope="module")
def llm(tiny_checkpoint):
    """A vLLM engine at TP 4 on the tiny checkpoint, built as the integration test does."""
    from vllm import LLM, ModelRegistry

    with _env(_ENV_OVERRIDES):
        # vLLM has its own LlavaOnevisionForConditionalGeneration, so the
        # contrib class must replace it in the registry before the engine
        # resolves the architecture. Pass the class object: vLLM inspects a
        # "module:Class" string in a fresh interpreter, which cannot import the
        # package that _local_src loaded.
        ModelRegistry.register_model(
            _utils.ARCHITECTURE,
            _local_src.load().LlavaOnevisionForConditionalGeneration,
        )
        engine = LLM(
            model=tiny_checkpoint,
            tensor_parallel_size=TP,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            max_num_batched_tokens=MAX_MODEL_LEN,
            max_num_seqs=len(_integration.PROMPTS),
            block_size=32,
            enforce_eager=True,
            num_gpu_blocks_override=64,
            max_logprobs=-1,
            logprobs_mode="raw_logits",
            enable_prefix_caching=False,
            async_scheduling=False,
            additional_config={
                "logical_nc_config": 1,
                "neuron_config": {
                    "on_device_sampling_config": {"all_greedy": True},
                    "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                    "num_seqs_buckets": [len(_integration.PROMPTS)],
                },
            },
        )
        try:
            yield engine
        finally:
            engine.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    """Return the HF logits that select each of ``tokens`` after ``prompt``."""
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def test_tp4_logits_match_hf(llm, tiny_checkpoint):
    """TP 4: the raw logits of every vocabulary id match the HF reference."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    prompts = [tokenizer(p)["input_ids"] for p in _integration.PROMPTS]
    generate_fn = _integration._full_vocab_generate_fn(llm, OUTPUT_LENGTH, VOCAB_SIZE)
    logits, tokens = generate_fn(prompts)
    assert logits.shape == (OUTPUT_LENGTH, len(prompts), VOCAB_SIZE)
    assert tokens.shape == (len(prompts), OUTPUT_LENGTH)
    assert torch.isfinite(logits).all(), "a vocabulary id has no logit"
    # The greedy token is the argmax of the returned logits.
    assert torch.equal(logits.argmax(dim=-1).T, tokens)

    fp32 = _utils.load_tiny_reference(tiny_checkpoint, torch.float32)
    bf16 = _utils.load_tiny_reference(tiny_checkpoint, torch.bfloat16)
    for i, prompt in enumerate(prompts):
        generated = tokens[i]
        ref = _hf_teacher_forced_logits(fp32, prompt, generated.tolist())
        base = _hf_teacher_forced_logits(bf16, prompt, generated.tolist()) - ref
        target = logits[:, i, :] - ref
        base_linf, target_linf = base.abs().max().item(), target.abs().max().item()
        base_l2, target_l2 = base.norm().item(), target.norm().item()
        print(
            f"prompt {i}: L-inf {target_linf:.5f} vs BF16 {base_linf:.5f} "
            f"({target_linf / base_linf:.2f}x), L2 {target_l2:.4f} vs BF16 "
            f"{base_l2:.4f} ({target_l2 / base_l2:.2f}x)"
        )
        assert target_linf <= MAX_LINF_RATIO * base_linf, (
            f"prompt {i}: the vLLM L-inf error {target_linf:.5f} is more than "
            f"{MAX_LINF_RATIO}x the BF16 reference error {base_linf:.5f}"
        )
        assert target_l2 <= MAX_L2_RATIO * base_l2, (
            f"prompt {i}: the vLLM L2 error {target_l2:.4f} is more than "
            f"{MAX_L2_RATIO}x the BF16 reference error {base_l2:.4f}"
        )
        # A greedy token must be the FP32 argmax unless the FP32 top-2 margin
        # is within the reach of the vLLM error.
        top2 = torch.topk(ref, 2, dim=-1)
        decided = (top2.values[:, 0] - top2.values[:, 1]) > 2 * target_linf
        assert decided.any(), f"prompt {i}: no greedy token has a clear margin"
        assert torch.equal(generated[decided], top2.indices[decided, 0]), (
            f"prompt {i}: vLLM tokens {generated.tolist()} differ from the FP32 "
            f"argmax {top2.indices[:, 0].tolist()} where the margin is clear"
        )


def test_image_input_is_refused(llm, tiny_checkpoint):
    """A request with image data fails: the model takes text input only."""
    from PIL import Image
    from vllm import SamplingParams

    with pytest.raises(ValueError, match="text-only") as excinfo:
        llm.generate(
            [
                {
                    "prompt": "<image>\nDescribe the image.",
                    "multi_modal_data": {"image": Image.new("RGB", (28, 28))},
                }
            ],
            SamplingParams(temperature=0.0, max_tokens=1),
        )
    print(f"image request error: {excinfo.value!r}")
