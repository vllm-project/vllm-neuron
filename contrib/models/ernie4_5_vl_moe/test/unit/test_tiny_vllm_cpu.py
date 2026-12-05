# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny ERNIE 4.5 VL MoE served through vLLM's ``LLM(...)`` in CPU mode, TP 4.

The test saves the tiny random checkpoint of ``test/ernie4_5_vl_reference.py``
(20 Q heads and 4 KV heads, 3 layers, 8 text and 8 vision experts, a
1024-token vocabulary and a ``vision_config``) with the checkpoint's own
remote config class (``configuration_ernie4_5_vl.py`` of the pinned
revision), so vLLM loads the config as it does for the real checkpoint
(``trust_remote_code``). It then runs the vLLM pipeline on the CPU at the
tested TP 4 on Neuron Model Runner V1, which vLLM Neuron 0.32.0.1.3.0
selects for this MoE model, as in the integration test: the registration of
the factory, vLLM's text-model routing, the ``encoder_neuron_config`` that
the platform adds for the ``vision_config``, the model build on 4 TP ranks
(attention replicated, 2 text and 2 vision experts per rank), the weight
loading, one prefill, decode steps, on-device greedy sampling and the
raw-logit return.

The engine loads the tokenizer of ``src/`` through the ``ernie4_5_vl``
tokenizer mode (from the tokenizer files of the pinned revision) and builds
its renderer from the same mode, as the integration test and ``vllm serve
--tokenizer-mode ernie4_5_vl`` do. A second test checks that the engine's
renderer is vLLM's ``HfRenderer`` and that it tokenizes text prompts as the
tokenizer does.

Accuracy rule: the test feeds the vLLM tokens back into the text-stack
reference in FP32 and in BF16 (teacher forcing) and compares every
vocabulary id of every step three-way with ``assert_close_three_way`` at its
default thresholds.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1), replacing vLLM's
own ``Ernie4_5_VLMoeForConditionalGeneration`` entry, and registers the
tokenizer mode and its renderer. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registrations are in effect where the engine and the model are built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
"""

import contextlib
import importlib.util
import os
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="This test runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1).",
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process. The
#   TP workers are still forked from it.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# 20 Q heads and 4 KV heads. TP 4 divides the Q heads, as vLLM requires.
# Attention is replicated: each rank holds all 20 Q heads and 4 KV heads.
TP_SIZE = 4
VOCAB_SIZE = _reference.TINY_CONFIG["vocab_size"]
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
MAX_MODEL_LEN = 128
# Text prompts for the renderer check. The engine only tokenizes them: their
# ids are outside the tiny 1024-token vocabulary.
TEXTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    "1, 2, 3, 4, 5,",
]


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
    """Save the tiny checkpoint with the remote config class of the pinned revision."""
    return _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_ernie_vllm"))
    )


@contextlib.contextmanager
def _registered_tokenizer_mode():
    """Register the tokenizer mode of ``src/`` and its renderer, then restore."""
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    tokenizer_module = _local_src.load("tokenizer")
    mode = tokenizer_module.TOKENIZER_MODE
    saved_tokenizer = TokenizerRegistry.tokenizers.get(mode)
    saved_renderer = RENDERER_REGISTRY.renderers.get(mode)
    # The registered tokenizer module is the one that _local_src loaded,
    # because the folder is not installed as a package in the unit tests.
    TokenizerRegistry.register(
        mode, tokenizer_module.__name__, "Ernie4_5_VLTokenizerLoader"
    )
    _local_src.load("plugin").register_renderer()
    try:
        yield mode
    finally:
        if saved_tokenizer is None:
            TokenizerRegistry.tokenizers.pop(mode, None)
        else:
            TokenizerRegistry.tokenizers[mode] = saved_tokenizer
        if saved_renderer is None:
            RENDERER_REGISTRY.renderers.pop(mode, None)
        else:
            RENDERER_REGISTRY.renderers[mode] = saved_renderer


@contextlib.contextmanager
def _llm(model_dir: str, tokenizer_mode: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM has its own Ernie4_5_VLMoeForConditionalGeneration, so the contrib
    # class must replace it in the registry before the engine resolves the
    # architecture. Pass the class object: vLLM inspects a "module:Class"
    # string in a fresh interpreter, which cannot import the package that
    # _local_src loaded.
    ModelRegistry.register_model(
        _reference.ARCHITECTURE,
        _local_src.load().Ernie4_5_VLMoeForConditionalGeneration,
    )
    llm = LLM(
        model=model_dir,
        tokenizer=_reference.config_dir(),
        tokenizer_mode=tokenizer_mode,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=1,
        # max_num_batched_tokens equals max_model_len, so the prompt prefills
        # in one step (the factory refuses a split prefill without segmented
        # prefill).
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=TP_SIZE,
        enable_prefix_caching=False,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.fixture(scope="module")
def tiny_llm(tiny_checkpoint):
    """The tiny checkpoint served by one vLLM engine for the tests below."""
    with _env(_ENV_OVERRIDES), _registered_tokenizer_mode() as mode:
        with _llm(tiny_checkpoint, mode) as llm:
            yield llm


def _reference_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    """Return the reference logit rows that select each generated token."""
    model = _reference.load_reference_model(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(PROMPT) - 1
    return [logits[start + i] for i in range(len(tokens))]


@pytest.mark.timeout(1800)
def test_tp4_logits_match_reference(tiny_checkpoint, tiny_llm):
    """The vLLM raw logits of every vocabulary id match the reference."""
    from vllm import SamplingParams

    outputs = tiny_llm.generate(
        [{"prompt_token_ids": PROMPT}],
        SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=VOCAB_SIZE,
        ),
    )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None
    assert len(completion.logprobs) == len(tokens)

    ours = []
    for step, step_logprobs in enumerate(completion.logprobs):
        assert sorted(step_logprobs) == list(range(VOCAB_SIZE)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
            f"{VOCAB_SIZE}. Check max_logprobs=-1."
        )
        ours.append(torch.tensor([step_logprobs[i].logprob for i in range(VOCAB_SIZE)]))

    ref_fp32 = _reference_teacher_forced_logits(tiny_checkpoint, tokens, torch.float32)
    ref_bf16 = _reference_teacher_forced_logits(tiny_checkpoint, tokens, torch.bfloat16)
    # The greedy token of each step has the largest returned logit.
    for step, (token, row) in enumerate(zip(tokens, ours)):
        assert row[token] == row.max(), f"Step {step}: token is not the argmax."
    assert_close_three_way(ref_fp32, ref_bf16, ours, name="tiny_vllm/tp4")


@pytest.mark.timeout(1800)
def test_engine_renders_text_with_ernie_tokenizer(tiny_llm):
    """The engine's renderer is HfRenderer over the tokenizer of ``src/``."""
    from vllm.renderers.hf import HfRenderer

    tokenizer_module = _local_src.load("tokenizer")
    renderer = tiny_llm.llm_engine.renderer
    assert type(renderer) is HfRenderer
    assert isinstance(tiny_llm.get_tokenizer(), tokenizer_module.Ernie4_5_VLTokenizer)

    # A completion prompt is tokenized as the tokenizer encodes it, with no
    # BOS or EOS added.
    expected = tokenizer_module.Ernie4_5_VLTokenizer.from_pretrained(
        _reference.config_dir()
    )
    prompts = renderer.tokenize_prompts(
        [{"prompt": text} for text in TEXTS], renderer.default_cmpl_tok_params
    )
    assert len(prompts) == len(TEXTS)
    for text, prompt in zip(TEXTS, prompts):
        assert prompt["prompt_token_ids"] == expected.encode(text), text
