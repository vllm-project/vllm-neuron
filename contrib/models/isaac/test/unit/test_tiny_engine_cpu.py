# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Isaac checkpoint served through the vLLM engine in CPU mode (TP 2).

The test saves the tiny random Isaac checkpoint of ``test/isaac_reference.py``
(``model_type`` ``isaac``, the text fields at the top level and in
``text_config``, FP32 tensors, one vision tower tensor) and serves it with
``LLM(...)`` in CPU mode. This runs the path that a real start takes: vLLM
loads the config with its own ``IsaacConfig``, the registry resolves the
architecture to the factory of this folder, vLLM creates no multimodal config,
the Neuron model runner builds the model through ``from_configs``, the model
loads the FP32 weights in BF16, and the engine prefills, decodes and samples.
The checkpoint directory also holds the tokenizer files of the pinned
checkpoint, so the engine loads the real tokenizer without remote code.

The greedy tokens are fed back into the HF ``Qwen3ForCausalLM`` reference in
FP32 and in BF16 (teacher forcing), and the raw logits of every vocabulary id
must match the reference three-way.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``),
and the TP workers are forked from it, so the in-process registration reaches
every process that builds the model.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/isaac/test/unit -v
"""

import contextlib
import importlib.util
import os
import pathlib
import shutil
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
    name = "contrib_isaac_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("isaac_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1).",
    ),
]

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

TP = 2
VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
PROMPT = list(range(3, 40))
MAX_TOKENS = 4


@pytest.fixture(autouse=True, scope="module")
def _tiny_engine_env():
    """Set the env vars of the in-process engine. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# The tokenizer files of the pinned checkpoint.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_isaac_engine"))
    )
    source = _reference.config_dir()
    for name in TOKENIZER_FILES:
        shutil.copyfile(os.path.join(source, name), os.path.join(path, name))
    return path


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM, and shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM has its own IsaacForConditionalGeneration, so the contrib class
    # must replace it in the registry before the engine resolves it.
    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().IsaacForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        block_size=128,
        tensor_parallel_size=TP,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=128,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128, 256],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    """Return the HF logits that select each generated token, ``[N, VOCAB]``."""
    model = _reference.load_text_reference(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_engine_serves_tiny_checkpoint(tiny_checkpoint):
    """The vLLM engine serves the tiny checkpoint, and its logits match HF."""
    from transformers import Qwen2Tokenizer
    from vllm import SamplingParams

    with _llm(tiny_checkpoint) as llm:
        model_config = llm.llm_engine.model_config
        assert type(model_config.hf_config).__name__ == "IsaacConfig"
        assert model_config.dtype == torch.bfloat16
        assert not model_config.is_multimodal_model
        assert not model_config.uses_mrope
        # vLLM wraps the tokenizer class in a cached subclass.
        tokenizer = llm.get_tokenizer()
        assert isinstance(tokenizer, Qwen2Tokenizer)
        assert len(tokenizer) == 151936

        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=VOCAB
            ),
        )
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == MAX_TOKENS

    ours = []
    for step, step_logprobs in enumerate(completion.logprobs):
        assert len(step_logprobs) >= VOCAB, f"step {step}: not every id has a logit"
        row = torch.full((VOCAB,), -float("inf"))
        for token_id, logprob in step_logprobs.items():
            if token_id < VOCAB:
                row[token_id] = logprob.logprob
        assert torch.isfinite(row).all(), f"step {step}: missing logits"
        ours.append(row)

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.bfloat16)
    assert_close_three_way(
        list(ref_fp32), list(ref_bf16), ours, name="tiny_engine/greedy"
    )
    # Greedy decoding picks the argmax of the served logits.
    for step, token in enumerate(tokens):
        assert token == int(ours[step].argmax()), f"step {step}: not the argmax"
