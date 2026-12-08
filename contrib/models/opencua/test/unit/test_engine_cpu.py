# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 4). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale. The checkpoint is a tiny random checkpoint in the OpenCUA
layout with the head geometry of the 7B model (TP 4 gives each rank 7 Q heads
and 1 KV head), a hidden size of 896 and an MLP of 18432 (2 chunks per rank),
the full 152,064-id vocabulary, and the config class and the
tokenizer of the pinned checkpoint (remote code, ``trust_remote_code=True``).
This covers the path from vLLM to the model that the CPU harness of
``test_tiny_model_cpu.py`` does not take:

- the checkpoint's remote config, and its tokenizer through the tokenizer
  mode ``opencua`` of this folder, loaded by vLLM;
- vLLM's view of the factory: a text model, with no multimodal processor;
- the Neuron platform, which makes an encoder config for a checkpoint config
  with a ``vision_config``, and the model runner, which then passes it to
  ``from_configs`` (the text model does not use it);
- the full-vocabulary raw logits of the logit test.

The logits of each generated step must match the HF reference along the
tokens that the engine generated (FP32 and BF16 references, three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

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
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the vLLM engine in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 4
VOCAB = 152064
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
# The two prompts of the integration test, as token ids of the checkpoint's
# tokenizer.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_cua_engine"))
    return _reference.save_tiny_checkpoint(
        path, vocab_size=VOCAB, hidden_size=896, intermediate_size=18432
    )


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entries of the model and tokenizer mode after a test."""
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    arch = _reference.ARCHITECTURE
    mode = _local_src.load("plugin").TOKENIZER_MODE
    saved = [
        (registry, key, registry.get(key))
        for registry, key in (
            (ModelRegistry.models, arch),
            (TokenizerRegistry.tokenizers, mode),
            (RENDERER_REGISTRY.renderers, mode),
        )
    ]
    yield arch
    for registry, key, value in saved:
        if value is None:
            registry.pop(key, None)
        else:
            registry[key] = value


@pytest.mark.timeout(1800)
def test_engine_logits_match_hf(tiny_engine_checkpoint, restore_registry):
    """The engine's per-step logits match HF along the generated tokens."""
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            "Unset VLLM_WORKER_MULTIPROC_METHOD."
        )
    ModelRegistry.register_model(
        restore_registry, _local_src.load().OpenCUAForConditionalGeneration
    )
    tokenizer_module = _local_src.load("tokenizer")
    _local_src.load("plugin").register_tokenizer_mode(tokenizer_module.__name__)

    tokenizer = tokenizer_module.load_hf_tokenizer(tiny_engine_checkpoint)
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]

    llm = LLM(
        model=tiny_engine_checkpoint,
        trust_remote_code=True,
        tokenizer_mode=tokenizer_module.TOKENIZER_MODE,
        tensor_parallel_size=TP,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=2,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": 1,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [2],
            },
        },
    )
    try:
        # vLLM serves the checkpoint as a text model, with the tokenizer of
        # the tokenizer mode.
        assert llm.llm_engine.model_config.multimodal_config is None
        assert type(llm.get_tokenizer()).__name__.endswith("TikTokenV3")
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids],
            SamplingParams(temperature=0, max_tokens=OUTPUT_LENGTH, logprobs=VOCAB),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    ours, generated = [], []
    for output in outputs:
        completion = output.outputs[0]
        assert len(completion.token_ids) == OUTPUT_LENGTH
        generated.append(list(completion.token_ids))
        for logprob_dict in completion.logprobs:
            assert len(logprob_dict) >= VOCAB
            row = torch.full((VOCAB,), -float("inf"))
            ids = torch.tensor(list(logprob_dict.keys()))
            values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
            keep = ids < VOCAB
            row[ids[keep]] = values[keep]
            ours.append(row)

    # HF logits along the engine's own tokens: the step-k logits come from the
    # prompt and the first k generated tokens.
    reference = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_text_reference(tiny_engine_checkpoint, dtype)
        rows = []
        for ids, tokens in zip(prompts_ids, generated):
            seq = torch.tensor([ids + tokens[:-1]])
            with torch.no_grad():
                logits = model(input_ids=seq, use_cache=False).logits[0]
            rows += [logits[len(ids) - 1 + k].float() for k in range(OUTPUT_LENGTH)]
        reference[dtype] = rows
        del model

    assert_close_three_way(
        reference[torch.float32],
        reference[torch.bfloat16],
        ours,
        name="tiny/engine",
    )
