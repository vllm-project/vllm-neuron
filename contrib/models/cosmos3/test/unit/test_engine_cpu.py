# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 4). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale. The checkpoint is a tiny random checkpoint in the Cosmos3
layout (``transformer/``, ``vision_encoder/`` and the top-level index) with the
head geometry of Cosmos3-Nano (32 Q heads and 8 KV heads; TP 4 gives each rank
8 Q heads and 2 KV heads), the full 151,936-id vocabulary and the tokenizer of
the pinned checkpoint. This covers the path from vLLM to the model that the
CPU harness of ``test_tiny_model_cpu.py`` does not take:

- vLLM reads ``config.json`` with transformers' ``Cosmos3OmniConfig``, which
  declares M-RoPE in ``text_config``;
- vLLM's view of the factory: a text model, with no multimodal processor;
- the Neuron platform, which makes an encoder config for a checkpoint config
  with a ``vision_config``, and the model runner, which then passes it to
  ``from_configs`` (the text model does not use it);
- the standard positions that the model runner gives a model without
  ``SupportsMRoPE``;
- the weight load from the ``transformer/`` directory of the model path;
- the full-vocabulary raw logits of the logit test.

The logits of each generated step must match transformers'
``Cosmos3OmniForConditionalGeneration`` loaded from the same checkpoint along
the tokens that the engine generated (FP32 and BF16 references, three-way).

The engine runs at TP 4. In CPU mode the TP all-reduce and reduce-scatter
sum the BF16 partial results of the ranks in BF16, and each extra rank adds
rounding that the single-device BF16 reference does not have. At TP 8 this
puts the aggregate error of the tiny checkpoint at the edge of the three-way
check. ``test_tiny_model_cpu.py`` checks the TP 8 shards and logits.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/cosmos3/test/unit -v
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
    name = "contrib_cosmos3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("cosmos3_reference")

TP = 4
VOCAB = 151936
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
# The two prompts of the integration test.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    """The test runs the vLLM engine in CPU mode."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Run this test with VLLM_NEURON_CPU_MODE=1.")


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_cosmos3_engine"))
    _reference.save_tiny_checkpoint(path, vocab_size=VOCAB)
    _reference.copy_tokenizer(path)
    return path


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after a test."""
    from vllm import ModelRegistry

    arch = _reference.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved


@pytest.mark.timeout(1800)
def test_engine_logits_match_hf(tiny_engine_checkpoint, restore_registry):
    """The engine's per-step logits match HF along the generated tokens."""
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            "Unset VLLM_WORKER_MULTIPROC_METHOD."
        )
    ModelRegistry.register_model(
        restore_registry, _local_src.load().Cosmos3ForConditionalGeneration
    )

    tokenizer = AutoTokenizer.from_pretrained(tiny_engine_checkpoint)
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]

    llm = LLM(
        model=tiny_engine_checkpoint,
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
        # vLLM serves the checkpoint as a text model, with the M-RoPE config.
        assert llm.llm_engine.model_config.multimodal_config is None
        assert llm.llm_engine.model_config.uses_mrope
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids],
            SamplingParams(
                temperature=0,
                max_tokens=OUTPUT_LENGTH,
                ignore_eos=True,
                logprobs=VOCAB,
                detokenize=False,
            ),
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
        model = _reference.load_hf_reference(tiny_engine_checkpoint, dtype)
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
