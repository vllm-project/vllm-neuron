# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 4). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale. The checkpoint is a tiny random BAGEL checkpoint (a
language model with 8 Q heads and 4 KV heads of size 128, so TP 4 gives each
rank 2 Q heads and 1 KV head, 2 layers and the full 152,064-id vocabulary),
with the generation weights and the tensors of the other parts of a BAGEL
checkpoint, and the tokenizer of the pinned checkpoint. This covers the path
from vLLM to the model that the CPU harness of ``test_tiny_model_cpu.py`` does
not take:

- vLLM's BAGEL config class for the ``bagel`` model type, and vLLM's view of
  the factory: a text model, with no multimodal processor;
- the model runner, which builds the model through ``from_configs``, loads
  its weights, binds the KV cache and runs the prefill and decode steps with
  on-device greedy sampling;
- the full-vocabulary raw logits of the logit test.

The logits of each generated step must match the HF reference along the
tokens that the engine generated (FP32 and BF16 references, three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bagel/test/unit -v
"""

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
    name = "contrib_bagel_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bagel_reference")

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
# A smaller language model with the BAGEL layer structure.
TINY_ENGINE_LLM = {
    "hidden_size": 1024,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "intermediate_size": 1024,
    "vocab_size": VOCAB,
}


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_bagel_engine"))
    _reference.save_tiny_checkpoint(path, **TINY_ENGINE_LLM)
    for name in _reference.TOKENIZER_FILES:
        shutil.copy(_reference.checkpoint_file(name), os.path.join(path, name))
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
        restore_registry, _local_src.load().BagelForConditionalGeneration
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
        # vLLM loads the checkpoint with its BAGEL config class, and serves it
        # as a text model.
        model_config = llm.llm_engine.model_config
        assert type(model_config.hf_config).__name__ == "BagelConfig"
        assert model_config.multimodal_config is None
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
