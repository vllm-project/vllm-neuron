# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 2). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale. The checkpoint is the tiny random checkpoint of
``test_tiny_model_cpu.py`` with the full 129,280-id vocabulary, the
``config.json`` layout of DeepSeek-OCR (``model_type`` ``deepseek_vl_v2``) and
the tokenizer of the pinned checkpoint. This covers the path from vLLM to the
model that the CPU harness of ``test_tiny_model_cpu.py`` does not take:

- vLLM reads ``config.json`` with its ``DeepseekVLV2Config`` and loads the
  tokenizer without remote code;
- vLLM's view of the factory: a text model, with no multimodal processor;
- the on-device sampling path: the sampler gets the vocabulary shards of the
  ranks, and the gathered raw logits of the logit test have exactly 129,280
  columns, more than the tokenizer's 128,000 base tokens.

The logits of each generated step must match the reference of
``test/deepseek_ocr_reference.py`` with the same weights along the tokens
that the engine generated (FP32 and BF16 references, three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/deepseek_ocr/test/unit -v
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
    name = "contrib_deepseek_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("deepseek_ocr_reference")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    """Fail unless the engine runs in CPU mode."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail(
            "This test runs the vLLM engine in CPU mode. Set VLLM_NEURON_CPU_MODE=1."
        )


TP = 2
VOCAB = _reference.PINNED_LANGUAGE_CONFIG["vocab_size"]
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
# The two prompts of the integration test.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_deepseek_ocr_engine"))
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
def test_engine_logits_match_reference(tiny_engine_checkpoint, restore_registry):
    """The engine's per-step logits match the reference along the generated tokens."""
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
        restore_registry, _local_src.load().DeepseekOCRForCausalLM
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tiny_engine_checkpoint, trust_remote_code=False
    )
    assert tokenizer.vocab_size == 128000
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]
    # The tokenizer adds the BOS token (id 0).
    assert all(ids[0] == 0 for ids in prompts_ids)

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
        # vLLM serves the checkpoint as a text model.
        assert llm.llm_engine.model_config.multimodal_config is None
        assert llm.llm_engine.model_config.get_vocab_size() == VOCAB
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
            assert max(logprob_dict) == VOCAB - 1
            row = torch.full((VOCAB,), -float("inf"))
            ids = torch.tensor(list(logprob_dict.keys()))
            values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
            keep = ids < VOCAB
            row[ids[keep]] = values[keep]
            ours.append(row)

    # Reference logits along the engine's own tokens: the step-k logits come
    # from the prompt and the first k generated tokens.
    reference = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_text_reference(tiny_engine_checkpoint, dtype)
        rows = []
        for ids, tokens in zip(prompts_ids, generated):
            seq = torch.tensor([ids + tokens[:-1]])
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
