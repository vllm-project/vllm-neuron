# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny checkpoint served through the vLLM engine in CPU mode (TP 8, EP 2). CPU only.

The test builds a vLLM ``LLM(...)`` engine with ``VLLM_NEURON_CPU_MODE=1``,
the factory of this folder, and the engine arguments of the integration test
at a smaller scale. The checkpoint is a tiny random checkpoint in the Step3
layout: the top-level ``config.json`` fields and the ``vision_config`` of the
pinned checkpoint, vision tensors next to the text tensors, ``head_dim`` 256,
8 Q heads and 1 KV head (TP 8 gives each rank 1 Q head, as TP 64 does for the
64 heads of the checkpoint), 6 experts with EP 2 (3 experts per rank, as EP 16
gives for the 48 experts), the full 128,815-id vocabulary (each rank holds
16,102 columns of the LM head, the last rank 1 pad column) and the tokenizer
of the pinned checkpoint. This covers the path from vLLM to the model that the
module-level tests do not take:

- vLLM reads ``config.json`` with its ``Step3VLConfig`` (``model_type``
  ``step3_vl``) and serves the factory as a text model, with no multimodal
  processor;
- the Neuron platform makes an ``encoder_neuron_config`` for the
  ``vision_config``, and the factory builds the text model from the
  multimodal call form of ``from_configs``;
- expert parallelism through the plugin's EP process groups;
- the on-device sampling path with the padded vocabulary: the gathered raw
  logits of the logit test have exactly 128,815 columns.

The logits of each generated step must match the independent reference of
``test/step3_reference.py`` with the same weights along the tokens that the
engine generated (FP32 and BF16 references, three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/unit -v
"""

import importlib.util
import json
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
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the vLLM engine in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 8
EP = 2
VOCAB = 128815
MAX_MODEL_LEN = 256
OUTPUT_LENGTH = 4
# The segmented prefill case: a 700-token prompt and 512-token prefill chunks.
SEGMENTED_MODEL_LEN = 1024
SEGMENTED_CHUNK = 512
SEGMENTED_PROMPT_LEN = 700
# The two prompts of the integration test, as token ids of the checkpoint's
# tokenizer.
PROMPTS = [
    "The color of the sky is",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]


@pytest.fixture(scope="module")
def tiny_engine_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_step3_engine"))
    text = _reference.tiny_text_config(vocab_size=VOCAB)
    weights = _reference.save_tiny_checkpoint(path, text)
    _reference.copy_tokenizer(path)
    return path, text, weights


def _recording_factory(record_dir: str):
    """Return a subclass of the factory that records what each rank builds.

    The workers are forks of this process, so they build this class. Each
    rank writes the call form of ``from_configs`` and the layout of its
    model to ``record_dir``.
    """
    factory = _local_src.load().Step3VLForConditionalGeneration

    class RecordingFactory(factory):
        @classmethod
        def from_configs(cls, hf_config, neuron_config=None, **kwargs):
            model = super().from_configs(hf_config, neuron_config, **kwargs)
            moe = model.model.layers[1].moe
            attn = model.model.layers[0].self_attn
            record = {
                "encoder_config_passed": kwargs.get("encoder_neuron_config")
                is not None,
                "rank": model.rank,
                "ep_degree": moe.ep_degree,
                "ep_rank": moe.ep_rank,
                "local_experts": moe.num_local_experts,
                "expert_intermediate": moe.intermediate_per_rank,
                "q_heads": attn.num_heads_per_rank,
                "vocab_per_rank": model.vocab_size_per_rank,
                "kv_segment_size_buckets": (
                    model.config.neuron_config.kv_segment_size_buckets
                ),
            }
            with open(os.path.join(record_dir, f"rank{model.rank}.json"), "w") as f:
                json.dump(record, f)
            return model

    return RecordingFactory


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


def _run_engine(
    path: str,
    record_dir: str,
    prompts_ids: list[list[int]],
    max_model_len: int,
    max_num_batched_tokens: int,
) -> tuple[list[torch.Tensor], list[list[int]], dict, list[dict]]:
    """Serve ``prompts_ids`` in one batch and return the raw logits of each step.

    Returns:
        ``(rows, generated, additional_config, records)``: one ``[VOCAB]``
        logit row per generated token (prompt-major), the generated tokens of
        each prompt, the engine's ``additional_config`` and the per-rank
        records of ``_recording_factory``.
    """
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    num_seqs = len(prompts_ids)
    llm = LLM(
        model=path,
        tensor_parallel_size=TP,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=num_seqs,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_expert_parallel=True,
        additional_config={
            "logical_nc_config": 2,
            "neuron_config": {
                "ep_degree": EP,
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [num_seqs],
            },
        },
    )
    try:
        model_config = llm.llm_engine.model_config
        # vLLM serves the checkpoint as a text model.
        assert model_config.multimodal_config is None
        assert type(model_config.hf_config).__name__ == "Step3VLConfig"
        assert model_config.get_vocab_size() == VOCAB
        additional = dict(llm.llm_engine.vllm_config.additional_config)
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

    records = []
    for rank in range(TP):
        with open(os.path.join(record_dir, f"rank{rank}.json")) as f:
            records.append(json.load(f))

    rows, generated = [], []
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
            rows.append(row)
    # The engine's greedy tokens are the argmax of its own logits.
    for row, token in zip(rows, [t for tokens in generated for t in tokens]):
        assert int(row.argmax()) == token
    return rows, generated, additional, records


def _assert_matches_reference(
    text: dict,
    weights: dict,
    prompts_ids: list[list[int]],
    generated: list[list[int]],
    rows: list[torch.Tensor],
    name: str,
) -> None:
    """Compare the engine rows with the reference along the generated tokens.

    The step-k logits of the reference come from the prompt and the first k
    generated tokens of the engine (FP32 and BF16 references, three-way).
    """
    cfg = _reference.Step3RefConfig.from_dict(_reference.full_config(text))
    reference = {}
    for dtype in (torch.float32, torch.bfloat16):
        ref = _reference.Step3Reference(cfg, weights, dtype)
        ref_rows = []
        for ids, tokens in zip(prompts_ids, generated):
            logits = ref.forward(ids + tokens[:-1], ref.new_cache())
            ref_rows += [logits[len(ids) - 1 + k].float() for k in range(OUTPUT_LENGTH)]
        reference[dtype] = ref_rows
    assert_close_three_way(
        reference[torch.float32], reference[torch.bfloat16], rows, name=name
    )


def _require_fork() -> None:
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            "Unset VLLM_WORKER_MULTIPROC_METHOD."
        )


@pytest.mark.timeout(1800)
def test_engine_logits_match_reference(
    tiny_engine_checkpoint, restore_registry, tmp_path
):
    """Two short prompts in one batch, each prefilled in one step."""
    from transformers import AutoTokenizer
    from vllm import ModelRegistry

    _require_fork()
    path, text, weights = tiny_engine_checkpoint
    record_dir = str(tmp_path)
    ModelRegistry.register_model(restore_registry, _recording_factory(record_dir))

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    prompts_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]
    rows, generated, additional, records = _run_engine(
        path, record_dir, prompts_ids, MAX_MODEL_LEN, MAX_MODEL_LEN
    )

    # The platform made an encoder config for the vision_config, and the
    # factory built the text model from the multimodal call form. Each rank
    # holds 1 of the 8 Q heads, 3 of the 6 experts (EP 2, so EP rank = TP
    # rank // 4) with 8 of the 32 expert intermediate columns, and 16,102
    # vocabulary rows.
    assert additional.get("encoder_neuron_config") is not None
    assert records == [
        {
            "encoder_config_passed": True,
            "rank": rank,
            "ep_degree": EP,
            "ep_rank": rank // (TP // EP),
            "local_experts": 3,
            "expert_intermediate": 8,
            "q_heads": 1,
            "vocab_per_rank": 16102,
            # One-step prefill: segmented prefill stays off.
            "kv_segment_size_buckets": None,
        }
        for rank in range(TP)
    ]
    _assert_matches_reference(
        text, weights, prompts_ids, generated, rows, "tiny/engine"
    )


@pytest.mark.timeout(1800)
def test_engine_segmented_prefill_matches_reference(
    tiny_engine_checkpoint, restore_registry, tmp_path
):
    """One prompt longer than the token budget, prefilled in segmented chunks.

    ``max_num_batched_tokens`` 512 below a model length of 1024 turns on the
    plugin's default segmented prefill (``kv_segment_size_buckets`` [512]),
    so the second prefill chunk attends to the cached KV of the first.
    """
    from vllm import ModelRegistry

    _require_fork()
    path, text, weights = tiny_engine_checkpoint
    record_dir = str(tmp_path)
    ModelRegistry.register_model(restore_registry, _recording_factory(record_dir))

    generator = torch.Generator().manual_seed(7)
    prompt = torch.randint(0, 128000, (SEGMENTED_PROMPT_LEN,), generator=generator)
    prompts_ids = [prompt.tolist()]
    rows, generated, _, records = _run_engine(
        path, record_dir, prompts_ids, SEGMENTED_MODEL_LEN, SEGMENTED_CHUNK
    )
    assert [r["kv_segment_size_buckets"] for r in records] == [[SEGMENTED_CHUNK]] * TP
    _assert_matches_reference(
        text, weights, prompts_ids, generated, rows, "tiny/engine/segmented"
    )
