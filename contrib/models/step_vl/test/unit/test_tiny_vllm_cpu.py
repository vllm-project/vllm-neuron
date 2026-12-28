# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Step3-VL served through vLLM's ``LLM(...)`` in CPU mode, TP 2.

The test saves the tiny random checkpoint of ``test/step_vl_reference.py``
(the head geometry of Step3-VL-10B with 2 layers and a 1024-token vocabulary)
with the checkpoint's own remote config class (``configuration_step_vl.py``
of the pinned revision), so vLLM loads the top-level config as it does for
the real checkpoint (``trust_remote_code``). It then runs the full vLLM
pipeline on the CPU: the registration of the factory, vLLM's text-model
routing, the model build, the weight loading, one prefill, decode steps,
on-device greedy sampling and the raw-logit return. It runs twice:

- ``v2``: the default engine, which serves a text model on Neuron Model
  Runner V2, as the integration test does;
- ``v1``: ``enforce_eager=True``, which Model Runner V2 does not serve, so the
  engine falls back to Model Runner V1. The platform adds an
  ``encoder_neuron_config`` for the ``vision_config`` of the checkpoint, and
  V1 passes it to the factory, which still builds the text decoder.

Accuracy rule: the test feeds the vLLM tokens back into the HF
``Qwen3ForCausalLM`` reference in FP32 and in BF16 (teacher forcing) and
compares every vocabulary id of every step three-way with
``assert_close_three_way`` at its default thresholds.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1), replacing vLLM's
own ``StepVLForConditionalGeneration`` entry. The engine core runs in this
process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked
from it, so the registration is in effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/step_vl/test/unit -v
"""

import contextlib
import importlib.util
import json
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
    name = "contrib_step_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step_vl_reference")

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

# 32 Q heads and 8 KV heads: TP 2 gives each rank 16 Q heads and 4 KV heads.
TP_SIZE = 2
VOCAB_SIZE = _reference.TINY_TEXT_CONFIG["vocab_size"]
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
MAX_MODEL_LEN = 128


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
    path = _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_step_vl_vllm"))
    )
    remote_config = "configuration_step_vl.py"
    shutil.copy(os.path.join(_reference.config_dir(), remote_config), path)
    config_json = os.path.join(path, "config.json")
    with open(config_json) as f:
        config = json.load(f)
    # The auto_map of the real checkpoint, for the config class only.
    config["auto_map"] = {"AutoConfig": "configuration_step_vl.StepRoboticsConfig"}
    with open(config_json, "w") as f:
        json.dump(config, f, indent=2)
    return path


@contextlib.contextmanager
def _llm(model_dir: str, enforce_eager: bool):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM has its own StepVLForConditionalGeneration, so the contrib class
    # must replace it in the registry before the engine resolves the
    # architecture. Pass the class object: vLLM inspects a "module:Class"
    # string in a fresh interpreter, which cannot import the package that
    # _local_src loaded.
    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().StepVLForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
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
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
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


def _hf_teacher_forced_logits(model_dir: str, tokens: list[int], dtype):
    """Return the HF logits rows that select each generated token."""
    model = _reference.load_text_reference(model_dir, dtype)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(PROMPT) - 1
    return [logits[start + i] for i in range(len(tokens))]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("enforce_eager", [False, True], ids=["v2", "v1"])
def test_tp2_logits_match_hf(tiny_checkpoint, enforce_eager):
    """The vLLM raw logits of every vocabulary id match the HF reference."""
    from vllm import SamplingParams

    with _env(_ENV_OVERRIDES):
        with _llm(tiny_checkpoint, enforce_eager) as llm:
            outputs = llm.generate(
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

    ref_fp32 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_checkpoint, tokens, torch.bfloat16)
    # The greedy token of each step has the largest returned logit.
    for step, (token, row) in enumerate(zip(tokens, ours)):
        assert row[token] == row.max(), f"Step {step}: token is not the argmax."
    assert_close_three_way(
        ref_fp32, ref_bf16, ours, name=f"tiny_vllm/tp2/eager={enforce_eager}"
    )
