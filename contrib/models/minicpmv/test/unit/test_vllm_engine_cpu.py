# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny MiniCPM-V checkpoint through the vLLM ``LLM(...)`` pipeline (CPU, TP 1).

The test builds the 2-layer random-weight checkpoint of
``minicpmv_reference.save_tiny_engine_checkpoint`` (the head geometry of
MiniCPM-V 4, the LongRoPE settings of the pinned config, a 1024-token
vocabulary). Its ``config.json`` has ``model_type`` ``llama``, so vLLM reads
it with the transformers ``LlamaConfig``, the base class of the checkpoint's
``MiniCPMVConfig``, and runs no checkpoint code. The config keeps the
``MiniCPMV`` architecture and the ``vision_config`` of the pinned revision,
so the plugin fills in a default encoder config, which the factory ignores.
The engine then runs the model build on the meta device, ``load_weights``,
the prefill and decode graphs (the NKI kernels in the CPU simulator), the
on-device greedy sampler and the raw-logit return.

Accuracy rule: the test feeds the vLLM tokens back into the HF
``LlamaForCausalLM`` reference in FP32 and in BF16 (teacher forcing). On
every vocabulary id, the error of vLLM against FP32 must be at most 5x the
BF16 reference error, which has a floor of 1% of the largest FP32 logit
(about one BF16 ULP at the logit scale). The first greedy token must be the
FP32 argmax.

The test registers this folder's factory with vLLM's ``ModelRegistry`` before
it builds the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``). It initializes vLLM's distributed state
with a world size of 1 in this process, so this module runs after
``test_tiny_model_cpu.py``, whose forked TP 4 ranks need a clean state
(pytest runs the files in name order).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpmv/test/unit -v
"""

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
    name = "contrib_minicpmv_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmv_reference")

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="CPU-mode test. Set VLLM_NEURON_CPU_MODE=1.",
)

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the in-process registration is in effect where the model is built.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM, so the computed KV
#   budget is near zero.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   runs the NKI CPU simulator against a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
PROMPT = list(range(3, 40))
OUTPUT_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


@pytest.fixture(autouse=True, scope="module")
def _engine_env():
    """Set the env vars of the engine test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_engine_dir(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_minicpmv_engine"))
    return _reference.save_tiny_engine_checkpoint(path)


def _teacher_forced_logits(model, tokens: list[int]) -> torch.Tensor:
    """Return the logits that select each generated token. [OUTPUT_TOKENS, V]."""
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.timeout(3600)
def test_llm_generate_tp1(tiny_engine_dir):
    """vLLM builds the factory from the checkpoint config and decodes greedily."""
    from vllm import LLM, ModelRegistry, SamplingParams

    ModelRegistry.register_model(_reference.ARCHITECTURE, _local_src.load().MiniCPMV)
    llm = LLM(
        model=tiny_engine_dir,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        block_size=128,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [256],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        # The architecture resolves to the factory of this folder, and vLLM
        # sees a text model.
        model_config = llm.llm_engine.model_config
        assert model_config.architectures == [_reference.ARCHITECTURE]
        assert not model_config.is_multimodal_model
        assert hasattr(model_config.hf_config, "vision_config")
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(
                temperature=0.0,
                max_tokens=OUTPUT_TOKENS,
                ignore_eos=True,
                logprobs=VOCAB,
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == OUTPUT_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(tokens)

    fp32_rows = _teacher_forced_logits(
        _reference.load_text_reference(tiny_engine_dir, torch.float32), tokens
    )
    bf16_rows = _teacher_forced_logits(
        _reference.load_text_reference(tiny_engine_dir, torch.bfloat16), tokens
    )
    base_floor = BASE_FLOOR_FRACTION * fp32_rows.abs().max().item()
    for step, step_logprobs in enumerate(completion.logprobs):
        assert sorted(step_logprobs) == list(range(VOCAB)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
            f"{VOCAB}. Check max_logprobs=-1."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB)])
        fp32, bf16 = fp32_rows[step], bf16_rows[step]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"step {step}: token={tokens[step]} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )
    assert tokens[0] == fp32_rows[0].argmax().item()
