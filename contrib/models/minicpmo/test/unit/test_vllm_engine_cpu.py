# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny MiniCPM-o checkpoint through the vLLM ``LLM(...)`` pipeline (CPU, TP 1).

The test builds a 2-layer random-weight checkpoint with the head geometry of
MiniCPM-o 2.6 (28 Q heads, 4 KV heads, head_dim 128) and a 512-token
vocabulary. Its ``config.json`` is the one of the pinned revision with the
tiny text fields, next to the checkpoint's config code files, so vLLM builds
the checkpoint's own ``MiniCPMOConfig`` with ``trust_remote_code=True``. That
config has a ``vision_config``, so the plugin fills in a default encoder
config, which the factory ignores. The engine then runs the model build on the
meta device, ``load_weights``, the prefill and decode graphs and the sampler.
The first greedy token must match the HF ``Qwen2ForCausalLM`` reference in
FP32; later tokens of a random-weight model can flip on a near tie, so only
the first token is a gate.

The test registers this folder's factory with vLLM's ``ModelRegistry`` before
it builds the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``). It initializes vLLM's distributed state
with a world size of 1 in this process, so this module runs after
``test_tiny_model_cpu.py``, whose forked TP 4 ranks need a clean state
(pytest runs the files in name order).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpmo/test/unit -v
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
    name = "contrib_minicpmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmo_reference")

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

TINY_VOCAB = 512
PROMPT = list(range(3, 13))
OUTPUT_TOKENS = 8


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
    path = str(tmp_path_factory.mktemp("tiny_minicpmo_engine"))
    return _reference.save_tiny_engine_checkpoint(path, vocab_size=TINY_VOCAB)


def test_llm_generate_tp1(tiny_engine_dir):
    """vLLM builds the factory from the checkpoint config and decodes greedily."""
    from vllm import LLM, ModelRegistry, SamplingParams

    model = _reference.load_text_reference(tiny_engine_dir, torch.float32)
    with torch.no_grad():
        reference = model.generate(
            torch.tensor([PROMPT]),
            max_new_tokens=OUTPUT_TOKENS,
            min_new_tokens=OUTPUT_TOKENS,
            do_sample=False,
        )[0, len(PROMPT) :].tolist()
    del model

    ModelRegistry.register_model(_reference.ARCHITECTURE, _local_src.load().MiniCPMO)
    llm = LLM(
        model=tiny_engine_dir,
        trust_remote_code=True,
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
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256]}},
    )
    try:
        # The architecture resolves to the factory of this folder, and vLLM
        # sees a text model.
        model_config = llm.llm_engine.model_config
        assert model_config.architectures == [_reference.ARCHITECTURE]
        assert not model_config.is_multimodal_model
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(temperature=0.0, max_tokens=OUTPUT_TOKENS, ignore_eos=True),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    tokens = list(outputs[0].outputs[0].token_ids)
    print(f"vLLM tokens {tokens}, HF FP32 tokens {reference}")
    assert len(tokens) == OUTPUT_TOKENS
    assert all(0 <= t < TINY_VOCAB for t in tokens), tokens
    assert tokens[0] == reference[0]
