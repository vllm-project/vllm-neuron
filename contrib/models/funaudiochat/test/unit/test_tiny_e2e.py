# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the Fun-Audio-Chat text decoder through vLLM in CPU mode.

The test runs the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
checkpoint: vLLM reads the nested ``config.json`` (``model_type``
``funaudiochat``) with its own ``FunAudioChatConfig``, resolves the
architecture to the factory of this folder, and runs the model build, the
weight loading, prefill, decode and on-device greedy sampling. The HF
``Qwen3ForCausalLM`` of ``test/funaudiochat_reference.py`` gives the
independent reference.

The tiny checkpoint (``funaudiochat_reference.save_tiny_checkpoint``) has the
tensor names, the two-file index and the nested config of the real
checkpoint, with 8 Q heads and 2 KV heads of head_dim 128: at TP 2 a rank gets
4 Q heads and 1 KV head, as a rank of the 8B model gets at TP 8. The 37-token
prompt prefills in a 128-token bucket, so the prefill KV write also gets
padding slots.

``test_tp2_logits_match_hf`` runs twice: once through the NKI kernels in the
simulator (``NKI_SIMULATOR=1``, the device code path, including the prefill
attention kernel with the softmax scale of ``src/prefill_attention.py``) and
once through the torch fallback of the plugin (``NKI_SIMULATOR=0``).

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing) and compares the raw logits of every vocabulary id three
ways with ``vllm_neuron.accuracy.testing.assert_close_three_way``: the vLLM
error against FP32 against the BF16 reference error.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine (contrib/README.md, option 1). The engine core runs
in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect where the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/funaudiochat/test/unit/test_tiny_e2e.py -v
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
    name = "contrib_funaudiochat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("funaudiochat_reference")

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process. The
#   TP workers are still forked from it.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP_SIZE = 2
NUM_HEADS, NUM_KV_HEADS = 8, 2
VOCAB = _reference.tiny_config_json(NUM_HEADS, NUM_KV_HEADS)["text_config"][
    "vocab_size"
]
PROMPT = list(range(3, 40))
MAX_TOKENS = 4


@pytest.fixture(scope="module", autouse=True)
def _require_cpu_mode():
    """Fail early outside CPU mode: the test runs the engine on the host CPU."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Run this test with VLLM_NEURON_CPU_MODE=1.")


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
def tiny_dir(tmp_path_factory):
    """Make a random-weight tiny Fun-Audio-Chat checkpoint, one time."""
    return _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_funaudiochat_e2e")), NUM_HEADS, NUM_KV_HEADS
    )


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    ModelRegistry.register_model(
        _reference.ARCHITECTURE, _local_src.load().FunAudioChatForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        block_size=128,
        tensor_parallel_size=TP_SIZE,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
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
    """Return the HF logits that select each generated token, ``[len(tokens), VOCAB]``."""
    model = _reference.load_text_reference(
        model_dir, dtype, attn_implementation="eager"
    )
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_vllm_serves_text_model(tiny_dir):
    """vLLM reads the nested config and serves the architecture as a text model."""
    from vllm.transformers_utils.config import get_config

    hf_config = get_config(tiny_dir, trust_remote_code=False)
    assert type(hf_config).__name__ == "FunAudioChatConfig"
    assert hf_config.text_config.num_attention_heads == NUM_HEADS
    # The factory builds the text config from that object.
    cfg = _local_src.load().FunAudioChatTextConfig.from_configs(hf_config)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (
        NUM_HEADS,
        NUM_KV_HEADS,
    )
    assert cfg.tie_word_embeddings is False


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
def test_tp2_logits_match_hf(tiny_dir, nki_simulator):
    """TP 2: the vLLM raw logits of every vocabulary id match the HF reference (three-way)."""
    from vllm import SamplingParams

    with _env({**_ENV_OVERRIDES, "NKI_SIMULATOR": nki_simulator}):
        with _llm(tiny_dir) as llm:
            outputs = llm.generate(
                [{"prompt_token_ids": PROMPT}],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    ignore_eos=True,
                    logprobs=VOCAB,
                ),
            )
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ours = []
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        assert sorted(step_logprobs) == list(range(VOCAB)), (
            f"Step {step} did not return the logits of every vocabulary id."
        )
        row = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB)])
        # Greedy sampling picks a token with the largest raw logit.
        assert row[token] == row.max(), f"Step {step}: token is not the argmax"
        ours.append(row)

    ref_fp32 = _hf_teacher_forced_logits(tiny_dir, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(tiny_dir, tokens, torch.bfloat16)
    assert_close_three_way(
        [ref_fp32[i] for i in range(MAX_TOKENS)],
        [ref_bf16[i] for i in range(MAX_TOKENS)],
        ours,
        name=f"tiny_e2e/{'nki' if nki_simulator == '1' else 'torch'}",
    )
