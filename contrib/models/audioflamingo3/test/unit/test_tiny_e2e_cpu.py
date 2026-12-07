# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end audio request through vLLM in CPU mode. CPU only.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint (``audioflamingo3_reference.save_tiny_checkpoint``: 2 text layers
and 2 audio layers with the head geometry of the real checkpoint, the real
vocabulary, tokenizer and processor). One request carries the test clip:

- the front end treats the registered factory as a multimodal model and runs
  vLLM's Audio Flamingo 3 processor, which expands the ``<sound>`` placeholder;
- the platform turns ``"encoder_graph_shapes": [[1536, 1]]`` into the block
  size and the block-count bucket of the encoder;
- the runner sizes the on-device encoder cache, warms up the audio encoder,
  and calls ``embed_multimodal``, which writes the audio embeddings into the
  cache;
- the prefill graph merges them into the prompt through the encoder slot
  mapping, then the decode steps run with on-device greedy sampling.

The raw logits of the whole vocabulary come back through
``logprobs_mode="raw_logits"``. The HF ``AudioFlamingo3ForConditionalGeneration``
gives the reference: the test feeds the vLLM tokens back into HF in FP32 and
in BF16 (teacher forcing). The L-inf error of the vLLM logits against FP32
must be at most 5x the HF BF16 error, with a floor of 1% of the largest FP32
logit. The test also checks that vLLM's expanded prompt ids are the HF
processor's ids.

The engine runs at TP 1: one rank with the 28 Q heads and 4 KV heads of the
text decoder and the 4 audio heads. ``test_tiny_model_cpu.py`` runs the model
at TP 2.

The test registers the architecture with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine core runs in
this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP worker is
forked from it, so the registration is in effect everywhere the model is
built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/audioflamingo3/test/unit -v
"""

import importlib.util
import os
import pathlib
import shutil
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
    name = "contrib_audioflamingo3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("audioflamingo3_reference")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    """Fail, not skip, outside CPU mode: a skip would hide a wrong setup."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail(
            "This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1). Set it and run again."
        )


# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core runs in this process.
#   The TP worker still starts in its own process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP = 1
INSTRUCTION = "Describe this audio."
MAX_MODEL_LEN = 512
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# vLLM's worker message queues reserve this much /dev/shm (sparse) at startup
# and refuse to start with less free space.
MIN_SHM_BYTES = 512 * 1024 * 1024


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_audioflamingo3_e2e"))
    return _reference.save_tiny_checkpoint(path)


def _generate(model_dir: str, prompt_ids: list[int], clip):
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    ModelRegistry.register_model(
        _reference.ARCHITECTURE,
        _local_src.load().AudioFlamingo3ForConditionalGeneration,
    )
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP,
        # Run the worker in a forked process, also at TP 1. An in-process
        # worker would leave vLLM's tensor parallel group set in this process,
        # and the MPExecutor workers that later tests fork from it would then
        # fail ("tensor model parallel group is already initialized").
        distributed_executor_backend="mp",
        dtype="bfloat16",
        # The prompt prefills in one step, so segmented prefill is off.
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=1,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        limit_mm_per_prompt={"audio": 1},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            },
            "encoder_neuron_config": {
                "encoder_graph_shapes": [[1536, 1]],
                "tp_size": TP,
            },
        },
    )
    try:
        prompt = TokensPrompt(
            prompt_token_ids=_reference.collapse_sound_runs(prompt_ids),
            multi_modal_data={"audio": (clip, _reference.SAMPLING_RATE)},
        )
        outputs = llm.generate(
            [prompt],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert len(outputs) == 1
    return outputs[0]


def _hf_teacher_forced_logits(model_dir, inputs, tokens, dtype):
    model = _reference.load_hf_model(model_dir, dtype)
    prompt_ids = inputs["ids"]
    with torch.no_grad():
        ids = torch.tensor([prompt_ids + tokens], dtype=torch.long)
        logits = (
            model(
                input_ids=ids,
                input_features=inputs["input_features"].to(dtype),
                input_features_mask=inputs["input_features_mask"],
            )
            .logits[0]
            .float()
        )
    # Row i gives the logits that select generated token i.
    start = len(prompt_ids) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.timeout(3600)
def test_audio_request_matches_hf(tiny_checkpoint):
    """An audio request through vLLM gives the HF logits (three-way)."""
    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.fail(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    processor = _reference.load_processor(tiny_checkpoint)
    clip = _reference.make_audio_clip()
    inputs = _reference.audio_prompt(processor, clip, INSTRUCTION)
    prompt_ids = inputs["ids"]
    assert prompt_ids.count(_reference.AUDIO_TOKEN_ID) == _reference.CLIP_AUDIO_TOKENS

    output = _generate(tiny_checkpoint, prompt_ids, clip)
    assert list(output.prompt_token_ids) == prompt_ids, (
        "vLLM expanded the <sound> placeholder to other prompt ids than the HF "
        "processor."
    )
    completion = output.outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token."

    ref = {
        dtype: _hf_teacher_forced_logits(tiny_checkpoint, inputs, tokens, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    ref_fp32, ref_bf16 = ref[torch.float32], ref[torch.bfloat16]
    vocab_size = ref_fp32.shape[-1]

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert ids == list(range(vocab_size)), (
            f"Step {step}: vLLM returned {len(ids)} logits, not {vocab_size}."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        assert torch.isfinite(got).all(), f"Step {step}: non-finite logits."
        tgt_err = (got - ref_fp32[step]).abs().max().item()
        base_err = max((ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor)
        print(
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )
