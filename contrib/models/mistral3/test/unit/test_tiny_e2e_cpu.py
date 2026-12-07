# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end text requests through vLLM in CPU mode. CPU only.

The test runs the full vLLM pipeline on CPU with a random-weight tiny
checkpoint (``mistral3_reference.save_tiny_checkpoint``: 2 text layers, one
Pixtral layer, the real vocabulary and tokenizer, and a
``consolidated.safetensors`` file that the loader must skip), at TP 2, with the
engine arguments of the README (``config_format="hf"``, ``tokenizer_mode="hf"``,
one prefill step, on-device greedy sampling):

- the front end treats the registered factory as a text generation model;
- the platform adds an encoder config for the vision config of the checkpoint,
  and the factory ignores it;
- the runner builds the model through ``from_configs``, loads the index
  shards, runs the padded prefill and the decode steps.

The raw logits of the whole vocabulary come back through
``logprobs_mode="raw_logits"``. The HF ``Mistral3ForConditionalGeneration``
gives the reference: the test feeds the vLLM tokens back into HF in FP32 and in
BF16 (teacher forcing). The L-inf error of the vLLM logits against FP32 must
be at most 5x the HF BF16 error, with a floor of 1% of the largest FP32
logit. The test also checks that a request with an image is rejected.

The test registers the architecture with vLLM's ``ModelRegistry`` before it
builds the engine (option 1 in ``contrib/README.md``). The engine core runs in
this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are
forked from it, so the registration is in effect everywhere the model is
built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mistral3/test/unit -v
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
    name = "contrib_mistral3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mistral3_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core subprocess hangs in CPU
#   mode. In-process mode prevents this. The TP workers still start.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP = 2
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
MAX_MODEL_LEN = 256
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
    path = str(tmp_path_factory.mktemp("tiny_mistral3_e2e"))
    return _reference.save_tiny_checkpoint(path)


def _generate(model_dir: str, prompt_ids: list[list[int]]):
    """Serve the prompts through vLLM. Return the outputs and the image error."""
    from PIL import Image
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.inputs import TokensPrompt

    ModelRegistry.register_model(
        _reference.ARCHITECTURE,
        _local_src.load("factory").Mistral3ForConditionalGeneration,
    )
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=TP,
        # Run the workers in forked processes. An in-process worker would leave
        # vLLM's tensor parallel group set in this process, and the MPExecutor
        # workers that later tests fork from it would then fail.
        distributed_executor_backend="mp",
        dtype="bfloat16",
        config_format="hf",
        tokenizer_mode="hf",
        # The prompt prefills in one step, so segmented prefill is off.
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=len(prompt_ids),
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        num_gpu_blocks_override=32,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async path returns before it computes logprobs.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [len(prompt_ids)],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )
    image_error = None
    try:
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=-1
            ),
        )
        try:
            llm.generate(
                {
                    "prompt": "Describe the picture.",
                    "multi_modal_data": {"image": Image.new("RGB", (56, 56))},
                },
                SamplingParams(temperature=0.0, max_tokens=1),
            )
        # vLLM chooses the error type of the rejection.
        except Exception as e:
            image_error = e
    finally:
        llm.llm_engine.engine_core.shutdown()
    return outputs, image_error


def _hf_teacher_forced_logits(model_dir, prompt_ids, tokens, dtype):
    model = _reference.load_hf_model(model_dir, dtype)
    logits = _reference.hf_text_logits(model, prompt_ids + tokens)
    # Row i gives the logits that select generated token i.
    start = len(prompt_ids) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.usefixtures("dist_cleanup")
def test_text_requests_match_hf(tiny_checkpoint):
    """Two text requests through vLLM give the HF logits (three-way)."""
    if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < MIN_SHM_BYTES:
        pytest.skip(
            "vLLM worker queues need at least 512 MiB of free /dev/shm "
            "(for example docker run --shm-size=1g)."
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    prompt_ids = [tokenizer(p)["input_ids"] for p in PROMPTS]

    outputs, image_error = _generate(tiny_checkpoint, prompt_ids)
    assert image_error is not None, "vLLM accepted an image for the text model."
    print(f"image request error: {type(image_error).__name__}: {image_error}")

    assert len(outputs) == len(PROMPTS)
    for ids, output in zip(prompt_ids, outputs):
        assert list(output.prompt_token_ids) == ids
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token."

        ref_fp32 = _hf_teacher_forced_logits(
            tiny_checkpoint, ids, tokens, torch.float32
        )
        ref_bf16 = _hf_teacher_forced_logits(
            tiny_checkpoint, ids, tokens, torch.bfloat16
        )
        vocab_size = ref_fp32.shape[-1]
        assert vocab_size == _reference.TINY_TEXT_CONFIG["vocab_size"]

        # Greedy decoding: the first token is the FP32 argmax, up to BF16 ties.
        base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            ids_returned = sorted(step_logprobs)
            assert ids_returned == list(range(vocab_size)), (
                f"Step {step}: vLLM returned {len(ids_returned)} logits, not "
                f"{vocab_size}."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in ids_returned])
            assert torch.isfinite(got).all(), f"Step {step}: non-finite logits."
            assert int(got.argmax()) == token, f"Step {step}: not the greedy token."
            tgt_err = (got - ref_fp32[step]).abs().max().item()
            base_err = max(
                (ref_bf16[step] - ref_fp32[step]).abs().max().item(), base_floor
            )
            print(
                f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
                f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
                f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
            )
