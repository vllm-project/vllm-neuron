# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests of the Cohere Compass text decoder in CPU mode.

The tests run the full vLLM pipeline on CPU at TP 2 with a random-weight tiny
``CohereCompassForConditionalGeneration`` checkpoint (``test/cohere_compass_tiny.py``:
three sliding layers with M-RoPE and a 256-token window and one full NoPE
layer, 2 Q heads and 1 KV head per rank, a tied LM head with ``logit_scale``
0.25, and the ``fusion_config`` of the published checkpoint): model build by
the vLLM Neuron runner, weight loading (the checkpoint's vision tower is
skipped), prefill, decode through the paged KV cache, and on-device greedy
sampling. The HF ``CohereCompassForConditionalGeneration`` of transformers is
the independent reference. The cases:

- ``single_step``: a 600-token prompt, prefilled in one step
  (``NF.flash_attention`` with the window on the sliding layers). The decode
  steps then run on the block table that the runner trims to the window.
- ``segmented``: a 900-token prompt with ``max_num_batched_tokens`` 512, a
  segment size for which the runner turns segmented prefill on. The scheduler
  splits the prompt into two prefill steps, and segmented prefill
  (``NF.segmented_attention`` with the window) reads the first step from the
  KV cache. The second step is padded to the bucket, so its ``slot_mapping``
  has padding slots.
- ``batch2``: a 300-token and a 600-token prompt in one batch of two.

The engine runs at LNC 1, the tested setup, through the top-level
``logical_nc_config`` key of ``additional_config``, so that the
``NEURON_LOGICAL_NC_CONFIG`` of a trn2 host does not change it.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, the default ``max_linf_ratio`` of ``assert_close_three_way``.
The BF16 reference error has a floor of 1% of the largest FP32 logit, about one
BF16 ULP at the logit scale.

Two tests check the reference of the integration test on the tiny checkpoint:
``test_reference_path`` loads the HF model twice in one process (FP32, then
BF16) through ``init_hf_model`` with the config of ``reference_config``, and
checks that the incremental decode of ``generate_reference_logits`` gives the
logits of a full forward pass for a prompt past the window.
``test_reference_config_matches_fused_load`` checks, in a fresh process, that
the text logits with and without ``fusion_config`` are equal.

Each test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine, because vLLM maps the architecture to its own
class. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/cohere_compass/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_cohere_compass_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("cohere_compass_test_utils")
tiny = _local_src.helper("cohere_compass_tiny")

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# The LNC degree of the engine: LNC 1, the tested setup (see the module
# docstring). The platform writes it into NEURON_LOGICAL_NC_CONFIG of this
# process, so the env fixture restores that variable at teardown.
LOGICAL_NC_CONFIG = 1
_LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"

# The fusion_config of the published checkpoint.
FUSION_CONFIG = {"patch_embeddings": True}

TP_SIZE = 2
BLOCK_SIZE = 32
MAX_MODEL_LEN = 1024
MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


def _prompt(length: int, seed: int) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    # Ordinary ids, away from the special tokens at the start of the vocabulary
    # and the image tokens at 1000 to 1003.
    return torch.randint(8, 1000, (length,), generator=gen).tolist()


# name: (prompts, max_num_batched_tokens, prefill buckets)
CASES = {
    "single_step": ([_prompt(600, 1)], MAX_MODEL_LEN, [MAX_MODEL_LEN]),
    "segmented": ([_prompt(900, 2)], 512, [512]),
    "batch2": ([_prompt(300, 3), _prompt(600, 4)], MAX_MODEL_LEN, [MAX_MODEL_LEN]),
}


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E test. Restore them at teardown."""
    old = {k: os.environ.get(k) for k in (*_ENV_OVERRIDES, _LNC_ENV)}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    """Write the random-weight tiny checkpoint one time."""
    return tiny.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_cohere_compass")),
        fusion_config=FUSION_CONFIG,
    )


@contextlib.contextmanager
def _llm(model_dir: str, batch_size: int, max_num_batched_tokens: int, buckets):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM maps this architecture to its own multimodal class, so the contrib
    # class must replace that entry before the engine resolves it.
    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().CohereCompassForConditionalGeneration
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=batch_size,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=BLOCK_SIZE,
        tensor_parallel_size=TP_SIZE,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=512,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": buckets,
                "num_seqs_buckets": [batch_size],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, prompt, tokens, dtype):
    from transformers import CohereCompassForConditionalGeneration

    model = CohereCompassForConditionalGeneration.from_pretrained(
        model_dir,
        config=utils.reference_config(model_dir),
        dtype=dtype,
        attn_implementation="eager",
    ).eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_against_hf(model_dir: str, prompt: list[int], completion) -> None:
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"
    ref_fp32 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(model_dir, prompt, tokens, torch.bfloat16)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        ids = sorted(step_logprobs)
        assert token in ids
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        fp32 = ref_fp32[step, ids]
        bf16 = ref_bf16[step, ids]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"step {step}: token={token} tgt_linf={tgt_err:.5f} "
            f"base_linf={base_err:.5f} ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )
        # Greedy token: compare with the FP32 argmax when the margin is
        # larger than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(ref_fp32[step], 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )


@pytest.mark.parametrize("case", list(CASES))
def test_tp2_logits_match_hf(tiny_dir, case):
    """TP 2: the vLLM raw logits match the HF reference (three-way)."""
    from vllm import SamplingParams

    prompts, max_num_batched_tokens, buckets = CASES[case]
    assert all(len(p) > tiny.SLIDING_WINDOW for p in prompts)
    with _llm(tiny_dir, len(prompts), max_num_batched_tokens, buckets) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=TOP_LOGPROBS,
            ),
        )
    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs):
        assert list(output.prompt_token_ids) == prompt
        _check_against_hf(tiny_dir, prompt, output.outputs[0])


def test_reference_path(tiny_dir):
    """The golden reference loads two times in one process and decodes like HF."""
    from transformers import CohereCompassForConditionalGeneration

    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
    )
    from vllm_neuron.accuracy.goldens.reference_model import init_hf_model

    config = utils.reference_config(tiny_dir)
    assert config.fusion_config is None
    assert config.torch_dtype == torch.bfloat16
    model = init_hf_model(tiny_dir, torch.float32, config=config)
    assert isinstance(model, CohereCompassForConditionalGeneration)
    # The second load of the golden reference (the BF16 pass).
    bf16_model = init_hf_model(tiny_dir, torch.bfloat16, config=config)
    assert next(bf16_model.parameters()).dtype == torch.bfloat16
    del bf16_model

    prompt = _prompt(400, 5)
    input_ids = torch.tensor([prompt])
    logits = generate_reference_logits(model, input_ids, MAX_TOKENS)
    assert tuple(logits.shape) == (MAX_TOKENS, 1, tiny.VOCAB_SIZE)
    tokens = logits.argmax(dim=-1)[:, 0].tolist()
    with torch.no_grad():
        full = model(input_ids=torch.tensor([prompt + tokens])).logits[0].float()
    expected = full[len(prompt) - 1 : len(prompt) - 1 + MAX_TOKENS]
    torch.testing.assert_close(logits[:, 0].float(), expected, rtol=1e-4, atol=1e-4)


_FUSED_LOAD_CHECK = textwrap.dedent(
    """
    import sys

    import torch
    from transformers import AutoConfig, CohereCompassForConditionalGeneration

    model_dir = sys.argv[1]
    # The load of the golden reference: fusion_config removed.
    config = AutoConfig.from_pretrained(model_dir)
    config.fusion_config = None
    plain = CohereCompassForConditionalGeneration.from_pretrained(
        model_dir, config=config, dtype=torch.float32
    ).eval()
    assert not type(plain.model.visual.patch_embed).__name__.startswith("Fused")
    # The default load: fusion_config from config.json. It patches the HF
    # classes of this process, so it runs after the plain load.
    fused = CohereCompassForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32
    ).eval()
    assert type(fused.model.visual.patch_embed).__name__.startswith("Fused")
    ids = torch.randint(8, 1000, (1, 300), generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        a = fused(input_ids=ids).logits
        b = plain(input_ids=ids).logits
    assert torch.equal(a, b), (a - b).abs().max().item()
    print("fused and plain text logits are equal")
    """
)


def test_reference_config_matches_fused_load(tiny_dir):
    """Without fusion_config, a text prompt gives the logits of the default load.

    The check runs in a fresh process: a load with ``fusion_config`` patches
    the HF classes of its process, and a second such load raises.
    """
    result = subprocess.run(
        [sys.executable, "-P", "-c", _FUSED_LOAD_CHECK, tiny_dir],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "fused and plain text logits are equal" in result.stdout
