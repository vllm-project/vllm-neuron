# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests of the Qwen3.6 MoE text model in CPU mode.

The tests run the full vLLM pipeline on CPU at TP 2 with random-weight tiny
``Qwen3_5MoeForConditionalGeneration`` checkpoints (``test/qwen36_test_utils.py``:
4 layers, two Gated DeltaNet layers and two gated full-attention layers, 8
experts with top-2 routing and a shared expert, a vision tower that the
model does not load). The FP8 checkpoint stores the same projections in FP8
with 128 x 128 block scales as the published checkpoint. Each test covers
the model build by the vLLM Neuron runner, the FP8 weight loading, prefill,
decode through the paged KV cache and the linear-attention state, and
on-device greedy sampling. The HF ``Qwen3_5MoeForConditionalGeneration`` of
transformers, loaded as the golden reference of the integration test loads it
(``load_hf_reference`` in ``test/qwen36_test_utils.py``: the FP8 weights
dequantized by the FP8 dequantization of transformers), is the independent
reference. The cases:

- ``single``: one 100-token prompt.
- ``batch2``: a 30-token and a 160-token prompt in one batch. The decode of
  the first prompt crosses a KV block boundary.
- ``bf16_checkpoint``: the BF16 variant of the tiny checkpoint (no scale
  tensors), one 100-token prompt.
- ``chunked``: a 300-token prompt with ``max_num_batched_tokens`` 128. The
  scheduler splits the prompt into three prefill steps. Each step attends to
  the KV cache of the earlier steps and continues the conv and recurrent
  state that the earlier step saved.

The engine runs at LNC 2, the tested setup, through the top-level
``logical_nc_config`` key of ``additional_config``. The FP8 checkpoints use
``hf_overrides={"quantization_config": {}}``, as the serve command does.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error. The BF16 reference error has a floor of 1% of the largest
FP32 logit, about one BF16 ULP at the logit scale.

Three more tests check the engine config and the golden reference path:
``test_fp8_config_needs_hf_override``, ``test_engine_serves_text_model`` and
``test_reference_path``.

Each test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine, because vLLM maps the architecture to its own
class. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_6_35b_a3b_fp8/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_qwen3_6_35b_a3b_fp8_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("qwen36_test_utils")

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}
# The platform writes the LNC degree into NEURON_LOGICAL_NC_CONFIG of this
# process, so the env fixture restores that variable at teardown.
_LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"
LOGICAL_NC_CONFIG = 2

TP_SIZE = 2
MAX_MODEL_LEN = 512
MAX_TOKENS = 4
TOP_LOGPROBS = 5
NUM_BLOCKS = 64
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
HIDE_QUANTIZATION = {"quantization_config": {}}


def _prompt(length: int, seed: int) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(
        1, utils.TINY_TEXT_CONFIG["vocab_size"], (length,), generator=gen
    ).tolist()


# name: (checkpoint variant, prompts, max_num_batched_tokens)
CASES = {
    "single": ("fp8", [_prompt(100, 1)], MAX_MODEL_LEN),
    "batch2": ("fp8", [_prompt(30, 2), _prompt(160, 3)], MAX_MODEL_LEN),
    "bf16_checkpoint": ("bf16", [_prompt(100, 4)], MAX_MODEL_LEN),
    "chunked": ("fp8", [_prompt(300, 6)], 128),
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
def tiny_dirs(tmp_path_factory):
    """Write the FP8 and the BF16 random-weight tiny checkpoints one time."""
    return {
        variant: utils.make_tiny_checkpoint(
            str(tmp_path_factory.mktemp(f"tiny_qwen36_{variant}")),
            fp8=variant == "fp8",
        )
        for variant in ("fp8", "bf16")
    }


def _register():
    from vllm import ModelRegistry

    # vLLM maps this architecture to its own multimodal class, so the contrib
    # class must replace that entry before the engine resolves it.
    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().Qwen36MoeForConditionalGeneration
    )


def _engine_kwargs(batch_size: int, max_num_batched_tokens: int = MAX_MODEL_LEN):
    return dict(
        dtype="bfloat16",
        max_num_seqs=batch_size,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=max_num_batched_tokens,
        tensor_parallel_size=TP_SIZE,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=NUM_BLOCKS,
        hf_overrides=HIDE_QUANTIZATION,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [batch_size],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, batch_size: int, max_num_batched_tokens: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM

    _register()
    llm = LLM(
        model=model_dir,
        enforce_eager=True,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        **_engine_kwargs(batch_size, max_num_batched_tokens),
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model, prompt, tokens):
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_against_hf(refs, prompt: list[int], completion) -> None:
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"
    ref_fp32 = _hf_teacher_forced_logits(refs[torch.float32], prompt, tokens)
    ref_bf16 = _hf_teacher_forced_logits(refs[torch.bfloat16], prompt, tokens)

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
def test_tp2_logits_match_hf(tiny_dirs, case):
    """TP 2: the vLLM raw logits match the HF reference (three-way)."""
    from vllm import SamplingParams

    variant, prompts, max_num_batched_tokens = CASES[case]
    model_dir = tiny_dirs[variant]
    with _llm(model_dir, len(prompts), max_num_batched_tokens) as llm:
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
    refs = {
        dtype: utils.load_hf_reference(model_dir, dtype).eval()
        for dtype in (torch.float32, torch.bfloat16)
    }
    for prompt, output in zip(prompts, outputs):
        assert list(output.prompt_token_ids) == prompt
        _check_against_hf(refs, prompt, output.outputs[0])


def test_fp8_config_needs_hf_override(tiny_dirs):
    """Without the override, vLLM stops at the FP8 quantization config."""
    from vllm.engine.arg_utils import EngineArgs

    _register()
    kwargs = _engine_kwargs(1)
    kwargs.pop("hf_overrides")
    with pytest.raises(Exception, match="fp8 quantization is currently not supported"):
        EngineArgs(model=tiny_dirs["fp8"], **kwargs).create_engine_config()


def test_engine_serves_text_model(tiny_dirs):
    """With the override, vLLM builds a text MoE model with no quantization."""
    from vllm.engine.arg_utils import EngineArgs

    _register()
    config = EngineArgs(
        model=tiny_dirs["fp8"], **_engine_kwargs(1)
    ).create_engine_config()
    model_config = config.model_config
    assert model_config.quantization is None
    assert model_config.multimodal_config is None
    assert not model_config.is_hybrid
    assert model_config.is_moe


def test_reference_path(tiny_dirs):
    """The golden reference dequantizes the FP8 checkpoint and decodes like HF.

    ``load_hf_reference`` is the ``model_loader`` of the integration test. Each
    FP8 weight of the loaded model, including the stacked experts, equals the
    FP8 dequantization of transformers in the load dtype.
    """
    from transformers import Qwen3_5MoeForConditionalGeneration
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
    )

    path = tiny_dirs["fp8"]
    tensors = utils.read_tensors(path)
    dequant = Fp8Dequantize(None)
    layer = f"{utils.PREFIX}.layers.0"
    inter = utils.TINY_TEXT_CONFIG["moe_intermediate_size"]

    def expected(name, dtype):
        return dequant._dequantize_one(
            tensors[f"{name}.weight"], tensors[f"{name}.weight_scale_inv"], dtype
        )

    for dtype in (torch.float32, torch.bfloat16):
        model = utils.load_hf_reference(path, dtype)
        assert isinstance(model, Qwen3_5MoeForConditionalGeneration)
        params = dict(model.named_parameters())
        assert params[f"{layer}.linear_attn.out_proj.weight"].dtype == dtype
        checks = {
            f"{layer}.linear_attn.out_proj": params[
                f"{layer}.linear_attn.out_proj.weight"
            ],
            f"{utils.PREFIX}.layers.1.self_attn.q_proj": params[
                f"{utils.PREFIX}.layers.1.self_attn.q_proj.weight"
            ],
            f"{layer}.mlp.experts.3.gate_proj": params[
                f"{layer}.mlp.experts.gate_up_proj"
            ][3, :inter],
            f"{layer}.mlp.experts.3.up_proj": params[
                f"{layer}.mlp.experts.gate_up_proj"
            ][3, inter:],
            f"{layer}.mlp.experts.5.down_proj": params[
                f"{layer}.mlp.experts.down_proj"
            ][5],
        }
        for name, got in checks.items():
            assert torch.equal(got, expected(name, dtype)), name

    # The FP32 pass of the golden reference: its incremental decode gives the
    # logits of a full forward pass.
    model = utils.load_hf_reference(path, torch.float32)
    prompt = _prompt(80, 5)
    input_ids = torch.tensor([prompt])
    logits = generate_reference_logits(model, input_ids, MAX_TOKENS)
    assert tuple(logits.shape) == (MAX_TOKENS, 1, utils.TINY_TEXT_CONFIG["vocab_size"])
    tokens = logits.argmax(dim=-1)[:, 0].tolist()
    with torch.no_grad():
        full = model(input_ids=torch.tensor([prompt + tokens])).logits[0].float()
    expected_logits = full[len(prompt) - 1 : len(prompt) - 1 + MAX_TOKENS]
    torch.testing.assert_close(
        logits[:, 0].float(), expected_logits, rtol=1e-4, atol=1e-4
    )
