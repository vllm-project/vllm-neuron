# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests of MiMo-V2 in CPU mode.

The tests load a seeded 3-layer checkpoint in the published layout
(``TINY_CONFIG`` in ``mimo_v2_test_utils``): one full-attention dense layer
and two sliding-window MoE layers with sinks, head_dim 192 with 64 rotary
channels, a fused FP8 ``qkv_proj`` in 2 chunks (the full-layer chunks have a
scale grid of their own), MXFP4 experts, and an 8-token window. The prompts
are longer than the window. CPU mode runs the torch fallbacks of the NF ops,
so these tests check the model code and the checkpoint layout, not the NKI
kernels.

* ``test_reference_matches_transformers``: ``MiMoV2Reference``, the
  transcription of the remote code that the integration test uses for its
  goldens, gives the logits of the transformers ``MiMoV2FlashForCausalLM``
  (the same text decoder) in fp32, in one forward and through its KV cache.
* ``test_tiny_logits_match_reference``: the model in fp32 at TP 1, with the
  paged KV cache built by hand, prefill of each prompt and a batched decode.
* ``test_tiny_tp4_matches_tp1``: TP 4 on four threads (1 Q head, 1 KV head
  and 2 of 8 experts per rank) gives the TP 1 logits.
* ``test_tp4_engine_logits_match_reference``: the full vLLM offline pipeline
  at TP 4 in bf16 (registration, the serve overrides of a config with vision
  and audio sections, the multimodal ``from_configs`` call of the runner,
  factory checks, model build, ``load_weights``, prefill,
  decode, greedy on-device sampling and the raw-logit return), checked
  against the reference in fp32 and bf16.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mimo_v2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import dataclasses
import os

import pytest
import torch
from mimo_v2_test_utils import (
    ARCHITECTURE,
    TINY_CONFIG,
    load_reference,
    make_kv_caches,
    register_tiny_hf_config,
    run_prefill_then_decode,
    run_ranks,
    transformers_flash_model,
    write_tiny_checkpoint,
)

from vllm_neuron import envs
from vllm_neuron.accuracy.goldens.reference_logits import generate_reference_logits

from _local_src import src_module, src_package

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

config_mod = src_module("config")
model_mod = src_module("model")

TOL = dict(rtol=1e-4, atol=1e-4)
VOCAB = TINY_CONFIG["vocab_size"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    return write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mimo_e2e")))


def _model(tiny_dir, tp_state=(None, 1, 0), dtype=torch.float32):
    cfg = dataclasses.replace(
        config_mod.MiMoV2Config.from_configs(TINY_CONFIG), torch_dtype=dtype
    )
    model = model_mod.MiMoV2ForCausalLM(cfg, tp_state=tp_state)
    model.load_weights(tiny_dir, "cpu", None)
    make_kv_caches(model)
    return model.eval()


def _inputs():
    gen = torch.Generator().manual_seed(3)
    prompts = torch.randint(0, VOCAB, (2, 20), generator=gen)
    decode_ids = torch.randint(0, VOCAB, (2, 4), generator=gen)
    return prompts, decode_ids


def test_reference_matches_transformers(tiny_dir):
    """The remote-code transcription equals the transformers decoder in fp32."""
    ref = load_reference(tiny_dir, torch.float32)
    hf = transformers_flash_model(tiny_dir, torch.float32)
    prompts, _ = _inputs()
    with torch.no_grad():
        torch.testing.assert_close(
            ref(prompts).logits, hf(input_ids=prompts).logits, **TOL
        )
        # Through the KV cache: prefill, then 6 greedy decode steps.
        ours = generate_reference_logits(ref, prompts[:1], 6)
        theirs = generate_reference_logits(hf, prompts[:1], 6)
    torch.testing.assert_close(ours, theirs, **TOL)
    assert torch.equal(ours.argmax(-1), theirs.argmax(-1))


def test_reference_bf16_pass_runs_in_bf16(tiny_dir):
    """The bf16 reference computes in bf16 and stays close to fp32."""
    prompts, _ = _inputs()
    with torch.no_grad():
        fp32 = load_reference(tiny_dir, torch.float32)(prompts).logits
        out = load_reference(tiny_dir, torch.bfloat16)(prompts).logits
    assert out.dtype == torch.bfloat16
    err = (out.float() - fp32).abs().max() / fp32.abs().max()
    assert 0 < err < 0.05


def test_tiny_logits_match_reference(tiny_dir):
    """The fp32 model loaded from the quantized files matches the reference."""
    ref = load_reference(tiny_dir, torch.float32)
    prompts, decode_ids = _inputs()
    with torch.no_grad():
        full = torch.cat((prompts, decode_ids), dim=1)
        expected = ref(full).logits[:, prompts.shape[1] - 1 :]
        actual = run_prefill_then_decode(_model(tiny_dir), prompts, decode_ids)
    torch.testing.assert_close(actual, expected, **TOL)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def test_tiny_tp4_matches_tp1(tiny_dir):
    """TP 4 with the experts sharded over the TP group gives the TP 1 logits."""
    tp = 4
    prompts, decode_ids = _inputs()
    with torch.no_grad():
        expected = run_prefill_then_decode(_model(tiny_dir), prompts, decode_ids)

    def rank_fn(rank, group):
        model = _model(tiny_dir, (group, tp, rank))
        assert model.model.layers[1].mlp.gate_up_proj.shape[0] == 2
        assert model.model.layers[0].self_attn.heads_per_rank == 1
        with torch.no_grad():
            return run_prefill_then_decode(
                model, prompts, decode_ids, rank=torch.tensor(rank, dtype=torch.int32)
            )

    for result in run_ranks(rank_fn, tp):
        torch.testing.assert_close(result, expected, **TOL)


# ── The vLLM engine at TP 4 ─────────────────────────────────────────────

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the registration below is in effect where the model is built.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}
ENGINE_TP = 4
MAX_MODEL_LEN = 256
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


@pytest.fixture
def _engine_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    register_tiny_hf_config()
    # vLLM ships its own MiMoV2ForCausalLM, so the contrib class must
    # replace it before the engine resolves the architecture. Pass the class
    # object: vLLM inspects a "module:Class" string in a fresh interpreter,
    # which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=ENGINE_TP,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        # As in serving: clear the quantization method, and the vision and
        # audio sections, without which vLLM resolves MiMoV2OmniForCausalLM.
        hf_overrides={
            "quantization_config": {},
            "vision_config": None,
            "audio_config": None,
        },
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


def _teacher_forced_logits(model, tokens: list[int]) -> torch.Tensor:
    with torch.no_grad():
        ids = torch.tensor([PROMPT + tokens], dtype=torch.long)
        logits = model(ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(PROMPT) - 1
    return logits[start : start + len(tokens)]


def test_tp4_engine_logits_match_reference(tiny_dir, _engine_env):
    """TP 4 through vLLM: the raw logits of every vocabulary id match the reference.

    The test feeds the vLLM tokens back into the reference in fp32 and in
    bf16 (teacher forcing). For each step, the largest error of the vLLM
    logits against fp32 must be at most 5x the bf16 reference error. The bf16
    reference error has a floor of 1% of the largest fp32 logit, about one
    bf16 rounding step at the logit scale.
    """
    from vllm import SamplingParams

    with _llm(tiny_dir) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": PROMPT}],
            SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=VOCAB
            ),
        )
    assert len(outputs) == 1
    completion = outputs[0].outputs[0]
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _teacher_forced_logits(load_reference(tiny_dir, torch.float32), tokens)
    ref_bf16 = _teacher_forced_logits(load_reference(tiny_dir, torch.bfloat16), tokens)

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
        assert sorted(step_logprobs) == list(range(VOCAB)), (
            f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
            f"{VOCAB}. Check max_logprobs=-1."
        )
        got = torch.tensor([step_logprobs[i].logprob for i in range(VOCAB)])
        fp32 = ref_fp32[step]
        bf16 = ref_bf16[step]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: vLLM max |error| vs fp32 is {tgt_err:.4f}, above "
            f"{LINF_RATIO}x the bf16 reference error {base_err:.4f}."
        )
        # Greedy sampling picks the largest raw logit.
        assert token == int(got.argmax()), f"Step {step}: token is not the argmax."
