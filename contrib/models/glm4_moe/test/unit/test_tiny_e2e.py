# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of GLM-4.5 MoE through vLLM in CPU mode.

The test runs the full vLLM offline pipeline on CPU at TP 8 with a seeded
random-weight tiny checkpoint in the key layout of the published one (one
tensor for each expert, a BF16 router weight and an FP32 correction bias):
registration, the factory checks, model build, weight loading
(``load_weights`` through ``SafetensorsCheckpoint`` and the load-time weight
check), prefill with sequence parallelism, decode on the paged KV cache,
on-device greedy sampling and the raw-logit return, at batch 2 with two
prompts of different lengths. The transformers ``Glm4MoeForCausalLM``, loaded
from the same checkpoint, gives the independent reference.

The tiny config (``TINY`` in ``test/glm4_moe_test_utils.py``, 2 layers) keeps
the GLM-4.5-Air paths: 12 Q heads for each of the 2 KV heads, padded to 16
slots; a partial RoPE over half of each head; QKV bias; a dense layer 0 and a
MoE layer with 16 experts, top-4 sigmoid routing with a correction bias and a
shared expert. At TP 8 each rank holds 4 Q slots and 1 KV head, every fourth
rank holds pad heads only, and 4 ranks share each KV head: the per-rank layout
of GLM-4.5-Air at TP 32. Each rank holds 2 routed experts.

Accuracy rule: the test feeds the vLLM tokens back into transformers in FP32
and in BF16 (teacher forcing). For each step, the largest error of the vLLM
logits over the whole vocabulary against FP32 must be at most 5x the BF16
reference error. The BF16 reference error has a floor of 1% of the largest
FP32 logit, which is about one BF16 ULP at the logit scale. Greedy sampling
must pick the argmax of the returned logits.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the registration in this process is
in effect where the model is built. CPU mode runs the torch paths, so this
test checks the model code and the checkpoint layout, not device numerics.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/glm4_moe/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_glm4_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_test_utils")

from vllm_neuron import envs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

ARCHITECTURE = utils.ARCHITECTURE

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

SEED = 42
TP = 8
MAX_MODEL_LEN = 256
PROMPTS = [list(range(3, 40)), list(range(300, 311))]
MAX_TOKENS = 6
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the environment of the tiny engine. Restore it at teardown."""
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    """Write the seeded tiny checkpoint in the published layout, one time."""
    from safetensors import safe_open

    model_dir = str(tmp_path_factory.mktemp("tiny_glm4_moe"))
    utils.write_tiny_checkpoint(model_dir, utils.make_tiny_hf_model(SEED))
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
        bias_dtype = f.get_slice("model.layers.1.mlp.gate.e_score_correction_bias")
        assert bias_dtype.get_dtype() == "F32"
    config = {**utils.PUBLISHED_CONFIG, **utils.TINY, "num_nextn_predict_layers": 0}
    assert keys == utils.published_checkpoint_keys(config)
    return model_dir


@contextlib.contextmanager
def _llm(model_dir: str):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    # vLLM ships its own Glm4MoeForCausalLM, so the contrib class must replace
    # it in the registry before the engine resolves the architecture. Pass the
    # class object: vLLM inspects a "module:Class" string in a fresh
    # interpreter, which cannot import the package that _local_src loaded.
    ModelRegistry.register_model(
        ARCHITECTURE, getattr(_local_src.src_package(), ARCHITECTURE)
    )
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=len(PROMPTS),
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=32,
        tensor_parallel_size=TP,
        enforce_eager=True,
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
                "num_seqs_buckets": [len(PROMPTS)],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _hf_teacher_forced_logits(model_dir: str, prompt, tokens, dtype):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def test_tp8_batch2_logits_match_transformers(checkpoint):
    """TP 8, batch 2: the vLLM raw logits of every vocabulary id match transformers."""
    from vllm import SamplingParams

    vocab = utils.TINY["vocab_size"]
    with _llm(checkpoint) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in PROMPTS],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=vocab,
            ),
        )
    assert len(outputs) == len(PROMPTS)

    for prompt, output in zip(PROMPTS, outputs):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == MAX_TOKENS
        assert completion.logprobs is not None and len(completion.logprobs) == len(
            tokens
        ), "vLLM did not return logprobs for each generated token"

        ref_fp32 = _hf_teacher_forced_logits(checkpoint, prompt, tokens, torch.float32)
        ref_bf16 = _hf_teacher_forced_logits(checkpoint, prompt, tokens, torch.bfloat16)

        base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
        for step, (token, step_logprobs) in enumerate(zip(tokens, completion.logprobs)):
            assert sorted(step_logprobs) == list(range(vocab)), (
                f"Step {step}: vLLM returned {len(step_logprobs)} logits, not all "
                f"{vocab}. Check max_logprobs=-1."
            )
            got = torch.tensor([step_logprobs[i].logprob for i in range(vocab)])
            fp32 = ref_fp32[step]
            bf16 = ref_bf16[step]
            tgt_err = (got - fp32).abs().max().item()
            base_err = max((bf16 - fp32).abs().max().item(), base_floor)
            print(
                f"prompt of {len(prompt)} tokens, step {step}: token={token} "
                f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
                f"ratio={tgt_err / base_err:.2f}"
            )
            assert tgt_err <= LINF_RATIO * base_err, (
                f"Step {step}: vLLM max |error| vs FP32 is {tgt_err:.4f}, above "
                f"{LINF_RATIO}x the BF16 reference error {base_err:.4f}."
            )
            # Greedy sampling picks the largest raw logit.
            assert token == int(got.argmax()), f"Step {step}: token is not the argmax."
