# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of LFM2-MoE in CPU mode.

The test runs the full vLLM pipeline on CPU with a random-weight tiny LFM2-MoE
checkpoint: registration, model build, weight loading (``load_weights``),
prefill, decode and on-device sampling. The HF ``Lfm2MoeForCausalLM`` of
transformers gives the independent reference. CPU mode runs the PyTorch paths
of the kernels, so this test checks the model code, the paged conv state and
the weight layout, not the NKI kernels.

The tiny config keeps the LFM2-MoE-specific paths:

* A hybrid stack: ShortConv layers 0 and 2, attention layers 1 and 3. Layer 0
  has a dense SwiGLU FFN, layers 1 to 3 have the sparse MoE FFN.
* The per-rank geometry of LFM2-8B-A1B at TP 16. TP 2 with 4 Q heads of 64 and
  2 KV heads gives 2 Q heads and 1 KV head for each rank. The ShortConv
  channel shard is 128, so its conv-state page (one head of 64) equals the
  attention page.
* Expert parallelism (``enable_expert_parallel``): 4 experts, 2 for each
  rank, with the sigmoid router, a random routing-only expert bias and top-2
  renormalization.
* Tied embeddings, and LNC 2, as in serving.

The checkpoint is saved in the layout of the published checkpoint: one
``w1``, ``w2`` and ``w3`` tensor for each expert, and no ``lm_head.weight``.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). For each step, the largest error of the vLLM logits against
FP32 must be at most 5x the BF16 reference error. The BF16 reference error
has a floor of 1% of the largest FP32 logit, which is about one BF16 ULP at the
logit scale.

A second test serves a 600-token prompt with a 512-token budget and a
1,024-token model length. Segmented prefill is then on, and the prompt
prefills in two steps: the second step reads the K/V of the first step and the
ShortConv state of the two tokens before it from the cache. The same accuracy
rule applies.

A third test builds an engine whose token budget would split a prompt
without segmented prefill, and checks that the factory stops the build.

The test registers the contrib architecture with vLLM's ``ModelRegistry``
before it builds the engine. The engine core runs in this process
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked from it,
so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/lfm2_moe/test/unit/test_tiny_lfm2_moe_e2e.py -v
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_lfm2_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

ARCHITECTURE = "Lfm2MoeForCausalLM"

# CPU-mode engine settings:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - NEURON_LOGICAL_NC_CONFIG=2: the LNC degree of the serving configuration
#   (README and integration test). The decode block-table padding depends on
#   the LNC degree, so the test runs the degree that serving uses.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_LOGICAL_NC_CONFIG": "2",
}

LAYER_TYPES = ["conv", "full_attention", "conv", "full_attention"]
NUM_EXPERTS = 4
TOP_K = 2
PROMPT = list(range(3, 40))
MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
# A larger router weight than the HF initializer gives clear gaps between the
# sigmoid expert scores. Then BF16 rounding does not change the expert choice,
# and the three-way comparison measures the model code, not a routing tie.
ROUTER_SCALE = 5.0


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


def _tiny_config():
    from transformers import Lfm2MoeConfig

    return Lfm2MoeConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        layer_types=list(LAYER_TYPES),
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        norm_topk_prob=True,
        use_expert_bias=True,
        routed_scaling_factor=1.0,
        conv_L_cache=3,
        conv_bias=False,
        max_position_embeddings=2048,
        norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


@pytest.fixture(scope="module")
def tiny_lfm2_moe_dir(tmp_path_factory):
    """Make a random-weight tiny LFM2-MoE checkpoint in BF16, one time."""
    from safetensors import safe_open
    from transformers import Lfm2MoeForCausalLM

    model_dir = str(tmp_path_factory.mktemp("tiny_lfm2_moe"))
    torch.manual_seed(42)
    model = Lfm2MoeForCausalLM(_tiny_config())
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Random norm weights make a wrong norm visible.
            if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("feed_forward.gate.weight"):
                param.copy_(torch.randn_like(param) * 0.02 * ROUTER_SCALE)
            elif param.dim() > 1:
                param.copy_(torch.randn_like(param) * 0.05)
        for name, buf in model.named_buffers():
            if name.endswith("expert_bias"):
                buf.copy_(0.05 * torch.randn_like(buf))
    model.to(torch.bfloat16).save_pretrained(model_dir)

    # The loader reads the layout of the published checkpoint.
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
        bias = f.get_tensor("model.layers.1.feed_forward.expert_bias")
    assert "model.layers.1.feed_forward.experts.0.w1.weight" in keys
    assert "model.layers.1.feed_forward.experts.0.w2.weight" in keys
    assert "model.layers.1.feed_forward.experts.0.w3.weight" in keys
    assert "model.layers.0.conv.conv.weight" in keys
    assert "lm_head.weight" not in keys
    assert torch.count_nonzero(bias) == NUM_EXPERTS
    return model_dir


def _make_llm(
    model_dir: str,
    tp_size: int,
    max_num_batched_tokens: int = 256,
    max_model_len: int = 256,
):
    from vllm import LLM, ModelRegistry

    # vLLM has its own Lfm2MoeForCausalLM, so the contrib class must replace
    # it in the registry before the engine resolves the architecture.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Lfm2MoeForCausalLM)
    return LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=32,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [max_num_batched_tokens],
                "num_seqs_buckets": [1],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, tp_size: int, **kwargs):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir, tp_size, **kwargs)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompt: list[int] = PROMPT):
    from vllm import SamplingParams

    outputs = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            logprobs=TOP_LOGPROBS,
        ),
    )
    assert len(outputs) == 1
    return outputs[0].outputs[0]


def _hf_teacher_forced_logits(
    model_dir: str, tokens: list[int], dtype, prompt: list[int] = PROMPT
):
    from transformers import Lfm2MoeForCausalLM

    model = Lfm2MoeForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_three_way(model_dir: str, completion, prompt: list[int]) -> None:
    """Compare the vLLM logits with HF FP32 and BF16 (teacher-forced)."""
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(model_dir, tokens, torch.float32, prompt)
    ref_bf16 = _hf_teacher_forced_logits(model_dir, tokens, torch.bfloat16, prompt)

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


def test_tp2_ep2_logits_match_hf(tiny_lfm2_moe_dir):
    """TP 2 with EP 2: the vLLM raw logits must match the HF reference (three-way)."""
    with _llm(tiny_lfm2_moe_dir, tp_size=2) as llm:
        completion = _generate(llm)
    _check_three_way(tiny_lfm2_moe_dir, completion, PROMPT)


def test_tp2_ep2_segmented_prefill_resumes_conv_state(tiny_lfm2_moe_dir):
    """A 600-token prompt prefills in two 512-token steps and matches HF.

    A token budget of 512 below the 1,024-token model length turns segmented
    prefill on. The second prefill step reads the K/V of the first step
    through the segmented attention, and each ShortConv layer reads the
    ``B * x`` state of the two tokens before the step from the cache.
    """
    prompt = [3 + (i * 37) % 500 for i in range(600)]
    with _llm(
        tiny_lfm2_moe_dir, tp_size=2, max_num_batched_tokens=512, max_model_len=1024
    ) as llm:
        completion = _generate(llm, prompt)
    _check_three_way(tiny_lfm2_moe_dir, completion, prompt)


def test_engine_rejects_chunked_prefill_without_segments(tiny_lfm2_moe_dir):
    """The factory stops a build that would split a prompt without segmented prefill.

    A token budget of 128 is below the 256-token context and is not a segment
    size, so segmented prefill stays off. A prompt longer than 128 tokens
    would then prefill in two steps, and the second step would not read the
    tokens of the first. The check runs when the engine builds the model, so
    it also shows that the factory sees the engine's vLLM config.
    """
    with pytest.raises(Exception, match="segmented prefill is off"):
        llm = _make_llm(tiny_lfm2_moe_dir, tp_size=1, max_num_batched_tokens=128)
        llm.llm_engine.engine_core.shutdown()
