# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end tests of Glm4MoeLite in CPU mode.

The tests use a random-weight tiny checkpoint in the key layout of the
published checkpoint (one tensor for each expert), and the transformers
``Glm4MoeLiteForCausalLM`` as the independent reference. CPU mode runs the
PyTorch paths of the kernels. The vLLM tests also run with the NKI kernels on
the NKI CPU simulator (``NKI_SIMULATOR=1``), which checks the kernel calls of
the model on CPU; it does not measure device numerics.

The tiny config keeps the structure of the released model: MLA with a
low-rank Q path and 256-dim heads (192 no-RoPE + 64 RoPE), interleaved RoPE,
one dense layer, then one MoE layer with 8 experts, a shared expert and a
random router correction bias. 4 heads give 2 heads for each rank at TP 2.
Here every token selects all 8 experts: with fewer, a near tie of two router
scores can select a different expert in BF16 than in FP32 for one token, and
the logits of that token then differ for a reason that is not the model code.
``test_components.py`` checks the top-k choice and the correction bias.

1. ``MPExecutor`` at TP 2: the model is built through the factory, loads the
   tiny checkpoint with ``load_weights``, runs one 16-token prefill and 16
   decode steps on a paged KV cache, and its logits are compared with
   transformers in FP32 and in BF16 (three-way).
2. vLLM at TP 2 and LNC 2: the full pipeline (registration, model build,
   weight loading, the paged KV cache, prefill, decode and on-device greedy
   sampling) at batch 1 and batch 2, once with the PyTorch paths and once
   with the NKI kernels on the simulator. The test feeds the vLLM tokens back into
   transformers in FP32 and in BF16 (teacher forcing). For each step, the
   largest error of the vLLM logits against FP32 must be at most 5x the BF16
   reference error, with a floor of 1% of the largest FP32 logit, which is
   about one BF16 ULP at the logit scale.
3. The factory stops an engine (TP 1) whose token budget would split a
   prompt.

The vLLM tests register the contrib architecture with vLLM's
``ModelRegistry`` before they build the engine. The engine core runs in this
process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and the TP workers are forked
from it, so the registration is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/glm4_moe_lite/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import copy
import functools
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_glm4_moe_lite_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_lite_test_utils")

ARCHITECTURE = utils.ARCHITECTURE

# CPU-mode engine settings:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no HBM budget.
# - VLLM_MLA_DISABLE=1: the model keeps an expanded K/V cache, so vLLM must
#   size the cache from the K/V heads, not from the MLA latent.
# - NEURON_LOGICAL_NC_CONFIG=2: the LNC degree of the serving configuration
#   (README and integration test).
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "VLLM_MLA_DISABLE": "1",
    "NEURON_LOGICAL_NC_CONFIG": "2",
}

# MPExecutor test geometry: 16 prefill tokens fill block 1, and the 16
# decode steps fill block 2. Block 0 is the null block.
PROMPT_LEN = 16
DECODE_STEPS = 16
BLOCK_SIZE = 16
NUM_BLOCKS = 4

# The vLLM tests run twice: with the PyTorch paths of the kernels, and with
# the NKI kernels on the NKI CPU simulator. On the simulator, can_run_kernel()
# is True on CPU, so each layer takes the kernel path that it takes on a
# Neuron device (qkv, attention_cte with the 256-dim d-tiling, the decode
# attention and router kernels of this folder, output projection, MLP,
# moe_cte and moe_tkg), at the LNC 2 launch grid.
KERNEL_MODES = {
    "torch": {},
    "nki_simulator": {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"},
}

# vLLM test settings.
PROMPTS = [list(range(3, 103)), list(range(200, 270))]
MAX_TOKENS = 6
TOP_LOGPROBS = 5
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
def tiny_model(tmp_path_factory):
    """Write a random-weight tiny checkpoint in BF16, one time."""
    from safetensors import safe_open

    model_dir = str(tmp_path_factory.mktemp("tiny_glm4_moe_lite"))
    model = utils.make_tiny_hf_model(seed=42, num_experts_per_tok=8)
    utils.write_tiny_checkpoint(model_dir, model)
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert keys == utils.checkpoint_keys(2, 8)
    return model_dir, model


# =============================================================================
# 1. MPExecutor at TP 2
# =============================================================================


def test_tp2_prefill_decode_logits_match_transformers(tiny_model):
    """Prefill and decode logits match transformers (three-way)."""
    from vllm_neuron.accuracy.testing import assert_close_three_way
    from vllm_neuron.utils.executor import MPExecutor

    model_dir, hf_bf16 = tiny_model
    hf_fp32 = copy.deepcopy(hf_bf16).float()
    world_size = 2

    torch.manual_seed(42)
    vocab = hf_bf16.config.vocab_size
    total_len = PROMPT_LEN + DECODE_STEPS
    input_ids = torch.randint(3, vocab, (total_len,), dtype=torch.int64)
    ref_fp32 = utils.hf_full_logits(hf_fp32, input_ids)
    ref_bf16 = utils.hf_full_logits(hf_bf16, input_ids)

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(
            utils.load_full_model_harness,
            _local_src.load().Glm4MoeLiteForCausalLM,
            model_dir,
            NUM_BLOCKS,
            BLOCK_SIZE,
            "cpu",
        ),
        device="cpu",
    )
    num_layers = hf_bf16.config.num_hidden_layers
    block_table = torch.tensor([[1, 2]], dtype=torch.int32)

    def slots(positions: torch.Tensor) -> torch.Tensor:
        blocks = block_table[0, positions // BLOCK_SIZE].long()
        return blocks * BLOCK_SIZE + positions % BLOCK_SIZE

    positions = torch.arange(PROMPT_LEN)
    executor.dispatch(
        input_ids[:PROMPT_LEN],
        positions.to(torch.int32),
        utils.make_attn_metadata(
            num_layers, PROMPT_LEN, slots(positions), BLOCK_SIZE, block_table
        ),
        torch.arange(PROMPT_LEN, dtype=torch.int64),
    )
    prefill_outputs = executor.collect(timeout=600)

    # Each decode step reads the KV of the prefill and of the earlier steps.
    decode_outputs = [[] for _ in range(world_size)]
    for pos in range(PROMPT_LEN, total_len):
        position = torch.tensor([pos])
        executor.dispatch(
            input_ids[pos : pos + 1],
            position.to(torch.int32),
            utils.make_attn_metadata(
                num_layers, 1, slots(position), BLOCK_SIZE, block_table
            ),
            torch.tensor([0], dtype=torch.int64),
        )
        for rank, output in enumerate(executor.collect(timeout=600)):
            decode_outputs[rank].append(output.float())

    for rank in range(world_size):
        prefill = prefill_outputs[rank].float()
        assert prefill.shape == (PROMPT_LEN, vocab)
        assert len(decode_outputs[rank]) == DECODE_STEPS
        assert_close_three_way(
            baseline=ref_fp32[:PROMPT_LEN],
            expected=ref_bf16[:PROMPT_LEN],
            actual=prefill,
            name=f"tiny_prefill_logits/tp{world_size}/rank{rank}",
        )
        assert_close_three_way(
            baseline=[ref_fp32[p : p + 1] for p in range(PROMPT_LEN, total_len)],
            expected=[ref_bf16[p : p + 1] for p in range(PROMPT_LEN, total_len)],
            actual=decode_outputs[rank],
            name=f"tiny_decode_logits/tp{world_size}/rank{rank}",
        )


# =============================================================================
# 2. vLLM at TP 2
# =============================================================================


def _make_llm(
    model_dir: str,
    max_num_seqs: int,
    max_num_batched_tokens: int = 256,
    tp_size: int = 2,
):
    from vllm import LLM, ModelRegistry

    # vLLM ships its own Glm4MoeLiteForCausalLM, so the contrib class must
    # replace that entry before the engine resolves the architecture.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Glm4MoeLiteForCausalLM)
    return LLM(
        model=model_dir,
        max_num_seqs=max_num_seqs,
        max_model_len=256,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=32,
        tensor_parallel_size=tp_size,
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
                "num_seqs_buckets": [max_num_seqs],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


@contextlib.contextmanager
def _llm(model_dir: str, max_num_seqs: int):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    llm = _make_llm(model_dir, max_num_seqs)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompts):
    from vllm import SamplingParams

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
    return [o.outputs[0] for o in outputs]


def _hf_teacher_forced_logits(hf_model, prompt, tokens: list[int], dtype):
    model = copy.deepcopy(hf_model).to(dtype)
    source = {n: b for n, b in hf_model.named_buffers()}
    for name, buf in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            buf.data = source[name].float().clone()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_completion(hf_model, prompt, completion):
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == len(
        tokens
    ), "vLLM did not return logprobs for each generated token"

    ref_fp32 = _hf_teacher_forced_logits(hf_model, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(hf_model, prompt, tokens, torch.bfloat16)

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
            f"prompt of {len(prompt)} tokens, step {step}: token={token} "
            f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
            f"ratio={tgt_err / base_err:.2f}"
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


def _set_kernel_mode(monkeypatch, kernels: str) -> None:
    """Select the kernel paths. vLLM forks its workers with this environment."""
    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    for key, value in KERNEL_MODES[kernels].items():
        monkeypatch.setenv(key, value)


@pytest.mark.parametrize("kernels", list(KERNEL_MODES))
def test_vllm_tp2_batch1_logits_match_transformers(tiny_model, kernels, monkeypatch):
    """TP 2, batch 1: a 100-token prompt, then 6 greedy tokens."""
    _set_kernel_mode(monkeypatch, kernels)
    model_dir, hf_model = tiny_model
    with _llm(model_dir, max_num_seqs=1) as llm:
        (completion,) = _generate(llm, PROMPTS[:1])
    _check_completion(hf_model, PROMPTS[0], completion)


@pytest.mark.parametrize("kernels", list(KERNEL_MODES))
def test_vllm_tp2_batch2_logits_match_transformers(tiny_model, kernels, monkeypatch):
    """TP 2, batch 2: two prompts decode in one batch."""
    _set_kernel_mode(monkeypatch, kernels)
    model_dir, hf_model = tiny_model
    with _llm(model_dir, max_num_seqs=2) as llm:
        completions = _generate(llm, PROMPTS)
    for prompt, completion in zip(PROMPTS, completions):
        _check_completion(hf_model, prompt, completion)


def test_engine_rejects_a_split_prefill(tiny_model):
    """The factory stops a build whose token budget would split a prompt.

    A token budget of 128 is below the 256-token model length. A prompt
    longer than 128 tokens would then prefill in two steps, and the second
    step would not read the tokens of the first. The check runs when the
    engine builds the model, so it also shows that the factory sees the
    engine's vLLM config. TP 1 builds the model in this process, so the
    factory's error reaches the test unchanged.
    """
    model_dir, _ = tiny_model
    with pytest.raises(
        Exception, match="segmented prefill|prefills each prompt in one step"
    ):
        llm = _make_llm(
            model_dir, max_num_seqs=1, max_num_batched_tokens=128, tp_size=1
        )
        llm.llm_engine.engine_core.shutdown()
