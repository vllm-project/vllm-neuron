# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the GritLM implementation through vLLM, in CPU mode.

The test runs the whole vLLM pipeline on CPU with a random-weight tiny
checkpoint: architecture resolution (``--runner auto`` gives text
generation), model build through the factory checks, weight loading, prefill,
decode with the in-kernel KV cache update, on-device greedy sampling and the
full-vocabulary raw logits. The transformers ``MistralForCausalLM`` is the
independent reference, as in the integration test.

The tiny checkpoint is a GritLM checkpoint: ``config.json`` has the ``GritLM``
architecture, ``model_type`` ``mistral``, the ``auto_map`` of the real
checkpoint (with no remote code next to it) and the 4096-token sliding window.
At TP 2 each rank has 4 query heads and 1 KV head of head_dim 128, as
GritLM-7B has at TP 8. TP 1 runs the same model on one worker. The LM head is
untied, and the norm weights are random so a norm in the wrong place changes
the logits.

Two prefill paths are covered:

- ``flash``: ``max_num_batched_tokens`` equals the model length, so the prompt
  runs in one step through ``NF.flash_attention``. This is the path of the
  device integration test.
- ``segmented``: ``max_num_batched_tokens`` 512 is below the model length
  1024. vLLM Neuron turns segmented prefill on by default for this supported
  segment size, so a 600-token prompt runs as two chunks through
  ``NF.qkv_proj`` with the in-kernel KV write and ``NF.segmented_attention``;
  the second chunk attends to the first chunk's K/V in the paged cache. The
  device integration test does not run this path.

Both model lengths are below the 4096-token window, so the HF reference with
the window and full causal attention give the same logits.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, with a floor of 1% of the largest FP32 logit for the BF16
error (about one BF16 ULP at the logit scale).

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the ``ModelRegistry`` registration
below is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/gritlm/test/unit/test_tiny_gritlm_e2e.py -v
"""

import contextlib
import os
import shutil

import pytest
import torch

from _local_src import src_package
from gritlm_test_utils import (
    ARCHITECTURE,
    FACTORY_CLASS,
    TINY_OVERRIDES,
    make_tiny_checkpoint,
)

# The CPU-mode environment of this test:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the registration below is in effect there. The TP workers are still
#   separate processes, forked from this one.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# vLLM's multiprocess executor gives each TP worker a 240 MiB shared-memory
# response queue in /dev/shm and refuses to start when /dev/shm has less free
# space. A container started with the docker default (64 MiB) cannot run the
# TP 2 engine; start it with --shm-size or --ipc=host. TP 1 runs in this
# process and does not need it.
_MIN_SHM_FREE_BYTES = 256 << 20

VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01

# name -> (prompt, max_model_len, max_num_batched_tokens, prefill buckets)
_PREFILL_CASES = {
    "flash": (list(range(3, 40)), 256, 256, [128, 256]),
    "segmented": ([3 + (7 * i) % 500 for i in range(600)], 1024, 512, [512]),
}


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars for the tiny E2E tests. Restore them at teardown."""
    if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
        pytest.skip("The tiny E2E test runs in CPU mode (VLLM_NEURON_CPU_MODE=1).")
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _skip_without_shm(tp_size: int) -> None:
    if tp_size == 1 or not os.path.isdir("/dev/shm"):
        return
    free = shutil.disk_usage("/dev/shm").free
    if free < _MIN_SHM_FREE_BYTES:
        pytest.skip(
            f"/dev/shm has {free >> 20} MiB free; vLLM's TP {tp_size} engine needs "
            f"{_MIN_SHM_FREE_BYTES >> 20} MiB. Start the container with "
            "--shm-size or --ipc=host."
        )


def _save_tiny_tokenizer(model_dir: str) -> None:
    """Save a word-level tokenizer with the tiny vocabulary and the GritLM specials.

    vLLM loads a tokenizer at startup. The test sends token ids, so the
    tokenizer only has to cover the vocabulary: ``<unk>``, ``<s>`` and ``</s>``
    have the ids 0, 1 and 2, as in the GritLM tokenizer.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"w{i}": i for i in range(3, VOCAB_SIZE)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(model_dir)


@pytest.fixture(scope="module")
def tiny_gritlm_dir(tmp_path_factory):
    """Make a random-weight tiny GritLM checkpoint in BF16, one time."""
    model_dir = str(tmp_path_factory.mktemp("tiny_gritlm"))
    make_tiny_checkpoint(model_dir)
    _save_tiny_tokenizer(model_dir)
    return model_dir


@contextlib.contextmanager
def _llm(
    model_dir: str,
    tp_size: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    buckets: list[int],
):
    """Yield an LLM. Shut down its engine core at exit, also after a failure."""
    from vllm import LLM, ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), FACTORY_CLASS))
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=128,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        # CPU mode sizes the KV cache from host memory; cap it.
        num_gpu_blocks_override=128,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": buckets,
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompt: list[int]) -> tuple[torch.Tensor, list[int]]:
    """Return the raw logits of every vocabulary id for each generated token.

    ``ignore_eos`` makes vLLM decode ``MAX_TOKENS`` tokens even when the random
    model picks the end-of-sequence id, and ``detokenize=False`` skips the
    text, which the comparison does not read.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    params = SamplingParams(
        temperature=0,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        logprobs=VOCAB_SIZE,
        detokenize=False,
    )
    (output,) = llm.generate([TokensPrompt(prompt_token_ids=prompt)], params)
    completion = output.outputs[0]
    assert len(completion.token_ids) == MAX_TOKENS
    rows = []
    for step, logprob_dict in enumerate(completion.logprobs):
        assert len(logprob_dict) == VOCAB_SIZE, f"step {step}: {len(logprob_dict)}"
        row = torch.full((VOCAB_SIZE,), -float("inf"))
        row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
            [lp.logprob for lp in logprob_dict.values()]
        )
        rows.append(row)
    return torch.stack(rows), list(completion.token_ids)


def _hf_teacher_forced_logits(model_dir: str, prompt: list[int], tokens, dtype):
    from transformers import MistralForCausalLM

    model = MistralForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("prefill", list(_PREFILL_CASES))
# TP 2 runs first. Its workers are forked from this process, and a TP 1
# engine sets vLLM's parallel groups in this process (to size 1), which a
# forked TP 2 worker would inherit.
@pytest.mark.parametrize("tp_size", [2, 1])
def test_tiny_gritlm_logits_match_hf(tiny_gritlm_dir, tp_size: int, prefill: str):
    """The vLLM raw logits of prefill and decode must match the HF reference."""
    from vllm_neuron.utils.bucket_utils import get_default_kv_segment_size_buckets

    _skip_without_shm(tp_size)
    prompt, max_model_len, max_num_batched_tokens, buckets = _PREFILL_CASES[prefill]
    assert max(prompt) < VOCAB_SIZE
    # The runner turns segmented prefill on exactly when this default is not
    # None. Check that each case takes the prefill path it is named for.
    segment_buckets = get_default_kv_segment_size_buckets(
        max_num_batched_tokens, max_model_len
    )
    if prefill == "segmented":
        assert segment_buckets == [max_num_batched_tokens]
        assert len(prompt) > max_num_batched_tokens
    else:
        assert segment_buckets is None

    with _llm(
        tiny_gritlm_dir, tp_size, max_model_len, max_num_batched_tokens, buckets
    ) as llm:
        model_config = llm.llm_engine.model_config
        assert model_config.architecture == ARCHITECTURE
        assert model_config.runner_type == "generate"
        assert not model_config.using_transformers_backend()
        got_all, tokens = _generate(llm, prompt)
    assert torch.isfinite(got_all).all(), "vLLM returned non-finite logits."

    ref_fp32 = _hf_teacher_forced_logits(tiny_gritlm_dir, prompt, tokens, torch.float32)
    ref_bf16 = _hf_teacher_forced_logits(
        tiny_gritlm_dir, prompt, tokens, torch.bfloat16
    )

    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    for step, token in enumerate(tokens):
        got = got_all[step]
        fp32 = ref_fp32[step]
        bf16 = ref_bf16[step]
        tgt_err = (got - fp32).abs().max().item()
        base_err = max((bf16 - fp32).abs().max().item(), base_floor)
        print(
            f"tp{tp_size} {prefill} step {step}: token={token} "
            f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f} "
            f"ratio={tgt_err / base_err:.2f}"
        )
        assert tgt_err <= LINF_RATIO * base_err, (
            f"Step {step}: the vLLM logit error {tgt_err:.5f} is more than "
            f"{LINF_RATIO}x the BF16 reference error {base_err:.5f}."
        )

        # Greedy token: compare with the FP32 argmax when the margin is larger
        # than the error bound. A smaller margin is a valid tie.
        top2 = torch.topk(fp32, 2)
        margin = (top2.values[0] - top2.values[1]).item()
        if margin > 2 * LINF_RATIO * base_err:
            assert token == top2.indices[0].item(), (
                f"Step {step}: vLLM selected token {token}, but the FP32 "
                f"argmax is {top2.indices[0].item()} (margin {margin:.4f})."
            )
