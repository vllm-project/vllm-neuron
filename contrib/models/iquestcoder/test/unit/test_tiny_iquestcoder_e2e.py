# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the IQuestCoder implementation through vLLM, in CPU mode.

The test runs the whole vLLM pipeline on CPU with a random-weight tiny
checkpoint: config resolution with the checkpoint's remote config code, the
remote tokenizer, model build, weight loading, prefill, decode with the
in-kernel KV cache update, on-device greedy sampling and the full-vocabulary
logprobs. The transformers ``LlamaForCausalLM`` is the independent reference,
as in the integration test.

The tiny checkpoint is an IQuestCoder checkpoint: ``config.json`` has the
IQuestCoder architecture, ``model_type`` and ``auto_map``, and the directory
has the pinned remote config and tokenizer code and the tokenizer files. The
weights come from the transformers Llama model, because IQuestCoder has the
Llama weight names. The geometry keeps these paths of the 40B model:

- The vocabulary of 76800 ids, larger than the 75885 ids of the tokenizer.
  The test reads the logits of every id through the integration test's
  ``_full_vocab_generate_fn`` (``detokenize=False``), so a padding id never
  reaches the tokenizer.
- At TP 2 each rank has 5 query heads and 1 KV head of head_dim 128, as the
  40B model has at TP 8. TP 1 runs the same model on one worker.
- An untied LM head, and random norm weights so a norm in the wrong place
  changes the logits.

Two prefill paths are covered:

- ``flash``: ``max_num_batched_tokens`` equals the model length, so the prompt
  runs in one step through ``NF.flash_attention``.
- ``segmented``: ``max_num_batched_tokens`` 512 is below the model length
  1024. vLLM Neuron turns segmented prefill on by default only for a
  supported segment size (512 and up), so the chunk is 512 tokens. A
  600-token prompt runs as two chunks through ``NF.qkv_proj`` with the
  in-kernel KV write and ``NF.segmented_attention``; the second chunk attends
  to the first chunk's K/V in the paged cache. The device integration test
  does not run this path.

Accuracy rule: the test feeds the vLLM tokens back into HF in FP32 and in BF16
(teacher forcing). The error of vLLM against FP32 must be at most 5x the BF16
reference error, with a floor of 1% of the largest FP32 logit for the BF16
error (about one BF16 ULP at the logit scale).

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the ``ModelRegistry`` registration
below is in effect everywhere the model is built.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/iquestcoder/test/unit/test_tiny_iquestcoder_e2e.py -v
"""

import contextlib
import json
import os
import shutil

import pytest
import torch

from _local_src import src_package
from iquestcoder_test_utils import (
    ARCHITECTURE,
    TOKENIZER_SIZE,
    VOCAB_SIZE,
    integration_test_module,
    llama_reference_config,
    metadata_path,
    read_raw_config,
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

NUM_LAYERS = 2
MAX_TOKENS = 4
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
QK_WEIGHT_SCALE = 4.0

_TINY_GEOMETRY = {
    "vocab_size": VOCAB_SIZE,
    "hidden_size": 1280,
    "intermediate_size": 1024,
    "num_hidden_layers": NUM_LAYERS,
    "num_attention_heads": 10,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 1024,
}

# Files that the tiny checkpoint takes from the pinned revision: the remote
# config and tokenizer code and the tokenizer.
_REMOTE_FILES = (
    "__init__.py",
    "configuration_iquestcoder.py",
    "tokenization_iquestcoder.py",
    "tokenizer.model",
    "tokenizer_config.json",
    "generation_config.json",
)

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


@pytest.fixture(scope="module")
def tiny_iquestcoder_dir(tmp_path_factory):
    """Make a random-weight tiny IQuestCoder checkpoint in BF16, one time."""
    from transformers import LlamaForCausalLM

    meta = metadata_path()
    raw = read_raw_config(meta)
    raw.update(_TINY_GEOMETRY)
    raw["auto_map"] = {"AutoConfig": raw["auto_map"]["AutoConfig"]}

    model_dir = str(tmp_path_factory.mktemp("tiny_iquestcoder"))
    torch.manual_seed(42)
    model = LlamaForCausalLM(llama_reference_config(raw))
    # HF initializes norm weights to 1. Random values make a norm in the wrong
    # place visible. The default weight scale (std 0.02) gives near-uniform
    # attention, which hides a RoPE error; larger Q/K weights make the scores
    # position sensitive.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(("q_proj.weight", "k_proj.weight")):
                param.mul_(QK_WEIGHT_SCALE)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(raw, f, indent=2)
    for name in _REMOTE_FILES:
        shutil.copy(os.path.join(meta, name), model_dir)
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

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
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


def _hf_teacher_forced_logits(model_dir: str, prompt: list[int], tokens, dtype):
    from transformers import LlamaForCausalLM

    config = llama_reference_config(read_raw_config(model_dir))
    model = LlamaForCausalLM.from_pretrained(
        model_dir, config=config, dtype=dtype, attn_implementation="eager"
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
def test_tiny_iquestcoder_logits_match_hf(
    tiny_iquestcoder_dir, tp_size: int, prefill: str
):
    """The vLLM raw logits of prefill and decode must match the HF reference."""
    from vllm_neuron.utils.bucket_utils import get_default_kv_segment_size_buckets

    _skip_without_shm(tp_size)
    prompt, max_model_len, max_num_batched_tokens, buckets = _PREFILL_CASES[prefill]
    assert max(prompt) < TOKENIZER_SIZE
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

    generate_fn_factory = integration_test_module()._full_vocab_generate_fn
    with _llm(
        tiny_iquestcoder_dir, tp_size, max_model_len, max_num_batched_tokens, buckets
    ) as llm:
        model_config = llm.llm_engine.model_config
        assert model_config.architecture == ARCHITECTURE
        assert not model_config.using_transformers_backend()
        generate_fn = generate_fn_factory(llm, MAX_TOKENS, VOCAB_SIZE)
        logits, tokens = generate_fn([prompt])
    assert logits.shape == (MAX_TOKENS, 1, VOCAB_SIZE)
    tokens = tokens[0].tolist()
    got_all = logits[:, 0]
    assert torch.isfinite(got_all).all(), "vLLM returned non-finite logits."

    ref_fp32 = _hf_teacher_forced_logits(
        tiny_iquestcoder_dir, prompt, tokens, torch.float32
    )
    ref_bf16 = _hf_teacher_forced_logits(
        tiny_iquestcoder_dir, prompt, tokens, torch.bfloat16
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
