# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Jina Embeddings v5 text nano: TP 2 CPU runs of a tiny random-weight encoder.

The tests write a tiny checkpoint of the architecture (``TINY_OVERRIDES`` in
``jina_v5_test_utils.py``: 2 layers, hidden size 256, 4 query heads of
head_dim 64, random BF16 weights) next to the checkpoint's remote code, load
it into the implementation of ``src/`` on 2 CPU ranks through the serving
loader, and compare it three ways (FP32 HF baseline, BF16 HF expected, BF16
actual) with the checkpoint's ``EuroBertModel`` on the same weights. They run
with 4 KV heads (MHA, as the checkpoint) and with 2 KV heads (GQA).

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/jina_embeddings_v5/test/unit/ -v

Coverage:

- Layer-0 attention in a padded bucket: fused QKV and RoPE, the bidirectional
  attention with the key bounds that remove the pad tokens, the O projection
  and the sequence-parallel collectives.
- The full encoder in a padded bucket for inputs of 200, 37 and 1 tokens:
  hidden states of the real tokens, and the pooled embeddings.
- The rejection of a decode-classified step.
"""

import functools

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import (
    assert_close_three_way,
    assert_pooling_close_three_way,
)
from vllm_neuron.utils.executor import MPExecutor

import jina_v5_test_utils as utils
from _local_src import src_module
from jina_v5_test_utils import (
    LAYER_IDX,
    TINY_OVERRIDES,
    build_attn_metadata,
    get_reference_files,
    hf_last_hidden,
    hf_layer_attention,
    load_config_dict,
    load_hf_encoder,
    make_tiny_checkpoint,
    padded_positions,
    padded_token_ids,
    pool_last_normalize,
    random_token_ids,
)

WORLD_SIZE = 2
MIN_COS = 0.99
VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
EOS_TOKEN_ID = TINY_OVERRIDES["eos_token_id"]
# Random IDs are drawn above the special tokens of the tiny vocabulary.
FIRST_REGULAR_TOKEN_ID = 4

ATTN_BUCKET = 128
ATTN_REAL_LEN = 100
MODEL_BUCKET = 256
MODEL_REAL_LENS = (200, 37, 1)


@pytest.fixture(autouse=True)
def require_cpu_mode():
    # Fail, and do not skip, so that a wrong environment is visible.
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )


@pytest.fixture(scope="module", params=[4, 2], ids=["mha", "gqa"])
def tiny(request, tmp_path_factory):
    """Write one tiny checkpoint and load its HF references."""
    model_dir = make_tiny_checkpoint(
        get_reference_files(),
        str(tmp_path_factory.mktemp(f"tiny_jina_v5_kv{request.param}")),
        num_key_value_heads=request.param,
    )
    return {
        "dir": model_dir,
        "config": load_config_dict(model_dir),
        "fp32": load_hf_encoder(model_dir, torch.float32),
        "bf16": load_hf_encoder(model_dir, torch.bfloat16),
        "name": f"kv{request.param}",
    }


def _executor(load_fn, tiny) -> MPExecutor:
    return MPExecutor(
        world_size=WORLD_SIZE,
        model_load=functools.partial(load_fn, tiny["dir"], tiny["config"]),
        device="cpu",
    )


def test_tiny_attention_matches_hf(tiny):
    hidden = tiny["config"]["hidden_size"]
    positions = padded_positions(ATTN_REAL_LEN, ATTN_BUCKET)
    executor = _executor(utils.load_attention, tiny)

    baseline, expected, actual = [], [], []
    for sample in range(2):
        torch.manual_seed(sample)
        h = torch.randn(ATTN_BUCKET, hidden, dtype=torch.bfloat16)
        executor.dispatch(h, positions)
        out = torch.cat(executor.collect(timeout=600), dim=0)
        real = h[:ATTN_REAL_LEN]
        baseline.append(hf_layer_attention(tiny["fp32"], real.float(), LAYER_IDX))
        expected.append(hf_layer_attention(tiny["bf16"], real, LAYER_IDX))
        actual.append(out[:ATTN_REAL_LEN])

    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"jina_v5/tiny_attention/{tiny['name']}/tp{WORLD_SIZE}",
    )


def test_tiny_encoder_matches_hf(tiny):
    num_layers = tiny["config"]["num_hidden_layers"]
    metadata = build_attn_metadata(num_layers, MODEL_BUCKET)
    executor = _executor(utils.load_encoder, tiny)

    baseline, expected, actual = [], [], []
    pooled = {"fp32": [], "bf16": [], "actual": []}
    for seed, real_len in enumerate(MODEL_REAL_LENS):
        token_ids = random_token_ids(
            seed, real_len, FIRST_REGULAR_TOKEN_ID, VOCAB_SIZE, EOS_TOKEN_ID
        )
        executor.dispatch(
            padded_token_ids(token_ids, MODEL_BUCKET, EOS_TOKEN_ID),
            padded_positions(real_len, MODEL_BUCKET),
            metadata,
        )
        # The encoder all-gathers the sequence, so each rank has [T, H].
        out = executor.collect(timeout=1200)[0]
        ref32 = hf_last_hidden(tiny["fp32"], token_ids)
        ref16 = hf_last_hidden(tiny["bf16"], token_ids)
        baseline.append(ref32)
        expected.append(ref16)
        actual.append(out[:real_len])
        pooled["fp32"].append(pool_last_normalize(ref32, real_len))
        pooled["bf16"].append(pool_last_normalize(ref16, real_len))
        pooled["actual"].append(pool_last_normalize(out, real_len))

    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"jina_v5/tiny_encoder/{tiny['name']}/tp{WORLD_SIZE}",
    )
    result = assert_pooling_close_three_way(
        baseline=torch.stack(pooled["fp32"]),
        expected=torch.stack(pooled["bf16"]),
        actual=torch.stack(pooled["actual"]),
        task="embed",
        name=f"jina_v5/tiny_pooled/{tiny['name']}/tp{WORLD_SIZE}",
        min_cos=MIN_COS,
    )
    assert result.passed


def test_decode_classified_step_is_rejected():
    require_prefill = src_module("model").require_prefill

    require_prefill(build_attn_metadata(1, MODEL_BUCKET))
    decode = build_attn_metadata(1, MODEL_BUCKET)
    decode["layers.0.self_attn"]["max_query_len"] = 1
    with pytest.raises(NotImplementedError, match="decode-classified"):
        require_prefill(decode)
