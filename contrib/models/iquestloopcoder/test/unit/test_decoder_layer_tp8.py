# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decoder layer 0 at TP 8 on CPU, against the reference (prefill and decode).

The test writes a synthetic one-layer checkpoint with the head layout of the
40B model (40 query heads, 8 KV heads, head_dim 128, the 64-token loop-1
window) and a smaller hidden and MLP size, with random BF16 weights. Eight
``MPExecutor`` CPU workers run decoder layer 0 of ``src/model.py`` for loop 0
and loop 1, with the PyTorch implementations of the NF functionals, the
padded weight loaders (6 query heads per rank, 5 real and 1 pad) and the real
checkpoint loader. The reference in ``loopcoder_reference.py`` computes the
same values in FP32 and in BF16, and ``assert_close_three_way`` compares them.

- Prefill: 256 tokens in the sequence-parallel layout, so the loop-1 window
  cuts the keys of most query rows. The outputs are the hidden states after
  each loop and the K/V rows written into the shared and the window cache.
- Decode: one step at the positions 40, 63, 64 and 700, against random cache
  contents, so a mask defect changes the output. The outputs are the hidden
  states after each loop and the new K rows of both caches.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/iquestloopcoder/test/unit/test_decoder_layer_tp8.py -v
"""

from functools import partial

import pytest
import torch

import layer_harness as H
from iquestloopcoder_test_utils import tiny_config, write_tiny_checkpoint

WORLD_SIZE = 8

# The head layout and the window of the 40B model, with a smaller hidden and
# MLP size. The MLP size divides by TP 8.
_LAYER_CONFIG = tiny_config(
    vocab_size=512,
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=1,
    num_attention_heads=40,
    num_key_value_heads=8,
    head_dim=128,
    max_position_embeddings=4096,
    loop_window_size=64,
)


@pytest.fixture(scope="module")
def checkpoint_dir(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("iquestloopcoder_layer"))
    write_tiny_checkpoint(path, _LAYER_CONFIG)
    return path


@pytest.fixture(scope="module")
def layer_weights(checkpoint_dir):
    return {
        dtype: H.reference_layer_weights(checkpoint_dir, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }


def _three_way(actual: dict, fp32: tuple, bf16: tuple, names: tuple, prefix: str):
    from vllm_neuron.accuracy.testing import assert_close_three_way

    for i, name in enumerate(names):
        assert torch.isfinite(actual[name]).all(), f"{prefix}/{name}: not finite"
        assert_close_three_way(
            fp32[i].float(),
            bf16[i].float(),
            actual[name].float(),
            name=f"{prefix}/{name}",
        )


def test_layer0_prefill_tp8(checkpoint_dir, layer_weights):
    """Prefill of layer 0 (both loops) at TP 8 agrees with the reference."""
    from vllm_neuron.utils.executor import MPExecutor

    consts = H.reference_constants(checkpoint_dir)
    hidden, per_rank = H.prefill_inputs(checkpoint_dir, WORLD_SIZE)
    executor = MPExecutor(
        world_size=WORLD_SIZE,
        model_load=partial(H.load_prefill_harness, checkpoint_dir, "cpu"),
        device="cpu",
        load_timeout=1800,
    )
    executor.dispatch_per_rank(per_rank)
    outputs = executor.collect(timeout=1800)
    actual = H.assemble_prefill(outputs, WORLD_SIZE, consts["num_kv_heads"])

    w32, w16 = layer_weights[torch.float32], layer_weights[torch.bfloat16]
    fp32 = H.reference_prefill(w32, hidden, consts, torch.float32)
    bf16 = H.reference_prefill(w16, hidden, consts, torch.bfloat16)
    _three_way(actual, fp32, bf16, ("h0", "h1", "k0", "v0", "kl", "vl"), "prefill")


def test_layer0_decode_tp8(checkpoint_dir, layer_weights):
    """One decode step of layer 0 (both loops) at TP 8 agrees with the reference."""
    from vllm_neuron.utils.executor import MPExecutor

    consts = H.reference_constants(checkpoint_dir)
    inputs = H.decode_inputs(checkpoint_dir, WORLD_SIZE)
    executor = MPExecutor(
        world_size=WORLD_SIZE,
        model_load=partial(H.load_decode_harness, checkpoint_dir, "cpu"),
        device="cpu",
        load_timeout=1800,
    )
    executor.dispatch_per_rank(inputs["per_rank"])
    outputs = executor.collect(timeout=1800)
    actual = H.assemble_decode(outputs, WORLD_SIZE, consts["num_kv_heads"])

    w32, w16 = layer_weights[torch.float32], layer_weights[torch.bfloat16]
    fp32 = H.reference_decode(w32, inputs, consts, torch.float32)
    bf16 = H.reference_decode(w16, inputs, consts, torch.bfloat16)
    _three_way(actual, fp32, bf16, ("h0", "h1", "k0", "kl"), "decode")
