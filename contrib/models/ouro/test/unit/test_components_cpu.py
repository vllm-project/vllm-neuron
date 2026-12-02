# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Ouro component tests in CPU mode, with a tiny random-weight checkpoint.

The tiny checkpoint (``ouro_test_utils.TINY_CONFIG``) has the Ouro
architecture at a small size: 2 decoder layers, 4 UT steps (8 KV cache
layers), sandwich norms and the early-exit gate. Each test builds the real
modules and compares them with the independent torch reference in
``ouro_reference.py`` (``ouro_component_checks.py`` has the checks).

- Decoder layer prefill on UT step 1 (three-way) at TP 2, with the KV cache
  write.
- Attention on one UT step: flash prefill and segmented prefill (2 chunks)
  at TP 2, and decode at TP 2 (2 KV heads per rank) and TP 4 (1 KV head per
  rank). The KV caches of the other UT steps must stay zero.
- Padding slots (-1) in a prefill and in a decode batch: the write goes to
  the null block, and the last cache block stays zero.
- MLP in prefill (SP) and in decode, at TP 2.
- Early-exit selection: bitwise equal to the reference for the thresholds
  1.0, 0.5 and None, and a fixed ``early_exit_step``.
- KV spec, cache binding and weight load of the full model, at TP 2.

No Neuron hardware and no download. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ouro/test/unit/test_components_cpu.py -v
"""

import pytest

from vllm_neuron import envs

from ouro_component_checks import (
    check_attention_decode,
    check_attention_flash_prefill,
    check_attention_prefill_padding,
    check_attention_segmented_prefill,
    check_decoder_layer_prefill,
    check_exit_select,
    check_full_weight_load,
    check_kv_spec_and_binding,
    check_mlp,
    load_gate,
)
from ouro_test_utils import TINY_CONFIG, make_tiny_checkpoint

WORLD_SIZE = 2
# The three-way check compares error histograms, so it needs enough output
# elements. 32 decode tokens x hidden 256 gives 8192 elements. With 4 tokens
# of the tiny model the histogram is too sparse for a stable result.
DECODE_TOKENS = 32
DEVICE = "cpu"
BLOCK_SIZE = 32

pytestmark = [
    pytest.mark.usefixtures("dist_cleanup"),
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="These tests run in CPU mode (VLLM_NEURON_CPU_MODE=1).",
    ),
]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ouro")))


def test_decoder_layer_prefill(tiny_checkpoint):
    """Three-way check of decoder layer 1 on UT step 1, 128 tokens."""
    check_decoder_layer_prefill(
        tiny_checkpoint,
        WORLD_SIZE,
        DEVICE,
        layer_idx=1,
        ut_step=1,
        seq_len=128,
        block_size=BLOCK_SIZE,
    )


def test_attention_flash_prefill(tiny_checkpoint):
    """Flash-attention prefill of layer 0 on UT step 2, 128 tokens."""
    check_attention_flash_prefill(
        tiny_checkpoint,
        WORLD_SIZE,
        DEVICE,
        layer_idx=0,
        ut_step=2,
        seq_len=128,
        block_size=BLOCK_SIZE,
    )


def test_attention_segmented_prefill(tiny_checkpoint):
    """Segmented prefill of layer 1 on UT step 3, two chunks of 64 tokens."""
    check_attention_segmented_prefill(
        tiny_checkpoint,
        WORLD_SIZE,
        DEVICE,
        layer_idx=1,
        ut_step=3,
        segment_len=64,
        num_chunks=2,
        block_size=BLOCK_SIZE,
    )


@pytest.mark.parametrize("world_size", [2, 4], ids=["tp2", "tp4"])
def test_attention_decode(tiny_checkpoint, world_size):
    """Decode attention of layer 0 on UT step 1, batch 32, context 96.

    The tiny model has 4 KV heads: TP 2 gives 2 KV heads per rank, and TP 4
    gives 1 KV head per rank. The two cases take the two cache-write paths of
    the decode attention.
    """
    check_attention_decode(
        tiny_checkpoint,
        world_size,
        DEVICE,
        layer_idx=0,
        ut_step=1,
        batch=DECODE_TOKENS,
        context=96,
        blocks_per_seq=4,
        block_size=BLOCK_SIZE,
    )


@pytest.mark.parametrize("world_size", [2, 4], ids=["tp2", "tp4"])
def test_attention_decode_padding_slot(tiny_checkpoint, world_size):
    """Decode with the padding slot -1 in the last batch row."""
    check_attention_decode(
        tiny_checkpoint,
        world_size,
        DEVICE,
        layer_idx=1,
        ut_step=2,
        batch=DECODE_TOKENS,
        context=96,
        blocks_per_seq=4,
        block_size=BLOCK_SIZE,
        pad_last_row=True,
    )


def test_attention_prefill_padding_slot(tiny_checkpoint):
    """Prefill of 64 tokens whose last 16 tokens have the padding slot -1."""
    check_attention_prefill_padding(
        tiny_checkpoint,
        WORLD_SIZE,
        DEVICE,
        layer_idx=0,
        ut_step=0,
        seq_len=64,
        num_pad=16,
        block_size=BLOCK_SIZE,
    )


@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_mlp(tiny_checkpoint, is_prefill):
    """MLP of layer 1: 128 tokens in prefill, 32 tokens in decode."""
    check_mlp(
        tiny_checkpoint,
        WORLD_SIZE,
        DEVICE,
        layer_idx=1,
        num_tokens=128 if is_prefill else DECODE_TOKENS,
        is_prefill=is_prefill,
    )


@pytest.mark.parametrize("threshold", [1.0, 0.5, None])
def test_exit_select(tiny_checkpoint, threshold):
    """The selected hidden state is bitwise equal to the reference."""
    gate_weight, gate_bias = load_gate(tiny_checkpoint)
    check_exit_select(gate_weight, gate_bias, TINY_CONFIG["total_ut_steps"], threshold)


def test_exit_select_fixed_step():
    """A fixed exit step selects that step; an out-of-range one is ignored."""
    import torch

    from _local_src import src_module

    select = src_module("model").select_exit_hidden_states
    steps = [torch.full((3, 8), float(u), dtype=torch.bfloat16) for u in range(4)]
    weight = torch.zeros(1, 8, dtype=torch.bfloat16)
    bias = torch.zeros(1, dtype=torch.bfloat16)  # sigmoid 0.5 at every step
    for exit_step in range(4):
        out = select(steps, weight, bias, 1.0, exit_step)
        assert torch.equal(out, steps[exit_step])
    # With a gate of 0.5 at each step the cumulative probability reaches 1.0
    # only at the last step, as in the HF model.
    assert torch.equal(select(steps, weight, bias, 1.0, None), steps[3])
    assert torch.equal(select(steps, weight, bias, 1.0, 4), steps[3])
    # 0.5 + 0.25 reaches 0.75 at step 1.
    assert torch.equal(select(steps, weight, bias, 0.75, None), steps[1])
    assert torch.equal(select(steps, weight, bias, None, None), steps[3])


def test_kv_spec_and_binding(tiny_checkpoint):
    """8 KV layers (2 layers x 4 UT steps), the binding and the owners."""
    check_kv_spec_and_binding(tiny_checkpoint, WORLD_SIZE)


def test_full_weight_load(tiny_checkpoint):
    """load_weights gives the hand-sliced TP shards of each parameter."""
    check_full_weight_load(tiny_checkpoint, WORLD_SIZE)
