# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests for the LFM2-MoE ShortConv mixer and its paged conv state.

The reference is an independent float64 causal depthwise convolution
(``causal_short_conv_reference``), the same math as HF ``Lfm2MoeShortConv``.
The tests cover:

- The torch entry points (``short_conv_prefill`` / ``short_conv_decode`` of
  ``src/short_conv.py``) at the TP 16 channel shard (C = 128) against the
  reference. On CPU they take the torch path; ``test_kernels_simulator.py``
  runs the NKI kernels.
- The cache round trip: ``write_conv_state`` then ``gather_conv_prior_*``,
  with padding slots (-1) that go to the null block.
- State resumption in the mixer module: a chunked prefill (two chunks over a
  block boundary) and three decode steps must equal one full-sequence pass.
- Independent sequences in one decode batch, a pad row and a position-0 token.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/lfm2_moe/test/unit/test_short_conv_cpu.py -v
"""

import importlib.util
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
U = _local_src.load_test_utils()

K = 3
C_DEVICE = 2048 // U.DEVICE_TP


def _bf16_close(actual: torch.Tensor, expected: torch.Tensor):
    torch.testing.assert_close(actual.double(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("seq_len", [1, 7, 128, 1024])
@pytest.mark.parametrize("with_prior", [False, True])
def test_short_conv_prefill_entry_point(seq_len, with_prior):
    short_conv_prefill = _local_src.load("short_conv").short_conv_prefill

    torch.manual_seed(42)
    bcx = torch.randn(seq_len, 3 * C_DEVICE).to(torch.bfloat16)
    prior = (
        torch.randn(K - 1, C_DEVICE).to(torch.bfloat16)
        if with_prior
        else torch.zeros(K - 1, C_DEVICE, dtype=torch.bfloat16)
    )
    w = (torch.randn(C_DEVICE, K) * 0.5).to(torch.bfloat16)
    y_cm, bx = short_conv_prefill(bcx, prior, w)
    assert y_cm.shape == (C_DEVICE, seq_len) and bx.shape == (seq_len, C_DEVICE)

    ref_y, ref_bx = U.causal_short_conv_reference(bcx, prior, w)
    _bf16_close(y_cm.t(), ref_y)
    _bf16_close(bx, ref_bx)


@pytest.mark.parametrize("num_seqs", [1, 4, 32])
def test_short_conv_decode_entry_point(num_seqs):
    short_conv_decode = _local_src.load("short_conv").short_conv_decode

    torch.manual_seed(42)
    bcx = torch.randn(num_seqs, 3 * C_DEVICE).to(torch.bfloat16)
    prior = torch.randn(K - 1, num_seqs, C_DEVICE).to(torch.bfloat16)
    w = (torch.randn(C_DEVICE, K) * 0.5).to(torch.bfloat16)
    y, bx = short_conv_decode(bcx, prior, w)
    assert y.shape == (num_seqs, C_DEVICE)
    for n in range(num_seqs):
        ref_y, ref_bx = U.causal_short_conv_reference(bcx[n : n + 1], prior[:, n], w)
        _bf16_close(y[n : n + 1], ref_y)
        _bf16_close(bx[n : n + 1], ref_bx)


def test_conv_state_cache_round_trip():
    """write_conv_state, then gather, gives the B * x of the K - 1 prior positions."""
    model = _local_src.load("model")

    torch.manual_seed(42)
    block_size, num_blocks, half = 4, 8, C_DEVICE // 2
    k_cache = torch.zeros(num_blocks, 1, block_size, half, dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    # Non-contiguous block ids. Block 0 is the null block, and block 7, the
    # last block of the cache, holds no token of the sequence.
    table = torch.tensor([5, 2, 6, 3], dtype=torch.int32)
    seq = 11
    bx = torch.randn(seq, C_DEVICE).to(torch.bfloat16)
    slots = table[torch.arange(seq) // block_size].long() * block_size + (
        torch.arange(seq) % block_size
    )
    # Add two pad tokens (slot -1). They go to the null block, not to the last
    # block of the cache.
    model.write_conv_state(
        k_cache,
        v_cache,
        torch.cat([bx, torch.full((2, C_DEVICE), 9.0, dtype=torch.bfloat16)]),
        torch.cat([slots, torch.tensor([-1, -1])]),
        block_size,
    )
    assert torch.count_nonzero(k_cache[num_blocks - 1]) == 0
    assert torch.count_nonzero(v_cache[num_blocks - 1]) == 0
    assert (k_cache[0, 0, 0] == 9.0).all() and (v_cache[0, 0, 0] == 9.0).all()

    for start in (0, 1, 2, 4, 9, 11):
        prior = model.gather_conv_prior_prefill(
            k_cache, v_cache, table, torch.tensor(start), K - 1, block_size
        )
        for j in range(K - 1):
            pos = start - (K - 1) + j
            zero = torch.zeros(C_DEVICE, dtype=torch.bfloat16)
            expected = bx[pos] if pos >= 0 else zero
            torch.testing.assert_close(prior[j], expected, rtol=0, atol=0)

    # The second row is a pad row: a -1 block table and position 0.
    tables = torch.stack([table, torch.full_like(table, -1)])
    positions = torch.tensor([11, 0])
    prior = model.gather_conv_prior_decode(
        k_cache, v_cache, tables, positions, K - 1, block_size
    )
    assert prior.shape == (K - 1, 2, C_DEVICE)
    torch.testing.assert_close(prior[:, 0], bx[9:11], rtol=0, atol=0)
    assert torch.count_nonzero(prior[:, 1]) == 0


def _metadata(layer_name, block_table, slot_mapping, block_size, max_query_len):
    return {
        layer_name: {
            "block_size": block_size,
            "block_table_tensor": block_table,
            "slot_mapping": slot_mapping,
            "max_query_len": max_query_len,
            "decode_token_threshold": 1,
        }
    }


def test_short_conv_module_chunked_prefill_and_decode_resume():
    """Chunked prefill and decode through the paged state equal one full pass."""
    Lfm2MoeShortConv = _local_src.load("model").Lfm2MoeShortConv

    torch.manual_seed(42)
    hidden = 256
    config = U.lfm2_config(hidden_size=hidden)
    with U.lfm2_parallel_context(1, 0):
        conv = Lfm2MoeShortConv(config, 0)
    c = conv.channels
    with torch.no_grad():
        bf16 = torch.bfloat16
        conv.in_proj_weight.copy_((torch.randn(hidden, 3 * c) * 0.05).to(bf16))
        conv.conv_weight.copy_((torch.randn(c, K) * 0.5).to(bf16))
        conv.out_proj_weight.copy_((torch.randn(c, hidden) * 0.05).to(bf16))

    block_size, num_blocks = 8, 16
    conv.k_cache = torch.zeros(num_blocks, 1, block_size, c // 2, dtype=torch.bfloat16)
    conv.v_cache = torch.zeros_like(conv.k_cache)
    table = torch.tensor([[3, 9, 6, 12]], dtype=torch.int32)

    total = 20
    x = torch.randn(total, hidden).to(torch.bfloat16)

    def slot(pos: int) -> int:
        return int(table[0, pos // block_size]) * block_size + pos % block_size

    # Full-sequence float64 reference.
    bcx_ref = x.double() @ conv.in_proj_weight.double()
    ref_y, _ = U.causal_short_conv_reference(
        bcx_ref, torch.zeros(K - 1, c, dtype=torch.float64), conv.conv_weight
    )
    ref_out = ref_y @ conv.out_proj_weight.double()

    outputs = []
    # Prefill chunk 1: positions 0..9 (crosses the block boundary at 8),
    # plus 2 pad tokens at the tail.
    # Prefill chunk 2: positions 10..16, resumed from the cache.
    for start, end in ((0, 10), (10, 17)):
        n = end - start
        pad = 2
        pad_rows = torch.zeros(pad, hidden, dtype=torch.bfloat16)
        hs = torch.cat([x[start:end], pad_rows])
        pad_positions = torch.zeros(pad, dtype=torch.long)
        positions = torch.cat([torch.arange(start, end), pad_positions])
        slots = torch.tensor([slot(p) for p in range(start, end)] + [-1] * pad)
        md = _metadata(conv.layer_name, table, slots, block_size, n + pad)
        out = conv(hs, positions.to(torch.int32), None, md)
        outputs.append(out[:n])
    # Three decode steps: positions 17, 18, 19.
    for pos in range(17, total):
        slots = torch.tensor([slot(pos)])
        md = _metadata(conv.layer_name, table, slots, block_size, 1)
        position = torch.tensor([pos], dtype=torch.int32)
        out = conv(x[pos : pos + 1], position, None, md)
        outputs.append(out)

    got = torch.cat(outputs)
    assert got.shape == (total, hidden)
    torch.testing.assert_close(got.double(), ref_out, rtol=3e-2, atol=3e-2)


def test_short_conv_module_matches_hf_short_conv():
    """The mixer at TP 1 matches the HF Lfm2MoeShortConv on one sequence."""
    from transformers import Lfm2MoeConfig
    from transformers.models.lfm2_moe.modeling_lfm2_moe import (
        Lfm2MoeShortConv as HfShortConv,
    )

    Lfm2MoeShortConv = _local_src.load("model").Lfm2MoeShortConv

    torch.manual_seed(42)
    hidden = 256
    hf_cfg = Lfm2MoeConfig(
        hidden_size=hidden,
        conv_L_cache=K,
        conv_bias=False,
        num_hidden_layers=1,
        layer_types=["conv"],
    )
    hf = HfShortConv(hf_cfg, 0).double().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.copy_(torch.randn_like(param) * 0.05)

    config = U.lfm2_config(hidden_size=hidden)
    with U.lfm2_parallel_context(1, 0):
        conv = Lfm2MoeShortConv(config, 0)
    with torch.no_grad():
        bf16 = torch.bfloat16
        conv.in_proj_weight.copy_(hf.in_proj.weight.t().to(bf16))
        conv.conv_weight.copy_(hf.conv.weight[:, 0, :].to(bf16))
        conv.out_proj_weight.copy_(hf.out_proj.weight.t().to(bf16))
    block_size = 8
    conv.k_cache = torch.zeros(4, 1, block_size, hidden // 2, dtype=torch.bfloat16)
    conv.v_cache = torch.zeros_like(conv.k_cache)
    table = torch.tensor([[1, 2, 3]], dtype=torch.int32)

    seq = 16
    x = (torch.randn(seq, hidden) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        ref = hf(x.double().unsqueeze(0))[0]
    slots = table[0, torch.arange(seq) // block_size].long() * block_size + (
        torch.arange(seq) % block_size
    )
    md = _metadata(conv.layer_name, table, slots, block_size, seq)
    got = conv(x, torch.arange(seq, dtype=torch.int32), None, md)
    torch.testing.assert_close(got.double(), ref, rtol=3e-2, atol=3e-2)
