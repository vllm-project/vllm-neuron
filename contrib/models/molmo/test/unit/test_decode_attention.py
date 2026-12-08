# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention ops of ``src/decode_attention.py`` on CPU. CPU only.

These tests check the torch paths that the CPU tests and an off-device run
use:

1. ``attention_decode_qkv_in`` with a block KV cache, a block table with -1
   entries and the mask of ``NF.gen_attention_decode_mask`` equals a plain
   softmax attention over the cached tokens of each sequence and the new
   token.
2. ``o_proj_fp32`` gives the FP32 product of a BF16 attention output and
   weight, without a BF16 rounding.
3. The kernel paths are not selected for CPU tensors.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo/test/unit -v
"""

import importlib.util
import pathlib
import sys

import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_ops = _local_src.load("decode_attention")

HEAD_DIM = 128
Q_HEADS = 7  # Molmo-7B-D at TP 4
BLOCK_SIZE = 32
BLOCKS_PER_SEQ = 8  # 256 context slots, a multiple of 128
NUM_BLOCKS = 20


def test_attention_decode_qkv_in_matches_plain_attention():
    import vllm_neuron.functional as NF

    torch.manual_seed(0)
    dtype = torch.float32
    positions = [100, 37]  # The position of the new token of each sequence.
    tables = [[3, 4, 5, 6], [9, 10]]
    B = len(positions)
    k_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM, dtype=dtype)
    v_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM, dtype=dtype)
    q = torch.randn(B, Q_HEADS, 1, HEAD_DIM, dtype=dtype)
    k = torch.randn(B, 1, 1, HEAD_DIM, dtype=dtype)
    v = torch.randn(B, 1, 1, HEAD_DIM, dtype=dtype)
    table = torch.full((B, BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for b, blocks in enumerate(tables):
        table[b, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    mask = NF.gen_attention_decode_mask(
        pos_ids=torch.tensor([positions], dtype=torch.float32),
        bs=B,
        q_head=Q_HEADS,
        s_active=1,
        s_prior=BLOCKS_PER_SEQ * BLOCK_SIZE,
        start_pos=None,
        block_len=BLOCK_SIZE,
    )
    scale = HEAD_DIM**-0.5

    out = _ops.attention_decode_qkv_in(
        q, k, v, k_cache, v_cache, mask, table, softmax_scale=scale
    )
    assert out.shape == (B, Q_HEADS, HEAD_DIM, 1)

    for b, (pos, blocks) in enumerate(zip(positions, tables)):
        slots = torch.arange(pos)
        block_ids = torch.tensor(blocks)[slots // BLOCK_SIZE]
        keys = torch.cat([k_cache[block_ids, slots % BLOCK_SIZE], k[b, 0]], dim=0)
        values = torch.cat([v_cache[block_ids, slots % BLOCK_SIZE], v[b, 0]], dim=0)
        weights = torch.softmax((q[b, :, 0] * scale) @ keys.T, dim=-1)
        expected = weights @ values  # [q_heads, d]
        torch.testing.assert_close(out[b, :, :, 0], expected, rtol=1e-5, atol=1e-5)


def test_o_proj_fp32_keeps_the_fp32_sum():
    torch.manual_seed(0)
    B, N, S, H = 2, Q_HEADS, 1, 256
    active = torch.randn(B, N, HEAD_DIM, S).to(torch.bfloat16)
    weight = (0.05 * torch.randn(N * HEAD_DIM, H)).to(torch.bfloat16)

    out = _ops.o_proj_fp32(active, weight)
    assert out.dtype == torch.float32
    assert out.shape == (B, S, H)
    x = active.float().permute(0, 3, 1, 2).reshape(B, S, N * HEAD_DIM)
    torch.testing.assert_close(out, x @ weight.float(), rtol=1e-6, atol=1e-6)
    # A BF16 output would differ from the FP32 sum by its rounding.
    assert not torch.equal(out, out.to(torch.bfloat16).float())


def test_kernels_are_not_selected_on_cpu():
    from nkilib.core.utils.common_types import QuantizationType

    from vllm_neuron.functional.attention.o_proj import _can_use_kernel

    q = torch.empty(1, Q_HEADS, 1, HEAD_DIM, dtype=torch.bfloat16)
    cache = torch.empty(NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM, dtype=torch.bfloat16)
    table = torch.zeros(1, BLOCKS_PER_SEQ, dtype=torch.int32)
    assert not _ops.can_use_attention_tkg_qkv_in_kernel(q, cache, table)
    active = torch.empty(1, Q_HEADS, HEAD_DIM, 1, dtype=torch.bfloat16)
    weight = torch.empty(Q_HEADS * HEAD_DIM, 3584, dtype=torch.bfloat16)
    assert not _can_use_kernel(active, weight, QuantizationType.NONE, None)
