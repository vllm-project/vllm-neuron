# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The QKV bias of the decode attention kernel. CPU only.

``decode_qkv_bias`` hands the decode attention kernel the QKV bias in FP32,
so that the kernel adds it once, after the projection. The test runs
``NF.attention_decode`` in the NKI CPU simulator on the TP 4 layout of one
rank (hidden size 3584, 7 Q heads, 1 KV head of dimension 128) with a K bias
of the size of the MiniCPM-o 2.6 one (16 channels between 100 and 164), at
position 0, where RoPE leaves K as it is. It reads the K that the kernel
writes into the cache:

1. ``test_kernel_rounds_k_once``: with the bias from ``decode_qkv_bias``, K
   is within half a BF16 step of the FP32 ``x @ W_k + b_k`` (the single
   rounding of the HF BF16 linear), plus the rounding of the partial products
   at their own size.
2. ``test_fallback_keeps_bf16_bias``: without the simulator the torch
   fallback runs, and ``decode_qkv_bias`` keeps the BF16 bias.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpmo/test/unit/test_decode_qkv_bias.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_minicpmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="CPU-mode test. Set VLLM_NEURON_CPU_MODE=1.",
)

H, D, Q_HEADS = 3584, 128, 7
BLOCK_SIZE, NUM_BLOCKS, MAX_BLOCKS = 32, 66, 64
QKV_SIZE = (Q_HEADS + 2) * D


def _bf16_step(x: torch.Tensor) -> torch.Tensor:
    """Spacing of the BF16 values around each element of ``x``."""
    exponent = torch.floor(torch.log2(x.abs().clamp(min=2.0**-120)))
    return torch.pow(2.0, exponent - 7)


def _inputs():
    torch.manual_seed(0)
    x = torch.randn(H)
    x = (x / x.pow(2).mean().sqrt()).bfloat16()
    w_qkv = (0.035 * torch.randn(H, QKV_SIZE)).bfloat16()
    bias = (0.5 * torch.randn(QKV_SIZE)).bfloat16()
    k_large = Q_HEADS * D + torch.arange(D - 16, D)
    signs = torch.where(torch.arange(16) % 3 == 0, -1.0, 1.0)
    bias[k_large] = (signs * torch.linspace(100.0, 164.0, 16)).bfloat16()
    w_out = (0.02 * torch.randn(Q_HEADS * D, H)).bfloat16()
    return x, w_qkv, bias, w_out


def _decode_k(x, w_qkv, bias_arg, w_out) -> torch.Tensor:
    """Run one decode step at position 0 and return the K written to the cache."""
    import vllm_neuron.functional as NF

    k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK_SIZE, D, dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    table = torch.full((1, MAX_BLOCKS), -1, dtype=torch.int32)
    table[0, 0] = 1
    mask = NF.gen_attention_decode_mask(
        pos_ids=torch.zeros(1, 1),
        bs=1,
        q_head=Q_HEADS,
        s_active=1,
        s_prior=MAX_BLOCKS * BLOCK_SIZE,
        start_pos=None,
        block_len=BLOCK_SIZE,
        kv_heads=1,
    )
    NF.attention_decode(
        X=x.view(1, 1, H),
        X_hidden_dim_actual=H,
        rmsnorm_X_enabled=False,
        W_qkv=w_qkv,
        bias_qkv=bias_arg,
        rmsnorm_QK_pre_rope_enabled=False,
        rmsnorm_QK_post_rope_enabled=False,
        cos=torch.ones(D // 2, 1, 1, dtype=torch.bfloat16),
        sin=torch.zeros(D // 2, 1, 1, dtype=torch.bfloat16),
        rope_contiguous_layout=True,
        K_cache_transposed=False,
        active_blocks_table=table,
        K_cache=k_cache,
        V_cache=v_cache,
        attention_mask=mask,
        softmax_scale=D**-0.5,
        sink=None,
        update_cache=True,
        kv_cache_update_idx=torch.tensor([[BLOCK_SIZE]], dtype=torch.uint32),
        W_out=w_out,
        bias_out=None,
        transposed_out=False,
        out_in_sb=False,
        attention_dp=1,
        attention_dp_group=None,
        attention_dp_rank=0,
        kv_needs_a2a=False,
    )
    return k_cache[1, 0, 0].float()


def test_kernel_rounds_k_once(monkeypatch):
    """The kernel K is the single BF16 rounding of x @ W_k + b_k, up to the
    rounding of the partial products."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    model = _local_src.load("model")

    x, w_qkv, bias, w_out = _inputs()
    x3 = x.view(1, 1, H)
    bias_arg = model.decode_qkv_bias(bias, x3)
    assert bias_arg.dtype == torch.float32 and bias_arg.shape == (1, QKV_SIZE)
    assert torch.equal(bias_arg.view(-1).bfloat16(), bias)

    k = _decode_k(x, w_qkv, bias_arg, w_out)
    k_cols = slice(Q_HEADS * D, (Q_HEADS + 1) * D)
    product = x.float() @ w_qkv[:, k_cols].float()
    exact = product + bias[k_cols].float()
    bound = 0.5 * _bf16_step(exact) + 4 * _bf16_step(product.abs().max())
    err = (k - exact).abs()
    worst = int(torch.argmax(err / bound))
    assert torch.all(err <= bound), (
        f"K channel {worst}: kernel {k[worst].item()}, FP32 {exact[worst].item()}, "
        f"error {err[worst].item()} > bound {bound[worst].item()}"
    )


def test_fallback_keeps_bf16_bias(monkeypatch):
    """Without the NKI simulator the torch fallback runs, with the BF16 bias."""
    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    model = _local_src.load("model")
    x, _, bias, _ = _inputs()
    bias_arg = model.decode_qkv_bias(bias, x.view(1, 1, H))
    assert bias_arg.dtype == torch.bfloat16
    assert torch.equal(bias_arg, bias.view(1, -1))
