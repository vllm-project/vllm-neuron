# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel tests in the NKI CPU simulator (no Neuron device).

``NKI_SIMULATOR=1`` in CPU mode makes ``can_run_kernel`` accept a CPU tensor,
and the NKI wrapper then runs the kernel in the NKI CPU simulator. The tests
run at LNC 2 with ``NEURON_PLATFORM_TARGET_OVERRIDE=trn2``, the target of the
device configuration, and check:

- The ShortConv kernels of ``src/short_conv_kernel.py`` (prefill and decode)
  at the TP 16 channel shard (C = 128) against their torch reference.
- The attention decode step of the model at the TP 16 rank 0 geometry (head
  size 64, pre-RoPE QK-norm, 2 Q heads and 1 KV head for each rank). The step
  runs the ``NF.qkv_proj`` kernel (QKV, QK-norm and RoPE) and the
  ``NF.attention_decode`` megakernel with a 0/1 selection ``W_qkv``, and it
  matches the torch path of the same step and the float64 math.
- The reason for that split: the megakernel's own pre-RoPE QK-norm rejects
  the 64-partition tile of a head size of 64.

The simulator checks the kernel code and its numerics. It does not check
the compiled Neuron program or its performance.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/lfm2_moe/test/unit/test_kernels_simulator.py -v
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
BF16 = torch.bfloat16


def _use_kernel(monkeypatch, enabled: bool) -> None:
    """Turn the NKI simulator on (kernel path) or off (torch path)."""
    if enabled:
        monkeypatch.setenv("NKI_SIMULATOR", "1")
    else:
        monkeypatch.delenv("NKI_SIMULATOR", raising=False)


@pytest.fixture(autouse=True)
def _simulator_env(monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


@pytest.mark.parametrize("seq_len", [7, 256, 600])
def test_short_conv_prefill_kernel_matches_reference(monkeypatch, seq_len):
    sc = _local_src.load("short_conv")
    torch.manual_seed(42)
    bcx = torch.randn(seq_len, 3 * C_DEVICE).to(BF16)
    prior = torch.randn(K - 1, C_DEVICE).to(BF16)
    w = (torch.randn(C_DEVICE, K) * 0.5).to(BF16)

    _use_kernel(monkeypatch, False)
    assert not sc.can_use_short_conv_kernel(bcx, is_prefill=True)
    y_ref, bx_ref = sc.short_conv_prefill(bcx, prior, w)

    _use_kernel(monkeypatch, True)
    assert sc.can_use_short_conv_kernel(bcx, is_prefill=True)
    y, bx = sc.short_conv_prefill(bcx, prior, w)
    assert y.shape == (C_DEVICE, seq_len) and bx.shape == (seq_len, C_DEVICE)
    # The kernel and the reference round bx to BF16, accumulate the FIR in
    # FP32 and round once more, so they agree within one BF16 rounding.
    torch.testing.assert_close(bx.float(), bx_ref.float(), rtol=0, atol=0)
    torch.testing.assert_close(y.float(), y_ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("num_seqs", [1, 4])
def test_short_conv_decode_kernel_matches_reference(monkeypatch, num_seqs):
    sc = _local_src.load("short_conv")
    torch.manual_seed(42)
    bcx = torch.randn(num_seqs, 3 * C_DEVICE).to(BF16)
    prior = torch.randn(K - 1, num_seqs, C_DEVICE).to(BF16)
    w = (torch.randn(C_DEVICE, K) * 0.5).to(BF16)

    _use_kernel(monkeypatch, False)
    y_ref, bx_ref = sc.short_conv_decode(bcx, prior, w)

    _use_kernel(monkeypatch, True)
    assert sc.can_use_short_conv_kernel(bcx, is_prefill=False)
    y, bx = sc.short_conv_decode(bcx, prior, w)
    assert y.shape == (num_seqs, C_DEVICE)
    torch.testing.assert_close(bx.float(), bx_ref.float(), rtol=0, atol=0)
    torch.testing.assert_close(y.float(), y_ref.float(), rtol=1e-2, atol=1e-2)


def _decode_attention_inputs():
    """Inputs of one decode step at the TP 16 per-rank attention geometry."""
    import vllm_neuron.functional as NF

    torch.manual_seed(42)
    bs, s_active, hidden, q_heads, d, block_size, num_blocks = 1, 1, 256, 2, 64, 32, 10
    position = 100
    table = torch.tensor([[3, 1, 4, 5, 9, 2, 6, 8]], dtype=torch.int32)
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, d, 2).float() / d))
    freqs = torch.tensor([[float(position)]]) * inv_freq[None]
    emb = torch.cat([freqs, freqs], -1)
    half = d // 2
    cos = emb.cos()[:, :half].view(bs, s_active, half).permute(2, 0, 1).contiguous()
    sin = emb.sin()[:, :half].view(bs, s_active, half).permute(2, 0, 1).contiguous()
    mask = NF.gen_attention_decode_mask(
        pos_ids=torch.tensor([[float(position)]]),
        bs=bs,
        q_head=q_heads,
        s_active=s_active,
        s_prior=table.shape[1] * block_size,
        start_pos=None,
        block_len=block_size,
    )
    return dict(
        X=torch.randn(bs, s_active, hidden).to(BF16),
        X_hidden_dim_actual=hidden,
        rmsnorm_X_enabled=False,
        W_qkv=(torch.randn(hidden, (q_heads + 2) * d) * 0.05).to(BF16),
        bias_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True,
        rmsnorm_QK_pre_rope_eps=1e-5,
        rmsnorm_QK_pre_rope_W_Q=(1 + 0.1 * torch.randn(1, d)).to(BF16),
        rmsnorm_QK_pre_rope_W_K=(1 + 0.1 * torch.randn(1, d)).to(BF16),
        rmsnorm_QK_post_rope_enabled=False,
        cos=cos.to(BF16),
        sin=sin.to(BF16),
        rope_contiguous_layout=True,
        K_cache_transposed=False,
        active_blocks_table=table,
        K_cache=torch.randn(num_blocks, block_size, d).to(BF16),
        V_cache=torch.randn(num_blocks, block_size, d).to(BF16),
        attention_mask=mask,
        softmax_scale=d**-0.5,
        sink=None,
        update_cache=False,
        W_out=(torch.randn(q_heads * d, hidden) * 0.05).to(BF16),
        bias_out=None,
        transposed_out=False,
        out_in_sb=False,
        k_scale=None,
        v_scale=None,
        attention_dp=1,
        attention_dp_group=None,
        attention_dp_rank=0,
        kv_needs_a2a=False,
    )


def test_megakernel_qk_norm_rejects_head_size_64(monkeypatch):
    """The megakernel's pre-RoPE QK-norm stops the kernel build at head size 64."""
    import vllm_neuron.functional as NF

    inputs = _decode_attention_inputs()
    _use_kernel(monkeypatch, True)
    with pytest.raises(Exception, match="partition dim must be 128, got 64"):
        NF.attention_decode(**inputs)


def _spy_torch_fallbacks(monkeypatch) -> list[str]:
    """Record each call of the torch fallbacks of the two decode attention APIs."""
    import vllm_neuron.functional.attention.attention_decode as decode_module
    import vllm_neuron.functional.attention.qkv as qkv_module

    calls = []

    def spy(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    spy(qkv_module, "_torch_qkv_impl")
    spy(decode_module, "_torch_attention_decode_impl")
    return calls


@pytest.mark.parametrize("batch_size", [1, 4])
def test_decode_attention_kernels_match_torch_path(monkeypatch, batch_size):
    """The attention decode step on the kernels matches its torch path."""
    calls = _spy_torch_fallbacks(monkeypatch)
    results = {}
    for enabled in (False, True):
        _use_kernel(monkeypatch, enabled)
        calls.clear()
        attn, args = U.decode_attention_step(batch_size)
        k_before, v_before = attn.k_cache.clone(), attn.v_cache.clone()
        output = attn(*args)
        md = args[3][attn.layer_name]
        blocks = md["slot_mapping"] // md["block_size"]
        offsets = md["slot_mapping"] % md["block_size"]
        results[enabled] = (
            output,
            attn.k_cache[blocks, 0, offsets],
            attn.v_cache[blocks, 0, offsets],
        )
        if enabled:
            assert calls == [], f"torch fallbacks ran: {calls}"
            reference = U.decode_attention_reference(attn, args, k_before, v_before)
        else:
            assert calls == ["_torch_qkv_impl", "_torch_attention_decode_impl"]

    for name, got, torch_path, want in zip(
        ("output", "K", "V"), results[True], results[False], reference
    ):
        assert got.shape == torch_path.shape, name
        scale = want.abs().max().item()
        for other in (torch_path.double(), want):
            err = (got.double() - other).abs().max().item()
            # Within a few BF16 ULPs of the largest value.
            assert err <= 2**-6 * scale, f"{name}: max error {err} for scale {scale}"
    # The kernel path writes the same K and V to the cache as the torch path.
    torch.testing.assert_close(results[True][1], results[False][1], rtol=0, atol=0)
    torch.testing.assert_close(results[True][2], results[False][2], rtol=0, atol=0)
