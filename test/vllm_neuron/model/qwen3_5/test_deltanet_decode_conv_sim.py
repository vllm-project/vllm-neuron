# SPDX-License-Identifier: Apache-2.0
"""DeltaNet decode kernel with the causal conv (VLLM_NEURON_BACKEND_DELTANET_DECODE_CONV_IN_KERNEL=1).

The kernel (`vllm_neuron/nki/deltanet/decode_conv_inplace.py`) takes the qkv and z projections
and the layer input of each row, and the a and b weights. It does the a and b projections, the
causal conv with the conv window rows of the batch, then the recurrence of decode_inplace.py. It
writes the conv window rows and the state rows in place by slot. These tests check the kernel
against a float64 reference, the rows of other requests, and the layer path against the path
with the conv in torch and the in-place kernel.

Run with the NKI simulator on CPU:
    NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 VLLM_NEURON_CPU_MODE=1 \
        pytest test/vllm_neuron/model/qwen3_5/test_deltanet_decode_conv_sim.py
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1",
    reason="Set NKI_SIMULATOR=1 to run the DeltaNet conv decode kernel in the NKI simulator.",
)

pytest.importorskip("nki")


@pytest.fixture(autouse=True)
def _lnc2(monkeypatch):
    # Qwen3.5 runs at LNC 2 (the platform default for it). The launch grids read
    # the degree at call time, and vLLM Neuron 0.32 defaults to LNC 1.
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")


from libtorch_neuronx_lite.nki.nki_cpu_sim import simulate_nki_kernel  # noqa: E402

from vllm_neuron.model.neuron_config import NeuronConfig  # noqa: E402
from vllm_neuron.model.qwen3_5 import model_bf16 as m  # noqa: E402

from .test_deltanet_decode_inplace_sim import _inplace_reference  # noqa: E402
from .test_deltanet_prefill_v2_sim import (  # noqa: E402
    GROUP,
    NUM_KH,
    _layer_config,
    _NoOpGroup,
    _raw,
    _rel_rms,
)

DIM = 128
HV = NUM_KH * GROUP
C = (2 * NUM_KH + HV) * DIM
Z = HV * DIM
KC = 4


def _conv_inputs(batch, num_rows, hidden=640, seed=0):
    gen = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    return dict(
        qkv=torch.randn(batch, C, generator=gen).to(bf),
        z=torch.randn(batch, Z, generator=gen).to(bf),
        hidden=(torch.randn(batch, hidden, generator=gen) * 0.5).to(bf),
        a_w=(torch.randn(hidden, HV, generator=gen) * 0.1).to(bf),
        b_w=(torch.randn(hidden, HV, generator=gen) * 0.1).to(bf),
        conv_buf=torch.randn(num_rows, C, KC - 1, generator=gen).to(bf),
        conv_w=(torch.randn(C, 1, KC, generator=gen) * 0.5).to(bf),
        a_log=torch.rand(HV, generator=gen) * 2 - 2,
        dt_bias=torch.rand(HV, generator=gen) * 2 - 1,
        norm_weight=(1 + 0.1 * torch.randn(1, DIM, generator=gen)).to(bf),
        state_buf=(torch.randn(num_rows, HV, DIM, DIM, generator=gen) * 0.5).to(bf),
        slot=torch.randperm(num_rows, generator=gen)[:batch].to(torch.int32).reshape(batch, 1),
    )


def _conv_reference(x, eps):
    """float64 step. a, b, the conv output and the SiLU output are rounded to bf16, as in the model.

    Returns (out, new state rows, new conv rows).
    """
    B = x["qkv"].shape[0]
    slot = x["slot"].reshape(-1).long()
    a = (x["hidden"].double() @ x["a_w"].double()).to(torch.bfloat16)
    b = (x["hidden"].double() @ x["b_w"].double()).to(torch.bfloat16)
    window = torch.cat([x["conv_buf"][slot].double(), x["qkv"].double()[:, :, None]], dim=-1)  # [B, C, KC]
    conv = (window * x["conv_w"][:, 0, :].double()).sum(-1)
    act = F.silu(conv.to(torch.bfloat16).double()).to(torch.bfloat16)
    q = act[:, : NUM_KH * DIM].reshape(B, NUM_KH, 1, DIM).expand(B, NUM_KH, GROUP, DIM)
    k = act[:, NUM_KH * DIM : 2 * NUM_KH * DIM].reshape(B, NUM_KH, 1, DIM).expand(B, NUM_KH, GROUP, DIM)
    v = act[:, 2 * NUM_KH * DIM :]
    rows = B * HV
    inner = dict(
        query=q.reshape(rows, DIM),
        key=k.reshape(rows, DIM),
        value=v.reshape(rows, DIM),
        z=x["z"].reshape(rows, DIM),
        a=a.reshape(rows, 1),
        b=b.reshape(rows, 1),
        a_log=x["a_log"].repeat(B).reshape(rows, 1),
        dt_bias=x["dt_bias"].repeat(B).reshape(rows, 1),
        norm_weight=x["norm_weight"],
        state_buf=x["state_buf"],
        slot=x["slot"],
    )
    out, state_rows = _inplace_reference(inner, eps)
    return out, state_rows, window[:, :, 1:].to(torch.bfloat16)


@pytest.mark.parametrize(
    "batch,num_rows,grid,hidden",
    (
        (2, 5, 2, 640),
        (5, 9, 1, 640),
        (8, 16, 2, 640),
        # 1 program, 14 rows: 2 tiles of 7 rows (at most 12 rows of 10 blocks in a tile).
        (14, 17, 1, 640),
        # The hidden size of Qwen3.8-27B.
        (4, 8, 2, 5120),
    ),
)
def test_conv_kernel_matches_reference(batch, num_rows, grid, hidden):
    from vllm_neuron.nki.deltanet.decode_conv_inplace import deltanet_decode_conv_inplace

    x = _conv_inputs(batch, num_rows, hidden)
    state0 = x["state_buf"].clone()
    conv0 = x["conv_buf"].clone()
    # The simulator can write the buffers in place, so take the reference first.
    ref_out, ref_rows, ref_conv = _conv_reference(x, 1e-6)
    out, new_conv, new_buf = simulate_nki_kernel(
        _raw(deltanet_decode_conv_inplace),
        grid,
        dict(x, num_k_heads=NUM_KH, norm_eps=1e-6),
    )
    slot = x["slot"].reshape(-1).long()
    assert out.dtype == torch.bfloat16 and new_buf.dtype == torch.bfloat16
    assert new_conv.shape == conv0.shape and new_buf.shape == state0.shape
    # The new window is a copy of bf16 values.
    assert torch.equal(new_conv[slot], ref_conv)
    # The kernel uses float32 math. Its error is the rounding of the result to bf16.
    # The conv products and the sums of a and b are float32 in the kernel and float64 in
    # the reference, so a bf16 rounding of these values can differ. Allow a little more
    # than the output rounding.
    out_round = _rel_rms(ref_out.to(torch.bfloat16).float(), ref_out)
    assert _rel_rms(out.float(), ref_out) <= 2.0 * out_round + 1e-4
    state_round = _rel_rms(ref_rows.to(torch.bfloat16).double(), ref_rows)
    assert _rel_rms(new_buf[slot].double(), ref_rows) <= 2.0 * state_round + 1e-4
    # The rows of other requests do not change.
    others = torch.ones(num_rows, dtype=torch.bool)
    others[slot] = False
    assert torch.equal(new_buf[others], state0[others])
    assert torch.equal(new_conv[others], conv0[others])


def _layer(monkeypatch, conv_in_kernel, num_seqs=8, hidden=256):
    monkeypatch.setattr(m, "get_tp_group", lambda: _NoOpGroup())
    monkeypatch.setenv("VLLM_NEURON_BACKEND_DELTANET_DECODE_KERNEL", "inplace")
    monkeypatch.setenv("VLLM_NEURON_BACKEND_DELTANET_DECODE_CONV_IN_KERNEL", "1" if conv_in_kernel else "0")
    config = _layer_config()
    # The kernel needs a hidden size that is a multiple of 128.
    config.hidden_size = hidden
    config.torch_dtype = torch.bfloat16
    config.neuron_config = NeuronConfig(num_seqs_buckets=[num_seqs])
    return m.Qwen3_5DeltaNet(config, layer_idx=0)


def _randomize(layer):
    torch.manual_seed(42)
    for name, p in layer.named_parameters():
        with torch.no_grad():
            if name == "a_log":
                p.uniform_(-2.0, 0.0)
            elif name == "dt_bias":
                p.uniform_(-1.0, 1.0)
            elif name in ("recurrent_state", "conv_state"):
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.05)


def test_layer_decode_conv_kernel_matches_inplace(monkeypatch):
    base = _layer(monkeypatch, conv_in_kernel=False)
    _randomize(base)
    # The flag does not change the parameters.
    var = _layer(monkeypatch, conv_in_kernel=True)
    var.load_state_dict(base.state_dict(), strict=True)
    calls = []
    step = var._nki_conv_inplace_decode_forward

    def counted(*args):
        calls.append(args[0].shape[0])
        return step(*args)

    monkeypatch.setattr(var, "_nki_conv_inplace_decode_forward", counted)
    state0 = base.recurrent_state.detach().clone()
    conv0 = base.conv_state.detach().clone()
    batch = 4
    slots = torch.tensor([6, 1, 3, 0])
    torch.manual_seed(5)
    for _ in range(2):
        h = torch.randn(batch, base.hidden_size).to(torch.bfloat16)
        with torch.no_grad():
            out_base = base(h, torch.full((batch,), 7), is_prefill=False, batch_slot_indices=slots)
            out_var = var(h, torch.full((batch,), 7), is_prefill=False, batch_slot_indices=slots)
        assert torch.isfinite(out_var.float()).all()
        assert _rel_rms(out_var.float(), out_base.float()) < 5e-3
    assert calls == [batch, batch]
    st_b, st_v = base.recurrent_state.detach(), var.recurrent_state.detach()
    cv_b, cv_v = base.conv_state.detach(), var.conv_state.detach()
    assert _rel_rms(st_v[slots].double(), st_b[slots].double()) < 5e-3
    assert _rel_rms(cv_v[slots].double(), cv_b[slots].double()) < 5e-3
    # The rows of other requests do not change.
    others = torch.tensor([2, 4, 5, 7])
    assert torch.equal(st_v[others], state0[others])
    assert torch.equal(cv_v[others], conv0[others])
    assert not torch.equal(cv_v[slots], conv0[slots])


def test_conv_kernel_needs_its_flag_and_the_inplace_kernel(monkeypatch):
    var = _layer(monkeypatch, conv_in_kernel=True)
    h = torch.zeros(2, var.hidden_size, dtype=torch.bfloat16)
    assert var._conv_kernel_decode_grid(h) == 2
    var._dn_decode_kernel = "batched"
    assert var._conv_kernel_decode_grid(h) == 0
    off = _layer(monkeypatch, conv_in_kernel=False)
    assert off._conv_kernel_decode_grid(h) == 0
    small = _layer(monkeypatch, conv_in_kernel=True, hidden=64)
    assert small._conv_kernel_decode_grid(torch.zeros(2, 64, dtype=torch.bfloat16)) == 0
    monkeypatch.setenv("VLLM_NEURON_DISABLE_NKI_KERNELS", "1")
    assert var._conv_kernel_decode_grid(h) == 0
