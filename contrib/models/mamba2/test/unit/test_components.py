# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-2 component tests (CPU).

1. ``test_selective_scan_matches_recurrence``: the torch fallback of
   ``src/ssm_ops.py`` against a step-by-step float64 recurrence, with a carried
   state and ``dt == 0`` pad steps.
2. ``test_kernels_simulator``: the nkilib selective scan and depthwise conv
   kernels in the NKI simulator (the device code path) against the torch
   fallbacks.
3. ``test_state_round_trip`` and the tests after it: the state layout of
   ``src/state_cache.py``. A write and a read give the float32 state back with
   about 16 mantissa bits; a padding row (block -1 or 0) reads and writes the
   null block 0 only; a write replaces the whole block.
4. ``test_step_layout``: a slot of -1 or in the null block 0 is a pad token,
   and a row that starts after position 0 continues a request.
5. ``test_mixer_matches_reference``: the Mamba-2 mixer at TP 1 on its paged
   state cache. A prefill of 11 tokens in a 16-token step, then 3 decode steps
   next to a padding row, gives the outputs of one 14-token pass of the HF
   mixer with the group gated RMSNorm. The pad tokens and the padding row
   change no state block of another request.

The mixer runs in bfloat16, as it serves. The accuracy rule of the mixer test
is the one of ``test_tiny_e2e.py``: the error against the float32 reference is
at most 5x the error of the bfloat16 reference, with a floor of 1% of the
largest float32 value.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mamba2/test/unit/test_components.py -v
"""

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module
from mamba2_test_utils import TINY_OVERRIDES, load_reference_model, make_tiny_checkpoint

LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


class _MockSlice:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


class _FakeTPGroup:
    world_size = 1
    rank_in_group = 0
    device_group = None


def _scan_float64(x, dt, A, B, C, D, h0):
    """Step-by-step float64 selective scan."""
    x, dt, A, B, C, D, h = (t.double() for t in (x, dt, A, B, C, D, h0))
    ys = []
    for t in range(x.shape[2]):
        h = (
            torch.exp(dt[:, :, t, None] * A) * h
            + (dt[:, :, t] * x[:, :, t])[:, :, None] * B[:, None, :, t]
        )
        ys.append((h * C[:, None, :, t]).sum(-1) + D * x[:, :, t])
    return torch.stack(ys, dim=-1), h


def _scan_inputs(length: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    batch, channels, n = 2, 128, 16
    x = torch.randn(batch, channels, length, generator=gen)
    dt = torch.rand(batch, channels, length, generator=gen) * 0.1
    A = -torch.rand(channels, n, generator=gen) - 0.1
    B = torch.randn(batch, n, length, generator=gen)
    C = torch.randn(batch, n, length, generator=gen)
    D = torch.randn(channels, generator=gen)
    h0 = torch.randn(batch, channels, n, generator=gen)
    return x, dt, A, B, C, D, h0


# =============================================================================
# 1-2. Selective scan and conv
# =============================================================================


@pytest.mark.parametrize("length", [1, 7, 32])
def test_selective_scan_matches_recurrence(length: int):
    ops = src_module("ssm_ops")
    x, dt, A, B, C, D, h0 = _scan_inputs(length)
    # Two pad steps: dt == 0 keeps the state.
    if length > 2:
        dt[:, :, -2:] = 0.0
    y, state = ops.torch_selective_scan(x, dt, A, B, C, D, h0)
    y_ref, state_ref = _scan_float64(x, dt, A, B, C, D, h0)
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state.double(), state_ref, rtol=1e-4, atol=1e-4)
    if length > 2:
        _, state_before_pad = _scan_float64(
            x[..., :-2], dt[..., :-2], A, B[..., :-2], C[..., :-2], D, h0
        )
        torch.testing.assert_close(
            state.double(), state_before_pad, rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("length", [1, 32])
def test_kernels_simulator(monkeypatch, length: int):
    """The NKI kernels in the simulator match the torch fallbacks."""
    ops = src_module("ssm_ops")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

    x, dt, A, B, C, D, h0 = _scan_inputs(length, seed=1)
    assert ops.can_use_nki_selective_scan(x, dt, A, B, C, h0)
    y, state = ops.selective_scan(x, dt, A, B, C, D, h0)
    y_ref, state_ref = ops.torch_selective_scan(x, dt, A, B, C, D, h0)
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, state_ref, rtol=1e-4, atol=1e-4)

    gen = torch.Generator().manual_seed(2)
    img = torch.randn(2, 160, length + 3, generator=gen)
    weight = torch.randn(160, 4, generator=gen)
    assert ops.can_use_nki_depthwise_conv1d(img, weight)
    out = ops.depthwise_conv1d(img, weight)
    ref = torch.nn.functional.conv1d(img, weight.unsqueeze(1), groups=160)
    assert out.shape == (2, 160, length)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_kernels_refused_on_cpu_without_simulator(monkeypatch):
    ops = src_module("ssm_ops")
    monkeypatch.setenv("NKI_SIMULATOR", "0")
    x, dt, A, B, C, D, h0 = _scan_inputs(4)
    assert not ops.can_use_nki_selective_scan(x, dt, A, B, C, h0)
    assert not ops.can_use_nki_depthwise_conv1d(torch.zeros(1, 8, 6), torch.zeros(8, 4))
    # 96 channels are not a multiple of the 128-channel tile.
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    assert not ops.can_use_nki_selective_scan(
        x[:, :96], dt[:, :96], A[:96], B, C, h0[:, :96]
    )


# =============================================================================
# 3. State layout
# =============================================================================

_SSM, _CONV = (4, 32, 16), (160, 3)


def _cache(num_blocks: int = 6, block_size: int = 32):
    state_cache = src_module("state_cache")
    cells = state_cache.state_cells(_SSM, _CONV)
    heads = state_cache.state_cache_heads(cells, block_size)
    shape = (num_blocks, heads, block_size, state_cache.STATE_HEAD_SIZE)
    return torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(
        shape, dtype=torch.bfloat16
    )


def test_state_round_trip():
    state_cache = src_module("state_cache")
    k, v = _cache()
    gen = torch.Generator().manual_seed(0)
    conv = torch.randn(2, *_CONV, generator=gen)
    ssm = torch.randn(2, *_SSM, generator=gen) * 100
    blocks = torch.tensor([3, 5])
    state_cache.write_state(k, v, blocks, conv, ssm)
    conv_back, ssm_back = state_cache.read_state(k, v, blocks, _SSM, _CONV)
    assert conv_back.dtype == ssm_back.dtype == torch.float32
    # hi + lo of BF16 keeps about 16 mantissa bits.
    torch.testing.assert_close(conv_back, conv, rtol=2**-15, atol=0)
    torch.testing.assert_close(ssm_back, ssm, rtol=2**-15, atol=0)
    # A BF16 copy keeps 8 bits, so the low part matters.
    assert (ssm.bfloat16().float() - ssm).abs().max() > 1e-3


def test_state_block_ids():
    state_cache = src_module("state_cache")
    table = torch.tensor([[3, 4], [-1, -1], [9, 2], [0, 0]])
    assert state_cache.state_block_ids(table, 6).tolist() == [3, 0, 0, 0]


def test_padding_rows_write_the_null_block():
    state_cache = src_module("state_cache")
    k, v = _cache()
    blocks = state_cache.state_block_ids(torch.tensor([[2], [-1]]), k.shape[0])
    conv = torch.ones(2, *_CONV)
    ssm = torch.ones(2, *_SSM)
    state_cache.write_state(k, v, blocks, conv, ssm)
    touched = sorted(
        {int(b) for b in torch.nonzero(k.reshape(k.shape[0], -1).abs().sum(1))}
    )
    assert touched == [0, 2]


def test_write_replaces_the_whole_block():
    state_cache = src_module("state_cache")
    k, v = _cache()
    k.fill_(7.0)
    v.fill_(7.0)
    blocks = torch.tensor([1])
    state_cache.write_state(k, v, blocks, torch.zeros(1, *_CONV), torch.zeros(1, *_SSM))
    assert k[1].abs().max() == 0 and v[1].abs().max() == 0
    assert (k[2] == 7.0).all() and (v[0] == 7.0).all()


# =============================================================================
# 4. Step layout
# =============================================================================


def test_step_layout():
    model = src_module("model")
    meta = {
        "block_table_tensor": torch.tensor([[3], [-1]]),
        "block_size": 32,
        "slot_mapping": torch.tensor([96 + 5, -1]),
    }
    rows, valid, warm = model.step_layout(torch.tensor([5, 0]), meta)
    assert rows == 2
    assert valid.tolist() == [True, False]
    assert warm.tolist() == [True, False]

    meta = {
        "block_table_tensor": torch.tensor([[2]]),
        "block_size": 32,
        "slot_mapping": torch.tensor([64, 65, 66, 0, -1, -1]),
    }
    rows, valid, warm = model.step_layout(torch.tensor([0, 1, 2, 0, 0, 0]), meta)
    assert rows == 1
    assert valid.tolist() == [True, True, True, False, False, False]
    assert warm.tolist() == [False]

    with pytest.raises(ValueError, match="same padded length"):
        model.step_layout(
            torch.zeros(5, dtype=torch.long),
            {**meta, "block_table_tensor": torch.zeros(2, 1)},
        )


# =============================================================================
# 5. Mixer at TP 1
# =============================================================================


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mamba2_mixer")))


def _build_mixer(monkeypatch, hf_mixer, block_size: int):
    """Build the src mixer at TP 1 and load it from the HF mixer tensors."""
    from transformers import AutoConfig

    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup())
    config = src_module("config").Mamba2Config.from_configs(
        AutoConfig.from_pretrained(hf_mixer.checkpoint), NeuronConfig()
    )
    mixer = model.Mamba2Mixer(config, 0, block_size)
    sources = {
        "in_proj_weight": "in_proj.weight",
        "conv1d_weight": "conv1d.weight",
        "conv1d_bias": "conv1d.bias",
        "A_log": "A_log",
        "D": "D",
        "dt_bias": "dt_bias",
        "norm_weight": "norm.weight",
        "out_proj_weight": "out_proj.weight",
    }
    hf_tensors = dict(hf_mixer.module.state_dict())
    with torch.no_grad():
        for name, param in mixer.named_parameters():
            loaded = get_weight_loader(param).load(
                [_MockSlice(hf_tensors[sources[name]])], 0
            )
            param.copy_(loaded.to(param.dtype))
    return mixer


class _HFMixer:
    def __init__(self, checkpoint: str, dtype: torch.dtype):
        self.checkpoint = checkpoint
        self.module = load_reference_model(checkpoint, dtype).backbone.layers[0].mixer


def _check_close(name: str, got, ref32, ref16):
    base_floor = BASE_FLOOR_FRACTION * ref32.abs().max().item()
    tgt = (got.float() - ref32).abs().max().item()
    base = max((ref16.float() - ref32).abs().max().item(), base_floor)
    assert tgt <= LINF_RATIO * base, (
        f"{name}: error {tgt:.5f} is more than {LINF_RATIO}x the BF16 reference "
        f"error {base:.5f}."
    )


def test_mixer_matches_reference(monkeypatch, tiny_checkpoint):
    """Prefill with pad tokens and decode next to a padding row, on the paged cache."""
    state_cache = src_module("state_cache")
    model = src_module("model")
    block_size = 32
    hf32 = _HFMixer(tiny_checkpoint, torch.float32)
    hf16 = _HFMixer(tiny_checkpoint, torch.bfloat16)
    mixer = _build_mixer(monkeypatch, hf32, block_size)

    num_blocks = 4
    heads = mixer.cache_heads
    shape = (num_blocks, heads, block_size, state_cache.STATE_HEAD_SIZE)
    mixer.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    mixer.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    # Block 3 belongs to another request. Nothing in this test may change it.
    other = torch.randn(1, heads, block_size, state_cache.STATE_HEAD_SIZE)
    mixer.k_cache[3] = other[0].bfloat16()
    mixer.v_cache[3] = other[0].bfloat16()
    other_k, other_v = mixer.k_cache[3].clone(), mixer.v_cache[3].clone()

    hidden = TINY_OVERRIDES["hidden_size"]
    gen = torch.Generator().manual_seed(3)
    total, real, bucket = 14, 11, 16
    seq = torch.randn(1, total, hidden, generator=gen)
    with torch.no_grad():
        ref32 = hf32.module(seq.float())[0]
        ref16 = hf16.module(seq.bfloat16())[0]

    request_block = 2

    def run(tokens, positions, slots, table):
        meta = {
            "block_table_tensor": torch.tensor(table),
            "block_size": block_size,
            "slot_mapping": torch.tensor(slots),
        }
        _, valid, warm = model.step_layout(torch.tensor(positions), meta)
        with torch.no_grad():
            return mixer(tokens.bfloat16(), valid, warm, {mixer.layer_name: meta})

    # Prefill: 11 real tokens and 5 pad tokens (slot -1 and position 0).
    tokens = torch.zeros(bucket, hidden)
    tokens[:real] = seq[0, :real]
    tokens[real:] = torch.randn(bucket - real, hidden, generator=gen)
    positions = list(range(real)) + [0] * (bucket - real)
    slots = [request_block * block_size + p for p in range(real)] + [-1] * (
        bucket - real
    )
    out = run(tokens, positions, slots, [[request_block]])
    _check_close("prefill", out[:real], ref32[:real], ref16[:real])

    # Decode: the request in row 0, a padding row (block -1) in row 1.
    for pos in range(real, total):
        tokens = torch.stack([seq[0, pos], torch.randn(hidden, generator=gen)])
        out = run(
            tokens,
            [pos, 0],
            [request_block * block_size + pos, -1],
            [[request_block], [-1]],
        )
        _check_close(
            f"decode {pos}", out[:1], ref32[pos : pos + 1], ref16[pos : pos + 1]
        )

    assert torch.equal(mixer.k_cache[3], other_k)
    assert torch.equal(mixer.v_cache[3], other_v)
    assert mixer.k_cache[1].abs().max() == 0
