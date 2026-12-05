# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PLaMo-2 component tests (CPU).

1. ``test_ssd_prefill_matches_recurrence``, ``test_decode_step_matches_recurrence``
   and ``test_conv_matches_conv1d``: the torch operations of ``src/ssm.py``
   against a step-by-step float64 recurrence and ``F.conv1d``, with a carried
   state and pad tokens.
2. ``test_mamba_mixer_state_pages``: the Mamba mixer at TP 1 on recurrent
   state pages carved the way the runner carves them. A prefill of 11 tokens
   in a 16-token step, then 3 decode steps, gives the outputs of one 14-token
   pass of the reference. The pad tokens of the prefill and a pad decode row
   change no state page.
3. ``test_attention_prefill_pad_slots``: the attention prefill writes the K/V
   of a pad token (slot -1) to the null block 0 only, and the output of the
   real tokens matches the reference.

The model code runs in bfloat16, as it serves. The accuracy rule of the
mixer and attention tests is the one of ``test_tiny_e2e.py``: the error
against the float32 reference is at most 5x the error of the bfloat16
reference, with a floor of 1% of the largest float32 value.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/plamo2/test/unit/test_components.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module
from plamo2_reference import Plamo2Reference
from plamo2_test_utils import TINY_CONFIG, make_tiny_checkpoint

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


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_plamo2_components")))


@pytest.fixture(scope="module")
def refs(tiny_checkpoint):
    return (
        Plamo2Reference(tiny_checkpoint, torch.float32),
        Plamo2Reference(tiny_checkpoint, torch.bfloat16),
    )


def _check_three_way(got, ref32, ref16, what):
    floor = BASE_FLOOR_FRACTION * ref32.abs().max().item()
    tgt = (got.float() - ref32.float()).abs().max().item()
    base = max((ref16.float() - ref32.float()).abs().max().item(), floor)
    assert tgt <= LINF_RATIO * base, (
        f"{what}: the error {tgt:.5f} is more than {LINF_RATIO}x the bfloat16 "
        f"reference error {base:.5f}."
    )


def _load_module(module, ref32: Plamo2Reference, prefix: str):
    """Fill the parameters of ``module`` through its weight loaders at TP 1."""
    names = {
        "in_proj_weight": "in_proj.weight",
        "conv_weight": "conv1d.weight",
        "bcdt_proj_weight": "bcdt_proj.weight",
        "dt_proj_weight": "dt_proj.weight",
        "A_log": "A_log",
        "D": "D",
        "dt_bias": "dt_bias",
        "dt_norm_weight": "dt_norm_weight",
        "B_norm_weight": "B_norm_weight",
        "C_norm_weight": "C_norm_weight",
        "out_proj_weight": "out_proj.weight",
        "qkv_proj_weight": "qkv_proj.weight",
        "q_weight": "q_weight",
        "k_weight": "k_weight",
        "o_proj_weight": "o_proj.weight",
    }
    with torch.no_grad():
        for name, param in module.named_parameters():
            tensor = ref32.w[f"{prefix}.{names[name]}"]
            value = get_weight_loader(param).load([_MockSlice(tensor)], 0)
            assert value.shape == param.shape, name
            param.copy_(value)


# =============================================================================
# 1. Mamba-2 operations
# =============================================================================


def _recurrence(x, dt, A, B, C, D, state):
    """Step-by-step float64 recurrence. x: [h, T, P], dt: [h, T], B, C: [T, N]."""
    x, dt, A, B, C, D, s = (t.double() for t in (x, dt, A, B, C, D, state))
    ys = []
    for t in range(x.shape[1]):
        s = torch.exp(dt[:, t] * A)[:, None, None] * s + (
            (dt[:, t, None] * x[:, t])[:, :, None] * B[t][None, None, :]
        )
        ys.append(torch.einsum("hpn,n->hp", s, C[t]) + D[:, None] * x[:, t])
    return torch.stack(ys, dim=1), s


def test_ssd_prefill_matches_recurrence():
    ssm = src_module("ssm")
    torch.manual_seed(0)
    h, T, P, N = 3, 24, 8, 16
    x = torch.randn(1, h, T, P)
    dt = torch.rand(1, h, T) * 0.5
    A = -torch.rand(h) * 4
    B, C = torch.randn(1, T, N), torch.randn(1, T, N)
    D = torch.randn(h)
    state = torch.randn(1, h, P, N)
    # The last 5 tokens are pads: dt = 0 and x = 0 keep the state.
    dt[..., -5:] = 0
    x[..., -5:, :] = 0
    y, final = ssm.ssd_prefill(x, dt, A, B, C, D, state)
    y_ref, s_ref = _recurrence(x[0], dt[0], A, B[0], C[0], D, state[0])
    torch.testing.assert_close(y[0].double(), y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(final[0].double(), s_ref, atol=1e-4, rtol=1e-4)
    _, s_real = _recurrence(
        x[0, :, :-5], dt[0, :, :-5], A, B[0, :-5], C[0, :-5], D, state[0]
    )
    torch.testing.assert_close(final[0].double(), s_real, atol=1e-4, rtol=1e-4)


def test_decode_step_matches_recurrence():
    ssm = src_module("ssm")
    torch.manual_seed(1)
    b, h, P, N = 2, 3, 8, 16
    x, dt = torch.randn(b, h, P), torch.rand(b, h)
    A, D = -torch.rand(h) * 4, torch.randn(h)
    B, C = torch.randn(b, N), torch.randn(b, N)
    state = torch.randn(b, h, P, N)
    y, new_state = ssm.selective_scan_decode(x, dt, A, B, C, D, state)
    for r in range(b):
        y_ref, s_ref = _recurrence(
            x[r][:, None], dt[r][:, None], A, B[r][None], C[r][None], D, state[r]
        )
        torch.testing.assert_close(y[r].double(), y_ref[:, 0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(new_state[r].double(), s_ref, atol=1e-5, rtol=1e-5)


def test_conv_matches_conv1d():
    ssm = src_module("ssm")
    torch.manual_seed(2)
    b, ch, T, K = 2, 6, 10, 4
    x = torch.randn(b, ch, T)
    w = torch.randn(ch, K)
    state = torch.randn(b, ch, K - 1)
    num_valid = torch.tensor([10, 7])
    y, new_state = ssm.causal_depthwise_conv1d(x, w, state, num_valid=num_valid)
    xs = torch.cat([state, x], dim=-1)
    y_ref = F.conv1d(xs, w[:, None, :], groups=ch)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    # The new state is the last K - 1 inputs up to the last real token.
    for r, n in enumerate(num_valid.tolist()):
        torch.testing.assert_close(new_state[r], xs[r, :, n : n + K - 1])


# =============================================================================
# 2. Mamba mixer on recurrent state pages
# =============================================================================


def _state_pool(mixer, num_pages: int):
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_neuron.functional.recurrent_state import (
        prepare_mamba_state_cache_access,
    )
    from vllm_neuron.model.kv_cache import carve_mamba_state_views

    spec = MambaSpec(
        shapes=mixer.state_shapes, dtypes=mixer.state_dtypes, block_size=256
    )
    raw = torch.zeros(num_pages * spec.page_size_bytes, dtype=torch.int8)
    views = carve_mamba_state_views(raw, spec)
    bases, layout = prepare_mamba_state_cache_access(views)
    mixer.state_cache_bases = tuple(bases)
    mixer.state_cache_layout = layout
    return views


def _recurrent_meta(read, write, cold):
    return {
        "recurrent_state_read_page_ids": torch.tensor(read, dtype=torch.int32)[:, None],
        "recurrent_state_write_page_ids": torch.tensor(write, dtype=torch.int32)[
            :, None
        ],
        "recurrent_state_cold": torch.tensor(cold),
    }


def test_mamba_mixer_state_pages(monkeypatch, refs):
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup())
    ref32, ref16 = refs
    config = src_module("config").Plamo2Config.from_configs(
        dict(TINY_CONFIG), NeuronConfig()
    )
    mixer = model.Plamo2Mamba(config, 0)
    _load_module(mixer, ref32, "model.layers.layers.0.mixer")
    views = _state_pool(mixer, num_pages=4)
    for view in views:
        view.fill_(float("nan"))  # a fresh page can hold any bytes, also NaN

    torch.manual_seed(3)
    H = config.hidden_size
    total, real, bucket = 14, 11, 16
    h32 = torch.randn(total, H)
    h16 = h32.to(torch.bfloat16)

    # Prefill of 11 real tokens and 5 pads. Page 2 is the state of the request.
    x = torch.cat([h16[:real], torch.zeros(bucket - real, H, dtype=torch.bfloat16)])
    valid = torch.arange(bucket) < real
    meta = {mixer.name: _recurrent_meta([2], [2], [True])}
    outs = [mixer(x, None, None, valid, meta, True)[:real]]
    # Three decode steps in two rows. Row 1 is a pad row: page 0, cold, invalid.
    for t in range(real, total):
        x = torch.stack([h16[t], torch.zeros(H, dtype=torch.bfloat16)])
        valid = torch.tensor([True, False])
        meta = {mixer.name: _recurrent_meta([2, 0], [2, 0], [False, True])}
        outs.append(mixer(x, None, None, valid, meta, False)[:1])
    got = torch.cat(outs)

    want32 = ref32.mamba(0, h32, {})
    want16 = ref16.mamba(0, h16, {})
    _check_three_way(got, want32, want16, "Mamba mixer output")
    # The pages that no request owns keep their bytes.
    for page in (1, 3):
        assert torch.isnan(views[1][page]).all()


# =============================================================================
# 3. Attention prefill with pad slots
# =============================================================================


def test_attention_prefill_pad_slots(monkeypatch, refs):
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup())
    ref32, ref16 = refs
    config = src_module("config").Plamo2Config.from_configs(
        dict(TINY_CONFIG), NeuronConfig()
    )
    attn = model.Plamo2Attention(config, 1)
    _load_module(attn, ref32, "model.layers.layers.1.mixer")
    num_blocks, block = 4, 16
    attn.k_cache = torch.zeros(
        num_blocks, 1, block, config.head_dim, dtype=torch.bfloat16
    )
    attn.v_cache = torch.zeros_like(attn.k_cache)

    torch.manual_seed(4)
    real, bucket = 13, 16
    h32 = torch.randn(real, config.hidden_size)
    x = torch.cat(
        [
            h32.to(torch.bfloat16),
            torch.zeros(bucket - real, config.hidden_size, dtype=torch.bfloat16),
        ]
    )
    # The request owns block 2. The pad tokens have slot -1.
    slots = torch.cat(
        [2 * block + torch.arange(real), torch.full((bucket - real,), -1)]
    ).to(torch.int64)
    positions = torch.arange(bucket)
    meta = {
        attn.name: {
            "slot_mapping": slots,
            "block_size": block,
            "block_table_tensor": torch.tensor([[2, -1]], dtype=torch.int32),
            "max_query_len": bucket,
            "decode_token_threshold": 1,
            "max_blocks_per_seq": 2,
        }
    }
    rope = model.Plamo2RotaryEmbedding(config)
    out = attn(x, positions, rope(positions, "cpu", torch.bfloat16), None, meta, True)

    # Blocks 1 and 3 are untouched. Block 0 (the null block) took the pads.
    assert not attn.k_cache[1].any() and not attn.k_cache[3].any()
    assert attn.k_cache[2, 0, :real].abs().sum() > 0
    assert not attn.k_cache[2, 0, real:].any()

    _check_three_way(
        out[:real],
        ref32.attention(1, h32, {}, 0),
        ref16.attention(1, h32.to(torch.bfloat16), {}, 0),
        "Attention prefill output",
    )
    # The cached K of the real tokens is the normed, rotated K of the reference.
    cache16 = {}
    ref16.attention(1, h32.to(torch.bfloat16), cache16, 0)
    k_ref = cache16[("attn", 1)][0][0]  # [T, Dh], before RoPE
    cos, sin = rope(torch.arange(real), "cpu", torch.bfloat16)
    k_rot = k_ref * cos + torch.cat((-k_ref[:, 64:], k_ref[:, :64]), dim=-1) * sin
    torch.testing.assert_close(
        attn.k_cache[2, 0, :real].float(), k_rot.float(), atol=0.05, rtol=0.02
    )
