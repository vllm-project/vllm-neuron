# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoeHybrid component tests (CPU).

1. ``test_ssd_scan_matches_sequential_recurrence``: the chunked SSD scan of
   ``src/mamba_ops.py`` against a float64 token-by-token recurrence, from a
   zero and from a nonzero initial state.
2. ``test_causal_conv_matches_conv1d``: the prefill and decode conv paths
   against ``torch.nn.functional.conv1d``.
3. ``test_kernels_match_torch_path``: the conv and SSD scan NKI kernels of
   ``src/kernels/`` in the NKI simulator against the torch paths.
4. ``test_mamba_mixer_matches_hf``: the Mamba-2 mixer against the transformers
   ``GraniteMoeHybridMambaLayer`` over a padded prefill and three decode
   steps. The state goes through recurrent state pages carved the way Model
   Runner V2 carves them, with a cold read, a pad row and an untouched page.
5. ``test_moe_block_matches_hf``: the MoE block with the shared MLP against
   the transformers MoE block and shared MLP, in prefill and in decode.
6. ``test_attention_prefill_pad_slots``: a prefill K/V write with pad slots
   (-1) writes the real slots and leaves the last cache block unchanged.
7. ``test_decode_context_check``: the decode context check accepts a context
   that is a multiple of 128 tokens per logical core and refuses the others.

The transformers modules are the reference in FP32 and in BF16. The error of
the implementation against FP32 must be at most 5x the BF16 reference error,
with a floor of 1% of the largest FP32 value.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/granitemoehybrid/test/unit/test_components.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module
from granitemoehybrid_test_utils import TINY_CONFIG, patch_tp_group, tiny_state_dict

LINF_RATIO = 5.0
FLOOR_FRACTION = 0.01


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


class _MockSlice:
    """The ``safe_open`` slice interface for an in-memory tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def __getitem__(self, index):
        return self._tensor[index]

    def get_shape(self):
        return list(self._tensor.shape)


def _assert_three_way(got, fp32, bf16, name: str) -> None:
    err = (got.float() - fp32.float()).abs().max().item()
    base = max(
        (bf16.float() - fp32.float()).abs().max().item(),
        FLOOR_FRACTION * fp32.float().abs().max().item(),
    )
    assert err <= LINF_RATIO * base, (
        f"{name}: error {err:.4g} against FP32 is over {LINF_RATIO}x the BF16 "
        f"reference error {base:.4g}."
    )


def _src_config():
    return src_module("config").GraniteMoeHybridConfig.from_configs(dict(TINY_CONFIG))


def _hf_config():
    from transformers import GraniteMoeHybridConfig

    return GraniteMoeHybridConfig(**TINY_CONFIG)


def _load_module(module, hf: dict, mappings: dict) -> None:
    """Load each parameter of ``module`` through its weight loader (rank 0)."""
    state = {}
    for name, param in module.named_parameters():
        keys = mappings[name]
        keys = keys if isinstance(keys, list) else [keys]
        state[name] = (
            get_weight_loader(param)
            .load([_MockSlice(hf[k]) for k in keys], 0)
            .to(param.dtype)
        )
    module.load_state_dict(state, strict=True, assign=True)


# =============================================================================
# 1-3. Mamba operations
# =============================================================================


def _sequential_scan(x, dt, A, B, C, D, state):
    """Float64 token-by-token SSD recurrence (``ngroups == 1``)."""
    x, dt, A, B, C, D = (t.double() for t in (x, dt, A, B, C, D))
    state = state.double().clone()  # [b, h, ds, hd]
    ys = []
    for t in range(x.shape[2]):
        decay = torch.exp(dt[:, :, t] * A.view(1, -1))
        dbx = torch.einsum("bs,bhd->bhsd", B[:, t], dt[:, :, t, None] * x[:, :, t])
        state = decay[..., None, None] * state + dbx
        ys.append(
            torch.einsum("bs,bhsd->bhd", C[:, t], state) + D.view(1, -1, 1) * x[:, :, t]
        )
    return torch.stack(ys, dim=2), state


def _scan_inputs(b=2, h=4, t=64, hd=16, ds=8, warm=False):
    x = torch.randn(b, h, t, hd)
    dt = F.softplus(torch.randn(b, h, t) - 2.0)
    A = -torch.exp(torch.rand(h) * 2.0)
    B, C = torch.randn(b, t, ds), torch.randn(b, t, ds)
    D = 1.0 + 0.1 * torch.randn(h)
    state = torch.randn(b, h, ds, hd) if warm else torch.zeros(b, h, ds, hd)
    return x, dt, A, B, C, D, state


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize("chunk_size", [1, 16, 64])
def test_ssd_scan_matches_sequential_recurrence(chunk_size: int, warm: bool):
    """The chunked scan equals the token-by-token recurrence in fp32."""
    ops = src_module("mamba_ops")
    inputs = _scan_inputs(warm=warm)
    y, state = ops.ssd_scan(*inputs, chunk_size=chunk_size)
    y_ref, state_ref = _sequential_scan(*inputs)
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state.double(), state_ref, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="not a multiple of chunk_size"):
        ops.ssd_scan(*_scan_inputs(t=10), chunk_size=4)


def test_causal_conv_matches_conv1d():
    """The prefill and decode conv paths equal a causal depthwise conv1d."""
    ops = src_module("mamba_ops")
    channels, k, t = 6, 4, 9
    weight, bias = torch.randn(channels, k), torch.randn(channels)
    history = torch.randn(channels, k - 1)
    x = torch.randn(channels, t)
    x_ext = torch.cat([history, x], dim=1)
    ref = F.conv1d(x_ext.unsqueeze(0), weight.unsqueeze(1), bias, groups=channels)[0]
    out = ops.causal_conv1d_prefill(x_ext, weight, bias)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    # Decode: the window of the last token is its K inputs.
    window = x_ext[:, -k:].t().unsqueeze(0)  # [1, K, C]
    torch.testing.assert_close(
        ops.causal_conv1d_decode(window, weight, bias)[0], ref[:, -1]
    )


def test_kernels_match_torch_path(monkeypatch):
    """The conv and SSD scan kernels in the NKI simulator equal the torch paths."""
    ops = src_module("mamba_ops")
    channels, k = 288, 4
    x_ext = torch.randn(channels, k - 1 + 64).to(torch.bfloat16)
    weight = torch.randn(channels, k).to(torch.bfloat16)
    bias = torch.randn(channels).to(torch.bfloat16)
    inputs = _scan_inputs(b=1, h=4, t=128, hd=64, ds=16, warm=True)

    # The simulator needs a platform target on a host without Neuron devices.
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NKI_SIMULATOR", "0")
    assert not ops._can_use_nki_ssd(inputs[0], inputs[3], 64)
    conv_torch = ops.causal_conv1d_prefill(x_ext, weight, bias)
    y_torch, s_torch = ops.ssd_scan(*inputs, chunk_size=64)

    monkeypatch.setenv("NKI_SIMULATOR", "1")
    assert ops._can_use_nki_depthwise_conv(x_ext, k)
    assert ops._can_use_nki_ssd(inputs[0], inputs[3], 64)
    conv_nki = ops.causal_conv1d_prefill(x_ext, weight, bias)
    y_nki, s_nki = ops.ssd_scan(*inputs, chunk_size=64)

    torch.testing.assert_close(conv_nki, conv_torch, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y_nki, y_torch, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(s_nki, s_torch, rtol=1e-3, atol=1e-3)


# =============================================================================
# 4. Mamba-2 mixer
# =============================================================================


def _bind_state_pages(mixer, num_pages: int) -> list[torch.Tensor]:
    """Carve state pages as the runner does, fill them with NaN, and bind them."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_neuron.functional.recurrent_state import (
        prepare_mamba_state_cache_access,
    )
    from vllm_neuron.model.kv_cache import carve_mamba_state_views

    layer = mixer.recurrent_layer_spec()
    spec = MambaSpec(block_size=1, shapes=layer.state_shapes, dtypes=layer.state_dtypes)
    raw = torch.zeros(num_pages * spec.page_size_bytes, dtype=torch.int8)
    views = carve_mamba_state_views(raw, spec)
    for view in views:
        view.fill_(float("nan"))
    bases, layout = prepare_mamba_state_cache_access(views)
    mixer.state_cache_bases = tuple(bases)
    mixer.state_cache_layout = layout
    return views


def _mixer_meta(name, read, write, cold, max_query_len):
    return {
        name: {
            "recurrent_state_read_page_ids": torch.tensor(read, dtype=torch.int32),
            "recurrent_state_write_page_ids": torch.tensor(write, dtype=torch.int32),
            "recurrent_state_cold": torch.tensor(cold),
            "max_query_len": max_query_len,
            "decode_token_threshold": 1,
        }
    }


@torch.no_grad()
def test_mamba_mixer_matches_hf(monkeypatch):
    """A padded prefill and three decode steps match the transformers mixer."""
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
        GraniteMoeHybridMambaLayer,
    )

    model_mod = src_module("model")
    patch_tp_group(monkeypatch, model_mod, 1)
    mixer = model_mod.GraniteMoeHybridMamba(_src_config(), 0)
    hf = tiny_state_dict(TINY_CONFIG)
    p = "model.layers.0.mamba"
    names = {
        "in_proj_weight": "in_proj.weight",
        "conv1d_weight": "conv1d.weight",
        "conv1d_bias": "conv1d.bias",
        "A_log": "A_log",
        "D": "D",
        "dt_bias": "dt_bias",
        "norm_weight": "norm.weight",
        "out_proj_weight": "out_proj.weight",
    }
    _load_module(mixer, hf, {k: f"{p}.{v}" for k, v in names.items()})

    hf_state = {v: hf[f"{p}.{v}"] for v in names.values()}
    refs = {}
    for dtype in (torch.float32, torch.bfloat16):
        ref = GraniteMoeHybridMambaLayer(_hf_config(), 0).to(dtype)
        ref.load_state_dict({k: v.to(dtype) for k, v in hf_state.items()})
        refs[dtype] = ref.eval()

    page, num_pages = 2, 4
    views = _bind_state_pages(mixer, num_pages)
    H = TINY_CONFIG["hidden_size"]
    prompt, steps, bucket = 13, 3, 16
    hidden = torch.randn(prompt + steps, H).to(torch.bfloat16)

    outputs = []
    # Prefill: 13 tokens padded to 16. The pad tokens have position 0. The
    # page is cold, so its NaN content is not read.
    h = torch.cat([hidden[:prompt], torch.randn(bucket - prompt, H).to(torch.bfloat16)])
    pos = torch.tensor(list(range(prompt)) + [0] * (bucket - prompt), dtype=torch.int32)
    meta = _mixer_meta(mixer.name, [[page]], [[page]], [True], bucket)
    outputs.append(mixer(h, pos, meta)[:prompt])
    # Decode: row 0 is the request, row 1 a pad row that reads and writes the
    # null page 0.
    for t in range(prompt, prompt + steps):
        h = torch.stack([hidden[t], torch.randn(H).to(torch.bfloat16)])
        pos = torch.tensor([t, 0], dtype=torch.int32)
        meta = _mixer_meta(mixer.name, [[page], [0]], [[page], [0]], [False, True], 1)
        outputs.append(mixer(h, pos, meta)[:1])
    got = torch.cat(outputs)

    fp32 = refs[torch.float32](hidden.float().unsqueeze(0))[0]
    bf16 = refs[torch.bfloat16](hidden.unsqueeze(0))[0]
    assert got.shape == fp32.shape and got.dtype == torch.bfloat16
    _assert_three_way(got[:prompt], fp32[:prompt], bf16[:prompt], "prefill")
    _assert_three_way(got[prompt:], fp32[prompt:], bf16[prompt:], "decode")

    # The request page holds finite state. The null page and the unused page
    # are not written.
    for view in views:
        assert torch.isfinite(view[page]).all()
        assert torch.isnan(view[0]).all() and torch.isnan(view[3]).all()


# =============================================================================
# 5. MoE block and shared MLP
# =============================================================================


@torch.no_grad()
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_moe_block_matches_hf(monkeypatch, phase: str):
    """The MoE block with the shared MLP matches the transformers modules."""
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
        GraniteMoeHybridMLP,
        GraniteMoeHybridMoE,
        GraniteMoeHybridRMSNorm,
    )

    model_mod = src_module("model")
    patch_tp_group(monkeypatch, model_mod, 1)
    moe = model_mod.GraniteMoeHybridMoE(_src_config(), 0, "layers.0.mamba")
    hf = tiny_state_dict(TINY_CONFIG)
    p = "model.layers.0"
    mappings = {
        "post_attention_layernorm.weight": f"{p}.post_attention_layernorm.weight",
        "router_weight": f"{p}.block_sparse_moe.router.layer.weight",
        "gate_up_proj_weight": f"{p}.block_sparse_moe.input_linear.weight",
        "down_proj_weight": f"{p}.block_sparse_moe.output_linear.weight",
        "shared_gate_weight": f"{p}.shared_mlp.input_linear.weight",
        "shared_up_weight": f"{p}.shared_mlp.input_linear.weight",
        "shared_down_weight": f"{p}.shared_mlp.output_linear.weight",
    }
    _load_module(moe, hf, mappings)

    def reference(dtype, x):
        config = _hf_config()
        norm = GraniteMoeHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        norm.weight.copy_(hf[f"{p}.post_attention_layernorm.weight"])
        block = GraniteMoeHybridMoE(config)
        block.router.weight.copy_(hf[f"{p}.block_sparse_moe.router.layer.weight"])
        block.experts.gate_up_proj.copy_(
            hf[f"{p}.block_sparse_moe.input_linear.weight"]
        )
        block.experts.down_proj.copy_(hf[f"{p}.block_sparse_moe.output_linear.weight"])
        shared = GraniteMoeHybridMLP(config)
        shared.input_linear.weight.copy_(hf[f"{p}.shared_mlp.input_linear.weight"])
        shared.output_linear.weight.copy_(hf[f"{p}.shared_mlp.output_linear.weight"])
        norm, block, shared = (m.to(dtype).eval() for m in (norm, block, shared))
        normed = norm(x.to(dtype))
        return block(normed.unsqueeze(0))[0] + shared(normed)

    tokens = 64 if phase == "prefill" else 4
    x = torch.randn(tokens, TINY_CONFIG["hidden_size"]).to(torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int32)
    meta = {
        "layers.0.mamba": {
            "max_query_len": tokens if phase == "prefill" else 1,
            "decode_token_threshold": 1,
        }
    }
    got = moe(x, positions, meta)
    _assert_three_way(
        got, reference(torch.float32, x), reference(torch.bfloat16, x), phase
    )


# =============================================================================
# 6. Attention K/V write with pad slots
# =============================================================================


@torch.no_grad()
def test_attention_prefill_pad_slots(monkeypatch):
    """Pad slots (-1) go to the null block. The real slots get the new K/V."""
    model_mod = src_module("model")
    patch_tp_group(monkeypatch, model_mod, 1)
    attn = model_mod.GraniteMoeHybridAttention(_src_config(), 1)
    hf = tiny_state_dict(TINY_CONFIG)
    p = "model.layers.1.self_attn"
    _load_module(
        attn,
        hf,
        {
            "qkv_proj_weight": [f"{p}.{n}_proj.weight" for n in "qkv"],
            "o_proj_weight": f"{p}.o_proj.weight",
        },
    )
    num_blocks, block_size, nkh, hd = 4, 8, 4, 64
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, hd, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros_like(attn.k_cache)
    attn.k_cache[-1] = 7.0
    attn.v_cache[-1] = 7.0

    real, bucket = 5, 8
    x = torch.randn(bucket, TINY_CONFIG["hidden_size"]).to(torch.bfloat16)
    slots = torch.tensor([8, 9, 10, 11, 12] + [-1] * (bucket - real))
    meta = {
        attn.layer_name: {
            "slot_mapping": slots,
            "block_size": block_size,
            "max_query_len": bucket,
            "decode_token_threshold": 1,
        }
    }
    out = attn.forward_prefill(x, meta)
    assert out.shape == x.shape

    k = (x @ attn.qkv_proj_weight)[:, attn.q_size : attn.q_size + attn.kv_size]
    k = k.view(bucket, nkh, hd)
    for i in range(real):
        torch.testing.assert_close(attn.k_cache[1, :, i], k[i])
    assert (attn.k_cache[-1] == 7.0).all() and (attn.v_cache[-1] == 7.0).all()
    assert (attn.k_cache[2:3] == 0).all()


# =============================================================================
# 7. Decode context check
# =============================================================================


@pytest.mark.parametrize(
    "s_prior, block_size, lnc, ok",
    [
        (2048, 1024, 2, True),
        (2400, 800, 2, False),
        (2688, 896, 2, False),
        (2688, 896, 1, True),
        (256, 64, 2, True),
    ],
    ids=["1024x2-lnc2", "800x3-lnc2", "896x3-lnc2", "896x3-lnc1", "64x4-lnc2"],
)
def test_decode_context_check(s_prior: int, block_size: int, lnc: int, ok: bool):
    """The decode context must be a multiple of 128 tokens per logical core."""
    check = src_module("model").check_decode_context
    if ok:
        check(s_prior, block_size, lnc=lnc)
    else:
        with pytest.raises(ValueError, match="Set --block-size to a multiple of"):
            check(s_prior, block_size, lnc=lnc)
