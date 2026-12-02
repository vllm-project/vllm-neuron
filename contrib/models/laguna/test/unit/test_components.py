# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Laguna component tests against transformers (CPU, one rank).

1. ``test_rmsnorm_matches_hf``: the RMSNorm of ``src/`` against the
   transformers ``LagunaRMSNorm`` in FP32 and BF16, exactly.
2. ``test_rotary_matches_hf``: the YaRN RoPE of the pinned config and a
   default RoPE against the transformers ``LagunaRotaryEmbedding``.
3. ``test_router_matches_hf``: the router of ``src/`` against the
   transformers ``LagunaTopKRouter``: the same experts and the same weights,
   with and without logit softcapping.
4. ``test_attention_gate_matches_hf``: the per-element and the per-head
   softplus gate before ``o_proj``, against the transformers formula.
5. ``test_prefill_kv_write_sends_padding_to_null_block``: the prefill KV write
   puts the tokens of slot -1 into the null block and the real tokens into
   their slots.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/laguna/test/unit/test_components.py -v
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_laguna_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_test_utils()


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@contextlib.contextmanager
def _one_rank():
    """Build the modules of src/ for a single rank, without processes."""
    tp_group = MagicMock()
    tp_group.world_size = 1
    tp_group.rank_in_group = 0
    with patch(f"{_local_src.SRC_PACKAGE}.model.get_tp_group", return_value=tp_group):
        yield


def _laguna_config(**overrides):
    config_cls = _local_src.load("config").LagunaConfig
    return config_cls.from_configs(_utils.tiny_config_dict(**overrides))


# =============================================================================
# 1. RMSNorm
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    from transformers.models.laguna.modeling_laguna import LagunaRMSNorm as HFNorm

    model_mod = _local_src.load("model")
    hidden = 256
    weight = 1.0 + 0.1 * torch.randn(hidden)
    ours = model_mod.LagunaRMSNorm(hidden, 1e-6, dtype)
    ref = HFNorm(hidden, eps=1e-6).to(dtype)
    with torch.no_grad():
        ours.weight.copy_(weight.to(dtype))
        ref.weight.copy_(weight.to(dtype))
    x = (3.0 * torch.randn(5, hidden)).to(dtype)
    got, want = ours(x), ref(x)
    assert got.dtype == want.dtype == dtype
    assert torch.equal(got, want)


# =============================================================================
# 2. RoPE
# =============================================================================


@pytest.mark.parametrize("rope_type", ["yarn", "default"])
def test_rotary_matches_hf(rope_type):
    """cos/sin of src/ against the transformers rotary embedding of the same config."""
    from transformers.models.laguna.modeling_laguna import (
        LagunaRotaryEmbedding as HFRotary,
    )

    model_mod = _local_src.load("model")
    config_dict = dict(_utils.PINNED_CONFIG)
    if rope_type == "default":
        config_dict["rope_parameters"] = {
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0}
        }
    ours = model_mod.LagunaRotaryEmbedding(
        _local_src.load("config").LagunaConfig.from_configs(config_dict)
    )
    ref = HFRotary(_utils.native_config(config_dict))

    positions = torch.tensor([0, 1, 7, 100, 1500, 2047], dtype=torch.long)
    for dtype in (torch.float32, torch.bfloat16):
        cos, sin = ours(positions, torch.device("cpu"), dtype)
        x = torch.zeros(1, 1, dtype=dtype)
        ref_cos, ref_sin = ref(x, positions[None], "full_attention")
        assert cos.dtype == ref_cos.dtype == dtype
        torch.testing.assert_close(cos, ref_cos[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sin, ref_sin[0], rtol=1e-5, atol=1e-5)
    if rope_type == "yarn":
        # The YaRN attention factor of the checkpoint scales cos and sin.
        assert ours.attention_scaling == pytest.approx(1.4158883083359672)
        assert cos[0, 0].float().item() == pytest.approx(1.4158883083359672, rel=1e-2)


# =============================================================================
# 3. Router
# =============================================================================


@pytest.mark.parametrize("softcap", [0.0, 5.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_matches_hf(dtype, softcap):
    """The same experts and weights as the transformers ``LagunaTopKRouter``."""
    from transformers.models.laguna.modeling_laguna import LagunaTopKRouter

    model_mod = _local_src.load("model")
    hf_config = _utils.native_config(
        _utils.tiny_config_dict(
            num_experts=64, num_experts_per_tok=8, moe_router_logit_softcapping=softcap
        )
    )
    router = LagunaTopKRouter(hf_config)
    with torch.no_grad():
        router.weight.copy_(0.2 * torch.randn_like(router.weight))
        router.e_score_correction_bias.copy_(0.5 * torch.randn(64))
    router = router.to(dtype)
    x = torch.randn(9, hf_config.hidden_size).to(dtype)

    _, want_weights, want_idx = router(x)
    dense, idx = model_mod.route_tokens(
        x, router.weight, router.e_score_correction_bias, 8, softcap
    )
    assert torch.equal(idx.sort(dim=-1).values, want_idx.sort(dim=-1).values)
    got_weights = dense.gather(-1, want_idx)
    torch.testing.assert_close(got_weights, want_weights.float(), rtol=0, atol=0)
    # Each token has exactly 8 nonzero weights that sum to about 1.
    assert ((dense != 0).sum(dim=-1) == 8).all()
    torch.testing.assert_close(
        dense.sum(dim=-1),
        torch.ones(9),
        rtol=0,
        atol=2e-2 if dtype != torch.float32 else 1e-6,
    )
    # The bias changes the selection only: without it another set is chosen.
    plain, _ = model_mod.route_tokens(
        x, router.weight, torch.zeros_like(router.e_score_correction_bias), 8, softcap
    )
    assert not torch.equal(plain != 0, dense != 0)


# =============================================================================
# 4. Attention output gate
# =============================================================================


@pytest.mark.parametrize("gating", ["per-element", "per-head"])
def test_attention_gate_matches_hf(gating):
    """``o_proj(attn * softplus(g_proj(x)))`` with the transformers casts."""
    model_mod = _local_src.load("model")
    config = _laguna_config(gating=gating, num_attention_heads=2, num_key_value_heads=1)
    with _one_rank():
        attn = model_mod.LagunaAttention(config, layer_idx=0)
    heads, head_dim, hidden = 2, config.head_dim, config.hidden_size
    gate_out = heads if gating == "per-head" else heads * head_dim
    assert tuple(attn.g_proj_weight.shape) == (hidden, gate_out)

    g_weight = (0.05 * torch.randn(gate_out, hidden)).to(torch.bfloat16)  # HF layout
    o_weight = (0.05 * torch.randn(hidden, heads * head_dim)).to(torch.bfloat16)
    with torch.no_grad():
        attn.g_proj_weight.copy_(g_weight.T)
        attn.o_proj_weight.copy_(o_weight.T)
    x = torch.randn(5, hidden).to(torch.bfloat16)
    attn_flat = torch.randn(5, heads * head_dim).to(torch.bfloat16)

    got = attn._gate_and_project(attn_flat, x)

    # transformers: gate = softplus(g_proj(x).float()).to(dtype)
    gate = F.softplus(F.linear(x, g_weight).float()).to(torch.bfloat16)
    if gating == "per-head":
        gated = (attn_flat.view(5, heads, head_dim) * gate.unsqueeze(-1)).view(5, -1)
    else:
        gated = attn_flat * gate
    want = F.linear(gated, o_weight)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=1.6e-2, atol=1e-2)


# =============================================================================
# 5. Prefill KV write with padding slots
# =============================================================================


def test_prefill_kv_write_sends_padding_to_null_block():
    """Slot -1 goes to the null block. The real tokens land in their slots."""
    model_mod = _local_src.load("model")
    config = _laguna_config(num_attention_heads=2, num_key_value_heads=1)
    with _one_rank():
        attn = model_mod.LagunaAttention(config, layer_idx=0)
    block_size, num_blocks, head_dim = 4, 3, config.head_dim
    attn.k_cache = torch.zeros(
        num_blocks, 1, block_size, head_dim, dtype=torch.bfloat16
    )
    attn.v_cache = torch.zeros_like(attn.k_cache)

    # 3 real tokens in block 1 at positions 0-2, then 2 padding tokens.
    slots = torch.tensor([4, 5, 6, -1, -1])
    k = torch.arange(1, 6, dtype=torch.float32)[None, :, None].expand(1, 5, head_dim)
    v = -k
    attn._write_kv_cache(k.contiguous(), v.contiguous(), slots, block_size)

    for i, value in enumerate((1.0, 2.0, 3.0)):
        assert (attn.k_cache[1, 0, i] == value).all()
        assert (attn.v_cache[1, 0, i] == -value).all()
    # Block 2 is untouched, and block 1 position 3 is untouched.
    assert (attn.k_cache[2] == 0).all()
    assert (attn.k_cache[1, 0, 3] == 0).all()
    # The padding tokens went to the null block 0 only.
    assert set(attn.k_cache[0].unique().tolist()) <= {0.0, 4.0, 5.0}
