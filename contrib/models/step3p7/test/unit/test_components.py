# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash components against the transformers modules (CPU only).

* The zero-centered RMSNorm, the RoPE frequencies of both layer types (the
  llama3 scaling of the full layers) and the permuted partial RoPE layout
  match transformers.
* The selection-bias router selects the same experts with the same weights
  as ``Step3p7TopKRouter`` times the routed scaling factor.
* The kernel form of the SwiGLU clamp equals the clamp of transformers.
* The dense MLP and the MoE block (routed and shared experts, with clamps)
  match transformers at one rank, and the shards of the TP 64 layout
  (tp_sub 4, ep_degree 16) add up to the same output as one rank.
* The KV write sends a padding slot (-1) to the null block.

CPU mode runs the torch paths; the NKI kernels are not run here.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step3p7/test/unit/test_components.py -v
"""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step3p7_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
Step3p7Config = _local_src.load("config").Step3p7Config
layers = _local_src.load("layers")
moe_mod = _local_src.load("moe")
router_mod = _local_src.load("router")
attention = _local_src.load("attention")


def _hf_text_config(cfg_dict: dict):
    from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig

    text = {k: v for k, v in cfg_dict["text_config"].items() if k != "model_type"}
    return Step3p7TextConfig(**text)


def _tiny_cfg(**text_overrides) -> tuple[dict, Step3p7Config]:
    cfg_dict = tiny.tiny_config()
    cfg_dict["text_config"].update(text_overrides)
    return cfg_dict, Step3p7Config.from_configs(copy.deepcopy(cfg_dict))


def _load(param: torch.nn.Parameter, tensors: list[torch.Tensor]) -> None:
    with torch.no_grad():
        param.data = param.weight_loader.load(tensors, 0).to(param.dtype)


def test_rmsnorm_matches_hf():
    from transformers.models.step3p7.modeling_step3p7 import Step3p7RMSNorm

    torch.manual_seed(0)
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    w = torch.randn(64) * 0.1
    ours = layers.Step3p7RMSNorm(64, 1e-5)
    _load(ours.weight, [w.to(torch.bfloat16)])
    ref = Step3p7RMSNorm(64, 1e-5)
    ref.weight.data = w.to(torch.bfloat16).float()
    torch.testing.assert_close(ours(x), ref(x), rtol=0, atol=0)


def test_rope_frequencies_match_hf():
    """Both layer types, with the llama3 scaling on the full layers."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7RotaryEmbedding

    cfg_dict = tiny.published_config()
    cfg = Step3p7Config.from_configs(cfg_dict)
    hf = Step3p7RotaryEmbedding(_hf_text_config(cfg_dict))
    for layer_type in ("full_attention", "sliding_attention"):
        ours = layers.compute_inv_freq(cfg, layer_type)
        theirs = getattr(hf, f"{layer_type}_inv_freq")
        torch.testing.assert_close(ours, theirs.float(), rtol=1e-6, atol=0)
    positions = torch.tensor([0, 1, 7, 1000, 200000])
    cos, sin = layers.rope_cos_sin(cfg, "full_attention", positions, torch.float32)
    hf_cos, hf_sin = hf(cos, positions.unsqueeze(0), "full_attention")
    torch.testing.assert_close(cos, hf_cos[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, hf_sin[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rotary_dim", [64, 128])
def test_permuted_partial_rope_keeps_scores(rotary_dim):
    """The permuted layout with the kernel tables gives the HF scores."""
    from transformers.models.step3p7.modeling_step3p7 import apply_rotary_pos_emb

    torch.manual_seed(1)
    head_dim, t = 128, 6
    q = torch.randn(1, 2, t, head_dim)
    k = torch.randn(1, 2, t, head_dim)
    positions = torch.arange(t) * 37.0
    inv = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
    freqs = positions.unsqueeze(-1) * inv
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    q_hf, k_hf = apply_rotary_pos_emb(q, k, cos.unsqueeze(0), sin.unsqueeze(0))
    want = q_hf @ k_hf.transpose(-1, -2)

    order = layers.rope_head_permutation(head_dim, rotary_dim)
    cos_k, sin_k = layers.kernel_rope_tables(cos, sin, head_dim)
    q_p = q[..., order][0].transpose(0, 1)  # [T, N, D]
    k_p = k[..., order][0].transpose(0, 1)
    q_r = layers.apply_partial_rope(q_p, cos_k, sin_k).transpose(0, 1)
    k_r = layers.apply_partial_rope(k_p, cos_k, sin_k).transpose(0, 1)
    got = q_r @ k_r.transpose(-1, -2)
    torch.testing.assert_close(got.unsqueeze(0), want, rtol=1e-5, atol=1e-4)


def test_router_matches_hf():
    """Top-k selection by score + bias, weights from the score, times 3.0."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7TopKRouter

    cfg_dict = tiny.published_config()
    hf_cfg = _hf_text_config(cfg_dict)
    torch.manual_seed(2)
    hidden = 256
    hf_cfg.hidden_size = hidden
    gate = Step3p7TopKRouter(hf_cfg).float()
    gate.weight.data = torch.randn(288, hidden) * 0.05
    gate.e_score_correction_bias.data = torch.randn(288) * 0.05
    x = torch.randn(9, hidden, dtype=torch.bfloat16)
    _, hf_w, hf_idx = gate(x)
    dense, idx = router_mod.selection_bias_router(
        x,
        gate.weight.data,
        gate.e_score_correction_bias.data,
        top_k=8,
        scaling_factor=3.0,
    )
    assert dense.shape == (9, 288)
    for row in range(9):
        assert set(idx[row].tolist()) == set(hf_idx[row].tolist())
        want = torch.zeros(288)
        want[hf_idx[row]] = hf_w[row] * 3.0
        torch.testing.assert_close(dense[row].float(), want, rtol=1e-5, atol=1e-6)


def test_router_kernel_groups():
    assert router_mod._kernel_groups(288, 1, 1) == (8, 8)
    assert router_mod._kernel_groups(256, 8, 4) == (8, 4)
    assert router_mod._kernel_groups(256, 4, 2) is None


@pytest.mark.parametrize("limit", [7.0, 16.0])
def test_kernel_clamp_equals_hf_clamp(limit):
    """silu(min(g, silu_inverse(L))) equals min(silu(g), L)."""
    g = torch.linspace(-30, 30, 2001, dtype=torch.float64)
    clamps = layers.kernel_clamps(limit)
    ours = F.silu(g.clamp(max=clamps["gate_clamp_upper_limit"]))
    theirs = F.silu(g).clamp(max=limit)
    torch.testing.assert_close(ours, theirs, rtol=0, atol=1e-9)
    assert clamps["up_clamp_upper_limit"] == limit
    assert clamps["up_clamp_lower_limit"] == -limit
    assert layers.kernel_clamps(0.0)["gate_clamp_upper_limit"] is None


def _mlp_tensors(gen, inter, hidden):
    return [
        (torch.randn(inter, hidden, generator=gen) * 0.05).to(torch.bfloat16),
        (torch.randn(inter, hidden, generator=gen) * 0.05).to(torch.bfloat16),
        (torch.randn(hidden, inter, generator=gen) * 0.05).to(torch.bfloat16),
    ]


def _load_mlp(mlp, tensors):
    _load(mlp.gate_proj_weight, [tensors[0]])
    _load(mlp.up_proj_weight, [tensors[1]])
    _load(mlp.down_proj_weight, [tensors[2]])


def _layout(world, rank, tp_sub):
    return layers.ParallelLayout(
        world=world, rank=rank, tp_sub=tp_sub, ep_degree=world // tp_sub
    )


@pytest.mark.parametrize("layer", [0, 4])
def test_dense_mlp_matches_hf(layer):
    """The dense MLP (layer 0) and the clamped shape (limit 16, layer 4)."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7MLP as HFMLP

    cfg_dict, cfg = _tiny_cfg()
    hf_cfg = _hf_text_config(cfg_dict)
    gen = torch.Generator().manual_seed(3)
    tensors = _mlp_tensors(gen, cfg.intermediate_size, cfg.hidden_size)
    limit = cfg.swiglu_limits_shared[layer]
    assert bool(limit) == (layer == 4)
    ours = layers.Step3p7MLP(
        cfg, _layout(1, 0, 1), cfg.intermediate_size, limit, fp32_partial=True
    )
    _load_mlp(ours, tensors)
    ref = HFMLP(hf_cfg, layer).to(torch.bfloat16)
    ref.gate_proj.weight.data, ref.up_proj.weight.data = tensors[0], tensors[1]
    ref.down_proj.weight.data = tensors[2]
    x = torch.randn(7, cfg.hidden_size, generator=gen).to(torch.bfloat16) * 4
    got = ours(x)
    assert got.dtype == torch.float32
    want = ref(x).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def _moe_tensors(cfg, gen):
    e, i, h = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
    return {
        "router_weight": (torch.randn(e, h, generator=gen) * 0.1).to(torch.bfloat16),
        "router_bias": torch.randn(e, generator=gen) * 0.05,
        "gate": (torch.randn(e, i, h, generator=gen) * 0.05).to(torch.bfloat16),
        "up": (torch.randn(e, i, h, generator=gen) * 0.05).to(torch.bfloat16),
        "down": (torch.randn(e, h, i, generator=gen) * 0.05).to(torch.bfloat16),
        "shared": _mlp_tensors(gen, cfg.share_expert_dim, h),
    }


def _build_moe(cfg, layout, layer, t):
    m = moe_mod.Step3p7MoE(cfg, layout, layer)
    _load(m.router_weight, [t["router_weight"]])
    _load(m.router_bias, [t["router_bias"]])
    _load(m.gate_up_weight, [t["gate"], t["up"]])
    _load(m.down_weight, [t["down"]])
    _load_mlp(m.shared_experts, t["shared"])
    return m


@pytest.mark.parametrize("layer", [2, 4])
def test_moe_block_matches_hf(layer):
    """Routed and shared experts at one rank (layer 4 has both clamps).

    Both sides compute in fp32 from the bf16 checkpoint values, so the
    comparison checks the routing and the expert math, not bf16 rounding.
    """
    from transformers.models.step3p7.modeling_step3p7 import Step3p7SparseMoeBlock

    cfg_dict, cfg = _tiny_cfg()
    cfg.torch_dtype = torch.float32
    hf_cfg = _hf_text_config(cfg_dict)
    gen = torch.Generator().manual_seed(4)
    t = _moe_tensors(cfg, gen)
    ours = _build_moe(cfg, _layout(1, 0, 1), layer, t)
    ref = Step3p7SparseMoeBlock(hf_cfg, layer).float()
    ref.gate.weight.data = t["router_weight"].float()
    ref.gate.e_score_correction_bias.data = t["router_bias"]
    ref.experts.gate_up_proj.data = torch.cat([t["gate"], t["up"]], dim=1).float()
    ref.experts.down_proj.data = t["down"].float()
    sh = ref.shared_experts
    sh.gate_proj.weight.data = t["shared"][0].float()
    sh.up_proj.weight.data = t["shared"][1].float()
    sh.down_proj.weight.data = t["shared"][2].float()
    x = torch.randn(11, cfg.hidden_size, generator=gen) * 10
    if layer == 4:
        # The clamps of layer 4 (7 and 16) are active for this input.
        assert (x @ t["shared"][0].float().T).max() > cfg.swiglu_limits_shared[4]
        assert (x @ t["gate"][0].float().T).max() > cfg.swiglu_limits[4]
    got = ours(x)
    want = ref(x.unsqueeze(0))[0]
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_moe_shards_add_up_to_one_rank():
    """The TP 64 shards (tp_sub 4, ep_degree 16) sum to the one-rank output."""
    _, cfg = _tiny_cfg(moe_num_experts=32, moe_intermediate_size=64)
    cfg.torch_dtype = torch.float32
    gen = torch.Generator().manual_seed(5)
    t = _moe_tensors(cfg, gen)
    layer = 4
    x = torch.randn(5, cfg.hidden_size, generator=gen) * 4
    whole = _build_moe(cfg, _layout(1, 0, 1), layer, t)
    want = whole(x)
    total = torch.zeros_like(want)
    world = 64
    for rank in range(world):
        part = _build_moe(cfg, _layout(world, rank, 4), layer, t)
        assert part.num_local == 2 and part.inter_local == 16
        # The shared expert is replicated over the 16 EP rows; the all-reduce
        # adds it 16 times, so each copy carries 1/16 of its down projection.
        total += part(x)
    torch.testing.assert_close(total, want, rtol=1e-4, atol=1e-4)


def test_kv_write_sends_padding_slots_to_the_null_block():
    """A -1 slot writes to block 0, and real slots land at their position."""
    nb, nkv, bs, d = 4, 2, 8, 4
    attn = SimpleNamespace(
        k_cache=torch.full((nb, nkv, bs, d), 7.0),
        v_cache=torch.full((nb, nkv, bs, d), 7.0),
        num_kv_heads=nkv,
        head_dim=d,
    )
    k = torch.arange(3 * nkv * d, dtype=torch.float32).reshape(3, nkv, d)
    v = -k
    slots = torch.tensor([9, -1, 31])
    attention.Step3p7Attention._write_cache(attn, k, v, slots, bs)
    torch.testing.assert_close(attn.k_cache[1, :, 1], k[0])
    torch.testing.assert_close(attn.v_cache[3, :, 7], v[2])
    # The last block keeps its values: the -1 slot did not wrap around to it.
    assert torch.all(attn.k_cache[3, :, :7] == 7.0)
    torch.testing.assert_close(attn.k_cache[0, :, 0], k[1])


def test_fill_unused_blocks():
    table = torch.tensor([[5, 7, -1], [-1, -1, -1]])
    assert attention._fill_unused_blocks(table).tolist() == [[5, 7, 5], [0, 0, 0]]
