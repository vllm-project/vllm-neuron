# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of Step-3.5-Flash against the transformers modules (CPU).

Each test builds the transformers ``Step3p7`` module from the published
config with seeded random weights and compares the function of ``src/``:

* the zero-centered RMSNorm,
* the permuted full-head RoPE against the HF partial RoPE with llama3 scaling,
* the sigmoid router with the selection-only bias,
* the SwiGLU clamps, in the HF form and in the gate-before-silu form of the
  MoE kernels,
* the clamped shared expert.

The loader tests drive each custom weight loader with synthetic tensors at the
published head counts for ranks of the TP 64 / ep_degree 16 layout.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step_3_5_flash/test/unit/test_components.py -v
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step_3_5_flash_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
Step3p5Config = _local_src.load("config").Step3p5Config
layers = _local_src.load("layers")
weights = _local_src.load("weights")

SEED = 42
CLAMPED_LAYER = 44
# The layout of the integration test: TP 64, ep_degree 16 (tp_sub 4).
LAYOUT = layers.ParallelLayout(world=64, ep_degree=16)
CHECK_RANKS = (0, 5, 63)


class _Slice:
    """A checkpoint slice over a tensor: ``get_shape()`` and ``__getitem__``."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self.tensor.shape)

    def __getitem__(self, index):
        return self.tensor[index]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(SEED)


@pytest.fixture(scope="module")
def cfg():
    return Step3p5Config.from_configs(tiny.published_config())


@pytest.fixture(scope="module")
def hf_cfg():
    from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig

    return Step3p7TextConfig(**tiny.published_config())


# =============================================================================
# Norm, RoPE, router and clamps against transformers
# =============================================================================


def test_zero_centered_rmsnorm_matches_hf(cfg):
    from transformers.models.step3p7.modeling_step3p7 import Step3p7RMSNorm

    for dim in (cfg.hidden_size, cfg.head_dim):
        weight = (torch.randn(dim) * 0.1).to(torch.bfloat16)
        hf = Step3p7RMSNorm(dim, eps=cfg.rms_norm_eps)
        hf.weight.data = weight.float()
        ours = layers.Step3p5RMSNorm(dim, cfg.rms_norm_eps, torch.bfloat16)
        ours.weight.data = weight
        x = torch.randn(64, dim, dtype=torch.bfloat16) * 3
        torch.testing.assert_close(ours(x), hf(x), rtol=0, atol=0)


def test_rope_head_permutation():
    """Rotary dims [0:32] and [32:64] go to [0:32] and [64:96]."""
    perm = layers.rope_head_permutation(128, 64)
    want = torch.cat(
        [
            torch.arange(0, 32),
            torch.arange(64, 96),
            torch.arange(32, 64),
            torch.arange(96, 128),
        ]
    )
    assert torch.equal(perm, want)
    assert torch.equal(layers.rope_head_permutation(128, 128), torch.arange(128))
    with pytest.raises(ValueError):
        layers.rope_head_permutation(128, 63)


@pytest.mark.parametrize("layer", [0, 1])
def test_permuted_rope_matches_hf_partial_rope(cfg, hf_cfg, layer):
    """Full layers (partial RoPE, llama3) and sliding layers (full RoPE)."""
    from transformers.models.step3p7.modeling_step3p7 import (
        Step3p7RotaryEmbedding,
        apply_rotary_pos_emb,
    )

    hf_rope = Step3p7RotaryEmbedding(hf_cfg)
    layer_type = hf_cfg.layer_types[layer]
    ours = layers.Step3p5RotaryEmbedding(
        cfg.head_dim,
        cfg.rope_thetas[layer],
        cfg.partial_rotary_factors[layer],
        cfg.rope_scaling_for(layer),
    )
    hf_inv = getattr(hf_rope, f"{layer_type}_inv_freq")
    torch.testing.assert_close(
        torch.tensor(ours.inv_freq, dtype=torch.float32), hf_inv, rtol=1e-6, atol=0
    )
    torch.testing.assert_close(
        ours._inv_freq(torch.device("cpu")), hf_inv, rtol=1e-6, atol=0
    )

    positions = torch.arange(0, 8192, 7)
    q = torch.randn(1, 4, positions.numel(), cfg.head_dim)
    hf_cos, hf_sin = hf_rope(q, positions[None], layer_type)
    want, _ = apply_rotary_pos_emb(q, q, hf_cos, hf_sin)

    perm = layers.rope_head_permutation(cfg.head_dim, cfg.rotary_dim(layer))
    cos, sin = ours(positions, torch.float32)
    got = layers.apply_rope(q[0][..., perm], cos, sin)[..., torch.argsort(perm)]
    # The fp32 angle differs by the inv_freq rounding (< 1e-6 relative) times
    # the position (< 8192).
    torch.testing.assert_close(got, want[0], rtol=0, atol=1e-2)
    # The pass-through dims do not change at all.
    rot = cfg.rotary_dim(layer)
    assert torch.equal(got[..., rot:], q[0][..., rot:])


def test_router_matches_hf(cfg, hf_cfg):
    """The sigmoid router with the selection-only bias, top-8, scale 3.0."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7TopKRouter

    weight = torch.randn(cfg.num_experts, cfg.hidden_size) * 0.02
    bias = torch.randn(cfg.num_experts) * 0.01
    hf = Step3p7TopKRouter(hf_cfg)
    hf.weight.data = weight
    hf.e_score_correction_bias.copy_(bias)
    hidden = torch.randn(256, cfg.hidden_size)
    _, top_w, top_i = hf(hidden)
    want = torch.zeros(256, cfg.num_experts).scatter(
        1, top_i, top_w * cfg.moe_router_scaling_factor
    )
    got, idx = layers.step3p5_router(
        hidden,
        weight,
        bias,
        cfg.num_experts_per_tok,
        cfg.moe_router_scaling_factor,
        return_indices=True,
    )
    assert torch.equal(got > 0, want > 0), "The selected experts differ."
    assert torch.equal(idx.sort(dim=-1).values.long(), top_i.sort(dim=-1).values)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_swiglu_clamp_matches_hf_experts(cfg, hf_cfg):
    """The kernel clamp form (gate before silu) equals the HF clamp form."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7Experts

    limit = cfg.swiglu_limits[CLAMPED_LAYER]
    assert limit == 7.0
    assert layers.silu_inverse(limit) == pytest.approx(7.0064, abs=1e-4)
    g = torch.randn(512, 64) * 6
    u = torch.randn(512, 64) * 6
    assert (g > layers.silu_inverse(limit)).any() and (u.abs() > limit).any()
    with torch.device("meta"):
        hf = Step3p7Experts(hf_cfg, swiglu_limit=limit)
    want = hf._apply_gate(torch.cat([g, u], dim=-1))
    torch.testing.assert_close(layers.clamped_swiglu(g, u, limit), want)
    kernel_form = torch.nn.functional.silu(g.clamp(max=layers.silu_inverse(limit)))
    kernel_form = kernel_form * u.clamp(-limit, limit)
    torch.testing.assert_close(kernel_form, want, rtol=1e-5, atol=1e-4)
    # A limit of 0 means no clamp.
    torch.testing.assert_close(
        layers.clamped_swiglu(g, u, 0.0), torch.nn.functional.silu(g) * u
    )


def test_shared_expert_clamped_mlp_matches_hf(cfg, hf_cfg):
    """The clamped shared expert of layer 44 against Step3p7MLP.

    The bound (1e-5) is below the float32 rounding of the projections: each
    side differs from a float64 evaluation by up to 5.8e-4 at outputs up to
    1.2e3. So both sides must make the same float32 GEMM calls. The module
    takes its weights as transposed views of the ``nn.Linear`` weights: the
    [in, out] shape of ``src/`` in the memory layout of ``nn.Linear``. Then
    ``hidden @ weight`` and ``F.linear`` pass the same operands to the BLAS
    and give the same bits on any host. A transposed contiguous copy makes
    the BLAS take another kernel, which can add the products in another
    order. Whether it does depends on the CPU, the thread count and the BLAS
    code path: some hosts give the same bits for both layouts, others differ
    by up to 2e-3.
    """
    from transformers.models.step3p7.modeling_step3p7 import Step3p7MLP

    moe = _local_src.load("moe")
    limit = cfg.swiglu_limits_shared[CLAMPED_LAYER]
    assert limit == 16.0
    hf = Step3p7MLP(hf_cfg, CLAMPED_LAYER, is_shared_expert=True)
    for lin in (hf.gate_proj, hf.up_proj, hf.down_proj):
        lin.weight.data = torch.randn_like(lin.weight) * 0.05
    ours = moe.Step3p5MLP(
        cfg.hidden_size,
        cfg.share_expert_dim,
        limit,
        layers.ParallelLayout(world=1, ep_degree=1),
        torch.float32,
    )
    for name in ("gate_proj", "up_proj", "down_proj"):
        param = getattr(ours, f"{name}_weight")
        view = getattr(hf, name).weight.data.T
        assert view.shape == param.shape
        param.data = view
    x = torch.randn(64, cfg.hidden_size) * 8
    with torch.no_grad():
        want = hf(x)
        assert (hf.act_fn(hf.gate_proj(x)) > limit).any(), "No value reaches the clamp."
        torch.testing.assert_close(ours(x), want, rtol=1e-5, atol=1e-5)


# =============================================================================
# Weight loaders on synthetic tensors (TP 64, ep_degree 16)
# =============================================================================


def test_fused_qkv_and_norm_loaders_permute_partial_rope_heads(cfg):
    hidden = 16
    d = cfg.head_dim
    for layer in (0, 1):
        heads = cfg.num_heads(layer) // LAYOUT.tp_sub
        kv_heads = cfg.num_key_value_heads // LAYOUT.tp_sub
        rot = cfg.rotary_dim(layer)
        perm = layers.rope_head_permutation(d, rot) if rot < d else None
        q = torch.randn(cfg.num_heads(layer) * d, hidden)
        k = torch.randn(cfg.num_key_value_heads * d, hidden)
        v = torch.randn(cfg.num_key_value_heads * d, hidden)
        loader = weights.fused_qkv_loader(heads, kv_heads, d, LAYOUT.tp_sub, perm)
        for rank in CHECK_RANKS:
            s = LAYOUT.sub_rank(rank)
            idx = torch.arange(d) if perm is None else perm
            q_rows = q.view(-1, d, hidden)[s * heads : (s + 1) * heads][:, idx]
            k_rows = k.view(-1, d, hidden)[s * kv_heads : (s + 1) * kv_heads][:, idx]
            v_rows = v[s * kv_heads * d : (s + 1) * kv_heads * d]
            want = torch.cat(
                [q_rows.reshape(-1, hidden), k_rows.reshape(-1, hidden), v_rows]
            ).T
            assert torch.equal(loader.load([q, k, v], rank), want), (layer, rank)
        norm = torch.randn(d)
        got = weights.head_norm_loader(perm).load([norm], 0)
        assert torch.equal(got, norm if perm is None else norm[perm])


def test_sharded_and_scaled_loaders(cfg):
    hidden = 16
    heads = cfg.num_heads(1) // LAYOUT.tp_sub
    q_size = heads * cfg.head_dim
    o = torch.randn(hidden, cfg.num_heads(1) * cfg.head_dim).to(torch.bfloat16)
    g = torch.randn(cfg.num_heads(1), hidden)
    for rank in CHECK_RANKS:
        s = LAYOUT.sub_rank(rank)
        got_o = weights.scaled_row_loader(q_size, LAYOUT).load([o], rank)
        want_o = o[:, s * q_size : (s + 1) * q_size].T
        # 1 / 16 is a power of 2, so the scale is exact in bf16.
        assert torch.equal(got_o.float() * LAYOUT.ep_degree, want_o.float())
        got_g = weights.sub_sharded_rows_loader(heads, LAYOUT.tp_sub).load([g], rank)
        assert torch.equal(got_g, g[s * heads : (s + 1) * heads].T)
    vocab = torch.randn(LAYOUT.world * 3, hidden)
    for rank in CHECK_RANKS:
        got = weights.vocab_loader(3, LAYOUT.world).load([vocab], rank)
        assert torch.equal(got, vocab[rank * 3 : (rank + 1) * 3])


def test_expert_loaders_shard_experts_and_intermediate(cfg):
    hidden = 8
    shard = cfg.moe_intermediate_size // LAYOUT.tp_sub
    per_row = cfg.num_experts // LAYOUT.ep_degree
    gate = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, hidden)
    up = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, hidden)
    down = torch.randn(cfg.num_experts, hidden, cfg.moe_intermediate_size)
    for rank in CHECK_RANKS:
        e0 = LAYOUT.ep_rank(rank) * per_row
        s = LAYOUT.sub_rank(rank)
        experts = slice(e0, e0 + per_row)
        cols = slice(s * shard, (s + 1) * shard)
        gu = weights.expert_gate_up_loader(cfg.num_experts, shard, LAYOUT, rank)
        got = gu.load([_Slice(gate), _Slice(up)], rank)
        want = torch.cat(
            [gate[experts, cols].transpose(1, 2), up[experts, cols].transpose(1, 2)],
            dim=2,
        )
        assert got.shape == (per_row, hidden, 2 * shard)
        assert torch.equal(got, want), rank
        dl = weights.expert_down_loader(cfg.num_experts, shard, LAYOUT, rank)
        got_d = dl.load([_Slice(down)], rank)
        assert torch.equal(got_d, down[experts, :, cols].transpose(1, 2)), rank


def test_checkpoint_mappings_cover_the_decoder():
    """The mappings name every decoder key of the tiny checkpoint, no MTP key."""
    raw = tiny.tiny_config()
    cfg = Step3p5Config.from_configs(raw)
    mappings = weights.build_mappings(cfg.num_hidden_layers, cfg.moe_layers)
    mapped = set()
    for value in mappings.values():
        mapped.update([value] if isinstance(value, str) else value)
    keys = set(tiny.tiny_state_dict(raw))
    assert mapped <= keys
    decoder = {
        k
        for k in keys
        if k.startswith("model.layers.")
        and int(k.split(".")[2]) < cfg.num_hidden_layers
    }
    assert decoder == mapped
    top_level = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    assert keys - decoder - top_level == {
        k for k in keys if k.startswith(f"model.layers.{cfg.num_hidden_layers}.")
    }
