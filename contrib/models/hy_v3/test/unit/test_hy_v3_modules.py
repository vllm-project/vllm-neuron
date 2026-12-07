# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HY-V3 module tests under TP, EP and data-parallel EP (CPU mode).

Each test builds one module of ``src/model.py`` in the ranks of the plugin's
``MPExecutor``, loads synthetic checkpoint tensors through the module's weight
loaders, and compares the output against the independent reference of
``test/hy_v3_test_utils.py`` (the HF formulas) with the plugin's three-way
check (``assert_close_three_way``): the FP32 reference, the BF16 reference and
the module output.

* ``HYV3MoE`` (router, routed experts and shared expert): TP 2 without EP, TP 2
  with EP 2, and TP 2 with 2 data-parallel replicas and EP 4 or EP 2.
* The data-parallel MoE path: it uses only ``wide_ep_group`` collectives, and
  padding tokens of one replica do not change the real tokens.
* ``HYV3MLP`` (the dense layer 0 MLP) at TP 1, 2 and 4.
* ``HYV3Attention`` prefill at TP 1, 2 and 4.

CPU mode runs the PyTorch paths of the kernels, so these tests check the
module code, the collectives and the weight layout, not the NKI kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/hy_v3/test/unit/test_hy_v3_modules.py -v
"""

import importlib.util
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_by_path(name: str, filename: str):
    """Load one file of ``test/`` by its location, under a unique module name."""
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / filename
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_by_path("contrib_hy_v3_local_src", "_local_src.py")
_utils = _load_by_path("contrib_hy_v3_test_utils", "hy_v3_test_utils.py")

TINY_HF_CONFIG = _utils.TINY_HF_CONFIG
FakeSafeSlice = _utils.FakeSafeSlice

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="The HY-V3 module tests run in CPU mode (VLLM_NEURON_CPU_MODE=1).",
)


@pytest.fixture(autouse=True)
def set_constant_seed():
    torch.manual_seed(0)


def _tiny_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    """Return synthetic HY-V3 checkpoint tensors for layers 0 (dense) and 1 (MoE)."""
    torch.manual_seed(seed)
    c = TINY_HF_CONFIG
    H, I, Im, E = (  # noqa: E741
        c["hidden_size"],
        c["intermediate_size"],
        c["moe_intermediate_size"],
        c["num_experts"],
    )

    def w(*shape):
        return (torch.randn(*shape) * 0.05).to(torch.bfloat16)

    tensors = {
        "model.layers.0.mlp.gate_proj.weight": w(I, H),
        "model.layers.0.mlp.up_proj.weight": w(I, H),
        "model.layers.0.mlp.down_proj.weight": w(H, I),
        "model.layers.1.mlp.router.gate.weight": w(E, H),
        "model.layers.1.mlp.expert_bias": torch.randn(E) * 0.05,
        "model.layers.1.mlp.shared_mlp.gate_proj.weight": w(Im, H),
        "model.layers.1.mlp.shared_mlp.up_proj.weight": w(Im, H),
        "model.layers.1.mlp.shared_mlp.down_proj.weight": w(H, Im),
    }
    for e in range(E):
        tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = w(Im, H)
        tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = w(Im, H)
        tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = w(H, Im)
    return tensors


def _ref_moe_weights(tensors: dict, layer_idx: int, num_experts: int, dtype) -> dict:
    keys = _utils.moe_checkpoint_keys(layer_idx, num_experts)
    out = {}
    for name, names in keys.items():
        stacked = torch.stack([tensors[k] for k in names])
        out[name] = stacked if name in ("gate", "up", "down") else stacked[0]
    for name in out:
        out[name] = out[name].float() if name == "expert_bias" else out[name].to(dtype)
    return out


# =============================================================================
# MoE block
# =============================================================================


class _MoEWrapper(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.moe = moe

    def forward(self, hidden_states, positions, is_decode):
        return self.moe(hidden_states, positions, is_decode)


def _tiny_moe_model_load(tensors, ep_enabled, dp_size):
    """Top-level picklable model load for the synthetic MoE test."""
    model = _local_src.load("model")
    HYV3Config = _local_src.load("config").HYV3Config

    rank = dist.get_rank()
    tp_size = dist.get_world_size() // dp_size

    config = HYV3Config.from_configs(TINY_HF_CONFIG)
    with _utils.mock_vllm_config(ep_enabled=ep_enabled, dp_size=dp_size):
        moe = model.HYV3MoE(config, layer_idx=1)
    slice_map = {k: FakeSafeSlice(v) for k, v in tensors.items()}
    state = _utils.load_weights_from_slices(
        moe,
        slice_map,
        _utils.moe_module_mappings(1, config.num_experts),
        rank=rank % tp_size,
        device="cpu",
    )
    moe.load_state_dict(
        _utils.cast_like_load_weights(state, config.torch_dtype),
        strict=True,
        assign=True,
    )
    return _MoEWrapper(moe)


@pytest.mark.parametrize(
    "world_size,dp_size,ep_degree",
    [
        pytest.param(2, 1, 1, id="tp2"),
        pytest.param(2, 1, 2, id="tp2-ep2"),
        pytest.param(4, 2, 4, id="tp2-dp2-ep4"),
        pytest.param(4, 2, 2, id="tp2-dp2-ep2-eptp2"),
    ],
)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_tiny_moe_vs_reference(world_size, dp_size, ep_degree, phase, request):
    """HYV3MoE (router, routed experts, shared expert) against the reference."""
    tp_size = world_size // dp_size
    is_decode = phase == "decode"
    num_tokens = 4 if is_decode else 64
    tensors = _tiny_weights()

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            _tiny_moe_model_load,
            tensors=tensors,
            ep_enabled=ep_degree > 1,
            dp_size=dp_size,
        ),
        device="cpu",
        ep_degree=ep_degree,
        dp_size=dp_size,
    )

    E = TINY_HF_CONFIG["num_experts"]
    w32 = _ref_moe_weights(tensors, 1, E, torch.float32)
    w16 = _ref_moe_weights(tensors, 1, E, torch.bfloat16)
    H = TINY_HF_CONFIG["hidden_size"]

    inputs = [
        _utils.sample_input(100 + d, [num_tokens, H]).to(torch.bfloat16)
        for d in range(dp_size)
    ]
    positions = torch.arange(num_tokens, dtype=torch.int32)
    rank_inputs = []
    for rank in range(world_size):
        x = inputs[rank // tp_size]
        if not is_decode:
            x = x.chunk(tp_size, dim=0)[rank % tp_size]
        rank_inputs.append((x, positions, is_decode))
    executor.dispatch_per_rank(rank_inputs)
    outputs = executor.collect(timeout=600)

    all_fp32, all_bf16, all_actual = [], [], []
    for d in range(dp_size):
        replica = outputs[d * tp_size : (d + 1) * tp_size]
        actual = replica[0] if is_decode else torch.cat(replica, dim=0)
        all_actual.append(actual.detach().float())
        all_fp32.append(_utils.ref_moe(inputs[d].float(), w32, TINY_HF_CONFIG))
        all_bf16.append(_utils.ref_moe(inputs[d], w16, TINY_HF_CONFIG).float())

    assert_close_three_way(
        all_fp32,
        all_bf16,
        all_actual,
        name=request.node.name,
    )


_GROUP_COLLECTIVES = (
    "all_gather",
    "all_gatherv",
    "all_reduce",
    "reduce_scatter",
    "reduce_scatterv",
    "broadcast",
    "all_to_all",
)


class _CollectiveCountingMoEWrapper(nn.Module):
    """Count the collectives of the DP group and the wide EP group of HYV3MoE.

    The forward returns the MoE output and an int64 tensor with 2 values: the
    number of DP-group collectives and the number of wide EP collectives.
    """

    def __init__(self, moe):
        super().__init__()
        self.moe = moe

    def forward(self, hidden_states, positions, is_decode):
        experts = self.moe.experts
        counts = {"dp": 0, "wide": 0}
        patched = []

        def counting(key, original):
            def wrapper(*args, **kwargs):
                counts[key] += 1
                return original(*args, **kwargs)

            return wrapper

        for key, group in (("dp", experts.dp_group), ("wide", experts.wide_ep_group)):
            for name in _GROUP_COLLECTIVES:
                if hasattr(group, name):
                    setattr(group, name, counting(key, getattr(group, name)))
                    patched.append((group, name))
        try:
            out = self.moe(hidden_states, positions, is_decode)
        finally:
            for group, name in patched:
                delattr(group, name)
        return out, torch.tensor([counts["dp"], counts["wide"]], dtype=torch.int64)


def _tiny_moe_counting_model_load(tensors, ep_enabled, dp_size):
    """Top-level picklable model load that counts the data-parallel collectives."""
    wrapper = _tiny_moe_model_load(tensors, ep_enabled, dp_size)
    return _CollectiveCountingMoEWrapper(wrapper.moe)


@pytest.mark.parametrize(
    "world_size,dp_size,ep_degree",
    [
        pytest.param(4, 2, 4, id="tp2-dp2-ep4"),
        pytest.param(4, 2, 2, id="tp2-dp2-ep2-eptp2"),
    ],
)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_tiny_moe_cross_dp_uses_no_dp_collective(
    world_size, dp_size, ep_degree, phase, request
):
    """The data-parallel MoE path uses wide_ep_group collectives only.

    Each replica has a different input. In prefill, replica 1 also has
    padding tokens at the end. A wrong token order or a wrong padding mask
    after the gather then changes the output of the real tokens.
    """
    tp_size = world_size // dp_size
    is_decode = phase == "decode"
    num_tokens = 4 if is_decode else 64
    num_real = [num_tokens, num_tokens if is_decode else 40]
    tensors = _tiny_weights()

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            _tiny_moe_counting_model_load,
            tensors=tensors,
            ep_enabled=ep_degree > 1,
            dp_size=dp_size,
        ),
        device="cpu",
        ep_degree=ep_degree,
        dp_size=dp_size,
    )

    E = TINY_HF_CONFIG["num_experts"]
    w32 = _ref_moe_weights(tensors, 1, E, torch.float32)
    w16 = _ref_moe_weights(tensors, 1, E, torch.bfloat16)
    H = TINY_HF_CONFIG["hidden_size"]

    inputs = [
        _utils.sample_input(200 + d, [num_tokens, H]).to(torch.bfloat16)
        for d in range(dp_size)
    ]
    positions = []
    for d in range(dp_size):
        pos = torch.zeros(num_tokens, dtype=torch.int32)
        pos[: num_real[d]] = torch.arange(num_real[d], dtype=torch.int32)
        positions.append(pos)
    rank_inputs = []
    for rank in range(world_size):
        d = rank // tp_size
        x = inputs[d]
        if not is_decode:
            x = x.chunk(tp_size, dim=0)[rank % tp_size]
        rank_inputs.append((x, positions[d], is_decode))
    executor.dispatch_per_rank(rank_inputs)
    outputs = executor.collect(timeout=600)

    for rank, (_, counts) in enumerate(outputs):
        assert counts[0].item() == 0, (
            f"Rank {rank} made {counts[0].item()} DP-group collectives in the "
            "data-parallel MoE path. Expected 0. Use wide_ep_group collectives."
        )
        assert counts[1].item() > 0, (
            f"Rank {rank} made no wide_ep_group collective in the data-parallel "
            "MoE path. Expected the dispatch and the combine on wide_ep_group."
        )

    all_fp32, all_bf16, all_actual = [], [], []
    for d in range(dp_size):
        replica = [out for out, _ in outputs[d * tp_size : (d + 1) * tp_size]]
        actual = replica[0] if is_decode else torch.cat(replica, dim=0)
        real = num_real[d]
        all_actual.append(actual[:real].detach().float())
        all_fp32.append(_utils.ref_moe(inputs[d][:real].float(), w32, TINY_HF_CONFIG))
        all_bf16.append(_utils.ref_moe(inputs[d][:real], w16, TINY_HF_CONFIG).float())

    assert_close_three_way(
        all_fp32,
        all_bf16,
        all_actual,
        name=request.node.name,
    )


# =============================================================================
# Dense MLP (layer 0)
# =============================================================================


class _MLPWrapper(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, hidden_states, is_prefill):
        return self.mlp(hidden_states, is_prefill)


def _tiny_mlp_model_load(tensors):
    """Top-level picklable model load for the synthetic dense MLP test."""
    model = _local_src.load("model")
    HYV3Config = _local_src.load("config").HYV3Config

    rank = dist.get_rank()
    config = HYV3Config.from_configs(TINY_HF_CONFIG)
    mlp = model.HYV3MLP(config, config.intermediate_size, layer_idx=0)
    slice_map = {k: FakeSafeSlice(v) for k, v in tensors.items()}
    state = _utils.load_weights_from_slices(
        mlp, slice_map, _utils.dense_mlp_module_mappings(0), rank=rank, device="cpu"
    )
    mlp.load_state_dict(state, strict=True, assign=True)
    return _MLPWrapper(mlp)


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_tiny_dense_mlp_vs_reference(world_size, phase, request):
    """HYV3MLP (layer 0) against the reference.

    The output keeps the BF16 input dtype, and each decode rank gives the
    same all-reduced output.
    """
    is_prefill = phase == "prefill"
    num_tokens = 64 if is_prefill else 4
    tensors = _tiny_weights()

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_tiny_mlp_model_load, tensors=tensors),
        device="cpu",
    )

    H = TINY_HF_CONFIG["hidden_size"]
    x = _utils.sample_input(7, [num_tokens, H]).to(torch.bfloat16)
    if is_prefill:
        rank_inputs = [(c, True) for c in x.chunk(world_size, dim=0)]
    else:
        rank_inputs = [(x, False) for _ in range(world_size)]
    executor.dispatch_per_rank(rank_inputs)
    outputs = executor.collect(timeout=600)
    for out in outputs:
        assert out.dtype == torch.bfloat16
    if not is_prefill:
        for out in outputs[1:]:
            torch.testing.assert_close(out, outputs[0], rtol=0, atol=0)
    actual = torch.cat(outputs, dim=0) if is_prefill else outputs[0]

    g, u, d = (
        tensors[f"model.layers.0.mlp.{p}_proj.weight"] for p in ("gate", "up", "down")
    )
    assert_close_three_way(
        [_utils.ref_mlp(x.float(), g.float(), u.float(), d.float())],
        [_utils.ref_mlp(x, g, u, d).float()],
        [actual.detach().float()],
        name=request.node.name,
    )


def test_mlp_fallback_output_dtype():
    """The CPU-mode MLP gives the down projection in the requested dtype."""
    silu_mlp_torch = _local_src.load("mlp_fallback").silu_mlp_torch

    x = _utils.sample_input(3, [8, 64]).to(torch.bfloat16)
    g = (torch.randn(64, 32) * 0.1).to(torch.bfloat16)
    u = (torch.randn(64, 32) * 0.1).to(torch.bfloat16)
    d = (torch.randn(32, 64) * 0.1).to(torch.bfloat16)

    same = silu_mlp_torch(x, g, u, d)
    wide = silu_mlp_torch(x, g, u, d, output_dtype=torch.float32)
    assert same.dtype == torch.bfloat16
    assert wide.dtype == torch.float32
    activated = nn.functional.silu(x @ g) * (x @ u)
    torch.testing.assert_close(wide, activated.float() @ d.float())
    torch.testing.assert_close(same, activated @ d, rtol=0, atol=0)


# =============================================================================
# Prefill attention
# =============================================================================

ATTN_BLOCK_SIZE = 16


def _tiny_attention_weights(seed: int = 3) -> dict[str, torch.Tensor]:
    """Return synthetic HY-V3 attention tensors for layer 0."""
    torch.manual_seed(seed)
    c = TINY_HF_CONFIG
    H, Nh, Nkv, D = (
        c["hidden_size"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    prefix = "model.layers.0.self_attn"

    def w(*shape):
        return (torch.randn(*shape) * 0.05).to(torch.bfloat16)

    return {
        f"{prefix}.q_proj.weight": w(Nh * D, H),
        f"{prefix}.k_proj.weight": w(Nkv * D, H),
        f"{prefix}.v_proj.weight": w(Nkv * D, H),
        f"{prefix}.o_proj.weight": w(H, Nh * D),
        f"{prefix}.q_norm.weight": (1 + 0.1 * torch.randn(D)).to(torch.bfloat16),
        f"{prefix}.k_norm.weight": (1 + 0.1 * torch.randn(D)).to(torch.bfloat16),
    }


def _attention_module_mappings() -> dict:
    prefix = "model.layers.0.self_attn"
    return {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
        "q_norm.weight": f"{prefix}.q_norm.weight",
        "k_norm.weight": f"{prefix}.k_norm.weight",
    }


class _AttentionWrapper(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, hidden_states, positions, cos, sin, attn_metadata):
        return self.attn(hidden_states, positions, (cos, sin), attn_metadata)


def _tiny_attention_model_load(tensors, num_tokens):
    """Top-level picklable model load for the synthetic attention test."""
    model = _local_src.load("model")
    HYV3Config = _local_src.load("config").HYV3Config

    rank = dist.get_rank()
    config = HYV3Config.from_configs(TINY_HF_CONFIG)
    attn = model.HYV3Attention(config, layer_idx=0)
    slice_map = {k: FakeSafeSlice(v) for k, v in tensors.items()}
    state = _utils.load_weights_from_slices(
        attn, slice_map, _attention_module_mappings(), rank=rank, device="cpu"
    )
    attn.load_state_dict(
        _utils.cast_like_load_weights(state, config.torch_dtype),
        strict=True,
        assign=True,
    )
    num_blocks = num_tokens // ATTN_BLOCK_SIZE + 1
    cache_shape = (
        num_blocks,
        attn.num_key_value_heads_per_rank,
        ATTN_BLOCK_SIZE,
        config.head_dim,
    )
    attn.k_cache = torch.zeros(cache_shape, dtype=config.torch_dtype)
    attn.v_cache = torch.zeros(cache_shape, dtype=config.torch_dtype)
    return _AttentionWrapper(attn)


def _ref_attention(x, tensors, cos, sin):
    """HF HYV3Attention: projections, per-head QK-norm, RoPE, causal SDPA, o_proj."""
    c = TINY_HF_CONFIG
    Nh, Nkv, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    prefix = "model.layers.0.self_attn"
    dtype = x.dtype

    def wt(name):
        return tensors[f"{prefix}.{name}.weight"].to(dtype)

    def rotate_half(t):
        return torch.cat((-t[..., D // 2 :], t[..., : D // 2]), dim=-1)

    T = x.shape[0]
    q = nn.functional.linear(x, wt("q_proj")).view(T, Nh, D).transpose(0, 1)
    k = nn.functional.linear(x, wt("k_proj")).view(T, Nkv, D).transpose(0, 1)
    v = nn.functional.linear(x, wt("v_proj")).view(T, Nkv, D).transpose(0, 1)
    q = _utils.ref_rms_norm(q, wt("q_norm"), c["rms_norm_eps"])
    k = _utils.ref_rms_norm(k, wt("k_norm"), c["rms_norm_eps"])
    cos, sin = cos.to(dtype), sin.to(dtype)
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    k = k.repeat_interleave(Nh // Nkv, dim=0)
    v = v.repeat_interleave(Nh // Nkv, dim=0)
    out = nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=D**-0.5
    )
    out = out.transpose(0, 1).reshape(T, Nh * D)
    return nn.functional.linear(out, wt("o_proj"))


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_tiny_attention_prefill_vs_reference(world_size, request):
    """HYV3Attention prefill (flash path) against the HF formulas.

    TP 4 with 2 KV heads replicates each KV head on 2 ranks, as TP 64 does
    with the 8 KV heads of the checkpoint.
    """
    model = _local_src.load("model")
    HYV3Config = _local_src.load("config").HYV3Config

    num_tokens = 64
    tensors = _tiny_attention_weights()
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            _tiny_attention_model_load,
            tensors=tensors,
            num_tokens=num_tokens,
        ),
        device="cpu",
    )

    H = TINY_HF_CONFIG["hidden_size"]
    x = _utils.sample_input(11, [num_tokens, H]).to(torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int64)
    rotary = model.HYV3RotaryEmbedding(HYV3Config.from_configs(TINY_HF_CONFIG))
    cos32, sin32 = rotary(positions, torch.device("cpu"), torch.float32)
    cos, sin = cos32.to(torch.bfloat16), sin32.to(torch.bfloat16)
    num_blocks = num_tokens // ATTN_BLOCK_SIZE + 1
    attn_metadata = {
        "layers.0.self_attn": {
            "max_query_len": num_tokens,
            "decode_token_threshold": 1,
            "slot_mapping": torch.arange(num_tokens, dtype=torch.int64),
            "block_size": ATTN_BLOCK_SIZE,
            "block_table_tensor": torch.arange(num_blocks, dtype=torch.int64)[None],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }
    executor.dispatch_per_rank(
        [
            (chunk, positions, cos, sin, attn_metadata)
            for chunk in x.chunk(world_size, dim=0)
        ]
    )
    outputs = executor.collect(timeout=600)
    assert len(outputs) == world_size
    actual = torch.cat(outputs, dim=0)
    assert actual.shape == (num_tokens, H)

    assert_close_three_way(
        [_ref_attention(x.float(), tensors, cos32, sin32)],
        [_ref_attention(x, tensors, cos, sin).float()],
        [actual.detach().float()],
        name=request.node.name,
    )
