# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LFM2-MoE registration, config, construction and loader tests (CPU mode).

These tests need no Neuron device and no LFM2-MoE weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   and the architecture resolves to the factory in ``src/factory.py``.
2. Config. The published ``config.json`` maps to ``Lfm2MoeConfig``, and the
   factory rejects configurations that the implementation does not support,
   including a prefill that splits a prompt without segmented prefill.
3. Construction at the device geometry. The full 24-layer model is built on
   the meta device for each of the 16 ranks of TP 16 with EP 16. The tests
   check the parameter shapes, the KV spec, and that the weight mappings
   consume exactly the 2,302 tensors of the published checkpoint, with each
   expert tensor on exactly one EP rank.
4. Weight loaders. The ShortConv, attention, dense MLP and expert shards of
   the TP 16 ranks give the HF math on random weights (float64 reference).
5. Decode attention. Building the model does not modify nkilib, and one
   attention decode step at the TP 16 rank 0 geometry gives the float64
   HF-order math (QK-norm, RoPE, paged attention, output projection) and
   writes only the decode slots of the cache.
6. The decode block table padding for the LNC 2 decode kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/lfm2_moe/test/unit/ -v
"""

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F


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

_SRC = _local_src.SRC_PACKAGE
FOLDER = Path(__file__).resolve().parents[2]

CFG = U.LFM2_MOE_CONFIG
TP = U.DEVICE_TP
H = CFG["hidden_size"]
NUM_EXPERTS = CFG["num_experts"]
MOE_I = CFG["moe_intermediate_size"]
DENSE_I = CFG["intermediate_size"]
HEAD_DIM = H // CFG["num_attention_heads"]
NUM_KV_HEADS = CFG["num_key_value_heads"]
CONV_K = CFG["conv_L_cache"]

_EXPERT_KEY = re.compile(
    r"model\.layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w[123]\.weight"
)


def _hf_config(**extra):
    from transformers import PretrainedConfig

    cfg = dict(CFG)
    cfg.update(extra)
    return PretrainedConfig(**cfg)


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml maps the unique plugin name to src/plugin.py:register."""
        project = tomllib.loads((FOLDER / "pyproject.toml").read_text())
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"lfm2_moe_neuron": "lfm2_moe_neuron.plugin:register"}
        setuptools = project["tool"]["setuptools"]
        assert setuptools["package-dir"] == {"lfm2_moe_neuron": "src"}
        assert setuptools["packages"] == ["lfm2_moe_neuron"]

    def test_plugin_registers_lazy_factory(self):
        """register() passes the architecture and the lazy "module:Class" string."""
        plugin = _local_src.load("plugin")
        registry = MagicMock()
        with patch("vllm.ModelRegistry", registry):
            plugin.register()
            plugin.register()
        registry.register_model.assert_called_with(
            "Lfm2MoeForCausalLM", "lfm2_moe_neuron.factory:Lfm2MoeForCausalLM"
        )
        assert registry.register_model.call_count == 2

    def test_arch_resolves_to_factory_after_registration(self):
        """vLLM's ModelRegistry resolves the architecture to the contrib factory."""
        from vllm import ModelRegistry

        factory_cls = _local_src.load().Lfm2MoeForCausalLM
        previous = ModelRegistry.models.get(U.ARCHITECTURE)
        try:
            ModelRegistry.register_model(U.ARCHITECTURE, factory_cls)
            resolved = ModelRegistry._try_load_model_cls(U.ARCHITECTURE)
            assert resolved is factory_cls, f"Resolved class is {resolved!r}"
            assert resolved.__module__ == f"{_SRC}.factory"
            # The class does not declare vLLM's IsHybrid, so vLLM treats the
            # model as a text-generation attention model.
            info = ModelRegistry._try_inspect_model_cls(U.ARCHITECTURE)
            assert info.is_text_generation_model
            assert not info.is_hybrid
        finally:
            if previous is not None:
                ModelRegistry.models[U.ARCHITECTURE] = previous


# =============================================================================
# 2. Config and factory
# =============================================================================


class TestConfig:
    def test_published_config_maps_all_fields(self):
        """Each architecture field of config.json reaches Lfm2MoeConfig."""
        cfg = _local_src.load("config").Lfm2MoeConfig.from_configs(_hf_config())
        assert cfg.torch_dtype == torch.bfloat16
        assert cfg.head_dim == 64
        assert cfg.layer_types == CFG["layer_types"]
        attention = [i for i in range(24) if cfg.is_attention_layer(i)]
        assert attention == [2, 6, 10, 14, 18, 21]
        assert [i for i in range(24) if not cfg.is_moe_layer(i)] == [0, 1]
        assert cfg.num_experts == 32
        assert cfg.num_experts_per_tok == 4
        assert cfg.moe_intermediate_size == 1792
        assert cfg.conv_L_cache == 3
        assert cfg.conv_bias is False
        assert cfg.use_expert_bias is True
        assert cfg.norm_topk_prob is True
        assert cfg.tie_word_embeddings is True
        assert cfg.rope_theta == 1_000_000.0
        assert cfg.norm_eps == 1e-5

    def test_rope_theta_from_rope_parameters(self):
        """A transformers 5 config keeps rope_theta under rope_parameters."""
        Lfm2MoeConfig = _local_src.load("config").Lfm2MoeConfig
        raw = {k: v for k, v in CFG.items() if k != "rope_theta"}
        raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 5e5}
        assert Lfm2MoeConfig.from_configs(raw).rope_theta == 5e5


class TestFactory:
    @staticmethod
    def _factory():
        return _local_src.load("factory").Lfm2MoeForCausalLM

    @pytest.mark.parametrize("quantization", ["bf16", None])
    def test_selects_bf16_implementation(self, quantization):
        """quantization 'bf16' or None selects the BF16 implementation."""
        neuron_config = MagicMock()
        neuron_config.quantization = quantization
        hf_config = _hf_config()
        with patch(f"{_SRC}.model.Lfm2MoeForCausalLM.from_configs") as impl:
            impl.return_value = MagicMock()
            self._factory().from_configs(hf_config, neuron_config)
            impl.assert_called_once_with(hf_config, neuron_config)

    @pytest.mark.parametrize("quantization", ["fp8", "mxfp4"])
    def test_rejects_quantization_hint(self, quantization):
        neuron_config = MagicMock()
        neuron_config.quantization = quantization
        with pytest.raises(ValueError, match="not supported for LFM2-MoE"):
            self._factory().from_configs(_hf_config(), neuron_config)

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"quantization_config": {"quant_method": "fp8"}}, "Quantized LFM2-MoE"),
            ({"dtype": "float32"}, "only bfloat16"),
            (
                {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
                "only the default RoPE",
            ),
            ({"layer_types": ["conv", "sliding_attention"]}, "layer types"),
            ({"conv_bias": True}, "conv_bias=True"),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, match):
        cfg = dict(CFG)
        cfg.update(override)
        with pytest.raises(ValueError, match=match):
            self._factory()._validate_config(cfg, None)

    def test_factory_accepts_published_config(self):
        self._factory()._validate_config(dict(CFG), None)
        self._factory()._validate_config(_hf_config(), None)

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A prompt split over prefill steps needs segmented prefill."""
        check = self._factory()._validate_prefill_chunking
        # One prefill step holds the whole context.
        check({}, max_num_batched_tokens=256, max_model_len=256)
        # Explicit segment buckets read the earlier tokens from the KV cache.
        check(
            {"kv_segment_size_buckets": [512]},
            max_num_batched_tokens=512,
            max_model_len=4096,
        )
        # A token budget of 512 below the model length turns segmented
        # prefill on by default.
        check({}, max_num_batched_tokens=512, max_model_len=4096)
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check({}, max_num_batched_tokens=128, max_model_len=256)
        # An FP8 KV cache without the packed layout keeps segmented prefill off.
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(
                {},
                max_num_batched_tokens=512,
                max_model_len=4096,
                cache_dtype="fp8_e4m3",
            )


# =============================================================================
# 3. Construction at TP 16 with EP 16 (meta device)
# =============================================================================


def test_published_checkpoint_tensor_counts():
    """The tensor table of the checkpoint matches its published metadata."""
    shapes = U.expected_checkpoint_shapes()
    assert len(shapes) == U.NUM_CHECKPOINT_TENSORS
    numel = {torch.bfloat16: 0, torch.float32: 0}
    for shape, dtype in shapes.values():
        numel[dtype] += torch.Size(shape).numel()
    assert numel[torch.bfloat16] == U.NUM_BF16_PARAMETERS
    assert numel[torch.float32] == U.NUM_FP32_PARAMETERS


def _rank_sources(rank: int):
    build_checkpoint_mappings = _local_src.load("model").build_checkpoint_mappings
    model = U.build_meta_model(TP, rank)
    mappings = build_checkpoint_mappings(model.config, model._local_expert_ids())
    sources = {}
    for name, _ in model.named_parameters():
        keys = mappings.get(name, name)
        sources[name] = keys if isinstance(keys, list) else [keys]
    return sources, model


def test_every_checkpoint_key_consumed_tp16_ep16():
    """Each parameter has a source on each rank. Each checkpoint key has a consumer."""
    checkpoint_keys = U.expected_checkpoint_keys()
    expert_owner: dict[str, int] = {}
    used: set[str] = set()
    for rank in range(TP):
        sources, model = _rank_sources(rank)
        # load_state_dict(strict=False) silently keeps an unmapped tensor
        # empty. Each state_dict entry must be a mapped parameter.
        assert set(model.state_dict()) == set(sources), (
            f"rank {rank}: state_dict entries without a weight loader: "
            f"{sorted(set(model.state_dict()) - set(sources))[:10]}"
        )
        for name, keys in sources.items():
            missing = [k for k in keys if k not in checkpoint_keys]
            assert not missing, f"rank {rank}: {name} reads absent keys {missing}"
            for k in keys:
                used.add(k)
                m = _EXPERT_KEY.fullmatch(k)
                if m is None:
                    continue
                expert = int(m.group(2))
                assert expert // (NUM_EXPERTS // TP) == rank, (
                    f"rank {rank} loads expert {expert} of another EP rank"
                )
                assert k not in expert_owner or expert_owner[k] == rank, (
                    f"{k} is loaded by ranks {expert_owner[k]} and {rank}"
                )
                expert_owner[k] = rank

    unused = checkpoint_keys - used
    assert not unused, f"checkpoint keys without a consumer: {sorted(unused)[:10]}"
    num_moe_layers = CFG["num_hidden_layers"] - CFG["num_dense_layers"]
    assert len(expert_owner) == num_moe_layers * NUM_EXPERTS * 3


def test_parameter_shapes_and_kv_spec_tp16_ep16():
    """Each rank parameter has the device shape. All layers have one KV page."""
    model = U.build_meta_model(TP, 3)
    params = dict(model.named_parameters())
    c = H // TP
    assert params["model.layers.0.conv.in_proj_weight"].shape == (H, 3 * c)
    assert params["model.layers.0.conv.conv_weight"].shape == (c, CONV_K)
    assert params["model.layers.0.conv.out_proj_weight"].shape == (c, H)
    assert params["model.layers.0.feed_forward.gate_proj_weight"].shape == (
        H,
        DENSE_I // TP,
    )
    q = 2 * HEAD_DIM
    qkv_shape = params["model.layers.2.self_attn.qkv_proj_weight"].shape
    assert qkv_shape == (H, q + 2 * HEAD_DIM)
    assert params["model.layers.2.self_attn.o_proj_weight"].shape == (q, H)
    e_l = NUM_EXPERTS // TP
    gate_up = params["model.layers.3.feed_forward.gate_up_proj_weight"]
    assert gate_up.shape == (e_l, H, 2, MOE_I)
    down_shape = params["model.layers.3.feed_forward.down_proj_weight"].shape
    assert down_shape == (e_l, MOE_I, H)
    bias = params["model.layers.3.feed_forward.expert_bias"]
    assert bias.shape == (NUM_EXPERTS,) and bias.dtype == torch.float32

    spec = model.get_kv_spec()
    assert len(spec.layers) == CFG["num_hidden_layers"]
    names = [s.name for s in spec.layers]
    assert names[2] == "layers.2.self_attn" and names[0] == "layers.0.conv"
    page = {(s.num_kv_heads, s.head_size, s.dtype) for s in spec.layers}
    # One page geometry: 1 KV head of 64 for attention, C/2 = 64 for conv.
    assert page == {(1, HEAD_DIM, torch.bfloat16)}, page
    assert all(s.sliding_window_size is None for s in spec.layers)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_degree_without_one_kv_head_per_rank_raises(world_size):
    """The decode path needs one KV head for each rank: TP must be k * 8."""
    with pytest.raises(ValueError, match="1 KV head for each rank"):
        U.build_meta_model(world_size, 0)


def test_tp_degree_that_does_not_divide_heads_raises():
    with pytest.raises(ValueError, match="num_attention_heads"):
        U.build_meta_model(64, 0)


def test_no_ep_build_shards_expert_intermediate():
    """Without EP, each rank keeps all experts and shards the expert intermediate."""
    model = U.build_meta_model(TP, 0, enable_ep=False)
    moe = model.model.layers[3].feed_forward
    assert moe.num_local_experts == NUM_EXPERTS
    assert moe.intermediate_size_per_rank == MOE_I // TP


# =============================================================================
# 4. Weight loaders against the HF math (float64, random weights)
# =============================================================================


def _slices(state: dict[str, torch.Tensor]) -> dict:
    return {k: U.FakeSafeSlice(v) for k, v in state.items()}


def _load(module: torch.nn.Module, name: str, keys: list[str], slice_map, rank: int):
    from vllm_neuron.utils.weight_loader import get_weight_loader

    param = dict(module.named_parameters())[name]
    tensor = get_weight_loader(param).load([slice_map[k] for k in keys], rank)
    assert tuple(tensor.shape) == tuple(param.shape), (name, tensor.shape, param.shape)
    return tensor


def _rand(*shape) -> torch.Tensor:
    return (torch.randn(*shape) * 0.02).to(torch.bfloat16)


def test_short_conv_shards_match_hf():
    """in_proj, conv and out_proj shards give the HF ShortConv math on each rank."""
    torch.manual_seed(42)
    p = "model.layers.0.conv"
    ckpt = {
        f"{p}.in_proj.weight": _rand(3 * H, H),
        f"{p}.conv.weight": _rand(H, 1, CONV_K),
        f"{p}.out_proj.weight": _rand(H, H),
    }
    sm = _slices(ckpt)
    hidden = torch.randn(5, H, dtype=torch.float64)
    hf_bcx = hidden @ ckpt[f"{p}.in_proj.weight"].double().t()
    hf_b, hf_c, hf_x = hf_bcx.chunk(3, dim=-1)
    y_full = torch.randn(5, H, dtype=torch.float64)
    hf_out = y_full @ ckpt[f"{p}.out_proj.weight"].double().t()

    c = H // TP
    out_sum = torch.zeros_like(hf_out)
    for rank in range(TP):
        model = U.build_meta_model(TP, rank)
        conv = model.model.layers[0].conv
        w_in = _load(conv, "in_proj_weight", [f"{p}.in_proj.weight"], sm, rank)
        w_conv = _load(conv, "conv_weight", [f"{p}.conv.weight"], sm, rank)
        w_out = _load(conv, "out_proj_weight", [f"{p}.out_proj.weight"], sm, rank)

        ch = slice(rank * c, (rank + 1) * c)
        b, cc, x = (hidden @ w_in.double()).split(c, dim=-1)
        torch.testing.assert_close(b, hf_b[:, ch], rtol=0, atol=1e-12)
        torch.testing.assert_close(cc, hf_c[:, ch], rtol=0, atol=1e-12)
        torch.testing.assert_close(x, hf_x[:, ch], rtol=0, atol=1e-12)
        torch.testing.assert_close(
            w_conv, ckpt[f"{p}.conv.weight"][ch, 0, :], rtol=0, atol=0
        )
        out_sum += y_full[:, ch] @ w_out.double()
    torch.testing.assert_close(out_sum, hf_out, rtol=1e-10, atol=1e-10)


def test_attention_shards_match_hf():
    """Fused QKV and o_proj shards give the HF heads of each rank (KV replicated 2x)."""
    torch.manual_seed(42)
    p = "model.layers.2.self_attn"
    kv = NUM_KV_HEADS * HEAD_DIM
    ckpt = {
        f"{p}.q_proj.weight": _rand(H, H),
        f"{p}.k_proj.weight": _rand(kv, H),
        f"{p}.v_proj.weight": _rand(kv, H),
        f"{p}.out_proj.weight": _rand(H, H),
    }
    sm = _slices(ckpt)
    hidden = torch.randn(3, H, dtype=torch.float64)
    hf_q = (hidden @ ckpt[f"{p}.q_proj.weight"].double().t()).view(3, -1, HEAD_DIM)
    hf_k = (hidden @ ckpt[f"{p}.k_proj.weight"].double().t()).view(3, -1, HEAD_DIM)
    hf_v = (hidden @ ckpt[f"{p}.v_proj.weight"].double().t()).view(3, -1, HEAD_DIM)
    attn_full = torch.randn(3, H, dtype=torch.float64)
    hf_out = attn_full @ ckpt[f"{p}.out_proj.weight"].double().t()

    heads_per_rank = CFG["num_attention_heads"] // TP
    replicas = TP // NUM_KV_HEADS
    out_sum = torch.zeros_like(hf_out)
    for rank in range(TP):
        model = U.build_meta_model(TP, rank)
        attn = model.model.layers[2].self_attn
        w_qkv = _load(
            attn,
            "qkv_proj_weight",
            [f"{p}.q_proj.weight", f"{p}.k_proj.weight", f"{p}.v_proj.weight"],
            sm,
            rank,
        )
        w_o = _load(attn, "o_proj_weight", [f"{p}.out_proj.weight"], sm, rank)
        qkv = hidden @ w_qkv.double()
        q, k, v = qkv.split([heads_per_rank * HEAD_DIM, HEAD_DIM, HEAD_DIM], dim=-1)
        heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
        torch.testing.assert_close(
            q.view(3, -1, HEAD_DIM), hf_q[:, heads], rtol=0, atol=1e-12
        )
        kv_head = rank // replicas
        torch.testing.assert_close(k, hf_k[:, kv_head], rtol=0, atol=1e-12)
        torch.testing.assert_close(v, hf_v[:, kv_head], rtol=0, atol=1e-12)
        width = heads_per_rank * HEAD_DIM
        cols = slice(rank * width, (rank + 1) * width)
        out_sum += attn_full[:, cols] @ w_o.double()
    torch.testing.assert_close(out_sum, hf_out, rtol=1e-10, atol=1e-10)


def test_dense_mlp_shards_match_hf():
    """The sum of the rank MLP outputs equals the HF dense SwiGLU output."""
    torch.manual_seed(42)
    p = "model.layers.0.feed_forward"
    ckpt = {
        f"{p}.w1.weight": _rand(DENSE_I, H),
        f"{p}.w3.weight": _rand(DENSE_I, H),
        f"{p}.w2.weight": _rand(H, DENSE_I),
    }
    sm = _slices(ckpt)
    hidden = torch.randn(3, H, dtype=torch.float64)
    w1, w2, w3 = (ckpt[f"{p}.{n}.weight"].double() for n in ("w1", "w2", "w3"))
    hf_out = (F.silu(hidden @ w1.t()) * (hidden @ w3.t())) @ w2.t()

    out_sum = torch.zeros_like(hf_out)
    for rank in range(TP):
        model = U.build_meta_model(TP, rank)
        mlp = model.model.layers[0].feed_forward
        g = _load(mlp, "gate_proj_weight", [f"{p}.w1.weight"], sm, rank).double()
        u = _load(mlp, "up_proj_weight", [f"{p}.w3.weight"], sm, rank).double()
        d = _load(mlp, "down_proj_weight", [f"{p}.w2.weight"], sm, rank).double()
        out_sum += (F.silu(hidden @ g) * (hidden @ u)) @ d
    torch.testing.assert_close(out_sum, hf_out, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rank", [0, 7, 15])
def test_expert_shards_match_hf(rank):
    """The [E_L, H, 2, I] and [E_L, I, H] shards give the HF experts of the EP rank."""
    build_checkpoint_mappings = _local_src.load("model").build_checkpoint_mappings

    torch.manual_seed(42 + rank)
    layer = 3
    model = U.build_meta_model(TP, rank)
    moe = model.model.layers[layer].feed_forward
    local = moe.local_expert_ids()
    assert local == [2 * rank, 2 * rank + 1]

    mappings = build_checkpoint_mappings(model.config, local)
    pre = f"model.layers.{layer}.feed_forward"
    ckpt = {}
    for e in local:
        ckpt[f"{pre}.experts.{e}.w1.weight"] = _rand(MOE_I, H)
        ckpt[f"{pre}.experts.{e}.w3.weight"] = _rand(MOE_I, H)
        ckpt[f"{pre}.experts.{e}.w2.weight"] = _rand(H, MOE_I)
    sm = _slices(ckpt)
    gate_up = _load(
        moe, "gate_up_proj_weight", mappings[f"{pre}.gate_up_proj_weight"], sm, rank
    ).double()
    down = _load(
        moe, "down_proj_weight", mappings[f"{pre}.down_proj_weight"], sm, rank
    ).double()

    hidden = torch.randn(4, H, dtype=torch.float64)
    for e_l, e in enumerate(local):
        w1 = ckpt[f"{pre}.experts.{e}.w1.weight"].double()
        w3 = ckpt[f"{pre}.experts.{e}.w3.weight"].double()
        w2 = ckpt[f"{pre}.experts.{e}.w2.weight"].double()
        hf = (F.silu(hidden @ w1.t()) * (hidden @ w3.t())) @ w2.t()
        gate = F.silu(hidden @ gate_up[e_l, :, 0, :])
        ours = (gate * (hidden @ gate_up[e_l, :, 1, :])) @ down[e_l]
        torch.testing.assert_close(ours, hf, rtol=1e-9, atol=1e-9)


# =============================================================================
# 5. Decode attention
# =============================================================================


def test_model_build_does_not_modify_nkilib():
    """Building the model leaves the nkilib attention and QKV modules as they are."""
    import importlib

    # Import the model module (and the plugin APIs it imports) first, so that
    # the snapshot below sees the modules as the plugin leaves them.
    _local_src.load("model")
    names = (
        "nkilib.experimental.transformer.attention_block_tkg",
        "nkilib.core.attention.attention_tkg",
        "nkilib.core.qkv.qkv",
    )
    modules = [importlib.import_module(name) for name in names]
    before = [dict(vars(module)) for module in modules]
    U.build_meta_model(TP, 0)
    for name, module, attrs in zip(names, modules, before):
        changed = sorted(
            key for key, value in vars(module).items() if attrs.get(key) is not value
        )
        assert not changed, f"{name}: {changed}"


@pytest.mark.parametrize("batch_size", [1, 4])
def test_decode_attention_matches_float64_reference(batch_size):
    """One attention decode step at the TP 16 rank 0 geometry, against float64 math.

    The decode path normalizes Q and K per head and applies RoPE in
    ``NF.qkv_proj``, then runs the decode megakernel with a 0/1 selection
    ``W_qkv``. In CPU mode both take their torch fallback. The step writes the
    new K and V to the decode slots and to no other cache entry.
    """
    attn, args = U.decode_attention_step(batch_size)
    k_before, v_before = attn.k_cache.clone(), attn.v_cache.clone()
    output = attn(*args)
    ref_out, ref_k, ref_v = U.decode_attention_reference(attn, args, k_before, v_before)
    md = args[3][attn.layer_name]
    blocks = md["slot_mapping"] // md["block_size"]
    offsets = md["slot_mapping"] % md["block_size"]
    k_written = attn.k_cache[blocks, 0, offsets]
    v_written = attn.v_cache[blocks, 0, offsets]
    assert output.shape == ref_out.shape == (batch_size, H)
    for name, got, want in (
        ("output", output, ref_out),
        ("K", k_written, ref_k),
        ("V", v_written, ref_v),
    ):
        err = (got.double() - want).abs().max().item()
        scale = want.abs().max().item()
        # BF16 rounding of q, k, v and of the output: a few BF16 ULPs.
        assert err <= 2**-6 * scale, f"{name}: max error {err} for scale {scale}"
    k_before[blocks, 0, offsets] = k_written
    v_before[blocks, 0, offsets] = v_written
    torch.testing.assert_close(attn.k_cache, k_before, rtol=0, atol=0)
    torch.testing.assert_close(attn.v_cache, v_before, rtol=0, atol=0)


# =============================================================================
# 6. Decode block table padding
# =============================================================================


class TestDecodeBlockTablePad:
    """The decode block table gets -1 blocks until the kernels can shard it.

    At LNC 2 and batch 1, the decode kernels shard s_prior over 2 cores. Then
    s_prior must be a multiple of 256. A 36-block row of 32-token blocks
    (1,152 tokens) is not.
    """

    @staticmethod
    def _pad(table, lnc, block_size=32, num_heads=2, s_active=1):
        model_module = _local_src.load("model")
        with patch.object(model_module, "get_logical_nc_config", return_value=lnc):
            return model_module.pad_decode_block_table(
                table, block_size, num_heads, s_active
            )

    def test_pads_row_at_lnc2(self):
        torch.manual_seed(42)
        table = torch.randint(1, 100, (1, 36), dtype=torch.int32)
        out = self._pad(table, lnc=2)
        assert out.shape == (1, 40)
        assert out.dtype == torch.int32
        assert torch.equal(out[:, :36], table)
        assert (out[:, 36:] == -1).all()
        assert (out.shape[1] * 32) % (2 * 128) == 0

    @pytest.mark.parametrize(
        "num_blocks,lnc,bs",
        [
            (8, 2, 1),  # 256 tokens: already a multiple.
            (4, 2, 1),  # 128 tokens: too short to shard s_prior.
            (36, 1, 1),  # LNC 1: one core, no s_prior sharding.
            (36, 2, 64),  # The kernels shard the batch, not s_prior.
        ],
    )
    def test_keeps_valid_rows(self, num_blocks, lnc, bs):
        torch.manual_seed(42)
        table = torch.randint(1, 100, (bs, num_blocks), dtype=torch.int32)
        out = self._pad(table, lnc=lnc)
        assert torch.equal(out, table)
