# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HY-V3 registration, config, construction, loader and router tests (CPU mode).

These tests need no Neuron device and no HY-V3 weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   and the architecture resolves to the factory in ``src/factory.py``.
2. Config. The HY-V3 geometry of the transformers ``HYV3Config`` maps to the
   config dataclass, and the factory rejects configurations that the
   implementation does not support.
3. Construction at the serving geometry. The full 80-layer model is built on
   the meta device for TP 64 ranks with EP 64. The test checks the parameter
   shapes, the KV spec, and that the weight mappings name every parameter and
   every tensor of the checkpoint layout (without the multi-token prediction
   layer).
4. Weight loaders. The expert loaders give back the checkpoint tensors when the
   shards of all ranks are put together.
5. KV write. A padding slot (-1) in a prefill goes to the null block, not to
   the last KV block.
6. Router. The router matches the HF ``HYV3TopKRouter``: a sigmoid score, the
   expert bias for the selection only, renormalized top-k weights and the
   scaling factor.

``test_hy_v3_modules.py`` runs the MoE, MLP and attention modules under TP and
EP, and ``test_tiny_hy_v3_e2e.py`` runs the assembled model through vLLM.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/hy_v3/test/unit/ -v
"""

import contextlib
import importlib.util
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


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

# The module name under which the loader registers ``src/``. ``mock.patch``
# needs it as a string, and so does the ``__module__`` check.
_SRC = _local_src.SRC_PACKAGE
_SRC_MODEL = f"{_SRC}.model"

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = "HYV3ForCausalLM"
DEVICE_TP = 64
NUM_LAYERS = 80
NUM_EXPERTS = 192


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _hf_config(**overrides):
    """Return a transformers ``HYV3Config`` with the Hy3-preview-Base geometry.

    The transformers defaults are the HY-V3 geometry. The published config
    sets ``max_position_embeddings`` to 262,144.
    """
    from transformers import HYV3Config

    cfg = {"max_position_embeddings": 262144, "dtype": "bfloat16"}
    cfg.update(overrides)
    return HYV3Config(**cfg)


def _checkpoint_keys(num_layers: int, num_experts: int) -> set[str]:
    """Return the tensor names of the HY-V3 checkpoint layout, without the MTP layer.

    ``test_tiny_checkpoint_has_the_layout`` checks this layout against a
    checkpoint that transformers saves.
    """
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys |= {
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
        }
        if i == 0:
            keys |= {
                f"{p}.mlp.{proj}.weight"
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            continue
        keys |= {f"{p}.mlp.router.gate.weight", f"{p}.mlp.expert_bias"}
        keys |= {
            f"{p}.mlp.shared_mlp.{proj}.weight"
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        for e in range(num_experts):
            keys |= {
                f"{p}.mlp.experts.{e}.{proj}.weight"
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
    return keys


@contextlib.contextmanager
def _fake_parallel(world_size: int, rank: int, ep_degree: int = 1):
    """Give the model a TP group (and EP groups) without a process group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    ep_tp_group = MagicMock()
    ep_tp_group.world_size = world_size // ep_degree
    ep_tp_group.rank_in_group = rank % (world_size // ep_degree)
    ps = "vllm_neuron.parallel.neuron_parallel_state"
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_MODEL}.get_tp_group", return_value=group))
        stack.enter_context(_utils.mock_vllm_config(ep_enabled=ep_degree > 1))
        if ep_degree > 1:
            stack.enter_context(
                patch(f"{ps}.get_neuron_ep_degree", return_value=ep_degree)
            )
            stack.enter_context(
                patch(
                    f"{ps}.get_neuron_ep_rank",
                    return_value=rank // (world_size // ep_degree),
                )
            )
            stack.enter_context(
                patch(f"{ps}.get_neuron_ep_tp_group", return_value=ep_tp_group)
            )
        if world_size > 1:
            stack.enter_context(
                patch("torch.distributed.is_initialized", return_value=True)
            )
            stack.enter_context(
                patch("torch.distributed.get_world_size", return_value=world_size)
            )
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield group


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml installs src/ as hy_v3_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"hy_v3_neuron": "hy_v3_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {"hy_v3_neuron": "src"}
        assert setuptools_cfg["packages"] == ["hy_v3_neuron"]

    def test_plugin_registers_lazy_factory(self):
        """register() adds the lazy factory entry, and a second call is safe."""
        from vllm import ModelRegistry

        register = _local_src.load("plugin").register
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            register()
            register()
            entry = ModelRegistry.models[ARCHITECTURE]
            assert type(entry).__name__ == "_LazyRegisteredModel"
            assert entry.module_name == "hy_v3_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = _local_src.load().HYV3ForCausalLM
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def test_hf_config_maps_all_fields(self, tmp_path):
        """The HY-V3 config (a dict, a file path or a transformers config) maps fully."""
        HYV3Config = _local_src.load("config").HYV3Config

        hf = _hf_config()
        config_file = tmp_path / "config.json"
        config_file.write_text(hf.to_json_string())
        for source in (hf.to_dict(), str(config_file), hf):
            cfg = HYV3Config.from_configs(source)
            assert cfg.vocab_size == 120832
            assert cfg.hidden_size == 4096
            assert cfg.intermediate_size == 13312
            assert cfg.moe_intermediate_size == 1536
            assert cfg.num_hidden_layers == NUM_LAYERS
            assert cfg.num_attention_heads == 64
            assert cfg.num_key_value_heads == 8
            assert cfg.head_dim == 128
            assert cfg.max_position_embeddings == 262144
            assert cfg.rms_norm_eps == 1e-5
            assert cfg.rope_theta == 11158840.0
            assert cfg.num_experts == NUM_EXPERTS
            assert cfg.num_experts_per_tok == 8
            assert cfg.num_shared_experts == 1
            assert cfg.router_scaling_factor == pytest.approx(2.826)
            assert cfg.tie_word_embeddings is False
            assert cfg.torch_dtype == torch.bfloat16
            assert not cfg.is_moe_layer(0)
            assert all(cfg.is_moe_layer(i) for i in range(1, NUM_LAYERS))

    def test_num_local_experts_alias(self):
        """A config that names the expert count num_local_experts maps too."""
        HYV3Config = _local_src.load("config").HYV3Config

        raw = dict(_utils.TINY_HF_CONFIG)
        raw["num_local_experts"] = raw.pop("num_experts")
        assert HYV3Config.from_configs(raw).num_experts == 8

    def test_mlp_layer_types_length_mismatch(self):
        HYV3Config = _local_src.load("config").HYV3Config

        with pytest.raises(ValueError, match="mlp_layer_types"):
            HYV3Config(num_hidden_layers=3, mlp_layer_types=["dense", "sparse"])

    def test_factory_accepts_checkpoint_config(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").HYV3ForCausalLM

        Factory._validate_config(_hf_config(), None)
        Factory._validate_config(dict(_utils.TINY_HF_CONFIG), NeuronConfig())
        Factory._validate_config(_hf_config(), NeuronConfig(quantization="bf16"))
        # An empty quantization_config has no quantization.
        Factory._validate_config(
            {**_utils.TINY_HF_CONFIG, "quantization_config": {}}, None
        )

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
            ({"moe_router_use_sigmoid": False}, "sigmoid"),
            ({"route_norm": False}, "route_norm"),
            ({"hidden_act": "gelu"}, "hidden_act"),
            ({"tie_word_embeddings": True}, "tie_word_embeddings"),
            ({"attention_bias": True}, "bias"),
            ({"mlp_bias": True}, "bias"),
            ({"num_shared_experts": 2}, "num_shared_experts"),
            ({"torch_dtype": "float32"}, "bfloat16"),
            (
                {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
                "rope_type",
            ),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, match):
        Factory = _local_src.load("factory").HYV3ForCausalLM

        with pytest.raises(ValueError, match=match):
            Factory._validate_config({**_utils.TINY_HF_CONFIG, **override}, None)

    @pytest.mark.parametrize("quantization", ["fp8", "mxfp4"])
    def test_factory_rejects_weight_quantization(self, quantization):
        Factory = _local_src.load("factory").HYV3ForCausalLM

        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(
                _utils.TINY_HF_CONFIG, MagicMock(quantization=quantization)
            )

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A prompt split over prefill steps needs segmented prefill."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        check = _local_src.load("factory").HYV3ForCausalLM._validate_prefill_chunking
        # One prefill step holds the whole context.
        check(NeuronConfig(), max_num_batched_tokens=2048, max_model_len=2048)
        # Segmented prefill reads the earlier tokens from the KV cache.
        check(
            NeuronConfig(kv_segment_size_buckets=[1024]),
            max_num_batched_tokens=1024,
            max_model_len=4096,
        )
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(NeuronConfig(), max_num_batched_tokens=1000, max_model_len=2048)
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(None, max_num_batched_tokens=1024, max_model_len=2048)

    @pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16, 32, 64])
    def test_tensor_parallel_sizes_that_split_the_heads(self, tp_size):
        check = _local_src.load(
            "factory"
        ).HYV3ForCausalLM._validate_tensor_parallel_size
        check(_hf_config(), tp_size)

    @pytest.mark.parametrize(
        "tp_size, match", [(3, "attention heads"), (128, "attention heads")]
    )
    def test_tensor_parallel_sizes_that_do_not_split_the_heads(self, tp_size, match):
        check = _local_src.load(
            "factory"
        ).HYV3ForCausalLM._validate_tensor_parallel_size
        with pytest.raises(ValueError, match=match):
            check(_hf_config(), tp_size)


# =============================================================================
# 3. Construction at the serving geometry (TP 64, EP 64, meta device)
# =============================================================================


class TestTP64Construction:
    @pytest.mark.parametrize("rank", [0, DEVICE_TP - 1])
    def test_tp64_ep64_shapes_and_checkpoint_coverage(self, rank):
        Factory = _local_src.load("factory").HYV3ForCausalLM
        Impl = _local_src.load("model").HYV3ForCausalLM

        with (
            _fake_parallel(DEVICE_TP, rank, ep_degree=DEVICE_TP),
            torch.device("meta"),
        ):
            model = Factory.from_configs(_hf_config(), None)
        assert type(model) is Impl
        assert type(model).__module__ == _SRC_MODEL

        H, Dh, V = 4096, 128, 120832
        attn = model.model.layers[0].self_attn
        # 64 Q heads and 8 KV heads: 1 Q head and 1 KV head per rank, and each
        # KV head on 8 ranks.
        assert attn.num_attention_heads_per_rank == 1
        assert attn.num_key_value_heads_per_rank == 1
        assert attn.num_kv_replicas == 8
        assert tuple(attn.qkv_proj_weight.shape) == (H, 3 * Dh)
        assert tuple(attn.o_proj_weight.shape) == (Dh, H)

        dense = model.model.layers[0].mlp
        assert tuple(dense.gate_proj_weight.shape) == (H, 13312 // DEVICE_TP)
        assert tuple(dense.down_proj_weight.shape) == (13312 // DEVICE_TP, H)

        moe = model.model.layers[1].mlp
        assert tuple(moe.router_weight.shape) == (NUM_EXPERTS, H)
        assert moe.expert_bias.dtype == torch.float32
        # EP 64: 3 experts per rank, each with the full intermediate size.
        experts = moe.experts
        assert experts.num_local_experts == 3
        assert experts.ep_rank == rank
        assert tuple(experts.gate_up_proj_weight.shape) == (3, H, 2, 1536)
        assert tuple(experts.down_proj_weight.shape) == (3, 1536, H)
        shared = moe.shared_experts
        assert tuple(shared.gate_proj_weight.shape) == (H, 1536 // DEVICE_TP)

        assert tuple(model.model.embed_tokens.weight.shape) == (V // DEVICE_TP, H)
        assert tuple(model.lm_head.weight.shape) == (V // DEVICE_TP, H)
        assert len(model.model.layers) == NUM_LAYERS

        # Every parameter has a mapping, and every mapping names a parameter.
        mappings = model.build_weight_mappings()
        param_names = {n for n, _ in model.named_parameters()}
        assert set(mappings) == param_names

        # The mapped checkpoint keys are exactly the checkpoint layout.
        mapped_keys = []
        for v in mappings.values():
            mapped_keys.extend(v if isinstance(v, list) else [v])
        assert len(mapped_keys) == len(set(mapped_keys)), "A key has two mappings."
        assert set(mapped_keys) == _checkpoint_keys(NUM_LAYERS, NUM_EXPERTS)

        kv_spec = model.get_kv_spec()
        assert len(kv_spec.layers) == NUM_LAYERS
        assert kv_spec.layers[0].num_kv_heads == 1
        assert kv_spec.layers[0].head_size == Dh
        assert kv_spec.layers[0].sliding_window_size is None

    def test_tiny_checkpoint_has_the_layout(self, tmp_path):
        """transformers saves a HY-V3 checkpoint in the layout of _checkpoint_keys."""
        from safetensors import safe_open
        from transformers import HYV3Config, HYV3ForCausalLM

        cfg = {k: v for k, v in _utils.TINY_HF_CONFIG.items() if k != "torch_dtype"}
        cfg.pop("first_k_dense_replace")
        model = HYV3ForCausalLM(HYV3Config(**cfg, tie_word_embeddings=False))
        model.to(torch.bfloat16).save_pretrained(str(tmp_path))
        with safe_open(str(tmp_path / "model.safetensors"), "pt") as f:
            keys = set(f.keys())
        assert keys == _checkpoint_keys(2, cfg["num_experts"])

    def test_moe_intermediate_size_that_does_not_divide_raises(self):
        Factory = _local_src.load("factory").HYV3ForCausalLM

        cfg = dict(_utils.TINY_HF_CONFIG, moe_intermediate_size=130)
        with _fake_parallel(4, 0), torch.device("meta"):
            with pytest.raises(ValueError, match="not divisible"):
                Factory.from_configs(cfg, None)


# =============================================================================
# 4. Weight loaders
# =============================================================================


class TestLoaders:
    @pytest.mark.parametrize("num_shards", [1, 2, 4])
    def test_expert_shards_reconstruct_checkpoint(self, num_shards):
        model = _local_src.load("model")
        E, H, I = 3, 32, 16  # noqa: E741
        shard = I // num_shards
        gate = torch.randn(E, I, H)
        up = torch.randn(E, I, H)
        down = torch.randn(E, H, I)

        gate_up_loader = model._expert_gate_up_loader(
            shard_size=shard, num_shards=num_shards
        )
        down_loader = model._expert_down_loader(shard_size=shard, num_shards=num_shards)
        FakeSafeSlice = _utils.FakeSafeSlice
        for rank in range(num_shards):
            lo, hi = rank * shard, (rank + 1) * shard
            gu = gate_up_loader.load(
                [FakeSafeSlice(gate[e]) for e in range(E)]
                + [FakeSafeSlice(up[e]) for e in range(E)],
                rank,
            )
            d = down_loader.load([FakeSafeSlice(down[e]) for e in range(E)], rank)
            assert gu.shape == (E, H, 2, shard)
            assert d.shape == (E, shard, H)
            for e in range(E):
                torch.testing.assert_close(gu[e, :, 0, :], gate[e, lo:hi, :].T)
                torch.testing.assert_close(gu[e, :, 1, :], up[e, lo:hi, :].T)
                torch.testing.assert_close(d[e], down[e, :, lo:hi].T)


# =============================================================================
# 5. KV cache write with padding slots
# =============================================================================


class TestKVWrite:
    def test_prefill_kv_write_sends_padding_to_null_block(self):
        """A padding slot (-1) must not write into the last KV block.

        ``slot // block_size`` maps -1 to block -1, the last block, which then
        holds the K/V of a padding token. The model maps the slots through
        ``paged_slot_indices``, which sends -1 to the null block (slot 0).
        """
        model = _local_src.load("model")
        HYV3Config = _local_src.load("config").HYV3Config

        cfg = HYV3Config.from_configs(dict(_utils.TINY_HF_CONFIG))
        cfg.torch_dtype = torch.float32
        with _fake_parallel(1, 0):
            attn = model.HYV3Attention(cfg, layer_idx=0)
        with torch.no_grad():
            for param in attn.parameters():
                param.copy_(0.05 * torch.randn_like(param))

        num_blocks, block_size, real, pad = 4, 8, 12, 4
        nkv = cfg.num_key_value_heads
        shape = (num_blocks, nkv, block_size, cfg.head_dim)
        attn.k_cache = torch.zeros(shape)
        attn.v_cache = torch.zeros(shape)
        # The real tokens go to blocks 1 and 2. Block 3 stays free.
        slots = torch.cat(
            [torch.arange(block_size, block_size + real), torch.full((pad,), -1)]
        )
        positions = torch.cat([torch.arange(real), torch.zeros(pad, dtype=torch.long)])
        metadata = {
            "layers.0.self_attn": {
                "max_query_len": real + pad,
                "decode_token_threshold": 1,
                "slot_mapping": slots,
                "block_size": block_size,
                "block_table_tensor": torch.tensor([[1, 2, 0, 0]]),
            }
        }
        rope = model.HYV3RotaryEmbedding(cfg)
        hidden = torch.randn(real + pad, cfg.hidden_size)
        with torch.no_grad():
            out = attn.forward_prefill(
                hidden,
                positions,
                rope(positions, hidden.device, hidden.dtype),
                metadata,
            )

        assert out.shape == hidden.shape
        assert bool(torch.isfinite(out).all())
        assert not attn.k_cache[3].any(), "a padding token wrote into the last block"
        assert not attn.v_cache[3].any(), "a padding token wrote into the last block"
        k_blocks = attn.k_cache[1:3].transpose(0, 1).reshape(nkv, -1, cfg.head_dim)
        assert bool(k_blocks[:, :real].abs().sum(-1).gt(0).all())


# =============================================================================
# 6. Router
# =============================================================================


class TestRouter:
    @pytest.mark.parametrize("num_tokens", [1, 7, 64])
    def test_router_matches_hf_router(self, num_tokens):
        """sigmoid score, biased top-k selection, unbiased renormalized weights."""
        from transformers import HYV3Config
        from transformers.models.hy_v3.modeling_hy_v3 import HYV3TopKRouter

        model = _local_src.load("model")
        E, H, K = 16, 64, 4
        hf_cfg = HYV3Config(
            hidden_size=H,
            num_experts=E,
            num_experts_per_tok=K,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        hf_router = HYV3TopKRouter(hf_cfg)
        router_w = (0.1 * torch.randn(E, H)).to(torch.bfloat16)
        with torch.no_grad():
            hf_router.weight.copy_(router_w.float())
        bias = torch.randn(E) * 0.05
        x = _utils.sample_input(1, [num_tokens, H]).to(torch.bfloat16)

        affinities, idx = model.hy_v3_route(x, router_w, bias, K, 2.826)
        _, hf_weights, hf_idx = hf_router(x, bias)
        expected = torch.zeros(num_tokens, E).scatter_(1, hf_idx, hf_weights)

        assert affinities.dtype == torch.float32
        assert idx.dtype == torch.int32
        assert torch.equal(idx.sort(dim=-1).values.long(), hf_idx.sort(dim=-1).values)
        torch.testing.assert_close(affinities, expected)
        torch.testing.assert_close(
            affinities.sum(dim=-1), torch.full((num_tokens,), 2.826)
        )
