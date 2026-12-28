# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mellum registration, config, factory, construction and loader tests (CPU mode).

These tests need no Neuron device and no Mellum weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   and the architecture resolves to the factory in ``src/factory.py``.
2. Config. The pinned ``config.json`` maps to ``MellumConfig`` (from a dict,
   a file and a transformers config), and the factory rejects the
   configurations that the implementation does not support.
3. Construction at the device geometry. The full 28-layer model is built on
   the meta device for TP 16 with expert parallelism over the same 16 ranks.
   The test checks the parameter shapes, the KV spec, and that the weight
   mappings cover exactly the tensors of the published checkpoint.
4. Weight loaders. The QKV, expert gate/up and expert down loaders give back
   the checkpoint tensors when the shards of all 16 ranks are put together.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mellum/test/unit/ -v
"""

import contextlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_mellum_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mellum_test_utils")

# The module name under which the loader registers ``src/``. ``mock.patch``
# needs it as a string, and so does the ``__module__`` check.
_SRC = _local_src.SRC_PACKAGE
_SRC_MODEL = f"{_SRC}.model"
_PARALLEL_STATE = "vllm_neuron.parallel.neuron_parallel_state"

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = utils.ARCHITECTURE
DEVICE_TP = utils.DEVICE_TP


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _group(world_size: int, rank: int) -> MagicMock:
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    return group


@contextlib.contextmanager
def _fake_parallel(world_size: int, rank: int, ep: bool = True):
    """Give the model a TP group, and an EP layout, without a process group.

    With ``ep``, the experts are split over all ``world_size`` ranks (pure
    EP, the layout of ``--enable-expert-parallel``), and the expert TP group
    has one rank.
    """
    tp_group = _group(world_size, rank)
    vllm_config = MagicMock()
    vllm_config.parallel_config.enable_expert_parallel = ep
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.cache_config.cache_dtype = "auto"
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_MODEL}.get_tp_group", return_value=tp_group))
        stack.enter_context(
            patch("vllm.config.get_current_vllm_config", return_value=vllm_config)
        )
        stack.enter_context(
            patch(f"{_PARALLEL_STATE}.get_neuron_mlp_tp_group", return_value=tp_group)
        )
        stack.enter_context(
            patch(f"{_PARALLEL_STATE}.get_neuron_ep_degree", return_value=world_size)
        )
        stack.enter_context(
            patch(f"{_PARALLEL_STATE}.get_neuron_ep_rank", return_value=rank)
        )
        stack.enter_context(
            patch(
                f"{_PARALLEL_STATE}.get_neuron_ep_tp_group", return_value=_group(1, 0)
            )
        )
        if world_size > 1:
            stack.enter_context(
                patch("torch.distributed.is_initialized", return_value=True)
            )
            stack.enter_context(
                patch("torch.distributed.get_world_size", return_value=world_size)
            )
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield tp_group


class _TensorSlice:
    """Minimal ``PySafeSlice`` stand-in over a torch tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def get_shape(self):
        return list(self._t.shape)

    def __getitem__(self, idx):
        return self._t[idx]


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml installs src/ as mellum_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"mellum_neuron": "mellum_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {
            "mellum_neuron": "src",
            "mellum_neuron.kernels": "src/kernels",
        }
        assert setuptools_cfg["packages"] == ["mellum_neuron", "mellum_neuron.kernels"]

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
            assert entry.module_name == "mellum_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = _local_src.load().MellumForCausalLM
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_vllm_maps_the_architecture_to_its_transformers_backend(self):
        """Without this folder, vLLM serves the architecture with its Transformers backend.

        The README says that the install replaces that entry.
        """
        from vllm.model_executor.models.registry import _VLLM_MODELS

        assert _VLLM_MODELS[ARCHITECTURE] == (
            "transformers",
            "TransformersMoEForCausalLM",
        )


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def test_pinned_config_maps_all_fields(self, tmp_path):
        """config.json (a dict, a file path or a transformers config) maps fully."""
        MellumConfig = _local_src.load("config").MellumConfig

        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(utils.PINNED_CONFIG))
        for source in (
            dict(utils.PINNED_CONFIG),
            str(config_file),
            utils.hf_config(),
        ):
            cfg = MellumConfig.from_configs(source)
            assert cfg.vocab_size == 98304
            assert cfg.hidden_size == 2304
            assert cfg.num_hidden_layers == 28
            assert cfg.num_attention_heads == 32
            assert cfg.num_key_value_heads == 4
            assert cfg.head_dim == 128
            assert cfg.max_position_embeddings == 131072
            assert cfg.rms_norm_eps == 1e-6
            assert cfg.tie_word_embeddings is False
            assert cfg.num_experts == 64
            assert cfg.num_experts_per_tok == 8
            assert cfg.moe_intermediate_size == 896
            assert cfg.norm_topk_prob is True
            assert cfg.sliding_window == 1024
            assert cfg.layer_types == utils.PINNED_CONFIG["layer_types"]
            assert cfg.full_rope_parameters == {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 16.0,
                "original_max_position_embeddings": 8192,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.2772588722239782,
            }
            assert cfg.sliding_rope_parameters == {
                "rope_type": "default",
                "rope_theta": 500000.0,
            }
            assert cfg.layer_sliding_window(0) == 1024
            assert cfg.layer_sliding_window(3) is None
            assert cfg.first_layer_of_type("full_attention") == 3

    def test_transformers_config_keeps_the_expert_count(self):
        """The transformers config stores num_experts as num_local_experts.

        A config with 8 experts must give 8 experts, not the 64 of the
        dataclass default.
        """
        MellumConfig = _local_src.load("config").MellumConfig

        hf = utils.hf_config(num_experts=8)
        assert "num_experts" not in hf.to_dict()
        assert hf.to_dict()["num_local_experts"] == 8
        assert MellumConfig.from_configs(hf).num_experts == 8

    def test_factory_accepts_pinned_config(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").MellumForCausalLM

        Factory._validate_config(utils.hf_config(), None)
        Factory._validate_config(dict(utils.PINNED_CONFIG), NeuronConfig())
        Factory._validate_config(utils.hf_config(), NeuronConfig(quantization="bf16"))

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"dtype": "float32"}, "bfloat16"),
            ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
            ({"tie_word_embeddings": True}, "tie_word_embeddings"),
            ({"attention_bias": True}, "attention_bias"),
            ({"hidden_act": "gelu"}, "hidden_act"),
            ({"norm_topk_prob": False}, "norm_topk_prob"),
            ({"use_sliding_window": False}, "use_sliding_window"),
            ({"layer_types": ["full_attention"] * 27}, "layer_types length"),
            (
                {"layer_types": ["chunked_attention"] + ["full_attention"] * 27},
                "chunked_attention",
            ),
            ({"mlp_layer_types": ["dense"] + ["sparse"] * 27}, "sparse MLP"),
            (
                {
                    "rope_parameters": {
                        "full_attention": {"rope_type": "linear", "factor": 2.0},
                        "sliding_attention": {"rope_type": "default"},
                    }
                },
                "linear",
            ),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, match):
        Factory = _local_src.load("factory").MellumForCausalLM

        cfg = dict(utils.PINNED_CONFIG)
        cfg.update(override)
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(cfg, None)

    def test_factory_rejects_weight_quantization(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").MellumForCausalLM
        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(
                utils.hf_config(), NeuronConfig(quantization="mxfp8")
            )

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A prompt split over prefill steps needs segmented prefill."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        check = _local_src.load("factory").MellumForCausalLM._validate_prefill_config
        # One prefill step holds the whole context.
        check(NeuronConfig(), max_num_batched_tokens=2048, max_model_len=2048)
        check(None, max_num_batched_tokens=2048, max_model_len=2048)
        # Segmented prefill reads the earlier tokens from the KV cache.
        check(
            NeuronConfig(kv_segment_size_buckets=[1024]),
            max_num_batched_tokens=1024,
            max_model_len=4096,
        )
        with pytest.raises(ValueError, match="segmented prefill"):
            check(NeuronConfig(), max_num_batched_tokens=1024, max_model_len=2048)
        with pytest.raises(ValueError, match="segmented prefill"):
            check(None, max_num_batched_tokens=2048, max_model_len=4096)


# =============================================================================
# 3. Construction at the device geometry (TP 16, EP 16, meta device)
# =============================================================================


class TestTP16Construction:
    @pytest.mark.parametrize("rank", [0, DEVICE_TP - 1])
    def test_tp16_shapes_and_checkpoint_coverage(self, rank):
        Factory = _local_src.load("factory").MellumForCausalLM
        model_module = _local_src.load("model")
        Impl = model_module.MellumForCausalLM

        with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
            model = Factory.from_configs(utils.hf_config(), None)
        assert type(model) is Impl
        assert type(model).__module__ == _SRC_MODEL

        H, I, V, Dh, E = 2304, 896, 98304, 128, 64  # noqa: E741
        # 32 Q heads and 4 KV heads: TP 16 gives 2 Q heads and 1 KV head per
        # rank, and each KV head is replicated on 4 ranks.
        q_per_rank = 2 * Dh
        kv_per_rank = 1 * Dh

        attn = model.model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == 2
        assert attn.num_key_value_heads_per_rank == 1
        assert attn.num_kv_replicas == 4
        assert tuple(attn.qkv_proj_weight.shape) == (H, q_per_rank + 2 * kv_per_rank)
        assert tuple(attn.o_proj_weight.shape) == (q_per_rank, H)
        assert tuple(attn.q_norm.weight.shape) == (Dh,)
        assert tuple(attn.k_norm.weight.shape) == (Dh,)
        assert attn.sliding_window == 1024
        assert model.model.layers[3].self_attn.sliding_window is None

        # Expert parallelism over the 16 ranks: 4 complete experts per rank.
        mlp = model.model.layers[0].mlp
        assert mlp.ep_degree == DEVICE_TP
        assert mlp.num_local_experts == E // DEVICE_TP
        assert mlp.intermediate_size_per_rank == I
        assert tuple(mlp.router_weight.shape) == (E, H)
        assert tuple(mlp.gate_up_proj_weight.shape) == (E // DEVICE_TP, H, 2 * I)
        assert tuple(mlp.down_proj_weight.shape) == (E // DEVICE_TP, I, H)
        assert mlp.prefill_hidden_size == 3072

        assert tuple(model.model.embed_tokens.weight.shape) == (V // DEVICE_TP, H)
        assert tuple(model.lm_head.weight.shape) == (V // DEVICE_TP, H)

        # Every parameter has a mapping, and every mapping names a parameter.
        mappings = model_module.mellum_weight_mappings(28, E)
        param_names = {n for n, _ in model.named_parameters()}
        assert set(mappings) == param_names

        # The mapped checkpoint keys are exactly the published checkpoint keys.
        mapped_keys = set()
        for v in mappings.values():
            mapped_keys |= set(v) if isinstance(v, list) else {v}
        expected = utils.checkpoint_keys(28, E)
        assert len(expected) == utils.NUM_CHECKPOINT_KEYS
        assert mapped_keys == expected

        kv_spec = model.get_kv_spec()
        assert len(kv_spec.layers) == 28
        for i, layer in enumerate(kv_spec.layers):
            assert layer.num_kv_heads == 1
            assert layer.head_size == Dh
            expected_window = None if i % 4 == 3 else 1024
            assert layer.sliding_window_size == expected_window

    @pytest.mark.parametrize("world_size", [3, 64])
    def test_tp_degree_that_does_not_divide_the_heads_raises(self, world_size):
        Factory = _local_src.load("factory").MellumForCausalLM

        with _fake_parallel(world_size, 0), torch.device("meta"):
            with pytest.raises(ValueError, match="does not divide"):
                Factory.from_configs(utils.hf_config(), None)

    def test_ep_degree_that_does_not_divide_the_experts_raises(self):
        """TP 32 divides the 32 Q heads, but EP 32 does not divide 48 experts."""
        Factory = _local_src.load("factory").MellumForCausalLM

        with _fake_parallel(32, 0), torch.device("meta"):
            with pytest.raises(ValueError, match="num_experts"):
                Factory.from_configs(utils.hf_config(num_experts=48), None)


# =============================================================================
# 4. Weight loaders at TP 16 and EP 16
# =============================================================================


class TestLoaders:
    def test_qkv_shards_reconstruct_checkpoint_with_kv_replicas(self):
        """Each rank gets its 2 Q heads and the 1 KV head of its replica group."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, Dh = 64, 8
        q = torch.randn(32 * Dh, H)
        k = torch.randn(4 * Dh, H)
        v = torch.randn(4 * Dh, H)
        cfg = _local_src.load("config").MellumConfig.from_configs(
            dict(utils.PINNED_CONFIG, hidden_size=H, head_dim=Dh)
        )
        for rank in range(DEVICE_TP):
            with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
                attn = _local_src.load("model").MellumAttention(cfg, layer_idx=0)
            loader = get_weight_loader(attn.qkv_proj_weight)
            shard = loader.load([_TensorSlice(t) for t in (q, k, v)], rank)
            assert tuple(shard.shape) == (H, 4 * Dh)
            q_heads = slice(2 * rank * Dh, (2 * rank + 2) * Dh)
            kv_head = slice((rank // 4) * Dh, (rank // 4 + 1) * Dh)
            torch.testing.assert_close(shard[:, : 2 * Dh], q[q_heads].T, rtol=0, atol=0)
            torch.testing.assert_close(
                shard[:, 2 * Dh : 3 * Dh], k[kv_head].T, rtol=0, atol=0
            )
            torch.testing.assert_close(shard[:, 3 * Dh :], v[kv_head].T, rtol=0, atol=0)

    def test_o_proj_shards_reconstruct_checkpoint(self):
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, Dh = 64, 8
        o = torch.randn(H, 32 * Dh)
        cfg = _local_src.load("config").MellumConfig.from_configs(
            dict(utils.PINNED_CONFIG, hidden_size=H, head_dim=Dh)
        )
        shards = []
        for rank in range(DEVICE_TP):
            with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
                attn = _local_src.load("model").MellumAttention(cfg, layer_idx=0)
            loader = get_weight_loader(attn.o_proj_weight)
            shards.append(loader.load([_TensorSlice(o)], rank))
        torch.testing.assert_close(torch.cat(shards, dim=0), o.T, rtol=0, atol=0)

    def test_expert_shards_select_the_local_experts(self):
        """EP 16: rank r loads experts 4r..4r+3, fused as [E_L, H, gate | up]."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        E, H, I = 64, 32, 16  # noqa: E741
        cfg = _local_src.load("config").MellumConfig.from_configs(
            dict(utils.PINNED_CONFIG, hidden_size=H, moe_intermediate_size=I)
        )
        gate = [torch.randn(I, H) for _ in range(E)]
        up = [torch.randn(I, H) for _ in range(E)]
        down = [torch.randn(H, I) for _ in range(E)]
        for rank in (0, 5, DEVICE_TP - 1):
            with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
                moe = _local_src.load("model").MellumSparseMoeBlock(cfg)
            gate_up = get_weight_loader(moe.gate_up_proj_weight).load(
                [_TensorSlice(t) for t in gate + up], rank
            )
            down_w = get_weight_loader(moe.down_proj_weight).load(
                [_TensorSlice(t) for t in down], rank
            )
            assert tuple(gate_up.shape) == (4, H, 2 * I)
            assert tuple(down_w.shape) == (4, I, H)
            for local in range(4):
                e = 4 * rank + local
                torch.testing.assert_close(
                    gate_up[local, :, :I], gate[e].T, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    gate_up[local, :, I:], up[e].T, rtol=0, atol=0
                )
                torch.testing.assert_close(down_w[local], down[e].T, rtol=0, atol=0)

    def test_expert_shards_without_ep_split_the_intermediate(self):
        """Without EP, each of 2 ranks holds all experts and half of I."""
        E, H, I, tp = 4, 32, 16, 2  # noqa: E741
        model = _local_src.load("model")
        gate = [torch.randn(I, H) for _ in range(E)]
        up = [torch.randn(I, H) for _ in range(E)]
        down = [torch.randn(H, I) for _ in range(E)]
        gate_up_parts, down_parts = [], []
        for rank in range(tp):
            gate_up_parts.append(
                model._expert_gate_up_loader(I // tp, tp, rank).load(
                    [_TensorSlice(t) for t in gate + up], rank
                )
            )
            down_parts.append(
                model._expert_down_loader(I // tp, tp, rank).load(
                    [_TensorSlice(t) for t in down], rank
                )
            )
        for e in range(E):
            full_gate = torch.cat([p[e, :, : I // tp] for p in gate_up_parts], dim=-1)
            full_up = torch.cat([p[e, :, I // tp :] for p in gate_up_parts], dim=-1)
            full_down = torch.cat([p[e] for p in down_parts], dim=0)
            torch.testing.assert_close(full_gate, gate[e].T, rtol=0, atol=0)
            torch.testing.assert_close(full_up, up[e].T, rtol=0, atol=0)
            torch.testing.assert_close(full_down, down[e].T, rtol=0, atol=0)
