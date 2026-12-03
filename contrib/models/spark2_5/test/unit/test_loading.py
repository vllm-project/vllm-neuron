# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the registration, the configs, the factory and the weight loaders.

These tests build the model on the meta device at the device geometry (TP 2)
with a mocked TP group, so they need no process group, no checkpoint and no
download. The configs come from ``spark2_5_test_utils.PINNED_CONFIG``, the
``config.json`` of the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/spark2_5/test/unit/test_loading.py -v
"""

import contextlib
import copy
import json
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

import spark2_5_test_utils as utils
from _local_src import SRC_PACKAGE_NAME, src_module, src_package

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = utils.ARCHITECTURE
# The TP degree of the device test: 16 Q heads and 4 KV heads give 8 Q heads
# and 2 KV heads on each rank.
DEVICE_TP = 2


def _hf_config(**overrides):
    """Return the ``Spark2_5HFConfig`` of the pinned config, with overrides."""
    hf_config_module = src_module("hf_config")
    config = copy.deepcopy(utils.PINNED_CONFIG)
    config.update(overrides)
    return hf_config_module.Spark2_5HFConfig.from_dict(config)


def _group(world_size: int, rank: int) -> MagicMock:
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    return group


@contextlib.contextmanager
def _fake_parallel(world_size: int, rank: int):
    """Give the model a TP group without a process group."""
    tp_group = _group(world_size, rank)
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch(f"{SRC_PACKAGE_NAME}.model.get_tp_group", return_value=tp_group)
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
        """pyproject.toml installs src/ as spark2_5_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"spark2_5_neuron": "spark2_5_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {"spark2_5_neuron": "src"}
        assert setuptools_cfg["packages"] == ["spark2_5_neuron"]

    def test_plugin_registers_lazy_factory_and_config(self):
        """register() adds the lazy factory and the config class; a second call is safe."""
        from transformers import AutoConfig
        from vllm import ModelRegistry

        register = src_module("plugin").register
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            register()
            register()
            entry = ModelRegistry.models[ARCHITECTURE]
            assert type(entry).__name__ == "_LazyRegisteredModel"
            assert entry.module_name == "spark2_5_neuron.factory"
            assert entry.class_name == ARCHITECTURE
            config = AutoConfig.for_model("spark2_5")
            assert type(config) is src_module("hf_config").Spark2_5HFConfig
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous
            else:
                ModelRegistry.models.pop(ARCHITECTURE, None)

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = getattr(src_package(), ARCHITECTURE)
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous
            else:
                ModelRegistry.models.pop(ARCHITECTURE, None)


# =============================================================================
# 2. HF config class
# =============================================================================


class TestHFConfig:
    def test_autoconfig_parses_the_pinned_config(self, tmp_path):
        """With the class registered, AutoConfig parses config.json without remote code.

        The directory has the checkpoint's ``auto_map`` but no
        ``configuration_spark.py``, so a remote-code load would fail. The
        registered class wins with and without ``trust_remote_code``.
        """
        from transformers import AutoConfig

        src_module("hf_config").register_hf_config()
        Spark2_5HFConfig = src_module("hf_config").Spark2_5HFConfig
        with open(tmp_path / "config.json", "w") as f:
            json.dump(utils.PINNED_CONFIG, f)

        for trust_remote_code in (False, True):
            config = AutoConfig.from_pretrained(
                str(tmp_path), trust_remote_code=trust_remote_code
            )
            assert type(config) is Spark2_5HFConfig
            assert config.rope_parameters == {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000,
                    "partial_rotary_factor": 1.0,
                },
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 5000000,
                    "partial_rotary_factor": 0.25,
                },
            }
            assert config.layer_types == utils.PINNED_CONFIG["layer_types"]
            assert config.sliding_window == 512
            assert config.head_dim == 256
            assert config.num_key_value_heads == 4
            assert config.tie_word_embeddings is True
            assert config.headwise_attn_output_gate is True
            assert config.get_rope_theta("full_attention") == 5e6
            assert config.get_partial_rotary_factor("full_attention") == 0.25

    def test_flat_rope_parameters_apply_to_both_layer_types(self):
        """A flat RoPE dict is copied to each layer type."""
        config = _hf_config(rope_parameters={"rope_theta": 20000.0})
        for layer_type in ("sliding_attention", "full_attention"):
            assert config.rope_parameters[layer_type]["rope_theta"] == 20000.0
            assert config.rope_parameters[layer_type]["partial_rotary_factor"] == 1.0

    def test_config_round_trips_through_to_dict(self):
        """to_dict() and from_dict() keep the per-layer-type RoPE dict."""
        Spark2_5HFConfig = src_module("hf_config").Spark2_5HFConfig
        config = _hf_config()
        again = Spark2_5HFConfig.from_dict(config.to_dict())
        assert again.rope_parameters == config.rope_parameters
        assert again.layer_types == config.layer_types


# =============================================================================
# 3. src config and factory validation
# =============================================================================


class TestConfigAndFactory:
    def test_src_config_maps_the_pinned_config(self):
        Spark2_5Config = src_module("config").Spark2_5Config
        config = Spark2_5Config.from_configs(_hf_config())
        assert config.num_hidden_layers == 36
        assert config.head_dim == 256
        assert config.torch_dtype == torch.bfloat16
        assert config.sliding_window == 512
        assert [config.is_sliding(i) for i in range(8)] == [True] * 3 + [False] + [
            True
        ] * 3 + [False]
        assert sum(not config.is_sliding(i) for i in range(36)) == 9
        assert config.get_rope_dim("full_attention") == 64
        assert config.get_rope_dim("sliding_attention") == 256
        assert config.get_rope_theta("full_attention") == 5e6
        assert config.get_rope_theta("sliding_attention") == 1e4

    def test_src_config_rejects_a_flat_rope_dict(self):
        Spark2_5Config = src_module("config").Spark2_5Config
        with pytest.raises(ValueError, match="no entry for a layer type"):
            Spark2_5Config.from_configs(
                dict(utils.PINNED_CONFIG, rope_parameters={"rope_theta": 1e4})
            )

    def test_factory_accepts_pinned_config(self):
        Factory = getattr(src_package(), ARCHITECTURE)
        Factory._validate_config(_hf_config(), None)
        Factory._validate_tensor_parallel(utils.PINNED_CONFIG, DEVICE_TP)

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"dtype": "float16"}, "bfloat16 only"),
            ({"hidden_act": "silu"}, "hidden_act"),
            ({"gate_attn_act_mode": "silu"}, "gate_attn_act_mode"),
            ({"headwise_attn_output_gate": False}, "headwise_attn_output_gate"),
            ({"attention_bias": True}, "attention_bias"),
            ({"mlp_bias": True}, "mlp_bias"),
            ({"tie_word_embeddings": False}, "tie_word_embeddings"),
            ({"layer_types": ["full_attention"] * 35}, "layer_types has 35"),
            (
                {"layer_types": ["chunked_attention"] * 36},
                "unsupported values",
            ),
            ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
            (
                {
                    "rope_parameters": {
                        "full_attention": {"rope_type": "linear", "factor": 2.0},
                        "sliding_attention": {"rope_theta": 1e4},
                    }
                },
                "default RoPE only",
            ),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, match):
        Factory = getattr(src_package(), ARCHITECTURE)
        config = dict(utils.PINNED_CONFIG, **override)
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(config, None)

    def test_factory_rejects_weight_quantization(self):
        Factory = getattr(src_package(), ARCHITECTURE)
        neuron_config = MagicMock()
        neuron_config.quantization = "fp8"
        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(utils.PINNED_CONFIG, neuron_config)

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A token budget below the model length needs kv_segment_size_buckets."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = getattr(src_package(), ARCHITECTURE)
        with pytest.raises(ValueError, match="needs segmented prefill"):
            Factory._validate_prefill_config(None, 1024, 2048)
        Factory._validate_prefill_config(None, 2048, 2048)
        segmented = NeuronConfig(kv_segment_size_buckets=[1024])
        Factory._validate_prefill_config(segmented, 1024, 2048)

    @pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
    def test_tensor_parallel_degrees_that_divide_the_model(self, tp):
        Factory = getattr(src_package(), ARCHITECTURE)
        Factory._validate_tensor_parallel(utils.PINNED_CONFIG, tp)

    @pytest.mark.parametrize("tp", [3, 6, 32])
    def test_tensor_parallel_degrees_that_do_not_divide_the_model(self, tp):
        Factory = getattr(src_package(), ARCHITECTURE)
        with pytest.raises(ValueError, match="tensor parallel size"):
            Factory._validate_tensor_parallel(utils.PINNED_CONFIG, tp)


# =============================================================================
# 4. Construction at the device geometry (TP 2, meta device)
# =============================================================================


class TestTP2Construction:
    @pytest.mark.parametrize("rank", [0, 1])
    def test_tp2_shapes_and_checkpoint_coverage(self, rank):
        Factory = getattr(src_package(), ARCHITECTURE)
        model_module = src_module("model")
        Impl = model_module.Spark2_5ForCausalLM

        with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
            model = Factory.from_configs(_hf_config(), None)
        assert type(model) is Impl

        H, I, V, D = 2560, 10240, 131072, 256  # noqa: E741
        attn = model.model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == 8
        assert attn.num_key_value_heads_per_rank == 2
        assert attn.num_kv_replicas == 1
        assert tuple(attn.qkv_proj_weight.shape) == (H, 8 * D + 2 * 2 * D)
        assert tuple(attn.g_proj_weight.shape) == (
            H,
            model_module.GATE_PROJ_PADDED_COLS,
        )
        assert tuple(attn.o_proj_weight.shape) == (8 * D, H)
        assert attn.sliding_window == 512
        assert model.model.layers[3].self_attn.sliding_window is None

        mlp = model.model.layers[0].mlp
        assert mlp.intermediate_size_per_rank == I // DEVICE_TP
        assert mlp.num_prefill_chunks == 2
        assert mlp.prefill_chunk_size == 2560

        assert tuple(model.model.embedding.weight.shape) == (V // DEVICE_TP, H)
        assert tuple(model.lm_head.weight.shape) == (V // DEVICE_TP, H)
        assert model.lm_head.weight.dtype == torch.bfloat16

        # Every parameter has a mapping, and the mapped keys are exactly the
        # keys of the published checkpoint.
        mappings = model.checkpoint_mappings()
        param_names = {n for n, _ in model.named_parameters()}
        assert set(mappings) == param_names
        assert set(mappings.values()) == utils.checkpoint_keys(36)
        assert mappings["lm_head.weight"] == "model.embedding.weight"

        kv_spec = model.get_kv_spec()
        assert len(kv_spec.layers) == 36
        for i, layer in enumerate(kv_spec.layers):
            assert layer.num_kv_heads == 2
            assert layer.head_size == D
            assert layer.sliding_window_size == (None if i % 4 == 3 else 512)

    def test_rotary_embedding_has_one_entry_for_each_layer_type(self):
        model_module = src_module("model")
        config = src_module("config").Spark2_5Config.from_configs(_hf_config())
        rope = model_module.Spark2_5RotaryEmbedding(config)
        cos_sin = rope(torch.arange(5))
        assert cos_sin["full_attention"][0].shape == (5, 64)
        assert cos_sin["sliding_attention"][0].shape == (5, 256)


# =============================================================================
# 5. Weight loaders at TP 2
# =============================================================================


class TestLoaders:
    def _attention(self, rank: int, world_size: int = DEVICE_TP, **overrides):
        config = src_module("config").Spark2_5Config.from_configs(
            dict(utils.PINNED_CONFIG, **overrides)
        )
        with _fake_parallel(world_size, rank), torch.device("meta"):
            return src_module("model").Spark2_5Attention(config, layer_idx=0)

    def test_fused_qkv_shards_reconstruct_checkpoint(self):
        """Each rank gets its 8 Q heads, its 2 K heads and its 2 V heads."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, D = 64, 8
        qkv = torch.randn((16 + 2 * 4) * D, H)
        q, k, v = qkv[: 16 * D], qkv[16 * D : 20 * D], qkv[20 * D :]
        for rank in range(DEVICE_TP):
            attn = self._attention(rank, hidden_size=H, head_dim=D)
            loader = get_weight_loader(attn.qkv_proj_weight)
            shard = loader.load([_TensorSlice(qkv)], rank)
            assert tuple(shard.shape) == (H, (8 + 4) * D)
            q_rows = slice(8 * rank * D, 8 * (rank + 1) * D)
            kv_rows = slice(2 * rank * D, 2 * (rank + 1) * D)
            torch.testing.assert_close(shard[:, : 8 * D], q[q_rows].T, rtol=0, atol=0)
            torch.testing.assert_close(
                shard[:, 8 * D : 10 * D], k[kv_rows].T, rtol=0, atol=0
            )
            torch.testing.assert_close(shard[:, 10 * D :], v[kv_rows].T, rtol=0, atol=0)

    def test_fused_qkv_shards_replicate_kv_heads_at_tp8(self):
        """TP 8: two ranks share each of the 4 KV heads."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, D = 64, 8
        qkv = torch.randn((16 + 2 * 4) * D, H)
        k = qkv[16 * D : 20 * D]
        for rank in range(8):
            attn = self._attention(rank, world_size=8, hidden_size=H, head_dim=D)
            assert attn.num_kv_replicas == 2
            shard = get_weight_loader(attn.qkv_proj_weight).load(
                [_TensorSlice(qkv)], rank
            )
            kv_head = slice((rank // 2) * D, (rank // 2 + 1) * D)
            torch.testing.assert_close(
                shard[:, 2 * D : 3 * D], k[kv_head].T, rtol=0, atol=0
            )

    def test_gate_shards_are_zero_padded(self):
        """g_proj: 8 gate columns for each rank, zero-padded to 128 columns."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H = 64
        g = torch.randn(16, H)
        padded = src_module("model").GATE_PROJ_PADDED_COLS
        for rank in range(DEVICE_TP):
            attn = self._attention(rank, hidden_size=H, head_dim=8)
            shard = get_weight_loader(attn.g_proj_weight).load([_TensorSlice(g)], rank)
            assert tuple(shard.shape) == (H, padded)
            torch.testing.assert_close(
                shard[:, :8], g[8 * rank : 8 * (rank + 1)].T, rtol=0, atol=0
            )
            assert torch.count_nonzero(shard[:, 8:]) == 0

    def test_o_proj_shards_reconstruct_checkpoint(self):
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, D = 64, 8
        o = torch.randn(H, 16 * D)
        shards = []
        for rank in range(DEVICE_TP):
            attn = self._attention(rank, hidden_size=H, head_dim=D)
            loader = get_weight_loader(attn.o_proj_weight)
            shards.append(loader.load([_TensorSlice(o)], rank))
        torch.testing.assert_close(torch.cat(shards, dim=0), o.T, rtol=0, atol=0)

    def test_mlp_shards_reconstruct_checkpoint(self):
        from vllm_neuron.utils.weight_loader import get_weight_loader

        H, I = 64, 32  # noqa: E741
        config = src_module("config").Spark2_5Config.from_configs(
            dict(utils.PINNED_CONFIG, hidden_size=H, intermediate_size=I)
        )
        gate, down = torch.randn(I, H), torch.randn(H, I)
        gate_shards, down_shards = [], []
        for rank in range(DEVICE_TP):
            with _fake_parallel(DEVICE_TP, rank), torch.device("meta"):
                mlp = src_module("model").Spark2_5MLP(config)
            gate_shards.append(
                get_weight_loader(mlp.gate_proj_weight).load([_TensorSlice(gate)], rank)
            )
            down_shards.append(
                get_weight_loader(mlp.down_proj_weight).load([_TensorSlice(down)], rank)
            )
        torch.testing.assert_close(
            torch.cat(gate_shards, dim=1), gate.T, rtol=0, atol=0
        )
        torch.testing.assert_close(
            torch.cat(down_shards, dim=0), down.T, rtol=0, atol=0
        )
