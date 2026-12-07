# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the registration, the configs and the TP 32 geometry of GLM-4.5 MoE.

These tests need no Neuron device and no GLM-4.5-Air weights.

1. Registration: the ``vllm.general_plugins`` entry point, the lazy
   ``register()``, and the architecture resolving to the factory.
2. Config and factory: the published ``config.json`` of GLM-4.5-Air maps to
   the config, from a dict, a file and a transformers config. The factory
   accepts it at TP 8, 16 and 32 only, and rejects GLM-4.7 (QK-norm), a
   quantized or non-BF16 checkpoint, and other unsupported configs. It also
   rejects a chunked prefill without segmented prefill.
3. Device geometry: the full 46-layer model of one rank at TP 32, built on the
   meta device. The test checks the shapes, the KV spec, the weights for each
   rank, and that the weight mappings of the 32 ranks cover the tensor names of
   the published checkpoint at the pinned revision without the MTP layer.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm4_moe/test/unit/test_loading.py -v
"""

import contextlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_glm4_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_test_utils")
config_module = _local_src.src_module("config")
factory_module = _local_src.src_module("factory")
model_module = _local_src.src_module("model")

_SRC = _local_src.SRC_PACKAGE_NAME
FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = utils.ARCHITECTURE
DEVICE_TP = utils.DEVICE_TP
Factory = factory_module.Glm4MoeForCausalLM
Glm4MoeConfig = config_module.Glm4MoeConfig


@contextlib.contextmanager
def _fake_tp(world_size: int, rank: int):
    """Give the model a TP group of ``world_size`` without a process group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(model_module, "get_tp_group", return_value=group)
        )
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=world_size)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield group


def _factory_tp(world_size: int):
    """Patch the TP group that the factory reads."""
    return patch(
        "vllm.distributed.parallel_state.get_tp_group",
        return_value=SimpleNamespace(world_size=world_size),
    )


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml installs src/ as glm4_moe_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"glm4_moe_neuron": "glm4_moe_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {"glm4_moe_neuron": "src"}
        assert setuptools_cfg["packages"] == ["glm4_moe_neuron"]
        assert project["project"]["requires-python"] == ">=3.11"

    def test_plugin_registers_lazy_factory(self):
        """register() adds the lazy factory entry, and a second call is safe."""
        from vllm import ModelRegistry

        plugin = _local_src.src_module("plugin")
        assert plugin.ARCHITECTURE == ARCHITECTURE
        assert utils.PUBLISHED_CONFIG["architectures"] == [ARCHITECTURE]
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            plugin.register()
            plugin.register()
            entry = ModelRegistry.models[ARCHITECTURE]
            assert type(entry).__name__ == "_LazyRegisteredModel"
            assert entry.module_name == "glm4_moe_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
            assert _local_src.src_package().Glm4MoeForCausalLM is Factory
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_vllm_ships_its_own_class(self):
        """Without this folder, vLLM maps the architecture to its own class.

        The README says that the install replaces that entry.
        """
        from vllm.model_executor.models.registry import _VLLM_MODELS

        assert _VLLM_MODELS[ARCHITECTURE] == ("glm4_moe", ARCHITECTURE)


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def _check(self, cfg):
        raw = utils.PUBLISHED_CONFIG
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "moe_intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "n_routed_experts",
            "num_experts_per_tok",
            "n_shared_experts",
            "first_k_dense_replace",
            "norm_topk_prob",
            "routed_scaling_factor",
            "attention_bias",
            "use_qk_norm",
            "tie_word_embeddings",
        ):
            assert getattr(cfg, field) == raw[field], field
        assert cfg.rope_theta == 1_000_000
        assert cfg.rope_scaling is None
        assert cfg.partial_rotary_factor == 0.5
        assert cfg.rotary_dim == 64
        assert cfg.torch_dtype == torch.bfloat16

    def test_from_dict(self):
        self._check(Glm4MoeConfig.from_configs(dict(utils.PUBLISHED_CONFIG), None))

    def test_from_file(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(utils.PUBLISHED_CONFIG))
        self._check(Glm4MoeConfig.from_configs(str(path), None))

    def test_from_transformers_config(self):
        """transformers >= 5 moves the RoPE settings into rope_parameters."""
        from transformers import Glm4MoeConfig as HFGlm4MoeConfig

        hf_config = HFGlm4MoeConfig(**utils.PUBLISHED_CONFIG)
        assert hf_config.rope_parameters["rope_theta"] == 1_000_000
        self._check(Glm4MoeConfig.from_configs(hf_config, None))

    def test_published_config_passes_validation(self):
        """GLM-4.5-Air builds at TP 8, 16 and 32 (the TP of the device test) only."""
        Factory._validate_config(dict(utils.PUBLISHED_CONFIG), None)
        supported = factory_module.supported_tensor_parallel_sizes(
            utils.PUBLISHED_CONFIG
        )
        assert supported == [8, 16, 32]
        assert DEVICE_TP in supported

    def test_padding_constant_matches_model(self):
        assert (
            factory_module.PADDED_Q_HEADS_PER_KV_GROUP
            == model_module.PADDED_Q_HEADS_PER_KV_GROUP
        )

    @pytest.mark.parametrize(
        "overrides, match",
        [
            (dict(utils.GLM_4_7_CONFIG), "use_qk_norm=True"),
            ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
            ({"torch_dtype": "float32"}, "only bfloat16"),
            ({"attention_bias": False}, "attention_bias=False"),
            ({"tie_word_embeddings": True}, "tie_word_embeddings=True"),
            ({"hidden_act": "gelu"}, "hidden_act='gelu'"),
            ({"n_group": 2, "topk_group": 2}, "n_group=2"),
            (
                {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
                "RoPE type 'yarn'",
            ),
            ({"num_attention_heads": 136}, "136 Q heads and 8 KV heads"),
        ],
    )
    def test_factory_rejects_unsupported_config(self, overrides, match):
        config = {**utils.PUBLISHED_CONFIG, **overrides}
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(config, None)

    def test_factory_rejects_neuron_quantization(self):
        neuron_config = SimpleNamespace(quantization="fp8")
        with pytest.raises(ValueError, match="quantization='fp8'"):
            Factory._validate_config(dict(utils.PUBLISHED_CONFIG), neuron_config)
        Factory._validate_config(
            dict(utils.PUBLISHED_CONFIG), SimpleNamespace(quantization="bf16")
        )

    @pytest.mark.parametrize("tp", [1, 2, 4, 12, 24, 64, 128])
    def test_factory_rejects_unsupported_tensor_parallel_size(self, tp):
        """TP 64 and 128 do not divide the 96 heads; TP < 8 has no KV head per rank."""
        with pytest.raises(ValueError, match=f"Tensor-parallel size {tp} is not"):
            Factory._validate_tensor_parallel_size(utils.PUBLISHED_CONFIG, tp)

    def test_from_configs_checks_tensor_parallel_size_before_build(self):
        """The factory refuses TP 64 before it imports and builds the model."""
        with (
            _factory_tp(64),
            pytest.raises(ValueError, match="Use one of \\[8, 16, 32\\]"),
        ):
            Factory.from_configs(dict(utils.PUBLISHED_CONFIG), None)

    def test_prefill_config_validation(self):
        """Without segmented prefill, a prompt must prefill in one step."""
        Factory._validate_prefill_config(None, 2048, 2048)
        Factory._validate_prefill_config(
            SimpleNamespace(kv_segment_size_buckets=None), 4096, 2048
        )
        Factory._validate_prefill_config(
            SimpleNamespace(kv_segment_size_buckets=[1024]), 1024, 4096
        )
        with pytest.raises(ValueError, match="needs segmented prefill"):
            Factory._validate_prefill_config(
                SimpleNamespace(kv_segment_size_buckets=None), 1000, 2048
            )
        with pytest.raises(ValueError, match="needs segmented prefill"):
            Factory._validate_prefill_config(None, 1024, 2048)

    def test_engine_config_validation(self):
        """The engine check reads the scheduler and model configs, if present."""
        Factory._validate_engine_config(None, None)
        Factory._validate_engine_config(None, SimpleNamespace(model_config=None))
        engine = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        )
        Factory._validate_engine_config(None, engine)
        engine.scheduler_config.max_num_batched_tokens = 512
        with pytest.raises(ValueError, match="max_num_batched_tokens=512"):
            Factory._validate_engine_config(None, engine)


# =============================================================================
# 3. Device geometry: one rank of the 46-layer model at TP 32 on meta
# =============================================================================


@pytest.fixture(scope="module")
def tp32_model():
    """The full 46-layer model of rank 5 at TP 32, built on the meta device."""
    cfg = Glm4MoeConfig.from_configs(dict(utils.PUBLISHED_CONFIG), None)
    with _fake_tp(DEVICE_TP, 5), torch.device("meta"):
        model = model_module.Glm4MoeForCausalLM(cfg)
    return model


class TestDeviceGeometry:
    def test_attention_shapes(self, tp32_model):
        """128 padded Q heads over 32 ranks: 4 slots and 1 KV head per rank."""
        attn = tp32_model.model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == 4
        assert attn.num_key_value_heads_per_rank == 1
        assert attn.qkv_proj_weight.shape == (4096, 4 * 128 + 2 * 128)
        assert attn.qkv_proj_bias.shape == (4 * 128 + 2 * 128,)
        assert attn.o_proj_weight.shape == (4 * 128, 4096)

    def test_mlp_shapes(self, tp32_model):
        dense = tp32_model.model.layers[0].mlp
        # ceil(10944 / 32) = 342 real channels, zero-padded to 384.
        assert dense.gate_proj_weight.shape == (4096, 384)
        assert dense.down_proj_weight.shape == (384, 4096)
        moe = tp32_model.model.layers[1].mlp
        assert moe.num_local_experts == 4
        assert moe.experts_gate_weight.shape == (4, 4096, 1408)
        assert moe.experts_down_weight.shape == (4, 1408, 4096)
        # 1408 / 32 = 44 shared channels, zero-padded to 128.
        assert moe.shared_gate_weight.shape == (4096, 128)
        assert moe.gate_weight.shape == (128, 4096)
        assert moe.gate_weight.dtype == torch.float32
        assert moe.e_score_correction_bias.dtype == torch.float32
        assert sum(layer.is_moe for layer in tp32_model.model.layers) == 45

    def test_lm_head_and_embedding_shapes(self, tp32_model):
        assert tp32_model.model.embed_tokens.weight.shape == (151552 // 32, 4096)
        assert tp32_model.lm_head.weight.shape == (151552 // 32, 4096)

    def test_weights_per_rank(self, tp32_model):
        """One rank holds 7.03 GB (6.55 GiB) of weights at TP 32.

        LNC 2 gives each rank 24 GiB of HBM, and LNC 1 gives 12 GiB.
        """
        total = sum(p.numel() * p.element_size() for p in tp32_model.parameters())
        assert total == 7_034_703_360

    def test_kv_spec(self, tp32_model):
        spec = tp32_model.get_kv_spec()
        assert len(spec.layers) == 46
        for i, layer in enumerate(spec.layers):
            assert layer.name == f"layers.{i}.self_attn"
            assert layer.num_kv_heads == 1
            assert layer.head_size == 128
            assert layer.dtype == torch.bfloat16
            assert layer.sliding_window_size is None

    def test_published_layout_is_pinned(self):
        """The key generator gives the names of the published index at the revision."""
        cfg = utils.PUBLISHED_CONFIG
        assert len(utils.published_checkpoint_keys(cfg, include_mtp=True)) == (
            utils.PUBLISHED_NUM_TENSORS
        )
        keys = utils.published_checkpoint_keys(cfg)
        assert len(keys) == utils.PUBLISHED_NUM_NON_MTP_TENSORS
        assert utils.keys_digest(keys) == utils.PUBLISHED_NON_MTP_KEYS_SHA256

    def test_weight_mappings_cover_the_checkpoint(self, tp32_model):
        """The 32 ranks together map every tensor of the checkpoint but the MTP layer.

        Each rank maps its 4 routed experts of each MoE layer, and every rank
        maps the replicated and the sharded tensors.
        """
        expected = utils.published_checkpoint_keys(utils.PUBLISHED_CONFIG)
        params = {name for name, _ in tp32_model.named_parameters()}
        mapped = set()
        for rank in range(DEVICE_TP):
            mappings = tp32_model.get_weight_mappings(rank)
            assert set(mappings) == params
            for keys in mappings.values():
                keys = keys if isinstance(keys, list) else [keys]
                unknown = [k for k in keys if k not in expected]
                assert not unknown, f"rank {rank} maps unknown keys: {unknown[:5]}"
                mapped.update(keys)
            experts = mappings["model.layers.1.mlp.experts_gate_weight"]
            assert experts == [
                f"model.layers.1.mlp.experts.{e}.gate_proj.weight"
                for e in range(4 * rank, 4 * rank + 4)
            ]
        assert mapped == expected
