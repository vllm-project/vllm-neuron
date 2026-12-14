# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Unit tests for the HunYuan-MoE-V1 registration, factory and config.

These tests use no checkpoint weights and no Neuron device. They check:
  - The registration contract: ``src/`` exports the factory, the factory
    satisfies vLLM's model protocol, and the plugin entry point in
    ``pyproject.toml`` registers it.
  - The ``hunyuan_v1_moe`` tokenizer mode: the plugin registers it, and it
    adds the BOS token that the checkpoint's tokenizer leaves out.
  - The factory routes to the BF16 implementation.
  - The factory rejects configurations that the implementation does not
    support: checkpoint features, parallel layouts, model lengths and a
    chunked prefill without segmented prefill.
  - The config parses the checkpoint's ``config.json`` (pre-v5
    ``rope_scaling`` and per-layer lists) and the ``transformers`` 5 config
    (``rope_parameters``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \
        contrib/models/hunyuan_v1_moe/test/unit/test_factory.py -v
"""

import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from _local_src import src_module, src_package
from hunyuan_moe_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_CONFIG,
    WORLD_SIZE,
    write_checkpoint_config,
    write_tiny_tokenizer,
)

pytestmark = [pytest.mark.fast]

_FOLDER = Path(__file__).resolve().parents[2]


def _factory():
    return src_module("factory").HunYuanMoEV1ForCausalLM


def _config_cls():
    return src_module("config").HunYuanMoEV1Config


@pytest.fixture(scope="module")
def hf_config(tmp_path_factory):
    """The checkpoint's config.json, parsed by the ``transformers`` 5 class."""
    from transformers import AutoConfig

    path = write_checkpoint_config(tmp_path_factory.mktemp("a13b_config"))
    return AutoConfig.from_pretrained(path)


def _config_dict(**overrides) -> dict:
    values = dict(CHECKPOINT_CONFIG)
    values.update(overrides)
    return values


def _vllm_config(
    tp=WORLD_SIZE,
    ep=True,
    dp=1,
    pp=1,
    max_model_len=2048,
    max_num_batched_tokens=2048,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            enable_expert_parallel=ep,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
        ),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )


def _neuron_config(**overrides):
    values = dict(quantization=None, ep_degree=1, kv_segment_size_buckets=None)
    values.update(overrides)
    return SimpleNamespace(**values)


class TestHunYuanMoERegistration:
    """The checkpoint's architecture string must reach this folder's factory.

    A contrib model is deliberately absent from the plugin's
    ``vllm_neuron.model.registry.get_models()``. It reaches vLLM through the
    ``vllm.general_plugins`` entry point of ``pyproject.toml`` (option 3 of
    ``contrib/README.md``) or through a ``ModelRegistry.register_model`` call in
    the user's own script (option 1). These tests check both paths.
    """

    def test_src_exports_factory(self):
        assert getattr(src_package(), ARCHITECTURE) is _factory()
        assert CHECKPOINT_CONFIG["architectures"] == [ARCHITECTURE]

    def test_factory_satisfies_vllm_model_protocol(self):
        """vLLM's front end rejects a class that fails these checks."""
        from vllm.model_executor.models.interfaces_base import (
            is_pooling_model,
            is_text_generation_model,
            is_vllm_model,
        )

        assert is_vllm_model(_factory())
        assert is_text_generation_model(_factory())
        assert not is_pooling_model(_factory())

    def test_registered_factory_is_text_generation_model(self, monkeypatch):
        from vllm import ModelRegistry

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        ModelRegistry.register_model(ARCHITECTURE, _factory())
        info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
        assert info.is_text_generation_model
        assert not info.is_pooling_model
        assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is _factory()

    def test_plugin_entry_point_registers_factory(self, monkeypatch):
        """``pyproject.toml`` and ``src/plugin.py`` must name the same package."""
        from vllm import ModelRegistry

        with open(_FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        package_dir = project["tool"]["setuptools"]["package-dir"]
        assert list(package_dir.values()) == ["src"]
        (package,) = package_dir
        assert package == "hunyuan_v1_moe_neuron"
        entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
        assert entry_points == {package: f"{package}.plugin:register"}

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        _isolate_tokenizer_registries(monkeypatch)
        plugin = src_module("plugin")
        plugin.register()
        plugin.register()  # idempotent
        registered = ModelRegistry.models[ARCHITECTURE]
        assert registered.module_name == f"{package}.factory"
        assert registered.class_name == ARCHITECTURE
        assert hasattr(src_module("factory"), registered.class_name)

    def test_factory_forward_delegates(self):
        """The factory's forward passes the call through to the implementation."""
        factory = _factory().__new__(_factory())
        torch.nn.Module.__init__(factory)
        impl = MagicMock(return_value="out")
        factory._model = impl
        ids = torch.tensor([1, 2])
        pos = torch.tensor([0, 1])
        assert factory(ids, pos, attn_metadata="meta") == "out"
        impl.assert_called_once_with(input_ids=ids, positions=pos, attn_metadata="meta")


def _isolate_tokenizer_registries(monkeypatch):
    """Give the test private copies of vLLM's tokenizer and renderer registries."""
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    monkeypatch.setattr(
        TokenizerRegistry, "tokenizers", dict(TokenizerRegistry.tokenizers)
    )
    monkeypatch.setattr(
        RENDERER_REGISTRY, "renderers", dict(RENDERER_REGISTRY.renderers)
    )


class TestHunYuanMoETokenizerMode:
    """The ``hunyuan_v1_moe`` tokenizer mode adds the BOS token.

    The checkpoint's tokenizer adds no special token, so a plain-text prompt
    reaches the model without ``<|startoftext|>``. The mode loads the same
    tokenizer with ``add_bos_token=True``.
    """

    def test_plugin_registers_tokenizer_mode(self, monkeypatch):
        from vllm import ModelRegistry
        from vllm.renderers.hf import HfRenderer
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry

        tokenizer = src_module("tokenizer")
        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        _isolate_tokenizer_registries(monkeypatch)
        src_module("plugin").register()
        src_module("plugin").register()  # idempotent

        mode = tokenizer.TOKENIZER_MODE
        assert mode == "hunyuan_v1_moe"
        assert (
            TokenizerRegistry.load_tokenizer_cls(mode)
            is tokenizer.HunYuanMoEV1Tokenizer
        )
        assert RENDERER_REGISTRY.load_renderer_cls(mode) is HfRenderer

    def test_mode_adds_bos_token(self, tmp_path, monkeypatch):
        """Only special-token encoding gets the BOS, as for completions vs chat."""
        from vllm.tokenizers.hf import CachedHfTokenizer
        from vllm.tokenizers.registry import get_tokenizer

        tokenizer = src_module("tokenizer")
        _isolate_tokenizer_registries(monkeypatch)
        tokenizer.register_tokenizer_mode()
        bos = write_tiny_tokenizer(tmp_path, vocab_size=16)

        plain = CachedHfTokenizer.from_pretrained(str(tmp_path))
        assert plain("w5 w6")["input_ids"] == [5, 6]

        with_bos = get_tokenizer(str(tmp_path), tokenizer_mode=tokenizer.TOKENIZER_MODE)
        assert with_bos("w5 w6")["input_ids"] == [bos, 5, 6]
        assert with_bos.encode("w5 w6", add_special_tokens=True) == [bos, 5, 6]
        assert with_bos("w5 w6", add_special_tokens=False)["input_ids"] == [5, 6]
        assert with_bos.decode([bos, 5, 6], skip_special_tokens=True) == "w5 w6"


class TestHunYuanMoEFactory:
    """Check the factory selection and the config validation."""

    @pytest.mark.parametrize("has_neuron_config", [True, False])
    def test_selects_bf16_implementation(self, hf_config, has_neuron_config):
        neuron_config = _neuron_config() if has_neuron_config else None

        with patch.object(
            src_module("model").HunYuanMoEV1ForCausalLM, "from_configs"
        ) as mock_impl:
            mock_impl.return_value = MagicMock()
            out = _factory().from_configs(hf_config, neuron_config)
            mock_impl.assert_called_once_with(hf_config, neuron_config)
            assert out is mock_impl.return_value

    def test_accepts_checkpoint_config_at_tp16_ep(self, hf_config):
        """The configuration of the integration test and the serve command."""
        _factory()._validate_config(hf_config, _neuron_config(), _vllm_config())

    def test_accepts_checkpoint_config_without_engine(self, hf_config):
        """Outside an engine (no vLLM config) only the model checks run."""
        _factory()._validate_config(hf_config, None, None)
        _factory()._validate_config(hf_config, None, SimpleNamespace())

    @pytest.mark.parametrize(
        "overrides, error, match",
        [
            ({"torch_dtype": "float16"}, ValueError, "bfloat16"),
            ({"use_cla": True}, NotImplementedError, "use_cla"),
            ({"use_mla": True}, NotImplementedError, "use_mla"),
            ({"attention_bias": True}, NotImplementedError, "attention_bias"),
            ({"mlp_bias": True}, NotImplementedError, "mlp_bias"),
            ({"use_qk_norm": False}, NotImplementedError, "use_qk_norm"),
            ({"use_mixed_mlp_moe": False}, NotImplementedError, "use_mixed_mlp_moe"),
            (
                {"quantization_config": {"quant_method": "fp8"}},
                NotImplementedError,
                "Quantized",
            ),
            ({"num_shared_expert": [2] * 32}, NotImplementedError, "num_shared_expert"),
            ({"moe_topk": [8] * 31 + [4]}, NotImplementedError, "moe_topk"),
            ({"moe_topk": [8] * 31}, ValueError, "moe_topk"),
            (
                {"rope_scaling": {"type": "yarn", "factor": 4.0}},
                NotImplementedError,
                "yarn",
            ),
            ({"rope_scaling": {"type": "dynamic"}}, NotImplementedError, "alpha"),
        ],
    )
    def test_rejects_unsupported_checkpoint(self, overrides, error, match):
        """Each override changes one field of the checkpoint's config.json."""
        with pytest.raises(error, match=match):
            _factory()._validate_config(_config_dict(**overrides), None, None)

    def test_rejects_float16_transformers_config(self, tmp_path):
        """The dtype check also reads the ``transformers`` 5 ``dtype`` field."""
        from transformers import AutoConfig

        path = write_checkpoint_config(tmp_path)
        cfg = AutoConfig.from_pretrained(path, dtype=torch.float16)
        with pytest.raises(ValueError, match="bfloat16"):
            _factory()._validate_config(cfg, None, None)

    def test_rejects_quantization(self, hf_config):
        with pytest.raises(ValueError, match="quantization"):
            _factory()._validate_config(
                hf_config, _neuron_config(quantization="fp8"), None
            )

    @pytest.mark.parametrize("tp, ep", [(16, True), (8, True), (16, False), (8, False)])
    def test_accepts_parallel_config(self, tp, ep):
        _factory()._validate_parallel_config(
            _config_cls()(), tp=tp, enable_expert_parallel=ep
        )

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            # 32 Q heads at TP 32: one Q head per rank, the decode kernel needs two.
            ({"tp": 32, "enable_expert_parallel": True}, ValueError, "even"),
            # 8 KV heads at TP 4: two KV heads per rank.
            ({"tp": 4, "enable_expert_parallel": True}, ValueError, "one KV head"),
            ({"tp": 2, "enable_expert_parallel": False}, ValueError, "one KV head"),
            (
                {"tp": 16, "enable_expert_parallel": True, "ep_degree": 8},
                ValueError,
                "ep_degree",
            ),
            (
                {"tp": 16, "enable_expert_parallel": True, "data_parallel_size": 2},
                NotImplementedError,
                "data_parallel_size",
            ),
            (
                {"tp": 16, "enable_expert_parallel": True, "pipeline_parallel_size": 2},
                NotImplementedError,
                "Pipeline",
            ),
        ],
    )
    def test_rejects_parallel_config(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            _factory()._validate_parallel_config(_config_cls()(), **kwargs)

    def test_rejects_experts_that_do_not_divide(self):
        config = _config_cls()(num_experts=24)
        with pytest.raises(ValueError, match="num_experts"):
            _factory()._validate_parallel_config(
                config, tp=16, enable_expert_parallel=True
            )
        config = _config_cls()(moe_intermediate_size=3000)
        with pytest.raises(ValueError, match="moe_intermediate_size"):
            _factory()._validate_parallel_config(
                config, tp=16, enable_expert_parallel=False
            )
        config = _config_cls()(intermediate_size=3000)
        with pytest.raises(ValueError, match="intermediate_size"):
            _factory()._validate_parallel_config(
                config, tp=16, enable_expert_parallel=True
            )

    @pytest.mark.parametrize(
        "segments, max_num_batched_tokens, max_model_len",
        [
            (None, 2048, 2048),  # one prefill step, the integration test shape
            (None, 4096, 2048),
            ([512], 512, 1024),  # chunked prefill through segmented attention
            (None, 32768, 32768),  # the longest model length of the config
        ],
    )
    def test_accepts_length_config(
        self, segments, max_num_batched_tokens, max_model_len
    ):
        _factory()._validate_length_config(
            _config_cls()(),
            _neuron_config(kv_segment_size_buckets=segments),
            max_num_batched_tokens,
            max_model_len,
        )

    @pytest.mark.parametrize(
        "neuron_config", [None, _neuron_config(kv_segment_size_buckets=None)]
    )
    def test_rejects_chunked_prefill_without_segments(self, neuron_config):
        """A later prefill step without segments would not read the earlier ones."""
        with pytest.raises(ValueError, match="segmented prefill"):
            _factory()._validate_length_config(
                _config_cls()(), neuron_config, 512, 2048
            )

    def test_rejects_model_length_above_the_config(self):
        """HF changes the RoPE frequencies above 32768 positions; this model does not."""
        with pytest.raises(ValueError, match="max_position_embeddings"):
            _factory()._validate_length_config(
                _config_cls()(),
                _neuron_config(kv_segment_size_buckets=[2048]),
                2048,
                65536,
            )

    def test_validate_reads_the_engine_config(self, hf_config):
        """The parallel and length checks read the engine config."""
        with pytest.raises(ValueError, match="segmented prefill"):
            _factory()._validate_config(
                hf_config, None, _vllm_config(max_num_batched_tokens=1024)
            )
        with pytest.raises(ValueError, match="even"):
            _factory()._validate_config(hf_config, None, _vllm_config(tp=32))
        with pytest.raises(ValueError, match="max_position_embeddings"):
            _factory()._validate_config(
                hf_config,
                None,
                _vllm_config(max_model_len=65536, max_num_batched_tokens=65536),
            )


class TestHunYuanMoEConfig:
    """Check the parse of the HF config into the Neuron dataclass."""

    def _check_checkpoint_values(self, cfg):
        assert cfg.vocab_size == 128167
        assert cfg.hidden_size == 4096
        assert cfg.num_hidden_layers == 32
        assert cfg.num_attention_heads == 32
        assert cfg.num_key_value_heads == 8
        assert cfg.head_dim == 128
        assert cfg.num_experts == 64
        assert cfg.num_experts_per_tok == 8
        assert cfg.num_shared_expert == 1
        assert cfg.moe_intermediate_size == 3072
        assert cfg.intermediate_size == 3072
        assert cfg.max_position_embeddings == 32768
        assert cfg.rms_norm_eps == pytest.approx(1e-5)
        assert cfg.tie_word_embeddings is True
        assert cfg.torch_dtype is torch.bfloat16
        assert cfg.rope_theta == 10000.0
        assert cfg.rope_alpha == 1000.0
        assert cfg.rope_base == pytest.approx(10000.0 * 1000.0 ** (128 / 126))

    def test_parse_checkpoint_config_json(self, tmp_path):
        """The config.json form: rope_scaling and the per-layer lists."""
        path = Path(write_checkpoint_config(tmp_path)) / "config.json"
        self._check_checkpoint_values(_config_cls().from_configs(str(path)))
        self._check_checkpoint_values(_config_cls().from_configs(_config_dict()))

    def test_parse_hf_pretrained_config(self, hf_config):
        """The transformers 5 class keeps the RoPE settings in rope_parameters."""
        assert hf_config.rope_parameters["alpha"] == 1000.0
        self._check_checkpoint_values(_config_cls().from_configs(hf_config))

    def test_parse_rope_parameters_form(self):
        d = _config_dict()
        d.pop("rope_scaling")
        d.pop("rope_theta")
        d["rope_parameters"] = {
            "rope_type": "dynamic",
            "alpha": 1000.0,
            "rope_theta": 10000.0,
        }
        cfg = _config_cls().from_configs(d)
        assert cfg.rope_theta == 10000.0
        assert cfg.rope_alpha == 1000.0

    def test_default_rope_has_no_alpha(self):
        cfg = _config_cls().from_configs(_config_dict(rope_scaling=None))
        assert cfg.rope_alpha is None
        assert cfg.rope_base == 10000.0

    def test_compute_rope_base(self):
        compute_rope_base = src_module("config").compute_rope_base
        assert compute_rope_base(10000.0, None, 128) == 10000.0
        assert compute_rope_base(10000.0, 1000.0, 128) == pytest.approx(
            10000.0 * 1000.0 ** (128 / 126)
        )

    def test_uses_the_shipped_rope_helper(self):
        """``src/`` imports ``hoist_rope_parameters`` of vLLM Neuron, not a copy."""
        from vllm_neuron.model import config_utils

        assert (
            src_module("config").hoist_rope_parameters
            is config_utils.hoist_rope_parameters
        )
