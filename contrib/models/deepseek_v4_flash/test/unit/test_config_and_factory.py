# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Unit tests of the registration, the config and the factory checks.

These tests use no checkpoint weights and no Neuron device. They check:

- The registration contract: ``src/`` exports the factory, vLLM accepts it as
  a text-generation model, and the entry point in ``pyproject.toml`` and
  ``src/plugin.py`` name the same package.
- ``DeepseekV4FlashConfig.from_configs`` maps the ``config.json`` of the
  pinned checkpoint, in its raw form and as the transformers
  ``DeepseekV4Config``, to the same values.
- The factory accepts the tested engine setup (TP 64, 2,048 tokens) and
  rejects the settings that the model does not compute exactly.
- The serve setting ``hf_overrides={"quantization_config": None}`` makes
  vLLM accept the FP8 checkpoint on the Neuron platform, which does not list
  the checkpoint's quantization method.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/deepseek_v4_flash/test/unit/test_config_and_factory.py -v
"""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from dsv4f_test_utils import ARCHITECTURE, FLASH_CONFIG

_FOLDER = Path(__file__).resolve().parents[2]


def _factory_module():
    return src_module("factory")


def _factory():
    return _factory_module().DeepseekV4ForCausalLM


@pytest.fixture(scope="module")
def flash_dir(tmp_path_factory) -> str:
    """Write the config.json of the pinned checkpoint (no weights)."""
    path = tmp_path_factory.mktemp("flash_config")
    (path / "config.json").write_text(json.dumps(FLASH_CONFIG))
    return str(path)


# -- Registration ------------------------------------------------------------


def test_src_exports_factory():
    assert getattr(src_package(), ARCHITECTURE) is _factory()
    assert FLASH_CONFIG["architectures"] == [ARCHITECTURE]


def test_registered_factory_is_text_generation_model(monkeypatch):
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import is_text_generation_model

    assert is_text_generation_model(_factory())
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    ModelRegistry.register_model(ARCHITECTURE, _factory())
    info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
    assert info.is_text_generation_model
    assert not info.is_pooling_model
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is _factory()


def test_plugin_entry_point_registers_factory(monkeypatch):
    """``pyproject.toml`` and ``src/plugin.py`` must name the same package."""
    from vllm import ModelRegistry

    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    package_dir = project["tool"]["setuptools"]["package-dir"]
    assert package_dir == {"deepseek_v4_flash_neuron": "src"}
    (package,) = package_dir
    assert f"{package}.kernels" in project["tool"]["setuptools"]["packages"]
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {package: f"{package}.plugin:register"}

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    plugin = src_module("plugin")
    plugin.register()
    plugin.register()  # idempotent
    registered = ModelRegistry.models[ARCHITECTURE]
    assert registered.module_name == f"{package}.factory"
    assert registered.class_name == ARCHITECTURE
    assert hasattr(_factory_module(), registered.class_name)


# -- Config ------------------------------------------------------------------


def test_config_maps_checkpoint_config(flash_dir):
    """The raw config.json and the transformers config give the same values."""
    from transformers.models.deepseek_v4 import DeepseekV4Config

    cfg_cls = src_module("config").DeepseekV4FlashConfig
    raw = cfg_cls.from_configs(str(Path(flash_dir) / "config.json"))
    hf = cfg_cls.from_configs(DeepseekV4Config.from_pretrained(flash_dir))
    for name in raw.__dataclass_fields__:
        if name != "neuron_config":
            assert getattr(raw, name) == getattr(hf, name), name

    assert raw.num_hidden_layers == 43
    assert raw.compress_ratios == FLASH_CONFIG["compress_ratios"][:43]
    assert raw.compress_ratios.count(4) == 21
    assert raw.compress_ratios.count(128) == 20
    assert raw.mlp_is_hash == [True] * 3 + [False] * 40
    assert raw.qk_rope_head_dim == 64
    assert raw.rope_theta == 10000.0
    assert raw.yarn.theta == 160000.0
    assert raw.yarn.factor == 16.0
    assert raw.yarn.original_max_position_embeddings == 65536
    assert raw.torch_dtype == torch.bfloat16
    assert raw.window_width[:4] == [0, 0, 1024, 512]


def test_vllm_accepts_checkpoint_with_quantization_override(flash_dir):
    """The checkpoint's FP8 config fails the platform check unless it is cleared.

    The model dequantizes the FP8 and FP4 weights to BF16 when it loads them,
    and vLLM's quantized layers are not used, so the serve command clears the
    checkpoint's ``quantization_config`` with ``--hf-overrides``.
    """
    from vllm.config import ModelConfig

    kwargs = dict(
        model=flash_dir,
        tokenizer=flash_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2048,
    )
    with pytest.raises(ValueError, match="deepseek_v4_fp8 quantization"):
        ModelConfig(**kwargs)
    config = ModelConfig(**kwargs, hf_overrides={"quantization_config": None})
    assert config.quantization is None
    assert config.hf_config.quantization_config is None
    assert config.get_total_num_kv_heads() == 1
    assert config.hf_config.num_attention_heads == 64


# -- Factory -----------------------------------------------------------------


def _engine(**overrides) -> SimpleNamespace:
    """Return a vLLM config stand-in with the tested setup and ``overrides``."""
    values = {
        "max_model_len": 2048,
        "tp": 64,
        "pp": 1,
        "dp": 1,
        "dcp": 1,
        "speculative": None,
        "prefix_caching": False,
        "cache_dtype": "auto",
        "budget": 2048,
        "buckets": [2048],
    }
    values.update(overrides)
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=values["max_model_len"]),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=values["tp"],
            pipeline_parallel_size=values["pp"],
            data_parallel_size=values["dp"],
            decode_context_parallel_size=values["dcp"],
        ),
        speculative_config=values["speculative"],
        cache_config=SimpleNamespace(
            enable_prefix_caching=values["prefix_caching"],
            cache_dtype=values["cache_dtype"],
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=values["budget"]),
        additional_config={
            "neuron_config": {"num_batched_tokens_buckets": values["buckets"]}
        },
    )


def _flash_cfg():
    return src_module("config").DeepseekV4FlashConfig.from_configs(FLASH_CONFIG)


def test_max_model_len_limit_is_four_times_index_topk():
    factory = _factory_module()
    assert factory.max_model_len_limit(SimpleNamespace(**FLASH_CONFIG)) == 2048


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"tp": 32},
        {"tp": 8, "max_model_len": 1024, "budget": 1024, "buckets": [128, 1024]},
    ],
)
def test_factory_accepts_supported_setup(overrides):
    factory = _factory_module()
    factory.validate_engine_config(_engine(**overrides), _flash_cfg(), 2048)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"max_model_len": 4096, "budget": 4096}, "max_model_len 4096"),
        ({"tp": 128}, "cannot split 64 attention heads"),
        ({"tp": 3}, "cannot split 64 attention heads"),
        ({"pp": 2}, "tensor parallelism only"),
        ({"dp": 2}, "tensor parallelism only"),
        ({"dcp": 2}, "decode context parallelism"),
        ({"speculative": object()}, "speculative decoding"),
        ({"prefix_caching": True}, "prefix caching"),
        ({"cache_dtype": "fp8"}, "cache dtype"),
        ({"budget": 1024, "buckets": [1024]}, "prefill must run in one step"),
        ({"buckets": [1536, 2048]}, r"prefill token buckets \[1536\]"),
        (
            {"max_model_len": 1536, "budget": 1536, "buckets": [1536]},
            r"prefill token buckets \[1536\]",
        ),
    ],
)
def test_factory_rejects_unsupported_setup(overrides, message):
    factory = _factory_module()
    with pytest.raises(ValueError, match=message):
        factory.validate_engine_config(_engine(**overrides), _flash_cfg(), 2048)


def test_factory_rejects_non_bf16_checkpoint():
    with pytest.raises(ValueError, match="bfloat16 only"):
        _factory()._validate_config({**FLASH_CONFIG, "torch_dtype": "float16"}, None)


def test_factory_rejects_unknown_compress_ratio():
    ratios = [0, 0, 8] + FLASH_CONFIG["compress_ratios"][3:]
    with pytest.raises(ValueError, match="compression ratios"):
        _factory()._validate_config({**FLASH_CONFIG, "compress_ratios": ratios}, None)
