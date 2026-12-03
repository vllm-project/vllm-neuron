# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Jina Embeddings v5 text nano: registration, config and checkpoint tests.

Run in CPU mode. The tests read ``config.json``, the remote code and the
safetensors header of the pinned revision; they download no weights. Set
``JINA_V5_CHECKPOINT`` to a local copy of the checkpoint to read the files
from it:

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/jina_embeddings_v5/test/unit/ -v

Coverage:

- Registration contract: the architecture string of the checkpoint, the
  plugin entry point of ``pyproject.toml``, and the vLLM pooling-model
  protocol of the factory.
- Config mapping of the real ``config.json`` and RoPE normalization.
- Rejection of the configurations that the implementation does not cover.
- Weight coverage: each checkpoint tensor has a mapping, with the shape and
  the dtype that the config gives.
"""

import pathlib
import tomllib

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_module, src_package
from jina_v5_test_utils import (
    get_reference_files,
    load_config_dict,
    weights_header,
)

ARCHITECTURE = "JinaEmbeddingsV5Model"
FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def require_cpu_mode():
    # Fail, and do not skip, so that a wrong environment is visible.
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )


@pytest.fixture(scope="module")
def reference_dir():
    return get_reference_files()


@pytest.fixture(scope="module")
def config_dict(reference_dir):
    return load_config_dict(reference_dir)


def test_registration_contract(config_dict):
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    # A contrib model is not in the plugin registry. The contract is the
    # architecture string of the checkpoint and the entry point that
    # registers the factory with vLLM.
    assert config_dict["architectures"] == [ARCHITECTURE]
    pyproject = tomllib.loads((FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {
        "jina_embeddings_v5_neuron": "jina_embeddings_v5_neuron.plugin:register"
    }
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "jina_embeddings_v5_neuron": "src"
    }

    # register() uses the lazy "module:Class" form, so it imports nothing.
    # It replaces the JinaEmbeddingsV5Model that vLLM ships.
    src_module("plugin").register()
    registered = ModelRegistry.models[ARCHITECTURE]
    assert (registered.module_name, registered.class_name) == (
        "jina_embeddings_v5_neuron.factory",
        "JinaEmbeddingsV5Model",
    )

    factory_cls = src_package().JinaEmbeddingsV5Model
    assert src_module("factory").JinaEmbeddingsV5Model is factory_cls
    assert is_vllm_model(factory_cls)
    assert is_pooling_model(factory_cls)
    assert not is_text_generation_model(factory_cls)
    assert factory_cls.default_seq_pooling_type == "LAST"
    # The tests register the class object, as the integration test does.
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is factory_cls


def test_config_from_checkpoint(config_dict):
    config_module = src_module("config")
    jina_v5_config_from_hf = config_module.jina_v5_config_from_hf
    normalize_rope_parameters = config_module.normalize_rope_parameters

    cfg = jina_v5_config_from_hf(config_dict, None, torch.bfloat16)
    assert cfg.hidden_size == 768
    assert cfg.intermediate_size == 3072
    assert cfg.num_hidden_layers == 12
    assert cfg.num_attention_heads == 12
    assert cfg.num_key_value_heads == 12
    assert cfg.head_dim == 64
    assert cfg.vocab_size == 128256
    assert cfg.max_position_embeddings == 8192
    assert cfg.rms_norm_eps == pytest.approx(1e-5)
    assert cfg.rope_parameters == {"rope_type": "default", "rope_theta": 1e6}
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16

    # transformers 5 moves the RoPE settings to ``rope_parameters`` and sets
    # ``rope_theta`` to None. The mapping reads both layouts.
    v5_layout = dict(
        config_dict,
        rope_theta=None,
        rope_scaling=None,
        rope_parameters={"rope_theta": 1000000, "rope_type": "default"},
    )
    assert normalize_rope_parameters(v5_layout) == {
        "rope_type": "default",
        "rope_theta": 1e6,
    }
    # A linear scaling with factor 1.0 gives the default frequencies.
    linear = dict(config_dict, rope_scaling={"rope_type": "linear", "factor": 1.0})
    assert normalize_rope_parameters(linear)["rope_type"] == "default"
    for scaling in (
        {"rope_type": "linear", "factor": 2.0},
        {"rope_type": "yarn", "factor": 4.0},
    ):
        with pytest.raises(NotImplementedError):
            normalize_rope_parameters(dict(config_dict, rope_scaling=scaling))


def test_factory_rejects_unsupported_config(config_dict):
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_cls = src_package().JinaEmbeddingsV5Model

    factory_cls._validate_config(config_dict, NeuronConfig())
    for override in (
        # The Qwen3 decoder checkpoints of the family.
        {"is_decoder": True},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"hidden_act": "gelu"},
        {"quantization_config": {"quant_method": "fp8"}},
    ):
        with pytest.raises(NotImplementedError):
            factory_cls._validate_config(dict(config_dict, **override), NeuronConfig())
    for name in ("attention_dp_size", "mlp_dp_size", "embedding_dp_size"):
        neuron_config = NeuronConfig()
        setattr(neuron_config, name, 2)
        with pytest.raises(NotImplementedError, match=name):
            factory_cls._validate_config(config_dict, neuron_config)

    # The model has no LM head. A non-pooling runner must fail.
    with set_current_vllm_config(VllmConfig()):
        with pytest.raises(ValueError, match="--runner pooling"):
            factory_cls.from_configs(config_dict, NeuronConfig())


def test_checkpoint_weight_coverage(reference_dir, config_dict):
    checkpoint_mappings = src_module("model").checkpoint_mappings

    tensors = weights_header(reference_dir)
    num_layers = config_dict["num_hidden_layers"]
    referenced = set()
    for value in checkpoint_mappings(num_layers, prefix="").values():
        referenced.update(value if isinstance(value, list) else [value])
    assert set(tensors) == referenced, (
        f"Unmapped checkpoint tensors: {sorted(set(tensors) - referenced)[:5]}; "
        f"missing checkpoint tensors: {sorted(referenced - set(tensors))[:5]}"
    )

    h = config_dict["hidden_size"]
    inter = config_dict["intermediate_size"]
    head_dim = h // config_dict["num_attention_heads"]
    kv = config_dict["num_key_value_heads"] * head_dim
    expected = {
        "embed_tokens.weight": (config_dict["vocab_size"], h),
        "norm.weight": (h,),
    }
    for i in range(num_layers):
        expected.update(
            {
                f"layers.{i}.self_attn.q_proj.weight": (h, h),
                f"layers.{i}.self_attn.k_proj.weight": (kv, h),
                f"layers.{i}.self_attn.v_proj.weight": (kv, h),
                f"layers.{i}.self_attn.o_proj.weight": (h, h),
                f"layers.{i}.input_layernorm.weight": (h,),
                f"layers.{i}.post_attention_layernorm.weight": (h,),
                f"layers.{i}.mlp.gate_proj.weight": (inter, h),
                f"layers.{i}.mlp.up_proj.weight": (inter, h),
                f"layers.{i}.mlp.down_proj.weight": (h, inter),
            }
        )
    assert {k: v[0] for k, v in tensors.items()} == expected
    dtypes = {v[1] for v in tensors.values()}
    assert dtypes == {"BF16"}, f"Checkpoint dtypes are {dtypes}, not BF16 only."
