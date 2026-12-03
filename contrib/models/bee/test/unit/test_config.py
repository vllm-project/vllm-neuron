# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and weight mappings of the Bee contrib model. CPU only.

These tests check:

1. ``BeeConfig.from_configs`` maps the ``config.json`` of the pinned
   checkpoint, as a dict and as transformers config objects (the RoPE theta of
   transformers 5 sits under ``rope_parameters``).
2. The config and the factory reject the settings that the model does not
   implement, with an error that names the setting.
3. The TP, prefill and engine checks of the factory.
4. The weight mappings read every tensor of the pinned checkpoint once, except
   the vision ``post_layernorm``, which the model does not use.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bee/test/unit -v
"""

import copy
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_bee_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bee_reference")
config_module = _local_src.load("config")
factory_module = _local_src.load("factory")
Factory = factory_module.BeeForConditionalGeneration

#: The encoder config of the tested setup.
ENCODER = {
    "num_encoder_input_buckets": [2916, 29160],
    "encoder_attention_block_size": 729,
    "tp_size": 16,
}


@pytest.fixture(scope="module")
def pinned():
    return _reference.pinned_config()


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    config = EncoderNeuronConfig(**{**ENCODER, **overrides})
    config.resolve_tp_dp(16)
    return config


def test_config_maps_pinned_checkpoint(pinned):
    """The dict of config.json maps to the Bee-8B-RL geometry."""
    config = config_module.BeeConfig.from_configs(pinned)
    text, vision = config.text_config, config.vision_config
    assert (text.vocab_size, text.hidden_size, text.intermediate_size) == (
        152000,
        4096,
        12288,
    )
    assert (text.num_hidden_layers, text.num_attention_heads) == (36, 32)
    assert (text.num_key_value_heads, text.head_dim) == (8, 128)
    assert text.rope_theta == 1_000_000
    assert text.rope_scaling is None
    assert text.rms_norm_eps == 1e-6
    assert text.tie_word_embeddings is False
    assert text.torch_dtype is torch.bfloat16
    assert (vision.hidden_size, vision.intermediate_size) == (1152, 4304)
    assert (vision.num_hidden_layers, vision.num_attention_heads) == (26, 16)
    assert (vision.image_size, vision.patch_size) == (384, 14)
    assert (vision.grid_length, vision.tokens_per_tile, vision.head_dim) == (
        27,
        729,
        72,
    )
    assert vision.text_hidden_size == 4096
    assert vision.hidden_act == "gelu_pytorch_tanh"
    assert config.image_token_index == _reference.IMAGE_TOKEN_ID
    assert config.max_num_patches == 6
    assert len(config.image_grid_pinpoints) == 36
    assert config.tie_word_embeddings is False


def test_config_from_transformers_objects(pinned):
    """transformers config objects give the same config as the dict."""
    from transformers import PretrainedConfig, Qwen3Config, SiglipVisionConfig

    skip = ("auto_map", "model_type", "architectures", "torch_dtype")
    text = {k: v for k, v in pinned["text_config"].items() if k not in skip}
    vision = {k: v for k, v in pinned["vision_config"].items() if k not in skip}
    top = {
        k: v
        for k, v in pinned.items()
        if k not in ("text_config", "vision_config", "auto_map", "model_type")
    }
    hf_config = PretrainedConfig(**top)
    hf_config.text_config = Qwen3Config(**text, dtype="bfloat16")
    hf_config.vision_config = SiglipVisionConfig(**vision, dtype="bfloat16")

    from_objects = config_module.BeeConfig.from_configs(hf_config)
    from_dict = config_module.BeeConfig.from_configs(pinned)
    for name in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_theta",
        "rms_norm_eps",
        "tie_word_embeddings",
        "torch_dtype",
    ):
        assert getattr(from_objects.text_config, name) == getattr(
            from_dict.text_config, name
        ), name
    for name in ("hidden_size", "num_hidden_layers", "tokens_per_tile", "torch_dtype"):
        assert getattr(from_objects.vision_config, name) == getattr(
            from_dict.vision_config, name
        ), name
    assert from_objects.image_grid_pinpoints == from_dict.image_grid_pinpoints


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("text_config", "rope_scaling"), {"rope_type": "yarn"}, "default RoPE"),
        (("text_config", "use_sliding_window"), True, "sliding window"),
        (("text_config", "hidden_act"), "gelu", "hidden_act='silu'"),
        (("text_config", "attention_bias"), True, "attention_bias"),
        (("vision_config", "hidden_act"), "gelu", "gelu_pytorch_tanh"),
        (("vision_feature_layer",), -2, "vision_feature_layer"),
        (("vision_feature_select_strategy",), "default", "select_strategy"),
        (("projector_hidden_act",), "relu", "projector_hidden_act"),
        (("multimodal_projector_bias",), False, "multimodal_projector_bias"),
        (("vision_aspect_ratio",), "anyres", "vision_aspect_ratio"),
    ],
)
def test_config_rejects_unsupported_settings(pinned, path, value, message):
    """BeeConfig refuses a setting that the model does not implement."""
    config = copy.deepcopy(pinned)
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        config_module.BeeConfig.from_configs(config)


def _neuron_config(**fields):
    from vllm_neuron.model.neuron_config import NeuronConfig

    config = NeuronConfig()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def test_factory_accepts_tested_config(pinned):
    """The configs of the tested setup pass the factory checks."""
    Factory._validate_config(pinned, _neuron_config(), _encoder_config())


@pytest.mark.parametrize(
    "neuron_fields, encoder_fields, message",
    [
        ({"quantization": "fp8"}, {}, "Quantization"),
        ({"attention_dp_size": 2}, {}, "attention_dp_size"),
        ({"gk_decode": True}, {}, "gk_decode"),
        ({}, {"encoder_attention_block_size": 576}, "encoder_attention_block_size"),
        ({}, {"num_encoder_input_buckets": [2916, 29161]}, "not a multiple of 729"),
        ({}, {"num_encoder_input_buckets": [2916, 26244]}, "can need 37"),
        ({}, {"tp_size": 1}, "dp_size"),
        ({}, {"encoder_cache_block_size": 1}, "encoder_cache_block_size"),
        ({}, {"mm_encoder_only": True}, "mm_encoder_only"),
    ],
)
def test_factory_rejects_unsupported_config(
    pinned, neuron_fields, encoder_fields, message
):
    """The factory refuses a Neuron setting that the model does not implement."""
    with pytest.raises(ValueError, match=message):
        Factory._validate_config(
            pinned, _neuron_config(**neuron_fields), _encoder_config(**encoder_fields)
        )


def test_factory_needs_encoder_config_and_plain_checkpoint(pinned):
    """The factory needs an encoder config and refuses a quantized checkpoint."""
    with pytest.raises(ValueError, match="needs an encoder config"):
        Factory._validate_config(pinned, _neuron_config(), None)
    quantized = {**pinned, "quantization_config": {"quant_method": "fp8"}}
    with pytest.raises(ValueError, match="quantized checkpoints"):
        Factory._validate_config(quantized, _neuron_config(), _encoder_config())


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16, 32])
def test_tp_degree_splits_heads(pinned, tp):
    """32 Q heads and 8 KV heads split at TP 1 to 32."""
    factory_module.check_tp_degree(pinned, tp)


@pytest.mark.parametrize("tp", [3, 6, 12, 64])
def test_tp_degree_rejects_uneven_split(pinned, tp):
    with pytest.raises(ValueError, match=f"TP {tp} does not split"):
        factory_module.check_tp_degree(pinned, tp)


def test_check_prefill():
    """A prompt prefills in one step unless segmented prefill is on."""
    factory_module.check_prefill(8192, 8192, False, False)
    factory_module.check_prefill(2048, 8192, True, True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill(2048, 8192, False, False)
    with pytest.raises(ValueError, match="Prefix caching"):
        factory_module.check_prefill(8192, 8192, False, True)


def _vllm_config(**overrides):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        additional_config={"neuron_config": {}},
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def test_check_engine_config():
    """The engine checks pass for the tested setup and refuse the others."""
    factory_module.check_engine_config(None)
    factory_module.check_engine_config(_vllm_config())
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        factory_module.check_engine_config(
            _vllm_config(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8", enable_prefix_caching=False
                )
            )
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        factory_module.check_engine_config(_vllm_config(speculative_config=object()))
    with pytest.raises(ValueError, match="decode context parallelism"):
        factory_module.check_engine_config(
            _vllm_config(
                parallel_config=SimpleNamespace(decode_context_parallel_size=2)
            )
        )
    # A step budget below the model length turns on the plugin's segmented
    # prefill, so the prefill chunks attend to the cached context.
    factory_module.check_engine_config(
        _vllm_config(scheduler_config=SimpleNamespace(max_num_batched_tokens=2048))
    )
    # A one-step prefill has segmented prefill off: prefix caching is refused.
    with pytest.raises(ValueError, match="Prefix caching"):
        factory_module.check_engine_config(
            _vllm_config(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            )
        )


def test_weight_mappings_cover_checkpoint(pinned):
    """Each checkpoint tensor is read once. The vision post_layernorm is unused."""
    model_module = _local_src.load("model")
    vision_module = _local_src.load("vision_encoder")
    config = config_module.BeeConfig.from_configs(pinned)

    text = model_module.BeeForConditionalGeneration.build_text_weight_mappings(
        SimpleNamespace(text_config=config.text_config)
    )
    vision = vision_module.BeeVisionModel.build_weight_mappings(
        config.vision_config.num_hidden_layers
    )
    keys = []
    for mapping in (text, vision):
        for value in mapping.values():
            keys += value if isinstance(value, list) else [value]
    assert len(keys) == len(set(keys)), "a checkpoint tensor is mapped twice"

    unused = {
        f"{_reference.HF_VISION_PREFIX}.post_layernorm.weight",
        f"{_reference.HF_VISION_PREFIX}.post_layernorm.bias",
    }
    checkpoint = _reference.weight_map_keys()
    assert set(keys) == checkpoint - unused
    assert unused <= checkpoint
