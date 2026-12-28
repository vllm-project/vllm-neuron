# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and factory checks of the Phi-4-reasoning-vision text decoder.

CPU only. The tests check:

1. ``Phi4SiglipTextConfig.from_configs`` maps the pinned ``config.json``, read
   through ``AutoConfig``, to the text decoder geometry.
2. The factory refuses the checkpoints and settings that the implementation
   cannot run, and accepts the tested setup.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi4_siglip/test/unit/test_config.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_phi4_siglip_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("phi4_siglip_test_utils")


def _hf_config(tmp_path, **overrides):
    """Return the pinned config, with ``overrides``, read through ``AutoConfig``."""
    from transformers import AutoConfig

    _local_src.load("hf_config").register_hf_config()
    config = dict(_utils.PINNED_CONFIG, **overrides)
    directory = _utils.write_config(str(tmp_path), config)
    return AutoConfig.from_pretrained(directory)


def test_text_config_maps_pinned_config(tmp_path):
    """from_configs gives the text decoder geometry of the 15B checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    text_config_cls = _local_src.load("config").Phi4SiglipTextConfig
    neuron_config = NeuronConfig()
    config = text_config_cls.from_configs(_hf_config(tmp_path), neuron_config)

    assert config.hidden_size == 5120
    assert config.intermediate_size == 17920
    assert config.num_hidden_layers == 40
    assert config.num_attention_heads == 40
    assert config.num_key_value_heads == 10
    assert config.head_dim == 128
    assert config.vocab_size == 100352
    assert config.max_position_embeddings == 32768
    assert config.rms_norm_eps == 1e-5
    assert config.rope_theta == 500000
    assert config.partial_rotary_factor == 1.0
    assert config.rope_scaling is None
    assert config.sliding_window is None
    assert config.hidden_act == "silu"
    assert config.attention_bias is False
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16
    assert config.neuron_config is neuron_config

    # The raw config.json dict maps to the same geometry.
    raw = text_config_cls.from_configs(dict(_utils.PINNED_CONFIG))
    assert (raw.hidden_size, raw.num_key_value_heads, raw.head_dim) == (5120, 10, 128)
    assert raw.torch_dtype == torch.bfloat16


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tie_word_embeddings": True}, "untied LM head"),
        ({"attention_bias": True}, "attention_bias"),
        ({"sliding_window": 2048}, "full attention"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"dtype": "float16"}, "bfloat16"),
        (
            {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}},
            "quantized",
        ),
    ],
)
def test_factory_rejects_unsupported_config(tmp_path, overrides, match):
    """The factory refuses a checkpoint config it cannot run."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().Phi4ForCausalLMV
    with pytest.raises(ValueError, match=match):
        factory.from_configs(_hf_config(tmp_path, **overrides), NeuronConfig())


def test_factory_rejects_unsupported_settings(tmp_path):
    """The factory refuses a quantization, an encoder config and a non-default RoPE."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().Phi4ForCausalLMV
    hf_config = _hf_config(tmp_path)

    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory.from_configs(hf_config, neuron_config)

    with pytest.raises(ValueError, match="serves text only"):
        factory.from_configs(
            hf_config=hf_config,
            text_neuron_config=NeuronConfig(),
            encoder_neuron_config=object(),
        )

    text_config_cls = _local_src.load("config").Phi4SiglipTextConfig
    rope_hf_config = _hf_config(tmp_path)
    rope_hf_config.rope_parameters = {
        "rope_type": "yarn",
        "rope_theta": 500000.0,
        "factor": 2.0,
    }
    with pytest.raises(ValueError, match="RoPE type 'yarn'"):
        text_config_cls.from_configs(rope_hf_config)


def test_prefill_config_rejects_chunked_prefill_without_segments():
    """A prefill in more than one step needs segmented prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    check = _local_src.load().Phi4ForCausalLMV._validate_prefill_config

    # One-step prefill (the tested setup): accepted.
    check(NeuronConfig(), max_num_batched_tokens=4096, max_model_len=4096)
    check(None, max_num_batched_tokens=4096, max_model_len=4096)

    # A prompt can prefill in two steps without segmented prefill: refused.
    with pytest.raises(ValueError, match="segmented prefill"):
        check(NeuronConfig(), max_num_batched_tokens=2048, max_model_len=4096)

    # With segmented prefill the later steps read the cached context: accepted.
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [2048]
    check(segmented, max_num_batched_tokens=2048, max_model_len=4096)


def test_engine_config_rejects_fp8_kv_cache():
    """The KV cache stays in bfloat16."""
    from types import SimpleNamespace

    factory = _local_src.load().Phi4ForCausalLMV
    engine = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))
    with pytest.raises(ValueError, match="kv_cache_dtype='fp8'"):
        factory._validate_engine_config(None, engine)
    factory._validate_engine_config(
        None, SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto"))
    )
