# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and config checks of the Mage-VL contrib model. CPU only.

1. ``MageVLConfig.from_configs`` maps the checkpoint's ``config.json``, as a
   dict and as the HF config object of the checkpoint's code.
2. ``validate_config`` accepts the checkpoint at the tested TP degree and
   rejects the settings that the model does not implement.
3. ``check_prefill_chunking`` and ``check_engine_config`` reject a chunked
   prefill without segmented prefill, a non-BF16 KV cache and video inputs.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mage_vl/test/unit -v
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
    name = "contrib_mage_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mage_vl_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")

#: The TP degree of the integration test.
TP = 16


@pytest.fixture(scope="module")
def hf_config_dict():
    return _reference.read_config()


def _encoder_config(**kwargs):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    values = {
        "num_encoder_input_buckets": [1024],
        "encoder_attention_block_size": 1024,
        "tp_size": TP,
    }
    values.update(kwargs)
    return EncoderNeuronConfig(**values)


def _check_mapping(config):
    text, vision = config.text_config, config.vision_config
    assert (text.hidden_size, text.intermediate_size) == (2560, 9728)
    assert (text.num_hidden_layers, text.head_dim) == (36, 128)
    assert (text.num_attention_heads, text.num_key_value_heads) == (32, 8)
    assert text.vocab_size == 151936
    assert text.rms_norm_eps == 1e-6
    assert text.rope_theta == 5000000
    assert text.rope_type == "default"
    assert text.torch_dtype == torch.bfloat16
    assert not text.attention_bias and not text.use_sliding_window
    assert text.hidden_act == "silu"
    assert text.max_position_embeddings == 262144
    assert not text.tie_word_embeddings and not config.tie_word_embeddings

    assert (vision.hidden_size, vision.intermediate_size) == (1024, 4096)
    assert (vision.num_hidden_layers, vision.num_attention_heads) == (24, 16)
    assert (vision.head_dim, vision.patch_size, vision.patch_dim) == (64, 16, 768)
    assert (vision.spatial_merge_size, vision.temporal_patch_size) == (2, 1)
    assert vision.out_hidden_size == text.hidden_size
    assert (vision.rope_theta, vision.layer_norm_eps) == (10000.0, 1e-6)
    assert vision.hidden_act == "gelu"

    assert (config.image_token_id, config.video_token_id) == (151655, 151656)
    assert (config.vision_start_token_id, config.vision_end_token_id) == (
        151652,
        151653,
    )


def test_config_maps_the_checkpoint_dict(hf_config_dict):
    """from_configs maps the config.json dict."""
    _check_mapping(_config.MageVLConfig.from_configs(hf_config_dict))


def test_config_maps_the_hf_config_object():
    """from_configs maps the HF config object of the checkpoint's code."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(
        _reference.code_dir(), trust_remote_code=True
    )
    config = _config.MageVLConfig.from_configs(hf_config)
    _check_mapping(config)
    assert hf_config.architectures == [_reference.ARCHITECTURE]


def test_validate_accepts_the_checkpoint(hf_config_dict):
    """The checkpoint passes the checks at TP 16 with the tested encoder config."""
    _factory.validate_config(hf_config_dict, None, _encoder_config(), tp_degree=TP)
    for tp in (1, 2, 4, 8):
        _factory.validate_config(
            hf_config_dict, None, _encoder_config(tp_size=tp), tp_degree=tp
        )


def _with(config: dict, path: tuple, value) -> dict:
    out = copy.deepcopy(config)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("quantization_config",), {"quant_method": "fp8"}, "quantized"),
        (("text_config", "dtype"), "float32", "BF16 checkpoint"),
        (("text_config", "use_sliding_window"), True, "sliding-window"),
        (("text_config", "attention_bias"), True, "attention_bias"),
        (("text_config", "hidden_act"), "gelu", "hidden_act"),
        (
            ("text_config", "rope_parameters"),
            {"rope_type": "yarn", "rope_theta": 5000000, "factor": 4.0},
            "RoPE type 'yarn'",
        ),
        (("text_config", "num_attention_heads"), 24, "num_attention_heads"),
        (("vision_config", "layer_norm_type"), "rms_norm", "layer_norm_type"),
        (("vision_config", "use_head"), True, "use_head"),
        (("vision_config", "temporal_patch_size"), 2, "temporal_patch_size"),
        (("vision_config", "hidden_act"), "gelu_pytorch_tanh", "hidden_act"),
    ],
)
def test_validate_rejects_unsupported_config(hf_config_dict, path, value, match):
    """The factory rejects each setting that the model does not implement."""
    config = _with(hf_config_dict, path, value)
    with pytest.raises(ValueError, match=match):
        _factory.validate_config(config, None, _encoder_config(), tp_degree=TP)


def test_validate_rejects_unsupported_parallelism_and_options(hf_config_dict):
    """TP degrees that do not split the model, and bad encoder configs, raise."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    # 8 KV heads and TP 12 do not divide each other; 32 heads do not divide by 12.
    with pytest.raises(ValueError, match="does not divide by the TP degree 12"):
        _factory.validate_config(hf_config_dict, None, _encoder_config(), 12)
    kv6 = _with(hf_config_dict, ("text_config", "num_key_value_heads"), 6)
    with pytest.raises(ValueError, match="KV heads"):
        _factory.validate_config(kv6, None, _encoder_config(), TP)

    neuron_config = NeuronConfig()
    neuron_config.quantization = "mxfp8"
    with pytest.raises(ValueError, match="Quantization 'mxfp8'"):
        _factory.validate_config(hf_config_dict, neuron_config, _encoder_config(), TP)

    with pytest.raises(ValueError, match="needs encoder_neuron_config"):
        _factory.validate_config(hf_config_dict, None, None, TP)
    with pytest.raises(ValueError, match="mm_encoder_only"):
        _factory.validate_config(
            hf_config_dict, None, _encoder_config(mm_encoder_only=True), TP
        )
    with pytest.raises(ValueError, match="vision heads"):
        _factory.validate_config(hf_config_dict, None, _encoder_config(tp_size=32), 32)
    with pytest.raises(ValueError, match="merge unit"):
        _factory.validate_config(
            hf_config_dict,
            None,
            _encoder_config(
                num_encoder_input_buckets=[1022], encoder_attention_block_size=1022
            ),
            TP,
        )


def test_prefill_chunking_checks():
    """A chunked prefill needs segmented prefill."""
    _factory.check_prefill_chunking(2048, 2048, False)
    _factory.check_prefill_chunking(1024, 4096, True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(1024, 2048, False)


def test_engine_config_checks():
    """The engine check rejects a non-BF16 KV cache and video inputs."""
    _factory.check_engine_config(None)
    fp8 = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))
    with pytest.raises(ValueError, match="KV cache in bfloat16"):
        _factory.check_engine_config(fp8)

    def engine(video_limit):
        limits = {"image": 1, "video": video_limit}
        return SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="auto"),
            model_config=SimpleNamespace(
                max_model_len=2048,
                multimodal_config=SimpleNamespace(
                    get_limit_per_prompt=lambda modality: limits[modality]
                ),
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
            additional_config={},
        )

    _factory.check_engine_config(engine(0))
    with pytest.raises(ValueError, match="image inputs only"):
        _factory.check_engine_config(engine(1))
