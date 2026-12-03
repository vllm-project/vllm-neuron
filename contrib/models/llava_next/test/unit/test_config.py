# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and weight mappings of the LLaVA-NeXT contrib model. CPU only.

These tests check:

1. ``LlavaNextConfig.from_configs`` maps the ``config.json`` of the pinned
   checkpoint (as a dict, a file path and an HF ``LlavaNextConfig``), and the
   pinned ``config.json`` is the one that the tests embed.
2. The config and the factory reject the configurations that the model does
   not implement, and the prefill check rejects a prompt that would not
   prefill in one step.
3. The weight mappings of the text decoder and the vision tower name tensors of
   the pinned checkpoint, and every checkpoint tensor is mapped except the two
   the selected vision feature does not use.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next/test/unit -v
"""

import copy
import importlib.util
import json
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_llava_next_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")

# The encoder config of the tested setup.
ENCODER = {"num_encoder_input_buckets": [10240], "encoder_attention_block_size": 640}


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**ENCODER, **overrides})


def _pinned(**changes) -> dict:
    """Return a deep copy of the pinned config with top-level changes."""
    config = copy.deepcopy(_reference.PINNED_CONFIG)
    config.update(changes)
    return config


def _check_pinned_config(config) -> None:
    text, vision = config.text_config, config.vision_config
    assert (text.hidden_size, text.intermediate_size) == (4096, 14336)
    assert (text.num_hidden_layers, text.num_attention_heads) == (32, 32)
    assert (text.num_key_value_heads, text.head_dim) == (8, 128)
    assert text.vocab_size == 32064
    assert text.rope_theta == 1e6 and text.rope_scaling is None
    assert text.sliding_window is None and not text.tie_word_embeddings
    assert text.rms_norm_eps == 1e-5
    # The checkpoint stores float16; the model runs in bfloat16.
    assert text.torch_dtype == torch.bfloat16
    assert vision.torch_dtype == torch.bfloat16
    assert (vision.hidden_size, vision.intermediate_size) == (1024, 4096)
    assert (vision.num_attention_heads, vision.head_dim) == (16, 64)
    assert (vision.image_size, vision.patch_size) == (336, 14)
    assert (vision.patches_per_side, vision.num_patches, vision.seq_len) == (
        24,
        576,
        577,
    )
    # vision_feature_layer -2 reads the output of layer 22 (0-based) of 24.
    assert vision.num_layers_used == 23
    assert vision.hidden_act == "quick_gelu"
    assert vision.projector_hidden_act == "gelu"
    assert vision.text_hidden_size == 4096
    assert (
        vision.image_grid_pinpoints == _reference.PINNED_CONFIG["image_grid_pinpoints"]
    )
    assert config.image_token_index == _reference.IMAGE_TOKEN_ID
    assert config.vision_feature_select_strategy == "default"


def test_pinned_config_json_is_embedded():
    """The ``config.json`` of the pinned revision is ``PINNED_CONFIG``."""
    with open(_reference.checkpoint_file("config.json")) as f:
        assert json.load(f) == _reference.PINNED_CONFIG


def test_config_maps_pinned_checkpoint(tmp_path):
    """The dict, a config.json path and the HF config give the same config."""
    from transformers import AutoConfig

    encoder = _encoder_config()
    from_dict = _config.LlavaNextConfig.from_configs(
        _reference.PINNED_CONFIG, vision_neuron_config=encoder
    )
    _check_pinned_config(from_dict)
    assert from_dict.vision_config.neuron_config is encoder

    path = tmp_path / "config.json"
    path.write_text(json.dumps(_reference.PINNED_CONFIG))
    _check_pinned_config(_config.LlavaNextConfig.from_configs(str(tmp_path)))
    _check_pinned_config(_config.LlavaNextConfig.from_configs(str(path)))

    hf_config = AutoConfig.from_pretrained(str(tmp_path))
    _check_pinned_config(_config.LlavaNextConfig.from_configs(hf_config))
    assert _config.crop_block_size(577) == 640


@pytest.mark.parametrize(
    "change, match",
    [
        ({"text_config": {"hidden_act": "gelu"}}, "hidden_act"),
        ({"text_config": {"sliding_window": 4096}}, "sliding_window"),
        (
            {"text_config": {"rope_scaling": {"rope_type": "linear", "factor": 2.0}}},
            "rope",
        ),
        ({"vision_feature_select_strategy": "full"}, "select_strategy"),
        ({"use_image_newline_parameter": False}, "image_newline"),
        ({"vision_config": {"hidden_act": "gelu"}}, "quick_gelu"),
        ({"projector_hidden_act": "relu"}, "projector_hidden_act"),
        ({"vision_feature_layer": [-2, -1]}, "list of vision feature layers"),
        ({"vision_feature_layer": -30}, "out of range"),
    ],
)
def test_config_rejects_unsupported(change, match):
    """The config refuses the features that the model does not implement."""
    config = copy.deepcopy(_reference.PINNED_CONFIG)
    for key, value in change.items():
        if isinstance(value, dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    with pytest.raises(ValueError, match=match):
        _config.LlavaNextConfig.from_configs(config)


def test_config_rejects_wrong_block_size():
    """One attention block must hold one 577-token crop, padded to 640."""
    with pytest.raises(ValueError, match="encoder_attention_block_size"):
        _config.LlavaNextConfig.from_configs(
            _reference.PINNED_CONFIG,
            vision_neuron_config=_encoder_config(
                num_encoder_input_buckets=[8192], encoder_attention_block_size=1024
            ),
        )


def _validate(hf_config=None, text=None, encoder="default"):
    from vllm_neuron.model.neuron_config import NeuronConfig

    _factory.LlavaNextForConditionalGeneration._validate_config(
        hf_config if hf_config is not None else _reference.PINNED_CONFIG,
        text if text is not None else NeuronConfig(),
        _encoder_config() if encoder == "default" else encoder,
    )


def test_factory_accepts_tested_setup():
    """The factory accepts the config of the integration test."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    _validate()
    _validate(text=NeuronConfig(quantization="bf16"))
    _validate(encoder=_encoder_config(tp_size=1, dp_size=16))


@pytest.mark.parametrize(
    "case, match",
    [
        ("quantization", "Quantization"),
        ("quantized_checkpoint", "quantized checkpoints"),
        ("no_vision_config", "vision_config"),
        ("attention_dp", "attention_dp_size"),
        ("gk_decode", "gk_decode"),
        ("segmented_prefill", "segmented prefill"),
        ("no_encoder_config", "needs an encoder config"),
        ("encoder_only", "mm_encoder_only"),
        ("language_model_only", "mm_language_model_only"),
        ("graph_shapes", "encoder_graph_shapes"),
        ("block_size", "encoder_attention_block_size"),
        ("no_buckets", "num_encoder_input_buckets"),
        ("small_bucket", "Add a bucket"),
    ],
)
def test_factory_rejects_unsupported_config(case, match):
    """The factory refuses the settings that the model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    kwargs = {}
    if case == "quantization":
        kwargs["text"] = NeuronConfig(quantization="fp8")
    elif case == "quantized_checkpoint":
        kwargs["hf_config"] = _pinned(quantization_config={"quant_method": "fp8"})
    elif case == "no_vision_config":
        config = _pinned()
        del config["vision_config"]
        kwargs["hf_config"] = config
    elif case == "attention_dp":
        kwargs["text"] = NeuronConfig(attention_dp_size=2)
    elif case == "gk_decode":
        text = NeuronConfig()
        text.gk_decode = True
        kwargs["text"] = text
    elif case == "segmented_prefill":
        kwargs["text"] = NeuronConfig(kv_segment_size_buckets=[2048])
    elif case == "no_encoder_config":
        kwargs["encoder"] = None
    elif case == "encoder_only":
        kwargs["encoder"] = _encoder_config(mm_encoder_only=True)
    elif case == "language_model_only":
        kwargs["encoder"] = _encoder_config(mm_language_model_only=True)
    elif case == "graph_shapes":
        encoder = _encoder_config()
        encoder.encoder_graph_shapes = [[640, 16]]
        kwargs["encoder"] = encoder
    elif case == "block_size":
        kwargs["encoder"] = _encoder_config(encoder_attention_block_size=512)
    elif case == "no_buckets":
        encoder = _encoder_config()
        encoder.num_encoder_input_buckets = []
        kwargs["encoder"] = encoder
    elif case == "small_bucket":
        # At encoder DP 1, a 1280-token bucket holds 2 crops; an image can
        # need 5 (the base crop and a 2 x 2 grid).
        kwargs["encoder"] = _encoder_config(num_encoder_input_buckets=[1280])
    with pytest.raises(ValueError, match=match):
        _validate(**kwargs)


def test_prefill_must_take_one_step():
    """A chunked, segmented or prefix-cached prefill is refused."""
    check = _factory.check_prefill_in_one_step
    check(4096, 4096, False, False)
    check(8192, 4096, False, False)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(4096, 4096, True, False)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        check(2048, 4096, False, False)
    with pytest.raises(ValueError, match="prefix caching"):
        check(4096, 4096, False, True)


def test_engine_config_checks():
    """The engine checks read the vLLM config, and pass outside an engine."""
    from types import SimpleNamespace

    check = _factory.check_engine_config
    check(None)

    def engine(**overrides):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(
                cache_dtype="auto", enable_prefix_caching=False
            ),
            speculative_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            model_config=SimpleNamespace(max_model_len=4096),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            additional_config={"neuron_config": {}},
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    check(engine())
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(
            engine(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8_e4m3", enable_prefix_caching=False
                )
            )
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        check(engine(speculative_config=object()))
    # A step budget below the model length turns segmented prefill on by
    # default, which the model refuses.
    with pytest.raises(ValueError, match="segmented prefill"):
        check(engine(scheduler_config=SimpleNamespace(max_num_batched_tokens=2048)))
    with pytest.raises(ValueError, match="prefix caching"):
        check(
            engine(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            )
        )


def test_weight_mappings_cover_checkpoint():
    """The mappings name checkpoint tensors and cover all the used ones."""
    model = _local_src.load("model")
    vision = _local_src.load("vision_encoder")
    keys = _reference.weight_map_keys()

    text_mappings = model.LlavaNextForConditionalGeneration.build_text_weight_mappings(
        32, tie_word_embeddings=False
    )
    vision_mappings = vision.LlavaNextVisionEncoder.build_weight_mappings(23)

    mapped = set()
    for mappings in (text_mappings, vision_mappings):
        for value in mappings.values():
            mapped.update([value] if isinstance(value, str) else value)
    assert mapped <= keys, sorted(mapped - keys)[:5]

    # The selected feature (layer -2, class token dropped) does not use the
    # last vision layer or post_layernorm.
    unused = {k for k in keys - mapped}
    assert unused
    for key in unused:
        assert key.startswith(f"{_reference.HF_VISION_PREFIX}.encoder.layers.23.") or (
            key.startswith(f"{_reference.HF_VISION_PREFIX}.post_layernorm.")
        ), key
    assert text_mappings["lm_head.weight"] == _reference.HF_LM_HEAD_KEY
