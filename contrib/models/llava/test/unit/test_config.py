# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping, config and factory checks, and checkpoint keys. CPU only.

These tests check:

1. ``LlavaConfig.from_configs`` maps the pinned ``config.json`` (a sparse
   file, whose other fields are the HF defaults) and the HF ``LlavaConfig``
   object of transformers 5 to the same values.
2. The config and the factory reject what the implementation does not compute.
3. The engine checks reject chunked or segmented prefill, prefix caching, an
   FP8 KV cache, LoRA, speculative decoding and decode context parallelism.
4. The weight mappings cover the tensor names of the pinned checkpoint (read
   from its index file, without the weights), and the layout detection finds
   the three key layouts of llava-hf checkpoints.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/unit -v
"""

import copy
import types

import llava_test_utils as utils
import pytest
import torch
from _local_src import src_module

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

NUM_TEXT_LAYERS = 32
NUM_VISION_LAYERS = 24
NUM_VISION_LAYERS_USED = 23


def _encoder_config(**overrides) -> EncoderNeuronConfig:
    values = {
        "num_encoder_input_buckets": [576],
        "encoder_attention_block_size": 576,
    }
    values.update(overrides)
    return EncoderNeuronConfig(**values)


def _pinned(**changes) -> dict:
    """Return a copy of the pinned config with nested changes ("a.b": value)."""
    config = copy.deepcopy(utils.PINNED_CONFIG)
    for key, value in changes.items():
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return config


# ---------------------------------------------------------------------------
# Config mapping
# ---------------------------------------------------------------------------


def _assert_7b_values(cfg) -> None:
    t, v = cfg.text_config, cfg.vision_config
    assert (t.hidden_size, t.intermediate_size) == (4096, 11008)
    assert t.num_hidden_layers == NUM_TEXT_LAYERS
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (32, 32, 128)
    assert t.vocab_size == 32064
    assert t.rope_theta == 10000.0
    assert t.rms_norm_eps == 1e-5
    assert t.tie_word_embeddings is False
    assert t.torch_dtype == torch.bfloat16

    assert (v.hidden_size, v.intermediate_size) == (1024, 4096)
    assert (v.num_attention_heads, v.head_dim) == (16, 64)
    assert (v.image_size, v.patch_size) == (336, 14)
    assert v.num_patches == utils.NUM_IMAGE_TOKENS
    assert v.num_positions == utils.NUM_IMAGE_TOKENS + 1
    assert v.patch_dim == 3 * 14 * 14
    assert v.vision_feature_layer == -2
    assert v.num_layers_used == NUM_VISION_LAYERS_USED
    assert v.hidden_act == "quick_gelu"
    assert v.text_hidden_size == 4096
    assert v.torch_dtype == torch.bfloat16
    assert cfg.image_token_id == utils.IMAGE_TOKEN_ID


def test_config_from_pinned_config_json():
    """The sparse config.json of the checkpoint maps to the 7B values."""
    LlavaConfig = src_module("config").LlavaConfig

    cfg = LlavaConfig.from_configs(
        utils.PINNED_CONFIG,
        text_neuron_config=NeuronConfig(),
        encoder_neuron_config=_encoder_config(),
    )
    _assert_7b_values(cfg)
    assert cfg.vision_config.neuron_config.encoder_attention_block_size == 576


def test_config_from_hf_config_object():
    """The HF LlavaConfig of transformers 5 maps to the same values."""
    LlavaConfig = src_module("config").LlavaConfig

    hf = utils.hf_config(utils.PINNED_CONFIG)
    # transformers 5 keeps the RoPE settings under rope_parameters.
    assert hf.text_config.to_dict().get("rope_parameters") is not None
    _assert_7b_values(LlavaConfig.from_configs(hf))


def test_config_reads_checkpoint_directory(tmp_path):
    """from_configs also takes a checkpoint directory or a config.json path."""
    import json

    LlavaConfig = src_module("config").LlavaConfig

    (tmp_path / "config.json").write_text(json.dumps(utils.PINNED_CONFIG))
    _assert_7b_values(LlavaConfig.from_configs(str(tmp_path)))
    _assert_7b_values(LlavaConfig.from_configs(str(tmp_path / "config.json")))


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"text_config.model_type": "mistral"}, "text_config model_type"),
        ({"text_config.hidden_act": "gelu"}, "hidden_act 'gelu'"),
        ({"text_config.attention_bias": True}, "no attention bias"),
        ({"text_config.mlp_bias": True}, "no MLP bias"),
        (
            {"text_config.rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            "rope_scaling type 'linear'",
        ),
        ({"vision_config.model_type": "siglip_vision_model"}, "vision_config model"),
        ({"vision_config.hidden_act": "gelu"}, "Vision hidden_act"),
        ({"vision_config.image_size": 330}, "not a multiple of patch_size"),
        ({"vision_feature_select_strategy": "full"}, "select_strategy"),
        ({"vision_feature_layer": [-2, -5]}, "list vision_feature_layer"),
        ({"vision_feature_layer": 30}, "out of range"),
        ({"projector_hidden_act": "relu"}, "projector_hidden_act"),
        ({"multimodal_projector_bias": False}, "multimodal_projector_bias"),
    ],
)
def test_config_rejects_unsupported(changes, match):
    """The config rejects a checkpoint that the implementation does not compute."""
    LlavaConfig = src_module("config").LlavaConfig

    with pytest.raises(ValueError, match=match):
        LlavaConfig.from_configs(_pinned(**changes))


def test_config_rejects_encoder_block_size():
    """One encoder attention block must hold the 576 tokens of one image."""
    LlavaConfig = src_module("config").LlavaConfig

    with pytest.raises(ValueError, match="encoder_attention_block_size"):
        LlavaConfig.from_configs(
            utils.PINNED_CONFIG,
            encoder_neuron_config=_encoder_config(
                num_encoder_input_buckets=[1024], encoder_attention_block_size=1024
            ),
        )


# ---------------------------------------------------------------------------
# Factory and engine checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text_kwargs, encoder, match",
    [
        ({"quantization": "fp8"}, "default", "Quantization 'fp8'"),
        ({"attention_dp_size": 2}, "default", "attention_dp_size=2"),
        ({"lm_head_dp_size": 2}, "default", "lm_head_dp_size=2"),
        ({"fp8_packed_kv": True}, "default", "fp8_packed_kv"),
        ({"kv_segment_size_buckets": [512]}, "default", "segmented prefill"),
        ({}, None, "needs an encoder config"),
        ({}, {"mm_encoder_only": True}, "one engine"),
        ({}, {"mm_language_model_only": True}, "one engine"),
        (
            {},
            {
                "num_encoder_input_buckets": None,
                "encoder_graph_shapes": [[576, 2]],
            },
            "encoder_graph_shapes",
        ),
        ({}, {"num_encoder_input_buckets": []}, "empty"),
        ({}, {"num_encoder_input_buckets": [288, 576]}, r"\[288\] are smaller"),
    ],
)
def test_factory_rejects_unsupported(text_kwargs, encoder, match):
    """The factory rejects Neuron settings that the model does not implement."""
    factory = src_module("factory").LlavaForConditionalGeneration

    text_config = types.SimpleNamespace(
        quantization=None,
        attention_dp_size=1,
        embedding_dp_size=1,
        mlp_dp_size=1,
        lm_head_dp_size=1,
        fp8_packed_kv=False,
        gk_decode=False,
        enable_decode_sequence_parallel=False,
        kv_segment_size_buckets=None,
    )
    for key, value in text_kwargs.items():
        setattr(text_config, key, value)
    if encoder == "default":
        encoder_config = _encoder_config()
    elif encoder is None:
        encoder_config = None
    else:
        encoder_config = _encoder_config(**encoder)
    with pytest.raises(ValueError, match=match):
        factory._validate_config(utils.PINNED_CONFIG, text_config, encoder_config)


def test_factory_rejects_quantized_checkpoint():
    factory = src_module("factory").LlavaForConditionalGeneration

    config = _pinned(quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="quantized checkpoints"):
        factory._validate_config(config, NeuronConfig(), _encoder_config())


def test_factory_accepts_tested_setup():
    """The tested setup passes, with None or "bf16" as the quantization."""
    factory = src_module("factory").LlavaForConditionalGeneration

    for quantization in (None, "bf16"):
        factory._validate_config(
            utils.PINNED_CONFIG,
            NeuronConfig(quantization=quantization),
            _encoder_config(),
        )
    factory._validate_config(
        utils.PINNED_CONFIG,
        NeuronConfig(),
        _encoder_config(num_encoder_input_buckets=[576, 2304]),
    )


def test_prefill_in_one_step():
    """Chunked prefill, segmented prefill and prefix caching are rejected."""
    check = src_module("factory").check_prefill_in_one_step

    check(2048, 2048, False, False)
    check(4096, 2048, False, False)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(2048, 2048, True, False)
    with pytest.raises(ValueError, match="smaller than"):
        check(1024, 2048, False, False)
    with pytest.raises(ValueError, match="prefix caching"):
        check(2048, 2048, False, True)


def _vllm_config(**changes):
    config = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(
            cache_dtype="auto", enable_prefix_caching=False
        ),
        speculative_config=None,
        lora_config=None,
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        model_config=types.SimpleNamespace(max_model_len=2048),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=2048),
        additional_config={"neuron_config": {}},
    )
    for key, value in changes.items():
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = getattr(node, part)
        setattr(node, parts[-1], value)
    return config


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"cache_config.cache_dtype": "fp8_e4m3"}, "KV cache in BF16"),
        ({"speculative_config": object()}, "speculative decoding"),
        ({"lora_config": object()}, "LoRA"),
        (
            {"parallel_config.decode_context_parallel_size": 2},
            "decode context parallelism",
        ),
        # Below the model length, vLLM Neuron turns segmented prefill on.
        ({"scheduler_config.max_num_batched_tokens": 1024}, "segmented prefill"),
        ({"cache_config.enable_prefix_caching": True}, "prefix caching"),
        (
            {
                "additional_config": {
                    "neuron_config": {"kv_segment_size_buckets": [512]}
                }
            },
            "segmented prefill",
        ),
    ],
)
def test_engine_config_rejects_unsupported(changes, match):
    check = src_module("factory").check_engine_config

    check(None)
    check(_vllm_config())
    with pytest.raises(ValueError, match=match):
        check(_vllm_config(**changes))


# ---------------------------------------------------------------------------
# Checkpoint keys
# ---------------------------------------------------------------------------


def _flatten(mappings: dict) -> set[str]:
    out: set[str] = set()
    for v in mappings.values():
        out.update(v if isinstance(v, list) else [v])
    return out


def test_weight_mappings_cover_pinned_checkpoint():
    """Every mapped key is in the pinned checkpoint, and every tensor has a use.

    The only unused tensors are vision layer 23 and post_layernorm. LLaVA reads
    the features of layer -2, so HF does not use them either.
    """
    model_module = src_module("model")
    vision_module = src_module("vision_encoder")

    index = utils.read_json(utils.resolve_processor_dir(), utils.INDEX_FILE)
    names = set(index["weight_map"])
    layout = model_module.detect_checkpoint_layout(names)
    assert layout == {
        "text": "language_model.model",
        "lm_head": "language_model.lm_head.weight",
        "vision": "vision_tower.vision_model",
        "projector": "multi_modal_projector",
    }

    text = model_module.LlavaForConditionalGeneration.build_text_weight_mappings(
        NUM_TEXT_LAYERS, False, layout
    )
    vision = vision_module.LlavaVisionModel.build_weight_mappings(
        NUM_VISION_LAYERS_USED, layout["vision"], layout["projector"]
    )
    mapped = _flatten(text) | _flatten(vision)
    missing = sorted(mapped - names)
    assert not missing, f"Mapped keys are not in the checkpoint: {missing[:10]}"

    prefix = layout["vision"]
    last = f"{prefix}.encoder.layers.{NUM_VISION_LAYERS - 1}."
    unused = sorted(
        n
        for n in names - mapped
        if not n.startswith(last) and not n.startswith(f"{prefix}.post_layernorm.")
    )
    assert not unused, f"Checkpoint tensors without a mapping: {unused[:10]}"


@pytest.mark.parametrize(
    "text, lm_head, vision, projector",
    [
        (
            "language_model.model",
            "language_model.lm_head.weight",
            "vision_tower.vision_model",
            "multi_modal_projector",
        ),
        (
            "model.language_model",
            "lm_head.weight",
            "model.vision_tower.vision_model",
            "model.multi_modal_projector",
        ),
        (
            "language_model.model",
            "language_model.lm_head.weight",
            "vision_tower",
            "multi_modal_projector",
        ),
    ],
)
def test_detect_checkpoint_layout(text, lm_head, vision, projector):
    """The three key layouts of llava-hf checkpoints are found part by part."""
    detect = src_module("model").detect_checkpoint_layout

    names = {
        f"{text}.embed_tokens.weight",
        lm_head,
        f"{vision}.embeddings.class_embedding",
        f"{projector}.linear_1.weight",
    }
    assert detect(names) == {
        "text": text,
        "lm_head": lm_head,
        "vision": vision,
        "projector": projector,
    }
    with pytest.raises(ValueError, match="vision tower"):
        detect(names - {f"{vision}.embeddings.class_embedding"})


def test_text_mappings_need_lm_head_or_tied_embeddings():
    model_module = src_module("model")
    build = model_module.LlavaForConditionalGeneration.build_text_weight_mappings

    layout = {"text": "language_model.model", "lm_head": None}
    with pytest.raises(ValueError, match="no lm_head weight"):
        build(1, False, layout)
    tied = build(1, True, layout)
    assert tied["lm_head.weight"] == "language_model.model.embed_tokens.weight"
