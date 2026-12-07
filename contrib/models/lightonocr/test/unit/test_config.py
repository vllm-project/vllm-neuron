# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the LightOnOCR contrib model. CPU only.

These tests check:

1. ``LightOnOCRConfig.from_configs`` maps the text, vision and projector
   fields of the pinned checkpoint, from each form that callers give (the
   ``AutoConfig`` object that vLLM builds, a dict and a checkpoint path).
2. The configs reject what this model does not implement: a text activation
   other than SiLU, attention bias, a sliding window, a RoPE type other than
   ``default``, a projector bias or activation other than GELU, a vision
   feature layer other than the last, and encoder block sizes that the
   vision encoder cannot run.
3. The factory rejects a quantization other than BF16, a missing encoder
   config, the disaggregated encoder roles, and a chunked prefill without
   segmented prefill.
4. The weight mappings cover every tensor of the pinned checkpoint. The tied
   lm_head reads the embedding, as HF does, so only ``lm_head.weight`` stays
   unread.

The tests read ``config.json`` of the pinned revision and the safetensors
header from ``LIGHTONOCR_CHECKPOINT_DIR``, or from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/lightonocr/test/unit -v
"""

import copy
import importlib.util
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
    name = "contrib_lightonocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("lightonocr_reference")

# The text decoder and the vision tower of LightOnOCR-1B-1025.
EXPECTED_TEXT = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 8192,
    "rope_theta": 1000000,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
}
EXPECTED_VISION = {
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "head_dim": 64,
    "patch_size": 14,
    "image_size": 1540,
    "rope_theta": 10000,
    "hidden_act": "silu",
    "spatial_merge_size": 2,
    "out_hidden_size": 1024,
    "projector_rms_norm_eps": 1e-6,
}


def _config_module():
    return _local_src.load("config")


def _check_fields(cfg):
    for key, value in EXPECTED_TEXT.items():
        assert getattr(cfg.text_config, key) == pytest.approx(value), key
    for key, value in EXPECTED_VISION.items():
        assert getattr(cfg.vision_config, key) == pytest.approx(value), key
    assert cfg.image_token_id == _reference.IMAGE_TOKEN_ID
    assert cfg.text_config.torch_dtype == torch.bfloat16
    assert cfg.vision_config.torch_dtype == torch.bfloat16


def test_config_maps_checkpoint():
    """from_configs maps the pinned config.json, from every caller form."""
    from transformers import AutoConfig

    LightOnOCRConfig = _config_module().LightOnOCRConfig
    raw = _reference.read_config_json()
    assert raw["architectures"] == [_reference.ARCHITECTURE]
    assert "quantization_config" not in raw
    config_dir = str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)

    # vLLM builds the HF config with AutoConfig: Mistral3Config for "mistral3".
    for source in (AutoConfig.from_pretrained(config_dir), raw, config_dir):
        _check_fields(LightOnOCRConfig.from_configs(source))


def _raw_with(text=None, vision=None, top=None) -> dict:
    raw = copy.deepcopy(_reference.read_config_json())
    raw["text_config"].update(text or {})
    raw["vision_config"].update(vision or {})
    raw.update(top or {})
    return raw


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"text": {"hidden_act": "gelu"}}, "hidden_act"),
        ({"text": {"attention_bias": True}}, "attention_bias"),
        ({"text": {"use_sliding_window": True}}, "use_sliding_window"),
        (
            {"text": {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}},
            "rope_type",
        ),
        ({"top": {"multimodal_projector_bias": True}}, "projector_bias"),
        ({"top": {"projector_hidden_act": "silu"}}, "projector_hidden_act"),
        ({"top": {"vision_feature_layer": -2}}, "vision_feature_layer"),
        ({"vision": {"head_dim": 128}}, "head_dim"),
        ({"vision": {"hidden_act": "relu"}}, "hidden_act"),
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """The configs reject the settings that the model does not implement."""
    LightOnOCRConfig = _config_module().LightOnOCRConfig
    with pytest.raises(ValueError, match=match):
        LightOnOCRConfig.from_configs(_raw_with(**overrides))


@pytest.mark.parametrize(
    "block_size, buckets, match",
    [
        (12000, [12000], "multiple of 128"),
        (1024, [2048], "larger than"),
    ],
)
def test_vision_config_rejects_block_sizes(block_size, buckets, match):
    """The vision encoder needs a 128-aligned block that holds each bucket."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    LightOnOCRConfig = _config_module().LightOnOCRConfig
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=buckets, encoder_attention_block_size=block_size
    )
    with pytest.raises(ValueError, match=match):
        LightOnOCRConfig.from_configs(
            _reference.read_config_json(), vision_neuron_config=encoder_config
        )


def test_factory_rejects_unsupported_config():
    """The factory rejects quantization, a missing encoder config and EPD roles."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    Factory = _local_src.load().LightOnOCRForConditionalGeneration
    encoder = EncoderNeuronConfig(
        num_encoder_input_buckets=[12288], encoder_attention_block_size=12288, tp_size=8
    )
    with pytest.raises(ValueError, match="Quantization"):
        Factory._validate_config(NeuronConfig(quantization="fp8"), encoder)
    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory._validate_config(NeuronConfig(), None)
    for role in ("mm_encoder_only", "mm_language_model_only"):
        roles = EncoderNeuronConfig(
            num_encoder_input_buckets=[12288],
            encoder_attention_block_size=12288,
            **{role: True},
        )
        with pytest.raises(ValueError, match="one engine"):
            Factory._validate_config(NeuronConfig(), roles)
    Factory._validate_config(NeuronConfig(), encoder)
    Factory._validate_config(NeuronConfig(quantization="bf16"), encoder)


def test_prefill_chunking_check():
    """A prefill chunk without segmented prefill is rejected."""
    check = _local_src.load("factory").check_prefill_chunking
    check(8192, 8192, None)
    check(16384, 8192, None)
    check(1024, 8192, [1024])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 8192, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 8192, [])


def _checkpoint_keys() -> set[str]:
    """Return the tensor names of the pinned checkpoint, from the header only."""
    local = _reference.local_checkpoint_dir()
    if local is not None:
        return _reference.safetensors_keys(local)
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(
        _reference.MODEL_ID, revision=_reference.REVISION
    )
    return set(metadata.weight_map)


def test_weight_mappings_cover_checkpoint():
    """The text and vision mappings read every checkpoint tensor but lm_head."""
    model_module = _local_src.load("model")
    vision_module = _local_src.load("vision_encoder")
    raw = _reference.read_config_json()

    text = model_module.LightOnOCRForConditionalGeneration.build_text_weight_mappings(
        raw["text_config"]["num_hidden_layers"], tie_word_embeddings=True
    )
    vision = vision_module.LightOnOCRVisionModel.build_weight_mappings(
        raw["vision_config"]["num_hidden_layers"]
    )
    used = set()
    for source in list(text.values()) + list(vision.values()):
        used.update(source if isinstance(source, list) else [source])
    keys = _checkpoint_keys()
    assert not used - keys, (
        f"Mapped keys not in the checkpoint: {sorted(used - keys)[:8]}"
    )
    assert keys - used == {_reference.HF_LM_HEAD_KEY}, sorted(keys - used)[:8]
    assert text["lm_head.weight"] == f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
