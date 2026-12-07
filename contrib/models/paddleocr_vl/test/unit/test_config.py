# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the PaddleOCR-VL contrib model. CPU only.

These tests check:

1. ``PaddleOCRVLConfig.from_configs`` maps the text and vision fields of the
   pinned checkpoint, from each form that callers give: the ``AutoConfig``
   object that vLLM builds, the flat ``config.json`` dict and its path.
2. The configs reject what this model does not implement: projection bias, a
   text activation other than SiLU, a RoPE type other than ``default``, M-RoPE
   sections that do not fill ``head_dim / 2``, and a vision activation other
   than the tanh GELU.
3. The factory rejects a quantization other than BF16, a missing encoder
   config, the disaggregated encoder roles, encoder graph lists, block sizes
   that the vision encoder cannot run, and a chunked prefill without segmented
   prefill. The TP check passes 1, 2, 4 and 8 and rejects the other sizes.
4. The weight mappings cover every tensor of the pinned checkpoint, except
   the SigLIP pooling head and the packing position table, which the model
   forward does not use. Every checkpoint tensor is BF16.

The tests read ``config.json`` of the pinned revision and the safetensors
header from ``PADDLEOCR_VL_CHECKPOINT_DIR``, or from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/paddleocr_vl/test/unit -v
"""

import copy
import importlib.util
import os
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
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("paddleocr_vl_reference")

EXPECTED_TEXT = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 18,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 103424,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-5,
    "torch_dtype": torch.bfloat16,
}
EXPECTED_VISION = {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "head_dim": 72,
    "patch_size": 14,
    "image_size": 384,
    "num_grid_per_side": 27,
    "patch_dim": 588,
    "spatial_merge_size": 2,
    "layer_norm_eps": 1e-6,
    "out_hidden_size": 1024,
}
# The checkpoint tensors that no parameter reads (see the module docstring).
NUM_IGNORED_TENSORS = 12


def _check_config(cfg):
    tc, vc = cfg.text_config, cfg.vision_config
    for name, value in EXPECTED_TEXT.items():
        assert getattr(tc, name) == value, name
    assert tc.rope_parameters["rope_theta"] == 500000
    assert tc.rope_parameters["rope_type"] == "default"
    assert list(tc.rope_parameters["mrope_section"]) == [16, 24, 24]
    for name, value in EXPECTED_VISION.items():
        assert getattr(vc, name) == value, name
    assert cfg.image_token_id == _reference.IMAGE_TOKEN_ID
    assert cfg.vision_start_token_id == _reference.VISION_START_ID
    assert cfg.vision_end_token_id == _reference.VISION_END_ID


def test_config_maps_pinned_checkpoint():
    """from_configs maps config.json from a path, a dict and the AutoConfig object."""
    from transformers import AutoConfig

    config_cls = _local_src.load().PaddleOCRVLConfig
    path = _reference.checkpoint_file("config.json")
    _check_config(config_cls.from_configs(path))
    _check_config(config_cls.from_configs(_reference.read_config_json()))

    hf_config = AutoConfig.from_pretrained(os.path.dirname(path))
    _check_config(config_cls.from_configs(hf_config))
    # The transformers config ties the LM head for this checkpoint, which has
    # a separate lm_head.weight. The model therefore decides the head from
    # the checkpoint keys, and the HF reference unties it.
    assert _reference.read_config_json()["tie_word_embeddings"] is False
    assert hf_config.tie_word_embeddings is True


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("use_bias", True, "use_bias"),
        ("hidden_act", "gelu", "hidden_act"),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}, "RoPE type"),
        ("rope_scaling", {"mrope_section": [16, 16, 16]}, "mrope_section"),
    ],
    ids=["bias", "activation", "rope_type", "mrope_section"],
)
def test_text_config_rejects_unsupported(key, value, match):
    """The text config rejects the settings that this model does not implement."""
    config_cls = _local_src.load().PaddleOCRVLConfig
    raw = copy.deepcopy(_reference.read_config_json())
    raw[key] = value
    with pytest.raises(ValueError, match=match):
        config_cls.from_configs(raw)


def test_vision_config_rejects_other_activation():
    config_cls = _local_src.load().PaddleOCRVLConfig
    raw = copy.deepcopy(_reference.read_config_json())
    raw["vision_config"]["hidden_act"] = "gelu"
    with pytest.raises(ValueError, match="gelu_pytorch_tanh"):
        config_cls.from_configs(raw)


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    kwargs = {"num_encoder_input_buckets": [8192], "encoder_attention_block_size": 1024}
    kwargs.update(overrides)
    return EncoderNeuronConfig(**kwargs)


@pytest.mark.parametrize(
    "text_kwargs, encoder, match",
    [
        ({"quantization": "fp8"}, "default", "Quantization"),
        ({}, None, "needs encoder_neuron_config"),
        ({}, {"mm_encoder_only": True}, "one engine"),
        ({}, {"mm_language_model_only": True}, "one engine"),
        (
            {},
            {"num_encoder_input_buckets": None, "encoder_graph_shapes": [[1024, 8]]},
            "explicit num_encoder_input_buckets",
        ),
        ({}, {"encoder_attention_block_size": 1000}, "multiple of 128"),
        (
            {},
            {"num_encoder_input_buckets": [512], "encoder_attention_block_size": 1024},
            "smaller than encoder_attention_block_size",
        ),
    ],
    ids=[
        "quantization",
        "no_encoder_config",
        "encoder_only",
        "language_only",
        "graph_shapes",
        "block_size",
        "bucket_below_block",
    ],
)
def test_factory_rejects_unsupported_config(text_kwargs, encoder, match):
    """The factory rejects the Neuron configs that this model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().PaddleOCRVLForConditionalGeneration
    if encoder == "default":
        encoder_config = _encoder_config()
    elif encoder is None:
        encoder_config = None
    else:
        encoder_config = _encoder_config(**encoder)
    with pytest.raises(ValueError, match=match):
        factory._validate_config(NeuronConfig(**text_kwargs), encoder_config)


def test_factory_accepts_tested_config():
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().PaddleOCRVLForConditionalGeneration
    factory._validate_config(NeuronConfig(), _encoder_config())
    factory._validate_config(NeuronConfig(quantization="bf16"), _encoder_config())


def test_chunked_prefill_needs_segmented_prefill():
    """A prompt prefills in one step unless segmented prefill is on."""
    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, None)
    check(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(512, 2048, None)


@pytest.mark.parametrize("tp", [1, 2, 3, 4, 8, 16])
def test_tensor_parallel_sizes(tp):
    """TP 1, 2, 4 and 8 shard the text decoder. TP 16 leaves 1 Q head per rank."""
    config_mod = _local_src.load("config")
    cfg = config_mod.PaddleOCRVLConfig.from_configs(_reference.read_config_json())
    if tp in (1, 2, 4, 8):
        config_mod.check_tensor_parallel_size(cfg.text_config, tp)
    else:
        with pytest.raises(ValueError, match=f"tensor_parallel_size={tp}"):
            config_mod.check_tensor_parallel_size(cfg.text_config, tp)


def test_weight_mapping_covers_checkpoint():
    """Each used checkpoint tensor maps to exactly one parameter.

    The checkpoint also has the SigLIP pooling head and a packing position
    table. The model forward does not use them, and the test checks that
    only these keys stay unread.
    """
    model_mod = _local_src.load("model")
    vision_mod = _local_src.load("vision_encoder")
    cfg = _reference.read_config_json()
    dtypes = _reference.checkpoint_tensor_dtypes()
    names = set(dtypes)

    text = model_mod.PaddleOCRVLForConditionalGeneration.build_text_weight_mappings(
        cfg["num_hidden_layers"], has_lm_head=_reference.HF_LM_HEAD_KEY in names
    )
    vision = vision_mod.PaddleOCRVLVisionModel.build_weight_mappings(
        cfg["vision_config"]["num_hidden_layers"]
    )
    used: list[str] = []
    for mapping in (text, vision):
        for keys in mapping.values():
            used.extend(keys if isinstance(keys, list) else [keys])

    assert len(used) == len(set(used)), "A checkpoint key is mapped twice."
    assert not set(used) - names, sorted(set(used) - names)[:8]
    assert text["lm_head.weight"] == _reference.HF_LM_HEAD_KEY
    ignored = {k for k in names if k.startswith(vision_mod.IGNORED_CHECKPOINT_PREFIXES)}
    for prefix in vision_mod.IGNORED_CHECKPOINT_PREFIXES:
        assert any(k.startswith(prefix) for k in ignored), prefix
    assert len(ignored) == NUM_IGNORED_TENSORS, sorted(ignored)
    assert names - set(used) == ignored, sorted(names - set(used) - ignored)[:8]
    assert set(dtypes.values()) == {"BF16"}, set(dtypes.values())
