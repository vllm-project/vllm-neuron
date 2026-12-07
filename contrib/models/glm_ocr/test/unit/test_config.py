# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the GLM-OCR contrib model. CPU only.

These tests check:

1. ``GlmOcrTextConfig.from_configs`` maps the text config of the pinned
   checkpoint, from each form that callers give (the HF ``GlmOcrConfig``, a
   ``config.json`` dict, a ``config.json`` path and a checkpoint directory).
2. The config and the factory reject what this model does not implement:
   attention bias, an activation other than SiLU, tied embeddings, a RoPE type
   other than ``default``, partial rotation, M-RoPE sections that do not cover
   the head, a quantization other than BF16, an encoder config, and a chunked
   prefill without segmented prefill.
3. The TP degrees that the model accepts and rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from the copy in
``test/glm_ocr_reference.py``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/glm_ocr/test/unit -v
"""

import importlib.util
import json
import pathlib
import re
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_glm_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("glm_ocr_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of zai-org/GLM-OCR.
EXPECTED = {
    "hidden_size": 1536,
    "intermediate_size": 4608,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 59392,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 131072,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
    "rope_theta": 10000.0,
    "rope_type": "default",
    "partial_rotary_factor": 1.0,
    "mrope_section": [16, 24, 24],
    "num_nextn_predict_layers": 1,
    "torch_dtype": torch.bfloat16,
}


def _config_cls():
    return _local_src.load("config").GlmOcrTextConfig


def _check_fields(config) -> None:
    for name, value in EXPECTED.items():
        assert getattr(config, name) == value, name


def test_from_configs_maps_pinned_config(tmp_path):
    """Every config form gives the text config of the pinned checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    GlmOcrTextConfig = _config_cls()
    config_dict = _reference.pinned_config_dict()
    neuron_config = NeuronConfig()

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config_dict))
    forms = [
        _reference.hf_config(config_dict),
        config_dict,
        str(path),
        str(tmp_path),
    ]
    for form in forms:
        config = GlmOcrTextConfig.from_configs(form, neuron_config)
        _check_fields(config)
        assert config.neuron_config is neuron_config


def _text_override(**changes) -> dict:
    config = _reference.pinned_config_dict()
    for key, value in changes.items():
        if key == "rope_parameters":
            config["text_config"]["rope_parameters"].update(value)
        else:
            config["text_config"][key] = value
    return config


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
        ({"rope_parameters": {"partial_rotary_factor": 0.5}}, "partial_rotary"),
        ({"rope_parameters": {"mrope_section": [16, 16, 16]}}, "mrope_section"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
    ],
)
def test_config_rejects_unsupported(changes, message):
    """The config rejects a text decoder that the model does not implement."""
    GlmOcrTextConfig = _config_cls()
    with pytest.raises(ValueError, match=message):
        GlmOcrTextConfig.from_configs(_text_override(**changes))


def test_config_rejects_tied_embeddings():
    """The model loads the separate lm_head, so it rejects tied embeddings."""
    GlmOcrTextConfig = _config_cls()
    config = _reference.pinned_config_dict()
    config["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        GlmOcrTextConfig.from_configs(config)


def test_factory_rejects_unsupported():
    """The factory rejects a quantization other than BF16 and an encoder config."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    Factory = _local_src.load().GlmOcrForConditionalGeneration
    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    Factory._validate_config(NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="not supported for GLM-OCR"):
        Factory._validate_config(NeuronConfig(quantization="fp8"))

    hf_config = _reference.hf_config(_reference.pinned_config_dict())
    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory.from_configs(
            hf_config,
            text_neuron_config=NeuronConfig(),
            encoder_neuron_config=EncoderNeuronConfig(),
        )


def test_factory_rejects_chunked_prefill_without_segments():
    """A chunked prefill needs segmented prefill; a one-step prefill does not."""
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1000, 2048, segmented_prefill=False)

    # The model runner's decision for the cases above: the tested setup
    # (2048-token steps at a 2048-token model length) prefills in one step.
    assert not segmented_prefill_enabled({}, 2048, 2048, "auto")
    assert segmented_prefill_enabled({}, 1024, 2048, "auto")
    assert not segmented_prefill_enabled({}, 1000, 2048, "auto")


def test_tp_degrees():
    """The TP degree must fit the Q heads, the KV heads, the MLP and the vocabulary."""
    check_tp = _local_src.load("model")._check_tp
    config = _config_cls().from_configs(_reference.pinned_config_dict())
    for world_size in (1, 2, 4, 8, 16):
        check_tp(config, world_size)
    for world_size in (3, 6, 12, 32):
        with pytest.raises(ValueError):
            check_tp(config, world_size)


def test_checkpoint_is_pinned_revision():
    """The integration test, the README and src/README.md pin the same revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert revision in text, readme
        # No other 40-hex revision appears.
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) == {revision}, readme
