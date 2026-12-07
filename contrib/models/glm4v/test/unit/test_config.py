# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the GLM-4.6V contrib model. CPU only.

These tests check:

1. ``Glm4vTextConfig.from_configs`` maps the text config of the pinned
   checkpoint from each form that callers give (the HF config object, the
   ``config.json`` dict and a ``config.json`` path).
2. The factory rejects what this model does not implement: a dtype other
   than bfloat16, an activation other than SiLU, a RoPE type other than
   ``default``, M-RoPE sections that do not cover the rotary frequencies, a
   quantized checkpoint, a quantization other than BF16, and a chunked
   prefill without segmented prefill. It takes the text Neuron config when the
   runner passes an encoder config.
3. The TP degrees that the model accepts and rejects.
4. The tests and the READMEs pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from
``GLM4V_CHECKPOINT_PATH``, or download it from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/glm4v/test/unit -v
"""

import copy
import importlib.util
import os
import pathlib
import re
import sys

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_glm4v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("glm4v_test_utils")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of GLM-4.6V-Flash.
EXPECTED = {
    "vocab_size": 151552,
    "hidden_size": 4096,
    "intermediate_size": 13696,
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "rotary_dim": 64,
    "max_position_embeddings": 131072,
    "mrope_section": [8, 12, 12],
    "rope_type": "default",
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "torch_dtype": torch.bfloat16,
}


def _config_cls():
    return _local_src.load("config").Glm4vTextConfig


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-5)
    assert cfg.rope_theta == pytest.approx(500000.0)
    assert cfg.partial_rotary_factor == pytest.approx(0.5)


def _config_dict() -> dict:
    return copy.deepcopy(_utils.load_config_dict(_utils.metadata_path()))


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from transformers import AutoConfig

    Config = _config_cls()
    ckpt = _utils.metadata_path()
    config_dict = _config_dict()
    assert config_dict["architectures"] == [_utils.ARCHITECTURE]

    neuron_config = NeuronConfig()
    from_dict = Config.from_configs(config_dict, neuron_config)
    from_path = Config.from_configs(os.path.join(ckpt, "config.json"))
    # The object that vLLM passes: transformers keeps the RoPE settings in
    # text_config.rope_parameters and writes "dtype" for "torch_dtype".
    from_hf = Config.from_configs(AutoConfig.from_pretrained(ckpt))
    for cfg in (from_dict, from_path, from_hf):
        _check_fields(cfg)
    assert from_dict.neuron_config is neuron_config


def test_config_needs_text_config():
    """A config without text_config is not a GLM-4.6V config."""
    config_dict = _config_dict()
    config_dict.pop("text_config")
    with pytest.raises(ValueError, match="text_config"):
        _config_cls().from_configs(config_dict)


def _with_text(**text_overrides) -> dict:
    config_dict = _config_dict()
    config_dict["text_config"].update(text_overrides)
    return config_dict


def _with_rope(**rope_overrides) -> dict:
    config_dict = _config_dict()
    config_dict["text_config"]["rope_parameters"].update(rope_overrides)
    return config_dict


@pytest.mark.parametrize(
    "config_dict_fn, neuron_config, match",
    [
        (lambda: _with_text(dtype="float32"), None, "bfloat16"),
        (lambda: _with_text(hidden_act="gelu"), None, "silu"),
        (lambda: _with_rope(rope_type="yarn", factor=4.0), None, "default RoPE"),
        (lambda: _with_rope(mrope_section=[8, 12, 8]), None, "mrope_section"),
        # 128 * 65 / 128 = 65 rotary dimensions: an odd count cannot pair.
        (
            lambda: _with_rope(partial_rotary_factor=65 / 128),
            None,
            "Rotary dimension",
        ),
        (
            lambda: {**_config_dict(), "quantization_config": {"quant_method": "fp8"}},
            None,
            "quantized",
        ),
        (_config_dict, NeuronConfig(quantization="fp8"), "bf16"),
    ],
    ids=[
        "dtype",
        "activation",
        "rope_type",
        "mrope_section",
        "rotary_factor",
        "quantization_config",
        "quantization_label",
    ],
)
def test_factory_rejects_unsupported(config_dict_fn, neuron_config, match):
    """The factory stops at an unsupported config before it builds the model."""
    validate_config = _local_src.load("factory").validate_config
    with pytest.raises(ValueError, match=match):
        validate_config(config_dict_fn(), neuron_config)


def test_factory_accepts_checkpoint_and_uses_text_neuron_config(monkeypatch):
    """The checkpoint config passes, and an encoder config does not change the build.

    The runner passes ``text_neuron_config`` and ``encoder_neuron_config`` for
    a config with a ``vision_config``. The factory builds the text decoder
    with the text config.
    """
    factory = _local_src.load("factory")
    model = _local_src.load("model")
    config_dict = _config_dict()
    factory.validate_config(config_dict, NeuronConfig())
    factory.validate_config(config_dict, NeuronConfig(quantization="bf16"))

    calls = []
    monkeypatch.setattr(
        model.Glm4vTextForCausalLM,
        "from_configs",
        classmethod(lambda cls, hf, nc: calls.append((hf, nc)) or "built"),
    )
    text_nc = NeuronConfig()
    built = factory.Glm4vForConditionalGeneration.from_configs(
        hf_config=config_dict,
        text_neuron_config=text_nc,
        encoder_neuron_config=object(),
    )
    assert built == "built"
    assert calls == [(config_dict, text_nc)]


def test_check_prefill_chunking():
    """A chunked prefill needs segmented prefill. One-step prefill does not."""
    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, None)
    check(4096, 2048, None)
    check(1024, 2048, [1024])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, None)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16, 32])
def test_tensor_parallel_size_accepts_even_split(world_size: int):
    """Each TP size that splits the heads, the MLP and the vocabulary is accepted."""
    model = _local_src.load("model")
    cfg = _config_cls().from_configs(_config_dict())
    model.check_tensor_parallel_size(cfg, world_size)


@pytest.mark.parametrize(
    "world_size, match",
    [
        (3, "32 query heads"),
        (6, "32 query heads"),
        (64, "32 query heads"),
    ],
)
def test_tensor_parallel_size_rejects_uneven_split(world_size: int, match: str):
    """A TP size that does not split the model evenly stops the build."""
    model = _local_src.load("model")
    cfg = _config_cls().from_configs(_config_dict())
    with pytest.raises(ValueError, match=match):
        model.check_tensor_parallel_size(cfg, world_size)


def test_checkpoint_is_pinned_revision():
    """The tests, the READMEs and the serve command pin the same revision."""
    revision = _utils.HF_REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_model = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_model
    assert f'MODEL_ID = "{_utils.MODEL_ID}"' in test_model
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert revision in text, f"{readme.name} does not pin {revision}"
        # No other 40-hex revision is named.
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) == {revision}
    readme = (FOLDER / "README.md").read_text()
    assert f"--revision {revision}" in readme
