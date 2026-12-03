# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the OpenCUA contrib model. CPU only.

These tests check:

1. ``OpenCUATextConfig.from_configs`` maps the text config of the pinned
   checkpoint from each form that callers give: the ``config.json`` dict, the
   checkpoint path, and the checkpoint's own config class (remote code, which
   nests a transformers ``Qwen2Config`` with ``rope_theta`` in
   ``rope_parameters``).
2. The config and the factory reject what this model does not implement: a
   config without ``text_config``, a sliding window, an activation other than
   SiLU, a RoPE type other than the default 1D RoPE, a checkpoint dtype other
   than BF16, a quantization other than BF16, and a chunked prefill without
   segmented prefill.
3. The TP head layout and the MLP chunks at the tested TP 4, and the TP
   degrees that the model rejects.
4. The tests and the READMEs pin the same checkpoint revision.

The tests read the small files of the pinned revision from
``OPENCUA_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

import importlib.util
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
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of OpenCUA-7B.
EXPECTED = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "vocab_size": 152064,
    "max_position_embeddings": 128000,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "hidden_act": "silu",
    "torch_dtype": torch.bfloat16,
}


def _config_cls():
    return _local_src.load("config").OpenCUATextConfig


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"


def _checkpoint_dir() -> str:
    """Return a directory with the pinned config.json and its remote config code."""
    _reference.checkpoint_file("configuration_opencua.py")
    return str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)


def _hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_checkpoint_dir(), trust_remote_code=True)


def _with_text(**text_overrides) -> dict:
    config_json = _reference.read_config_json()
    config_json["text_config"] = dict(config_json["text_config"], **text_overrides)
    return config_json


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    Config = _config_cls()
    config_json = _reference.read_config_json()
    hf_config = _hf_config()

    # The checkpoint's config class nests a transformers Qwen2Config, which
    # keeps rope_theta in rope_parameters.
    assert type(hf_config).__name__ == "OpenCUAConfig"
    assert type(hf_config.text_config).__name__ == "Qwen2Config"
    assert hf_config.text_config.rope_parameters["rope_theta"] == 1000000.0
    assert hf_config.architectures == [_reference.ARCHITECTURE]

    for source in (
        config_json,
        _reference.checkpoint_file("config.json"),
        _checkpoint_dir(),
        hf_config,
    ):
        _check_fields(Config.from_configs(source))


def test_tied_checkpoint_config():
    """A config with tied embeddings gives tie_word_embeddings=True."""
    config_json = _with_text(tie_word_embeddings=True)
    assert _config_cls().from_configs(config_json).tie_word_embeddings is True


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, "RoPE type 'yarn'"),
        ({"rope_parameters": {"rope_type": "linear"}}, "RoPE type 'linear'"),
        (
            {"layer_types": ["full_attention", "sliding_attention"]},
            "layer_types ['full_attention', 'sliding_attention']",
        ),
        ({"torch_dtype": "float32"}, "BF16 checkpoints only"),
        ({"num_key_value_heads": 3}, "not a multiple of num_key_value_heads"),
    ],
)
def test_config_rejects_unsupported(overrides, message):
    """The config rejects features that the model does not implement."""
    with pytest.raises(ValueError, match=re.escape(message)):
        _config_cls().from_configs(_with_text(**overrides))


def test_config_requires_text_config():
    """A config without text_config is not an OpenCUA config."""
    config_json = _reference.read_config_json()
    del config_json["text_config"]
    with pytest.raises(ValueError, match="no text_config"):
        _config_cls().from_configs(config_json)


def test_factory_rejects_unsupported_quantization():
    """The factory rejects a quantization other than BF16 before the build."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().OpenCUAForConditionalGeneration
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="Quantization 'fp8' is not supported"):
        Factory.from_configs(_hf_config(), neuron_config)
    with pytest.raises(ValueError, match="Quantization 'fp8' is not supported"):
        Factory.from_configs(
            hf_config=_hf_config(),
            text_neuron_config=neuron_config,
            encoder_neuron_config=None,
        )


def test_prefill_chunking_check():
    """A chunked prefill needs segmented prefill; a one-step prefill does not."""
    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, None)
    check(4096, 2048, None)
    check(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, [])


@pytest.mark.parametrize(
    "tp, layout",
    [
        (1, (28, 4, 1)),
        (2, (14, 2, 1)),
        (4, (7, 1, 1)),
        (28, (1, 1, 7)),
    ],
)
def test_tp_head_layout(tp, layout):
    """The per-rank head layout: (Q heads, KV heads, ranks per KV head)."""
    tp_head_layout = _local_src.load("model").tp_head_layout
    assert tp_head_layout(28, 4, tp) == layout


@pytest.mark.parametrize(
    "tp, message",
    [
        (3, "does not divide by the TP degree"),
        (8, "does not divide by the TP degree"),
        (7, "is not a multiple of the KV head count"),
    ],
)
def test_tp_head_layout_rejects(tp, message):
    """A TP degree that does not fit the 28 Q heads and 4 KV heads is rejected."""
    tp_head_layout = _local_src.load("model").tp_head_layout
    with pytest.raises(ValueError, match=message):
        tp_head_layout(28, 4, tp)


def test_tested_tp_divides_the_model():
    """TP 4, the tested degree, divides the MLP and the vocabulary.

    Each rank holds 4736 MLP columns, which the MLP splits into chunks of
    4096 and 640 for the prefill kernel.
    """
    model = _local_src.load("model")
    weight_loaders = _local_src.load("weight_loaders")
    assert EXPECTED["intermediate_size"] % 4 == 0
    assert EXPECTED["vocab_size"] % 4 == 0  # 38016 rows per rank
    per_rank = EXPECTED["intermediate_size"] // 4
    assert weight_loaders.mlp_chunk_bounds(per_rank, model.MLP_MAX_CHUNK) == [
        (0, 4096),
        (4096, 4736),
    ]


def test_checkpoint_is_pinned_revision():
    """The tests and both READMEs pin the same 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    integration = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in integration
    for path in (
        FOLDER / "README.md",
        FOLDER / "src" / "README.md",
        FOLDER / "test" / "integration" / "test_model.py",
    ):
        text = path.read_text()
        found = set(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert found == {revision}, f"{path.name} pins {sorted(found)}"
