# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Qwen2.5-VL contrib model. CPU only.

These tests check:

1. ``Qwen2_5_VLTextConfig.from_configs`` maps the text config of the pinned
   checkpoint from each form that callers give: the ``config.json`` dict (the
   flat transformers 4.x form), the checkpoint path, the transformers
   ``Qwen2_5_VLConfig`` (the nested transformers 5.x form, where
   ``rope_theta`` is in ``rope_parameters`` and the tied-embedding flag is at
   the top level) and its ``text_config``.
2. The config and the factory reject what this model does not implement: a
   sliding window, an activation other than SiLU, a RoPE type other than the
   Qwen2.5-VL M-RoPE, a checkpoint dtype other than BF16, a quantization other
   than BF16, and a chunked prefill without segmented prefill.
3. The TP head layout at the tested TP 4, and the TP degrees that the model
   rejects.
4. The tests and the READMEs pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from
``QWEN2_5_VL_CHECKPOINT_DIR``, or download it from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_5_vl/test/unit -v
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
    name = "contrib_qwen2_5_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_vl_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of Qwen2.5-VL-3B-Instruct.
EXPECTED = {
    "hidden_size": 2048,
    "intermediate_size": 11008,
    "num_hidden_layers": 36,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 128000,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "hidden_act": "silu",
    "torch_dtype": torch.bfloat16,
}


def _config_cls():
    return _local_src.load("config").Qwen2_5_VLTextConfig


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"


def _hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(
        str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)
    )


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    Config = _config_cls()
    config_json = _reference.read_config_json()
    config_path = _reference.checkpoint_file("config.json")
    hf_config = _hf_config()

    # transformers 5.x nests the text fields and keeps rope_theta in
    # rope_parameters. The tied-embedding flag is only at the top level.
    assert type(hf_config).__name__ == "Qwen2_5_VLConfig"
    assert hf_config.text_config.rope_parameters["rope_theta"] == 1000000.0
    assert hf_config.tie_word_embeddings is True

    for source in (
        config_json,
        config_path,
        str(pathlib.Path(config_path).parent),
        hf_config,
    ):
        _check_fields(Config.from_configs(source))

    # The text config alone has no tied-embedding flag, so the default (the
    # 3B value) applies.
    text_only = Config.from_configs(hf_config.text_config)
    for key in ("hidden_size", "num_hidden_layers", "rope_theta", "vocab_size"):
        assert getattr(text_only, key) == EXPECTED[key]


def test_untied_checkpoint_config():
    """A checkpoint with a separate lm_head gives tie_word_embeddings=False."""
    config_json = dict(_reference.read_config_json(), tie_word_embeddings=False)
    assert _config_cls().from_configs(config_json).tie_word_embeddings is False


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, "RoPE type 'yarn'"),
        (
            {"rope_scaling": None, "rope_parameters": {"rope_type": "linear"}},
            "RoPE type 'linear'",
        ),
        ({"torch_dtype": "float32"}, "BF16 checkpoints only"),
        ({"num_key_value_heads": 3}, "not a multiple of num_key_value_heads"),
    ],
)
def test_config_rejects_unsupported(overrides, message):
    """The config rejects features that the model does not implement."""
    config_json = dict(_reference.read_config_json(), **overrides)
    with pytest.raises(ValueError, match=re.escape(message)):
        _config_cls().from_configs(config_json)


def test_factory_rejects_unsupported_quantization():
    """The factory rejects a quantization other than BF16 before the build."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().Qwen2_5_VLForConditionalGeneration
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
        (1, (16, 2, 1)),
        (2, (8, 1, 1)),
        (4, (4, 1, 2)),
        (8, (2, 1, 4)),
        (16, (1, 1, 8)),
    ],
)
def test_tp_head_layout(tp, layout):
    """The per-rank head layout: (Q heads, KV heads, ranks per KV head)."""
    tp_head_layout = _local_src.load("model").tp_head_layout
    assert tp_head_layout(16, 2, tp) == layout


@pytest.mark.parametrize("tp", [3, 32])
def test_tp_head_layout_rejects(tp):
    """A TP degree that does not divide the 16 Q heads is rejected."""
    tp_head_layout = _local_src.load("model").tp_head_layout
    with pytest.raises(ValueError, match="does not divide by the TP degree"):
        tp_head_layout(16, 2, tp)


def test_tested_tp_divides_the_model():
    """TP 4, the tested degree, divides the MLP and the vocabulary."""
    assert EXPECTED["intermediate_size"] % 4 == 0  # 2752 columns per rank
    assert EXPECTED["vocab_size"] % 4 == 0  # 37984 rows per rank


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
