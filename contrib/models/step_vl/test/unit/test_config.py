# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Step3-VL contrib model. CPU only.

These tests check:

1. ``StepVLTextConfig.from_configs`` maps the text config of the pinned
   checkpoint, from each form that callers give (the top-level config that
   vLLM loads with the checkpoint's remote code, its text config, a dict and
   a checkpoint path).
2. The config and the factory reject what this model does not implement:
   a text model type other than ``qwen3``, tied embeddings, a sliding window
   (``use_sliding_window`` or a ``layer_types`` entry other than
   ``full_attention``), an attention bias, an activation other than SiLU, a
   RoPE type other than ``default``, a missing ``rope_theta``, a quantization
   other than BF16, and a chunked prefill without segmented prefill. Given
   the ``encoder_neuron_config`` that the platform adds for a config with a
   ``vision_config``, the factory builds the text decoder with the text
   NeuronConfig.
3. The TP head layout at the tested TP 8, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the configs of the pinned revision from
``STEP_VL_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/step_vl/test/unit -v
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
    name = "contrib_step_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step_vl_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of Step3-VL-10B.
EXPECTED = {
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 65536,
}


def _hf_config():
    """Return the top-level config as vLLM loads it (remote code)."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_reference.config_dir(), trust_remote_code=True)


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.use_sliding_window is False
    assert cfg.attention_bias is False
    assert cfg.hidden_act == "silu"
    assert cfg.model_type == "qwen3"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().StepVLTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]

    hf_config = _hf_config()
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    neuron_config = NeuronConfig()
    sources = {
        "top-level config": hf_config,
        "text config": hf_config.text_config,
        "config.json dict": config_json,
        "checkpoint path": _reference.config_dir(),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label


def _text_dict(**overrides) -> dict:
    config_json = _reference.read_config_json()
    text = dict(config_json["text_config"])
    text.update(overrides)
    return text


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"model_type": "llama"}, "Only 'qwen3'"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        ({"num_key_value_heads": 5}, "num_key_value_heads"),
        (
            {"layer_types": ["full_attention"] * 35 + ["sliding_attention"]},
            "layer_types",
        ),
        ({"rope_theta": None}, "no rope_theta"),
    ],
    ids=[
        "model_type",
        "tied",
        "sliding_window",
        "bias",
        "gelu",
        "yarn",
        "heads",
        "layer_types",
        "no_theta",
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().StepVLTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_text_dict(**overrides))


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.StepVLForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    # The platform adds an encoder config for a config with a vision_config,
    # and Model Runner V1 passes it. The factory still builds the text decoder
    # with the text NeuronConfig. test_tiny_vllm_cpu.py runs this path in a
    # vLLM engine.
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    built = []
    monkeypatch.setattr(
        Factory,
        "_select_implementation",
        classmethod(lambda cls, hf, nc: built.append((hf, nc)) or "decoder"),
    )
    hf_config = _hf_config()
    text_neuron_config = NeuronConfig()
    model = Factory.from_configs(
        hf_config,
        text_neuron_config=text_neuron_config,
        encoder_neuron_config=EncoderNeuronConfig(),
    )
    assert model == "decoder"
    assert built == [(hf_config, text_neuron_config)]
    monkeypatch.undo()

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    # The factory reads the token budget from the vLLM config of the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type("M", (), {"max_model_len": max_model_len})()

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(1024, 2048)
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_prefill_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_prefill_config(segmented)


def test_tp_layout():
    """TP 8 gives 4 Q heads and 1 KV head per rank, and divides the weights."""
    model = _local_src.load("model")

    assert model.tp_head_layout(32, 8, 8) == (4, 1, 1)
    assert model.tp_head_layout(32, 8, 4) == (8, 2, 1)
    assert model.tp_head_layout(32, 8, 16) == (2, 1, 2)
    assert model.tp_head_layout(32, 8, 1) == (32, 8, 1)
    for tp in (3, 6, 12):
        with pytest.raises(ValueError, match="num_attention_heads"):
            model.tp_head_layout(32, 8, tp)

    assert EXPECTED["intermediate_size"] % 8 == 0
    assert EXPECTED["vocab_size"] % 8 == 0


def test_checkpoint_is_pinned_revision():
    """The integration test, the README and the helpers pin one revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    assert f'MODEL_ID = "{_reference.MODEL_ID}"' in test_source
    assert f'"{_reference.CHECKPOINT_ENV}"' in test_source

    readme = (FOLDER / "README.md").read_text()
    assert f"--revision {revision}" in readme
    assert f"tree/{revision}" in readme
