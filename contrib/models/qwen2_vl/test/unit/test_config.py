# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Qwen2-VL contrib model. CPU only.

These tests check:

1. ``Qwen2VLTextConfig.from_configs`` maps the text config of the pinned
   checkpoint from each form that callers give (the HF config object, the
   ``config.json`` dict and a checkpoint path).
2. The config and the factory reject what this model does not implement: a
   sliding window, an activation other than SiLU, a RoPE type other than
   ``default``, M-RoPE sections that do not cover ``head_dim / 2``, a
   quantization other than BF16, and a chunked prefill without segmented
   prefill. The factory builds the text decoder when the runner passes an
   encoder config.
3. The TP head layout at the tested TP 2, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from
``QWEN2_VL_CHECKPOINT_DIR``, or download it from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_vl/test/unit -v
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
    name = "contrib_qwen2_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_vl_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of MinerU2.5-Pro-2605-1.2B.
EXPECTED = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 151936,
    "mrope_section": [8, 12, 12],
    "tie_word_embeddings": True,
    "hidden_act": "silu",
}


def _checkpoint_dir() -> str:
    return str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)


def _hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_checkpoint_dir())


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.torch_dtype == torch.bfloat16


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().Qwen2VLTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    # The checkpoint uses full attention in every layer.
    assert config_json["use_sliding_window"] is False
    assert set(config_json["text_config"]["layer_types"]) == {"full_attention"}

    neuron_config = NeuronConfig()
    sources = {
        "HF config": _hf_config(),
        "config.json dict": config_json,
        "config.json path": str(pathlib.Path(_checkpoint_dir()) / "config.json"),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label

    # The M-RoPE sections cover head_dim / 2, so equal positions on the three
    # sections give 1D RoPE.
    assert sum(EXPECTED["mrope_section"]) == EXPECTED["head_dim"] // 2


def _config_dict(**text_overrides) -> dict:
    config_json = _reference.read_config_json()
    text = dict(config_json["text_config"])
    text.update(text_overrides)
    return {**config_json, "text_config": text}


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        (
            {"rope_scaling": {"rope_type": "default", "mrope_section": [8, 8, 8]}},
            "mrope_section",
        ),
    ],
    ids=["sliding_window", "gelu", "yarn", "mrope_section"],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().Qwen2VLTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_config_dict(**overrides))


def test_config_rejects_top_level_sliding_window():
    """A sliding window set at the top level of config.json is rejected too."""
    Config = _local_src.load().Qwen2VLTextConfig
    with pytest.raises(ValueError, match="use_sliding_window"):
        Config.from_configs(
            {**_reference.read_config_json(), "use_sliding_window": True}
        )


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.Qwen2VLForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    # The plugin fills in an encoder_neuron_config for a config with a
    # vision_config. The factory builds the text decoder without it.
    built = []
    monkeypatch.setattr(
        Factory,
        "_select_implementation",
        classmethod(lambda cls, hf, nc: built.append((hf, nc)) or "model"),
    )
    neuron_config = NeuronConfig()
    hf_config = _hf_config()
    assert (
        Factory.from_configs(
            hf_config=hf_config,
            text_neuron_config=neuron_config,
            encoder_neuron_config=object(),
        )
        == "model"
    )
    assert built == [(hf_config, neuron_config)]
    monkeypatch.undo()

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(512, 2048, [512])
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
    segmented.kv_segment_size_buckets = [512]
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(512, 2048)
    )
    factory_module._check_vllm_prefill_config(segmented)


def test_tp_head_layout():
    """TP 2 gives 7 Q heads and 1 KV head per rank. TP 1 is the only other degree."""
    model = _local_src.load("model")

    heads, kv_heads = EXPECTED["num_attention_heads"], EXPECTED["num_key_value_heads"]
    assert model.tp_head_layout(heads, kv_heads, 2) == (7, 1, 1)
    assert model.tp_head_layout(heads, kv_heads, 1) == (14, 2, 1)
    assert model.tp_head_layout(heads, kv_heads, 14) == (1, 1, 7)
    for tp in (4, 8, 16):
        with pytest.raises(ValueError, match="num_attention_heads"):
            model.tp_head_layout(heads, kv_heads, tp)
    with pytest.raises(ValueError, match="not a multiple of num_key_value_heads"):
        model.tp_head_layout(21, 2, 7)
    assert EXPECTED["vocab_size"] % 2 == 0


def test_padded_hidden_size(monkeypatch):
    """The hidden dim of the projection weights pads to 1024 at LNC 2 only."""
    model = _local_src.load("model")

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    assert model.padded_hidden_size(EXPECTED["hidden_size"]) == 1024
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    assert model.padded_hidden_size(EXPECTED["hidden_size"]) == 896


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
