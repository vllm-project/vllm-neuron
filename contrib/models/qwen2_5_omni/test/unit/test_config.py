# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Qwen2.5-Omni contrib model. CPU only.

These tests check:

1. ``Qwen2_5OmniTextConfig.from_configs`` maps the thinker text config of the
   pinned checkpoint, from each form that callers give (the top-level config,
   the thinker config, the text config, a dict and a checkpoint path).
2. The config and the factory reject what this model does not implement:
   tied embeddings, a sliding window, an activation other than SiLU, a RoPE
   type other than ``default``, a quantization other than BF16, an encoder
   config, and a chunked prefill without segmented prefill.
3. The TP head layout and the MLP chunks at the tested TP 4, and the TP
   degrees that the model rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from
``QWEN2_5_OMNI_CHECKPOINT_DIR``, or download it from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_5_omni/test/unit -v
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
    name = "contrib_qwen2_5_omni_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_omni_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The thinker text decoder of Qwen2.5-Omni-7B.
EXPECTED = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "vocab_size": 152064,
    "max_position_embeddings": 32768,
}


def _hf_config():
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniConfig,
    )

    return Qwen2_5OmniConfig.from_pretrained(
        str(pathlib.Path(_reference.checkpoint_file("config.json")).parent)
    )


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.hidden_act == "silu"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().Qwen2_5OmniTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]

    hf_config = _hf_config()
    neuron_config = NeuronConfig()
    sources = {
        "top-level config": hf_config,
        "thinker config": hf_config.thinker_config,
        "text config": hf_config.thinker_config.text_config,
        "config.json dict": config_json,
        "checkpoint path": str(
            pathlib.Path(_reference.checkpoint_file("config.json")).parent
        ),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label

    # The text config carries M-RoPE sections. They cover head_dim / 2, so
    # equal positions on the three sections give 1D RoPE.
    rope = config_json["thinker_config"]["text_config"]["rope_scaling"]
    assert sum(rope["mrope_section"]) == EXPECTED["head_dim"] // 2


def _text_dict(**overrides) -> dict:
    config_json = _reference.read_config_json()
    text = dict(config_json["thinker_config"]["text_config"])
    text.update(overrides)
    return text


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        ({"num_key_value_heads": 5}, "num_key_value_heads"),
    ],
    ids=["tied", "sliding_window", "gelu", "yarn", "heads"],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().Qwen2_5OmniTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_text_dict(**overrides))


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, an encoder and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.Qwen2_5OmniModel

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory.from_configs(_hf_config(), NeuronConfig(), encoder_neuron_config={})

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 9216, [1024])
    factory_module.check_prefill_chunking(9216, 9216, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(3000, 9216, None)

    # The factory reads the token budget from the vLLM config of the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type("M", (), {"max_model_len": max_model_len})()

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(3000, 9216)
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_prefill_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(1024, 9216)
    )
    factory_module._check_vllm_prefill_config(segmented)


def test_tp_layout_and_mlp_chunks():
    """TP 4 gives 7 Q heads, 1 KV head and two MLP chunks per rank."""
    model = _local_src.load("model")

    assert model.tp_head_layout(28, 4, 4) == (7, 1, 1)
    assert model.tp_head_layout(28, 4, 2) == (14, 2, 1)
    assert model.tp_head_layout(28, 4, 1) == (28, 4, 1)
    assert model.tp_head_layout(28, 4, 28) == (1, 1, 7)
    with pytest.raises(ValueError, match="num_attention_heads"):
        model.tp_head_layout(28, 4, 8)
    with pytest.raises(ValueError, match="not a multiple of num_key_value_heads"):
        model.tp_head_layout(28, 4, 14)

    assert model.mlp_chunk_sizes(EXPECTED["intermediate_size"] // 4) == [3200, 1536]
    assert all(size % 128 == 0 for size in model.mlp_chunk_sizes(4736))
    assert EXPECTED["vocab_size"] % 4 == 0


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
