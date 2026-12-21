# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the BAGEL contrib model. CPU only.

These tests check:

1. ``BagelTextConfig.from_configs`` maps ``llm_config`` of the pinned
   checkpoint, from each form that callers give (the config that vLLM loads
   for the checkpoint, a dict and a checkpoint path).
2. The config and the factory reject what this model does not implement: a
   model type other than ``bagel``, an ``llm_config`` without ``qk_norm``,
   tied embeddings, a sliding window, an activation other than SiLU, a RoPE
   type other than ``default``, a dtype other than BF16, a quantization other
   than BF16, an encoder config, and a chunked prefill without segmented
   prefill.
3. The TP head layout at the tested TP 4, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the configs of the pinned revision from
``BAGEL_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bagel/test/unit -v
"""

import importlib.util
import os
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
    name = "contrib_bagel_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bagel_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The language model of BAGEL-7B-MoT.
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


def _vllm_hf_config():
    """Return the config that vLLM loads for the checkpoint."""
    from vllm.transformers_utils.config import get_config

    return get_config(os.path.dirname(_reference.checkpoint_file("config.json")), False)


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.use_sliding_window is False
    assert cfg.qk_norm is True
    assert cfg.hidden_act == "silu"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().BagelTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["llm_config"]["qk_norm"] is True

    hf_config = _vllm_hf_config()
    assert type(hf_config).__name__ == "BagelConfig"
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    # vLLM keeps qk_norm on the Qwen2 config of the language model.
    assert hf_config.llm_config.qk_norm is True
    neuron_config = NeuronConfig()
    sources = {
        "vLLM config": hf_config,
        "config.json dict": config_json,
        "checkpoint path": os.path.dirname(_reference.checkpoint_file("config.json")),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label


def _config_dict(top=None, **llm_overrides) -> dict:
    config_json = _reference.read_config_json()
    config_json["llm_config"] = dict(config_json["llm_config"], **llm_overrides)
    config_json.update(top or {})
    return config_json


@pytest.mark.parametrize(
    "top, overrides, match",
    [
        ({"model_type": "qwen2"}, {}, "model_type is 'qwen2'"),
        ({}, {"qk_norm": False}, "qk_norm"),
        ({}, {"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({}, {"use_sliding_window": True}, "use_sliding_window"),
        ({}, {"hidden_act": "gelu"}, "hidden_act"),
        (
            {},
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "rope_scaling",
        ),
        ({}, {"torch_dtype": "float16"}, "BF16 checkpoint only"),
        ({}, {"head_dim": 64}, "head_dim"),
    ],
    ids=[
        "model_type",
        "no_qk_norm",
        "tied",
        "sliding_window",
        "gelu",
        "yarn",
        "fp16",
        "head_dim",
    ],
)
def test_config_rejects_unsupported(top, overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().BagelTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_config_dict(top, **overrides))


def test_config_needs_llm_config():
    """A BAGEL config without llm_config is an error."""
    Config = _local_src.load().BagelTextConfig
    config_json = _reference.read_config_json()
    del config_json["llm_config"]
    with pytest.raises(ValueError, match="no llm_config"):
        Config.from_configs(config_json)


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, an encoder and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.BagelForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory.from_configs(
            _reference.read_config_json(), NeuronConfig(), encoder_neuron_config={}
        )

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
    """TP 4 gives 7 Q heads and 1 KV head per rank, and divides the weights."""
    model = _local_src.load("model")

    assert model.tp_head_layout(28, 4, 4) == (7, 1, 1)
    assert model.tp_head_layout(28, 4, 2) == (14, 2, 1)
    assert model.tp_head_layout(28, 4, 1) == (28, 4, 1)
    # 28 Q heads rule out TP 8 and TP 16. 4 KV heads rule out TP 7.
    for tp in (3, 8, 16):
        with pytest.raises(ValueError, match="attention heads"):
            model.tp_head_layout(28, 4, tp)
    with pytest.raises(ValueError, match="not a multiple of the KV head count"):
        model.tp_head_layout(28, 4, 7)

    assert EXPECTED["intermediate_size"] % 4 == 0
    assert EXPECTED["vocab_size"] % 4 == 0
    # TP 28 fits the heads (1 Q head per rank, 7 ranks per KV head), but it
    # does not divide the intermediate size or the vocabulary.
    assert model.tp_head_layout(28, 4, 28) == (1, 1, 7)
    assert EXPECTED["intermediate_size"] % 28 != 0
    assert EXPECTED["vocab_size"] % 28 != 0
    # The intermediate shard of one rank at TP 4 runs in 2 kernel-sized chunks.
    shard = EXPECTED["intermediate_size"] // 4
    assert model.mlp_chunk_bounds(shard) == [(0, 2432), (2432, 4736)]


def test_checkpoint_is_pinned_revision():
    """The integration test, the READMEs and the helpers pin one revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    assert f'MODEL_ID = "{_reference.MODEL_ID}"' in test_source
    assert f'"{_reference.CHECKPOINT_ENV}"' in test_source

    readme = (FOLDER / "README.md").read_text()
    assert f"--revision {revision}" in readme
    assert f"tree/{revision}" in readme
