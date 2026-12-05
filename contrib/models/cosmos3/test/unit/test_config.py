# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping, rejection rules and checkpoint resolution of Cosmos3. CPU only.

1. ``Cosmos3TextConfig.from_configs`` maps the ``config.json`` of the pinned
   checkpoint: as a dict, as a path, and as the transformers
   ``Cosmos3OmniConfig`` that vLLM builds from it.
2. The config and the factory reject the settings that the model does not
   implement (activation, attention bias, sliding window, RoPE type and
   scaling, a wrong M-RoPE section sum, quantized checkpoints and quantization
   modes, a config without ``text_config``).
3. The TP layout of the heads, and the prefill chunking rule: without
   segmented prefill a prompt must prefill in one step.
4. ``resolve_text_checkpoint_dir`` gives the ``transformer/`` directory of a
   local snapshot, downloads only the ``transformer/`` files of a Hub id at the
   revision of the engine's model config, and leaves the path alone for
   ``--load-format dummy``.

The checkpoint's ``config.json`` comes from ``COSMOS3_CHECKPOINT_DIR`` or from
the HuggingFace Hub at the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/cosmos3/test/unit -v
"""

import copy
import importlib.util
import os
import pathlib
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_cosmos3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("cosmos3_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")
_weights = _local_src.load("weights")


def _check_nano(cfg) -> None:
    """The text fields of Cosmos3-Nano."""
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (
        4096,
        12288,
        36,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        32,
        8,
        128,
    )
    assert cfg.vocab_size == 151936
    assert cfg.max_position_embeddings == 262144
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.rope_theta == 5000000.0
    assert cfg.mrope_section == [24, 20, 20]
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16


@pytest.fixture(scope="module")
def checkpoint_config() -> dict:
    return _reference.read_config_json()


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory) -> str:
    """A directory with the checkpoint's config.json."""
    path = tmp_path_factory.mktemp("cosmos3_config")
    shutil.copy(_reference.checkpoint_file("config.json"), path / "config.json")
    return str(path)


def test_from_configs_maps_checkpoint_dict(checkpoint_config):
    assert checkpoint_config["architectures"] == [_reference.ARCHITECTURE]
    assert checkpoint_config["model_type"] == "cosmos3_omni"
    _check_nano(_config.Cosmos3TextConfig.from_configs(checkpoint_config))


def test_from_configs_maps_checkpoint_path(config_dir):
    _check_nano(
        _config.Cosmos3TextConfig.from_configs(os.path.join(config_dir, "config.json"))
    )


def test_from_configs_maps_transformers_config(config_dir):
    """vLLM reads config.json with transformers' Cosmos3OmniConfig."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(config_dir)
    assert type(hf_config).__name__ == "Cosmos3OmniConfig"
    _check_nano(_config.Cosmos3TextConfig.from_configs(hf_config))


def _with_text(config: dict, **text_override) -> dict:
    out = copy.deepcopy(config)
    out["text_config"].update(text_override)
    return out


@pytest.mark.parametrize(
    "text_override, match",
    [
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"sliding_window": 4096}, "sliding window"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE type"),
        ({"rope_scaling": {"rope_type": "default", "factor": 2.0}}, "scaling factor"),
        (
            {"rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 19]}},
            "sums",
        ),
    ],
)
def test_config_rejects_unsupported_text_settings(
    checkpoint_config, text_override, match
):
    with pytest.raises(ValueError, match=match):
        _config.Cosmos3TextConfig.from_configs(
            _with_text(checkpoint_config, **text_override)
        )


def test_config_rejects_quantized_checkpoint_and_missing_text_config(
    checkpoint_config,
):
    quantized = dict(checkpoint_config, quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="quantized"):
        _config.Cosmos3TextConfig.from_configs(quantized)
    no_text = {k: v for k, v in checkpoint_config.items() if k != "text_config"}
    with pytest.raises(ValueError, match="no text_config"):
        _config.Cosmos3TextConfig.from_configs(no_text)


def test_factory_rejects_quantization():
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _factory.Cosmos3ForConditionalGeneration
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory._validate_config(NeuronConfig(quantization="fp8"))
    factory._validate_config(NeuronConfig(quantization="bf16"))
    factory._validate_config(None)


def test_tp_head_layout():
    layout = _model.tp_head_layout
    # 32 Q heads and 8 KV heads. TP 8 gives 4 Q heads and 1 KV head per rank.
    assert layout(32, 8, 8) == (4, 1, 1)
    assert layout(32, 8, 4) == (8, 2, 1)
    assert layout(32, 8, 16) == (2, 1, 2)
    with pytest.raises(ValueError, match="does not divide by the TP degree 3"):
        layout(32, 8, 3)
    with pytest.raises(ValueError, match="does not divide by the TP degree 64"):
        layout(32, 8, 64)


def test_prefill_chunking_rule():
    check = _factory.check_prefill_chunking
    check(2048, 2048, None)
    check(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, None)


def _vllm_config(revision=None, load_format="auto"):
    return SimpleNamespace(
        model_config=SimpleNamespace(revision=revision),
        load_config=SimpleNamespace(load_format=load_format),
    )


def test_resolve_text_checkpoint_dir_local(tmp_path):
    resolve = _weights.resolve_text_checkpoint_dir
    (tmp_path / "transformer").mkdir()
    assert resolve(str(tmp_path), None, _vllm_config()) == str(tmp_path / "transformer")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no transformer/ directory"):
        resolve(str(empty), None, _vllm_config())
    # --load-format dummy reads no file.
    assert resolve(str(empty), None, _vllm_config(load_format="dummy")) == str(empty)


def test_resolve_text_checkpoint_dir_hub_id(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    resolve = _weights.resolve_text_checkpoint_dir
    out = resolve(_reference.MODEL_ID, "/cache", _vllm_config(_reference.REVISION))
    assert out == os.path.join(str(tmp_path), "transformer")
    assert calls == [
        (
            _reference.MODEL_ID,
            {
                "revision": _reference.REVISION,
                "cache_dir": "/cache",
                "allow_patterns": ["transformer/*.safetensors", "transformer/*.json"],
            },
        )
    ]
    # No download for --load-format dummy.
    assert (
        resolve(_reference.MODEL_ID, None, _vllm_config(load_format="dummy"))
        == _reference.MODEL_ID
    )
    assert len(calls) == 1
