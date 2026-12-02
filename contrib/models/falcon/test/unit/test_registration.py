# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Falcon registration, config and factory tests. CPU only, no checkpoint.

These tests check:

1. The plugin: ``pyproject.toml`` declares the ``vllm.general_plugins`` entry
   point, and ``register()`` maps the architecture of the checkpoint to the
   factory of this folder in vLLM's ``ModelRegistry``.
2. The config: ``FalconConfig.from_configs`` reads the pinned ``config.json``
   through the transformers config, and the old ``n_head`` names of a raw dict.
3. The factory: it accepts the pinned config, and rejects the Falcon layouts
   and settings that the implementation does not support.
4. The prefill guard: the factory rejects a chunked prefill when segmented
   prefill is off.
5. The revision: ``load_weights`` reads a Hub id at the revision that vLLM got.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/falcon/test/unit -v
"""

import importlib.util
import pathlib
import sys
import tomllib
import types

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_falcon_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("falcon_test_utils")
src = _local_src.load()
plugin = _local_src.load("plugin")
model_module = _local_src.load("model")

FOLDER = pathlib.Path(__file__).resolve().parents[2]


# =============================================================================
# Plugin and registration
# =============================================================================


def test_entry_point_targets_plugin_register():
    """pyproject.toml installs src/ as falcon_neuron with the plugin entry point."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"falcon_neuron": "falcon_neuron.plugin:register"}
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"falcon_neuron": "src"}
    assert setuptools["packages"] == ["falcon_neuron"]
    # The lazy target of register() is the factory class in src/factory.py.
    module_name, class_name = plugin.FACTORY.split(":")
    assert module_name == "falcon_neuron.factory"
    assert getattr(_local_src.load("factory"), class_name) is src.FalconForCausalLM


def test_register_maps_architecture_to_factory():
    """register() replaces vLLM's FalconForCausalLM entry with the factory."""
    from vllm import ModelRegistry

    assert utils.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
    models = ModelRegistry.models
    previous = models.get(plugin.ARCHITECTURE)
    try:
        plugin.register()
        plugin.register()  # A second call only replaces the entry.
        entry = models[plugin.ARCHITECTURE]
        assert (entry.module_name, entry.class_name) == (
            "falcon_neuron.factory",
            "FalconForCausalLM",
        )
    finally:
        if previous is None:
            models.pop(plugin.ARCHITECTURE, None)
        else:
            models[plugin.ARCHITECTURE] = previous


# =============================================================================
# Config
# =============================================================================


def test_config_from_pinned_config():
    config = src.FalconConfig.from_configs(utils.hf_config())
    assert config.hidden_size == 8192
    assert config.num_hidden_layers == 60
    assert config.num_attention_heads == 128
    assert config.num_kv_heads == 8
    assert config.head_dim == 64
    assert config.intermediate_size == 32768
    assert config.vocab_size == 65024
    assert config.max_position_embeddings == 2048
    assert config.rope_theta == 10000.0
    assert config.rope_scaling is None
    assert config.num_ln_in_parallel_attn == 2
    assert config.tie_word_embeddings is True
    assert config.torch_dtype == torch.bfloat16

    # TP 32: 4 Q heads on each rank, each KV head on 4 ranks, and the MLP and
    # the vocabulary divide.
    tp = utils.TP_SIZE
    assert config.num_attention_heads % tp == 0
    assert tp % config.num_kv_heads == 0
    assert config.intermediate_size % tp == 0
    assert config.vocab_size % tp == 0


def test_config_from_raw_dict_with_old_names():
    raw = {k: v for k, v in utils.PINNED_CONFIG.items() if k != "num_kv_heads"}
    raw["n_head"] = raw.pop("num_attention_heads")
    raw["n_head_kv"] = 8
    config = src.FalconConfig.from_configs(raw)
    assert config.num_attention_heads == 128
    assert config.num_kv_heads == 8
    assert config.torch_dtype == torch.bfloat16


# =============================================================================
# Factory
# =============================================================================


def test_factory_accepts_pinned_config():
    src.FalconForCausalLM._validate_config(utils.hf_config(), None)


@pytest.mark.parametrize(
    "override",
    [
        {"new_decoder_architecture": False},
        {"parallel_attn": False},
        {"alibi": True},
        {"bias": True},
        {"activation": "relu"},
        {"num_ln_in_parallel_attn": 1},
        {"rope_scaling": {"type": "linear", "factor": 2.0}},
        {"rope_parameters": {"rope_type": "dynamic", "factor": 2.0}},
        {"torch_dtype": torch.float16},
        {"quantization_config": {"quant_method": "fp8"}},
    ],
    ids=lambda o: next(iter(o)),
)
def test_factory_rejects_unsupported_config(override):
    config = {k: v for k, v in utils.PINNED_CONFIG.items() if k != "auto_map"}
    hf_config = types.SimpleNamespace(**{**config, **override})
    with pytest.raises(ValueError):
        src.FalconForCausalLM._validate_config(hf_config, None)


def _vllm_config(max_num_batched_tokens, max_model_len, cache_dtype="auto", nc=None):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens
        ),
        cache_config=types.SimpleNamespace(cache_dtype=cache_dtype),
        additional_config={"neuron_config": nc or {}},
    )


@pytest.mark.parametrize(
    "vllm_config, accepted",
    [
        # The tested configuration: every prompt prefills in one step.
        (_vllm_config(2048, 2048), True),
        # Chunked prefill with a supported chunk: segmented prefill is on.
        (_vllm_config(1024, 2048), True),
        # 1000 is not a segment size of the kernel: segmented prefill is off.
        (_vllm_config(1000, 2048), False),
        # An FP8 KV cache without the packed layout keeps segmented prefill off.
        (_vllm_config(1024, 2048, cache_dtype="fp8_e4m3"), False),
        # Explicit segment buckets turn segmented prefill on.
        (_vllm_config(1000, 2048, nc={"kv_segment_size_buckets": [1024]}), True),
        # Outside an engine there is no vLLM config.
        (None, True),
    ],
    ids=["one_step", "segmented", "unsupported_chunk", "fp8_kv", "explicit", "none"],
)
def test_factory_rejects_chunked_prefill_without_segmented_prefill(
    vllm_config, accepted
):
    if accepted:
        src.FalconForCausalLM._validate_prefill_config(vllm_config)
    else:
        with pytest.raises(ValueError, match="segmented prefill is off"):
            src.FalconForCausalLM._validate_prefill_config(vllm_config)


# =============================================================================
# Revision of the weights
# =============================================================================


def _load_vllm_config(revision, load_format="auto"):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(revision=revision),
        load_config=types.SimpleNamespace(load_format=load_format),
    )


def test_hub_id_resolves_at_the_configured_revision(monkeypatch):
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return "/snapshots/pinned"

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    path = model_module.resolve_checkpoint_dir(
        utils.MODEL_ID, "/cache", _load_vllm_config(utils.HF_REVISION)
    )
    assert path == "/snapshots/pinned"
    assert calls == [
        (
            utils.MODEL_ID,
            {
                "revision": utils.HF_REVISION,
                "cache_dir": "/cache",
                "allow_patterns": model_module.CHECKPOINT_FILE_PATTERNS,
            },
        )
    ]


@pytest.mark.parametrize(
    "path_kind, vllm_config",
    [
        ("directory", _load_vllm_config(utils.HF_REVISION)),
        ("hub_id", _load_vllm_config(None)),
        ("hub_id", _load_vllm_config(utils.HF_REVISION, load_format="dummy")),
        ("hub_id", None),
    ],
    ids=["local_directory", "no_revision", "dummy_load", "no_vllm_config"],
)
def test_checkpoint_path_kept(path_kind, vllm_config, tmp_path, monkeypatch):
    import huggingface_hub

    def fail(*args, **kwargs):
        raise AssertionError("snapshot_download must not run")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    path = str(tmp_path) if path_kind == "directory" else utils.MODEL_ID
    assert model_module.resolve_checkpoint_dir(path, None, vllm_config) == path
