# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 registration, config and factory tests. CPU only, no checkpoint.

These tests check:

1. The plugin: ``pyproject.toml`` declares the ``vllm.general_plugins`` entry
   point, and ``register()`` maps the architecture of the checkpoint to the
   factory of this folder in vLLM's ``ModelRegistry``.
2. The config: ``DeepseekV3Config.from_configs`` reads the pinned
   ``config.json`` through the config class that vLLM builds for it, through
   the JSON file, and through a plain dict, with the YaRN parameters and the
   softmax scale of the HF attention.
3. The factory: it accepts the pinned config and a config with a direct
   ``q_proj`` and default RoPE, and rejects the settings that the
   implementation does not support.
4. The engine guard: the factory rejects an FP8 KV cache and a chunked
   prefill without segmented prefill.
5. The revision: ``load_weights`` reads a Hub id at the revision that vLLM got.
6. The RoPE tables: the inverse frequencies, the cos/sin scale and the
   softmax scale equal the ones of the transformers ``DeepseekV3`` modules
   for the pinned config and for default RoPE.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v3/test/unit -v
"""

import copy
import importlib.util
import json
import math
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
    name = "contrib_deepseek_v3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v3_test_utils")
src = _local_src.load()
plugin = _local_src.load("plugin")
model_module = _local_src.load("model")
Factory = src.DeepseekV3ForCausalLM

FOLDER = pathlib.Path(__file__).resolve().parents[2]


# =============================================================================
# Plugin and registration
# =============================================================================


def test_entry_point_targets_plugin_register():
    """pyproject.toml installs src/ as deepseek_v3_neuron with the entry point."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"deepseek_v3_neuron": "deepseek_v3_neuron.plugin:register"}
    setuptools = project["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"deepseek_v3_neuron": "src"}
    assert setuptools["packages"] == ["deepseek_v3_neuron"]
    # The lazy target of register() is the factory class in src/factory.py.
    module_name, class_name = plugin.FACTORY.split(":")
    assert module_name == "deepseek_v3_neuron.factory"
    assert getattr(_local_src.load("factory"), class_name) is Factory


def test_register_maps_architecture_to_factory():
    """register() replaces vLLM's DeepseekV3ForCausalLM entry."""
    from vllm import ModelRegistry

    assert utils.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
    models = ModelRegistry.models
    previous = models.get(plugin.ARCHITECTURE)
    assert previous is not None, "vLLM ships its own entry for this architecture"
    try:
        plugin.register()
        plugin.register()  # A second call only replaces the entry.
        entry = models[plugin.ARCHITECTURE]
        assert (entry.module_name, entry.class_name) == (
            "deepseek_v3_neuron.factory",
            "DeepseekV3ForCausalLM",
        )
    finally:
        models[plugin.ARCHITECTURE] = previous


# =============================================================================
# Config
# =============================================================================


def _check_pinned_values(config):
    assert config.hidden_size == 2048
    assert config.num_hidden_layers == 16
    assert config.num_attention_heads == 16
    assert config.q_lora_rank == 1024 and config.kv_lora_rank == 512
    assert config.qk_head_dim == 192 and config.kv_cache_dim == 576
    assert config.v_head_dim == 128
    assert config.n_routed_experts == 64 and config.num_experts_per_tok == 8
    assert config.n_group == 8 and config.topk_group == 4
    assert config.n_shared_experts == 2 and config.moe_intermediate_size == 1408
    assert config.intermediate_size == 10944
    assert config.routed_scaling_factor == 1.0 and config.norm_topk_prob
    assert config.rope_theta == 10000
    assert config.rope_type == "yarn"
    assert config.rope_scaling["factor"] == 40
    assert config.rope_scaling["original_max_position_embeddings"] == 4096
    assert config.rope_scaling["mscale"] == config.rope_scaling["mscale_all_dim"] == 1
    assert config.vocab_size == 129280 and not config.tie_word_embeddings
    assert config.rms_norm_eps == 1e-6
    assert config.torch_dtype == torch.bfloat16
    assert not config.is_moe_layer(0)
    assert all(config.is_moe_layer(i) for i in range(1, 16))
    # YaRN softmax scale: 192 ** -0.5 * (0.1 * ln(40) + 1) ** 2.
    mscale = 0.1 * math.log(40) + 1.0
    assert config.softmax_scale == pytest.approx(192**-0.5 * mscale**2)

    # TP 16: 1 query head and 4 routed experts on each rank, and the MLPs and
    # the vocabulary divide.
    tp = utils.TP_SIZE
    assert config.num_attention_heads % tp == 0
    assert config.n_routed_experts % tp == 0
    assert config.intermediate_size % tp == 0
    assert (config.moe_intermediate_size * config.n_shared_experts) % tp == 0
    assert config.vocab_size % tp == 0


def test_config_from_vllm_config():
    """The config that vLLM builds (transformers DeepseekV3Config) maps exactly."""
    hf_config = utils.hf_config()
    assert type(hf_config).__name__ == "DeepseekV3Config"
    config = src.DeepseekV3Config.from_configs(hf_config)
    _check_pinned_values(config)


def test_config_from_json_file_and_dict(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(utils.PINNED_CONFIG))
    _check_pinned_values(src.DeepseekV3Config.from_configs(str(path)))
    _check_pinned_values(src.DeepseekV3Config.from_configs(utils.PINNED_CONFIG))


def test_config_direct_q_proj_and_default_rope():
    config = copy.deepcopy(utils.PINNED_CONFIG)
    config.update(utils.TINY_DIRECT_Q_OVERRIDES)
    parsed = src.DeepseekV3Config.from_configs(utils.hf_config(config))
    assert parsed.q_lora_rank is None
    assert parsed.rope_type == "default" and parsed.rope_scaling is None
    assert parsed.rope_theta == 50000.0
    assert parsed.n_group == 1 and parsed.topk_group == 1
    assert parsed.softmax_scale == pytest.approx(192**-0.5)


# =============================================================================
# Factory
# =============================================================================


def test_factory_accepts_supported_configs():
    Factory.validate_config(utils.hf_config())
    config = copy.deepcopy(utils.PINNED_CONFIG)
    config.update(utils.TINY_DIRECT_Q_OVERRIDES)
    Factory.validate_config(utils.hf_config(config))


@pytest.mark.parametrize(
    "override",
    [
        {"rope_scaling": {"type": "linear", "factor": 4.0}},
        {"n_group": 7},
        {"topk_group": 9},
        {"n_group": 64, "topk_group": 4},
        {"num_experts_per_tok": 40},
        {"topk_method": "greedy"},
        {"scoring_func": "softmax"},
        {"moe_layer_freq": 2},
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"tie_word_embeddings": True},
        {"torch_dtype": "float16"},
        {
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "weight_block_size": [128, 128],
            }
        },
    ],
    ids=lambda o: "+".join(o),
)
def test_factory_rejects_unsupported_config(override):
    config = copy.deepcopy(utils.PINNED_CONFIG)
    config.update(override)
    hf_config = utils.hf_config(config)
    with pytest.raises(ValueError):
        Factory.validate_config(hf_config)


def _vllm_config(max_num_batched_tokens, max_model_len, cache_dtype="auto"):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens
        ),
        cache_config=types.SimpleNamespace(cache_dtype=cache_dtype),
    )


def _neuron_config(segments):
    return types.SimpleNamespace(kv_segment_size_buckets=segments)


@pytest.mark.parametrize(
    "neuron_config, vllm_config, accepted",
    [
        # The tested configuration: every prompt prefills in one step.
        (_neuron_config(None), _vllm_config(2048, 2048), True),
        # Chunked prefill with segmented prefill on.
        (_neuron_config([1024]), _vllm_config(1024, 2048), True),
        # Chunked prefill with segmented prefill off.
        (_neuron_config(None), _vllm_config(1000, 2048), False),
        (None, _vllm_config(1024, 2048), False),
        # An FP8 KV cache.
        (_neuron_config(None), _vllm_config(2048, 2048, "fp8_e4m3"), False),
        # Outside an engine there is no vLLM config.
        (None, None, True),
    ],
    ids=["one_step", "segmented", "chunked_off", "no_neuron_config", "fp8_kv", "none"],
)
def test_factory_rejects_unsupported_engine_config(
    neuron_config, vllm_config, accepted
):
    if accepted:
        Factory.validate_engine_config(neuron_config, vllm_config)
    else:
        with pytest.raises(ValueError, match="segmented prefill|kv_cache_dtype"):
            Factory.validate_engine_config(neuron_config, vllm_config)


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


# =============================================================================
# RoPE and the softmax scale against transformers
# =============================================================================


@pytest.mark.parametrize("variant", ["pinned_yarn", "default_rope"])
def test_rope_tables_match_transformers(variant):
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3Attention,
        DeepseekV3RotaryEmbedding,
    )

    config = copy.deepcopy(utils.PINNED_CONFIG)
    if variant == "default_rope":
        config.update(utils.TINY_DIRECT_Q_OVERRIDES)
    hf = utils.hf_config(config)
    ours = src.DeepseekV3Config.from_configs(hf)

    hf_rope = DeepseekV3RotaryEmbedding(config=hf)
    rope = model_module.DeepseekV3RotaryEmbedding(ours)
    torch.testing.assert_close(rope.inv_freq, hf_rope.inv_freq, rtol=0, atol=0)
    assert rope.attention_factor == pytest.approx(hf_rope.attention_scaling)

    # cos/sin at positions up to the model length of the pinned checkpoint.
    positions = torch.tensor([0, 1, 17, 255, 2047, 4095, 4096, 8191])
    x = torch.zeros(1, 1, dtype=torch.bfloat16)
    hf_cos, hf_sin = hf_rope(x, positions[None])
    cos, sin = rope(positions, torch.device("cpu"), torch.bfloat16)
    torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=0)
    torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=0)

    with torch.device("meta"):
        hf_attn = DeepseekV3Attention(hf, layer_idx=0)
    assert ours.softmax_scale == pytest.approx(hf_attn.scaling, rel=1e-12)
