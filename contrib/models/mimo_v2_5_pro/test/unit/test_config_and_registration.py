# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the MiMo-V2 registration, config and factory checks.

The tests check:

1. The plugin entry point registers ``MiMoV2ForCausalLM`` with vLLM's
   ``ModelRegistry`` as the lazy ``"module:Class"`` string.
2. ``MiMoV2Config.from_configs`` maps the pinned ``config.json`` and the
   remote-code config of XiaomiMiMo/MiMo-V2.5 to the same values.
3. The tensor-parallel degrees that the factory accepts, and the configs
   and scheduler settings that it rejects.
4. The fused qkv chunk count comes from the weight index.
5. The tests pin the checkpoint revision.

The pinned ``config.json``, the weight index and the remote-code files
(about 7 MB) come from the Hugging Face Hub, or from
``MIMO_V2_5_CHECKPOINT_DIR``. No weight file is read.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mimo_v2_5_pro/test/unit/test_config_and_registration.py -v
"""

import importlib.util
import json
import os
import pathlib
import re
import sys
import tomllib
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_mimo_v2_5_pro_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mimo_v2_test_utils")
MODEL_DIR = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")


@pytest.fixture(scope="module")
def code_dir():
    return utils.remote_code_dir()


@pytest.fixture(scope="module")
def raw_config(code_dir):
    with open(os.path.join(code_dir, "config.json")) as f:
        return json.load(f)


def test_plugin_registers_architecture():
    """``register()`` maps the architecture to the lazy factory string."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    plugin.register()
    plugin.register()  # A second call is harmless.
    assert utils.ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert plugin.IMPLEMENTATION == "mimo_v2_5_pro_neuron.factory:MiMoV2ForCausalLM"
    module, cls = plugin.IMPLEMENTATION.split(":")
    assert module.endswith(".factory") and hasattr(_local_src.load("factory"), cls)


def test_pyproject_entry_point():
    """The ``vllm.general_plugins`` entry point names the plugin module."""
    with open(MODEL_DIR / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry == {"mimo_v2_5_pro_neuron": "mimo_v2_5_pro_neuron.plugin:register"}
    package_dir = project["tool"]["setuptools"]["package-dir"]
    assert package_dir["mimo_v2_5_pro_neuron"] == "src"
    assert package_dir["mimo_v2_5_pro_neuron.kernels"] == "src/kernels"


def test_config_maps_pinned_checkpoint(code_dir, raw_config):
    """The raw config and the remote-code config give the same model config."""
    config_cls = _local_src.load().MiMoV2Config
    from_json = config_cls.from_configs(os.path.join(code_dir, "config.json"))
    from_hf = config_cls.from_configs(utils.transformers_config(code_dir))
    for cfg in (from_json, from_hf):
        assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size) == (
            4096,
            48,
            152576,
        )
        assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (64, 4)
        assert (cfg.swa_num_attention_heads, cfg.swa_num_key_value_heads) == (64, 8)
        assert (cfg.head_dim, cfg.v_head_dim, cfg.rope_dim(0), cfg.rope_dim(1)) == (
            192,
            128,
            64,
            64,
        )
        assert (cfg.rope_theta, cfg.swa_rope_theta, cfg.sliding_window) == (
            10000000,
            10000,
            128,
        )
        assert (cfg.n_routed_experts, cfg.num_experts_per_tok) == (256, 8)
        assert cfg.moe_intermediate_size == 2048 and cfg.intermediate_size == 16384
        assert cfg.attention_value_scale == pytest.approx(0.707)
        assert cfg.add_swa_attention_sink_bias and not cfg.add_full_attention_sink_bias
        assert cfg.routed_scaling_factor == 1.0
        assert cfg.torch_dtype == torch.bfloat16
        assert cfg.hybrid_layer_pattern == raw_config["hybrid_layer_pattern"]
        assert cfg.moe_layer_freq == raw_config["moe_layer_freq"]
    full = [i for i in range(48) if not from_json.is_swa_layer(i)]
    assert full == [0, 5, 11, 17, 23, 29, 35, 41, 47]
    assert [i for i in range(48) if not from_json.is_moe_layer(i)] == [0]


def test_supported_tp_sizes(code_dir):
    """TP 64 (the integration test) is valid. TP 4 and TP 128 are not."""
    factory = _local_src.load("factory")
    hf = utils.transformers_config(code_dir)
    assert factory.supported_tp_sizes(hf, limit=128) == [8, 16, 32, 64]
    factory.validate_tp_layout(hf, 64)
    with pytest.raises(ValueError, match="different KV head count"):
        factory.validate_tp_layout(hf, 4)
    with pytest.raises(ValueError, match="num_attention_heads"):
        factory.validate_tp_layout(hf, 128)


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("torch_dtype", torch.float16, "bfloat16 only"),
        ("scoring_func", "softmax", "scoring_func"),
        ("topk_method", "greedy", "topk_method"),
        ("n_group", 8, "n_group"),
        ("topk_group", 4, "topk_group"),
        ("norm_topk_prob", False, "norm_topk_prob"),
        ("hidden_act", "gelu", "hidden_act"),
        ("attention_bias", True, "attention_bias"),
        ("tie_word_embeddings", True, "tie_word_embeddings"),
        ("attention_projection_layout", "split", "fused qkv_proj"),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}, "default RoPE"),
    ],
)
def test_factory_rejects_unsupported_config(code_dir, field, value, match):
    """The factory stops at construction for a config that it does not support."""
    factory = _local_src.load("factory")
    hf = utils.transformers_config(code_dir)
    raw = hf.to_dict()
    raw.pop("rope_parameters", None)
    raw[field] = value
    if field == "torch_dtype":
        raw.pop("dtype", None)
    with pytest.raises(ValueError, match=match):
        factory.MiMoV2ForCausalLM._validate_config(raw, None)
    factory.MiMoV2ForCausalLM._validate_config(hf, None)


def _engine(prefix_caching: bool, batched_tokens: int, model_len: int):
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=batched_tokens),
        model_config=SimpleNamespace(max_model_len=model_len),
    )


def test_factory_rejects_chunked_prefill_and_prefix_caching():
    """The prefill attends to one step only, so the factory needs one-step prefill."""
    factory = _local_src.load("factory")
    factory.validate_scheduling(None)
    factory.validate_scheduling(_engine(False, 2048, 2048))
    with pytest.raises(ValueError, match="prefix caching"):
        factory.validate_scheduling(_engine(True, 2048, 2048))
    with pytest.raises(ValueError, match="chunked prefill"):
        factory.validate_scheduling(_engine(False, 1024, 2048))


def test_qkv_chunk_count_comes_from_the_index(code_dir, tmp_path):
    """The pinned index saves the fused qkv weights in 4 chunks."""
    model = _local_src.load("model")
    assert model.qkv_chunk_count(code_dir, default=1) == 4
    assert model.qkv_chunk_count(str(tmp_path), default=4) == 4
    (tmp_path / utils.INDEX_FILE).write_text(
        json.dumps({"metadata": {}, "weight_map": {}})
    )
    assert model.qkv_chunk_count(str(tmp_path), default=2) == 2
    assert model.local_checkpoint_dir(str(tmp_path)) == str(tmp_path)


def test_checkpoint_is_pinned_revision():
    """The tests pin a 40-hex revision of the checkpoint."""
    assert re.fullmatch(r"[0-9a-f]{40}", utils.HF_REVISION)
    assert utils.MODEL_ID == "XiaomiMiMo/MiMo-V2.5"
    integration = (MODEL_DIR / "test" / "integration" / "test_model.py").read_text()
    assert "utils.HF_REVISION" in integration and "utils.MODEL_ID" in integration
