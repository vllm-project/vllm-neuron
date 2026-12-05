# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, TP and factory checks of the Molmo text decoder. CPU only.

These tests check:

1. ``MolmoTextConfig.from_configs`` maps the ``config.json`` of the pinned
   checkpoint, as a dict, as a file and as the ``transformers`` config
   object (with a ``rope_parameters`` dict, as vLLM leaves it).
2. The config rejects the Molmo options that the model does not implement.
3. TP 4 is the only TP degree that shards the checkpoint.
4. The factory rejects the Neuron and vLLM options that the model does not
   implement.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo/test/unit -v
"""

import importlib.util
import json
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")

MolmoTextConfig = _config.MolmoTextConfig

EXPECTED = {
    "hidden_size": 3584,
    "intermediate_size": 37888,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "layer_norm_eps": 1e-6,
    "rope_theta": 1e6,
    "max_position_embeddings": 4096,
    "vocab_size": 152064,
    "embedding_size": 152064,
}


@pytest.fixture(scope="module")
def raw_config():
    return _reference.read_config_json()


def _check(config):
    for key, value in EXPECTED.items():
        assert getattr(config, key) == value, key
    assert config.mlp_branch_size == 18944
    assert config.torch_dtype == torch.bfloat16


def test_pinned_config_as_dict(raw_config):
    assert raw_config["torch_dtype"] == "float32"
    _check(MolmoTextConfig.from_configs(raw_config))


def test_pinned_config_as_file(raw_config, tmp_path):
    with open(tmp_path / "config.json", "w") as f:
        json.dump(raw_config, f)
    _check(MolmoTextConfig.from_configs(str(tmp_path)))
    _check(MolmoTextConfig.from_configs(str(tmp_path / "config.json")))


def test_pinned_config_as_transformers_object(raw_config):
    """The remote config object, with RoPE moved under ``rope_parameters``."""
    from transformers import PretrainedConfig

    values = dict(raw_config)
    theta = values.pop("rope_theta")
    config = PretrainedConfig()
    for key, value in values.items():
        if key not in ("model_type", "auto_map", "torch_dtype"):
            setattr(config, key, value)
    config.rope_parameters = {"rope_type": "default", "rope_theta": theta}
    _check(MolmoTextConfig.from_configs(config))


@pytest.mark.parametrize(
    "key, value",
    [
        ("layer_norm_type", "default"),
        ("norm_after", True),
        ("attention_layer_norm", True),
        ("clip_qkv", 8.0),
        ("qkv_bias", False),
        ("weight_tying", True),
        ("tie_word_embeddings", True),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
    ],
)
def test_config_rejects_unsupported_options(raw_config, key, value):
    with pytest.raises(ValueError, match=key):
        MolmoTextConfig.from_configs(dict(raw_config, **{key: value}))


def test_config_rejects_scaled_rope_parameters(raw_config):
    values = dict(raw_config)
    values.pop("rope_theta")
    values["rope_parameters"] = {
        "rope_type": "yarn",
        "rope_theta": 1e6,
        "factor": 4.0,
    }
    with pytest.raises(ValueError, match="rope_scaling"):
        MolmoTextConfig.from_configs(values)


def test_config_rejects_other_shapes(raw_config):
    with pytest.raises(ValueError, match="embedding_size"):
        MolmoTextConfig.from_configs(dict(raw_config, embedding_size=152192))
    with pytest.raises(ValueError, match="not even"):
        MolmoTextConfig.from_configs(dict(raw_config, intermediate_size=37887))
    with pytest.raises(ValueError, match="num_key_value_heads"):
        MolmoTextConfig.from_configs(dict(raw_config, num_key_value_heads=3))
    with pytest.raises(ValueError, match="dtype"):
        MolmoTextConfig.from_configs(dict(raw_config, torch_dtype="float16"))
    with pytest.raises(ValueError, match="Compute dtype"):
        MolmoTextConfig(torch_dtype=torch.float32)


def test_tp_degrees(raw_config):
    """TP 4 is the only degree that shards the heads, the MLP and the vocabulary."""
    config = MolmoTextConfig.from_configs(raw_config)
    _model.check_tp_degree(config, 4)
    for tp in (1, 2, 7, 8, 14, 16, 28, 32):
        with pytest.raises(ValueError, match=f"TP size {tp} "):
            _model.check_tp_degree(config, tp)


def test_mlp_chunks_at_tp4(raw_config):
    """A 4736-column rank shard runs as one 4096 and one 640 kernel chunk."""
    config = MolmoTextConfig.from_configs(raw_config)
    shard = config.mlp_branch_size // 4
    assert shard == 4736
    assert _model.mlp_chunks(shard) == [(0, 4096), (4096, 640)]
    assert _model.mlp_chunks(4096) == [(0, 4096)]


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("quantization", "fp8", "Quantization"),
        ("attention_dp_size", 2, "attention_dp_size"),
        ("mlp_dp_size", 2, "mlp_dp_size"),
        ("embedding_dp_size", 2, "embedding_dp_size"),
        ("lm_head_dp_size", 2, "lm_head_dp_size"),
        ("fp8_packed_kv", True, "fp8_packed_kv"),
    ],
)
def test_factory_rejects_neuron_options(field, value, match):
    from vllm_neuron.model.neuron_config import NeuronConfig

    neuron_config = NeuronConfig()
    setattr(neuron_config, field, value)
    with pytest.raises(ValueError, match=match):
        _factory.MolmoForCausalLM._validate_config(neuron_config)


def test_factory_accepts_bf16_quantization():
    from vllm_neuron.model.neuron_config import NeuronConfig

    for quantization in (None, "bf16"):
        neuron_config = NeuronConfig()
        neuron_config.quantization = quantization
        _factory.MolmoForCausalLM._validate_config(neuron_config)
    _factory.MolmoForCausalLM._validate_config(None)


def test_vllm_config_checks():
    _factory.check_prefill_chunking(2048, 2048, None)
    _factory.check_prefill_chunking(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(1024, 2048, None)

    _factory.check_kv_cache_dtype("auto")
    _factory.check_kv_cache_dtype("bfloat16")
    with pytest.raises(ValueError, match="KV cache dtype"):
        _factory.check_kv_cache_dtype("fp8")

    _factory.check_model_dtype(torch.bfloat16)
    for dtype in (torch.float32, torch.float16):
        with pytest.raises(ValueError, match="--dtype bfloat16"):
            _factory.check_model_dtype(dtype)

    _factory.check_prompt_embeds(False)
    with pytest.raises(ValueError, match="enable-prompt-embeds"):
        _factory.check_prompt_embeds(True)

    _factory.check_decode_context_parallel(1)
    with pytest.raises(ValueError, match="decode_context_parallel_size"):
        _factory.check_decode_context_parallel(2)
