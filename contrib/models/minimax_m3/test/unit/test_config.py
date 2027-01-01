# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and rejection rules of the MiniMax-M3 text model. CPU only.

1. ``MiniMaxM3Config.from_configs`` maps the ``config.json`` of the pinned
   checkpoint the same way in the three forms that reach it: the raw dict,
   the vLLM ``MiniMaxM3Config`` object that the engine builds, and the
   transformers ``MiniMaxM3VLConfig`` object.
2. The factory rejects the settings that the model does not implement
   (dtype, quantization, RoPE type, tied embeddings, router type, QK norm
   type, the attention output gate, the SwiGLU constants), a TP size that
   does not shard the heads or experts, a model length past the sparse
   attention window, a chunked prefill without segmented prefill, an FP8 KV
   cache, speculative decoding and pipeline or decode context parallelism.
3. The factory takes the ``text_neuron_config`` and ``encoder_neuron_config``
   that the model runner passes for a checkpoint config with a vision config.

The checkpoint's ``config.json`` comes from ``MINIMAX_M3_CHECKPOINT_DIR`` or
from the Hugging Face Hub at the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m3/test/unit/test_config.py -v
"""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from minimax_m3_test_utils import read_config_json, tiny_config_dict

from _local_src import src_module

config_mod = src_module("config")
factory_mod = src_module("factory")
Config = config_mod.MiniMaxM3Config
Factory = factory_mod.MiniMaxM3ForCausalLM


@pytest.fixture(scope="module")
def raw_config() -> dict:
    return read_config_json()


def _check_checkpoint(cfg) -> None:
    """The text fields of MiniMaxAI/MiniMax-M3 at the pinned revision."""
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size) == (
        6144,
        60,
        200064,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        64,
        4,
        128,
    )
    assert (cfg.rotary_dim, cfg.rope_theta, cfg.rope_type) == (64, 5000000.0, "default")
    assert (cfg.dense_intermediate_size, cfg.intermediate_size) == (12288, 3072)
    assert (cfg.shared_intermediate_size, cfg.n_shared_experts) == (3072, 1)
    assert (cfg.num_local_experts, cfg.num_experts_per_tok) == (128, 4)
    assert cfg.routed_scaling_factor == 2.0
    assert (cfg.swiglu_alpha, cfg.swiglu_limit, cfg.swiglu_beta) == (1.702, 7.0, 1.0)
    assert cfg.moe_layers == [False] * 3 + [True] * 57
    assert cfg.sparse_window == 2048
    assert cfg.max_position_embeddings == 1048576
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16


def test_from_configs_maps_the_checkpoint_config_in_each_form(raw_config, tmp_path):
    """The raw dict, the vLLM config and the transformers config map the same."""
    from transformers.models.minimax_m3_vl import MiniMaxM3VLConfig
    from vllm.transformers_utils.config import get_config

    with open(tmp_path / "config.json", "w") as f:
        json.dump(raw_config, f)
    from_raw = Config.from_configs(raw_config)
    vllm_config = get_config(str(tmp_path), trust_remote_code=False)
    assert type(vllm_config).__module__.startswith("vllm.")
    from_vllm = Config.from_configs(vllm_config)
    # The transformers class by name: vLLM registers its own config class for
    # the model type with AutoConfig.
    from_hf = Config.from_configs(MiniMaxM3VLConfig.from_pretrained(str(tmp_path)))
    for cfg in (from_raw, from_vllm, from_hf):
        _check_checkpoint(cfg)
    for name in Config.__dataclass_fields__:
        assert getattr(from_vllm, name) == getattr(from_raw, name), name
        assert getattr(from_hf, name) == getattr(from_raw, name), name


def test_supported_tp_sizes_of_the_checkpoint(raw_config):
    """TP 1 to 64 in powers of two shard the 64 Q heads, 4 KV heads and 128 experts."""
    assert factory_mod.supported_tp_sizes(Config.from_configs(raw_config)) == [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
    ]


def test_factory_accepts_the_checkpoint_config(raw_config):
    Factory._validate_config(raw_config, None)


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"torch_dtype": "float16"}, "supports bfloat16 only"),
        ({"quantization_config": {"quant_method": "fp8"}}, "BF16 checkpoint only"),
        (
            {"text_config.rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "default RoPE",
        ),
        ({"text_config.tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"text_config.scoring_func": "softmax"}, "sigmoid router"),
        ({"text_config.use_routing_bias": False}, "sigmoid router"),
        ({"text_config.n_shared_experts": 2}, "one shared expert"),
        ({"text_config.qk_norm_type": "per_layer"}, "per-head QK norm"),
        ({"text_config.use_qk_norm": False}, "per-head QK norm"),
        ({"text_config.attention_output_gate": True}, "attention output gate"),
        ({"text_config.swiglu_alpha": 1.0}, "SwiGLU alpha"),
        ({"text_config.rotary_dim": 129}, "rotary dim"),
        ({"text_config.moe_layer_freq": [0, 1]}, "MoE layer pattern"),
    ],
)
def test_factory_rejects_unsupported_config(raw_config, patch, message):
    cfg = copy.deepcopy(raw_config)
    for key, value in patch.items():
        target = cfg
        *path, last = key.split(".")
        for part in path:
            target = target[part]
        target[last] = value
    with pytest.raises(ValueError, match=message):
        Factory._validate_config(cfg, None)


def test_factory_rejects_a_quantization_mode():
    neuron_config = SimpleNamespace(quantization="fp8")
    with pytest.raises(ValueError, match="quantization='fp8'"):
        Factory._validate_config(tiny_config_dict(), neuron_config)


def _engine(tp=64, max_model_len=2048, batched=2048, **extra):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=extra.get("pp", 1),
            decode_context_parallel_size=extra.get("dcp", 1),
        ),
        speculative_config=extra.get("spec"),
        cache_config=SimpleNamespace(cache_dtype=extra.get("kv", "auto")),
        model_config=SimpleNamespace(
            dtype=extra.get("dtype", torch.bfloat16), max_model_len=max_model_len
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=batched),
    )


def test_engine_config_of_the_tested_setup_is_accepted(raw_config):
    """TP 64, a 2048-token model length and one prefill step per prompt."""
    Factory._validate_engine_config(raw_config, None, _engine())
    Factory._validate_engine_config(raw_config, None, None)


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine(tp=128), "tensor_parallel_size=128"),
        (_engine(tp=12), "tensor_parallel_size=12"),
        (
            _engine(max_model_len=4096, batched=4096),
            "Set --max-model-len to 2048 or less",
        ),
        (_engine(batched=1024), "needs segmented prefill"),
        (_engine(kv="fp8"), "kv_cache_dtype='fp8'"),
        (_engine(dtype=torch.float16), "dtype=torch.float16"),
        (_engine(spec=object()), "speculative decoding"),
        (_engine(pp=2), "pipeline parallelism"),
        (_engine(dcp=2), "decode context parallelism"),
    ],
)
def test_factory_rejects_unsupported_engine_config(raw_config, engine, message):
    with pytest.raises(ValueError, match=message):
        Factory._validate_engine_config(raw_config, None, engine)


def test_segmented_prefill_allows_chunked_prefill(raw_config):
    """With kv_segment_size_buckets, a prompt may prefill in several steps."""
    neuron_config = SimpleNamespace(kv_segment_size_buckets=[1024], quantization=None)
    Factory._validate_engine_config(raw_config, neuron_config, _engine(batched=1024))


def test_from_configs_takes_the_runner_multimodal_arguments(monkeypatch):
    """The runner passes text_neuron_config and encoder_neuron_config for a VL config."""
    built = []
    model_mod = src_module("model")
    monkeypatch.setattr(
        model_mod.MiniMaxM3ForCausalLM,
        "from_configs",
        classmethod(lambda cls, hf, nc: built.append(nc) or "model"),
    )
    neuron_config = SimpleNamespace(quantization=None, kv_segment_size_buckets=None)
    cfg = tiny_config_dict()
    assert (
        Factory.from_configs(
            hf_config=cfg,
            text_neuron_config=neuron_config,
            encoder_neuron_config=object(),
        )
        == "model"
    )
    assert Factory.from_configs(cfg, neuron_config) == "model"
    assert built == [neuron_config, neuron_config]
    with pytest.raises(ValueError, match="Give only one of them"):
        Factory.from_configs(cfg, neuron_config, text_neuron_config=neuron_config)
