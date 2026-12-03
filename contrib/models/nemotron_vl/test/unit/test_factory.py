# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory and sharding tests for the Llama-3.1-Nemotron-Nano-VL contrib model (CPU).

1. ``test_factory_accepts_pinned_config``: the pinned config and the engine
   settings of the integration test pass the checks.
2. ``test_factory_rejects_unsupported_config``: the factory rejects checkpoint
   configs that ``model.py`` does not implement.
3. ``test_factory_rejects_unsupported_neuron_config``: the factory rejects
   quantization and component data parallelism in ``neuron_config``.
4. ``test_factory_rejects_unsupported_engine_config``: the factory rejects an
   FP8 KV cache, LoRA, speculative decoding, decode context parallelism, and a
   prefill in more than one step without segmented prefill.
5. ``test_tp_head_split``: the per-rank head counts of the pinned geometry at
   the TP sizes that divide the heads, and a clear error at the others.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_vl/test/unit/test_factory.py -v
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from nemotron_vl_test_utils import PINNED_CONFIG, TP_SIZE


def _factory():
    return src_package().LlamaNemotronNanoVLForCausalLM


def _hf_config(top: dict | None = None, llm: dict | None = None):
    """The pinned config as the class of hf_config.py, with overrides."""
    raw = copy.deepcopy(PINNED_CONFIG)
    raw.update(top or {})
    raw["llm_config"].update(llm or {})
    return src_module("hf_config").LlamaNemotronNanoVLConfig(**raw)


def _engine(
    cache_dtype="auto",
    lora_config=None,
    speculative_config=None,
    dcp=1,
    max_num_batched_tokens=2048,
    max_model_len=2048,
):
    """An engine config with the fields the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        lora_config=lora_config,
        speculative_config=speculative_config,
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )


def test_factory_accepts_pinned_config():
    """The pinned config and the integration-test engine settings pass."""
    factory = _factory()
    factory._validate_config(_hf_config(), NeuronConfig())
    factory._validate_config(copy.deepcopy(PINNED_CONFIG), None)
    factory._validate_engine_config(NeuronConfig(), _engine())
    factory._validate_engine_config(NeuronConfig(), None)
    # A chunked prefill with segmented prefill on reads the cached context.
    factory._validate_engine_config(
        NeuronConfig(kv_segment_size_buckets=[512]),
        _engine(max_num_batched_tokens=512, max_model_len=2048),
    )


@pytest.mark.parametrize(
    "top, llm, match",
    [
        ({"quantization_config": {"quant_method": "fp8"}}, {}, "Quantized"),
        ({}, {"quantization_config": {"quant_method": "fp8"}}, "Quantized"),
        ({}, {"torch_dtype": "float16"}, "BF16"),
        ({}, {"hidden_act": "gelu"}, "hidden_act"),
        ({}, {"attention_bias": True}, "attention_bias"),
        ({}, {"mlp_bias": True}, "mlp_bias"),
        ({}, {"tie_word_embeddings": True}, "tie_word_embeddings"),
        (
            {},
            {
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 8192,
                }
            },
            "rope_type",
        ),
    ],
)
def test_factory_rejects_unsupported_config(top, llm, match):
    """A config that model.py does not implement stops with a clear error."""
    with pytest.raises(ValueError, match=match):
        _factory()._validate_config(_hf_config(top, llm), NeuronConfig())


@pytest.mark.parametrize(
    "neuron_config, match",
    [
        (NeuronConfig(quantization="fp8"), "quantization"),
        (NeuronConfig(attention_dp_size=2), "attention_dp_size"),
        (NeuronConfig(embedding_dp_size=2), "embedding_dp_size"),
        (NeuronConfig(mlp_dp_size=2), "mlp_dp_size"),
        (NeuronConfig(lm_head_dp_size=2), "lm_head_dp_size"),
    ],
)
def test_factory_rejects_unsupported_neuron_config(neuron_config, match):
    with pytest.raises(ValueError, match=match):
        _factory()._validate_config(_hf_config(), neuron_config)


@pytest.mark.parametrize(
    "engine, match",
    [
        (_engine(cache_dtype="fp8"), "kv_cache_dtype"),
        (_engine(lora_config=object()), "LoRA"),
        (_engine(speculative_config=object()), "Speculative"),
        (_engine(dcp=2), "context parallelism"),
        (_engine(max_num_batched_tokens=512, max_model_len=2048), "segmented"),
    ],
)
def test_factory_rejects_unsupported_engine_config(engine, match):
    with pytest.raises(ValueError, match=match):
        _factory()._validate_engine_config(NeuronConfig(), engine)


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


@pytest.mark.parametrize(
    "tp, q_per_rank, kv_per_rank, kv_replicas",
    [
        (1, 32, 8, 1),
        (2, 16, 4, 1),
        (4, 8, 2, 1),
        (TP_SIZE, 4, 1, 1),
        (16, 2, 1, 2),
        (32, 1, 1, 4),
    ],
)
def test_tp_head_split(monkeypatch, tp, q_per_rank, kv_per_rank, kv_replicas):
    """32 query heads and 8 KV heads split over the TP ranks."""
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup(tp))
    config = src_module("config").NemotronVLConfig.from_configs(PINNED_CONFIG)
    with torch.device("meta"):
        attn = model.NemotronVLAttention(config, layer_idx=0)
        mlp = model.NemotronVLMLP(config)
    assert attn.num_attention_heads_per_rank == q_per_rank
    assert attn.num_key_value_heads_per_rank == kv_per_rank
    assert attn.num_kv_replicas == kv_replicas
    head_dim = config.head_dim
    assert tuple(attn.qkv_proj_weight.shape) == (
        config.hidden_size,
        (q_per_rank + 2 * kv_per_rank) * head_dim,
    )
    assert tuple(attn.o_proj_weight.shape) == (
        q_per_rank * head_dim,
        config.hidden_size,
    )
    assert mlp.intermediate_size_per_rank == config.intermediate_size // tp


@pytest.mark.parametrize("tp", [3, 5, 6])
def test_tp_head_split_rejects_tp_that_does_not_divide(monkeypatch, tp):
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup(tp))
    config = src_module("config").NemotronVLConfig.from_configs(PINNED_CONFIG)
    with torch.device("meta"), pytest.raises(ValueError, match="TP size"):
        model.NemotronVLAttention(config, layer_idx=0)
