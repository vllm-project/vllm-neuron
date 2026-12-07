# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory tests for the Voxtral contrib model (CPU).

1. ``test_config_from_checkpoint``: ``VoxtralTextConfig.from_configs`` reads
   the text decoder of the real ``config.json`` of the pinned revision from
   each config form (the HF config object, the dict, the file and the
   checkpoint directory).
2. ``test_config_rejects_unsupported``: the config rejects what the decoder
   does not implement.
3. ``test_factory_rejects_unsupported``: the factory rejects a quantization and
   an ``encoder_neuron_config``.
4. ``test_tp_layout``: the TP degrees that the sharding accepts and rejects,
   checked at model construction.
5. ``test_prefill_must_fit_one_step`` and ``test_engine_config_checks``: the
   factory rejects a scheduler setup that can split a prompt across prefill
   steps without segmented prefill, and an FP8 KV cache.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/voxtral/test/unit/test_config.py -v
"""

import copy
import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from voxtral_test_utils import (
    ARCHITECTURE,
    TENSOR_PARALLEL_SIZE,
    config_dir,
    read_json,
)


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


@pytest.fixture(scope="module")
def checkpoint_dir() -> str:
    return config_dir()


@pytest.fixture(scope="module")
def raw_config(checkpoint_dir) -> dict:
    return read_json(checkpoint_dir, "config.json")


@pytest.fixture(scope="module")
def hf_config(checkpoint_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint_dir)


def test_config_from_checkpoint(checkpoint_dir, raw_config, hf_config):
    """The config dataclass reads every field of the real text_config."""
    VoxtralTextConfig = src_module("config").VoxtralTextConfig
    raw_text = raw_config["text_config"]

    sources = (
        hf_config,
        raw_config,
        os.path.join(checkpoint_dir, "config.json"),
        checkpoint_dir,
    )
    for source in sources:
        config = VoxtralTextConfig.from_configs(source, None)
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rms_norm_eps",
            "rope_theta",
            "attention_bias",
            "mlp_bias",
            "hidden_act",
            "sliding_window",
        ):
            assert getattr(config, field) == raw_text[field], (field, type(source))
        # config.json sets no tie_word_embeddings: the head is untied.
        assert "tie_word_embeddings" not in raw_text
        assert "tie_word_embeddings" not in raw_config
        assert config.tie_word_embeddings is False
        # The values of Voxtral-Mini-3B-2507 that the READMEs state.
        assert (config.num_attention_heads, config.num_key_value_heads) == (32, 8)
        assert (config.head_dim, config.hidden_size) == (128, 3072)
        assert config.rope_theta == 1e8
        assert config.rope_scaling is None
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is None


def test_config_rejects_unsupported(raw_config):
    """The config rejects each setting that the decoder does not implement."""
    VoxtralTextConfig = src_module("config").VoxtralTextConfig
    VoxtralTextConfig.from_configs(raw_config, None)

    cases = (
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "bias"),
        ({"mlp_bias": True}, "bias"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_scaling"),
        (
            {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "rope_theta": 1e8,
                }
            },
            "rope_scaling",
        ),
        ({"sliding_window": 4096}, "sliding_window"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
    )
    for override, message in cases:
        bad = copy.deepcopy(raw_config)
        bad["text_config"].update(override)
        with pytest.raises(ValueError, match=message):
            VoxtralTextConfig.from_configs(bad, None)

    tied = copy.deepcopy(raw_config)
    tied["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        VoxtralTextConfig.from_configs(tied, None)

    no_text = {k: v for k, v in raw_config.items() if k != "text_config"}
    with pytest.raises(ValueError, match="text_config"):
        VoxtralTextConfig.from_configs(no_text, None)


def test_factory_rejects_unsupported(hf_config):
    """The factory rejects a quantization and an encoder_neuron_config."""
    factory = getattr(src_package(), ARCHITECTURE)
    factory._validate_config(None)
    factory._validate_config(SimpleNamespace(quantization="bf16"))
    for quantization in ("fp8", "mxfp4", "bf"):
        with pytest.raises(ValueError, match="Quantization"):
            factory._validate_config(SimpleNamespace(quantization=quantization))
    with pytest.raises(ValueError, match="encoder_neuron_config"):
        factory.from_configs(
            hf_config, text_neuron_config=None, encoder_neuron_config=object()
        )


def test_tp_layout(monkeypatch, hf_config):
    """The decoder builds at the TP degrees that divide its heads, and not others.

    32 Q heads and 8 KV heads: TP 1 to 8 split the KV heads, TP 16 and 32
    copy each KV head to 2 and 4 ranks. TP 3, 6 and 12 do not divide the
    heads, and TP 64 gives less than one Q head per rank.
    """
    config_mod = src_module("config")
    model_mod = src_module("model")
    config = config_mod.VoxtralTextConfig.from_configs(hf_config, None)

    def build(world_size):
        monkeypatch.setattr(model_mod, "get_tp_group", lambda: _FakeTPGroup(world_size))
        with torch.device("meta"):
            return model_mod.VoxtralTextForCausalLM(config)

    for world_size, nq, nkv in ((1, 32, 8), (2, 16, 4), (4, 8, 2), (8, 4, 1)):
        model = build(world_size)
        attn = model.language_model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == nq
        assert attn.num_key_value_heads_per_rank == nkv
        assert attn.num_kv_replicas == 1
    # The tested TP: 4 Q heads and 1 KV head per rank.
    attn = build(TENSOR_PARALLEL_SIZE).language_model.layers[0].self_attn
    assert (attn.num_attention_heads_per_rank, attn.num_key_value_heads_per_rank) == (
        4,
        1,
    )
    for world_size, replicas in ((16, 2), (32, 4)):
        attn = build(world_size).language_model.layers[0].self_attn
        assert attn.num_key_value_heads_per_rank == 1
        assert attn.num_kv_replicas == replicas
    for world_size in (3, 6, 12, 64):
        with pytest.raises(ValueError, match="TP"):
            build(world_size)


def test_prefill_must_fit_one_step():
    """A prompt may span prefill steps only when segmented prefill is on."""
    check = src_module("factory").check_prefill_fits_one_step

    check(2048, 2048, segmented_prefill=False)
    check(4096, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(1000, 2048, segmented_prefill=False)


def _engine_config(
    max_num_batched_tokens: int,
    max_model_len: int,
    neuron_config: dict,
    cache_dtype: str = "auto",
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        additional_config={"neuron_config": neuron_config},
    )


def test_engine_config_checks(monkeypatch):
    """The factory checks vLLM's current engine config: prefill and KV dtype."""
    import vllm.config

    check = src_module("factory")._check_engine_config

    # Outside an engine there is no config, and nothing to check.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    check()

    cases = (
        # (engine config, expected error message or None)
        (_engine_config(2048, 2048, {}), None),
        # 1024 is a segment size, so segmented prefill turns on.
        (_engine_config(1024, 2048, {}), None),
        # 1000 is not a segment size, so segmented prefill stays off.
        (_engine_config(1000, 2048, {}), "segmented prefill"),
        (_engine_config(1000, 2048, {"kv_segment_size_buckets": [512]}), None),
        (_engine_config(2048, 2048, {}, cache_dtype="fp8"), "kv_cache_dtype"),
        (_engine_config(2048, 2048, {}, cache_dtype="fp8_e4m3"), "kv_cache_dtype"),
    )
    for config, error in cases:
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda c=config: c
        )
        if error is None:
            check()
        else:
            with pytest.raises(ValueError, match=error):
                check()
