# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory tests for the Granite 4 Vision contrib model (CPU).

1. ``test_registry_and_config``: ``Granite4VisionTextConfig.from_configs``
   maps the text config of the pinned checkpoint, from the HF config object,
   the ``config.json`` dict and the checkpoint directory.
2. ``test_config_rejects_unsupported``: the config rejects RoPE scaling, a
   projection bias, an activation other than SiLU and a dtype other than
   BF16.
3. ``test_factory_rejects_unsupported_config``: the factory rejects a
   quantization other than BF16, also when the model runner passes it as
   ``text_neuron_config`` with the ``encoder_neuron_config`` that the platform
   makes for a config with a ``vision_config``.
4. ``test_prefill_chunking_check``: a prompt that can prefill in more than one
   step needs segmented prefill.
5. ``test_tp_head_layout``: the head split at TP 8 (5 Q heads and 1 KV head on
   each rank), and the TP sizes that the attention rejects.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite4_vision/test/unit/test_config.py -v
"""

import copy

import pytest
import torch

from _local_src import src_module, src_package
from granite4_vision_test_utils import (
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
def config_json() -> dict:
    return read_json(config_dir(), "config.json")


def test_registry_and_config(config_json):
    """The text config of the pinned checkpoint maps to the dataclass."""
    from transformers import AutoConfig

    TextConfig = src_module("config").Granite4VisionTextConfig
    hf_config = AutoConfig.from_pretrained(config_dir())
    assert hf_config.architectures == [ARCHITECTURE]
    assert config_json["dtype"] == "bfloat16"
    for source in (hf_config, config_json, config_dir()):
        cfg = TextConfig.from_configs(source, None)
        assert cfg.num_hidden_layers == 40
        assert cfg.hidden_size == 2560
        assert cfg.intermediate_size == 8192
        assert cfg.num_attention_heads == 40
        assert cfg.num_key_value_heads == 8
        assert cfg.head_dim == 64
        assert cfg.vocab_size == 100352
        assert cfg.max_position_embeddings == 131072
        assert cfg.rope_theta == 10000000
        assert cfg.rope_scaling is None
        assert cfg.rms_norm_eps == 1e-5
        assert cfg.tie_word_embeddings is True
        assert cfg.embedding_multiplier == 12
        assert cfg.attention_multiplier == 0.015625
        assert cfg.residual_multiplier == 0.22
        assert cfg.logits_scaling == 10
        assert cfg.torch_dtype == torch.bfloat16


def test_config_rejects_unsupported(config_json):
    """RoPE scaling, a bias, another activation and another dtype are rejected."""
    TextConfig = src_module("config").Granite4VisionTextConfig

    yarn = copy.deepcopy(config_json)
    yarn["text_config"]["rope_scaling"] = {
        "factor": 4.0,
        "original_max_position_embeddings": 131072,
        "rope_type": "yarn",
    }
    with pytest.raises(ValueError, match="rope_scaling"):
        TextConfig.from_configs(yarn, None)

    yarn_v5 = copy.deepcopy(config_json)
    del yarn_v5["text_config"]["rope_scaling"]
    del yarn_v5["text_config"]["rope_theta"]
    yarn_v5["text_config"]["rope_parameters"] = {
        "factor": 4.0,
        "rope_theta": 10000000,
        "rope_type": "yarn",
    }
    with pytest.raises(ValueError, match="rope_scaling"):
        TextConfig.from_configs(yarn_v5, None)

    for key in ("attention_bias", "mlp_bias"):
        bias = copy.deepcopy(config_json)
        bias["text_config"][key] = True
        with pytest.raises(ValueError, match="bias"):
            TextConfig.from_configs(bias, None)

    gelu = copy.deepcopy(config_json)
    gelu["text_config"]["hidden_act"] = "gelu"
    with pytest.raises(ValueError, match="hidden_act"):
        TextConfig.from_configs(gelu, None)

    fp16 = copy.deepcopy(config_json)
    fp16["dtype"] = "float16"
    with pytest.raises(ValueError, match="bfloat16"):
        TextConfig.from_configs(fp16, None)


def test_factory_rejects_unsupported_config(config_json):
    """The factory rejects a quantized setup in both call forms of the runner."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    factory = getattr(src_package(), ARCHITECTURE)
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory.from_configs(config_json, NeuronConfig(quantization="fp8"))
    # The multimodal call form: the factory reads text_neuron_config and does
    # not use the encoder config.
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory.from_configs(
            hf_config=config_json,
            text_neuron_config=NeuronConfig(quantization="fp8"),
            encoder_neuron_config=EncoderNeuronConfig(),
        )


def test_prefill_chunking_check():
    """Without segmented prefill a prompt must prefill in one step."""
    check = src_module("factory").check_prefill_fits_one_step
    check(2048, 2048, segmented_prefill=False)
    check(4096, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(1024, 2048, segmented_prefill=False)


def test_tp_head_layout(monkeypatch, config_json):
    """TP 8 gives 5 Q heads and 1 KV head per rank; other TP sizes are checked."""
    model_mod = src_module("model")
    cfg = src_module("config").Granite4VisionTextConfig.from_configs(config_json, None)

    def attention(world_size):
        monkeypatch.setattr(model_mod, "get_tp_group", lambda: _FakeTPGroup(world_size))
        with torch.device("meta"):
            return model_mod.Granite4VisionTextAttention(cfg, layer_idx=0)

    attn = attention(TENSOR_PARALLEL_SIZE)
    assert attn.num_attention_heads_per_rank == 5
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 1
    assert tuple(attn.qkv_proj_weight.shape) == (2560, (5 + 2) * 64)
    assert tuple(attn.o_proj_weight.shape) == (5 * 64, 2560)

    attn = attention(4)
    assert (attn.num_attention_heads_per_rank, attn.num_key_value_heads_per_rank) == (
        10,
        2,
    )
    assert attn.num_kv_replicas == 1

    # 3 and 16 do not divide the 40 Q heads; 5 divides them, but not the 8 KV
    # heads.
    for world_size in (3, 16):
        with pytest.raises(ValueError, match="num_attention_heads"):
            attention(world_size)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        attention(5)
