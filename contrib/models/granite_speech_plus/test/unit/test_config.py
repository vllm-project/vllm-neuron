# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory tests for the Granite Speech Plus contrib model (CPU).

1. ``test_registry_and_config``: ``GraniteSpeechPlusTextConfig.from_configs``
   maps the text config of the pinned checkpoint, and takes the BF16 dtype
   from the top-level config (the text sub-config states float32).
2. ``test_config_rejects_unsupported``: the config rejects YaRN RoPE (the
   ``rope_parameters`` of the repository's later main revision), a projection
   bias, an activation other than SiLU and a dtype other than BF16.
3. ``test_factory_rejects_unsupported_config``: the factory rejects a
   quantization other than BF16 and an ``encoder_neuron_config``.
4. ``test_prefill_chunking_check``: a prompt that can prefill in more than one
   step needs segmented prefill.
5. ``test_tp_head_layout``: the head split at TP 16 (1 Q head and 1 KV head on
   each rank, each KV head on 4 ranks), and the TP sizes that the attention
   rejects.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite_speech_plus/test/unit/test_config.py -v
"""

import copy

import pytest
import torch

from _local_src import src_module, src_package
from granite_speech_plus_test_utils import (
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

    TextConfig = src_module("config").GraniteSpeechPlusTextConfig
    hf_config = AutoConfig.from_pretrained(config_dir())
    assert hf_config.architectures == [ARCHITECTURE]
    for source in (hf_config, config_json, config_dir()):
        cfg = TextConfig.from_configs(source, None)
        assert cfg.num_hidden_layers == 40
        assert cfg.hidden_size == 2048
        assert cfg.intermediate_size == 4096
        assert cfg.num_attention_heads == 16
        assert cfg.num_key_value_heads == 4
        assert cfg.head_dim == 128
        assert cfg.vocab_size == 100353
        assert cfg.max_position_embeddings == 4096
        assert cfg.rope_theta == 10000
        assert cfg.rope_scaling is None
        assert cfg.tie_word_embeddings is True
        assert cfg.embedding_multiplier == 12
        assert cfg.attention_multiplier == 0.0078125
        assert cfg.residual_multiplier == 0.22
        assert cfg.logits_scaling == 8
        # The text sub-config states float32; the checkpoint stores bfloat16.
        assert config_json["text_config"]["dtype"] == "float32"
        assert cfg.torch_dtype == torch.bfloat16


def test_config_rejects_unsupported(config_json):
    """YaRN RoPE, a bias, another activation and another dtype are rejected."""
    TextConfig = src_module("config").GraniteSpeechPlusTextConfig

    yarn = copy.deepcopy(config_json)
    yarn["text_config"]["rope_parameters"] = {
        "factor": 4.0,
        "original_max_position_embeddings": 4096,
        "rope_theta": 10000,
        "rope_type": "yarn",
    }
    with pytest.raises(ValueError, match="rope_scaling"):
        TextConfig.from_configs(yarn, None)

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
    """The factory rejects a quantized setup and an audio encoder setup."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = getattr(src_package(), ARCHITECTURE)
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory.from_configs(config_json, NeuronConfig(quantization="fp8"))
    with pytest.raises(ValueError, match="encoder_neuron_config"):
        factory.from_configs(
            config_json, text_neuron_config=NeuronConfig(), encoder_neuron_config={}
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
    """TP 16 gives 1 Q head and 1 KV head per rank; other TP sizes are checked."""
    model_mod = src_module("model")
    cfg = src_module("config").GraniteSpeechPlusTextConfig.from_configs(
        config_json, None
    )

    def attention(world_size):
        monkeypatch.setattr(model_mod, "get_tp_group", lambda: _FakeTPGroup(world_size))
        with torch.device("meta"):
            return model_mod.GraniteSpeechPlusTextAttention(cfg, layer_idx=0)

    attn = attention(TENSOR_PARALLEL_SIZE)
    assert attn.num_attention_heads_per_rank == 1
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 4
    assert tuple(attn.qkv_proj_weight.shape) == (2048, 3 * 128)
    assert tuple(attn.o_proj_weight.shape) == (128, 2048)

    attn = attention(4)
    assert (attn.num_attention_heads_per_rank, attn.num_key_value_heads_per_rank) == (
        4,
        1,
    )
    assert attn.num_kv_replicas == 1

    for world_size in (3, 32):
        with pytest.raises(ValueError, match="num_attention_heads"):
            attention(world_size)
