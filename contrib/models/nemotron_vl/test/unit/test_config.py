# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config tests for the Llama-3.1-Nemotron-Nano-VL contrib model (CPU).

1. ``test_hf_config_parses_pinned_config``: ``AutoConfig`` parses the pinned
   ``config.json`` with the class of ``src/hf_config.py``, also with
   ``trust_remote_code=True``, and runs no remote code. The text config has
   the geometry of ``llm_config``, and the image-path fields are dropped.
2. ``test_model_config_maps_text_config``: ``NemotronVLConfig.from_configs``
   gives the same decoder parameters from the parsed config, the raw
   ``config.json`` dict and the ``config.json`` path.
3. ``test_rotary_embedding_matches_hf``: the llama3-scaled cos/sin tables
   match the HF ``LlamaRotaryEmbedding`` up to position 16383.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_vl/test/unit/test_config.py -v
"""

import os
import sys

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from nemotron_vl_test_utils import (
    PINNED_CONFIG,
    read_text_config,
    register_in_process,
    write_pinned_config,
)

_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "attention_bias",
    "mlp_bias",
    "tie_word_embeddings",
)


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("nemotron_vl_config")))


def test_hf_config_parses_pinned_config(pinned_config_dir):
    """The local config class parses config.json; the remote code never runs."""
    from transformers import AutoConfig

    hf_config_module = src_module("hf_config")
    register_in_process()
    llm = PINNED_CONFIG["llm_config"]
    for trust_remote_code in (False, True):
        cfg = AutoConfig.from_pretrained(
            pinned_config_dir, trust_remote_code=trust_remote_code
        )
        assert type(cfg) is hf_config_module.LlamaNemotronNanoVLConfig
        assert cfg.architectures == PINNED_CONFIG["architectures"]
        text = cfg.get_text_config()
        assert text is cfg.text_config
        assert text.model_type == "llama"
        for name in _GEOMETRY_FIELDS:
            assert getattr(text, name) == llm[name], name
        assert text.head_dim == 128
        assert text.dtype == torch.bfloat16
        assert text.rope_parameters["rope_theta"] == llm["rope_theta"]
        for key, value in llm["rope_scaling"].items():
            assert text.rope_parameters[key] == value, key
        for name in hf_config_module.IMAGE_PATH_FIELDS:
            assert not hasattr(cfg, name), name
    remote = [m for m in sys.modules if m.startswith("transformers_modules")]
    assert remote == [], f"Remote code was imported: {remote}"


def test_model_config_maps_text_config(pinned_config_dir):
    """from_configs reads the decoder parameters from every config form."""
    from transformers import AutoConfig

    config_cls = src_module("config").NemotronVLConfig
    register_in_process()
    llm = PINNED_CONFIG["llm_config"]
    neuron_config = NeuronConfig()
    configs = (
        config_cls.from_configs(
            AutoConfig.from_pretrained(pinned_config_dir), neuron_config
        ),
        config_cls.from_configs(PINNED_CONFIG, neuron_config),
        config_cls.from_configs(
            os.path.join(pinned_config_dir, "config.json"), neuron_config
        ),
    )
    for config in configs:
        for name in _GEOMETRY_FIELDS:
            assert getattr(config, name) == llm[name], name
        assert config.head_dim == 128
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is neuron_config
        assert config.rope_theta == pytest.approx(llm["rope_theta"])
        assert config.rope_type == "llama3"
        for key, value in llm["rope_scaling"].items():
            assert config.rope_scaling[key] == value, key
        assert config.quantization_config is None


def test_rotary_embedding_matches_hf(pinned_config_dir):
    """The llama3 cos/sin tables match the HF rotary embedding."""
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    config = src_module("config").NemotronVLConfig.from_configs(PINNED_CONFIG)
    rotary = src_module("model").NemotronVLRotaryEmbedding(config)

    hf_config = read_text_config(pinned_config_dir)
    hf_rotary = LlamaRotaryEmbedding(hf_config)
    positions = torch.tensor([0, 1, 7, 100, 2047, 8191, 8192, 16383])
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.zeros(1, positions.numel(), config.head_dim)
    hf_cos, hf_sin = hf_rotary(x, positions[None, :])
    torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=2e-5)
    torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=2e-5)
    # The llama3 scaling changes the low frequencies.
    plain = src_module("model").NemotronVLRotaryEmbedding(
        src_module("config").NemotronVLConfig(rope_theta=config.rope_theta)
    )
    cpu = torch.device("cpu")
    assert not torch.allclose(
        plain._compute_inv_freq(cpu), rotary._compute_inv_freq(cpu)
    )
