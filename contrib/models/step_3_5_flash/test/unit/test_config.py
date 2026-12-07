# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config tests of Step-3.5-Flash (CPU only).

The published ``config.json`` of the pinned revision (rebuilt in
``test/helpers/tiny.py``) parses to the same ``Step3p5Config`` in each of its
three forms: the raw dict, the vLLM ``Step3p5Config`` that the engine passes
to the model, and the transformers ``Step3p7TextConfig``. The parsed values
match the transformers modules layer by layer, and the TP 64 / ep_degree 16
layout of the integration test divides every sharded dimension.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step_3_5_flash/test/unit/test_config.py -v
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step_3_5_flash_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
Step3p5Config = _local_src.load("config").Step3p5Config
ParallelLayout = _local_src.load("layers").ParallelLayout

NUM_LAYERS = 45
# The layout of the integration test: TP 64, ep_degree 16.
LAYOUT = ParallelLayout(world=64, ep_degree=16)

FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_sliding_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "max_position_embeddings",
    "rms_norm_eps",
    "sliding_window",
    "tie_word_embeddings",
    "torch_dtype",
    "layer_types",
    "rope_thetas",
    "partial_rotary_factors",
    "swiglu_limits",
    "swiglu_limits_shared",
    "moe_layers",
    "yarn_only_types",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "share_expert_dim",
    "moe_router_scaling_factor",
)
SCALING_KEYS = (
    "rope_type",
    "factor",
    "original_max_position_embeddings",
    "low_freq_factor",
    "high_freq_factor",
)


def _hf_config(raw: dict):
    from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig

    return Step3p7TextConfig(**raw)


def _vllm_config(raw: dict):
    from vllm.transformers_utils.configs import Step3p5Config as VllmStep3p5Config

    return VllmStep3p5Config(**raw)


def _assert_same(a, b) -> None:
    for name in FIELDS:
        assert getattr(a, name) == getattr(b, name), name
    for key in SCALING_KEYS:
        assert a.rope_scaling[key] == b.rope_scaling[key], key


def test_published_config_values():
    """The published config parses to the documented architecture."""
    cfg = Step3p5Config.from_configs(tiny.published_config())
    assert cfg.num_hidden_layers == NUM_LAYERS
    assert len(cfg.layer_types) == NUM_LAYERS
    full = [i for i in range(NUM_LAYERS) if not cfg.is_sliding(i)]
    assert full == list(range(0, NUM_LAYERS, 4))
    assert [cfg.num_heads(i) for i in (0, 1)] == [64, 96]
    assert cfg.num_key_value_heads == 8 and cfg.head_dim == 128
    assert [cfg.rotary_dim(i) for i in (0, 1)] == [64, 128]
    assert [cfg.rope_thetas[i] for i in (0, 1)] == [5e6, 1e4]
    assert cfg.rope_scaling_for(0)["rope_type"] == "llama3"
    assert cfg.rope_scaling_for(1) is None
    assert cfg.moe_layers == list(range(3, NUM_LAYERS))
    assert cfg.num_experts == 288 and cfg.num_experts_per_tok == 8
    assert cfg.moe_router_scaling_factor == 3.0
    assert cfg.sliding_window == 512
    assert cfg.torch_dtype == torch.bfloat16
    # The MTP entries (index 45 and up) are cut from the per-layer lists.
    assert [i for i, x in enumerate(cfg.swiglu_limits) if x] == [43, 44]
    assert [i for i, x in enumerate(cfg.swiglu_limits_shared) if x] == [44]


@pytest.mark.parametrize("make", [tiny.published_config, tiny.tiny_config])
def test_three_config_forms_agree(make):
    """The raw dict, the vLLM config and the transformers config agree."""
    want = Step3p5Config.from_configs(make())
    _assert_same(Step3p5Config.from_configs(_vllm_config(make())), want)
    _assert_same(Step3p5Config.from_configs(_hf_config(make())), want)


def test_config_matches_transformers_modules():
    """Head counts, windows, scales and clamps match Step3p7 layer by layer."""
    from transformers.models.step3p7.modeling_step3p7 import Step3p7Attention

    raw = tiny.published_config()
    cfg = Step3p5Config.from_configs(raw)
    hf = _hf_config(raw)
    assert cfg.moe_layers == [
        i for i, t in enumerate(hf.mlp_layer_types) if t == "sparse"
    ]
    for i in range(NUM_LAYERS):
        with torch.device("meta"):
            attn = Step3p7Attention(hf.per_layer_config[i], i)
        assert cfg.num_heads(i) == attn.num_heads, f"layer {i}"
        window = cfg.sliding_window if cfg.is_sliding(i) else None
        assert attn.sliding_window == window, f"layer {i}"
        assert attn.scaling == cfg.head_dim**-0.5, f"layer {i}"
        assert cfg.swiglu_limits[i] == float(hf.swiglu_limits[i] or 0.0)
        assert cfg.swiglu_limits_shared[i] == float(hf.swiglu_limits_shared[i] or 0.0)
        rope = hf.rope_parameters[hf.layer_types[i]]
        assert cfg.rope_thetas[i] == float(rope["rope_theta"])
        assert cfg.partial_rotary_factors[i] == float(
            rope.get("partial_rotary_factor", 1.0)
        )
    assert cfg.num_experts == hf.n_routed_experts
    assert cfg.num_experts_per_tok == hf.num_experts_per_tok
    assert cfg.moe_router_scaling_factor == hf.moe_router_scaling_factor


def test_tp64_ep16_layout_divides_every_dimension():
    """TP 64 with ep_degree 16 gives tp_sub 4, 2 KV heads and 18 experts per row."""
    cfg = Step3p5Config.from_configs(tiny.published_config())
    assert LAYOUT.tp_sub == 4
    # The vLLM head check needs num_attention_heads % TP == 0.
    assert cfg.num_attention_heads % LAYOUT.world == 0
    for i in range(NUM_LAYERS):
        assert cfg.num_heads(i) % LAYOUT.tp_sub == 0
    assert cfg.num_key_value_heads // LAYOUT.tp_sub == 2
    assert cfg.num_experts % LAYOUT.ep_degree == 0
    assert cfg.num_experts // LAYOUT.ep_degree == 18
    assert cfg.moe_intermediate_size % LAYOUT.tp_sub == 0
    assert cfg.share_expert_dim % LAYOUT.tp_sub == 0
    assert cfg.intermediate_size % LAYOUT.tp_sub == 0
    assert cfg.vocab_size % LAYOUT.world == 0
    # ep_degree is a power of 2, so the 1 / ep_degree weight scale is exact.
    assert LAYOUT.ep_degree & (LAYOUT.ep_degree - 1) == 0
