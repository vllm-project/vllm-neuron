# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Ministral 3 config adapter, YaRN, Llama 4 scaling, the factory and registration.

No checkpoint and no Neuron device needed:

    pip install -e contrib/models/ministral3
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ministral3/test/unit/ -v
"""

import copy
import math

import pytest
import torch

pytest.importorskip("vllm")
transformers = pytest.importorskip("transformers")

from ministral3_neuron.config import (  # noqa: E402
    llama4_scaling,
    ministral3_llama_config,
    text_config_dict,
)
from ministral3_neuron.factory import Ministral3ForCausalLM  # noqa: E402
from ministral3_neuron.model import YarnRotaryEmbedding, llama4_query_scale  # noqa: E402

# config.json of mistralai/Ministral-3-8B-Instruct-2512-BF16 (vision_config trimmed to the fields the port reads).
MINISTRAL3_8B_CONFIG = {
    "architectures": ["Mistral3ForConditionalGeneration"],
    "dtype": "bfloat16",
    "image_token_index": 10,
    "model_type": "mistral3",
    "multimodal_projector_bias": False,
    "projector_hidden_act": "gelu",
    "spatial_merge_size": 2,
    "tie_word_embeddings": False,
    "text_config": {
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 262144,
        "model_type": "ministral3",
        "num_attention_heads": 32,
        "num_hidden_layers": 34,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
            "type": "yarn",
        },
        "sliding_window": None,
        "vocab_size": 131072,
    },
    "vision_config": {
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "image_size": 1540,
        "intermediate_size": 4096,
        "model_type": "pixtral",
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "vision_feature_layer": -1,
}


def _cfg(**text_overrides) -> dict:
    d = copy.deepcopy(MINISTRAL3_8B_CONFIG)
    d["text_config"].update(text_overrides)
    return d


# ── config adapter ───────────────────────────────────────────────────────


def test_text_config_is_taken_from_text_config():
    c = ministral3_llama_config(_cfg(), None)
    assert (c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads) == (4096, 34, 32, 8)
    assert c.head_dim == 128 and c.intermediate_size == 14336 and c.vocab_size == 131072
    assert c.tie_word_embeddings is False
    assert c.torch_dtype == torch.bfloat16


def test_base_classes_get_default_rope_and_yarn_is_kept():
    c = ministral3_llama_config(_cfg(), None)
    assert c.rope_parameters == {"rope_type": "default", "rope_theta": 1e6}
    assert c.yarn_rope_parameters["rope_type"] == "yarn"
    assert c.yarn_rope_parameters["factor"] == 16.0


def test_llama4_scaling_fields():
    assert llama4_scaling(text_config_dict(_cfg())) == (0.1, 16384)
    c = ministral3_llama_config(_cfg(), None)
    assert c.llama_4_scaling_beta == 0.1 and c.llama_4_scaling_original_max == 16384
    assert c.llama_4_scaling_active  # no vLLM context: assume the long-context path


def test_transformers_config_object_parses_like_the_dict():
    hf = transformers.Mistral3Config(**{k: v for k, v in _cfg().items() if k not in ("architectures", "model_type")})
    c = ministral3_llama_config(hf, None)
    assert c.num_hidden_layers == 34 and c.yarn_rope_parameters["rope_type"] == "yarn"


def test_original_fp8_checkpoint_points_to_the_converter():
    d = _cfg()
    d["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "static"}
    with pytest.raises(NotImplementedError, match="convert_fp8_modelopt"):
        ministral3_llama_config(d, None)


def test_sliding_window_is_rejected():
    with pytest.raises(NotImplementedError, match="sliding_window"):
        ministral3_llama_config(_cfg(sliding_window=4096), None)


def test_unknown_rope_type_is_rejected():
    rp = dict(MINISTRAL3_8B_CONFIG["text_config"]["rope_parameters"], rope_type="longrope", type="longrope")
    with pytest.raises(NotImplementedError, match="rope_type"):
        ministral3_llama_config(_cfg(rope_parameters=rp), None)


# ── YaRN rotary ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("positions", [[0, 1, 2, 3], [0, 16383, 16384, 40000, 262143]])
def test_yarn_matches_hf(positions):
    from transformers.models.ministral3 import modeling_ministral3 as hm

    c = ministral3_llama_config(_cfg(), None)
    ours = YarnRotaryEmbedding(c)
    pos = torch.tensor(positions)
    cos, sin = ours(pos, torch.device("cpu"), torch.float32)
    hf_text = transformers.Mistral3Config(
        **{k: v for k, v in _cfg().items() if k not in ("architectures", "model_type")}
    ).text_config
    ref = hm.Ministral3RotaryEmbedding(config=hf_text)
    rc, rs = ref(torch.zeros(1, len(positions), 128), pos[None])
    torch.testing.assert_close(cos, rc[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, rs[0], rtol=0, atol=1e-6)


def test_yarn_half_transposed_layout():
    c = ministral3_llama_config(_cfg(), None)
    r = YarnRotaryEmbedding(c)
    pos = torch.tensor([5, 70000])
    cos, sin = r(pos, torch.device("cpu"), torch.float32)
    cos_t, sin_t = r.forward_half_transposed(pos, torch.device("cpu"), torch.float32)
    torch.testing.assert_close(cos_t.T, cos[:, :64])
    torch.testing.assert_close(sin_t.T, sin[:, :64])


def test_default_rope_without_yarn():
    rp = {"rope_type": "default", "rope_theta": 1e6}
    c = ministral3_llama_config(_cfg(rope_parameters=rp), None)
    r = YarnRotaryEmbedding(c)
    inv = r._compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv, 1.0 / (1e6 ** (torch.arange(0, 128, 2).float() / 128)))


# ── Llama 4 query scaling ────────────────────────────────────────────────


def test_llama4_query_scale_formula():
    pos = torch.tensor([0, 16383, 16384, 32767, 32768, 262143])
    s = llama4_query_scale(pos, 0.1, 16384)
    want = [1.0, 1.0, 1 + 0.1 * math.log(2), 1 + 0.1 * math.log(2), 1 + 0.1 * math.log(3), 1 + 0.1 * math.log(16)]
    torch.testing.assert_close(s, torch.tensor(want), rtol=0, atol=1e-6)


def test_llama4_query_scale_matches_hf():
    from transformers.models.ministral3 import modeling_ministral3 as hm

    pos = torch.tensor([0, 100, 16384, 50000, 200000])
    ref = hm.get_llama_4_attn_scale(pos[None], 0.1, 16384)  # HF takes [B, T]
    torch.testing.assert_close(llama4_query_scale(pos, 0.1, 16384), ref.reshape(-1).float())


# ── factory ──────────────────────────────────────────────────────────────


def test_factory_encoder_sizing_protocols():
    from vllm_neuron.model.interfaces import SupportsEncoderBudget, SupportsEncoderCacheLayout, SupportsSpatialMerge
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    assert issubclass(Ministral3ForCausalLM, (SupportsSpatialMerge, SupportsEncoderBudget, SupportsEncoderCacheLayout))
    hf = transformers.Mistral3Config(**{k: v for k, v in _cfg().items() if k not in ("architectures", "model_type")})
    enc = EncoderNeuronConfig(num_encoder_input_buckets=[1024, 4096], encoder_attention_block_size=4096)
    assert Ministral3ForCausalLM.get_vision_token_merge_factor(hf) == 4
    assert Ministral3ForCausalLM.get_max_encoder_embed_budget(hf, enc) == 1024
    assert Ministral3ForCausalLM.get_encoder_cache_block_size(hf, enc) == 1
    assert Ministral3ForCausalLM.get_encoder_cache_blocks_needed(hf, enc, 777) == 777


def test_factory_is_not_instantiated_directly():
    with pytest.raises(RuntimeError, match="from_configs"):
        Ministral3ForCausalLM(vllm_config=None)


# ── registration ─────────────────────────────────────────────────────────


def test_plugin_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm.general_plugins")}
    assert names.get("ministral3_neuron") == "ministral3_neuron.plugin:register", (
        "Run `pip install -e contrib/models/ministral3` first."
    )


def test_register_adds_both_architectures_to_the_neuron_model_list():
    from vllm_neuron.model import registry

    from ministral3_neuron.plugin import ARCHITECTURES, register

    register()
    register()  # idempotent
    models = dict(registry.get_models())
    for arch in ARCHITECTURES:
        assert models[arch] is Ministral3ForCausalLM
    assert "LlamaForCausalLM" in models  # the plugin's own models stay


def test_auto_config_format_resolves_to_hf(tmp_path):
    import json

    from ministral3_neuron.plugin import _hf_config_architectures

    (tmp_path / "config.json").write_text(json.dumps(MINISTRAL3_8B_CONFIG))
    assert _hf_config_architectures(str(tmp_path), None) == ["Mistral3ForConditionalGeneration"]
    assert _hf_config_architectures(str(tmp_path / "missing"), None) == []
