# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing and the TP 64 layout of Step-3.7-Flash (CPU only).

* ``Step3p7Config.from_configs`` reads the published ``config.json`` in its
  raw form, through the remote config class of the checkpoint
  (``--trust-remote-code``) and through the transformers ``Step3p7Config``,
  and all three give the same text config, layer by layer.
* vLLM loads the published config with ``trust_remote_code``, and its text
  config has 64 attention heads, which TP 64 divides. Without it, vLLM gets
  the transformers config, whose text config has per-layer head counts, and
  vLLM cannot read ``num_attention_heads`` from it.
* The TP 64 layout (tp_sub 4, ep_degree 16) gives each rank 16 or 24 Q heads,
  2 KV heads, 18 of the 288 experts and an equal vocab shard.
* ``checkpoint_mappings`` reads only keys that the checkpoint has, and every
  checkpoint key that it does not read is a norm, the embedding, the LM head,
  an MTP tensor or a vision tensor.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step3p7/test/unit/test_config.py -v
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step3p7_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
Step3p7Config = _local_src.load("config").Step3p7Config
layers = _local_src.load("layers")
model_mod = _local_src.load("model")
attention = _local_src.load("attention")

TP = 64


def _remote_config_module():
    """Return the stand-in of the checkpoint's remote config module."""
    name = "contrib_step3p7_remote_config"
    if name not in sys.modules:
        module = types.ModuleType(name)
        exec(tiny.REMOTE_CONFIG_CODE, module.__dict__)
        sys.modules[name] = module
    return sys.modules[name]


def _forms():
    """Return the published config in the three forms that the parser reads."""
    from transformers.models.step3p7.configuration_step3p7 import (
        Step3p7Config as HFStep3p7Config,
    )

    raw = tiny.published_config()
    remote = _remote_config_module().Step3p7Config(**tiny.published_config())
    native = tiny.published_config()
    native.pop("auto_map")
    native.pop("model_type")
    hf = HFStep3p7Config(**native)
    return {"raw": raw, "remote": remote, "transformers": hf}


def test_published_config_in_every_form():
    """The three forms give the same text config, layer by layer."""
    parsed = {name: Step3p7Config.from_configs(c) for name, c in _forms().items()}
    raw = parsed["raw"]
    assert raw.num_hidden_layers == 45
    assert raw.layer_types == [
        "full_attention" if i % 4 == 0 else "sliding_attention" for i in range(45)
    ]
    assert [raw.num_heads_for_layer(i) for i in (0, 1, 43, 44)] == [64, 96, 96, 64]
    assert raw.num_key_value_heads == 8
    assert raw.head_dim == 128
    assert raw.sliding_window == 512
    assert raw.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 42
    assert (raw.n_routed_experts, raw.num_experts_per_tok) == (288, 8)
    assert raw.moe_router_scaling_factor == 3.0
    assert raw.rotary_dim("full_attention") == 64
    assert raw.rotary_dim("sliding_attention") == 128
    full = raw.rope_parameters["full_attention"]
    assert full["rope_type"] == "llama3"
    assert full["rope_theta"] == 5000000.0
    assert full["factor"] == 2.0
    assert full["original_max_position_embeddings"] == 131072
    sliding = raw.rope_parameters["sliding_attention"]
    assert sliding["rope_type"] == "default"
    assert sliding["rope_theta"] == 10000.0
    assert raw.swiglu_limits[43:] == [7.0, 7.0]
    assert raw.swiglu_limits_shared[43:] == [16.0, 16.0]
    assert sum(1 for v in raw.swiglu_limits if v) == 2
    assert raw.vocab_size == 128896
    assert str(raw.torch_dtype) == "torch.bfloat16"
    fields = (
        "num_hidden_layers",
        "num_attention_heads",
        "num_sliding_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "sliding_window",
        "layer_types",
        "mlp_layer_types",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "share_expert_dim",
        "intermediate_size",
        "moe_router_scaling_factor",
        "swiglu_limits",
        "swiglu_limits_shared",
        "vocab_size",
        "torch_dtype",
    )
    for name in ("remote", "transformers"):
        for field in fields:
            assert getattr(parsed[name], field) == getattr(raw, field), (name, field)
        for layer_type in ("full_attention", "sliding_attention"):
            for key in ("rope_type", "rope_theta", "partial_rotary_factor"):
                got = parsed[name].rope_parameters[layer_type].get(key, 1.0)
                want = raw.rope_parameters[layer_type].get(key, 1.0)
                assert got == want, (name, layer_type, key)


def _write_published(tmp_path: Path) -> str:
    with open(tmp_path / "config.json", "w") as f:
        json.dump(tiny.published_config(), f)
    (tmp_path / "configuration_step3p7.py").write_text(tiny.REMOTE_CONFIG_CODE)
    return str(tmp_path)


def test_vllm_reads_the_config_with_remote_code(tmp_path):
    """vLLM loads the remote config and reads the text config of the decoder."""
    from vllm.transformers_utils.config import get_config, get_hf_text_config

    path = _write_published(tmp_path)
    hf_config = get_config(path, trust_remote_code=True)
    text = get_hf_text_config(hf_config)
    assert text.num_attention_heads == 64
    assert text.num_attention_heads % TP == 0
    assert Step3p7Config.from_configs(hf_config).num_sliding_attention_heads == 96


def test_vllm_stops_on_the_transformers_config(tmp_path):
    """Without remote code, vLLM cannot read the head count of the text config."""
    from vllm.transformers_utils.config import get_config, get_hf_text_config

    path = _write_published(tmp_path)
    with pytest.raises(RuntimeError, match="per-layer attribute"):
        get_hf_text_config(get_config(path, trust_remote_code=False))


def test_tp64_layout():
    """TP 64: tp_sub 4 x ep_degree 16, and the per-rank shapes of each block."""
    cfg = Step3p7Config.from_configs(tiny.published_config())
    for rank in (0, 5, 63):
        layout = layers.make_layout(cfg, TP, rank)
        assert (layout.tp_sub, layout.ep_degree) == (4, 16)
        assert layout.sub_rank == rank % 4 and layout.ep_rank == rank // 4
    assert cfg.num_attention_heads // 4 == 16
    assert cfg.num_sliding_attention_heads // 4 == 24
    assert cfg.num_key_value_heads // 4 == 2
    assert cfg.n_routed_experts // 16 == 18
    assert cfg.moe_intermediate_size // 4 == 320
    assert cfg.vocab_size % TP == 0
    # NF.o_proj takes at most 17 heads: 16 heads in one group, 24 in two.
    assert attention._head_group_size(16) == 16
    assert attention._head_group_size(24) == 12
    with pytest.raises(ValueError, match="power of two"):
        layers.make_layout(cfg, 48, 0)


def _published_keys(cfg: Step3p7Config) -> set[str]:
    """Return the decoder, MTP and vision key names of the published layout."""
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(cfg.num_hidden_layers + 3):
        p = f"model.layers.{i}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            keys.add(f"{p}.{name}.weight")
        for proj in ("q", "k", "v", "o", "g"):
            keys.add(f"{p}.self_attn.{proj}_proj.weight")
        keys.update({f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight"})
        if i < 3:
            keys.update(
                f"{p}.mlp.{proj}_proj.weight" for proj in ("gate", "up", "down")
            )
        else:
            keys.update(
                {
                    f"{p}.moe.gate.weight",
                    f"{p}.moe.router_bias",
                    f"{p}.moe.gate_proj.weight",
                    f"{p}.moe.up_proj.weight",
                    f"{p}.moe.down_proj.weight",
                }
            )
            keys.update(
                f"{p}.share_expert.{proj}_proj.weight"
                for proj in ("gate", "up", "down")
            )
        if i >= cfg.num_hidden_layers:
            keys.update(
                {
                    f"{p}.eh_proj.weight",
                    f"{p}.enorm.weight",
                    f"{p}.hnorm.weight",
                    f"{p}.transformer.shared_head.norm.weight",
                    f"{p}.transformer.shared_head.output.weight",
                }
            )
    keys.update({"vision_model.conv1.weight", "vit_large_projector.weight"})
    return keys


def test_checkpoint_mappings_cover_the_decoder():
    """Every mapped key exists, and every key left out is not a decoder weight."""
    cfg = Step3p7Config.from_configs(tiny.published_config())
    mappings = model_mod.checkpoint_mappings(cfg)
    published = _published_keys(cfg)
    read = set()
    for value in mappings.values():
        read.update([value] if isinstance(value, str) else value)
    assert read <= published
    identity = {
        k
        for k in published
        if k.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight"))
        or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
    }
    unread = published - read - identity
    for key in unread:
        assert (
            key.startswith(("vision_model.", "vit_large_projector."))
            or int(key.split(".")[2]) >= cfg.num_hidden_layers
        ), key
