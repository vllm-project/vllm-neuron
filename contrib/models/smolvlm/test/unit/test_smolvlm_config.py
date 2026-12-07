# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""SmolVLM registration, config, RoPE and weight-mapping tests (CPU, no download).

The tests read the pinned ``config.json`` of
``HuggingFaceTB/SmolVLM2-2.2B-Instruct`` from
``smolvlm_test_utils.REAL_CONFIG``, so they need no checkpoint:

1. ``test_registration_contract``: the plugin entry point, the class it
   registers, and the vLLM model protocol of the factory.
   ``test_checkpoint_is_pinned_revision``: the integration test and both
   READMEs pin the same revision.
2. ``test_config_parse``: the config parse from the transformers 5 config
   (``rope_parameters``), from a raw ``config.json`` file and from a plain
   dict.
3. ``test_factory_guards`` and ``test_factory_checks_vllm_config``: the
   factory rejects a configuration that the implementation does not support:
   a quantization, a non-default RoPE, bias, another
   activation, a served dtype other than BF16, and a prompt that would
   prefill in more than one step without segmented prefill.
4. ``test_rotary_matches_hf``: the cos/sin tables against the HF Llama RoPE.
5. ``test_weight_mapping_coverage``: each model parameter maps to checkpoint
   keys, and the map uses each text-decoder key of the HF model exactly one
   time; the vision encoder and connector keys are not read.
6. ``test_per_rank_shapes`` and ``test_weight_loader_transforms``: the head
   split at TP 16, and the shard that each loader gives on each TP 16 rank.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/smolvlm/test/unit/ -v
"""

import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from smolvlm_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_ENV,
    HF_REVISION,
    MODEL_ID,
    REAL_CONFIG,
    TINY_CONFIG,
    hf_config_from_dict,
    make_tiny_checkpoint,
    src_config,
)

FOLDER = Path(__file__).resolve().parents[2]
NUM_LAYERS = REAL_CONFIG["text_config"]["num_hidden_layers"]
VISION_PREFIXES = ("model.vision_model.", "model.connector.")


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


class _MockSlice:
    """Checkpoint slice stand-in that wraps a real tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


def _patch_tp_group(monkeypatch, world_size: int, rank: int) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the factory in ``src/`` under the checkpoint arch."""
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    assert REAL_CONFIG["architectures"] == [ARCHITECTURE]

    # pyproject.toml installs src/ as ``smolvlm_neuron`` and points the
    # vllm.general_plugins entry point at ``smolvlm_neuron.plugin:register``.
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    assert project["tool"]["setuptools"]["package-dir"] == {"smolvlm_neuron": "src"}
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"smolvlm_neuron": "smolvlm_neuron.plugin:register"}

    # register() hands vLLM the factory by its installed module path.
    calls = []
    import vllm

    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, target: calls.append((arch, target)),
    )
    src_module("plugin").register()
    assert calls == [
        (ARCHITECTURE, "smolvlm_neuron.factory:SmolVLMForConditionalGeneration")
    ]

    # That path names the class that src/ exports. The class satisfies the
    # vLLM model protocol for a text generation model and declares no
    # multimodal support, so vLLM serves the checkpoint as a text model.
    factory_cls = src_module("factory").SmolVLMForConditionalGeneration
    assert getattr(src_package(), ARCHITECTURE) is factory_cls
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert not supports_multimodal(factory_cls)


def test_checkpoint_is_pinned_revision():
    """The integration test and the READMEs pin the same 40-hex revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    test_src = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'HF_REVISION = "{HF_REVISION}"' in test_src
    assert f'MODEL_ID = "{MODEL_ID}"' in test_src
    assert f'CHECKPOINT_ENV = "{CHECKPOINT_ENV}"' in test_src
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        assert HF_REVISION in readme.read_text(), readme


# =============================================================================
# 2. Config
# =============================================================================


def _check_smolvlm2_fields(cfg) -> None:
    t = cfg.text_config
    assert (t.hidden_size, t.intermediate_size, t.num_hidden_layers) == (
        2048,
        8192,
        NUM_LAYERS,
    )
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (32, 32, 64)
    assert (t.vocab_size, t.max_position_embeddings) == (49280, 8192)
    assert t.rope_theta == 130000.0
    assert t.rope_scaling is None
    assert t.rms_norm_eps == 1e-5
    assert t.hidden_act == "silu"
    assert (t.attention_bias, t.mlp_bias) == (False, False)
    # The checkpoint is FP32; the model computes in BF16.
    assert t.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False


def test_config_parse(tmp_path):
    """Parse the config from transformers 5, from config.json and from a dict."""
    hf_config = hf_config_from_dict(REAL_CONFIG)
    # transformers 5 moves the RoPE theta of the text config into
    # rope_parameters and fills in the Llama head defaults.
    assert hf_config.text_config.rope_parameters["rope_theta"] == 130000
    assert hf_config.text_config.num_key_value_heads == 32
    _check_smolvlm2_fields(src_config(hf_config))

    SmolVLMConfig = src_module("config").SmolVLMConfig
    path = tmp_path / "config.json"
    path.write_text(json.dumps(REAL_CONFIG))
    _check_smolvlm2_fields(SmolVLMConfig.from_configs(str(path)))
    _check_smolvlm2_fields(SmolVLMConfig.from_configs(str(tmp_path)))
    _check_smolvlm2_fields(SmolVLMConfig.from_configs(dict(REAL_CONFIG)))


def _with_text(**overrides) -> dict:
    return {**REAL_CONFIG, "text_config": {**REAL_CONFIG["text_config"], **overrides}}


def test_factory_guards():
    """The factory rejects what the implementation does not do."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = src_module("factory").SmolVLMForConditionalGeneration

    Factory._validate_config(hf_config_from_dict(REAL_CONFIG), None)
    Factory._validate_config(
        hf_config_from_dict(REAL_CONFIG), NeuronConfig(quantization="bf16")
    )
    with pytest.raises(ValueError, match="not supported for SmolVLM"):
        Factory._validate_config(
            hf_config_from_dict(REAL_CONFIG), NeuronConfig(quantization="fp8")
        )

    for overrides, match in (
        ({"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, "rope_type"),
        ({"attention_bias": True}, "bias"),
        ({"mlp_bias": True}, "bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
    ):
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(dict(_with_text(**overrides)), None)


@pytest.mark.parametrize(
    "budget, max_model_len, neuron_config, cache_dtype, dtype, error",
    [
        # Every prompt prefills in one step (the tested configuration).
        (2048, 2048, {}, "auto", torch.bfloat16, None),
        # The plugin turns segmented prefill on for a supported segment size.
        (2048, 8192, {}, "auto", torch.bfloat16, None),
        (3000, 8192, {"kv_segment_size_buckets": [2048]}, "auto", torch.bfloat16, None),
        # Not a segment size: segmented prefill stays off.
        (3000, 8192, {}, "auto", torch.bfloat16, "segmented prefill is off"),
        # An FP8 KV cache without the packed layout keeps segmented prefill off.
        (2048, 8192, {}, "fp8_e4m3", torch.bfloat16, "segmented prefill is off"),
        # Only the BF16 served dtype is implemented.
        (2048, 2048, {}, "auto", torch.float32, "bfloat16"),
        (2048, 2048, {}, "auto", torch.float16, "bfloat16"),
    ],
)
def test_factory_checks_vllm_config(
    monkeypatch, budget, max_model_len, neuron_config, cache_dtype, dtype, error
):
    """The served dtype must be BF16, and a chunked prefill needs segments.

    Without segmented prefill the prefill attention reads only the tokens of
    its own step, so the factory rejects a token budget below the model
    length in that case.
    """
    import vllm.config

    Factory = src_module("factory").SmolVLMForConditionalGeneration
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len, dtype=dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        additional_config={"neuron_config": neuron_config},
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    hf_config = hf_config_from_dict(REAL_CONFIG)
    if error is None:
        Factory._validate_config(hf_config, None)
    else:
        with pytest.raises(ValueError, match=error):
            Factory._validate_config(hf_config, None)


# =============================================================================
# 3. RoPE
# =============================================================================

_POSITIONS = torch.cat([torch.arange(0, 2048), torch.tensor([4095, 8191])])


def test_rotary_matches_hf():
    """The default RoPE tables (theta 130000) match the HF Llama RoPE in FP32."""
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    model = src_module("model")
    hf_config = hf_config_from_dict(REAL_CONFIG)
    cfg = src_config(hf_config)

    hf_rope = LlamaRotaryEmbedding(config=hf_config.text_config)
    x = torch.zeros(1, _POSITIONS.numel(), 8, dtype=torch.float32)
    with torch.no_grad():
        hf_cos, hf_sin = hf_rope(x, _POSITIONS[None])

    rope = model.SmolVLMTextRotaryEmbedding(cfg.text_config)
    cos, sin = rope(_POSITIONS, device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(cos, hf_cos[0].float(), rtol=0, atol=2e-5)
    torch.testing.assert_close(sin, hf_sin[0].float(), rtol=0, atol=2e-5)


# =============================================================================
# 4. Weight mapping and loaders
# =============================================================================


def _mapped_sources(mappings: dict) -> list[str]:
    used = []
    for value in mappings.values():
        used += value if isinstance(value, list) else [value]
    return used


def test_weight_mapping_coverage(monkeypatch, tmp_path):
    """Each parameter maps to checkpoint keys. Each text key is used one time."""
    from safetensors import safe_open
    from transformers import SmolVLMForConditionalGeneration as HFSmolVLM

    model = src_module("model")
    hf_config = hf_config_from_dict(REAL_CONFIG)
    with torch.device("meta"):
        hf_keys = set(HFSmolVLM(hf_config).state_dict())
    text_keys = {k for k in hf_keys if not k.startswith(VISION_PREFIXES)}
    # The embedding, the final norm, the LM head and 9 tensors per layer.
    assert len(text_keys) == 3 + 9 * NUM_LAYERS

    mappings = model.SmolVLMTextForCausalLM.build_weight_mappings(
        NUM_LAYERS, tie_word_embeddings=False
    )
    used = _mapped_sources(mappings)
    assert len(used) == len(set(used)), "A checkpoint key is mapped twice."
    assert set(used) == text_keys, (
        f"not mapped: {sorted(text_keys - set(used))[:5]}, "
        f"not in the HF model: {sorted(set(used) - text_keys)[:5]}"
    )

    # The mapping keys are the parameter names of the model at TP 16. The
    # RoPE table is computed on the fly, so it needs no mapping.
    _patch_tp_group(monkeypatch, 16, 0)
    with torch.device("meta"):
        full = model.SmolVLMTextForCausalLM(src_config(hf_config))
    assert {n for n, _ in full.named_parameters()} == set(mappings)

    # A tied checkpoint reads the LM head from the embedding.
    tied = model.SmolVLMTextForCausalLM.build_weight_mappings(1, True)
    assert tied["lm_head.weight"] == "model.text_model.embed_tokens.weight"

    # A checkpoint that save_pretrained writes has exactly the mapped keys,
    # plus the vision encoder and connector keys, which the load skips.
    ckpt = make_tiny_checkpoint(str(tmp_path))
    with safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as f:
        saved = set(f.keys())
    tiny_map = model.SmolVLMTextForCausalLM.build_weight_mappings(
        TINY_CONFIG["text_config"]["num_hidden_layers"], tie_word_embeddings=False
    )
    assert set(_mapped_sources(tiny_map)) == {
        k for k in saved if not k.startswith(VISION_PREFIXES)
    }
    assert any(k.startswith(VISION_PREFIXES) for k in saved)


def test_per_rank_shapes(monkeypatch):
    """The head split, the weight shapes and the KV spec at TP 16."""
    model = src_module("model")
    cfg = src_config(hf_config_from_dict(REAL_CONFIG))
    _patch_tp_group(monkeypatch, 16, 0)
    with torch.device("meta"):
        full = model.SmolVLMTextForCausalLM(cfg)

    # 32 Q heads and 32 KV heads: TP 16 gives each rank 2 of each.
    attn = full.language_model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 2
    assert attn.num_key_value_heads_per_rank == 2
    assert attn.num_kv_replicas == 1
    assert tuple(attn.qkv_proj_weight.shape) == (2048, (2 + 2 * 2) * 64)
    assert tuple(attn.o_proj_weight.shape) == (2 * 64, 2048)
    mlp = full.language_model.layers[0].mlp
    assert tuple(mlp.gate_proj_weight.shape) == (2048, 8192 // 16)
    assert tuple(mlp.down_proj_weight.shape) == (8192 // 16, 2048)

    spec = full.get_kv_spec()
    assert len(spec.layers) == NUM_LAYERS
    for i, layer in enumerate(spec.layers):
        assert layer.name == f"layers.{i}.self_attn"
        assert (layer.num_kv_heads, layer.head_size) == (2, 64)
        assert layer.sliding_window_size is None

    # A TP that does not divide the 32 heads is rejected.
    _patch_tp_group(monkeypatch, 3, 0)
    with pytest.raises(ValueError, match="num_attention_heads"):
        with torch.device("meta"):
            model.SmolVLMTextAttention(cfg.text_config, layer_idx=0)


def test_weight_loader_transforms(monkeypatch):
    """Check the attached loaders on each TP 16 rank.

    The HF layout is [out_features, in_features]. The implementation stores
    the projections transposed, [in_features, out_features].
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model = src_module("model")
    cfg = src_config(hf_config_from_dict(REAL_CONFIG)).text_config
    # A reduced hidden size keeps the random tensors small. The head layout
    # stays the SmolVLM2 one (32 Q heads, 32 KV heads, head_dim 64).
    cfg.hidden_size = 128
    cfg.intermediate_size = 512
    hidden, inter, head_dim = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    q_full = cfg.num_attention_heads * head_dim
    kv_full = cfg.num_key_value_heads * head_dim

    torch.manual_seed(0)
    w_q, w_k, w_v = (torch.randn(n, hidden) for n in (q_full, kv_full, kv_full))
    w_o = torch.randn(hidden, q_full)
    w_gate, w_up = torch.randn(inter, hidden), torch.randn(inter, hidden)
    w_down = torch.randn(hidden, inter)

    def load(param, tensors, rank):
        return get_weight_loader(param).load([_MockSlice(t) for t in tensors], rank)

    world_size = 16
    q_shard, kv_shard, i_shard = (
        q_full // world_size,
        kv_full // world_size,
        inter // world_size,
    )
    for rank in range(world_size):
        _patch_tp_group(monkeypatch, world_size, rank)
        with torch.device("meta"):
            attn = model.SmolVLMTextAttention(cfg, layer_idx=0)
            mlp = model.SmolVLMTextMLP(cfg)
        q_rows = slice(rank * q_shard, (rank + 1) * q_shard)
        kv_rows = slice(rank * kv_shard, (rank + 1) * kv_shard)
        i_rows = slice(rank * i_shard, (rank + 1) * i_shard)
        expected_qkv = torch.cat((w_q[q_rows], w_k[kv_rows], w_v[kv_rows]), dim=0).T
        cases = {
            "qkv": (load(attn.qkv_proj_weight, [w_q, w_k, w_v], rank), expected_qkv),
            "o": (load(attn.o_proj_weight, [w_o], rank), w_o[:, q_rows].T),
            "gate": (load(mlp.gate_proj_weight, [w_gate], rank), w_gate[i_rows].T),
            "up": (load(mlp.up_proj_weight, [w_up], rank), w_up[i_rows].T),
            "down": (load(mlp.down_proj_weight, [w_down], rank), w_down[:, i_rows].T),
        }
        for name, (actual, want) in cases.items():
            assert tuple(actual.shape) == tuple(want.shape), (name, rank)
            assert torch.equal(actual, want), (name, rank)

    # The LM head: each rank reads its vocabulary rows of lm_head.weight,
    # transposed (49280 divides by 16, so there is no padding).
    lm_head = torch.randn(cfg.vocab_size, 8)
    vocab_shard = cfg.vocab_size // world_size
    full_cfg = src_config(hf_config_from_dict(REAL_CONFIG))
    _patch_tp_group(monkeypatch, world_size, 0)
    with torch.device("meta"):
        full = model.SmolVLMTextForCausalLM(full_cfg)
    for rank in (0, world_size - 1):
        got = load(full.lm_head.weight, [lm_head], rank)
        want = lm_head[rank * vocab_shard : (rank + 1) * vocab_shard].T
        assert torch.equal(got, want), rank
