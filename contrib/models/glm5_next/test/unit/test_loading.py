# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GLM-5.3-Flash (text model) registration, configuration, geometry and loader tests (CPU).

1. ``test_registration_contract`` and ``test_registry_resolves_the_factory``:
   the plugin entry point registers the architecture string of the
   checkpoint, the factory satisfies vLLM's model protocol for a hybrid text
   generation model, and a registration replaces vLLM's own class for the
   architecture.
2. ``test_config_parse``: the config of the pinned ``config.json``, read
   through ``AutoConfig``, as the text config, as raw JSON and as a dict.
3. The factory tests: the config and the factory refuse the options that this
   implementation does not have, and the engine settings that the model code
   does not cover.
4. ``test_state_geometry``: the recurrent state of a KDA layer at TP 64, and
   the state geometry that the factory gives the platform equals the one
   that the model declares.
5. ``test_tp64_layout`` and ``test_tp_shapes``: the expert layout at TP 64
   covers each expert and each intermediate row once, and the model builds
   on the meta device at TP 1 to 64 with the shard shape of each layer type
   and the cache declaration. Other TP sizes stop with a clear error.
6. ``test_checkpoint_mapping_coverage``: the mappings of the ranks of TP 4
   use each text-model tensor of the tiny FP8 checkpoint and the scale of each
   FP8 weight, and no indexer, vision-tower or MTP tensor.
7. ``test_weight_shards_reconstruct_checkpoint``: the loaders of each rank of
   TP 4 give the rows of an independent dequantization of the checkpoint.

``test_model_cpu.py`` loads the tiny checkpoint through ``load_weights`` and
checks the logits against HF, and ``test_tiny_e2e.py`` serves it through vLLM.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm5_next/test/unit/test_loading.py -v
"""

import copy
import json
import math
import os
import re
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from glm5_next_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    PINNED_TEXT_CONFIG,
    SCALE_SUFFIX,
    TEXT_PREFIX,
    TINY_TEXT_OVERRIDES,
    dequantize_fp8_block,
    make_tiny_checkpoint,
    pinned_config,
    write_config,
)

NUM_LAYERS = PINNED_TEXT_CONFIG["num_hidden_layers"]
MLA_LAYERS = [i for i in range(NUM_LAYERS) if i % 4 == 3]
# Checkpoint tensors that the text model does not read.
UNUSED_KEY = re.compile(
    r"^(model\.visual\.|model\.language_model\.layers\.\d+\.self_attn\.indexer\."
    r"|model\.language_model\.layers\.4\.)"
)


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code and its LM head the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The LM head
    (``vllm_neuron.nn.ColumnParallelLinear``) and the embedding read the size
    and rank of their process group through ``torch.distributed``; the fake
    below answers for these two modules only.
    """
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    group = _FakeTPGroup(world_size, rank)
    monkeypatch.setattr(src_module("model"), "get_tp_group", lambda: group)
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
    )
    monkeypatch.setattr(cpl, "dist", fake_dist)
    monkeypatch.setattr(embedding, "dist", fake_dist)


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_config(str(tmp_path_factory.mktemp("glm5_next_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_glm5_next")))


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _text_config(source):
    return src_module("config").Glm5NextConfig.from_configs(source, NeuronConfig())


def _factory():
    return src_package().Glm5NextForConditionalGeneration


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the factory with the lazy string form."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = _factory()
    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    src_module("plugin").register()
    src_module("plugin").register()
    expected = (
        ARCHITECTURE,
        "glm5_next_neuron.factory:Glm5NextForConditionalGeneration",
    )
    assert calls == [expected] * 2
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'glm5_next_neuron = "glm5_next_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"glm5_next_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered. The hybrid
    # flags make vLLM give the model a recurrent cache.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert factory_cls.is_hybrid is True
    assert factory_cls.has_inner_state is True


def test_registry_resolves_the_factory(monkeypatch):
    """A registration replaces vLLM's own class for the architecture."""
    from vllm import ModelRegistry

    factory_cls = _factory()
    # vLLM ships a multimodal class for this architecture string.
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory_cls
    info = ModelRegistry._try_inspect_model_cls(ARCHITECTURE)
    assert info.is_text_generation_model
    assert info.is_hybrid
    assert info.has_inner_state
    assert not info.supports_multimodal


# =============================================================================
# 2. Config
# =============================================================================


def test_pinned_config_file(pinned_config_dir):
    """The helper writes the pinned config.json."""
    with open(os.path.join(pinned_config_dir, "config.json")) as f:
        assert json.load(f) == PINNED_CONFIG


def test_config_parse(pinned_config_dir):
    """The text config of the pinned config.json has the real geometry."""
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextTextConfig,
    )

    hf_config = _hf_config(pinned_config_dir)
    assert isinstance(hf_config, Glm5NextConfig)
    assert isinstance(hf_config.get_text_config(), Glm5NextTextConfig)
    assert hf_config.architectures == [ARCHITECTURE]

    from_hf = _text_config(hf_config)
    from_text = _text_config(hf_config.get_text_config())
    from_json = _text_config(os.path.join(pinned_config_dir, "config.json"))
    from_dict = _text_config(copy.deepcopy(PINNED_CONFIG))
    linear = PINNED_TEXT_CONFIG["linear_attn_config"]
    for config in (from_hf, from_text, from_json, from_dict):
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "moe_intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "index_topk",
            "n_routed_experts",
            "num_experts_per_tok",
            "n_shared_experts",
            "n_group",
            "topk_group",
            "routed_scaling_factor",
            "norm_topk_prob",
            "swiglu_limit",
            "hc_mult",
            "hc_sinkhorn_iters",
            "hc_eps",
            "rms_norm_eps",
            "max_position_embeddings",
        ):
            assert getattr(config, field) == PINNED_TEXT_CONFIG[field], field
        assert config.linear_num_heads == linear["num_heads"]
        assert config.linear_head_dim == linear["head_dim"]
        assert config.linear_conv_kernel_dim == linear["short_conv_kernel_size"]
        assert config.linear_lower_bound == linear["gate_lower_bound"]
        assert config.layer_types == PINNED_TEXT_CONFIG["layer_types"]
        assert [i for i in range(NUM_LAYERS) if not config.is_linear_layer(i)] == (
            MLA_LAYERS
        )
        assert [i for i in range(NUM_LAYERS) if not config.is_moe_layer(i)] == [
            0,
            1,
            2,
        ]
        assert config.torch_dtype == torch.bfloat16
        assert config.tie_word_embeddings is False
        assert config.neuron_config is not None


def test_config_refuses_unknown_layer_types():
    with pytest.raises(ValueError, match="unknown layer types"):
        _text_config(pinned_config(layer_types=["sliding_attention"] * NUM_LAYERS))
    with pytest.raises(ValueError, match="layer types"):
        _text_config(pinned_config(layer_types=["linear_attention"]))


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "text_overrides, message",
    [
        ({"model_type": "glm_moe_dsa"}, "glm5_next_text"),
        ({"qk_rope_head_dim": 64}, "NoPE"),
        ({"num_key_value_heads": 8}, "num_key_value_heads"),
        ({"scoring_func": "softmax"}, "scoring_func"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"dtype": "float16"}, "float16"),
    ],
)
def test_factory_refuses_unsupported_config(text_overrides, message):
    with pytest.raises(ValueError, match=message):
        _factory()._validate_config(pinned_config(**text_overrides), NeuronConfig())


def test_factory_quantization_checks(pinned_config_dir):
    factory_cls = _factory()
    hf_config = _hf_config(pinned_config_dir)
    factory_cls._validate_config(hf_config, NeuronConfig())
    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    no_quant = pinned_config()
    del no_quant["quantization_config"]
    factory_cls._validate_config(no_quant, NeuronConfig())

    with pytest.raises(ValueError, match="quantization='fp8'"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))
    other = pinned_config()
    other["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [1, 32]}
    with pytest.raises(ValueError, match="128 x 128"):
        factory_cls._validate_config(other, NeuronConfig())
    other["quantization_config"] = {"quant_method": "compressed-tensors"}
    with pytest.raises(ValueError, match="compressed-tensors"):
        factory_cls._validate_config(other, NeuronConfig())

    with pytest.raises(ValueError, match="vision encoder"):
        factory_cls.from_configs(hf_config, encoder_neuron_config=NeuronConfig())


def _engine_config(**overrides):
    """The parts of a vLLM engine config that the factory reads."""
    values = {
        "speculative_config": None,
        "enable_expert_parallel": False,
        "tensor_parallel_size": DEVICE_TP,
        "dtype": torch.bfloat16,
        "mamba_cache_mode": "none",
        "cache_dtype": "auto",
        "mamba_cache_dtype": "auto",
        "mamba_ssm_cache_dtype": "auto",
        "max_num_batched_tokens": 2048,
        "max_model_len": 2048,
    }
    values.update(overrides)
    return SimpleNamespace(
        speculative_config=values["speculative_config"],
        parallel_config=SimpleNamespace(
            enable_expert_parallel=values["enable_expert_parallel"],
            tensor_parallel_size=values["tensor_parallel_size"],
        ),
        model_config=SimpleNamespace(
            dtype=values["dtype"], max_model_len=values["max_model_len"]
        ),
        cache_config=SimpleNamespace(
            mamba_cache_mode=values["mamba_cache_mode"],
            cache_dtype=values["cache_dtype"],
            mamba_cache_dtype=values["mamba_cache_dtype"],
            mamba_ssm_cache_dtype=values["mamba_ssm_cache_dtype"],
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=values["max_num_batched_tokens"]
        ),
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({}, None),
        ({"max_model_len": 1024, "max_num_batched_tokens": 1024}, None),
        ({"mamba_ssm_cache_dtype": "float32"}, None),
        ({"speculative_config": object()}, "Speculative"),
        ({"enable_expert_parallel": True}, "Expert parallelism"),
        ({"tensor_parallel_size": 128}, "tensor-parallel size"),
        ({"dtype": torch.float16}, "bfloat16"),
        ({"mamba_cache_mode": "align"}, "Prefix caching"),
        ({"cache_dtype": "fp8"}, "KV cache dtype"),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "mamba_ssm_cache_dtype"),
        ({"mamba_cache_dtype": "float32"}, "mamba_cache_dtype"),
        ({"max_model_len": 4096, "max_num_batched_tokens": 4096}, "index_topk"),
        ({"max_num_batched_tokens": 512}, "one step"),
    ],
)
def test_factory_refuses_engine_config(pinned_config_dir, overrides, message):
    factory_cls = _factory()
    hf_config = _hf_config(pinned_config_dir)
    engine = _engine_config(**overrides)
    if message is None:
        factory_cls._validate_engine_config(hf_config, NeuronConfig(), engine)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(hf_config, NeuronConfig(), engine)


def test_factory_refuses_segmented_prefill(pinned_config_dir):
    with pytest.raises(ValueError, match="Segmented prefill"):
        _factory()._validate_engine_config(
            _hf_config(pinned_config_dir),
            NeuronConfig(kv_segment_size_buckets=[512]),
            _engine_config(max_num_batched_tokens=512),
        )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    engine = _engine_config(mamba_cache_mode="align")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match="Prefix caching"):
        _factory().from_configs(_hf_config(pinned_config_dir), NeuronConfig())


# =============================================================================
# 4. Recurrent state geometry
# =============================================================================


def test_state_geometry(pinned_config_dir):
    """The model and the factory give the platform the same state page."""
    config_module = src_module("config")
    factory_cls = _factory()
    hf_config = _hf_config(pinned_config_dir)
    config = _text_config(hf_config)

    # 64 KDA heads of dim 128: TP 64 gives 1 head, 3 * 128 = 384 conv
    # channels with a 3-token window, and a 128 x 128 FP32 state.
    shapes, dtypes = config_module.kda_state_layout(config, DEVICE_TP)
    assert shapes == ((384, 3), (1, 128, 128))
    assert dtypes == (torch.bfloat16, torch.float32)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=DEVICE_TP),
    )
    specs = factory_cls.get_mamba_specs_from_config(vllm_config)
    assert len(specs) == NUM_LAYERS - len(MLA_LAYERS)
    for spec in specs:
        assert spec.shapes == shapes
        assert spec.dtypes == dtypes
        assert spec.page_size_bytes == 384 * 3 * 2 + 128 * 128 * 4
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == shapes
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == dtypes


# =============================================================================
# 5. TP geometry
# =============================================================================


def test_tp64_layout():
    """At TP 64 the 32 expert groups cover each expert and intermediate row once."""
    layout = src_module("model").ExpertLayout(288, 2048, DEVICE_TP)
    assert layout.num_groups == 32
    assert layout.experts_per_rank == 9
    assert layout.intermediate_split == 2
    assert layout.intermediate_per_rank == 1024
    assert layout.first_expert(63) == 279
    assert layout.intermediate_start(63) == 1024
    covered = []
    for rank in range(DEVICE_TP):
        e0, i0 = layout.first_expert(rank), layout.intermediate_start(rank)
        covered += [(e, i0) for e in range(e0, e0 + layout.experts_per_rank)]
    assert sorted(covered) == [(e, i) for e in range(288) for i in (0, 1024)]


@pytest.mark.parametrize("tp_size", [1, 8, 64])
def test_tp_shapes(monkeypatch, pinned_config_dir, tp_size: int):
    """The model builds at TP sizes that divide the heads, with the shard shapes."""
    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    config = _text_config(_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = src_module("model").Glm5NextForCausalLM(config)

    heads = 64 // tp_size
    kda = model.model.layers[0].self_attn
    mla = model.model.layers[3].self_attn
    dense = model.model.layers[0].mlp.mlp
    moe = model.model.layers[3].mlp
    assert tuple(kda.qkv_weight.shape) == (3 * heads * 128, 4096)
    assert tuple(kda.conv_weight.shape) == (3 * heads * 128, 4)
    assert tuple(kda.o_weight.shape) == (4096, heads * 128)
    assert tuple(kda.A_log.shape) == (heads,)
    assert kda.A_log.dtype == torch.float32
    assert kda.conv_weight.dtype == torch.float32
    assert tuple(mla.q_b_weight.shape) == (heads * 256, 1536)
    assert tuple(mla.kv_a_weight.shape) == (512, 4096)
    assert tuple(mla.kv_b_k_weight.shape) == (heads * 256, 512)
    assert tuple(mla.kv_b_v_weight.shape) == (heads * 256, 512)
    assert tuple(mla.o_weight.shape) == (4096, heads * 256)
    assert tuple(dense.gate_weight.shape) == (12288 // tp_size, 4096)
    experts = model.model.layers[3].mlp.layout
    assert tuple(moe.gate_up_weight.shape) == (
        experts.experts_per_rank,
        2 * experts.intermediate_per_rank,
        4096,
    )
    assert tuple(moe.shared.down_weight.shape) == (4096, 2048 // tp_size)
    assert moe.router_bias.dtype == torch.float32
    assert tuple(model.lm_head.weight.shape) == (154880 // tp_size, 4096)
    assert tuple(model.model.embed_tokens.weight.shape) == (154880 // tp_size, 4096)

    layers = model.get_kv_spec().layers
    assert len(layers) == NUM_LAYERS
    for i, layer in enumerate(layers):
        assert layer.name == f"layers.{i}.self_attn"
        if i in MLA_LAYERS:
            assert isinstance(layer, LayerSpec)
            assert layer.key_only
            assert (layer.num_kv_heads, layer.head_size) == (1, 512)
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.state_shapes == ((3 * heads * 128, 3), (heads, 128, 128))
            assert layer.state_names == ("conv", "recurrent")


@pytest.mark.parametrize("tp_size", [3, 48, 128])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    config = _text_config(_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match="tensor-parallel size"):
        with torch.device("meta"):
            src_module("model").Glm5NextForCausalLM(config)


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


def _tiny_model(monkeypatch, checkpoint: str, tp_size: int, rank: int):
    config = _text_config(_hf_config(checkpoint))
    _patch_tp_group(monkeypatch, tp_size, rank)
    with torch.device("meta"):
        return src_module("model").Glm5NextForCausalLM(config)


def _checkpoint_keys(checkpoint: str) -> set[str]:
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        return set(json.load(f)["weight_map"])


def _flatten(mappings: dict) -> set[str]:
    keys = set()
    for value in mappings.values():
        keys |= set(value if isinstance(value, list) else [value])
    return keys


def test_checkpoint_mapping_coverage(monkeypatch, tiny_checkpoint):
    """The ranks of TP 4 map each text-model tensor of the checkpoint."""
    names = _checkpoint_keys(tiny_checkpoint)
    fp8_keys = {n[: -len(SCALE_SUFFIX)] for n in names if n.endswith(SCALE_SUFFIX)}
    assert any(".mlp.experts." in k for k in fp8_keys)
    assert any(".self_attn.q_b_proj." in k for k in fp8_keys)

    used = set()
    for rank in range(4):
        model = _tiny_model(monkeypatch, tiny_checkpoint, 4, rank)
        mappings = model.checkpoint_mappings(rank, fp8_keys)
        params = {name for name, _ in model.named_parameters()}
        assert set(mappings) == params, sorted(set(mappings) ^ params)[:5]
        keys = _flatten(mappings)
        assert keys <= names, sorted(keys - names)[:5]
        for key in keys & fp8_keys:
            assert key + SCALE_SUFFIX in keys, f"The scale of {key} is not mapped."
        used |= keys
    unused = names - used
    assert unused, "The checkpoint has indexer, vision-tower and MTP tensors."
    assert all(UNUSED_KEY.match(k) for k in unused), sorted(
        k for k in unused if not UNUSED_KEY.match(k)
    )[:5]
    assert not any(UNUSED_KEY.match(k) for k in used)


# =============================================================================
# 7. Weight shards
# =============================================================================


class _Reader:
    def __init__(self, checkpoint: str):
        from safetensors import safe_open

        self.file = safe_open(
            os.path.join(checkpoint, "model.safetensors"), framework="pt"
        )
        self.names = set(self.file.keys())

    def slice(self, key: str):
        return self.file.get_slice(key)

    def dequant(self, key: str) -> torch.Tensor:
        w = self.file.get_tensor(key)
        if key + SCALE_SUFFIX not in self.names:
            return w.float()
        return dequantize_fp8_block(w, self.file.get_tensor(key + SCALE_SUFFIX))


def _expected_shard(reader: _Reader, name: str, rank: int, tp: int) -> torch.Tensor:
    """Return the rank shard of a parameter from the full dequantized weights."""
    t = TINY_TEXT_OVERRIDES
    kda_dim = t["linear_attn_config"]["head_dim"]
    kda_heads = t["linear_attn_config"]["num_heads"] // tp
    mla_heads = t["num_attention_heads"] // tp
    nope, v_dim = t["qk_nope_head_dim"], t["v_head_dim"]
    p0, p2 = f"{TEXT_PREFIX}layers.0", f"{TEXT_PREFIX}layers.2"
    rows = slice(rank * kda_heads * kda_dim, (rank + 1) * kda_heads * kda_dim)
    if name == "model.layers.0.self_attn.qkv_weight":
        parts = [reader.dequant(f"{p0}.self_attn.{p}_proj.weight")[rows] for p in "qkv"]
        return torch.cat(parts).bfloat16()
    if name == "model.layers.0.self_attn.conv_weight":
        parts = [
            reader.dequant(f"{p0}.self_attn.{p}_conv1d.weight")[rows, 0] for p in "qkv"
        ]
        return torch.cat(parts)
    if name == "model.layers.0.mlp.mlp.gate_weight":
        local = t["intermediate_size"] // tp
        w = reader.dequant(f"{p0}.mlp.gate_proj.weight")
        return w[rank * local : (rank + 1) * local].bfloat16()
    if name == "model.layers.0.mlp.mlp.down_weight":
        local = t["intermediate_size"] // tp
        w = reader.dequant(f"{p0}.mlp.down_proj.weight")
        return w[:, rank * local : (rank + 1) * local].bfloat16()
    if name == "model.layers.2.self_attn.q_b_weight":
        w = reader.dequant(f"{p2}.self_attn.q_b_proj.weight")
        return w[rank * mla_heads * nope : (rank + 1) * mla_heads * nope].bfloat16()
    if name in (
        "model.layers.2.self_attn.kv_b_k_weight",
        "model.layers.2.self_attn.kv_b_v_weight",
    ):
        w = reader.dequant(f"{p2}.self_attn.kv_b_proj.weight")
        heads = w.view(t["num_attention_heads"], nope + v_dim, -1)
        heads = heads[rank * mla_heads : (rank + 1) * mla_heads]
        part = heads[:, :nope] if name.endswith("k_weight") else heads[:, nope:]
        return part.reshape(-1, w.shape[-1]).bfloat16()
    if name == "model.layers.2.self_attn.o_weight":
        w = reader.dequant(f"{p2}.self_attn.o_proj.weight")
        return w[
            :, rank * mla_heads * v_dim : (rank + 1) * mla_heads * v_dim
        ].bfloat16()
    if name in ("model.layers.2.mlp.gate_up_weight", "model.layers.2.mlp.down_weight"):
        experts = t["n_routed_experts"]
        groups = math.gcd(tp, experts)
        split = tp // groups
        per_rank = experts // groups
        local = t["moe_intermediate_size"] // split
        e0, i0 = (rank // split) * per_rank, (rank % split) * local
        out = []
        for e in range(e0, e0 + per_rank):
            ex = f"{p2}.mlp.experts.{e}"
            if name.endswith("gate_up_weight"):
                gate = reader.dequant(f"{ex}.gate_proj.weight")[i0 : i0 + local]
                up = reader.dequant(f"{ex}.up_proj.weight")[i0 : i0 + local]
                out.append(torch.cat([gate, up]))
            else:
                out.append(reader.dequant(f"{ex}.down_proj.weight")[:, i0 : i0 + local])
        return torch.stack(out).bfloat16()
    raise KeyError(name)


_CHECKED = (
    "model.layers.0.self_attn.qkv_weight",
    "model.layers.0.self_attn.conv_weight",
    "model.layers.0.mlp.mlp.gate_weight",
    "model.layers.0.mlp.mlp.down_weight",
    "model.layers.2.self_attn.q_b_weight",
    "model.layers.2.self_attn.kv_b_k_weight",
    "model.layers.2.self_attn.kv_b_v_weight",
    "model.layers.2.self_attn.o_weight",
    "model.layers.2.mlp.gate_up_weight",
    "model.layers.2.mlp.down_weight",
)


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_weight_shards_reconstruct_checkpoint(monkeypatch, tiny_checkpoint, rank):
    """The loaders of a TP 4 rank give the rows of the dequantized checkpoint."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    reader = _Reader(tiny_checkpoint)
    fp8_keys = {
        n[: -len(SCALE_SUFFIX)] for n in reader.names if n.endswith(SCALE_SUFFIX)
    }
    model = _tiny_model(monkeypatch, tiny_checkpoint, 4, rank)
    mappings = model.checkpoint_mappings(rank, fp8_keys)
    params = dict(model.named_parameters())
    for name, param in params.items():
        keys = mappings[name]
        keys = keys if isinstance(keys, list) else [keys]
        loaded = get_weight_loader(param).load([reader.slice(k) for k in keys], rank)
        assert tuple(loaded.shape) == tuple(param.shape), name
        assert loaded.dtype == param.dtype, name
        assert torch.isfinite(loaded.float()).all(), name
        if name in _CHECKED:
            expected = _expected_shard(reader, name, rank, 4)
            assert torch.equal(loaded, expected.to(loaded.dtype)), name
