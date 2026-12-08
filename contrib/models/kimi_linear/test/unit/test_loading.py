# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Kimi-Linear registration, configuration and geometry tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the config of the pinned ``config.json``, read as
   the vLLM ``KimiLinearConfig``, as a JSON path and as a dict: the layer
   split, the head geometry and the MoE fields.
3. ``test_config_refuses_unsupported_fields`` and the factory tests after it:
   the config and the factory refuse the options that this implementation
   does not have, and the engine settings that the recurrent state does not
   support.
4. ``test_state_geometry``: the recurrent state of a KDA layer at TP 16, and
   the state geometry that the factory gives the platform equals the one that
   the model declares.
5. ``test_tp_shapes`` and ``test_tp_size_refused``: the model built on the
   meta device at TP 1 to 32, with and without EP, with the shard shape of
   each layer type and the cache declaration; other degrees stop with a clear
   error.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings name each of the 20,493 tensors of the pinned checkpoint
   index, with the tensor names of the index for a KDA layer and an MLA
   layer.

``test_model_cpu.py`` loads a tiny checkpoint through ``load_weights`` and
checks the logits against HF, and ``test_tiny_e2e.py`` serves it through vLLM.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/kimi_linear/test/unit/test_loading.py -v
"""

import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from kimi_linear_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    write_config,
)

NUM_LAYERS = PINNED_CONFIG["num_hidden_layers"]
MLA_LAYERS = [i - 1 for i in PINNED_CONFIG["linear_attn_config"]["full_attn_layers"]]
KDA_LAYERS = [i - 1 for i in PINNED_CONFIG["linear_attn_config"]["kda_layers"]]

# The tensor count of model.safetensors.index.json of the pinned revision.
NUM_CHECKPOINT_TENSORS = 20493

# Tensor names of model.safetensors.index.json of the pinned revision for
# layer 0 (KDA with the dense MLP) and layer 3 (MLA with the MoE; expert 0
# stands for the 256 experts).
INDEX_LAYER_0 = {
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.self_attn.A_log",
    "model.layers.0.self_attn.b_proj.weight",
    "model.layers.0.self_attn.dt_bias",
    "model.layers.0.self_attn.f_a_proj.weight",
    "model.layers.0.self_attn.f_b_proj.weight",
    "model.layers.0.self_attn.g_a_proj.weight",
    "model.layers.0.self_attn.g_b_proj.weight",
    "model.layers.0.self_attn.k_conv1d.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.o_norm.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.self_attn.q_conv1d.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.v_conv1d.weight",
    "model.layers.0.self_attn.v_proj.weight",
}
INDEX_LAYER_3 = {
    "model.layers.3.block_sparse_moe.experts.0.w1.weight",
    "model.layers.3.block_sparse_moe.experts.0.w2.weight",
    "model.layers.3.block_sparse_moe.experts.0.w3.weight",
    "model.layers.3.block_sparse_moe.gate.e_score_correction_bias",
    "model.layers.3.block_sparse_moe.gate.weight",
    "model.layers.3.block_sparse_moe.shared_experts.down_proj.weight",
    "model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight",
    "model.layers.3.block_sparse_moe.shared_experts.up_proj.weight",
    "model.layers.3.input_layernorm.weight",
    "model.layers.3.post_attention_layernorm.weight",
    "model.layers.3.self_attn.kv_a_layernorm.weight",
    "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
    "model.layers.3.self_attn.kv_b_proj.weight",
    "model.layers.3.self_attn.o_proj.weight",
    "model.layers.3.self_attn.q_proj.weight",
}
INDEX_TOP_LEVEL = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}


class _FakeGroup:
    """Give the size and the rank of a group without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_parallel_state(monkeypatch, tp_size: int, ep_degree: int = 1) -> None:
    """Give the model code and its LM head the TP size and the EP degree.

    The model reads its TP geometry from ``get_tp_group`` and its EP geometry
    from the Neuron parallel state. The LM head is a
    ``vllm_neuron.nn.ColumnParallelLinear``, which reads the size and rank of
    its process group through ``torch.distributed``; the fake below answers for
    that module only, so both see ``tp_size`` without a process group.
    """
    import vllm_neuron.nn.cpl as cpl

    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeGroup(tp_size))
    monkeypatch.setattr(model, "get_neuron_ep_degree", lambda: ep_degree)
    monkeypatch.setattr(model, "get_neuron_ep_rank", lambda: 0)
    monkeypatch.setattr(
        model, "get_neuron_ep_tp_group", lambda: _FakeGroup(tp_size // ep_degree)
    )
    monkeypatch.setattr(
        cpl,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda group=None: tp_size,
            get_rank=lambda group=None: 0,
            group=SimpleNamespace(WORLD=None),
        ),
    )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_config(
        str(tmp_path_factory.mktemp("kimi_linear_config")), PINNED_CONFIG
    )


def _vllm_hf_config():
    """The pinned config as the vLLM ``KimiLinearConfig``, which vLLM serves with."""
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    return KimiLinearConfig(**copy.deepcopy(PINNED_CONFIG))


def _config(source):
    return src_module("config").KimiLinearConfig.from_configs(source, NeuronConfig())


def _pinned_dict(**overrides) -> dict:
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(copy.deepcopy(overrides))
    return config


def _linear(**overrides) -> dict:
    linear = copy.deepcopy(PINNED_CONFIG["linear_attn_config"])
    linear.update(overrides)
    return linear


def _build(monkeypatch, tp_size: int, ep_degree: int = 1, config=None):
    config = config or _config(_vllm_hf_config())
    _patch_parallel_state(monkeypatch, tp_size, ep_degree)
    with torch.device("meta"):
        return src_module("model").KimiLinearForCausalLM(config)


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the factory under the checkpoint's architecture."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().KimiLinearForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # The entry point registers "<package>.factory:<class>". The package name
    # comes from pyproject.toml, so check the module path and the class name.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    plugin.register()
    assert (
        calls
        == [(ARCHITECTURE, "kimi_linear_neuron.factory:KimiLinearForCausalLM")] * 2
    )
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'kimi_linear_neuron = "kimi_linear_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"kimi_linear_neuron" = "src"}' in pyproject
    assert '"kimi_linear_neuron.kernels"' in pyproject

    # vLLM checks the model protocol when the class is registered. The hybrid
    # flags make vLLM give the model a recurrent cache.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert factory_cls.is_hybrid is True
    assert factory_cls.has_inner_state is True


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The pinned config.json gives the real geometry from each source."""
    from_vllm = _config(_vllm_hf_config())
    from_json = _config(os.path.join(pinned_config_dir, "config.json"))
    from_dict = _config(copy.deepcopy(PINNED_CONFIG))
    for config in (from_vllm, from_json, from_dict):
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "num_experts",
            "num_experts_per_token",
            "moe_intermediate_size",
            "num_shared_experts",
            "routed_scaling_factor",
            "first_k_dense_replace",
            "rms_norm_eps",
        ):
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.q_lora_rank is None
        assert config.mla_use_nope is True
        assert (config.kda_num_heads, config.kda_head_dim, config.kda_conv_size) == (
            32,
            128,
            4,
        )
        assert config.kda_layer_ids == KDA_LAYERS
        assert config.mla_layer_ids == MLA_LAYERS == [3, 7, 11, 15, 19, 23, 26]
        assert [config.is_moe_layer(i) for i in range(NUM_LAYERS)] == [False] + [
            True
        ] * (NUM_LAYERS - 1)
        assert config.torch_dtype == torch.bfloat16
        assert config.tie_word_embeddings is False
        assert config.neuron_config is not None


@pytest.mark.parametrize(
    "override, message",
    [
        ({"model_type": "kimi_k2"}, "model_type"),
        ({"linear_attn_config": None}, "no linear_attn_config"),
        ({"q_lora_rank": 1536}, "q_lora_rank"),
        ({"mla_use_nope": False}, "mla_use_nope"),
        ({"mla_use_output_gate": True}, "mla_use_output_gate"),
        ({"moe_router_activation_func": "softmax"}, "moe_router_activation_func"),
        ({"num_expert_group": 8, "topk_group": 4}, "grouped top-k"),
        ({"moe_layer_freq": 2}, "moe_layer_freq"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"routed_expert_hidden_size": 1024}, "routed_expert_hidden_size"),
        ({"linear_attn_config": _linear(use_full_rank_gate=True)}, "full_rank_gate"),
        ({"linear_attn_config": _linear(num_k_heads=16)}, "num_k_heads"),
        ({"linear_attn_config": _linear(head_dim=256)}, "at most 128"),
        ({"linear_attn_config": _linear(kda_layers=[1, 2, 3])}, "do not split"),
        (
            {
                "linear_attn_config": _linear(
                    full_attn_layers=[], kda_layers=list(range(1, 28))
                )
            },
            "without full-attention",
        ),
    ],
)
def test_config_refuses_unsupported_fields(override, message):
    with pytest.raises(ValueError, match=message):
        _config(_pinned_dict(**override))


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_refuses_unsupported_config():
    factory_cls = src_package().KimiLinearForCausalLM
    hf_config = _vllm_hf_config()
    factory_cls._validate_config(hf_config, NeuronConfig())
    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))

    with pytest.raises(ValueError, match="quantization='fp8'"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))

    quantized = _pinned_dict(quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="quantized"):
        factory_cls._validate_config(quantized, NeuronConfig())

    fp16 = _pinned_dict(dtype="float16")
    with pytest.raises(ValueError, match="bfloat16"):
        factory_cls._validate_config(fp16, NeuronConfig())


def _engine_config(**overrides):
    """The parts of a vLLM engine config that the factory reads."""
    values = {
        "speculative_config": None,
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
        ({"mamba_ssm_cache_dtype": "float32", "mamba_cache_dtype": "bfloat16"}, None),
        ({"max_num_batched_tokens": 4096}, None),
        ({"speculative_config": object()}, "Speculative"),
        ({"dtype": torch.float16}, "bfloat16"),
        ({"mamba_cache_mode": "align"}, "Prefix caching"),
        ({"cache_dtype": "fp8"}, "KV cache dtype"),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "mamba_ssm_cache_dtype"),
        ({"mamba_cache_dtype": "float32"}, "mamba_cache_dtype"),
        ({"max_num_batched_tokens": 512}, "one step"),
    ],
)
def test_factory_refuses_engine_config(overrides, message):
    factory_cls = src_package().KimiLinearForCausalLM
    engine = _engine_config(**overrides)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine)


def test_factory_refuses_segmented_prefill():
    factory_cls = src_package().KimiLinearForCausalLM
    with pytest.raises(ValueError, match="Segmented prefill"):
        factory_cls._validate_engine_config(
            NeuronConfig(kv_segment_size_buckets=[512]), _engine_config()
        )


def test_factory_reads_the_engine_config(monkeypatch):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().KimiLinearForCausalLM
    engine = _engine_config(mamba_cache_mode="align")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match="Prefix caching"):
        factory_cls.from_configs(_vllm_hf_config(), NeuronConfig())


# =============================================================================
# 4. Recurrent state geometry
# =============================================================================


def test_state_geometry(monkeypatch):
    """The model and the factory give the platform the same state page."""
    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    config_module = src_module("config")
    factory_cls = src_package().KimiLinearForCausalLM
    hf_config = _vllm_hf_config()
    config = _config(hf_config)

    # 32 KDA heads of dim 128: TP 16 gives 2 heads, 3 * 2 * 128 = 768 conv
    # channels and a 3-token conv window.
    shapes, dtypes = config_module.kda_state_layout(config, DEVICE_TP)
    assert sorted(shapes[0]) == [3, 768]
    assert shapes[1] == (2, 128, 128)
    assert dtypes == (torch.bfloat16, torch.float32)
    page_bytes = 3 * 768 * 2 + 2 * 128 * 128 * 4
    assert page_bytes == 135680

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=DEVICE_TP),
    )
    specs = factory_cls.get_mamba_specs_from_config(vllm_config)
    assert len(specs) == len(KDA_LAYERS) == 20
    for spec in specs:
        assert spec.shapes == shapes
        assert spec.dtypes == dtypes
        assert spec.page_size_bytes == page_bytes
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == shapes
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == dtypes

    model = _build(monkeypatch, DEVICE_TP, DEVICE_TP, config)
    layers = model.get_kv_spec().layers
    recurrent = [layer for layer in layers if isinstance(layer, RecurrentLayerSpec)]
    assert [layer.state_shapes for layer in recurrent] == [
        spec.shapes for spec in specs
    ]
    assert [layer.state_dtypes for layer in recurrent] == [
        spec.dtypes for spec in specs
    ]
    assert all(layer.state_names == ("conv", "recurrent") for layer in recurrent)
    # An MLA layer keeps one 576-value entry for each token (key-only).
    latent = [layer for layer in layers if not isinstance(layer, RecurrentLayerSpec)]
    assert all(isinstance(layer, LayerSpec) and layer.key_only for layer in latent)
    assert {(layer.num_kv_heads, layer.head_size) for layer in latent} == {(1, 576)}


# =============================================================================
# 5. TP geometry
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, ep_degree",
    [(1, 1), (2, 1), (4, 4), (8, 8), (16, 1), (16, 16), (32, 32)],
)
def test_tp_shapes(monkeypatch, tp_size: int, ep_degree: int):
    """The model builds at each degree that divides the heads and the experts."""
    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    model = _build(monkeypatch, tp_size, ep_degree)
    kda = model.model.layers[0].self_attn
    mla = model.model.layers[3].self_attn
    dense = model.model.layers[0].mlp
    moe = model.model.layers[1].block_sparse_moe
    assert model.model.layers[0].is_kda and not model.model.layers[3].is_kda

    n = 32 // tp_size
    p = n * 128
    # The fused KDA projection [q | k | v | f_a | gate | b] has zero columns
    # up to a multiple of 8.
    kda_cols = -(-(4 * p + 128 + n) // 8) * 8
    assert tuple(kda.fused_qkv_weight.shape) == (2304, kda_cols)
    assert tuple(kda.conv_weight.shape) == (3 * p, 4)
    assert tuple(kda.f_b_weight.shape) == (128, p)
    assert tuple(kda.A_log.shape) == (n,)
    assert tuple(kda.dt_bias.shape) == (p,)
    assert tuple(kda.o_proj_weight.shape) == (p, 2304)

    # The fused MLA projection [q_lift | q_pe | latent | k_pe].
    assert tuple(mla.fused_qkv_weight.shape) == (2304, n * 512 + n * 64 + 576)
    assert tuple(mla.o_proj_weight.shape) == (n * 512, 2304)

    assert tuple(dense.gate_proj_weight.shape) == (2304, 9216 // tp_size)
    experts = 256 // ep_degree
    inter = 1024 // (tp_size // ep_degree)
    # The routed-expert H is padded to 2560, a multiple of 512.
    assert tuple(moe.gate_up_proj_weight.shape) == (experts, 2560, 2, inter)
    assert tuple(moe.down_proj_weight.shape) == (experts, inter, 2560)
    assert moe.use_kernels is (inter % 128 == 0)
    assert tuple(moe.gate_weight.shape) == (256, 2304)
    assert tuple(moe.shared_experts.gate_proj_weight.shape) == (2304, 1024 // tp_size)

    layers = model.get_kv_spec().layers
    assert len(layers) == NUM_LAYERS
    for i, layer in enumerate(layers):
        assert layer.name == f"layers.{i}.self_attn"
        if i in MLA_LAYERS:
            assert isinstance(layer, LayerSpec) and layer.key_only
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert sorted(layer.state_shapes[0]) == sorted((3 * p, 3))
            assert layer.state_shapes[1] == (n, 128, 128)


@pytest.mark.parametrize(
    "tp_size, ep_degree, message",
    [
        (3, 1, "num_attention_heads"),
        (64, 1, "num_attention_heads"),
        (16, 3, "EP degree 3"),
        (16, 32, "EP degree 32"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, ep_degree: int, message: str):
    with pytest.raises(ValueError, match=message):
        _build(monkeypatch, tp_size, ep_degree)


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch):
    """Each parameter maps to checkpoint tensors, and each checkpoint tensor is used."""
    model = _build(monkeypatch, DEVICE_TP, DEVICE_TP)
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}
    assert set(mappings) == param_names, sorted(set(mappings) ^ param_names)[:5]

    used = []
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    # kv_b_proj feeds both MLA projections; every other tensor feeds one.
    kv_b = [key for key in used if key.endswith("kv_b_proj.weight")]
    assert len(kv_b) == 2 * len(MLA_LAYERS)
    used_set = set(used)
    assert len(used_set) == NUM_CHECKPOINT_TENSORS
    assert INDEX_TOP_LEVEL <= used_set
    assert {k for k in used_set if k.startswith("model.layers.0.")} == INDEX_LAYER_0
    layer_3 = {
        k
        for k in used_set
        if k.startswith("model.layers.3.")
        and ".experts." not in k
        or k.startswith("model.layers.3.block_sparse_moe.experts.0.")
    }
    assert layer_3 == INDEX_LAYER_3
    assert (
        len(
            [
                k
                for k in used_set
                if k.startswith("model.layers.3.block_sparse_moe.experts.")
            ]
        )
        == 256 * 3
    )


def test_pinned_config_file(pinned_config_dir):
    """The helper writes the pinned config.json verbatim."""
    with open(os.path.join(pinned_config_dir, "config.json")) as f:
        assert json.load(f) == PINNED_CONFIG
