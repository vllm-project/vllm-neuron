# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3-Next registration, configuration and geometry tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the config of the pinned ``config.json``, read
   through ``AutoConfig``, as a file path and as a dict: the layer types,
   the head geometry, the RoPE fields and the MoE fields.
3. ``test_config_refuses_unsupported_fields`` and the factory tests: the
   config and the factory refuse the options that this implementation does
   not have, and the engine settings that the recurrent state does not
   support.
4. ``test_state_geometry``: the recurrent state of a GDN layer at TP 16, and
   the state geometry that the factory gives the platform equals the one
   that the model declares.
5. ``test_tp_shapes`` and ``test_tp_size_refused``: the model built on the
   meta device at TP 1 to 16, with and without EP, with the shard shape of
   each layer type and the KV cache declaration; other TP sizes stop with a
   clear error.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and over the EP ranks the mappings read each tensor of the checkpoint.
   The tensor names come from the HF model built on the meta device, in the
   per-expert layout of the checkpoint, so the test needs no download.

``test_model_cpu.py`` loads a tiny checkpoint through ``load_weights`` and
checks the logits against HF, and ``test_tiny_e2e.py`` serves it through vLLM.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_next/test/unit/test_loading.py -v
"""

import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from qwen3_next_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    checkpoint_tensor_names,
    config_dict,
    write_config,
)

NUM_LAYERS = PINNED_CONFIG["num_hidden_layers"]
ATTENTION_LAYERS = [i for i in range(NUM_LAYERS) if (i + 1) % 4 == 0]
NUM_EXPERTS = PINNED_CONFIG["num_experts"]


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_parallel(monkeypatch, world_size: int, rank: int = 0, ep: bool = False):
    """Give the model code and its LM head the same TP size, rank and EP layout.

    The model reads its TP geometry from ``get_tp_group`` and its EP geometry
    from the ``get_neuron_ep_*`` functions. With ``ep`` the EP degree is the
    TP size and the EP-TP sub-group has one rank. The LM head is a
    ``vllm_neuron.nn.ColumnParallelLinear``, which reads the size and rank of
    its process group through ``torch.distributed``; the fake below answers for
    that module only, so both see ``world_size`` without a process group.
    """
    import vllm_neuron.nn.cpl as cpl

    model_module = src_module("model")
    monkeypatch.setattr(
        model_module, "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    ep_degree = world_size if ep else 1
    monkeypatch.setattr(model_module, "get_neuron_ep_degree", lambda: ep_degree)
    monkeypatch.setattr(model_module, "get_neuron_ep_rank", lambda: rank)
    monkeypatch.setattr(
        model_module, "get_neuron_ep_tp_group", lambda: _FakeTPGroup(1, 0)
    )
    monkeypatch.setattr(
        cpl,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda group=None: world_size,
            get_rank=lambda group=None: rank,
            group=SimpleNamespace(WORLD=None),
        ),
    )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_config(str(tmp_path_factory.mktemp("qwen3_next_config")))


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _config(source):
    return src_module("config").Qwen3NextConfig.from_configs(source, NeuronConfig())


def _meta_model(monkeypatch, pinned_config_dir, tp_size, rank=0, ep=False):
    config = _config(_hf_config(pinned_config_dir))
    _patch_parallel(monkeypatch, tp_size, rank, ep)
    with torch.device("meta"):
        return src_module("model").Qwen3NextForCausalLM(config)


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

    factory_cls = src_package().Qwen3NextForCausalLM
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
        calls == [(ARCHITECTURE, "qwen3_next_neuron.factory:Qwen3NextForCausalLM")] * 2
    )
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'qwen3_next_neuron = "qwen3_next_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"qwen3_next_neuron" = "src"}' in pyproject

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
    """The config of the pinned config.json has the real geometry."""
    from transformers import Qwen3NextConfig as HFQwen3NextConfig

    hf_config = _hf_config(pinned_config_dir)
    assert isinstance(hf_config, HFQwen3NextConfig)
    assert hf_config.architectures == [ARCHITECTURE]

    from_hf = _config(hf_config)
    from_json = _config(os.path.join(pinned_config_dir, "config.json"))
    from_dict = _config(config_dict())
    for config in (from_hf, from_json, from_dict):
        for field in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "max_position_embeddings",
            "rms_norm_eps",
            "decoder_sparse_step",
            "mlp_only_layers",
            "norm_topk_prob",
        ):
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert [
            i for i, t in enumerate(config.layer_types) if t == "full_attention"
        ] == ATTENTION_LAYERS
        assert config.rope_theta == pytest.approx(5e6)
        assert config.partial_rotary_factor == pytest.approx(0.25)
        assert config.rotary_dim == 64
        assert config.rope_scaling is None
        assert config.torch_dtype == torch.bfloat16
        assert config.tie_word_embeddings is False
        assert config.neuron_config is not None


@pytest.mark.parametrize(
    "override, message",
    [
        ({"layer_types": ["linear_attention"] * NUM_LAYERS}, "no full-attention"),
        ({"layer_types": ["sliding_attention"] * NUM_LAYERS}, "not supported"),
        ({"layer_types": ["full_attention"]}, "layer_types has 1"),
        ({"mlp_only_layers": [0]}, "dense MLP"),
        ({"decoder_sparse_step": 2}, "dense MLP"),
        ({"norm_topk_prob": False}, "norm_topk_prob"),
        ({"linear_num_value_heads": 24}, "linear_num_value_heads"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"head_dim": 128}, "head_dim 128"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
    ],
)
def test_config_refuses_unsupported_fields(override, message):
    with pytest.raises(ValueError, match=message):
        _config(config_dict(**override))


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_refuses_unsupported_config(pinned_config_dir):
    factory_cls = src_package().Qwen3NextForCausalLM
    hf_config = _hf_config(pinned_config_dir)
    factory_cls._validate_config(hf_config, NeuronConfig())
    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))

    with pytest.raises(ValueError, match="quantization='fp8'"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))

    # The FP8 checkpoint (Qwen/Qwen3-Coder-Next-FP8) has a quantization_config.
    quantized = config_dict(quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="quantized"):
        factory_cls._validate_config(quantized, NeuronConfig())

    fp16 = config_dict(torch_dtype="float16")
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
        ({"mamba_ssm_cache_dtype": "float32"}, None),
        ({"speculative_config": object()}, "Speculative"),
        ({"dtype": torch.float16}, "bfloat16"),
        ({"mamba_cache_mode": "align"}, "Prefix caching"),
        ({"cache_dtype": "fp8"}, "KV cache dtype"),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "mamba_ssm_cache_dtype"),
        ({"mamba_cache_dtype": "float32"}, "mamba_cache_dtype"),
        ({"max_num_batched_tokens": 512}, "segmented prefill"),
    ],
)
def test_factory_refuses_engine_config(overrides, message):
    factory_cls = src_package().Qwen3NextForCausalLM
    engine = _engine_config(**overrides)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine)
    # Segmented prefill reads the context of the earlier prefill steps.
    chunked = _engine_config(max_num_batched_tokens=512)
    factory_cls._validate_engine_config(
        NeuronConfig(kv_segment_size_buckets=[512]), chunked
    )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().Qwen3NextForCausalLM
    engine = _engine_config(mamba_cache_mode="align")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match="Prefix caching"):
        factory_cls.from_configs(_hf_config(pinned_config_dir), NeuronConfig())


# =============================================================================
# 4. Recurrent state geometry
# =============================================================================


def test_state_geometry(pinned_config_dir):
    """The model and the factory give the platform the same state page."""
    config_module = src_module("config")
    factory_cls = src_package().Qwen3NextForCausalLM
    hf_config = _hf_config(pinned_config_dir)
    config = _config(hf_config)

    # 16 key heads and 32 value heads of dim 128: TP 16 gives 1 key head and
    # 2 value heads, 2 * 128 + 2 * 128 = 512 conv channels and a 3-token conv
    # window.
    shapes, dtypes = config_module.gdn_state_layout(config, DEVICE_TP)
    assert shapes == ((512, 3), (2, 128, 128))
    assert dtypes == (torch.bfloat16, torch.float32)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=DEVICE_TP),
    )
    specs = factory_cls.get_mamba_specs_from_config(vllm_config)
    assert len(specs) == NUM_LAYERS - len(ATTENTION_LAYERS)
    for spec in specs:
        assert spec.shapes == shapes
        assert spec.dtypes == dtypes
        assert spec.page_size_bytes == 512 * 3 * 2 + 2 * 128 * 128 * 4
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == shapes
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == dtypes


# =============================================================================
# 5. TP geometry
# =============================================================================


@pytest.mark.parametrize("ep", [False, True], ids=["tp", "ep"])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_shapes(monkeypatch, pinned_config_dir, tp_size: int, ep: bool):
    """The model builds at each TP size that divides the heads and the experts."""
    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    model = _meta_model(monkeypatch, pinned_config_dir, tp_size, ep=ep)
    gdn = model.model.layers[0].linear_attn
    attn = model.model.layers[3].self_attn
    moe = model.model.layers[0].mlp
    nk, nv = 16 // tp_size, 32 // tp_size
    conv = (2 * nk + nv) * 128
    # The fused input projection has zero columns up to a multiple of 128.
    in_proj = -(-(conv + nv * 128 + 2 * nv) // 128) * 128
    assert tuple(gdn.in_proj_weight.shape) == (2048, in_proj)
    assert tuple(gdn.conv1d_weight.shape) == (conv, 4)
    assert tuple(gdn.out_proj_weight.shape) == (nv * 128, 2048)
    assert tuple(gdn.A_log.shape) == (nv,)

    q_heads = 16 // tp_size
    kv_heads = max(1, 2 // tp_size)
    assert attn.num_heads_per_rank == q_heads
    assert attn.num_kv_heads_per_rank == kv_heads
    assert tuple(attn.qkvg_weight.shape) == (2048, (2 * q_heads + 2 * kv_heads) * 256)
    assert tuple(attn.o_proj_weight.shape) == (q_heads * 256, 2048)

    if ep:
        # EP inside the TP group: each rank keeps 512 / TP experts with the
        # full intermediate dim, and the MoE kernels run.
        experts, inter = NUM_EXPERTS // tp_size, 512
    else:
        # Without EP each rank keeps all 512 experts with a shard of the
        # intermediate dim.
        experts, inter = NUM_EXPERTS, 512 // tp_size
    assert tuple(moe.gate_up_weight.shape) == (experts, 2048, 2 * inter)
    assert tuple(moe.down_weight.shape) == (experts, inter, 2048)
    assert tuple(moe.router_weight.shape) == (2048, NUM_EXPERTS)
    assert moe.use_kernels == (ep and tp_size > 1)
    assert tuple(moe.shared_gate_weight.shape) == (2048, 512 // tp_size)

    layers = model.get_kv_spec().layers
    assert len(layers) == NUM_LAYERS
    for i, layer in enumerate(layers):
        if i in ATTENTION_LAYERS:
            assert isinstance(layer, LayerSpec)
            assert layer.name == f"layers.{i}.self_attn"
            assert (layer.num_kv_heads, layer.head_size) == (kv_heads, 256)
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.name == f"layers.{i}.linear_attn"
            assert layer.state_shapes == ((conv, 3), (nv, 128, 128))
            assert layer.state_names == ("conv", "ssm")


@pytest.mark.parametrize("tp_size", [3, 32])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    with pytest.raises(ValueError, match="tensor-parallel size"):
        _meta_model(monkeypatch, pinned_config_dir, tp_size)


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


@pytest.mark.parametrize("ep", [False, True], ids=["tp", "ep"])
def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir, ep: bool):
    """Each parameter maps to checkpoint tensors. Each checkpoint tensor is read."""
    checkpoint_keys = checkpoint_tensor_names()
    assert "model.layers.0.mlp.experts.511.down_proj.weight" in checkpoint_keys
    assert "model.layers.0.linear_attn.in_proj_qkvz.weight" in checkpoint_keys
    assert len(checkpoint_keys) == 74391

    used = set()
    for rank in range(DEVICE_TP):
        model = _meta_model(monkeypatch, pinned_config_dir, DEVICE_TP, rank, ep)
        mappings = model.checkpoint_mappings()
        param_names = {name for name, _ in model.named_parameters()}
        assert set(mappings) == param_names, sorted(set(mappings) ^ param_names)[:5]
        rank_keys = set()
        for value in mappings.values():
            rank_keys |= set(value if isinstance(value, list) else [value])
        assert rank_keys <= checkpoint_keys, sorted(rank_keys - checkpoint_keys)[:5]
        experts = {key for key in rank_keys if ".experts." in key}
        # Each rank reads 3 tensors of each of its experts in each layer.
        local = NUM_EXPERTS // DEVICE_TP if ep else NUM_EXPERTS
        assert len(experts) == NUM_LAYERS * local * 3
        if ep:
            first = rank * local
            assert f"model.layers.0.mlp.experts.{first}.up_proj.weight" in experts
            assert f"model.layers.0.mlp.experts.{first + local}.up_proj.weight" not in (
                experts
            )
        used |= rank_keys
        if not ep:
            break
    assert used == checkpoint_keys, sorted(checkpoint_keys - used)[:5]


def test_pinned_config_file(pinned_config_dir):
    """The helper writes the pinned config.json verbatim."""
    with open(os.path.join(pinned_config_dir, "config.json")) as f:
        assert json.load(f) == copy.deepcopy(PINNED_CONFIG)
