# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BailingMoeV3 registration, configuration, cache declaration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the ``BailingMoeV3Config`` of the pinned
   ``config.json`` (read through transformers, and read as raw JSON), and the
   transformers >= 5 RoPE layout.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the engine settings that the model code does not cover.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the heads build with the expected shard shapes; other TP sizes stop
   with a clear error.
5. ``test_kv_spec``: a key-only cache for each MLA layer and a recurrent state
   page for each KDA layer, with the page that the factory reports to vLLM.
6. ``test_bind_kv_cache``: the binding of the key caches and of the state views.
7. ``test_checkpoint_mapping_coverage``: each model parameter has checkpoint
   tensors, and the mappings use each tensor of the pinned checkpoint.
8. ``test_tp2_load_matches_checkpoint``: two CPU worker processes in a TP 2
   process group load a tiny random-weight checkpoint through
   ``load_weights``; each rank holds its shard of every tensor, in the dtype of
   its parameter.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bailing_moe_v3/test/unit/test_loading.py -v
"""

import json
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from bailing_moe_v3_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    PINNED_CONFIG,
    PINNED_NUM_TENSORS,
    TINY_TP,
    checkpoint_tensors,
    hf_tensor_shapes,
    load_hf_config,
    make_tiny_checkpoint,
    patch_tp_group,
    tiny_config,
    write_pinned_config,
)

MLA_LAYERS = [3, 7, 11, 15, 19, 23]
KDA_LAYERS = [i for i in range(24) if i not in MLA_LAYERS]


def _build_model(directory: str, tp_size: int, monkeypatch, rank: int = 0):
    patch_tp_group(monkeypatch, src_module("model"), tp_size, rank)
    with torch.device("meta"):
        return src_package().BailingMoeV3ForCausalLM.from_configs(
            load_hf_config(directory), NeuronConfig()
        )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("bailing_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_bailing")))


def _vllm_config(hf_config, tp_size: int):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch, pinned_config_dir):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import (
        has_inner_state,
        is_attention_free,
        is_hybrid,
    )
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().BailingMoeV3ForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [
        (ARCHITECTURE, "bailing_moe_v3_neuron.factory:BailingMoeV3ForCausalLM")
    ]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert (
        'bailing_moe_v3_neuron = "bailing_moe_v3_neuron.plugin:register"' in pyproject
    )
    assert 'package-dir = {"bailing_moe_v3_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered, and reads
    # the hybrid interface to give the KDA layers their state pages.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert is_hybrid(factory_cls)
    assert has_inner_state(factory_cls)
    assert not is_attention_free(factory_cls)

    vllm_config = _vllm_config(load_hf_config(pinned_config_dir), DEVICE_TP)
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == (
        (3, 3, 256),
        (2, 128, 128),
    )
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == (
        torch.bfloat16,
        torch.float32,
    )


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The BailingMoeV3Config of the pinned config.json has the Ling-3.0-tiny geometry."""
    config_cls = src_module("config").BailingMoeV3Config
    from_hf = config_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == 157184
        assert config.hidden_size == 1536
        assert config.num_hidden_layers == 24
        assert config.num_attention_heads == 16
        assert config.head_dim == 128
        assert config.mla_layers == MLA_LAYERS
        assert config.kda_layers == KDA_LAYERS
        assert config.q_lora_rank == 256
        assert config.kv_lora_rank == 512
        assert config.qk_head_dim == 192
        assert config.mla_cache_width == 576
        assert config.v_head_dim == 128
        assert config.rope_theta == 6_000_000.0
        assert config.short_conv_kernel_size == 4
        assert config.kda_lower_bound == -5.0
        assert config.intermediate_size == 4608
        assert config.first_k_dense_replace == 1
        assert not config.is_moe_layer(0) and config.is_moe_layer(1)
        assert config.num_experts == 128
        assert config.num_experts_per_tok == 8
        assert config.moe_intermediate_size == 512
        assert (config.n_group, config.topk_group) == (8, 4)
        assert config.routed_scaling_factor == 2.5
        assert config.tie_word_embeddings is False
        assert config.torch_dtype == torch.bfloat16
    # The transformers >= 5 layout keeps the RoPE settings in rope_parameters.
    raw = dict(PINNED_CONFIG, rope_theta=None, rope_scaling=None)
    raw["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 6000000,
        "partial_rotary_factor": 0.5,
    }
    assert config_cls.from_configs(raw).rope_theta == 6_000_000.0
    # The HF rule: a layer after the last full group is an MLA layer.
    tiny = config_cls.from_configs(tiny_config())
    assert tiny.mla_layers == [2, 5, 6]


# =============================================================================
# 3. Factory refusals
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"quantization_config": {"quant_method": "fp8"}}, "no quantized weight path"),
        ({"torch_dtype": "float16"}, "supports BF16 checkpoints only"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings=True"),
        ({"hidden_act": "gelu"}, "hidden_act='silu' only"),
        ({"use_qkv_bias": True}, "no projection bias"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "supports default RoPE only",
        ),
        ({"rope_interleave": False}, "rope_interleave=True only"),
        ({"q_lora_rank": None}, "q_lora_rank=None"),
        ({"gated_attention_proj_granularity_type": "element_wise"}, "head_wise"),
        ({"no_kda_lora": False}, "no_kda_lora=True only"),
        ({"kda_lower_bound": None}, "needs kda_lower_bound"),
        ({"score_function": "softmax"}, "sigmoid router only"),
        ({"expert_swiglu_limit_list": [0] * 23 + [4]}, "no SwiGLU clamp"),
        ({"num_nextn_predict_layers": 1}, "no MTP layer"),
        ({"n_group": 3}, "not divisible by n_group"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    config = dict(PINNED_CONFIG, **override)
    with pytest.raises(ValueError, match=message):
        src_package().BailingMoeV3ForCausalLM.from_configs(config, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization='fp8' is not supported"):
        src_package().BailingMoeV3ForCausalLM.from_configs(
            load_hf_config(pinned_config_dir), neuron_config
        )


def _engine_config(
    cache_dtype: str = "auto",
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    prefix_caching: bool = False,
    speculative: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 2048,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            mamba_cache_dtype=mamba_cache_dtype,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            enable_prefix_caching=prefix_caching,
        ),
        model_config=SimpleNamespace(dtype=dtype, max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        speculative_config=object() if speculative else None,
    )


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(cache_dtype="fp8"), "Leave --kv-cache-dtype unset"),
        (_engine_config(mamba_cache_dtype="float32"), "mamba_cache_dtype='float32'"),
        (
            _engine_config(mamba_ssm_cache_dtype="bfloat16"),
            "mamba_ssm_cache_dtype='bfloat16'",
        ),
        (_engine_config(prefix_caching=True), "--no-enable-prefix-caching"),
        (_engine_config(speculative=True), "speculative decoding"),
        (_engine_config(dtype=torch.float32), "Pass --dtype bfloat16"),
        (
            _engine_config(max_num_batched_tokens=1024),
            "prefills each prompt in one step",
        ),
    ],
)
def test_factory_refuses_engine_config(monkeypatch, pinned_config_dir, engine, message):
    """The factory reads the engine config and refuses what the model cannot serve."""
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match=message):
        src_package().BailingMoeV3ForCausalLM.from_configs(
            load_hf_config(pinned_config_dir), NeuronConfig()
        )


def test_factory_refuses_segmented_prefill(monkeypatch, pinned_config_dir):
    import vllm.config

    engine = _engine_config()
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    neuron_config = NeuronConfig()
    neuron_config.kv_segment_size_buckets = [512]
    with pytest.raises(ValueError, match="does not support segmented prefill"):
        src_package().BailingMoeV3ForCausalLM.from_configs(
            load_hf_config(pinned_config_dir), neuron_config
        )


def test_factory_accepts_engine_config(monkeypatch, pinned_config_dir):
    """The tested engine settings build the model."""
    import vllm.config

    engine = _engine_config(mamba_ssm_cache_dtype="float32")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    assert type(model) is src_module("model").BailingMoeV3ForCausalLM
    assert model.config.torch_dtype == torch.bfloat16


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """Each rank holds its share of the heads, the MLPs, the experts and the vocabulary."""
    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    nh = 16 // tp_size
    assert len(model.model.layers) == 24

    mla = model.model.layers[3].attention
    assert mla.num_heads_per_rank == nh
    assert tuple(mla.q_a_proj.weight.shape) == (256, 1536)
    assert tuple(mla.q_b_proj.weight.shape) == (nh * 192, 256)
    assert tuple(mla.kv_a_proj_with_mqa.weight.shape) == (576, 1536)
    assert tuple(mla.kv_b_proj.weight.shape) == (nh * 256, 512)
    assert tuple(mla.g_proj.weight.shape) == (nh, 1536)
    assert tuple(mla.dense.weight.shape) == (1536, nh * 128)

    kda = model.model.layers[0].attention
    assert kda.num_heads_per_rank == nh
    for proj in (kda.q_proj, kda.k_proj, kda.v_proj, kda.f_proj, kda.g_proj):
        assert tuple(proj.weight.shape) == (nh * 128, 1536)
    assert tuple(kda.q_conv1d.weight.shape) == (nh * 128, 1, 4)
    assert tuple(kda.A_log.shape) == (nh,) and kda.A_log.dtype == torch.float32
    assert tuple(kda.dt_bias.shape) == (nh * 128,)
    assert kda.dt_bias.dtype == torch.float32
    assert tuple(kda.b_proj.weight.shape) == (nh, 1536)
    assert tuple(kda.o_norm.weight.shape) == (128,)
    assert tuple(kda.o_proj.weight.shape) == (1536, nh * 128)

    dense = model.model.layers[0].mlp
    assert tuple(dense.gate_proj.weight.shape) == (4608 // tp_size, 1536)
    assert tuple(dense.down_proj.weight.shape) == (1536, 4608 // tp_size)
    moe = model.model.layers[1].mlp
    i_r = 512 // tp_size
    assert tuple(moe.gate.weight.shape) == (128, 1536)
    assert moe.gate.weight.dtype == torch.float32
    assert moe.gate.expert_bias.dtype == torch.float32
    assert tuple(moe.experts.gate_up_weight.shape) == (128 * 2 * i_r, 1536)
    assert tuple(moe.experts.down_weight.shape) == (1536, 128 * i_r)
    assert tuple(moe.shared_experts.up_proj.weight.shape) == (i_r, 1536)
    assert tuple(model.model.word_embeddings.weight.shape) == (157184 // tp_size, 1536)
    assert tuple(model.lm_head.weight.shape) == (157184 // tp_size, 1536)


@pytest.mark.parametrize("tp_size", [3, 32])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    with pytest.raises(ValueError, match=f"TP {tp_size} does not divide"):
        _build_model(pinned_config_dir, tp_size, monkeypatch)


# =============================================================================
# 5. KV spec
# =============================================================================


@pytest.mark.parametrize("tp_size", [2, 8])
def test_kv_spec(monkeypatch, pinned_config_dir, tp_size: int):
    """A key-only cache for each MLA layer, a state page for each KDA layer."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    layers = model.get_kv_spec().layers
    assert len(layers) == 24
    nh = 16 // tp_size
    for i, layer in enumerate(layers):
        assert layer.name == f"layers.{i}.attention"
        if i in MLA_LAYERS:
            assert type(layer) is LayerSpec
            assert (layer.num_kv_heads, layer.head_size) == (1, 576)
            assert layer.dtype == torch.bfloat16
            assert layer.key_only is True
            assert layer.sliding_window_size is None
        else:
            assert type(layer) is RecurrentLayerSpec
            assert layer.state_shapes == ((3, 3, nh * 128), (nh, 128, 128))
            assert layer.state_dtypes == (torch.bfloat16, torch.float32)
            assert layer.state_names == ("conv", "recurrent")
            assert layer.state_backend_type == MambaAttentionBackendEnum.GDN_ATTN
            assert layer.state_num_prefill_checkpoint_blocks == 0

    # The factory reports the same state page to vLLM, for each KDA layer.
    factory_cls = src_package().BailingMoeV3ForCausalLM
    specs = factory_cls.get_mamba_specs_from_config(
        _vllm_config(load_hf_config(pinned_config_dir), tp_size)
    )
    assert len(specs) == 18
    page = 3 * 3 * nh * 128 * 2 + nh * 128 * 128 * 4
    assert {spec.page_size_bytes for spec in specs} == {page}
    assert specs[0].shapes == layers[0].state_shapes
    assert specs[0].dtypes == layers[0].state_dtypes
    if tp_size == DEVICE_TP:
        assert page == 135680


def test_bind_kv_cache(monkeypatch, pinned_config_dir):
    """bind_kv_cache binds the key caches and the state views, and checks them."""
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    layers = model.get_kv_spec().layers
    pages = 3

    def caches(kv_dtype=torch.bfloat16, kv_width=576, conv_width=256, kv_count=1):
        out = {}
        for layer in layers:
            if hasattr(layer, "state_shapes"):
                conv_shape, rec_shape = layer.state_shapes
                out[layer.name] = [
                    torch.zeros(pages, 3, 3, conv_width, dtype=torch.bfloat16),
                    torch.zeros(pages, *rec_shape, dtype=torch.float32),
                ]
            else:
                out[layer.name] = [
                    torch.zeros(pages, 1, 32, kv_width, dtype=kv_dtype)
                    for _ in range(kv_count)
                ]
        return out

    with pytest.raises(KeyError, match="not initialized"):
        model.bind_kv_cache({})
    with pytest.raises(NotImplementedError, match="kv_cache_dtype='auto'"):
        model.bind_kv_cache(caches(kv_dtype=torch.float16))
    with pytest.raises(ValueError, match="a key-only layer needs 1"):
        model.bind_kv_cache(caches(kv_count=2))
    with pytest.raises(ValueError, match="It needs \\[blocks, 1, block_size, 576\\]"):
        model.bind_kv_cache(caches(kv_width=512))
    with pytest.raises(ValueError, match="It needs \\(3, 3, 256\\)"):
        model.bind_kv_cache(caches(conv_width=128))

    bound = caches()
    model.bind_kv_cache(bound)
    mla = model.model.layers[7].attention
    assert mla.k_cache is bound["layers.7.attention"][0]
    assert mla.v_cache is None
    kda = model.model.layers[5].attention
    assert kda.state_cache_bases
    assert len(kda.state_cache_layout) == 2


# =============================================================================
# 7. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir):
    """Each parameter maps to checkpoint tensors, and each checkpoint tensor is used."""
    hf_names = set(hf_tensor_shapes(PINNED_CONFIG))
    assert len(hf_names) == PINNED_NUM_TENSORS

    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    mappings = model.checkpoint_mappings()
    used = []
    for name, _ in model.named_parameters():
        keys = mappings.get(name, name)
        used.extend([keys] if isinstance(keys, str) else keys)
    assert len(used) == len(set(used))
    assert set(used) == hf_names


# =============================================================================
# 8. Load at TP 2
# =============================================================================


class _LoadReport(torch.nn.Module):
    """Return the loaded parameters of a model, in ``named_parameters`` order."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self):
        return tuple(v.detach().clone() for _, v in self.model.named_parameters())


def _full_model_load(checkpoint: str) -> torch.nn.Module:
    """MPExecutor ``model_load``: build the model on meta and load it on CPU."""
    import torch.distributed as dist

    from _local_src import src_package as package
    from bailing_moe_v3_test_utils import load_hf_config as hf_config

    with torch.device("meta"):
        model = package().BailingMoeV3ForCausalLM.from_configs(
            hf_config(checkpoint), NeuronConfig(on_device_sampling_config=None)
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    assert dist.get_world_size() == TINY_TP
    return _LoadReport(model)


def test_tp2_load_matches_checkpoint(monkeypatch, tiny_checkpoint):
    """Each rank of TP 2 holds its shard of every tensor, in the dtype of its parameter.

    Two CPU worker processes run ``load_weights`` in a TP 2 process group.
    """
    from vllm_neuron.utils.executor import MPExecutor

    with monkeypatch.context() as m:
        names = [
            n for n, _ in _build_model(tiny_checkpoint, TINY_TP, m).named_parameters()
        ]
    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    reports = [
        dict(zip(names, report, strict=True))
        for report in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]
    assert len(reports) == TINY_TP

    ckpt = checkpoint_tensors(tiny_checkpoint)
    cfg = tiny_config()
    nh, hd = cfg["num_attention_heads"] // TINY_TP, cfg["head_dim"]
    e, i_r = cfg["num_experts"], cfg["moe_intermediate_size"] // TINY_TP
    for rank, params in enumerate(reports):

        def rows(t, n, r=rank):
            return t[r * n : (r + 1) * n]

        def cols(t, n, r=rank):
            return t[:, r * n : (r + 1) * n]

        vocab = cfg["vocab_size"] // TINY_TP
        assert torch.equal(
            params["model.word_embeddings.weight"],
            rows(ckpt["model.word_embeddings.weight"], vocab),
        )
        assert torch.equal(
            params["lm_head.weight"], rows(ckpt["lm_head.weight"], vocab)
        )
        assert torch.equal(params["model.norm.weight"], ckpt["model.norm.weight"])

        m = "model.layers.2.attention."
        assert torch.equal(params[m + "q_a_proj.weight"], ckpt[m + "q_a_proj.weight"])
        assert torch.equal(
            params[m + "q_b_proj.weight"], rows(ckpt[m + "q_b_proj.weight"], nh * 48)
        )
        assert torch.equal(
            params[m + "kv_b_proj.weight"], rows(ckpt[m + "kv_b_proj.weight"], nh * 64)
        )
        assert torch.equal(
            params[m + "g_proj.weight"], rows(ckpt[m + "g_proj.weight"], nh)
        )
        assert torch.equal(
            params[m + "dense.weight"], cols(ckpt[m + "dense.weight"], nh * 32)
        )

        k = "model.layers.1.attention."
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
            assert torch.equal(
                params[k + f"{name}.weight"], rows(ckpt[k + f"{name}.weight"], nh * hd)
            )
        assert torch.equal(
            params[k + "v_conv1d.weight"], rows(ckpt[k + "v_conv1d.weight"], nh * hd)
        )
        assert torch.equal(params[k + "A_log"], rows(ckpt[k + "A_log"], nh))
        assert params[k + "A_log"].dtype == torch.float32
        assert torch.equal(params[k + "dt_bias"], rows(ckpt[k + "dt_bias"], nh * hd))
        assert params[k + "dt_bias"].dtype == torch.float32
        assert torch.equal(
            params[k + "b_proj.weight"], rows(ckpt[k + "b_proj.weight"], nh)
        )
        assert torch.equal(params[k + "o_norm.weight"], ckpt[k + "o_norm.weight"])
        assert torch.equal(
            params[k + "o_proj.weight"], cols(ckpt[k + "o_proj.weight"], nh * hd)
        )

        g = "model.layers.1.mlp."
        assert torch.equal(params[g + "gate.weight"], ckpt[g + "gate.weight"].float())
        assert params[g + "gate.weight"].dtype == torch.float32
        assert torch.equal(params[g + "gate.expert_bias"], ckpt[g + "gate.expert_bias"])
        gate_up = torch.cat(
            [
                rows(ckpt[g + f"experts.{j}.{part}_proj.weight"], i_r)
                for j in range(e)
                for part in ("gate", "up")
            ]
        )
        assert torch.equal(params[g + "experts.gate_up_weight"], gate_up)
        down = torch.cat(
            [cols(ckpt[g + f"experts.{j}.down_proj.weight"], i_r) for j in range(e)], 1
        )
        assert torch.equal(params[g + "experts.down_weight"], down)
        assert torch.equal(
            params[g + "shared_experts.down_proj.weight"],
            cols(ckpt[g + "shared_experts.down_proj.weight"], i_r),
        )
        dense = "model.layers.0.mlp.gate_proj.weight"
        assert torch.equal(params[dense], rows(ckpt[dense], 192 // TINY_TP))
    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]
