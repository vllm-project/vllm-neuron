# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoeHybrid registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the ``GraniteMoeHybridConfig`` of the pinned
   ``config.json``, directly and through the transformers config class.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the serving setups that it does not cover (prefix caching, speculative
   decoding, segmented prefill, a prefill in more than one step, a dtype or a
   KV cache dtype other than BF16).
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: TP 1 and TP 2 build
   the pinned model; other TP sizes stop with a clear error.
5. ``test_kv_spec_and_state_binding``: one K/V cache for each attention layer
   and one recurrent state (conv and SSM, float32) for each Mamba layer at
   TP 2, the same state page in the class hook that sizes the attention
   block, and ``bind_kv_cache`` on state views carved the way the runner
   carves them.
6. ``test_weight_shards_reconstruct_checkpoint``: each model parameter maps
   to a tensor of the pinned checkpoint layout, each tensor is used, and the
   TP 2 shards of the two ranks rebuild each checkpoint tensor.
7. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights`` in two worker processes, checked
   against the tensors of the safetensors file.
8. ``test_integration_test_pins_the_revision``: the integration test and the
   READMEs pin the same 40-character checkpoint revision.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/granitemoehybrid/test/unit/test_loading.py -v
"""

import os
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module, src_package
from granitemoehybrid_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    HF_REVISION,
    PINNED_ATTENTION_LAYERS,
    PINNED_CONFIG,
    PINNED_NUM_TENSORS,
    TINY_CONFIG,
    TINY_TP,
    FakeTPGroup,
    checkpoint_keys,
    make_tiny_checkpoint,
    tiny_state_dict,
    vllm_config_stub,
)

_FOLDER = Path(__file__).resolve().parents[2]
COLLECT_TIMEOUT_S = 1800.0


class _MockSlice:
    """The ``safe_open`` slice interface for an in-memory tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def __getitem__(self, index):
        return self._tensor[index]

    def get_shape(self):
        return list(self._tensor.shape)


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code, the embedding and the LM head one TP size and rank."""
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
        ReduceOp=SimpleNamespace(SUM=None),
    )
    monkeypatch.setattr(cpl, "dist", fake_dist)
    monkeypatch.setattr(embedding, "dist", fake_dist)


def _src_config(source=None):
    source = dict(PINNED_CONFIG) if source is None else source
    return src_module("config").GraniteMoeHybridConfig.from_configs(
        source, NeuronConfig()
    )


def _hf_config(**overrides):
    return SimpleNamespace(**{**PINNED_CONFIG, **overrides})


def _build(monkeypatch, tp_size: int, config=None, rank: int = 0):
    _patch_tp_group(monkeypatch, tp_size, rank)
    with torch.device("meta"):
        return src_module("model").GraniteMoeHybridForCausalLM(config or _src_config())


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_gmh")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import has_inner_state, is_hybrid
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().GraniteMoeHybridForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [
        (ARCHITECTURE, "granitemoehybrid_neuron.factory:GraniteMoeHybridForCausalLM")
    ]
    pyproject = (_FOLDER / "pyproject.toml").read_text()
    assert (
        'granitemoehybrid_neuron = "granitemoehybrid_neuron.plugin:register"'
        in pyproject
    )
    assert '"granitemoehybrid_neuron" = "src"' in pyproject
    assert '"granitemoehybrid_neuron.kernels" = "src/kernels"' in pyproject

    # vLLM checks the model protocol, and reads the hybrid interface from the
    # class to give the Mamba layers their state pages.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert is_hybrid(factory_cls)
    assert has_inner_state(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse():
    """The GraniteMoeHybridConfig of the pinned config.json has the real geometry."""
    from transformers import GraniteMoeHybridConfig as HFConfig

    for source in (dict(PINNED_CONFIG), HFConfig(**PINNED_CONFIG)):
        cfg = _src_config(source)
        assert cfg.torch_dtype == torch.bfloat16
        assert cfg.num_hidden_layers == 40 and len(cfg.layer_types) == 40
        # The transformers config class renames the layer types. The config
        # maps them back to the checkpoint names.
        assert set(cfg.layer_types) == {"mamba", "attention"}
        assert tuple(cfg.attention_layer_indices) == PINNED_ATTENTION_LAYERS
        assert len(cfg.mamba_layer_indices) == 36
        assert cfg.head_dim == 128
        assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (12, 4)
        assert (cfg.num_local_experts, cfg.num_experts_per_tok) == (62, 6)
        assert (cfg.intermediate_size, cfg.shared_intermediate_size) == (512, 1024)
        assert cfg.mamba_intermediate_size == 3072
        assert (cfg.mamba_n_heads, cfg.mamba_d_head, cfg.mamba_d_state) == (
            48,
            64,
            128,
        )
        assert cfg.embedding_multiplier == 12
        assert cfg.residual_multiplier == 0.22
        assert cfg.attention_multiplier == 0.0078125
        assert cfg.logits_scaling == 6
        assert cfg.tie_word_embeddings
        # TP 2: 1536 x channels and 2 x 128 B/C channels; 24 heads of 128 x 64.
        assert cfg.mamba_state_shapes(DEVICE_TP) == ((1792, 3), (24, 128, 64))


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": "float16"}, "serves bfloat16"),
        ({"torch_dtype": "float32"}, "serves bfloat16"),
        ({"layer_types": ["mamba"] * 39}, "layer_types has 39 entries"),
        ({"layer_types": ["mamba"] * 39 + ["moe"]}, "are not supported"),
        ({"layer_types": ["mamba"] * 40}, "at least one attention layer"),
        ({"layer_types": ["attention"] * 40}, "at least one attention layer"),
        ({"position_embedding_type": "rope"}, "NoPE attention only"),
        ({"mamba_n_groups": 2}, "one B/C group"),
        ({"mamba_proj_bias": True}, "mamba_proj_bias"),
        ({"mamba_conv_bias": False}, "mamba_conv_bias"),
        ({"time_step_limit": (0.0, 0.1)}, "time_step_limit"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"num_local_experts": 0}, "needs MoE layers"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized checkpoints"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    """Each unsupported option stops at construction with a clear error."""
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(_hf_config(**override), NeuronConfig())


def test_factory_accepts_the_pinned_config():
    """The pinned config, also through the transformers config class, passes."""
    from transformers import GraniteMoeHybridConfig as HFConfig

    factory_cls = src_package().GraniteMoeHybridForCausalLM
    factory_cls._validate_config(_hf_config(), NeuronConfig())
    factory_cls._validate_config(HFConfig(**PINNED_CONFIG), NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    """A neuron_config quantization other than bf16 is refused."""
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization 'fp8'"):
        factory_cls._validate_config(_hf_config(), neuron_config)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dtype": torch.float16}, "Pass --dtype bfloat16"),
        ({"enable_prefix_caching": True}, "prefix caching"),
        ({"speculative": True}, "speculative decoding"),
        ({"max_num_batched_tokens": 1024}, "prefills each prompt in one step"),
    ],
)
def test_factory_refuses_serving_config(kwargs, message):
    """Each serving setup that the model code does not cover is refused."""
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    args = {
        "dtype": torch.bfloat16,
        "max_model_len": 2048,
        "max_num_batched_tokens": 2048,
        "enable_prefix_caching": False,
        "speculative": False,
        **kwargs,
    }
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_serving_config(NeuronConfig(), **args)
    # The same setup without the refused option passes.
    factory_cls._validate_serving_config(
        NeuronConfig(),
        dtype=torch.bfloat16,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        speculative=False,
    )


def test_factory_refuses_segmented_prefill():
    """neuron_config kv_segment_size_buckets is refused."""
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    neuron_config = NeuronConfig()
    neuron_config.kv_segment_size_buckets = [512]
    with pytest.raises(ValueError, match="segmented prefill"):
        factory_cls._validate_serving_config(
            neuron_config, torch.bfloat16, 2048, 2048, False, False
        )


@pytest.mark.parametrize(
    "engine, message",
    [
        (SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8")), "fp8"),
        (
            SimpleNamespace(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                ),
                model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=2048),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
                speculative_config=None,
            ),
            "prefix caching",
        ),
    ],
)
def test_factory_reads_the_engine_config(engine, message):
    """The factory reads the engine config that the runner builds the model in."""
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_engine_config(NeuronConfig(), engine)
    # Outside an engine (no config) there is nothing to check.
    factory_cls._validate_engine_config(NeuronConfig(), None)


# =============================================================================
# 4. TP size
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 1 and TP 2 shard the pinned model."""
    model = _build(monkeypatch, tp_size)
    attn = model.model.layers[PINNED_ATTENTION_LAYERS[0]].self_attn
    mixer = model.model.layers[0].mamba
    moe = model.model.layers[0].block_sparse_moe
    assert attn.num_attention_heads_per_rank == 12 // tp_size
    assert attn.num_key_value_heads_per_rank == 4 // tp_size
    assert mixer.heads_per_rank == 48 // tp_size
    assert mixer.conv_dim_per_rank == 3072 // tp_size + 256
    assert moe.expert_inter_per_rank == 512 // tp_size
    assert moe.shared_inter_per_rank == 1024 // tp_size
    assert tuple(model.lm_head.weight.shape) == (49160 // tp_size, 1536)


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (3, "num_key_value_heads=4 does not divide"),
        (4, "1 KV head on each rank"),
        (8, "num_attention_heads=12 does not divide"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, message: str):
    """A TP size that does not shard the model stops with a clear error."""
    with pytest.raises(ValueError, match=message):
        _build(monkeypatch, tp_size)


# =============================================================================
# 5. KV spec and state binding
# =============================================================================


def test_kv_spec_and_state_binding(monkeypatch):
    """TP 2: K/V caches, float32 state pages and the class hook agree."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

    from vllm_neuron.model.kv_cache import (
        LayerSpec,
        RecurrentLayerSpec,
        carve_mamba_state_views,
    )

    model = _build(monkeypatch, DEVICE_TP)
    spec = model.get_kv_spec()
    assert len(spec.layers) == 40
    for i, layer in enumerate(spec.layers):
        if i in PINNED_ATTENTION_LAYERS:
            assert type(layer) is LayerSpec
            assert layer.name == f"layers.{i}.self_attn"
            assert (layer.num_kv_heads, layer.head_size) == (2, 128)
            assert layer.dtype == torch.bfloat16
        else:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.name == f"layers.{i}.mamba"
            assert layer.state_shapes == ((1792, 3), (24, 128, 64))
            assert layer.state_dtypes == (torch.float32, torch.float32)
            assert layer.state_names == ("conv", "ssm")
            assert layer.state_backend_type == MambaAttentionBackendEnum.MAMBA2

    # The class hook that sizes the attention block gives the same page.
    factory_cls = src_package().GraniteMoeHybridForCausalLM
    hooks = factory_cls.get_mamba_specs_from_config(
        vllm_config_stub(_hf_config(), DEVICE_TP)
    )
    assert len(hooks) == 36
    recurrent = [s for s in spec.layers if isinstance(s, RecurrentLayerSpec)]
    for hook, layer in zip(hooks, recurrent, strict=True):
        assert hook.shapes == layer.state_shapes
        assert hook.dtypes == layer.state_dtypes
    # A page holds 1792 x 3 + 24 x 128 x 64 float32 values.
    assert hooks[0].page_size_bytes == (1792 * 3 + 24 * 128 * 64) * 4
    assert factory_cls.get_mamba_state_shape_from_config(
        vllm_config_stub(_hf_config(), DEVICE_TP)
    ) == ((1792, 3), (24, 128, 64))

    # Bind caches as the runner does: dense K/V per attention layer and state
    # views carved from one raw buffer per Mamba layer.
    num_pages = 3
    kv_caches = {}
    for layer in spec.layers:
        if isinstance(layer, RecurrentLayerSpec):
            mamba_spec = MambaSpec(
                block_size=1, shapes=layer.state_shapes, dtypes=layer.state_dtypes
            )
            raw = torch.zeros(num_pages * mamba_spec.page_size_bytes, dtype=torch.int8)
            kv_caches[layer.name] = carve_mamba_state_views(raw, mamba_spec)
        else:
            kv_caches[layer.name] = [
                torch.zeros(num_pages, 2, 32, 128, dtype=torch.bfloat16)
                for _ in range(2)
            ]
    model.bind_kv_cache(kv_caches)
    attn = model.model.layers[PINNED_ATTENTION_LAYERS[0]].self_attn
    assert attn.k_cache is kv_caches[attn.layer_name][0]
    mixer = model.model.layers[0].mamba
    assert len(mixer.state_cache_bases) >= 1 and mixer.state_cache_layout is not None

    # Wrong state views stop with a clear error.
    bad = dict(kv_caches)
    bad["layers.0.mamba"] = [torch.zeros(num_pages, 7, 3)] * 2
    with pytest.raises(ValueError, match="same TP degree"):
        model.bind_kv_cache(bad)
    bad = dict(kv_caches)
    bad[attn.layer_name] = [t.float() for t in kv_caches[attn.layer_name]]
    with pytest.raises(ValueError, match="--kv-cache-dtype"):
        model.bind_kv_cache(bad)
    bad = dict(kv_caches)
    del bad["layers.1.mamba"]
    with pytest.raises(KeyError, match="layers.1.mamba"):
        model.bind_kv_cache(bad)


# =============================================================================
# 6. Weight mapping and TP shards
# =============================================================================


def test_weight_shards_reconstruct_checkpoint(monkeypatch):
    """Each tensor maps to a parameter, and the TP 2 shards rebuild each tensor."""
    model = _build(monkeypatch, DEVICE_TP)
    mappings = model.checkpoint_mappings()
    pinned_keys = checkpoint_keys(PINNED_CONFIG)
    assert len(pinned_keys) == PINNED_NUM_TENSORS
    used = set()
    for name, _ in model.named_parameters():
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        assert set(keys) <= pinned_keys, f"{name} -> {keys}"
        used.update(keys)
    assert used == pinned_keys, sorted(pinned_keys - used)[:5]

    # Rebuild each tensor of the tiny layout from the shards of both ranks.
    cfg = TINY_CONFIG
    hf = tiny_state_dict(cfg)
    src_cfg = _src_config(dict(cfg))
    ranks = [_build(monkeypatch, TINY_TP, src_cfg, rank) for rank in range(TINY_TP)]
    shards = []
    for rank, rank_model in enumerate(ranks):
        maps = rank_model.checkpoint_mappings()
        loaded = {}
        for name, param in rank_model.named_parameters():
            keys = maps.get(name, name)
            keys = keys if isinstance(keys, list) else [keys]
            tensor = get_weight_loader(param).load(
                [_MockSlice(hf[k]) for k in keys], rank
            )
            assert tuple(tensor.shape) == tuple(param.shape), name
            loaded[name] = tensor
        shards.append(loaded)

    H, inter, ds = cfg["hidden_size"], cfg["mamba_expand"] * cfg["hidden_size"], 16
    nh = cfg["mamba_n_heads"]
    il, hl = inter // TINY_TP, nh // TINY_TP

    def cat(name, dim):
        return torch.cat([s[name] for s in shards], dim=dim)

    # Mamba: in_proj columns are [z | x | B | C | dt] of each rank. B and C
    # are on each rank.
    m = "model.layers.0.mamba"
    w_in = hf[f"{m}.in_proj.weight"]  # [z | x | B | C | dt] rows
    parts = [s[f"{m}.in_proj_weight"].t() for s in shards]
    assert all(p.shape == (2 * il + 2 * ds + hl, H) for p in parts)
    assert torch.equal(torch.cat([p[:il] for p in parts]), w_in[:inter])
    assert torch.equal(
        torch.cat([p[il : 2 * il] for p in parts]), w_in[inter : 2 * inter]
    )
    for p in parts:
        assert torch.equal(
            p[2 * il : 2 * il + 2 * ds], w_in[2 * inter : 2 * inter + 2 * ds]
        )
    assert torch.equal(torch.cat([p[-hl:] for p in parts]), w_in[-nh:])
    conv = hf[f"{m}.conv1d.weight"].squeeze(1)
    for s in shards:
        assert torch.equal(s[f"{m}.conv1d_weight"][il:], conv[inter:])
    assert torch.equal(
        torch.cat([s[f"{m}.conv1d_weight"][:il] for s in shards]), conv[:inter]
    )
    for name in ("A_log", "D", "dt_bias"):
        assert torch.equal(cat(f"{m}.{name}", 0), hf[f"{m}.{name}"])
    assert torch.equal(cat(f"{m}.norm_weight", 0), hf[f"{m}.norm.weight"])
    assert torch.equal(cat(f"{m}.out_proj_weight", 0).t(), hf[f"{m}.out_proj.weight"])

    # Attention: Q, K and V columns of each rank, then o_proj rows.
    a = "model.layers.1.self_attn"
    q_size, kv_size = 2 * 64, 2 * 64
    qkv = [s[f"{a}.qkv_proj_weight"].t() for s in shards]
    assert torch.equal(torch.cat([p[:q_size] for p in qkv]), hf[f"{a}.q_proj.weight"])
    assert torch.equal(
        torch.cat([p[q_size : q_size + kv_size] for p in qkv]), hf[f"{a}.k_proj.weight"]
    )
    assert torch.equal(
        torch.cat([p[q_size + kv_size :] for p in qkv]), hf[f"{a}.v_proj.weight"]
    )
    assert torch.equal(cat(f"{a}.o_proj_weight", 0).t(), hf[f"{a}.o_proj.weight"])

    # MoE: gate and up halves of each expert, sharded on the intermediate dim.
    moe = "model.layers.1.block_sparse_moe"
    ie = cfg["intermediate_size"]
    w_gu = hf[f"{moe}.input_linear.weight"]  # [E, 2 * Ie, H]
    gu = cat(f"{moe}.gate_up_proj_weight", 3)  # [E, H, 2, Ie]
    assert torch.equal(gu[:, :, 0, :], w_gu[:, :ie].transpose(1, 2))
    assert torch.equal(gu[:, :, 1, :], w_gu[:, ie:].transpose(1, 2))
    down = cat(f"{moe}.down_proj_weight", 1)  # [E, Ie, H]
    assert torch.equal(down, hf[f"{moe}.output_linear.weight"].transpose(1, 2))
    for s in shards:
        assert torch.equal(s[f"{moe}.router_weight"], hf[f"{moe}.router.layer.weight"])
    is_ = cfg["shared_intermediate_size"]
    w_sh = hf["model.layers.1.shared_mlp.input_linear.weight"]
    assert torch.equal(cat(f"{moe}.shared_gate_weight", 1).t(), w_sh[:is_])
    assert torch.equal(cat(f"{moe}.shared_up_weight", 1).t(), w_sh[is_:])
    assert torch.equal(
        cat(f"{moe}.shared_down_weight", 0).t(),
        hf["model.layers.1.shared_mlp.output_linear.weight"],
    )
    # Tied LM head: the vocabulary rows of each rank.
    assert torch.equal(cat("lm_head.weight", 0), hf["model.embed_tokens.weight"])


# =============================================================================
# 7. Full model load
# =============================================================================


def _check_full_model_load(checkpoint: str) -> torch.Tensor:
    """Build one TP rank on CPU, load it, and check it against the file.

    Runs in an ``MPExecutor`` worker, which has the TP process group.
    """
    from safetensors.torch import load_file
    from vllm.distributed.parallel_state import get_tp_group

    rank = get_tp_group().rank_in_group
    with torch.device("meta"):
        model = src_module("model").GraniteMoeHybridForCausalLM(
            _src_config(dict(TINY_CONFIG))
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    params = dict(model.named_parameters())
    on_meta = [n for n, p in params.items() if p.is_meta]
    if on_meta:
        raise AssertionError(f"Rank {rank}: parameters on meta: {on_meta[:5]}")
    if any(p.dtype != torch.bfloat16 for p in params.values()):
        raise AssertionError(f"Rank {rank}: a parameter is not bfloat16.")

    hf = load_file(os.path.join(checkpoint, "model.safetensors"))
    vocab = TINY_CONFIG["vocab_size"] // TINY_TP
    heads = TINY_CONFIG["mamba_n_heads"] // TINY_TP
    q_cols = TINY_CONFIG["hidden_size"] // TINY_TP
    expected = {
        "lm_head": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "final_norm": hf["model.norm.weight"],
        "A_log": hf["model.layers.2.mamba.A_log"][rank * heads : (rank + 1) * heads],
        "o_proj": hf["model.layers.1.self_attn.o_proj.weight"][
            :, rank * q_cols : (rank + 1) * q_cols
        ].T,
        "router": hf["model.layers.3.block_sparse_moe.router.layer.weight"],
    }
    actual = {
        "lm_head": model.lm_head.weight,
        "embed": model.model.embed_tokens.weight,
        "final_norm": model.model.norm.weight,
        "A_log": model.model.layers[2].mamba.A_log,
        "o_proj": model.model.layers[1].self_attn.o_proj_weight,
        "router": model.model.layers[3].block_sparse_moe.router_weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(
                f"Rank {rank}: {name} does not match the checkpoint "
                f"({tuple(got.shape)} vs {tuple(want.shape)})."
            )
    return torch.tensor([len(hf), len(params)], dtype=torch.int64)


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(tiny_checkpoint):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    # 3 Mamba layers with 15 tensors, 1 attention layer with 11 tensors, the
    # embedding and the final norm. The tied LM head is not in the file.
    num_keys = len(checkpoint_keys(TINY_CONFIG))
    assert num_keys == 3 * 15 + 11 + 2
    # A Mamba layer has 16 parameters: the shared MLP input tensor fills two
    # (gate and up). The attention layer has 10: q, k and v fill one fused
    # parameter. The embedding, the final norm and the LM head add 3.
    num_params = 3 * 16 + 10 + 3
    assert len(counts) == TINY_TP
    for rank_counts in counts:
        assert rank_counts.tolist() == [num_keys, num_params]


# =============================================================================
# 8. Pinned revision
# =============================================================================


def test_integration_test_pins_the_revision():
    """The integration test and both READMEs pin the same 40-hex revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    test_text = (_FOLDER / "test/integration/test_model.py").read_text()
    assert f'REVISION = "{HF_REVISION}"' in test_text
    for readme in ("README.md", "src/README.md"):
        assert HF_REVISION in (_FOLDER / readme).read_text(), readme
