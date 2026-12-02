# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LFM2 (LFM2-1.2B) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``Lfm2Config`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON): the layer types, the
   adjusted MLP width, the legacy key names and the RoPE theta.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, a
   prefill in more than one step or a prefix-cache hit without segmented
   prefill, and a KV cache dtype other than BF16.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the heads, the channels, the MLP width and the vocabulary build;
   other TP sizes stop with a clear error.
5. ``test_kv_spec``: one K/V cache for each attention layer and one key-only
   ``B * x`` state cache for each conv layer, at TP 2.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the HF model. The HF tensor names come
   from an HF model built on the meta device, so the test needs no download.
7. ``test_short_conv_loader_transform``: the ``in_proj`` and conv weight
   loaders rebuild the TP shard of each rank. The test uses mock slices.
8. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the safetensors file.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/lfm2/test/unit/test_loading.py -v
"""

import copy
import json
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from lfm2_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    PINNED_CONFIG,
    PINNED_LAYER_TYPES,
    PINNED_MLP_WIDTH,
    TINY_MLP_WIDTH,
    TINY_OVERRIDES,
    TINY_TP,
    checkpoint_weight_map,
    load_hf_config,
    make_tiny_checkpoint,
    read_checkpoint_tensors,
    write_pinned_config,
)


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code and its LM head the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The LM head is a
    ``vllm_neuron.nn.ColumnParallelLinear``, which reads the size and rank of
    its process group through ``torch.distributed``; the fake below answers for
    that module only, so both see ``world_size`` without a process group.
    """
    import vllm_neuron.nn.cpl as cpl

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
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


def _src_config(source):
    return src_module("config").Lfm2Config.from_configs(source, NeuronConfig())


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("lfm2_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_lfm2")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().Lfm2ForCausalLM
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
    assert calls == [(ARCHITECTURE, "lfm2_neuron.factory:Lfm2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'lfm2_neuron = "lfm2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"lfm2_neuron" = "src"}' in pyproject
    assert '"lfm2_neuron.kernels"' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The Lfm2Config of the pinned config.json has the real geometry."""
    config_module = src_module("config")

    from_hf = _src_config(load_hf_config(pinned_config_dir))
    from_json = _src_config(os.path.join(pinned_config_dir, "config.json"))
    for config in (from_hf, from_json):
        for field in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
            "norm_eps",
            "conv_L_cache",
            "conv_bias",
        ):
            assert getattr(config, field) == PINNED_CONFIG[field], field
        # block_ff_dim is the legacy name of intermediate_size.
        assert config.intermediate_size == PINNED_CONFIG["block_ff_dim"]
        assert config.mlp_intermediate_size == PINNED_MLP_WIDTH
        assert config.head_dim == 64
        assert config.tie_word_embeddings is True
        assert config.torch_dtype == torch.bfloat16
        assert config.rope_theta == pytest.approx(PINNED_CONFIG["rope_theta"])
        assert config.rope_scaling is None
        assert config.layer_types == PINNED_LAYER_TYPES
        assert config.attention_layer_indices == PINNED_CONFIG["full_attn_idxs"]
        assert len(config.conv_layer_indices) == 10
        assert config.neuron_config is not None

    # transformers >= 5 moves rope_theta into rope_parameters.
    nested = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 500.0}
    assert _src_config(nested).rope_theta == pytest.approx(500.0)

    # The HF default rules for the layer types and the MLP width.
    assert config_module.resolve_layer_types(None, [1], 3) == [
        "conv",
        "full_attention",
        "conv",
    ]
    assert config_module.resolve_layer_types(None, None, 2) == ["full_attention"] * 2
    assert config_module.effective_intermediate_size(12288, False, 1.0, 256) == 12288
    assert config_module.effective_intermediate_size(1000, True, None, 256) == 666


@pytest.mark.parametrize(
    "layer_types, message",
    [(["conv", "mamba"], "not supported"), (["conv"], "num_hidden_layers")],
)
def test_config_refuses_bad_layer_types(layer_types, message):
    bad = {**PINNED_CONFIG, "num_hidden_layers": 2, "layer_types": layer_types}
    with pytest.raises(ValueError, match=message):
        _src_config(bad)


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"conv_bias": True}, "conv_bias"),
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_factory_refuses_unsupported_config(pinned_config_dir, override, message):
    factory_cls = src_package().Lfm2ForCausalLM

    factory_cls._validate_config(load_hf_config(pinned_config_dir), NeuronConfig())

    cfg = copy.deepcopy(load_hf_config(pinned_config_dir))
    for k, v in override.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    factory_cls = src_package().Lfm2ForCausalLM
    hf_config = load_hf_config(pinned_config_dir)

    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))


def test_factory_refuses_unsupported_rope_type():
    factory_cls = src_package().Lfm2ForCausalLM

    bad = dict(PINNED_CONFIG)
    bad["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
    with pytest.raises(ValueError, match="rope_type"):
        factory_cls._validate_config(bad, NeuronConfig())


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, prefix_caching, refused",
    [
        (None, 4096, 9216, False, True),
        ([], 4096, 9216, False, True),
        ([4096], 4096, 9216, False, False),
        (None, 9216, 9216, False, False),
        (None, 128, 128, False, False),
        (None, 128, 128, True, True),
        ([4096], 4096, 9216, True, False),
    ],
)
def test_factory_refuses_prefill_without_segments(
    segments,
    max_num_batched_tokens: int,
    max_model_len: int,
    prefix_caching: bool,
    refused: bool,
):
    factory_cls = src_package().Lfm2ForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=segments)
    args = (neuron_config, max_num_batched_tokens, max_model_len, prefix_caching)
    if refused:
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_cls._validate_prefill_config(*args)
    else:
        factory_cls._validate_prefill_config(*args)


def _engine_config(cache_dtype: str = "auto", prefix_caching: bool = False):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, enable_prefix_caching=prefix_caching
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch, pinned_config_dir):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().Lfm2ForCausalLM
    engine_config = _engine_config()
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().Lfm2ForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=[4096])
    engine_config = _engine_config(cache_dtype)
    if refused:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_engine_config(neuron_config, engine_config)
    else:
        factory_cls._validate_engine_config(neuron_config, engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(neuron_config, None)


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 1 to 16 shard LFM2-1.2B evenly and build."""
    config = _src_config(load_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = src_module("model").Lfm2ForCausalLM(config)
    attn = model.model.layers[PINNED_CONFIG["full_attn_idxs"][0]].self_attn
    conv = model.model.layers[0].conv
    mlp = model.model.layers[0].feed_forward
    q_heads = 32 // tp_size
    kv_heads = max(1, 8 // tp_size)
    assert attn.num_attention_heads_per_rank == q_heads
    assert attn.num_key_value_heads_per_rank == kv_heads
    assert attn.qkv_proj_weight.shape == (2048, (q_heads + 2 * kv_heads) * 64)
    assert conv.in_proj_weight.shape == (2048, 3 * 2048 // tp_size)
    assert conv.conv_weight.shape == (2048 // tp_size, 3)
    assert conv.out_proj_weight.shape == (2048 // tp_size, 2048)
    assert mlp.gate_proj_weight.shape == (2048, PINNED_MLP_WIDTH // tp_size)
    assert model.lm_head.weight.shape == (65536 // tp_size, 2048)


@pytest.mark.parametrize("tp_size", [3, 64])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 3 and 64 do not divide the 32 attention heads."""
    config = _src_config(load_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(
        ValueError, match=f"TP size {tp_size} does not divide the LFM2 num_attention"
    ):
        with torch.device("meta"):
            src_module("model").Lfm2ForCausalLM(config)


def test_tp_size_refused_kv_heads():
    """A TP size that divides the Q heads but not the KV heads stops."""
    check_tp_size = src_module("model").check_tp_size
    config = src_module("config").Lfm2Config(
        num_attention_heads=24, num_key_value_heads=6, hidden_size=1536
    )
    with pytest.raises(ValueError, match="KV heads"):
        check_tp_size(config, 4)
    with pytest.raises(ValueError, match="KV heads"):
        check_tp_size(config, 8)


# =============================================================================
# 5. KV cache declaration
# =============================================================================


def test_kv_spec(monkeypatch, pinned_config_dir):
    """Attention layers get a K/V cache, conv layers a key-only state cache."""
    config = _src_config(load_hf_config(pinned_config_dir))
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").Lfm2ForCausalLM(config)
    layers = model.get_kv_spec().layers
    assert [layer.name for layer in layers] == [
        f"layers.{i}.self_attn" if t == "full_attention" else f"layers.{i}.conv"
        for i, t in enumerate(PINNED_LAYER_TYPES)
    ]
    for layer, layer_type in zip(layers, PINNED_LAYER_TYPES):
        assert layer.dtype == torch.bfloat16
        if layer_type == "full_attention":
            assert (layer.num_kv_heads, layer.head_size, layer.key_only) == (
                8 // DEVICE_TP,
                64,
                False,
            )
        else:
            assert (layer.num_kv_heads, layer.head_size, layer.key_only) == (
                1,
                2048 // DEVICE_TP,
                True,
            )

    # bind_kv_cache gives each layer its caches, and refuses an FP8 cache.
    caches = {
        layer.name: [torch.zeros(2, layer.num_kv_heads, 32, layer.head_size)]
        * (1 if layer.key_only else 2)
        for layer in layers
    }
    model.bind_kv_cache(caches)
    assert model.model.layers[0].conv.state_cache is caches["layers.0.conv"][0]
    assert model.model.layers[2].self_attn.v_cache is caches["layers.2.self_attn"][1]
    caches["layers.0.conv"] = [torch.zeros(2, 1, 32, 1024, dtype=torch.float8_e4m3fn)]
    with pytest.raises(ValueError, match="kv-cache-dtype"):
        model.bind_kv_cache(caches)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


@pytest.mark.parametrize("tied", [True, False])
def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir, tied: bool):
    """Each parameter maps to HF tensors. Each HF tensor is used."""
    from transformers import AutoModelForCausalLM

    hf_config = load_hf_config(pinned_config_dir)
    hf_config.tie_word_embeddings = tied
    config = _src_config(hf_config)
    assert config.tie_word_embeddings is tied

    # The HF model on meta gives the checkpoint tensor names. A tied lm_head is
    # not saved in the checkpoint.
    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(hf_config)
    hf_keys = set(hf_model.state_dict())
    if tied:
        hf_keys.discard("lm_head.weight")

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").Lfm2ForCausalLM(config)
    mappings = model.get_weight_mappings()
    param_names = {name for name, _ in model.named_parameters()}
    assert set(mappings) == param_names, sorted(set(mappings) ^ param_names)[:5]

    used = set()
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == hf_keys, (
        f"not mapped: {sorted(hf_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - hf_keys)[:5]}"
    )
    expected_head = "model.embed_tokens.weight" if tied else "lm_head.weight"
    assert mappings["lm_head.weight"] == expected_head


# =============================================================================
# 7. Short-conv weight loaders
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_short_conv_loader_transform(tp_size: int):
    """The in_proj and conv shards of a rank keep the B, C and x rows of its channels."""
    model_module = src_module("model")

    torch.manual_seed(42)
    hidden, taps = 64, 3
    in_proj = torch.randn(3 * hidden, hidden, dtype=torch.bfloat16)  # HF [3H, H]
    conv = torch.randn(hidden, 1, taps, dtype=torch.bfloat16)  # HF [H, 1, K]
    per_rank = hidden // tp_size
    in_loader = model_module._short_conv_in_proj_loader(hidden, per_rank, tp_size)
    conv_loader = model_module._short_conv_weight_loader(per_rank, tp_size)

    for rank in range(tp_size):
        channels = slice(rank * per_rank, (rank + 1) * per_rank)
        b_rows, c_rows, x_rows = in_proj.chunk(3, dim=0)
        expected = torch.cat(
            [b_rows[channels], c_rows[channels], x_rows[channels]], dim=0
        ).t()
        got = in_loader.load([MockSlice(in_proj)], rank)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        got = conv_loader.load([MockSlice(conv)], rank)
        torch.testing.assert_close(got, conv[channels, 0, :], rtol=0, atol=0)


# =============================================================================
# 8. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().Lfm2ForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = load_hf_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(hf_config, NeuronConfig())
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in params.items() if not torch.isfinite(p.float()).all().item()
        ],
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the HF tensors here, without the src/ loaders.
    hidden = hf_config.hidden_size
    head_dim = hidden // hf_config.num_attention_heads
    q_rows = hf_config.num_attention_heads // ws * head_dim
    kv_rows = hf_config.num_key_value_heads // ws * head_dim
    channels = hidden // ws
    inter = TINY_MLP_WIDTH // ws
    vocab = hf_config.vocab_size // ws
    conv_p = "model.layers.0"
    attn_p = "model.layers.1"
    hf = read_checkpoint_tensors(
        checkpoint,
        [
            f"{conv_p}.conv.in_proj.weight",
            f"{conv_p}.conv.conv.weight",
            f"{conv_p}.conv.out_proj.weight",
            f"{conv_p}.feed_forward.w1.weight",
            f"{conv_p}.feed_forward.w3.weight",
            f"{conv_p}.feed_forward.w2.weight",
            f"{conv_p}.operator_norm.weight",
            f"{conv_p}.ffn_norm.weight",
            f"{attn_p}.self_attn.q_proj.weight",
            f"{attn_p}.self_attn.k_proj.weight",
            f"{attn_p}.self_attn.v_proj.weight",
            f"{attn_p}.self_attn.out_proj.weight",
            f"{attn_p}.self_attn.q_layernorm.weight",
            f"{attn_p}.self_attn.k_layernorm.weight",
            "model.embedding_norm.weight",
            "model.embed_tokens.weight",
        ],
    )

    def rows(w: torch.Tensor, size: int) -> torch.Tensor:
        return w[rank * size : (rank + 1) * size]

    in_proj = hf[f"{conv_p}.conv.in_proj.weight"]
    conv_layer = model.model.layers[0]
    attn_layer = model.model.layers[1]
    expected = {
        "in_proj": torch.cat(
            [rows(chunk, channels) for chunk in in_proj.chunk(3, dim=0)], dim=0
        ).t(),
        "conv": rows(hf[f"{conv_p}.conv.conv.weight"], channels)[:, 0, :],
        "conv_out": hf[f"{conv_p}.conv.out_proj.weight"][
            :, rank * channels : (rank + 1) * channels
        ].t(),
        "gate": rows(hf[f"{conv_p}.feed_forward.w1.weight"], inter).t(),
        "up": rows(hf[f"{conv_p}.feed_forward.w3.weight"], inter).t(),
        "down": hf[f"{conv_p}.feed_forward.w2.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "operator_norm": hf[f"{conv_p}.operator_norm.weight"],
        "ffn_norm": hf[f"{conv_p}.ffn_norm.weight"],
        "qkv": torch.cat(
            [
                rows(hf[f"{attn_p}.self_attn.q_proj.weight"], q_rows),
                rows(hf[f"{attn_p}.self_attn.k_proj.weight"], kv_rows),
                rows(hf[f"{attn_p}.self_attn.v_proj.weight"], kv_rows),
            ],
            dim=0,
        ).t(),
        "o": hf[f"{attn_p}.self_attn.out_proj.weight"][
            :, rank * q_rows : (rank + 1) * q_rows
        ].t(),
        "q_norm": hf[f"{attn_p}.self_attn.q_layernorm.weight"],
        "k_norm": hf[f"{attn_p}.self_attn.k_layernorm.weight"],
        "final_norm": hf["model.embedding_norm.weight"],
        "embed": rows(hf["model.embed_tokens.weight"], vocab),
        # Tied embeddings: the LM head loads the embedding rows.
        "lm_head": rows(hf["model.embed_tokens.weight"], vocab),
    }
    actual = {
        "in_proj": conv_layer.conv.in_proj_weight,
        "conv": conv_layer.conv.conv_weight,
        "conv_out": conv_layer.conv.out_proj_weight,
        "gate": conv_layer.feed_forward.gate_proj_weight,
        "up": conv_layer.feed_forward.up_proj_weight,
        "down": conv_layer.feed_forward.down_proj_weight,
        "operator_norm": conv_layer.operator_norm.weight,
        "ffn_norm": conv_layer.ffn_norm.weight,
        "qkv": attn_layer.self_attn.qkv_proj_weight,
        "o": attn_layer.self_attn.o_proj_weight,
        "q_norm": attn_layer.self_attn.q_layernorm.weight,
        "k_norm": attn_layer.self_attn.k_layernorm.weight,
        "final_norm": model.model.embedding_norm.weight,
        "embed": model.model.embed_tokens.weight,
        "lm_head": model.lm_head.weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(
                f"Rank {rank}: {name} does not match the checkpoint "
                f"({tuple(got.shape)} vs {tuple(want.shape)})."
            )

    return torch.tensor(
        [len(checkpoint_weight_map(checkpoint)), len(model.model.layers), len(params)],
        dtype=torch.int64,
    )


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str, device: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint, device)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str, device: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint, device)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(tiny_checkpoint):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    # 2 conv layers with 8 tensors (2 norms, 3 conv, 3 MLP), 2 attention layers
    # with 11 tensors (2 norms, 4 projections, 2 QK-norms, 3 MLP), the embedding
    # and the final norm. The tied lm_head is not in the checkpoint.
    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    num_keys = 2 * 8 + 2 * 11 + 2
    # The fused QKV parameter takes 3 checkpoint tensors, so an attention layer
    # has 9 parameters. The LM head is a parameter of its own.
    num_params = 2 * 8 + 2 * 9 + 3
    assert len(counts) == TINY_TP
    for rank_counts in counts:
        assert rank_counts.tolist() == [num_keys, num_layers, num_params]
