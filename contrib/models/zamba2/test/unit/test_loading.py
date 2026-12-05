# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Zamba2 registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model. The factory is neither
   attention-free nor hybrid for vLLM, because the Mamba2 state lives in
   paged cache blocks.
2. ``test_config_parse``: the ``Zamba2Config`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON).
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the engine settings that the cache layout cannot serve.
4. ``test_required_block_size``: the smallest block that holds the state of
   one request, at each TP degree of the 7B geometry.
5. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the heads build with the expected shard shapes; other TP sizes stop
   with a clear error.
6. ``test_kv_spec`` and ``test_bind_kv_cache_checks_the_block_shape``: one
   paged cache with the attention layout for each attention and each mixer.
7. ``test_checkpoint_mapping_coverage``: each model parameter maps to tensors
   that the checkpoint has, and the mappings use each tensor of the indexed
   checkpoint (tiny checkpoint), or the 786 tensors that the index of the
   pinned 7B revision lists.
8. ``test_*_loader_transform``: the loaders of the attention, the MLP and the
   mixer rebuild the shard of each rank (mock slices).
9. ``test_checkpoint_reader_reads_indexed_shards``: the reader skips the
   shard set that the index does not name.
10. ``test_full_model_load``: a TP 2 CPU load of the tiny random-weight
    checkpoint through ``load_weights``, checked against the tensors that the
    test reads from the indexed safetensors files.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zamba2/test/unit/test_loading.py -v
"""

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from zamba2_test_utils import (
    ARCHITECTURE,
    BLOCK_SIZE,
    DEVICE_TP,
    INDEX_NAME,
    PINNED_CONFIG,
    TINY_OVERRIDES,
    TINY_TP,
    checkpoint_tensors,
    make_tiny_checkpoint,
    write_pinned_config,
)

COLLECT_TIMEOUT_S = 1800.0
HYBRID_IDS = PINNED_CONFIG["hybrid_layer_ids"]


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
    """Give the model code and its parallel layers the same TP size and rank.

    The model and the factory read the TP geometry from ``get_tp_group``. The
    embedding and the LM head read the size and rank of their process group
    through ``torch.distributed``; the fake below answers for those modules
    only, so all of them see ``world_size`` without a process group.
    """
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding
    import vllm_neuron.nn.rpl as rpl

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    monkeypatch.setattr(src_module("factory"), "_tp_size", lambda: world_size)
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
    )
    for module in (cpl, embedding, rpl):
        monkeypatch.setattr(module, "dist", fake_dist)


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _build_model(directory: str, tp_size: int, monkeypatch, rank: int = 0):
    _patch_tp_group(monkeypatch, tp_size, rank)
    with torch.device("meta"):
        return src_package().Zamba2ForCausalLM.from_configs(
            _hf_config(directory), NeuronConfig()
        )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("zamba2_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_zamba2")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import is_attention_free, is_hybrid
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().Zamba2ForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "zamba2_neuron.factory:Zamba2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'zamba2_neuron = "zamba2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"zamba2_neuron" = "src"}' in pyproject
    assert '"zamba2_neuron.kernels"' in pyproject

    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    # The state is in paged cache blocks (LayerSpec), so vLLM must plan an
    # ordinary paged cache: the class declares no attention-free or hybrid
    # interface.
    assert not is_attention_free(factory_cls)
    assert not is_hybrid(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The Zamba2Config of the pinned config.json has the real geometry."""
    config_cls = src_module("config").Zamba2Config
    from_hf = config_cls.from_configs(_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == 32000
        assert config.hidden_size == 3584
        assert config.intermediate_size == 14336
        assert config.num_hidden_layers == 81
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 32
        assert config.attention_head_dim == 224
        assert config.attention_hidden_size == 7168
        assert config.hybrid_layer_ids == HYBRID_IDS
        assert config.num_mem_blocks == 2
        assert config.adapter_rank == 128
        assert config.n_mamba_heads == 112
        assert config.mamba_headdim == 64
        assert config.mamba_d_state == 64
        assert config.mamba_ngroups == 2
        assert config.mamba_d_conv == 4
        assert config.mamba_intermediate_size == 7168
        assert config.rope_theta == 10000.0
        assert config.rms_norm_eps == 1e-5
        assert config.time_step_min == 0.001
        assert config.use_mem_rope is True
        assert config.hidden_act == "gelu"
        # config.json has no dtype key; the model serves BF16.
        assert config.torch_dtype == torch.bfloat16
    # config.json has no tie_word_embeddings key. The HF default ties them,
    # and the indexed checkpoint has no lm_head.weight.
    assert from_hf.tie_word_embeddings is True


# =============================================================================
# 3. Factory refusals
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"dtype": torch.float16}, "supports bfloat16 only"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
        ({"use_shared_attention_adapter": True}, "use_shared_attention_adapter"),
        ({"use_shared_mlp_adapter": False}, "use_shared_mlp_adapter is false"),
        ({"add_bias_linear": True}, "add_bias_linear is true"),
        ({"use_conv_bias": False}, "use_conv_bias is false"),
        ({"use_mem_rope": False}, "use_mem_rope is false"),
        ({"use_long_context": True}, "use_long_context is true"),
        ({"hidden_act": "silu"}, "hidden_act 'silu' is not supported"),
        ({"hybrid_layer_ids": []}, "hybrid_layer_ids is empty"),
    ],
)
def test_factory_refuses_unsupported_config(
    monkeypatch, pinned_config_dir, override, message
):
    hf_config = _hf_config(pinned_config_dir)
    for key, value in override.items():
        setattr(hf_config, key, value)
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with pytest.raises(ValueError, match=message):
        src_package().Zamba2ForCausalLM.from_configs(hf_config, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(monkeypatch, pinned_config_dir):
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with pytest.raises(ValueError, match="quantization 'fp8'"):
        src_package().Zamba2ForCausalLM.from_configs(
            _hf_config(pinned_config_dir), neuron_config
        )


def _engine_config(
    block_size: int = BLOCK_SIZE,
    cache_dtype: str = "auto",
    prefix_caching: bool = False,
    speculative: bool = False,
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
    revision: str | None = None,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype=cache_dtype,
            enable_prefix_caching=prefix_caching,
        ),
        model_config=SimpleNamespace(max_model_len=max_model_len, revision=revision),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        speculative_config=object() if speculative else None,
    )


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(block_size=32), "Pass --block-size 64"),
        (_engine_config(cache_dtype="fp8"), "Remove --kv-cache-dtype"),
        (_engine_config(prefix_caching=True), "--no-enable-prefix-caching"),
        (_engine_config(speculative=True), "speculative decoding"),
        (
            _engine_config(max_num_batched_tokens=1024),
            "Set max_num_batched_tokens to max_model_len",
        ),
    ],
)
def test_factory_refuses_engine_config(monkeypatch, pinned_config_dir, engine, message):
    """The factory reads the engine config and refuses what the cache cannot serve."""
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    with pytest.raises(ValueError, match=message):
        _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16"])
def test_factory_accepts_engine_config(monkeypatch, pinned_config_dir, cache_dtype):
    """The tested engine settings build the model and pass the revision on."""
    engine = _engine_config(cache_dtype=cache_dtype, revision="abc")
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    assert type(model) is src_module("model").Zamba2ForCausalLM
    assert model.config.torch_dtype == torch.bfloat16
    assert model.checkpoint_revision == "abc"


# =============================================================================
# 4. Block size
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, ssm, conv",
    [(1, 458752, 22272), (2, 229376, 11136), (8, 57344, 3072), (16, 28672, 1728)],
)
def test_required_block_size(pinned_config_dir, tp_size, ssm, conv):
    """The state of one request and rank fits a 64-token block at each TP.

    The SSM state has ``112 / TP`` heads of ``64 x 64``. The conv state has
    ``(7168 / TP + 2 * groups * 64) x 3`` values. A K block holds
    ``32 / TP`` heads of ``block_size x 256``.
    """
    factory = src_package().Zamba2ForCausalLM
    state_cache = src_module("state_cache")
    hf_config = _hf_config(pinned_config_dir)
    assert factory.state_cells(hf_config, tp_size) == (ssm, conv)
    assert factory.required_block_size(hf_config, tp_size) == 64
    heads = 32 // tp_size
    assert state_cache.state_fits(ssm, conv, heads, 64, 256)
    assert not state_cache.state_fits(ssm, conv, heads, 32, 256)


# =============================================================================
# 5. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """Each rank holds its share of the heads, channels and vocabulary."""
    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    assert len(model.model.layers) == 81
    hybrid = [i for i, layer in enumerate(model.model.layers) if hasattr(layer, "mlp")]
    assert hybrid == HYBRID_IDS

    heads = 112 // tp_size
    inner = 64 * heads
    groups = max(1, 2 // tp_size)
    conv = inner + 2 * groups * 64
    in_width = 2 * inner + 2 * groups * 64 + heads
    mixer = model.model.layers[0].mamba
    assert mixer.heads_per_rank == heads
    assert mixer.local_groups == groups
    assert tuple(mixer.in_proj_weight.shape) == (3584, -(-in_width // 128) * 128)
    assert tuple(mixer.conv_weight.shape) == (conv, 4)
    assert tuple(mixer.conv_bias.shape) == (conv,)
    for name in ("A_log", "D", "dt_bias"):
        param = getattr(mixer, name)
        assert tuple(param.shape) == (heads,)
        assert param.dtype == torch.float32
    assert tuple(mixer.norm_weight.shape) == (inner,)
    assert tuple(mixer.out_proj_weight.shape) == (-(-inner // 128) * 128, 3584)

    layer = model.model.layers[6]
    attn = layer.self_attn
    q_heads = 32 // tp_size
    assert tuple(attn.qkv_proj_weight.shape) == (7168, 3 * q_heads * 256)
    assert tuple(attn.o_proj_weight.shape) == (q_heads * 256, 3584)
    assert tuple(layer.mlp.gate_proj_weight.shape) == (3584, 14336 // tp_size)
    assert tuple(layer.mlp.down_proj_weight.shape) == (14336 // tp_size, 3584)
    assert tuple(layer.shared_input_layernorm.weight.shape) == (7168,)
    assert tuple(model.model.embed_tokens.weight.shape) == (32000 // tp_size, 3584)
    assert tuple(model.lm_head.weight.shape) == (32000 // tp_size, 3584)


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (3, "num_attention_heads \\(32\\) is not divisible"),
        (32, "n_mamba_heads \\(112\\) is not divisible"),
    ],
)
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int, message):
    with pytest.raises(ValueError, match=message):
        _build_model(pinned_config_dir, tp_size, monkeypatch)


# =============================================================================
# 6. KV spec
# =============================================================================


@pytest.mark.parametrize("tp_size", [8, 16])
def test_kv_spec(monkeypatch, pinned_config_dir, tp_size: int):
    """One paged cache with the attention layout for each attention and mixer."""
    from vllm_neuron.model.kv_cache import LayerSpec

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    spec = model.get_kv_spec()
    expected = []
    for i in range(81):
        if i in HYBRID_IDS:
            expected.append(f"layers.{i}.self_attn")
        expected.append(f"layers.{i}.mamba")
    assert [layer.name for layer in spec.layers] == expected
    assert len(spec.layers) == 94
    for layer in spec.layers:
        assert type(layer) is LayerSpec
        assert layer.num_kv_heads == 32 // tp_size
        assert layer.head_size == 256
        assert layer.dtype == torch.bfloat16
        assert layer.sliding_window_size is None
        assert layer.key_only is False


def test_bind_kv_cache_checks_the_block_shape(monkeypatch, pinned_config_dir):
    """bind_kv_cache binds [blocks, 4, 64, 256] BF16 caches and refuses others."""
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    names = [layer.name for layer in model.get_kv_spec().layers]

    def caches(heads: int, head_size: int = 256, block_size: int = BLOCK_SIZE):
        shape = (3, heads, block_size, head_size)
        return {n: [torch.zeros(shape, dtype=torch.bfloat16)] * 2 for n in names}

    with pytest.raises(ValueError, match="Zamba2 needs"):
        model.bind_kv_cache(caches(8))
    with pytest.raises(ValueError, match="Zamba2 needs"):
        model.bind_kv_cache(caches(4, 128))
    with pytest.raises(ValueError, match="Pass --block-size 64"):
        model.bind_kv_cache(caches(4, block_size=32))
    with pytest.raises(RuntimeError, match="is missing"):
        model.bind_kv_cache({})
    bound = caches(4)
    model.bind_kv_cache(bound)
    layer = model.model.layers[6]
    assert layer.self_attn.k_cache is bound["layers.6.self_attn"][0]
    assert layer.self_attn.v_cache is bound["layers.6.self_attn"][1]
    assert layer.mamba.k_cache is bound["layers.6.mamba"][0]
    assert model.model.layers[5].mamba.v_cache is bound["layers.5.mamba"][1]


# =============================================================================
# 7. Checkpoint mappings
# =============================================================================


def _flat_keys(mappings: dict) -> set[str]:
    keys = set()
    for value in mappings.values():
        keys.update([value] if isinstance(value, str) else value)
    return keys


def test_checkpoint_mapping_coverage_tiny(monkeypatch, tiny_checkpoint):
    """Each parameter maps to indexed tensors, and each indexed tensor is used."""
    import json

    with open(os.path.join(tiny_checkpoint, INDEX_NAME)) as f:
        indexed = set(json.load(f)["weight_map"])
    model = _build_model(tiny_checkpoint, TINY_TP, monkeypatch)
    mappings = model.weight_mappings(indexed)
    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params
    assert _flat_keys(mappings) == indexed
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"


def test_checkpoint_mapping_coverage_7b(monkeypatch, pinned_config_dir):
    """The 7B mappings use the 786 tensors of the pinned index.

    The index lists, for each of the 81 layers, the 8 mixer tensors and one
    norm; for each of the 13 hybrid layers one ``linear``; the 21 tensors of
    each of the two shared blocks (under layers 6 and 11), 13 of them adapter
    tensors; and the embedding and the final norm.
    """
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    keys = _flat_keys(model.weight_mappings(set()))
    assert len(keys) == 81 * 9 + 13 + 2 * 21 + 2 == 786
    shared = {k for k in keys if ".shared_transformer." in k}
    assert {k.split(".")[2] for k in shared} == {"6", "11"}
    adapters = {k for k in shared if "adapter_list" in k}
    assert {int(k.split(".")[6]) for k in adapters} == set(range(13))
    # Adapter j lives in the block of hybrid layer j % 2.
    for k in adapters:
        j = int(k.split(".")[6])
        assert k.startswith(f"model.layers.{HYBRID_IDS[j % 2]}.")


def test_untied_mapping_when_the_checkpoint_has_an_lm_head(
    monkeypatch, pinned_config_dir
):
    """An untied config reads lm_head.weight only when the checkpoint has it."""
    hf_config = _hf_config(pinned_config_dir)
    hf_config.tie_word_embeddings = False
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_package().Zamba2ForCausalLM.from_configs(hf_config, NeuronConfig())
    assert model.weight_mappings({"x"})["lm_head.weight"] == "model.embed_tokens.weight"
    assert model.weight_mappings({"lm_head.weight"})["lm_head.weight"] == (
        "lm_head.weight"
    )


# =============================================================================
# 8. Loader transforms
# =============================================================================


def _loader(param):
    from vllm_neuron.utils.weight_loader import get_weight_loader

    return get_weight_loader(param)


@pytest.mark.parametrize("tp_size", [8, 16])
def test_attention_loader_transform(monkeypatch, pinned_config_dir, tp_size):
    """Rank r gets its heads, each padded from 224 to 256 in two halves."""
    q_heads = 32 // tp_size
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(32 * 224, 8, generator=gen)
    k = torch.randn(32 * 224, 8, generator=gen)
    v = torch.randn(32 * 224, 8, generator=gen)
    o = torch.randn(8, 32 * 224, generator=gen)
    for rank in (0, tp_size - 1):
        with monkeypatch.context() as m:
            model = _build_model(pinned_config_dir, tp_size, m, rank=rank)
        attn = model.model.layers[6].self_attn
        qkv = _loader(attn.qkv_proj_weight).load(
            [MockSlice(q), MockSlice(k), MockSlice(v)], rank
        )
        assert tuple(qkv.shape) == (8, 3 * q_heads * 256)
        heads = qkv.t().reshape(3, q_heads, 256, 8)
        for which, full in enumerate((q, k, v)):
            for h in range(q_heads):
                src = full.reshape(32, 224, 8)[rank * q_heads + h]
                got = heads[which, h]
                assert torch.equal(got[0:112], src[0:112])
                assert torch.equal(got[128:240], src[112:224])
                assert not got[112:128].any() and not got[240:256].any()
        o_shard = _loader(attn.o_proj_weight).load([MockSlice(o)], rank)
        assert tuple(o_shard.shape) == (q_heads * 256, 8)
        rows = o_shard.reshape(q_heads, 256, 8)
        src = o[:, rank * q_heads * 224 : (rank + 1) * q_heads * 224].t()
        src = src.reshape(q_heads, 224, 8)
        assert torch.equal(rows[:, 0:112], src[:, 0:112])
        assert torch.equal(rows[:, 128:240], src[:, 112:224])


def test_mlp_loader_folds_adapter_and_linear(monkeypatch, pinned_config_dir):
    """Gate and up include the adapter; down includes the per-layer linear."""
    H, inter, r = 3584, 14336, 16
    tp_size, rank = 8, 3
    i_r = inter // tp_size
    gen = torch.Generator().manual_seed(1)
    gate_up = torch.randn(2 * inter, 4, generator=gen)
    a0 = torch.randn(r, 4, generator=gen)
    a1 = torch.randn(2 * inter, r, generator=gen)
    down = torch.randn(4, inter, generator=gen)
    linear = torch.randn(4, 4, generator=gen)
    model = _build_model(pinned_config_dir, tp_size, monkeypatch, rank=rank)
    mlp = model.model.layers[6].mlp
    slices = [MockSlice(gate_up), MockSlice(a0), MockSlice(a1)]
    folded = gate_up + a1 @ a0  # [2I, 4]
    gate = _loader(mlp.gate_proj_weight).load(slices, rank)
    up = _loader(mlp.up_proj_weight).load(slices, rank)
    rows = slice(rank * i_r, (rank + 1) * i_r)
    torch.testing.assert_close(gate, folded[:inter][rows].t())
    torch.testing.assert_close(up, folded[inter:][rows].t())
    d = _loader(mlp.down_proj_weight).load([MockSlice(down), MockSlice(linear)], rank)
    torch.testing.assert_close(d, (linear @ down[:, rows]).t())
    assert H == mlp.hidden_size


@pytest.mark.parametrize("tp_size, rank", [(1, 0), (8, 5), (16, 9)])
def test_mixer_loader_transform(monkeypatch, pinned_config_dir, tp_size, rank):
    """Rank r gets [gate_r | x_r | B_g | C_g | dt_r] of in_proj, and the conv rows."""
    inner, ng, N, nh = 7168, 2, 64, 112
    heads = nh // tp_size
    i_r = heads * 64
    groups = max(1, ng // tp_size)
    g0 = rank // (tp_size // ng) if tp_size >= ng else rank * groups
    width = 2 * inner + 2 * ng * N + nh
    in_proj = torch.arange(width, dtype=torch.float32).view(width, 1).expand(width, 2)
    conv_dim = inner + 2 * ng * N
    conv_w = torch.arange(conv_dim * 4, dtype=torch.float32).view(conv_dim, 1, 4)
    model = _build_model(pinned_config_dir, tp_size, monkeypatch, rank=rank)
    mixer = model.model.layers[0].mamba
    got = _loader(mixer.in_proj_weight).load([MockSlice(in_proj)], rank)[0]
    bc = groups * N
    expected = torch.cat(
        [
            torch.arange(rank * i_r, (rank + 1) * i_r),
            torch.arange(inner + rank * i_r, inner + (rank + 1) * i_r),
            torch.arange(2 * inner + g0 * N, 2 * inner + g0 * N + bc),
            torch.arange(2 * inner + ng * N + g0 * N, 2 * inner + ng * N + g0 * N + bc),
            torch.arange(
                2 * inner + 2 * ng * N + rank * heads,
                2 * inner + 2 * ng * N + (rank + 1) * heads,
            ),
        ]
    ).float()
    assert torch.equal(got[: expected.numel()], expected)
    assert not got[expected.numel() :].any()
    conv = _loader(mixer.conv_weight).load([MockSlice(conv_w)], rank)
    rows = torch.cat(
        [
            torch.arange(rank * i_r, (rank + 1) * i_r),
            torch.arange(inner + g0 * N, inner + g0 * N + bc),
            torch.arange(inner + ng * N + g0 * N, inner + ng * N + g0 * N + bc),
        ]
    )
    assert torch.equal(conv, conv_w[rows, 0])


# =============================================================================
# 9. Checkpoint reader
# =============================================================================


def test_checkpoint_reader_reads_indexed_shards(tiny_checkpoint, tmp_path):
    """The reader skips the second shard set, and refuses a missing shard."""
    import json
    import shutil

    reader_cls = src_module("checkpoint").IndexedSafetensorsCheckpoint
    with open(os.path.join(tiny_checkpoint, INDEX_NAME)) as f:
        weight_map = json.load(f)["weight_map"]
    shards = sorted(set(weight_map.values()))
    files = sorted(f for f in os.listdir(tiny_checkpoint) if f.endswith(".safetensors"))
    assert len(files) == len(shards) + 1

    reader = reader_cls(tiny_checkpoint)
    assert reader.get_num_files() == len(shards)
    assert reader.get_tensor_names() == set(weight_map)
    assert "lm_head.weight" not in reader.get_tensor_names()

    broken = tmp_path / "broken"
    shutil.copytree(tiny_checkpoint, broken)
    os.remove(broken / shards[0])
    with pytest.raises(FileNotFoundError, match=shards[0]):
        reader_cls(str(broken))


# =============================================================================
# 10. Full load at TP 2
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
    from transformers import AutoConfig

    from _local_src import src_package as package

    with torch.device("meta"):
        model = package().Zamba2ForCausalLM.from_configs(
            AutoConfig.from_pretrained(checkpoint),
            NeuronConfig(on_device_sampling_config=None),
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    assert dist.get_world_size() == TINY_TP
    return _LoadReport(model)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(monkeypatch, tiny_checkpoint):
    """Each rank holds its shard of every indexed tensor, folded and padded."""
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
    assert "lm_head.weight" not in ckpt
    hidden = TINY_OVERRIDES["hidden_size"]
    vocab = TINY_OVERRIDES["vocab_size"] // TINY_TP
    heads = TINY_OVERRIDES["n_mamba_heads"] // TINY_TP
    i_r = heads * TINY_OVERRIDES["mamba_headdim"]
    inter = TINY_OVERRIDES["intermediate_size"] // TINY_TP
    bf16 = torch.bfloat16
    for rank, params in enumerate(reports):
        emb = ckpt["model.embed_tokens.weight"]
        rows = slice(rank * vocab, (rank + 1) * vocab)
        assert torch.equal(params["model.embed_tokens.weight"], emb[rows])
        assert torch.equal(params["lm_head.weight"], emb[rows])
        for i in range(TINY_OVERRIDES["num_hidden_layers"]):
            p = f"model.layers.{i}"
            hybrid = TINY_OVERRIDES["layers_block_type"][i] == "hybrid"
            m = f"{p}.mamba_decoder.mamba" if hybrid else f"{p}.mamba"
            heads_r = slice(rank * heads, (rank + 1) * heads)
            for name, key in (("A_log", "A_log"), ("D", "D"), ("dt_bias", "dt_bias")):
                got = params[f"{p}.mamba.{name}"]
                assert got.dtype == torch.float32
                assert torch.equal(got, ckpt[f"{m}.{key}"][heads_r].float())
            assert torch.equal(
                params[f"{p}.mamba.norm_weight"],
                ckpt[f"{m}.norm.weight"][rank * i_r : (rank + 1) * i_r],
            )
            out = ckpt[f"{m}.out_proj.weight"][:, rank * i_r : (rank + 1) * i_r].t()
            got_out = params[f"{p}.mamba.out_proj_weight"]
            assert torch.equal(got_out[: out.shape[0]], out)
            if not hybrid:
                assert torch.equal(
                    params[f"{p}.input_layernorm.weight"],
                    ckpt[f"{p}.input_layernorm.weight"],
                )
                continue
            j = [
                k
                for k, t in enumerate(TINY_OVERRIDES["layers_block_type"])
                if t == "hybrid"
            ].index(i)
            src = f"model.layers.{[1, 3][j % 2]}.shared_transformer"
            ff = f"{src}.feed_forward"
            ad = f"{ff}.gate_up_proj_adapter_list.{j}"
            folded = ckpt[f"{ff}.gate_up_proj.weight"].float() + (
                ckpt[f"{ad}.1.weight"].float() @ ckpt[f"{ad}.0.weight"].float()
            )
            cols = slice(rank * inter, (rank + 1) * inter)
            full = TINY_OVERRIDES["intermediate_size"]
            assert torch.equal(
                params[f"{p}.mlp.gate_proj_weight"], folded[:full][cols].t().to(bf16)
            )
            assert torch.equal(
                params[f"{p}.mlp.up_proj_weight"], folded[full:][cols].t().to(bf16)
            )
            down = ckpt[f"{p}.linear.weight"].float() @ (
                ckpt[f"{ff}.down_proj.weight"][:, cols].float()
            )
            assert torch.equal(params[f"{p}.mlp.down_proj_weight"], down.t().to(bf16))
            assert torch.equal(
                params[f"{p}.shared_input_layernorm.weight"],
                ckpt[f"{src}.input_layernorm.weight"],
            )
            assert torch.equal(
                params[f"{p}.mamba_input_layernorm.weight"],
                ckpt[f"{p}.mamba_decoder.input_layernorm.weight"],
            )
            assert tuple(params[f"{p}.self_attn.qkv_proj_weight"].shape) == (
                2 * hidden,
                3 * 256,
            )
        assert torch.equal(
            params["model.final_layernorm.weight"], ckpt["model.final_layernorm.weight"]
        )
