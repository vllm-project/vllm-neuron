# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FlexOlmo registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the lazy ``"module:Class"``
   form, and the factory satisfies vLLM's model protocol for a text
   generation model.
2. ``test_config_parse``: the ``FlexOlmoConfig`` of the pinned
   ``config.json``, read through transformers, as raw JSON, and in the
   transformers 5 ``rope_parameters`` layout.
3. ``test_factory_*``: the factory accepts the pinned config and refuses the
   options that this implementation does not have, the TP sizes it does not
   support, a quantized KV cache, a model dtype other than BF16, and a prefill
   in more than one step without segmented prefill. It reads those engine
   settings from the vLLM config when the model runner builds it.
4. ``test_tp_size_*``: the TP sizes that divide the heads and the expert
   intermediate dim build. Other TP sizes stop with a clear error.
5. ``test_weight_mappings_cover_checkpoint``: the weight mappings use each of
   the 963 tensors of the published checkpoint exactly once.
6. ``test_layer_loaders_shard_and_pad``: the weight loaders of one decoder
   layer give the hand-sliced TP shard of each rank, with the zero pad of the
   expert intermediate dim.
7. ``test_prefill_kv_write_padding_slots``: a prefill whose slot mapping ends
   in padding slots (-1) writes the null block and leaves the other blocks
   unchanged.
8. Small helpers: the padded intermediate size, the router kernel predicate,
   the decode K/V reshape, and the FP32 sums of the TP partial outputs.
9. ``test_integration_test_matches_readme``: the integration test and the
   README pin the same checkpoint revision, TP and LNC.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/flex_olmo/test/unit/test_loading.py -v
"""

import copy
import inspect
import json
import os
import tomllib
from types import SimpleNamespace

import pytest
import torch
from flex_olmo_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_ENV,
    CHECKPOINT_TENSOR_COUNT,
    DEVICE_LNC,
    DEVICE_TP,
    FLEXOLMO_7X7B_DIMS,
    HF_REVISION,
    MODEL_ID,
    PINNED_CONFIG,
    TINY_DIMS,
    TINY_GQA_DIMS,
    TensorSlice,
    checkpoint_keys,
    layer_weight_mappings,
    load_params,
    make_layer_checkpoint,
    model_weight_mappings,
)

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package

_FOLDER = os.path.join(os.path.dirname(__file__), "..", "..")


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    directory = str(tmp_path_factory.mktemp("flex_olmo_config"))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f)
    return directory


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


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

    factory_cls = src_package().FlexOlmoForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # register() passes the lazy "<package>.factory:<class>" string. The
    # package name comes from pyproject.toml.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    plugin.register()
    assert calls == [(ARCHITECTURE, "flex_olmo_neuron.factory:FlexOlmoForCausalLM")] * 2

    with open(os.path.join(_FOLDER, "pyproject.toml"), "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"flex_olmo_neuron": "flex_olmo_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"flex_olmo_neuron": "src"}

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


def test_registry_resolves_the_factory():
    """The registration replaces vLLM's own entry for the architecture.

    vLLM registers ``FlexOlmoForCausalLM`` as its Transformers backend class.
    After the registration, vLLM's ``ModelRegistry`` loads the factory.
    """
    from vllm import ModelRegistry
    from vllm.model_executor.models import registry

    assert registry._TRANSFORMERS_SUPPORTED_MODELS[ARCHITECTURE] == (
        "transformers",
        "TransformersMoEForCausalLM",
    )
    factory_cls = src_package().FlexOlmoForCausalLM
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ARCHITECTURE in ModelRegistry.get_supported_archs()
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is factory_cls


# =============================================================================
# 2. Config
# =============================================================================

_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "max_position_embeddings",
    "rms_norm_eps",
    "num_experts",
    "num_experts_per_tok",
    "norm_topk_prob",
    "tie_word_embeddings",
    "attention_bias",
)


def test_config_parse(pinned_config_dir):
    """The FlexOlmoConfig of the pinned config.json has the real geometry."""
    config_cls = src_module("config").FlexOlmoConfig

    from_hf = config_cls.from_configs(_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == 128
        assert config.rope_theta == PINNED_CONFIG["rope_theta"]
        assert config.rope_scaling is None
        # Outside an engine the checkpoint dtype (FP32) stays. In the engine
        # the dtype of vLLM (--dtype bfloat16) replaces it.
        assert config.torch_dtype == torch.float32
        assert config.neuron_config is not None

    # transformers >= 5 moves rope_theta into rope_parameters.
    nested = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 1000.0}
    assert config_cls.from_configs(nested).rope_theta == 1000.0


def test_config_takes_the_engine_dtype(monkeypatch):
    """Inside an engine, the model dtype is the dtype that vLLM selected."""
    import vllm.config

    config_cls = src_module("config").FlexOlmoConfig
    engine_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    assert config_cls.from_configs(PINNED_CONFIG).torch_dtype == torch.bfloat16


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_accepts_pinned_config(pinned_config_dir):
    factory_cls = src_package().FlexOlmoForCausalLM
    factory_cls._validate_config(_hf_config(pinned_config_dir), NeuronConfig())
    factory_cls._validate_config(PINNED_CONFIG, None)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"num_experts_per_tok": 5}, "routing"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    factory_cls = src_package().FlexOlmoForCausalLM
    bad = dict(copy.deepcopy(PINNED_CONFIG), **override)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(bad, NeuronConfig())


def test_factory_accepts_renormalized_routing():
    """top_k below the expert count is exact when the top-k weights renormalize."""
    factory_cls = src_package().FlexOlmoForCausalLM
    renorm = dict(PINNED_CONFIG, num_experts_per_tok=5, norm_topk_prob=True)
    factory_cls._validate_config(renorm, None)


def test_factory_refuses_neuron_config_quantization():
    factory_cls = src_package().FlexOlmoForCausalLM
    factory_cls._validate_config(PINNED_CONFIG, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(PINNED_CONFIG, NeuronConfig(quantization="fp8"))


def _engine_config(
    tp: int = DEVICE_TP,
    cache_dtype: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    max_num_batched_tokens: int = 4096,
    max_model_len: int = 4096,
):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(dtype=dtype, max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )


@pytest.mark.parametrize("tp, ok", [(1, True), (8, True), (16, True), (6, False)])
def test_factory_tp_size(tp: int, ok: bool):
    factory_cls = src_package().FlexOlmoForCausalLM
    engine_config = _engine_config(tp=tp)
    if ok:
        factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    else:
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            factory_cls._validate_engine_config(NeuronConfig(), engine_config)


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().FlexOlmoForCausalLM
    engine_config = _engine_config(cache_dtype=cache_dtype)
    if refused:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    else:
        factory_cls._validate_engine_config(NeuronConfig(), engine_config)


def test_factory_refuses_non_bf16_model_dtype():
    factory_cls = src_package().FlexOlmoForCausalLM
    with pytest.raises(ValueError, match="bfloat16"):
        factory_cls._validate_engine_config(
            NeuronConfig(), _engine_config(dtype=torch.float32)
        )


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 2048, 4096, True),
        ([], 2048, 4096, True),
        ([2048], 2048, 4096, False),
        (None, 4096, 4096, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().FlexOlmoForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=segments)
    engine_config = _engine_config(
        max_num_batched_tokens=max_num_batched_tokens, max_model_len=max_model_len
    )
    if refused:
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_cls._validate_engine_config(neuron_config, engine_config)
    else:
        factory_cls._validate_engine_config(neuron_config, engine_config)


def test_factory_reads_the_engine_config(monkeypatch):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().FlexOlmoForCausalLM
    engine_config = _engine_config(max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(PINNED_CONFIG, NeuronConfig())


# =============================================================================
# 4. TP sizes (model build on the meta device)
# =============================================================================


def _build_meta_layer(monkeypatch, dims, tp: int, rank: int = 0, layer_idx: int = 0):
    """Build a decoder layer on the meta device with a fake TP group."""
    config_cls = src_module("config").FlexOlmoConfig
    layer_cls = src_module("model").FlexOlmoDecoderLayer
    _patch_tp_group(monkeypatch, tp, rank)
    config = config_cls.from_configs(dims.config_dict(layer_idx + 1))
    with torch.device("meta"):
        return layer_cls(config, layer_idx=layer_idx)


@pytest.mark.parametrize(
    "tp, heads_per_rank, inter_pad",
    [(8, 4, 1408), (16, 2, 768), (4, 8, 2816), (1, 32, 11008)],
)
def test_tp_size_checks(monkeypatch, tp: int, heads_per_rank: int, inter_pad: int):
    """The FlexOlmo-7x7B-1T geometry builds at the TP sizes the factory accepts."""
    layer = _build_meta_layer(monkeypatch, FLEXOLMO_7X7B_DIMS, tp)
    attn, moe = layer.self_attn, layer.mlp
    assert attn.num_attention_heads_per_rank == heads_per_rank
    assert attn.num_key_value_heads_per_rank == heads_per_rank
    assert moe.intermediate_size_per_rank == inter_pad
    assert tuple(moe.gate_up_proj_weight.shape) == (7, 4096, 2 * inter_pad)
    assert tuple(moe.down_proj_weight.shape) == (7, inter_pad, 4096)
    assert moe.router_weight.dtype == torch.float32


@pytest.mark.parametrize("tp", [3, 6])
def test_tp_size_refused(monkeypatch, tp: int):
    with pytest.raises(ValueError, match="TP degree"):
        _build_meta_layer(monkeypatch, FLEXOLMO_7X7B_DIMS, tp)


def test_padded_intermediate_size():
    pad = src_module("model").padded_intermediate_size_per_rank
    # 11008 / 8 = 1376 -> 1408. 11008 / 16 = 688 -> 768. 448 / 2 = 224 -> 256.
    assert pad(11008, 8) == 1408
    assert pad(11008, 16) == 768
    assert pad(448, 2) == 256


# =============================================================================
# 5. Checkpoint mappings and weight loaders
# =============================================================================


def test_weight_mappings_cover_checkpoint():
    """The mappings use each of the 963 checkpoint tensors exactly once."""
    mappings = model_weight_mappings(7, 32)
    used = []
    for keys in mappings.values():
        used.extend(keys if isinstance(keys, list) else [keys])
    assert len(used) == len(set(used))
    assert set(used) == set(checkpoint_keys(7, 32))
    assert len(used) == CHECKPOINT_TENSOR_COUNT


def test_mappings_cover_model_parameters(monkeypatch):
    """Each parameter of a (meta) 2-layer model has a mapping."""
    config_cls = src_module("config").FlexOlmoConfig
    model_cls = src_module("model").FlexOlmoForCausalLM
    _patch_tp_group(monkeypatch, 2)
    config = config_cls.from_configs(TINY_DIMS.config_dict(2))
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.get_weight_mappings()
    assert set(mappings) == {name for name, _ in model.named_parameters()}


def _expected_layer_params(ckpt: dict, dims, tp: int, rank: int, i_pad: int) -> dict:
    """Slice the checkpoint tensors by hand for one rank. Return FP32 tensors."""
    p = "model.layers.0."
    q = dims.num_attention_heads * dims.head_dim // tp
    kv = dims.num_key_value_heads * dims.head_dim // tp
    shard = dims.intermediate_size // tp
    E, H = dims.num_experts, dims.hidden_size

    def rows(key, size):
        return ckpt[p + key][rank * size : (rank + 1) * size]

    gate_up = torch.zeros(E, H, 2, i_pad)
    down = torch.zeros(E, i_pad, H)
    for e in range(E):
        gate_up[e, :, 0, :shard] = rows(f"mlp.experts.{e}.gate_proj.weight", shard).T
        gate_up[e, :, 1, :shard] = rows(f"mlp.experts.{e}.up_proj.weight", shard).T
        down[e, :shard] = ckpt[p + f"mlp.experts.{e}.down_proj.weight"][
            :, rank * shard : (rank + 1) * shard
        ].T
    return {
        "self_attn.qkv_proj_weight": torch.cat(
            [
                rows("self_attn.q_proj.weight", q),
                rows("self_attn.k_proj.weight", kv),
                rows("self_attn.v_proj.weight", kv),
            ],
            dim=0,
        ).T,
        "self_attn.o_proj_weight": ckpt[p + "self_attn.o_proj.weight"][
            :, rank * q : (rank + 1) * q
        ].T,
        "self_attn.q_norm_weight": rows("self_attn.q_norm.weight", q),
        "self_attn.k_norm_weight": rows("self_attn.k_norm.weight", kv),
        "post_attention_layernorm.weight": ckpt[p + "post_attention_layernorm.weight"],
        "post_feedforward_layernorm.weight": ckpt[
            p + "post_feedforward_layernorm.weight"
        ],
        "mlp.router_weight": ckpt[p + "mlp.gate.weight"],
        "mlp.gate_up_proj_weight": gate_up.reshape(E, H, 2 * i_pad),
        "mlp.down_proj_weight": down,
    }


@pytest.mark.parametrize(
    "dims", [pytest.param(TINY_DIMS, id="tiny"), pytest.param(TINY_GQA_DIMS, id="gqa")]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_layer_loaders_shard_and_pad(monkeypatch, dims, rank: int):
    """Each loader gives the hand-sliced tensor of its rank, with a zero pad."""
    tp, i_pad, shard = 2, 256, 224
    ckpt = make_layer_checkpoint(dims, 0, seed=7)
    layer = _build_meta_layer(monkeypatch, dims, tp, rank)
    actual = load_params(
        layer,
        {k: TensorSlice(v) for k, v in ckpt.items()},
        layer_weight_mappings(dims.num_experts, 0),
        rank,
    )
    expected = _expected_layer_params(ckpt, dims, tp, rank, i_pad)
    params = dict(layer.named_parameters())
    assert set(actual) == set(expected) == set(params)
    for name, tensor in actual.items():
        assert tensor.dtype == params[name].dtype, name
        want = expected[name].to(params[name].dtype)
        torch.testing.assert_close(tensor, want, rtol=0, atol=0, msg=name)

    # The router weight stays in FP32. The zero pad is exactly zero.
    assert actual["mlp.router_weight"].dtype == torch.float32
    gate_up = actual["mlp.gate_up_proj_weight"].reshape(dims.num_experts, -1, 2, i_pad)
    assert torch.count_nonzero(gate_up[..., shard:]) == 0
    assert torch.count_nonzero(actual["mlp.down_proj_weight"][:, shard:]) == 0


# =============================================================================
# 6. KV cache write with padding slots
# =============================================================================


def test_prefill_kv_write_padding_slots(monkeypatch):
    """Padding slots (-1) of a prefill write the null block, not the last block.

    The model runner pads the slot mapping of a prefill with -1. The prefill
    maps the slots through ``paged_slot_indices``, so the padding K/V lands in
    block 0 (the null block that no sequence reads) instead of wrapping to the
    last block of the cache.
    """
    dims = TINY_DIMS
    config_cls = src_module("config").FlexOlmoConfig
    attn_cls = src_module("model").FlexOlmoAttention
    rotary_cls = src_module("model").FlexOlmoRotaryEmbedding
    _patch_tp_group(monkeypatch, 1)
    config = config_cls.from_configs(dims.config_dict(1))
    attn = attn_cls(config, layer_idx=0)
    ckpt = make_layer_checkpoint(dims, 0, seed=3)
    mappings = {
        k[len("self_attn.") :]: v
        for k, v in layer_weight_mappings(dims.num_experts, 0).items()
        if k.startswith("self_attn.")
    }
    state = load_params(attn, {k: TensorSlice(v) for k, v in ckpt.items()}, mappings, 0)
    attn.load_state_dict(state, strict=True, assign=True)

    block_size, num_blocks, real, pad = 32, 8, 40, 24
    shape = (num_blocks, dims.num_key_value_heads, block_size, dims.head_dim)
    sentinel = 7.0
    attn.k_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)

    # The sequence owns blocks 2 and 3. Its 40 tokens fill block 2 and 8
    # slots of block 3. The last 24 slots of the step are padding.
    T = real + pad
    slot_mapping = torch.cat(
        [torch.arange(2 * block_size, 2 * block_size + real), torch.full((pad,), -1)]
    )
    meta = {
        "layers.0.self_attn": {
            "slot_mapping": slot_mapping,
            "block_size": block_size,
            "block_table_tensor": torch.tensor([[2, 3]], dtype=torch.int32),
            "max_query_len": T,
            "decode_token_threshold": 1,
        }
    }
    positions = torch.arange(T, dtype=torch.int32)
    rotary = rotary_cls(config)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.randn(T, dims.hidden_size, generator=torch.Generator().manual_seed(5))
    attn.forward_prefill(x.to(torch.bfloat16), positions, (cos, sin), meta)

    for cache in (attn.k_cache, attn.v_cache):
        # The real tokens are written.
        assert not torch.all(cache[2] == sentinel)
        assert not torch.all(cache[3, :, : real - block_size] == sentinel)
        # The padding goes to the null block.
        assert not torch.all(cache[0] == sentinel)
        # No other block changes: not the rest of block 3, not block 1, and
        # not the last block, where block index -1 would wrap.
        assert torch.all(cache[3, :, real - block_size :] == sentinel)
        for block in (1, 4, 5, 6, num_blocks - 1):
            assert torch.all(cache[block] == sentinel), block


# =============================================================================
# 7. Small helpers
# =============================================================================


def test_nki_router_predicate():
    """Check the boundaries of the router kernel predicate."""
    model_mod = src_module("model")
    h = torch.zeros(1, 4096, dtype=torch.bfloat16)
    # CPU tensors never use the kernel.
    assert not model_mod._can_use_nki_router(h, 7, 7)

    original = model_mod.can_run_kernel
    model_mod.can_run_kernel = lambda *args, **kwargs: True
    try:
        for tokens, ok in [
            (1, True),
            (128, True),
            (192, False),
            (512, True),
            (2048, True),
            (4096, False),
        ]:
            x = torch.zeros(tokens, 4096, dtype=torch.bfloat16)
            assert model_mod._can_use_nki_router(x, 7, 7) is ok, tokens
        x = torch.zeros(64, 4096, dtype=torch.bfloat16)
        assert not model_mod._can_use_nki_router(x, 7, 9)
        x = torch.zeros(64, 4000, dtype=torch.bfloat16)
        assert not model_mod._can_use_nki_router(x, 7, 7)
    finally:
        model_mod.can_run_kernel = original


@pytest.mark.parametrize("batch, kv_heads", [(2, 1), (2, 4), (1, 2)])
def test_new_kv_to_4d(batch: int, kv_heads: int):
    """The 3D decode K/V outputs reshape to the 4D layout of scatter_new_kv."""
    from vllm_neuron.model.kv_cache import scatter_new_kv

    to_4d = src_module("model")._new_kv_to_4d
    gen = torch.Generator().manual_seed(42)
    d_head, S, block_size = 4, 1, 4
    k = torch.randn(batch, kv_heads, S, d_head, generator=gen)
    v = torch.randn(batch, kv_heads, S, d_head, generator=gen)
    # The folded 3D K layout [d_head, B * kv_heads, S].
    K3 = k.reshape(batch * kv_heads, S, d_head).permute(2, 0, 1).contiguous()
    V = v.squeeze(1) if kv_heads == 1 else v

    K_new, V_new = to_4d(K3, V, batch, kv_heads)
    assert K_new.shape == (d_head, batch, kv_heads, S)
    assert V_new.shape == (batch, kv_heads, S, d_head)
    # A 4D input is returned unchanged.
    K_same, V_same = to_4d(K_new, V_new, batch, kv_heads)
    assert K_same is K_new and V_same is V_new

    k_cache = torch.zeros(4, kv_heads, block_size, d_head)
    v_cache = torch.zeros(4, kv_heads, block_size, d_head)
    slots = torch.tensor([5, 10])[:batch]
    scatter_new_kv(k_cache, v_cache, K_new, V_new, slots, block_size, kv_heads, d_head)
    for b, slot in enumerate(slots.tolist()):
        blk, pos = divmod(slot, block_size)
        for h in range(kv_heads):
            assert torch.equal(k_cache[blk, h, pos], k[b, h, 0])
            assert torch.equal(v_cache[blk, h, pos], v[b, h, 0])


class _RingSumGroup:
    """A fake TP group. It adds the rank partials one at a time in the input dtype."""

    def __init__(self, partials: list[torch.Tensor]):
        self.partials = partials
        self.dtypes = []

    def _sum(self, x: torch.Tensor) -> torch.Tensor:
        self.dtypes.append(x.dtype)
        total = x
        for p in self.partials[1:]:
            total = total + p.to(x.dtype)
        return total

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self._sum(x)

    def reduce_scatter(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        return self._sum(x).chunk(len(self.partials), dim=dim)[0]


@pytest.mark.parametrize("op", ["all_reduce", "reduce_scatter"])
def test_tp_partial_sums_in_fp32(op: str):
    """The attention and MoE outputs sum the TP partials in FP32."""
    model_mod = src_module("model")
    gen = torch.Generator().manual_seed(42)
    tp = DEVICE_TP
    partials = [
        torch.randn(64, 4096, generator=gen).to(torch.bfloat16) for _ in range(tp)
    ]
    exact = torch.stack([p.double() for p in partials]).sum(dim=0)

    bf16_group = _RingSumGroup(partials)
    if op == "all_reduce":
        bf16_sum = bf16_group.all_reduce(partials[0])
        helper = model_mod._all_reduce_fp32
    else:
        bf16_sum = bf16_group.reduce_scatter(partials[0], dim=0)
        helper = model_mod._reduce_scatter_fp32

    group = _RingSumGroup(partials)
    out = helper(group, partials[0])
    assert group.dtypes == [torch.float32]
    assert out.dtype == torch.bfloat16
    rows = out.shape[0]
    err_fp32 = (out.double() - exact[:rows]).abs().mean()
    err_bf16 = (bf16_sum.double() - exact[:rows]).abs().mean()
    assert err_fp32 < err_bf16

    # Each TP sum of the attention and the MoE block uses the FP32 helpers.
    attn = model_mod.FlexOlmoAttention
    moe = model_mod.FlexOlmoSparseMoeBlock
    for fn in (
        attn.forward_prefill,
        attn.forward_decode,
        moe.forward_prefill,
        moe.forward_decode,
    ):
        src = inspect.getsource(fn)
        assert "_fp32(" in src, fn.__qualname__
        assert ".reduce_scatter(output" not in src, fn.__qualname__
        assert ".all_reduce(output" not in src, fn.__qualname__
        assert ".reduce_scatter(attn_output" not in src, fn.__qualname__


# =============================================================================
# 9. Pins of the integration test and the README
# =============================================================================


def test_integration_test_matches_readme():
    """The integration test and the README pin the same revision, TP and LNC."""
    import importlib.util

    path = os.path.join(_FOLDER, "test", "integration", "test_model.py")
    spec = importlib.util.spec_from_file_location("contrib_flex_olmo_itest", path)
    itest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(itest)

    assert itest.ARCHITECTURE == ARCHITECTURE
    assert itest.MODEL_ID == MODEL_ID
    assert itest.REVISION == HF_REVISION
    assert len(HF_REVISION) == 40 and int(HF_REVISION, 16) >= 0
    assert itest.CHECKPOINT_ENV == CHECKPOINT_ENV
    assert itest.TENSOR_PARALLEL_SIZE == DEVICE_TP
    assert itest.LOGICAL_NC_CONFIG == DEVICE_LNC
    assert itest.CONTEXT_LENGTH == PINNED_CONFIG["max_position_embeddings"]
    assert itest.OUTPUT_LENGTH == 16
    assert len(itest.PROMPTS) == 2
    assert set(itest.TOL_MAP) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in itest.TOL_MAP.values())

    with open(os.path.join(_FOLDER, "README.md")) as f:
        readme = f.read()
    assert f"--revision {HF_REVISION}" in readme
    assert f"--tensor-parallel-size {DEVICE_TP}" in readme
    assert f'"logical_nc_config": {DEVICE_LNC}' in readme
    assert f"--max-model-len {itest.CONTEXT_LENGTH}" in readme
