# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""StableLM loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the lazy string form, and the
   factory satisfies vLLM's model protocol for a text generation model.
2. ``test_config_parse``: the config of the pinned ``config.json`` (read
   through transformers, and read as raw JSON), and the transformers >= 5
   ``rope_parameters`` layout.
3. ``test_factory_rejects_unsupported``: the factory accepts the pinned config
   and refuses each option that this implementation does not have.
4. ``test_engine_config_checks``: the factory refuses an FP8 KV cache and a
   prompt that can take more than one prefill step without segmented prefill.
5. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the HF model exactly one time. The HF
   tensor names come from an HF model built on the meta device.
6. ``test_qkv_loader_permutes_rotary_channels``: the QKV loader shards by head
   and permutes the Q and K channels of each head for the kernel RoPE layout,
   also when the runner builds it under ``torch.device("meta")``.
7. ``test_prefill_chunk_plan``: the prefill QKV, O proj and MLP chunks at
   TP 1 and TP 2 with the widths of the real model.
8. ``test_padding_slots_write_the_null_block``: a prefill and a decode step
   with padding slots (-1) write those tokens to the null block 0 and leave
   the last block of the cache untouched.
9. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against the checkpoint
   tensors.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/stablelm/test/unit/test_loading.py -v
"""

import json
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from stablelm_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    HEAD_DIM,
    HF_REVISION,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KERNEL_ROTARY_DIM,
    NUM_CHECKPOINT_TENSORS,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    PINNED_CONFIG,
    ROTARY_DIM,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TOP_LEVEL_TENSORS,
    VOCAB_SIZE,
    checkpoint_weight_map,
    load_hf_config,
    make_tiny_checkpoint,
    patch_tp_group,
    read_checkpoint_tensors,
    src_module,
    src_package,
    write_pinned_config,
)

# HF StableLM pairs channel j with channel j + 10 for j < 10. The kernel
# layout (rotary width 64) moves this pair to (j, j + 32). Write the expected
# order by hand, so that the test does not use the function it checks.
EXPECTED_HEAD_PERM = (
    list(range(0, 10))  # HF rotary first half -> kernel channels 0..9
    + list(range(20, 42))  # HF pass-through -> kernel channels 10..31
    + list(range(10, 20))  # HF rotary second half -> kernel channels 32..41
    + list(range(42, 80))  # HF pass-through -> kernel channels 42..79
)


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("stablelm_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_stablelm")), TINY_OVERRIDES
    )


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

    factory_cls = src_package().StableLmForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )
    assert len(HF_REVISION) == 40 and int(HF_REVISION, 16) >= 0

    # The entry point registers "<package>.factory:<class>". The package name
    # comes from pyproject.toml, so check the module path and the class name.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "stablelm_neuron.factory:StableLmForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'stablelm_neuron = "stablelm_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"stablelm_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when it resolves the class.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The config of the pinned config.json has the real geometry."""
    config_cls = src_module("config").StableLmConfig

    hf_config = load_hf_config(pinned_config_dir)
    from_hf = config_cls.from_configs(hf_config, NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == VOCAB_SIZE
        assert config.hidden_size == HIDDEN_SIZE
        assert config.intermediate_size == INTERMEDIATE_SIZE
        assert config.num_hidden_layers == NUM_LAYERS
        assert config.num_attention_heads == NUM_HEADS
        assert config.num_key_value_heads == NUM_KV_HEADS
        assert config.head_dim == HEAD_DIM
        assert config.rotary_dim == ROTARY_DIM
        assert config.partial_rotary_factor == pytest.approx(0.25)
        assert config.rope_theta == pytest.approx(10000.0)
        assert config.layer_norm_eps == pytest.approx(1e-5)
        assert config.torch_dtype == torch.bfloat16
        assert config.tie_word_embeddings is False
        assert config.use_qkv_bias is False
        assert config.neuron_config is not None

    # transformers >= 5 moves rope_theta and partial_rotary_factor into
    # rope_parameters. The config must find both there.
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "partial_rotary_factor")
    }
    nested["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 500.0,
        "partial_rotary_factor": 0.5,
    }
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rotary_dim == HEAD_DIM // 2


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_rejects_unsupported(pinned_config_dir):
    """The factory accepts the pinned config and refuses unsupported options."""
    factory_cls = src_package().StableLmForCausalLM

    factory_cls._validate_config(load_hf_config(pinned_config_dir), NeuronConfig())

    overrides = [
        ({"use_qkv_bias": True}, NotImplementedError),
        ({"qk_layernorm": True}, NotImplementedError),
        ({"use_parallel_residual": True}, NotImplementedError),
        ({"tie_word_embeddings": True}, NotImplementedError),
        ({"hidden_act": "gelu"}, NotImplementedError),
        ({"torch_dtype": torch.float16}, ValueError),
        ({"quantization_config": {"quant_method": "fp8"}}, ValueError),
        ({"rope_parameters": {"rope_type": "linear", "factor": 2.0}}, ValueError),
        ({"rope_scaling": {"type": "dynamic", "factor": 2.0}}, ValueError),
    ]
    for override, error in overrides:
        bad = load_hf_config(pinned_config_dir)
        for key, value in override.items():
            setattr(bad, key, value)
        with pytest.raises(error):
            factory_cls._validate_config(bad, NeuronConfig())

    # An odd rotary dimension cannot pair rotate_half channels.
    bad = load_hf_config(pinned_config_dir)
    bad.partial_rotary_factor = 0.1625  # 80 * 0.1625 = 13
    if isinstance(getattr(bad, "rope_parameters", None), dict):
        bad.rope_parameters = {**bad.rope_parameters, "partial_rotary_factor": 0.1625}
    with pytest.raises(ValueError, match="Rotary dimension"):
        factory_cls._validate_config(bad, NeuronConfig())


def _engine_config(max_model_len, max_num_batched_tokens, cache_dtype="auto", nc=None):
    """Return the parts of a VllmConfig that the factory reads."""
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": nc or {}},
    )


def test_engine_config_checks():
    """The engine settings checks of the factory."""
    validate = src_package().StableLmForCausalLM._validate_engine_config

    # Accepted: one prefill step per prompt (the tested setup), and segmented
    # prefill, which is on by default for a supported step budget (2048).
    validate(_engine_config(4096, 4096))
    validate(_engine_config(4096, 8192))
    validate(_engine_config(4096, 2048))
    validate(_engine_config(4096, 1000, nc={"kv_segment_size_buckets": [1024]}))

    # Refused: a step budget that is not a segment size leaves segmented
    # prefill off, so a prompt that takes two steps would lose its context.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        validate(_engine_config(4096, 1000))
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        validate(_engine_config(4096, 4096, cache_dtype="fp8_e4m3"))


# =============================================================================
# 4. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir):
    """Each parameter maps to HF tensors. Each HF tensor is used one time."""
    from transformers import AutoModelForCausalLM

    model_cls = src_module("model").StableLmForCausalLM
    decoder_cls = src_module("model").StableLmDecoderLayer
    config = src_module("config").StableLmConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )

    # The HF model on meta gives the checkpoint tensor names.
    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(load_hf_config(pinned_config_dir))
    hf_keys = set(hf_model.state_dict())
    assert len(hf_keys) == NUM_CHECKPOINT_TENSORS

    mappings = model_cls.checkpoint_mappings(config.num_hidden_layers)
    used = []
    for value in mappings.values():
        used += value if isinstance(value, list) else [value]
    # The parameters without a mapping use their own name as the key.
    passthrough = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.norm.bias",
        "lm_head.weight",
    }
    layer_passthrough = {
        "input_layernorm.weight",
        "input_layernorm.bias",
        "post_attention_layernorm.weight",
        "post_attention_layernorm.bias",
    }
    for i in range(config.num_hidden_layers):
        used += [f"model.layers.{i}.{name}" for name in sorted(layer_passthrough)]
    used += sorted(passthrough)
    assert len(used) == len(set(used)), "a checkpoint key is used twice"
    assert set(used) == hf_keys, (
        f"not mapped: {sorted(hf_keys - set(used))[:5]}, "
        f"not in checkpoint: {sorted(set(used) - hf_keys)[:5]}"
    )

    # The parameter names are the mapping keys plus the passthrough names.
    patch_tp_group(monkeypatch, 1, 0)
    with torch.device("meta"):
        layer = decoder_cls(config, layer_idx=0)
    layer_names = {name for name, _ in layer.named_parameters()}
    assert len(layer_names) == TENSORS_PER_LAYER - 2  # fused QKV: 3 keys -> 1
    assert layer_passthrough <= layer_names
    param_names = set(passthrough)
    for i in range(config.num_hidden_layers):
        param_names |= {f"model.layers.{i}.{name}" for name in layer_names}
    layer_keys = {
        f"model.layers.{i}.{name}"
        for i in range(config.num_hidden_layers)
        for name in layer_passthrough
    }
    assert set(mappings) | passthrough | layer_keys == param_names
    assert len(passthrough) == TOP_LEVEL_TENSORS


# =============================================================================
# 5. QKV loader with the rotary channel permutation
# =============================================================================


def test_qkv_loader_permutes_rotary_channels():
    """The QKV loader shards by head and permutes the Q and K channels only."""
    from vllm_neuron.utils.weight_loader import fused_qkv_weight_loader

    model_module = src_module("model")
    assert model_module.kernel_rotary_dim_for(HEAD_DIM, ROTARY_DIM) == (
        KERNEL_ROTARY_DIM
    )
    perm = model_module.rotary_channel_permutation(
        HEAD_DIM, ROTARY_DIM, KERNEL_ROTARY_DIM
    )
    assert perm.tolist() == EXPECTED_HEAD_PERM
    assert perm.device.type == "cpu"

    tp_size = 2
    torch.manual_seed(42)
    q = torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, dtype=torch.bfloat16)
    k = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE, dtype=torch.bfloat16)
    v = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE, dtype=torch.bfloat16)
    heads_per_rank = NUM_HEADS // tp_size
    q_size = heads_per_rank * HEAD_DIM
    kv_size = (NUM_KV_HEADS // tp_size) * HEAD_DIM

    def make_loader():
        base = fused_qkv_weight_loader(
            q_size=q_size,
            kv_size=kv_size,
            shard_dim=1,
            num_shards=tp_size,
            is_storage_transposed=True,
            num_kv_replicas=1,
        )
        return model_module.permuted_qk_weight_loader(
            base,
            heads_per_rank,
            NUM_KV_HEADS // tp_size,
            HEAD_DIM,
            model_module.rotary_channel_permutation(
                HEAD_DIM, ROTARY_DIM, KERNEL_ROTARY_DIM
            ),
        )

    loader = make_loader()
    expected_perm = torch.tensor(EXPECTED_HEAD_PERM)
    for rank in (0, tp_size - 1):
        out = loader.load([MockSlice(q), MockSlice(k), MockSlice(v)], rank)
        assert out.shape == (HIDDEN_SIZE, q_size + 2 * kv_size)
        for local_head in range(heads_per_rank):
            head = rank * heads_per_rank + local_head
            rows = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
            c = local_head * HEAD_DIM
            torch.testing.assert_close(
                out[:, c : c + HEAD_DIM], q[rows].t()[:, expected_perm], rtol=0, atol=0
            )
            c = q_size + local_head * HEAD_DIM
            torch.testing.assert_close(
                out[:, c : c + HEAD_DIM], k[rows].t()[:, expected_perm], rtol=0, atol=0
            )
            c = q_size + kv_size + local_head * HEAD_DIM
            torch.testing.assert_close(
                out[:, c : c + HEAD_DIM], v[rows].t(), rtol=0, atol=0
            )

    # The model runner builds the model, and so the loaders, inside a
    # torch.device("meta") context. A loader built there must give the same
    # result as a loader built on the CPU.
    with torch.device("meta"):
        meta_loader = make_loader()
    for rank in (0, tp_size - 1):
        expected = loader.load([MockSlice(q), MockSlice(k), MockSlice(v)], rank)
        actual = meta_loader.load([MockSlice(q), MockSlice(k), MockSlice(v)], rank)
        assert not actual.is_meta, (
            "The QKV loader built under meta gives a meta tensor."
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# =============================================================================
# 6. Prefill chunk plan
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, qkv_chunks, o_proj_heads, mlp_chunks",
    [
        (1, [3840, 3840], [16, 16], [3456, 3456]),
        (2, [3840], [16], [3456]),
    ],
)
def test_prefill_chunk_plan(
    monkeypatch, pinned_config_dir, tp_size, qkv_chunks, o_proj_heads, mlp_chunks
):
    """The prefill ops of the real geometry split into the kernel's limits."""
    model_module = src_module("model")
    assert model_module.split_sizes(7680, 4096, 128) == [3840, 3840]
    assert model_module.split_sizes(32, 16) == [16, 16]
    assert model_module.split_sizes(6912, 4096, 128) == [3456, 3456]

    config = src_module("config").StableLmConfig.from_configs(
        load_hf_config(pinned_config_dir), NeuronConfig()
    )
    patch_tp_group(monkeypatch, tp_size, 0)
    with torch.device("meta"):
        attn = model_module.StableLmAttention(config, layer_idx=0)
        mlp = model_module.StableLmMLP(config)
    assert attn.qkv_chunk_sizes == qkv_chunks
    assert attn.o_proj_head_chunks == o_proj_heads
    assert mlp.intermediate_chunk_sizes == mlp_chunks
    assert attn.num_key_value_heads_per_rank == NUM_KV_HEADS // tp_size


# =============================================================================
# 7. Padding slots
# =============================================================================


def test_padding_slots_write_the_null_block(monkeypatch):
    """Padding slots (-1) of prefill and decode go to the null block 0.

    A direct ``slot // block_size`` would give block -1, which wraps to the
    last block on CPU and corrupts the KV of a live sequence there.
    """
    model_module = src_module("model")
    config = src_module("config").StableLmConfig(
        vocab_size=512,
        hidden_size=640,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        neuron_config=NeuronConfig(),
    )
    patch_tp_group(monkeypatch, 1, 0)
    torch.manual_seed(42)
    attn = model_module.StableLmAttention(config, layer_idx=0)
    with torch.no_grad():
        attn.qkv_proj_weight.copy_(0.05 * torch.randn_like(attn.qkv_proj_weight))
        attn.o_proj_weight.copy_(0.05 * torch.randn_like(attn.o_proj_weight))

    block_size, num_blocks = 32, 9
    shape = (num_blocks, attn.num_key_value_heads_per_rank, block_size, HEAD_DIM)
    sentinel = 7.0
    attn.k_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    rotary = model_module.StableLmRotaryEmbedding(
        config, model_module.kernel_rotary_dim_for(HEAD_DIM, config.rotary_dim)
    )
    table = torch.arange(1, 5, dtype=torch.int32)[None]  # blocks 1..4

    def metadata(slots, max_query_len, block_table):
        return {
            "layers.0.self_attn": {
                "max_query_len": max_query_len,
                "decode_token_threshold": 1,
                "slot_mapping": slots,
                "block_size": block_size,
                "block_table_tensor": block_table,
                "cached_seq_len": None,
                "kv_segment_size": None,
            }
        }

    # Prefill: a 128-token bucket with 100 real tokens and 28 padding slots.
    tokens, real = 128, 100
    positions = torch.arange(tokens)
    slots = torch.full((tokens,), -1, dtype=torch.int64)
    slots[:real] = block_size + torch.arange(real)
    hidden = torch.randn(tokens, config.hidden_size, dtype=torch.bfloat16)
    out = attn(
        hidden,
        positions,
        rotary(positions, "cpu", torch.bfloat16),
        metadata(slots, tokens, table),
    )
    assert torch.isfinite(out.float()).all()

    # Decode: 2 requests, the second one is a padding row (slot -1).
    decode_slots = torch.tensor([block_size + real, -1])
    decode_positions = torch.tensor([real, 0])
    decode_table = torch.cat([table, torch.full_like(table, -1)], dim=0)
    out = attn(
        torch.randn(2, config.hidden_size, dtype=torch.bfloat16),
        decode_positions,
        rotary(decode_positions, "cpu", torch.bfloat16),
        metadata(decode_slots, 1, decode_table),
    )
    assert out.shape == (2, config.hidden_size)

    for cache in (attn.k_cache, attn.v_cache):
        untouched = (cache == sentinel).all(dim=-1)  # [blocks, heads, positions]
        # The last block is not in the table, and no write reaches it.
        assert untouched[num_blocks - 1].all()
        # The real tokens (prefill 100, decode 1) are in blocks 1 to 4, in
        # sequence order. The positions after them keep the sentinel.
        in_table = untouched[1:5].transpose(0, 1).reshape(cache.shape[1], -1)
        assert not in_table[:, : real + 1].any()
        assert in_table[:, real + 1 :].all()
        # The padding writes went to position 0 of the null block.
        assert not untouched[0, :, 0].any()
        assert untouched[0, :, 1:].all()


# =============================================================================
# 8. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().StableLmForCausalLM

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

    # Independent checks: slice the HF tensors here, without the model loaders.
    head_dim = hf_config.hidden_size // hf_config.num_attention_heads
    heads = hf_config.num_attention_heads // ws
    inter = hf_config.intermediate_size // ws
    vocab = hf_config.vocab_size // ws
    perm = torch.tensor(EXPECTED_HEAD_PERM)
    prefix = "model.layers.1"
    hf = read_checkpoint_tensors(
        checkpoint,
        [
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
            f"{prefix}.self_attn.o_proj.weight",
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
            f"{prefix}.input_layernorm.bias",
            "model.norm.bias",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ],
    )

    def per_head(w: torch.Tensor, permute: bool) -> torch.Tensor:
        rows = w[rank * heads * head_dim : (rank + 1) * heads * head_dim]
        cols = rows.t().reshape(-1, heads, head_dim)
        if permute:
            cols = cols[:, :, perm]
        return cols.reshape(-1, heads * head_dim)

    layer = model.model.layers[1]
    expected = {
        "qkv": torch.cat(
            [
                per_head(hf[f"{prefix}.self_attn.q_proj.weight"], True),
                per_head(hf[f"{prefix}.self_attn.k_proj.weight"], True),
                per_head(hf[f"{prefix}.self_attn.v_proj.weight"], False),
            ],
            dim=1,
        ),
        "o": hf[f"{prefix}.self_attn.o_proj.weight"][
            :, rank * heads * head_dim : (rank + 1) * heads * head_dim
        ].t(),
        "gate": hf[f"{prefix}.mlp.gate_proj.weight"][
            rank * inter : (rank + 1) * inter
        ].t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "ln_bias": hf[f"{prefix}.input_layernorm.bias"],
        "norm_bias": hf["model.norm.bias"],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "lm_head": hf["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "gate": layer.mlp.gate_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "ln_bias": layer.input_layernorm.bias,
        "norm_bias": model.model.norm.bias,
        "embed": model.model.embed_tokens.weight,
        "lm_head": model.lm_head.weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(f"Rank {rank}: {name} does not match the checkpoint.")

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

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    num_keys = TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    # The fused QKV parameter takes 3 checkpoint keys.
    num_params = TOP_LEVEL_TENSORS + (TENSORS_PER_LAYER - 2) * num_layers
    assert len(counts) == TINY_TP
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
