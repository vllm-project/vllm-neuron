# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PanguEmbedded registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_checkpoint_is_pinned_revision``: the metadata of the pinned
   revision has the ``config.json`` that the tests copy, and the weight index
   has the expected tensors. ``test_tokenizer_loads_with_remote_code``: the
   remote tokenizer code runs on the installed transformers, and it decodes
   every id that the model scores.
3. ``test_config_parse`` and ``test_config_bias_flags``: the
   ``PanguEmbeddedConfig`` of the pinned config, read as raw JSON, as a dict
   and through the remote config code, and the bias rule of vLLM's own
   PanguEmbedded model (``attention_bias or bias``, and ``qkv_bias`` for the
   Q/K/V bias alone).
4. ``test_factory_refuses_unsupported_config`` and the engine-config tests:
   the factory refuses the options that this implementation does not have,
   among them the features of the other openPangu variants and a prefill in
   more than one step without segmented prefill.
5. ``test_attention_head_split`` and ``test_tp_size_checks``: the TP sizes
   that divide the heads, the intermediate dim and the vocabulary build, with
   the bias parameters of the right size or without them. Other TP sizes stop
   with a clear error.
6. ``test_fused_qkv_bias_loader``: the fused Q/K/V bias of each rank, also
   with a KV head on 2 ranks, against slices that the test takes itself.
7. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor of the pinned weight index apart from the
   RoPE buffers.
8. ``test_llama_reference_config``: the transformers Llama config that the
   integration test uses for the HF reference has the PanguEmbedded geometry,
   the attention bias and the RoPE settings.
9. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny
   random-weight checkpoint through ``load_weights``, checked against slices
   that the test reads from the safetensors file.

The tests read the metadata of the pinned revision (about 3 MB, downloaded
from the HuggingFace hub unless ``PANGU_EMBEDDED_CHECKPOINT_PATH`` is set). No
Neuron hardware is needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/pangu_embedded/test/unit/test_loading.py -v
"""

import copy
import json
import os
import re
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from pangu_embedded_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_TOTAL_SIZE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    PARAMS_PER_LAYER,
    PINNED_CONFIG,
    ROPE_BUFFER_SUFFIX,
    TENSORS_PER_LAYER,
    TINY_E2E_TP,
    TINY_OVERRIDES,
    TINY_TP,
    TOKENIZER_SIZE,
    TOP_LEVEL_TENSORS,
    checkpoint_weight_map,
    llama_reference_config,
    load_remote_config,
    load_tokenizer,
    make_tiny_checkpoint,
    metadata_path,
    read_checkpoint_tensors,
    read_raw_config,
    read_weight_index,
)

NUM_LAYERS = PINNED_CONFIG["num_hidden_layers"]
HEAD_DIM = PINNED_CONFIG["hidden_size"] // PINNED_CONFIG["num_attention_heads"]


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
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def remote_config(metadata_dir):
    return load_remote_config(metadata_dir)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_pangu_embedded")))


def _src_config(**overrides):
    return src_module("config").PanguEmbeddedConfig.from_configs(
        {**copy.deepcopy(PINNED_CONFIG), **overrides}, NeuronConfig()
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

    factory_cls = src_package().PanguEmbeddedForCausalLM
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
    assert calls == [
        (ARCHITECTURE, "pangu_embedded_neuron.factory:PanguEmbeddedForCausalLM")
    ]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert (
        'pangu_embedded_neuron = "pangu_embedded_neuron.plugin:register"' in pyproject
    )
    assert 'package-dir = {"pangu_embedded_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Pinned checkpoint and tokenizer
# =============================================================================


def test_checkpoint_is_pinned_revision(metadata_dir):
    """The pinned revision has the config and the tensors that the tests expect."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert read_raw_config(metadata_dir) == PINNED_CONFIG

    index = read_weight_index(metadata_dir)
    assert index["metadata"]["total_size"] == CHECKPOINT_TOTAL_SIZE
    keys = set(index["weight_map"])
    assert len(keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS
    for layer in range(NUM_LAYERS):
        attn = f"model.layers.{layer}.self_attn"
        for proj in ("q", "k", "v", "o"):
            assert f"{attn}.{proj}_proj.bias" in keys, f"{attn}.{proj}_proj.bias"
        assert f"model.layers.{layer}{ROPE_BUFFER_SUFFIX}" in keys
    assert not any(".mlp." in k and k.endswith(".bias") for k in keys), (
        "The MLP has no bias."
    )
    assert "lm_head.weight" in keys, "The checkpoint has an untied lm_head."

    # The integration test pins the same revision.
    with open(
        os.path.join(os.path.dirname(__file__), "../pangu_embedded_test_utils.py")
    ) as f:
        assert f'HF_REVISION = "{HF_REVISION}"' in f.read()


def test_tokenizer_loads_with_remote_code(metadata_dir):
    """The remote tokenizer runs on the installed transformers.

    It decodes TOKENIZER_SIZE ids, the vocabulary size of the model, so every
    logit row of vLLM has the width of the HF reference.
    """
    tokenizer = load_tokenizer(metadata_dir)
    assert type(tokenizer).__name__ == "PanguTokenizer"
    assert len(tokenizer) == TOKENIZER_SIZE
    assert tokenizer.vocab_size == TOKENIZER_SIZE
    assert TOKENIZER_SIZE == PINNED_CONFIG["vocab_size"]
    assert tokenizer.eos_token_id == PINNED_CONFIG["eos_token_id"]

    ids = tokenizer("The color of the sky is")["input_ids"]
    assert ids[0] == PINNED_CONFIG["bos_token_id"]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "The color of the sky is"


# =============================================================================
# 3. Config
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
    "hidden_act",
    "tie_word_embeddings",
)


def test_config_parse(metadata_dir, remote_config):
    """The PanguEmbeddedConfig of the pinned config has the real geometry."""
    config_cls = src_module("config").PanguEmbeddedConfig

    from_json = config_cls.from_configs(
        os.path.join(metadata_dir, "config.json"), NeuronConfig()
    )
    from_dict = config_cls.from_configs(copy.deepcopy(PINNED_CONFIG), NeuronConfig())
    from_remote = config_cls.from_configs(remote_config, NeuronConfig())
    for config in (from_json, from_dict, from_remote):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == HEAD_DIM == 128
        assert config.qkv_bias is True
        assert config.o_bias is True
        assert config.mlp_bias is False
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(1.6e7)
        assert config.rope_type == "default"
        assert config.rope_scaling is None

    # transformers >= 5 can move rope_theta into rope_parameters and write
    # "dtype". The config must find them there.
    nested = {
        k: v for k, v in PINNED_CONFIG.items() if k not in ("rope_theta", "torch_dtype")
    }
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 500.0}
    nested["dtype"] = "bfloat16"
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_type == "default"
    assert config.torch_dtype == torch.bfloat16
    assert config.neuron_config is None


@pytest.mark.parametrize(
    "flags, qkv_bias, o_bias",
    [
        ({"bias": True}, True, True),
        ({"bias": False}, False, False),
        ({"bias": False, "attention_bias": True}, True, True),
        ({"bias": True, "qkv_bias": False}, False, True),
        ({"bias": False, "qkv_bias": True}, True, False),
    ],
)
def test_config_bias_flags(flags: dict, qkv_bias: bool, o_bias: bool):
    """The bias flags follow vLLM's own PanguEmbedded model."""
    config = _src_config(**flags)
    assert config.qkv_bias is qkv_bias
    assert config.o_bias is o_bias


# =============================================================================
# 4. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
        ({"param_sink_number": 128}, "attention sinks"),
        ({"interleaved_sliding_window": 4096}, "sliding window"),
        ({"n_routed_experts": 64}, "routed experts"),
        ({"is_causal": False}, "bidirectional"),
        (
            {
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "kv_lora_rank": 512,
            },
            "MLA",
        ),
    ],
)
def test_factory_refuses_unsupported_config(remote_config, override, message):
    factory_cls = src_package().PanguEmbeddedForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig())

    cfg = copy.deepcopy(remote_config)
    for k, v in override.items():
        setattr(cfg, k, v)
    if "rope_scaling" in override:
        # transformers 5 reads RoPE from rope_parameters.
        cfg.rope_parameters = {**override["rope_scaling"], "rope_theta": 1.6e7}
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())

    # The raw config.json form gives the same answer.
    raw = copy.deepcopy(PINNED_CONFIG)
    raw.update(
        {
            k: (str(v).split(".")[-1] if k == "torch_dtype" else v)
            for k, v in override.items()
        }
    )
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(raw, NeuronConfig())


@pytest.mark.parametrize(
    "neuron_config, message",
    [
        (NeuronConfig(quantization="fp8"), "quantization"),
        (NeuronConfig(attention_dp_size=2), "attention_dp_size"),
        (NeuronConfig(mlp_dp_size=2), "mlp_dp_size"),
        (NeuronConfig(embedding_dp_size=2), "embedding_dp_size"),
        (NeuronConfig(lm_head_dp_size=2), "lm_head_dp_size"),
        (NeuronConfig(fp8_packed_kv=True), "fp8_packed_kv"),
    ],
)
def test_factory_refuses_neuron_config(remote_config, neuron_config, message):
    factory_cls = src_package().PanguEmbeddedForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(remote_config, neuron_config)


def _engine_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
    dcp_size: int = 1,
):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


@pytest.mark.parametrize(
    "engine_kwargs, message",
    [
        ({}, None),
        ({"cache_dtype": "bfloat16"}, None),
        ({"cache_dtype": "fp8"}, "kv_cache_dtype"),
        ({"dcp_size": 2}, "decode context parallelism"),
        ({"max_model_len": 32768, "max_num_batched_tokens": 32768}, None),
        ({"max_model_len": 4096, "max_num_batched_tokens": 2048}, "segmented prefill"),
    ],
)
def test_factory_checks_engine_config(engine_kwargs, message):
    """The factory checks the KV cache dtype, DCP and the prefill."""
    factory_cls = src_package().PanguEmbeddedForCausalLM
    engine_config = _engine_config(**engine_kwargs)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(NeuronConfig(), None)


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 2048, 4096, True),
        ([], 2048, 4096, True),
        ([2048], 2048, 4096, False),
        (None, 2048, 2048, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().PanguEmbeddedForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=segments)
    if refused:
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_cls._validate_prefill_config(
                neuron_config, max_num_batched_tokens, max_model_len
            )
    else:
        factory_cls._validate_prefill_config(
            neuron_config, max_num_batched_tokens, max_model_len
        )


def test_factory_reads_the_engine_config(monkeypatch, remote_config):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().PanguEmbeddedForCausalLM
    engine_config = _engine_config(max_model_len=4096, max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(remote_config, NeuronConfig())


# =============================================================================
# 5. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, expected",
    [(1, (32, 8, 1)), (2, (16, 4, 1)), (4, (8, 2, 1)), (8, (4, 1, 1)), (16, (2, 1, 2))],
)
def test_attention_head_split(tp_size: int, expected: tuple[int, int, int]):
    """32 query heads and 8 KV heads: (Q heads per rank, KV heads per rank, replicas)."""
    split = src_module("model").attention_head_split(32, 8, tp_size)
    assert split == expected


@pytest.mark.parametrize(
    "num_heads, num_kv_heads, tp_size, message",
    [
        (32, 8, 3, "num_attention_heads"),
        (32, 8, 64, "num_attention_heads"),
        (24, 4, 6, "num_key_value_heads"),
    ],
)
def test_attention_head_split_refused(num_heads, num_kv_heads, tp_size, message):
    with pytest.raises(ValueError, match=message):
        src_module("model").attention_head_split(num_heads, num_kv_heads, tp_size)


@pytest.mark.parametrize("tp_size", [2, 4, DEVICE_TP, 16])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 2, 4, 8 and 16 build a decoder layer with the expected weight shapes."""
    model_module = src_module("model")
    config = _src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.PanguEmbeddedDecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    q_heads = 32 // tp_size
    kv_heads = max(1, 8 // tp_size)
    qkv_size = (q_heads + 2 * kv_heads) * HEAD_DIM
    assert attn.num_attention_heads_per_rank == q_heads
    assert attn.num_key_value_heads_per_rank == kv_heads
    assert attn.num_kv_replicas == max(1, tp_size // 8)
    assert attn.num_key_value_groups == q_heads // kv_heads
    assert attn.qkv_proj_weight.shape == (4096, qkv_size)
    assert attn.o_proj_weight.shape == (q_heads * HEAD_DIM, 4096)
    assert attn.qkv_proj_bias.shape == (qkv_size,)
    assert attn.o_proj_bias.shape == (4096,)
    assert attn._qkv_bias_2d().shape == (1, qkv_size)
    assert attn._o_bias_2d().shape == (1, 4096)
    inter = 12800 // tp_size
    assert layer.mlp.gate_proj_weight.shape == (4096, inter)
    assert layer.mlp.up_proj_weight.shape == (4096, inter)
    assert layer.mlp.down_proj_weight.shape == (inter, 4096)


def test_no_bias_parameters_without_bias(monkeypatch):
    """bias=False builds no bias parameters and maps no bias tensors."""
    config = _src_config(bias=False)
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").PanguEmbeddedForCausalLM(config)
    attn = model.model.layers[0].self_attn
    assert attn.qkv_proj_bias is None and attn._qkv_bias_2d() is None
    assert attn.o_proj_bias is None and attn._o_bias_2d() is None
    assert not any(name.endswith("_bias") for name, _ in model.named_parameters())
    assert not any(name.endswith("_bias") for name in model.checkpoint_mappings())


def test_tp_size_refused(monkeypatch):
    """TP 3 does not divide the 32 attention heads."""
    config = _src_config()
    _patch_tp_group(monkeypatch, 3)
    with pytest.raises(ValueError, match="num_attention_heads"):
        with torch.device("meta"):
            src_module("model").PanguEmbeddedAttention(config, layer_idx=0)


def test_tp_size_refused_mlp(monkeypatch):
    """An intermediate size that the TP size does not divide is refused."""
    config = _src_config()
    config.intermediate_size = 12800 + 4
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with pytest.raises(ValueError, match="intermediate_size"):
        with torch.device("meta"):
            src_module("model").PanguEmbeddedMLP(config)


def test_vocab_not_divisible_refused(monkeypatch):
    """A vocabulary that is not a multiple of the TP size is refused."""
    config = _src_config()
    config.vocab_size = TOKENIZER_SIZE + 1
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with pytest.raises(ValueError, match="vocab_size"):
        with torch.device("meta"):
            src_module("model").PanguEmbeddedForCausalLM(config)


# =============================================================================
# 6. Fused Q/K/V bias loader
# =============================================================================


class _Slice:
    """The part of a safetensors slice that the loaders use."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, index):
        return self.tensor[index]


@pytest.mark.parametrize("tp_size", [1, 2, 4, DEVICE_TP, 16])
def test_fused_qkv_bias_loader(tp_size: int):
    """Each rank gets [q | k | v] of its heads; at TP 16 a KV head is on 2 ranks."""
    loader_fn = src_module("weight_loaders").fused_qkv_bias_loader
    q_heads, kv_heads = 32, 8
    q_bias = torch.arange(q_heads * HEAD_DIM, dtype=torch.float32)
    k_bias = 1e5 + torch.arange(kv_heads * HEAD_DIM, dtype=torch.float32)
    v_bias = 2e5 + torch.arange(kv_heads * HEAD_DIM, dtype=torch.float32)
    q_per_rank, kv_per_rank, replicas = src_module("model").attention_head_split(
        q_heads, kv_heads, tp_size
    )
    loader = loader_fn(
        q_size=q_per_rank * HEAD_DIM,
        kv_size=kv_per_rank * HEAD_DIM,
        num_shards=tp_size,
        num_kv_replicas=replicas,
    )
    rebuilt_q, kv_ranks = [], []
    for rank in range(tp_size):
        out = loader.load([_Slice(q_bias), _Slice(k_bias), _Slice(v_bias)], rank)
        q_size = q_per_rank * HEAD_DIM
        kv_size = kv_per_rank * HEAD_DIM
        assert out.shape == (q_size + 2 * kv_size,)
        kv_rank = rank // replicas
        torch.testing.assert_close(
            out[q_size : q_size + kv_size],
            k_bias[kv_rank * kv_size : (kv_rank + 1) * kv_size],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            out[q_size + kv_size :],
            v_bias[kv_rank * kv_size : (kv_rank + 1) * kv_size],
            rtol=0,
            atol=0,
        )
        rebuilt_q.append(out[:q_size])
        kv_ranks.append(kv_rank)
    # The Q parts of all ranks rebuild the whole Q bias, in order.
    torch.testing.assert_close(torch.cat(rebuilt_q), q_bias, rtol=0, atol=0)
    assert sorted(set(kv_ranks)) == list(range(kv_heads // kv_per_rank))


# =============================================================================
# 7. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, metadata_dir):
    """Each parameter maps to checkpoint tensors. Each checkpoint tensor is used.

    The RoPE buffers of the checkpoint are not loaded: the model computes the
    frequencies from ``rope_theta``, as the HF models do.
    """
    model_cls = src_module("model").PanguEmbeddedForCausalLM
    checkpoint_keys = set(read_weight_index(metadata_dir)["weight_map"])
    rope_buffers = {k for k in checkpoint_keys if k.endswith(ROPE_BUFFER_SUFFIX)}
    assert len(rope_buffers) == NUM_LAYERS

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_cls(_src_config())
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    # Parameters without a mapping load from the checkpoint key of the same name.
    direct = param_names - set(mappings)
    assert direct == {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    assert set(mappings) <= param_names, sorted(set(mappings) - param_names)[:5]

    used = set(direct)
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == checkpoint_keys - rope_buffers, (
        f"not mapped: {sorted(checkpoint_keys - rope_buffers - used)[:5]}, "
        f"not in checkpoint: {sorted(used - checkpoint_keys)[:5]}"
    )
    assert len(model.model.layers) == NUM_LAYERS


# =============================================================================
# 8. HF reference config
# =============================================================================


def test_llama_reference_config():
    """The transformers Llama reference has the PanguEmbedded geometry and bias."""
    config = llama_reference_config(copy.deepcopy(PINNED_CONFIG))
    assert config.architectures == ["LlamaForCausalLM"]
    for field in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "rms_norm_eps",
        "tie_word_embeddings",
    ):
        assert getattr(config, field) == PINNED_CONFIG[field], field
    assert config.head_dim == HEAD_DIM
    assert config.attention_bias is True
    assert config.mlp_bias is False
    assert config.hidden_act == "silu"
    assert config.rope_parameters["rope_type"] == "default"
    assert config.rope_parameters["rope_theta"] == pytest.approx(1.6e7)
    # get_cached_reference_goldens reads the target dtype from torch_dtype.
    assert config.torch_dtype == torch.bfloat16

    for key, value in (
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("mlp_bias", True),
        ("qkv_bias", False),
    ):
        with pytest.raises(ValueError, match=key):
            llama_reference_config({**PINNED_CONFIG, key: value})


# =============================================================================
# 9. Full-model TP 2 and TP 4 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().PanguEmbeddedForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    raw = read_raw_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(
            os.path.join(checkpoint, "config.json"), NeuronConfig()
        )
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
    head_dim = raw["hidden_size"] // raw["num_attention_heads"]
    q_rows = raw["num_attention_heads"] // ws * head_dim
    nkv = raw["num_key_value_heads"]
    if ws >= nkv:
        kv_idx, kv_rows = rank // (ws // nkv), head_dim
    else:
        kv_idx, kv_rows = rank, nkv // ws * head_dim
    inter = raw["intermediate_size"] // ws
    vocab = raw["vocab_size"] // ws
    prefix = "model.layers.1"
    names = [
        f"{prefix}.self_attn.{proj}_proj.{kind}"
        for proj in ("q", "k", "v", "o")
        for kind in ("weight", "bias")
    ] + [
        f"{prefix}.mlp.gate_proj.weight",
        f"{prefix}.mlp.up_proj.weight",
        f"{prefix}.mlp.down_proj.weight",
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.post_attention_layernorm.weight",
        "model.norm.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
    ]
    hf = read_checkpoint_tensors(checkpoint, names)

    def kv_slice(w: torch.Tensor) -> torch.Tensor:
        return w[kv_idx * kv_rows : (kv_idx + 1) * kv_rows]

    def q_slice(w: torch.Tensor) -> torch.Tensor:
        return w[rank * q_rows : (rank + 1) * q_rows]

    layer = model.model.layers[1]
    attn = f"{prefix}.self_attn"
    expected = {
        "qkv": torch.cat(
            [
                q_slice(hf[f"{attn}.q_proj.weight"]),
                kv_slice(hf[f"{attn}.k_proj.weight"]),
                kv_slice(hf[f"{attn}.v_proj.weight"]),
            ],
            dim=0,
        ).t(),
        "qkv_bias": torch.cat(
            [
                q_slice(hf[f"{attn}.q_proj.bias"]),
                kv_slice(hf[f"{attn}.k_proj.bias"]),
                kv_slice(hf[f"{attn}.v_proj.bias"]),
            ],
            dim=0,
        ),
        "o": hf[f"{attn}.o_proj.weight"][:, rank * q_rows : (rank + 1) * q_rows].t(),
        # Each rank holds o_bias / TP; the TP reduction restores the full bias.
        "o_bias": hf[f"{attn}.o_proj.bias"] / ws,
        "gate": hf[f"{prefix}.mlp.gate_proj.weight"][
            rank * inter : (rank + 1) * inter
        ].t(),
        "up": hf[f"{prefix}.mlp.up_proj.weight"][rank * inter : (rank + 1) * inter].t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm": hf[f"{prefix}.input_layernorm.weight"],
        "post_norm": hf[f"{prefix}.post_attention_layernorm.weight"],
        "norm": hf["model.norm.weight"],
        "embed": hf["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        "lm_head": hf["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "qkv_bias": layer.self_attn.qkv_proj_bias,
        "o": layer.self_attn.o_proj_weight,
        "o_bias": layer.self_attn.o_proj_bias,
        "gate": layer.mlp.gate_proj_weight,
        "up": layer.mlp.up_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "input_norm": layer.input_layernorm.weight,
        "post_norm": layer.post_attention_layernorm.weight,
        "norm": model.model.norm.weight,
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
@pytest.mark.parametrize(
    "world_size",
    [pytest.param(TINY_TP, id="tp2"), pytest.param(TINY_E2E_TP, id="tp4")],
)
def test_full_model_load(tiny_checkpoint, world_size: int):
    """Load every layer of the tiny checkpoint at TP 2 and TP 4 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    # The tiny checkpoint is saved from the transformers Llama model, which
    # does not store the RoPE buffers.
    num_keys = TOP_LEVEL_TENSORS + PARAMS_PER_LAYER * num_layers
    # Per layer: the fused QKV weight and bias, the O weight and bias, the
    # gate, up and down projections and the 2 RMSNorms.
    num_params = TOP_LEVEL_TENSORS + 9 * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
