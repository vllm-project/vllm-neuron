# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoe registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the lazy ``"module:Class"``
   form, and the factory satisfies vLLM's model protocol for a text
   generation model.
2. ``test_config_maps_pinned_checkpoint`` and
   ``test_config_reads_transformers5_rope_parameters``: the
   ``GraniteMoeConfig`` of the pinned ``config.json``, read through
   transformers and as raw JSON. The model computes in BF16.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   accepts the pinned config and the transformers 5 forms of default RoPE.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: TP 1, 2, 4 and 8
   build the attention, the MoE and the LM head of the pinned config. TP sizes
   that do not divide the heads, the expert size or the vocabulary stop with a
   clear error.
5. ``test_checkpoint_mapping_coverage``: the mappings of the pinned config
   name the 219 tensors of the pinned checkpoint except the unused
   ``lm_head.weight`` (the LM head is tied to the embedding), and every model
   parameter has a mapping. ``test_checkpoint_mapping_matches_hf_save``: the
   mappings of the tiny config name exactly the tensors that HF
   ``save_pretrained`` writes, with a tied and an untied LM head.
6. ``test_full_model_load_weights``: ``load_weights`` loads the tiny
   checkpoint at TP 1. The router weight stays FP32, and the other weights
   are BF16.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/granitemoe/test/unit/test_loading.py -v
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from granitemoe_test_utils import (
    ARCHITECTURE,
    PINNED_CONFIG,
    PINNED_NUM_TENSORS,
    PINNED_UNUSED_TENSORS,
    checkpoint_names,
    make_tiny_checkpoint,
    pinned_checkpoint_names,
    tiny_hf_config,
    write_pinned_config,
)

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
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
    return write_pinned_config(str(tmp_path_factory.mktemp("gm_config")))


@pytest.fixture
def pinned_hf_config(pinned_config_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(pinned_config_dir)


def _src_config(hf_config):
    from vllm_neuron.model.neuron_config import NeuronConfig

    return src_module("config").GraniteMoeConfig.from_configs(hf_config, NeuronConfig())


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    import tomllib

    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_module("factory").GraniteMoeForCausalLM
    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # register() passes the lazy "<package>.factory:<class>" string.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    src_module("plugin").register()
    assert calls == [(ARCHITECTURE, "granitemoe_neuron.factory:GraniteMoeForCausalLM")]

    # pyproject.toml maps src/ to that package and names a unique entry point.
    with open(_PYPROJECT, "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"granitemoe_neuron": "granitemoe_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "granitemoe_neuron": "src"
    }

    # vLLM checks the model protocol of the registered class.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def _check_pinned_fields(config) -> None:
    assert config.vocab_size == 49152
    assert config.hidden_size == 1024
    assert config.num_hidden_layers == 24
    assert config.num_attention_heads == 16
    assert config.num_key_value_heads == 8
    assert config.head_dim == 64
    assert config.num_local_experts == 32
    assert config.num_experts_per_tok == 8
    assert config.intermediate_size == 512
    assert config.max_position_embeddings == 4096
    assert config.rope_theta == 10000
    assert config.rope_scaling is None
    assert config.rms_norm_eps == 1e-6
    assert config.tie_word_embeddings is True
    assert config.embedding_multiplier == 12.0
    assert config.attention_multiplier == 0.015625
    assert config.residual_multiplier == 0.22
    assert config.logits_scaling == 6.0
    # The checkpoint stores FP32 weights. The model computes in BF16.
    assert config.torch_dtype == torch.bfloat16


def test_config_maps_pinned_checkpoint(pinned_config_dir, pinned_hf_config):
    """The pinned config.json maps to the model config, through HF and as JSON."""
    _check_pinned_fields(_src_config(pinned_hf_config))
    from_json = src_module("config").GraniteMoeConfig.from_configs(
        str(Path(pinned_config_dir) / "config.json"), None
    )
    _check_pinned_fields(from_json)
    assert from_json.neuron_config is None


def test_config_reads_transformers5_rope_parameters():
    """A transformers 5 ``rope_parameters`` dict gives rope_theta."""
    values = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    values["rope_parameters"] = {"rope_type": "default", "rope_theta": 50000.0}
    config = src_module("config").GraniteMoeConfig.from_configs(values, None)
    assert config.rope_theta == 50000.0
    assert config.rope_scaling is None


# =============================================================================
# 3. Factory checks
# =============================================================================


def _validate(hf_overrides: dict, neuron_overrides: dict | None = None) -> None:
    factory_cls = src_module("factory").GraniteMoeForCausalLM
    hf_config = SimpleNamespace(**{**PINNED_CONFIG, **hf_overrides})
    neuron_config = None
    if neuron_overrides is not None:
        neuron_config = SimpleNamespace(
            **{
                "quantization": None,
                "attention_dp_size": 1,
                "mlp_dp_size": 1,
                **neuron_overrides,
            }
        )
    factory_cls._validate_config(hf_config, neuron_config)


@pytest.mark.parametrize(
    "hf_overrides, neuron_overrides, match",
    [
        ({"hidden_act": "gelu"}, None, "hidden_act"),
        ({"attention_bias": True}, None, "attention_bias"),
        ({"rope_scaling": {"type": "linear", "factor": 2.0}}, None, "rope_scaling"),
        (
            {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4, "factor": 4}},
            None,
            "rope_scaling",
        ),
        ({"quantization_config": {"quant_method": "fp8"}}, None, "quantized"),
        ({"torch_dtype": torch.float16}, None, "dtype"),
        ({}, {"quantization": "mxfp4"}, "quantization"),
        ({}, {"attention_dp_size": 2}, "attention_dp_size"),
        ({}, {"mlp_dp_size": 2}, "mlp_dp_size"),
    ],
)
def test_factory_refuses_unsupported_config(hf_overrides, neuron_overrides, match):
    with pytest.raises(ValueError, match=match):
        _validate(hf_overrides, neuron_overrides)


@pytest.mark.parametrize(
    "rope_overrides",
    [
        # transformers 5 normalizes rope_scaling=None to these forms.
        {"rope_scaling": {"rope_type": "default", "rope_theta": 10000.0}},
        {"rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}},
    ],
    ids=["rope_scaling", "rope_parameters"],
)
def test_factory_accepts_default_rope_forms(rope_overrides):
    _validate(rope_overrides, {})


def test_factory_accepts_pinned_and_tiny_configs(pinned_hf_config):
    factory_cls = src_module("factory").GraniteMoeForCausalLM
    neuron_config = SimpleNamespace(
        quantization="bf16", attention_dp_size=1, mlp_dp_size=1
    )
    factory_cls._validate_config(pinned_hf_config, neuron_config)
    # transformers gives the tiny config a default RoPE dict.
    factory_cls._validate_config(tiny_hf_config(), None)


@pytest.mark.parametrize(
    "neuron_config_dict, max_num_batched_tokens, max_model_len, refused",
    [
        ({}, 4096, 4096, False),  # one prefill step for every prompt
        ({}, 8192, 4096, False),
        ({"kv_segment_size_buckets": [1024]}, 1024, 4096, False),
        ({}, 1024, 4096, False),  # the runner turns segmented prefill on
        ({}, 1000, 4096, True),  # not a segment size: segmented prefill off
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    neuron_config_dict, max_num_batched_tokens, max_model_len, refused
):
    """A prompt that can prefill in more than one step needs segmented prefill."""
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    factory_cls = src_module("factory").GraniteMoeForCausalLM
    if max_num_batched_tokens < max_model_len:
        # The decision of the model runner that the factory follows.
        assert (
            segmented_prefill_enabled(
                neuron_config_dict, max_num_batched_tokens, max_model_len, "auto"
            )
            is not refused
        )
    check = lambda: factory_cls._validate_engine_settings(  # noqa: E731
        neuron_config_dict, max_num_batched_tokens, max_model_len, "auto"
    )
    if refused:
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check()
    else:
        check()


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"cache_dtype": "fp8"}, "FP8 KV cache"),
        ({"cache_dtype": "fp8_e4m3"}, "FP8 KV cache"),
        ({"model_dtype": torch.float32}, "bfloat16"),
        ({"model_dtype": torch.float16}, "bfloat16"),
        ({"enable_expert_parallel": True}, "expert parallelism"),
        ({"data_parallel_size": 2}, "data parallelism"),
    ],
)
def test_factory_refuses_engine_settings(overrides: dict, match: str):
    factory_cls = src_module("factory").GraniteMoeForCausalLM
    settings = {
        "cache_dtype": "auto",
        "model_dtype": torch.bfloat16,
        "enable_expert_parallel": False,
        "data_parallel_size": 1,
        **overrides,
    }
    with pytest.raises(ValueError, match=match):
        factory_cls._validate_engine_settings({}, 4096, 4096, **settings)


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16"])
def test_factory_accepts_engine_settings(cache_dtype: str):
    factory_cls = src_module("factory").GraniteMoeForCausalLM
    factory_cls._validate_engine_settings(
        {}, 2048, 2048, cache_dtype, model_dtype=torch.bfloat16
    )


def test_factory_reads_the_engine_config(monkeypatch):
    """The factory reads the token budget, the length, the dtypes and the parallelism."""
    import vllm.config

    factory_cls = src_module("factory").GraniteMoeForCausalLM
    fake = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1000),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, data_parallel_size=1
        ),
        additional_config={"neuron_config": {}},
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: fake)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_cls._validate_vllm_config()

    fake.scheduler_config.max_num_batched_tokens = 4096
    factory_cls._validate_vllm_config()

    fake.model_config.dtype = torch.float32
    with pytest.raises(ValueError, match="bfloat16"):
        factory_cls._validate_vllm_config()
    fake.model_config.dtype = torch.bfloat16

    fake.parallel_config.enable_expert_parallel = True
    with pytest.raises(ValueError, match="expert parallelism"):
        factory_cls._validate_vllm_config()

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    factory_cls._validate_vllm_config()  # no engine: nothing to check


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, q_per_rank, kv_per_rank, kv_replicas, i_per_rank",
    [
        (1, 16, 8, 1, 512),
        (2, 8, 4, 1, 256),
        (4, 4, 2, 1, 128),
        (8, 2, 1, 1, 64),
    ],
)
def test_tp_size_checks(
    monkeypatch,
    pinned_hf_config,
    tp_size,
    q_per_rank,
    kv_per_rank,
    kv_replicas,
    i_per_rank,
):
    """The attention, the MoE and the LM head build with the shard shapes of TP N."""
    _patch_tp_group(monkeypatch, tp_size)
    model = src_module("model")
    config = _src_config(pinned_hf_config)
    with torch.device("meta"):
        attn = model.GraniteMoeAttention(config, layer_idx=0)
        moe = model.GraniteMoeMoE(config)
    assert attn.num_attention_heads_per_rank == q_per_rank
    assert attn.num_key_value_heads_per_rank == kv_per_rank
    assert attn.num_kv_replicas == kv_replicas
    assert attn.qkv_proj_weight.shape == (1024, (q_per_rank + 2 * kv_per_rank) * 64)
    assert attn.o_proj_weight.shape == (q_per_rank * 64, 1024)
    assert moe.gate_up_proj_weight.shape == (32, 1024, 2 * i_per_rank)
    assert moe.down_proj_weight.shape == (32, i_per_rank, 1024)
    assert moe.router_weight.shape == (32, 1024)
    assert moe.router_weight.dtype == torch.float32
    assert moe.gate_up_proj_weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "tp_size, overrides, module, match",
    [
        (3, {}, "GraniteMoeAttention", "num_attention_heads"),
        (32, {}, "GraniteMoeAttention", "num_attention_heads"),
        (4, {"num_key_value_heads": 6}, "GraniteMoeAttention", "num_key_value_heads"),
        (8, {"intermediate_size": 100}, "GraniteMoeMoE", "intermediate_size"),
        (2, {"vocab_size": 49155}, "GraniteMoeForCausalLM", "vocab_size"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size, overrides, module, match):
    _patch_tp_group(monkeypatch, tp_size)
    model = src_module("model")
    config = src_module("config").GraniteMoeConfig.from_configs(
        {**PINNED_CONFIG, **overrides}, None
    )
    if module == "GraniteMoeAttention":
        build = lambda: model.GraniteMoeAttention(config, layer_idx=0)  # noqa: E731
    else:
        build = lambda: getattr(model, module)(config)  # noqa: E731
    with torch.device("meta"), pytest.raises(ValueError, match=match):
        build()


# =============================================================================
# 5. Checkpoint mappings
# =============================================================================


def _mapped_names(mappings: dict) -> set[str]:
    mapped = set()
    for value in mappings.values():
        mapped.update([value] if isinstance(value, str) else value)
    return mapped


@pytest.mark.parametrize("tp_size", [1, 4])
def test_checkpoint_mapping_coverage(monkeypatch, pinned_hf_config, tp_size: int):
    """The mappings use each used checkpoint tensor, and cover each model parameter."""
    _patch_tp_group(monkeypatch, tp_size)
    model_cls = src_module("model").GraniteMoeForCausalLM
    config = _src_config(pinned_hf_config)
    with torch.device("meta"):
        model = model_cls(config)

    mappings = model.get_weight_mappings()
    expected = pinned_checkpoint_names()
    assert len(expected) == PINNED_NUM_TENSORS
    assert _mapped_names(mappings) == expected - PINNED_UNUSED_TENSORS

    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params
    # The tied LM head loads from the embedding.
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_checkpoint_mapping_matches_hf_save(monkeypatch, tmp_path, tied: bool):
    """The mappings name exactly the tensors that HF ``save_pretrained`` writes.

    An untied config loads ``lm_head.weight``.
    """
    _patch_tp_group(monkeypatch, 1)
    model_cls = src_module("model").GraniteMoeForCausalLM
    checkpoint = make_tiny_checkpoint(str(tmp_path), tie_word_embeddings=tied)
    config = _src_config(tiny_hf_config(tie_word_embeddings=tied))
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.get_weight_mappings()
    assert mappings["lm_head.weight"] == (
        "model.embed_tokens.weight" if tied else "lm_head.weight"
    )
    assert _mapped_names(mappings) == checkpoint_names(checkpoint)


# =============================================================================
# 6. Full load_weights
# =============================================================================


@pytest.fixture
def single_process_group(tmp_path):
    """A one-rank gloo process group with a file store instead of a TCP store.

    The pipelined checkpoint load of the plugin reads the rank from the
    default process group.
    """
    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'pg_store'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_full_model_load_weights(monkeypatch, tmp_path, single_process_group):
    """``load_weights`` reads every parameter of the tiny checkpoint at TP 1."""
    from safetensors.torch import load_file

    _patch_tp_group(monkeypatch, 1)
    model_cls = src_module("model").GraniteMoeForCausalLM
    checkpoint = make_tiny_checkpoint(str(tmp_path / "ckpt"))
    model = model_cls(_src_config(tiny_hf_config()))
    model.load_weights(checkpoint, torch.device("cpu"), None)

    (path,) = Path(checkpoint).glob("*.safetensors")
    hf = load_file(str(path))
    p = "model.layers.1"
    layer = model.model.layers[1]
    assert layer.mlp.router_weight.dtype == torch.float32
    torch.testing.assert_close(
        layer.mlp.router_weight, hf[f"{p}.block_sparse_moe.router.layer.weight"].float()
    )
    torch.testing.assert_close(
        layer.mlp.post_attention_layernorm.weight,
        hf[f"{p}.post_attention_layernorm.weight"],
    )
    # gate_up [E, H, 2 * I]: the gate rows of input_linear, then the up rows.
    w_in = hf[f"{p}.block_sparse_moe.input_linear.weight"]
    torch.testing.assert_close(layer.mlp.gate_up_proj_weight, w_in.transpose(1, 2))
    torch.testing.assert_close(
        layer.mlp.down_proj_weight,
        hf[f"{p}.block_sparse_moe.output_linear.weight"].transpose(1, 2),
    )
    # The tied LM head holds the embedding.
    torch.testing.assert_close(
        model.lm_head.weight, hf["model.embed_tokens.weight"].to(torch.bfloat16)
    )
    for name, param in model.named_parameters():
        assert not param.is_meta, name
        expected = torch.float32 if name.endswith("router_weight") else torch.bfloat16
        assert param.dtype == expected, name
