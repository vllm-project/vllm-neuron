# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoeShared registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the lazy ``"module:Class"``
   form, and the factory satisfies vLLM's model protocol for a text
   generation model.
2. ``test_config_maps_pinned_checkpoint``: the ``GraniteMoeSharedConfig`` of
   the pinned ``config.json``, read through transformers and as raw JSON.
   ``test_config_dtype_resolution_order``: the serving dtype comes from the
   vLLM config, then the HF config, then BF16.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   accepts the pinned config and the transformers 5 forms of default RoPE.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: TP 1, 2 and 4 build
   the attention and the MoE of the pinned config. TP sizes that do not divide
   the heads or the expert sizes stop with a clear error.
5. ``test_checkpoint_mapping_coverage``: the mappings of the pinned config
   name exactly the 442 tensors of the pinned checkpoint, and every model
   parameter has a mapping. ``test_checkpoint_mapping_matches_hf_save``: the
   mappings of the tiny config name exactly the tensors that HF
   ``save_pretrained`` writes, with a tied and an untied LM head.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/granitemoeshared/test/unit/test_loading.py -v
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from granitemoeshared_test_utils import (
    ARCHITECTURE,
    PINNED_CONFIG,
    PINNED_NUM_TENSORS,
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
    return write_pinned_config(str(tmp_path_factory.mktemp("gms_config")))


@pytest.fixture
def pinned_hf_config(pinned_config_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(pinned_config_dir)


def _src_config(hf_config):
    from vllm_neuron.model.neuron_config import NeuronConfig

    return src_module("config").GraniteMoeSharedConfig.from_configs(
        hf_config, NeuronConfig()
    )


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

    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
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
    assert calls == [
        (ARCHITECTURE, "granitemoeshared_neuron.factory:GraniteMoeSharedForCausalLM")
    ]

    # pyproject.toml maps src/ to that package and names a unique entry point.
    with open(_PYPROJECT, "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {
        "granitemoeshared_neuron": "granitemoeshared_neuron.plugin:register"
    }
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "granitemoeshared_neuron": "src"
    }

    # vLLM checks the model protocol of the registered class.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def _check_pinned_fields(config) -> None:
    assert config.vocab_size == 50257
    assert config.hidden_size == 1536
    assert config.num_hidden_layers == 40
    assert config.num_attention_heads == 12
    assert config.num_key_value_heads == 4
    assert config.head_dim == 128
    assert config.num_local_experts == 62
    assert config.num_experts_per_tok == 6
    assert config.intermediate_size == 512
    assert config.shared_intermediate_size == 1024
    assert config.max_position_embeddings == 4096
    assert config.rope_theta == 10000
    assert config.rope_scaling is None
    assert config.rms_norm_eps == 1e-5
    assert config.tie_word_embeddings is True
    assert config.embedding_multiplier == 12.0
    assert config.attention_multiplier == 0.0078125
    assert config.residual_multiplier == 0.22
    assert config.logits_scaling == 6.0


def test_config_maps_pinned_checkpoint(pinned_config_dir, pinned_hf_config):
    """The pinned config.json maps to the model config, through HF and as JSON."""
    from_hf = _src_config(pinned_hf_config)
    _check_pinned_fields(from_hf)
    # The checkpoint config has no torch_dtype. Without a vLLM config the model
    # serves in BF16 (the vLLM ``--dtype`` wins when it is set).
    assert from_hf.torch_dtype in (torch.bfloat16, torch.float32)

    from_json = src_module("config").GraniteMoeSharedConfig.from_configs(
        str(Path(pinned_config_dir) / "config.json"), None
    )
    _check_pinned_fields(from_json)
    assert from_json.torch_dtype == torch.bfloat16


def test_config_reads_transformers5_rope_parameters():
    """A transformers 5 ``rope_parameters`` dict gives rope_theta."""
    values = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    values["rope_parameters"] = {"rope_type": "default", "rope_theta": 50000.0}
    config = src_module("config").GraniteMoeSharedConfig.from_configs(values, None)
    assert config.rope_theta == 50000.0
    assert config.rope_scaling is None


def test_config_dtype_resolution_order(monkeypatch):
    """The vLLM model dtype wins, then the HF dtype, then BF16."""
    import vllm.config

    resolve = src_module("config")._resolve_dtype

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert resolve({"torch_dtype": "float32"}) == torch.float32
    assert resolve({"dtype": "bfloat16"}) == torch.bfloat16
    assert resolve({}) == torch.bfloat16

    fake = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: fake)
    assert resolve({"torch_dtype": "float32"}) == torch.bfloat16


# =============================================================================
# 3. Factory checks
# =============================================================================


def _validate(hf_overrides: dict, neuron_overrides: dict | None = None) -> None:
    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
    hf_config = SimpleNamespace(**{**PINNED_CONFIG, **hf_overrides})
    neuron_config = None
    if neuron_overrides is not None:
        neuron_config = SimpleNamespace(
            **{
                "quantization": None,
                "enable_structured_outputs": False,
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
        ({"shared_intermediate_size": 0}, None, "shared expert"),
        ({"quantization_config": {"quant_method": "fp8"}}, None, "quantized"),
        ({"torch_dtype": torch.float16}, None, "dtype"),
        ({}, {"quantization": "mxfp4"}, "quantization"),
        ({}, {"enable_structured_outputs": True}, "structured outputs"),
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
    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
    neuron_config = SimpleNamespace(
        quantization="bf16",
        enable_structured_outputs=False,
        attention_dp_size=1,
        mlp_dp_size=1,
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

    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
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
    "cache_dtype, refused",
    [("auto", False), ("bfloat16", False), ("fp8", True), ("fp8_e4m3", True)],
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
    check = lambda: factory_cls._validate_engine_settings(  # noqa: E731
        {}, 4096, 4096, cache_dtype
    )
    if refused:
        with pytest.raises(ValueError, match="FP8 KV cache"):
            check()
    else:
        check()


def test_factory_reads_the_engine_config(monkeypatch):
    """The factory reads the token budget, the length and the cache dtype."""
    import vllm.config

    factory_cls = src_module("factory").GraniteMoeSharedForCausalLM
    fake = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1000),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        additional_config={"neuron_config": {}},
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: fake)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_cls._validate_vllm_config()

    fake.scheduler_config.max_num_batched_tokens = 4096
    factory_cls._validate_vllm_config()

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    factory_cls._validate_vllm_config()  # no engine: nothing to check


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, q_per_rank, kv_per_rank, kv_replicas, i_per_rank, shared_per_rank",
    [
        (1, 12, 4, 1, 512, 1024),
        (2, 6, 2, 1, 256, 512),
        (4, 3, 1, 1, 128, 256),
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
    shared_per_rank,
):
    """The attention and the MoE of layer 0 build with the shard shapes of TP N."""
    _patch_tp_group(monkeypatch, tp_size)
    model = src_module("model")
    config = _src_config(pinned_hf_config)
    with torch.device("meta"):
        attn = model.GraniteMoeSharedAttention(config, layer_idx=0)
        moe = model.GraniteMoeSharedMoE(config, layer_idx=0)
    assert attn.num_attention_heads_per_rank == q_per_rank
    assert attn.num_key_value_heads_per_rank == kv_per_rank
    assert attn.num_kv_replicas == kv_replicas
    assert attn.qkv_proj_weight.shape == (1536, (q_per_rank + 2 * kv_per_rank) * 128)
    assert attn.o_proj_weight.shape == (q_per_rank * 128, 1536)
    assert moe.gate_up_proj_weight.shape == (62, 1536, 2 * i_per_rank)
    assert moe.down_proj_weight.shape == (62, i_per_rank, 1536)
    assert moe.shared_gate_proj_weight.shape == (1536, shared_per_rank)
    assert moe.shared_down_proj_weight.shape == (shared_per_rank, 1536)
    assert moe.router_weight.shape == (62, 1536)


@pytest.mark.parametrize(
    "tp_size, module, match",
    [
        (8, "GraniteMoeSharedAttention", "num_attention_heads"),
        (6, "GraniteMoeSharedAttention", "num_key_value_heads"),
        (3, "GraniteMoeSharedAttention", "num_key_value_heads"),
        (12, "GraniteMoeSharedMoE", "intermediate_size"),
    ],
)
def test_tp_size_refused(monkeypatch, pinned_hf_config, tp_size, module, match):
    _patch_tp_group(monkeypatch, tp_size)
    model = src_module("model")
    config = _src_config(pinned_hf_config)
    with torch.device("meta"), pytest.raises(ValueError, match=match):
        getattr(model, module)(config, layer_idx=0)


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
    """The mappings use each checkpoint tensor, and cover each model parameter."""
    _patch_tp_group(monkeypatch, tp_size)
    model_cls = src_module("model").GraniteMoeSharedForCausalLM
    config = _src_config(pinned_hf_config)
    with torch.device("meta"):
        model = model_cls(config)

    mappings = model.checkpoint_mappings()
    expected = pinned_checkpoint_names()
    assert len(expected) == PINNED_NUM_TENSORS
    assert _mapped_names(mappings) == expected

    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params
    # The tied LM head loads from the embedding.
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"
    p = "model.layers.7"
    assert (
        mappings[f"{p}.moe.shared_gate_proj_weight"]
        == (mappings[f"{p}.moe.shared_up_proj_weight"])
    )


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_checkpoint_mapping_matches_hf_save(monkeypatch, tmp_path, tied: bool):
    """The mappings name exactly the tensors that HF ``save_pretrained`` writes.

    An untied config loads ``lm_head.weight``.
    """
    _patch_tp_group(monkeypatch, 1)
    model_cls = src_module("model").GraniteMoeSharedForCausalLM
    checkpoint = make_tiny_checkpoint(str(tmp_path), tie_word_embeddings=tied)
    config = _src_config(tiny_hf_config(tie_word_embeddings=tied))
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.checkpoint_mappings()
    assert mappings["lm_head.weight"] == (
        "model.embed_tokens.weight" if tied else "lm_head.weight"
    )
    assert _mapped_names(mappings) == checkpoint_names(checkpoint)
