# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo (MiMo-7B-RL) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``MiMoConfig`` of the pinned ``config.json``,
   read as raw JSON, as a dict and as a transformers ``Qwen2Config`` (the base
   class of the checkpoint's ``MiMoConfig``), and a transformers 5
   ``rope_parameters`` layout.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, a
   prefill in more than one step when segmented prefill is off, and a KV
   cache dtype other than BF16. It reads the engine settings from the engine
   config when the model runner builds it.
4. ``test_tp_size_checks``: TP 8, 16 and 32 give each rank one KV head and
   build. ``test_tp_size_refused``: other TP sizes stop with a clear error.
5. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   the mappings use each non-MTP tensor of the checkpoint, and no MTP tensor.
   The HF tensor names come from an HF Qwen2 model built on the meta device
   plus the 16 MTP tensor names of the checkpoint, so the test needs no
   download.
6. ``test_fused_qkv_bias_loader``: the fused Q/K/V bias loader gives each rank
   its Q bias slice and the K/V bias of its KV head, with and without KV head
   copies. The test uses mock slices.
7. ``test_full_model_load``: a TP 2 and a TP 4 CPU load of a tiny
   random-weight checkpoint through ``load_weights``, checked against slices
   that the test reads from the safetensors file. The checkpoint has one MTP
   layer, which the load must skip.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mimo/test/unit/test_loading.py -v
"""

import copy
import json
import os
from functools import partial

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from mimo_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    MTP_PREFIX,
    MTP_TENSOR_SUFFIXES,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TINY_TP_REPLICATED_KV,
    TOP_LEVEL_TENSORS,
    checkpoint_weight_map,
    load_qwen2_config,
    make_tiny_checkpoint,
    qwen2_config,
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
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


def _pinned_src_config(**overrides):
    values = {**PINNED_CONFIG, **overrides}
    return src_module("config").MiMoConfig.from_configs(values, NeuronConfig())


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("mimo_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mimo")))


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

    factory_cls = src_package().MiMoForCausalLM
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
    assert calls == [(ARCHITECTURE, "mimo_neuron.factory:MiMoForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'mimo_neuron = "mimo_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"mimo_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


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
    "head_dim",
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "tie_word_embeddings",
    "attention_bias",
    "use_sliding_window",
    "num_nextn_predict_layers",
)


def test_config_parse(pinned_config_dir):
    """The MiMoConfig of the pinned config.json has the real geometry."""
    config_cls = src_module("config").MiMoConfig

    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    from_dict = config_cls.from_configs(dict(PINNED_CONFIG), NeuronConfig())
    hf_config = load_qwen2_config(pinned_config_dir)
    from_hf = config_cls.from_configs(hf_config, NeuronConfig())
    for config in (from_json, from_dict, from_hf):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(PINNED_CONFIG["rope_theta"])
        assert config.rope_scaling is None

    # The config has use_sliding_window false, so transformers drops the
    # sliding_window of 32768 and every layer has full attention.
    assert hf_config.sliding_window is None
    assert set(hf_config.layer_types) == {"full_attention"}

    # transformers >= 5 moves rope_theta into rope_parameters. The config
    # must find it there.
    nested = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 500.0}
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_scaling is None


# =============================================================================
# 3. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"hidden_act": "gelu"}, "silu"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"attention_bias": False}, "attention_bias"),
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    factory_cls = src_package().MiMoForCausalLM

    factory_cls._validate_config(qwen2_config(PINNED_CONFIG), NeuronConfig())
    factory_cls._validate_config(dict(PINNED_CONFIG), NeuronConfig())

    cfg = copy.deepcopy(qwen2_config(PINNED_CONFIG))
    for k, v in override.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())

    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config({**PINNED_CONFIG, **override}, NeuronConfig())


def test_factory_refuses_rope_parameters_type():
    """A transformers 5 config with a non-default RoPE type is refused too."""
    factory_cls = src_package().MiMoForCausalLM

    bad = {k: v for k, v in PINNED_CONFIG.items() if k != "rope_theta"}
    bad["rope_parameters"] = {"rope_type": "yarn", "factor": 4.0, "rope_theta": 1e6}
    with pytest.raises(ValueError, match="rope_type"):
        factory_cls._validate_config(bad, NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    factory_cls = src_package().MiMoForCausalLM
    hf_config = qwen2_config(PINNED_CONFIG)

    factory_cls._validate_config(hf_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(hf_config, NeuronConfig(quantization="fp8"))


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 4096, 9216, True),
        ([], 4096, 9216, True),
        ([4096], 4096, 9216, False),
        (None, 9216, 9216, False),
        (None, 128, 128, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().MiMoForCausalLM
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


def _engine_config(cache_dtype: str = "auto"):
    """The parts of a vLLM engine config that the factory reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().MiMoForCausalLM
    engine_config = _engine_config()
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(qwen2_config(PINNED_CONFIG), NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().MiMoForCausalLM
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


@pytest.mark.parametrize("tp_size", [8, 16, 32])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 8, 16 and 32 give each rank one KV head, and the model builds."""
    model_cls = src_module("model").MiMoForCausalLM
    config = _pinned_src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = model_cls(config)
    attn = model.model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 32 // tp_size
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == tp_size // 8
    qkv_width = (attn.num_attention_heads_per_rank + 2) * 128
    assert attn.qkv_proj_weight.shape == (4096, qkv_width)
    assert attn.qkv_proj_bias.shape == (qkv_width,)
    assert attn.o_proj_weight.shape == (32 * 128 // tp_size, 4096)
    mlp = model.model.layers[0].mlp
    assert mlp.gate_proj_weight.shape == (4096, 11008 // tp_size)
    assert mlp.down_proj_weight.shape == (11008 // tp_size, 4096)


@pytest.mark.parametrize(
    "tp_size, overrides, message",
    [
        # Fewer ranks than KV heads: a rank would hold more than one KV head.
        (1, {}, "one KV head"),
        (2, {}, "one KV head"),
        (4, {}, "one KV head"),
        # 32 Q heads do not split into 12 or 64 ranks.
        (12, {}, "num_attention_heads"),
        (64, {}, "num_attention_heads"),
        # A config whose MLP or vocabulary does not split at TP 8.
        (8, {"intermediate_size": 11004}, "intermediate_size"),
        (8, {"vocab_size": 151681}, "vocab_size"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, overrides: dict, message: str):
    model_cls = src_module("model").MiMoForCausalLM
    config = _pinned_src_config(**overrides)
    _patch_tp_group(monkeypatch, tp_size)
    with pytest.raises(ValueError, match=message):
        with torch.device("meta"):
            model_cls(config)


# =============================================================================
# 5. Checkpoint mapping coverage
# =============================================================================


@pytest.mark.parametrize("tp_size", [DEVICE_TP, 16])
def test_checkpoint_mapping_coverage(monkeypatch, tp_size: int):
    """Each parameter maps to checkpoint tensors. Each non-MTP tensor is used."""
    from transformers import Qwen2ForCausalLM

    model_cls = src_module("model").MiMoForCausalLM
    config = _pinned_src_config()
    num_layers = PINNED_CONFIG["num_hidden_layers"]

    # The HF Qwen2 model on meta gives the tensor names of the decoder. The
    # checkpoint adds the MTP layer.
    with torch.device("meta"):
        hf_model = Qwen2ForCausalLM(qwen2_config(PINNED_CONFIG))
    hf_keys = set(hf_model.state_dict())
    assert len(hf_keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    assert "lm_head.weight" in hf_keys, "MiMo-7B-RL has an untied lm_head."
    mtp_keys = {f"{MTP_PREFIX}0.{name}" for name in MTP_TENSOR_SUFFIXES}
    # 451 tensors in model.safetensors.index.json of the pinned revision.
    assert len(hf_keys | mtp_keys) == 451

    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        model = model_cls(config)
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    # The parameters without a mapping load from the key with the same name.
    passthrough = param_names - set(mappings)
    assert passthrough == {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    assert set(mappings) <= param_names, sorted(set(mappings) - param_names)[:5]

    used = set(passthrough)
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == hf_keys, (
        f"not mapped: {sorted(hf_keys - used)[:5]}, "
        f"not in checkpoint: {sorted(used - hf_keys)[:5]}"
    )
    assert not used & mtp_keys

    # The fused parameters take the Q, K and V tensors in that order.
    prefix = "model.layers.0.self_attn"
    assert mappings[f"{prefix}.qkv_proj_weight"] == [
        f"{prefix}.q_proj.weight",
        f"{prefix}.k_proj.weight",
        f"{prefix}.v_proj.weight",
    ]
    assert mappings[f"{prefix}.qkv_proj_bias"] == [
        f"{prefix}.q_proj.bias",
        f"{prefix}.k_proj.bias",
        f"{prefix}.v_proj.bias",
    ]


# =============================================================================
# 6. Fused Q/K/V bias loader
# =============================================================================


@pytest.mark.parametrize("tp_size", [DEVICE_TP, 16])
def test_fused_qkv_bias_loader(tp_size: int):
    """Each rank gets its Q bias slice and the K/V bias of its KV head."""
    loader_fn = src_module("model").fused_qkv_bias_loader

    head_dim, num_q, num_kv = 128, 32, 8
    q_bias = torch.arange(num_q * head_dim, dtype=torch.float32)
    k_bias = 10_000 + torch.arange(num_kv * head_dim, dtype=torch.float32)
    v_bias = 20_000 + torch.arange(num_kv * head_dim, dtype=torch.float32)
    q_size = num_q // tp_size * head_dim
    replicas = tp_size // num_kv
    loader = loader_fn(q_size=q_size, kv_size=head_dim, num_kv_replicas=replicas)

    for rank in range(tp_size):
        got = loader.load(
            [MockSlice(q_bias), MockSlice(k_bias), MockSlice(v_bias)], rank
        )
        kv = rank // replicas
        want = torch.cat(
            [
                q_bias[rank * q_size : (rank + 1) * q_size],
                k_bias[kv * head_dim : (kv + 1) * head_dim],
                v_bias[kv * head_dim : (kv + 1) * head_dim],
            ]
        )
        torch.testing.assert_close(got, want, rtol=0, atol=0)


# =============================================================================
# 7. Full-model TP 2 and TP 4 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint keys, layers, loaded parameters].
    """
    factory_cls = src_package().MiMoForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = load_qwen2_config(checkpoint)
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
    head_dim = hf_config.head_dim
    q_rows = hf_config.num_attention_heads // ws * head_dim
    kv_idx = rank // (ws // hf_config.num_key_value_heads)
    inter = hf_config.intermediate_size // ws
    vocab = hf_config.vocab_size // ws
    prefix = "model.layers.1"
    attn = f"{prefix}.self_attn"
    hf = read_checkpoint_tensors(
        checkpoint,
        [
            f"{attn}.q_proj.weight",
            f"{attn}.k_proj.weight",
            f"{attn}.v_proj.weight",
            f"{attn}.q_proj.bias",
            f"{attn}.k_proj.bias",
            f"{attn}.v_proj.bias",
            f"{attn}.o_proj.weight",
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            "model.norm.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ],
    )

    def q_slice(w: torch.Tensor) -> torch.Tensor:
        return w[rank * q_rows : (rank + 1) * q_rows]

    def kv_slice(w: torch.Tensor) -> torch.Tensor:
        return w[kv_idx * head_dim : (kv_idx + 1) * head_dim]

    def rows(w: torch.Tensor, n: int) -> torch.Tensor:
        return w[rank * n : (rank + 1) * n]

    layer = model.model.layers[1]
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
            ]
        ),
        "o": hf[f"{attn}.o_proj.weight"][:, rank * q_rows : (rank + 1) * q_rows].t(),
        "gate": rows(hf[f"{prefix}.mlp.gate_proj.weight"], inter).t(),
        "up": rows(hf[f"{prefix}.mlp.up_proj.weight"], inter).t(),
        "down": hf[f"{prefix}.mlp.down_proj.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm": hf[f"{prefix}.input_layernorm.weight"],
        "post_norm": hf[f"{prefix}.post_attention_layernorm.weight"],
        "norm": hf["model.norm.weight"],
        "embed": rows(hf["model.embed_tokens.weight"], vocab),
        "lm_head": rows(hf["lm_head.weight"], vocab),
    }
    actual = {
        "qkv": layer.self_attn.qkv_proj_weight,
        "qkv_bias": layer.self_attn.qkv_proj_bias,
        "o": layer.self_attn.o_proj_weight,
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
    [
        pytest.param(TINY_TP, id="tp2"),
        pytest.param(TINY_TP_REPLICATED_KV, id="tp4"),
    ],
)
def test_full_model_load(tiny_checkpoint, world_size: int):
    """Load every layer of the tiny checkpoint through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]
    weight_map = checkpoint_weight_map(tiny_checkpoint)
    assert sum(k.startswith(MTP_PREFIX) for k in weight_map) == len(MTP_TENSOR_SUFFIXES)

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    num_keys = (
        TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers + len(MTP_TENSOR_SUFFIXES)
    )
    # The fused QKV weight and the fused QKV bias each take 3 checkpoint keys,
    # so a layer has 12 - 4 = 8 parameters. The MTP tensors load nowhere.
    num_params = TOP_LEVEL_TENSORS + (TENSORS_PER_LAYER - 4) * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_keys, num_layers, num_params], f"rank {rank}: counts {c}"
