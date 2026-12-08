# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PLaMo-2 registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the ``Plamo2Config`` of the pinned ``config.json``.
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the serving setups that it does not cover (a model length over the
   attention window, prefix caching, segmented prefill, a prefill in more than
   one step, a KV cache dtype other than BF16).
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   shard PLaMo-2 1B build; other TP sizes stop with a clear error.
5. ``test_kv_spec_and_state_binding``: one K/V cache for each attention layer
   and one recurrent state (conv and SSM, float32) for each Mamba layer at
   TP 8, the same state page in the class hook that sizes the attention
   block, and ``bind_kv_cache`` on state views carved the way the runner
   carves them.
6. ``test_checkpoint_mapping_coverage``: each model parameter maps to a
   tensor of the pinned checkpoint layout, and each tensor is used.
7. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   reads from the safetensors file.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/plamo2/test/unit/test_loading.py -v
"""

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from plamo2_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    PINNED_NUM_TENSORS,
    TINY_CONFIG,
    TINY_TP,
    checkpoint_keys,
    make_tiny_checkpoint,
)

COLLECT_TIMEOUT_S = 1800.0


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Give the model code and its LM head the same TP size and rank."""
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


def _src_config(source=None):
    source = dict(PINNED_CONFIG) if source is None else source
    return src_module("config").Plamo2Config.from_configs(source, NeuronConfig())


def _hf_config(**overrides):
    return SimpleNamespace(**{**PINNED_CONFIG, **overrides})


def _build(monkeypatch, tp_size: int, config=None):
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        return src_module("model").Plamo2ForCausalLM(config or _src_config())


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_plamo2")))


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

    factory_cls = src_package().Plamo2ForCausalLM
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "plamo2_neuron.factory:Plamo2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'plamo2_neuron = "plamo2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"plamo2_neuron" = "src"}' in pyproject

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
    """The Plamo2Config of the pinned config.json has the real geometry."""
    config = _src_config()
    assert (config.hidden_size, config.num_hidden_layers) == (2048, 16)
    assert (config.num_attention_heads, config.num_key_value_heads) == (16, 1)
    assert config.head_dim == 128
    assert (config.mamba_num_heads, config.mamba_d_state, config.mamba_d_conv) == (
        32,
        64,
        4,
    )
    assert config.mamba_channels == 4096
    assert config.mamba_dt_dim == 128
    assert config.attention_window_size == 2048
    # The float32 checkpoint serves in bfloat16.
    assert config.torch_dtype == torch.bfloat16
    assert config.mamba_layer_indices == list(range(0, 16, 2))
    assert config.attention_layer_indices == list(range(1, 16, 2))


# =============================================================================
# 3. Refused configurations
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": "float16"}, "float32 and bfloat16"),
        ({"mamba_enabled": False}, "mamba_enabled"),
        ({"full_attention_idx": [3]}, "full_attention_idx"),
        ({"eval_attention_n_bit": 8}, "quantized evaluation"),
        ({"image_feature_size": 1024}, "text model only"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized checkpoints"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    """The factory stops with a clear error on an option it does not have."""
    factory_cls = src_package().Plamo2ForCausalLM
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(_hf_config(**override), NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    factory_cls = src_package().Plamo2ForCausalLM
    neuron_config = SimpleNamespace(quantization="fp8")
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(_hf_config(), neuron_config)


@pytest.mark.parametrize(
    "max_model_len, max_num_batched_tokens, prefix_caching, segments, message",
    [
        (4096, 4096, False, None, "attention window"),
        (2048, 2048, True, None, "prefix caching"),
        (2048, 2048, False, [512], "segmented prefill"),
        (2048, 1024, False, None, "one step"),
    ],
)
def test_factory_refuses_serving_config(
    max_model_len, max_num_batched_tokens, prefix_caching, segments, message
):
    """The factory refuses the serving setups that the model code does not cover."""
    factory_cls = src_package().Plamo2ForCausalLM
    neuron_config = SimpleNamespace(kv_segment_size_buckets=segments)
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_serving_config(
            _hf_config(),
            neuron_config,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_prefix_caching=prefix_caching,
        )
    # The tested setup passes.
    factory_cls._validate_serving_config(
        _hf_config(), SimpleNamespace(kv_segment_size_buckets=None), 2048, 2048, False
    )


def _engine_config(cache_dtype="auto", prefix_caching=False, batched=2048):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, enable_prefix_caching=prefix_caching
        ),
        model_config=SimpleNamespace(max_model_len=2048),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=batched),
    )


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(cache_dtype="fp8"), "kv-cache-dtype"),
        (_engine_config(prefix_caching=True), "prefix caching"),
        (_engine_config(batched=512), "one step"),
    ],
)
def test_factory_reads_the_engine_config(engine, message):
    """The factory reads the engine config of the model runner."""
    factory_cls = src_package().Plamo2ForCausalLM
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_engine_config(_hf_config(), NeuronConfig(), engine)
    factory_cls._validate_engine_config(_hf_config(), NeuronConfig(), _engine_config())
    # Outside an engine (no config) and in a CPU test worker (no model config)
    # the engine checks do not apply.
    factory_cls._validate_engine_config(_hf_config(), NeuronConfig(), None)


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 1 to 8 shard PLaMo-2 1B evenly and build."""
    model = _build(monkeypatch, tp_size)
    attn = model.model.layers[1].mixer
    mamba = model.model.layers[0].mixer
    mlp = model.model.layers[0].mlp
    q_heads = 16 // tp_size
    assert attn.num_heads_per_rank == q_heads
    assert attn.num_kv_heads_per_rank == 1
    assert attn.qkv_proj_weight.shape == (2048, (q_heads + 2) * 128)
    assert attn.o_proj_weight.shape == (q_heads * 128, 2048)
    channels = 4096 // tp_size
    assert mamba.in_proj_weight.shape == (2048, 2 * channels)
    assert mamba.conv_weight.shape == (channels, 4)
    assert mamba.bcdt_proj_weight.shape == (channels, 2 * 64 + 128)
    assert mamba.dt_proj_weight.shape == (128, 32 // tp_size)
    assert mamba.out_proj_weight.shape == (channels, 2048)
    assert mlp.gate_proj_weight.shape == (2048, 8192 // tp_size)
    assert model.lm_head.weight.shape == (100000 // tp_size, 2048)
    params = dict(model.named_parameters())
    assert {p.dtype for p in params.values()} == {torch.bfloat16}


@pytest.mark.parametrize("tp_size, message", [(3, "divide"), (16, "even count")])
def test_tp_size_refused(monkeypatch, tp_size: int, message: str):
    """TP 3 does not divide the heads; TP 16 leaves one Q head on a rank."""
    with pytest.raises(ValueError, match=message):
        _build(monkeypatch, tp_size)


def test_tp_size_refused_kv_heads():
    """A TP size that divides the Q heads but not the KV heads stops."""
    check_tp_size = src_module("model").check_tp_size
    config = src_module("config").Plamo2Config(
        num_attention_heads=24, num_key_value_heads=6, mamba_num_heads=24
    )
    with pytest.raises(ValueError, match="num_key_value_heads"):
        check_tp_size(config, 4)


# =============================================================================
# 5. KV cache and recurrent state declaration
# =============================================================================


def test_kv_spec_and_state_binding(monkeypatch):
    """Attention layers get a K/V cache, Mamba layers two float32 state views."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

    from vllm_neuron.model.kv_cache import RecurrentLayerSpec, carve_mamba_state_views

    model = _build(monkeypatch, DEVICE_TP)
    layers = model.get_kv_spec().layers
    assert [layer.name for layer in layers] == [f"layers.{i}.mixer" for i in range(16)]
    conv_shape, ssm_shape = (512, 3), (4, 128, 64)
    for i, layer in enumerate(layers):
        if i % 2 == 0:
            assert isinstance(layer, RecurrentLayerSpec)
            assert layer.state_shapes == (conv_shape, ssm_shape)
            assert layer.state_dtypes == (torch.float32, torch.float32)
            assert layer.state_names == ("conv", "ssm")
            assert layer.state_backend_type == MambaAttentionBackendEnum.MAMBA2
        else:
            assert not isinstance(layer, RecurrentLayerSpec)
            assert (layer.num_kv_heads, layer.head_size, layer.dtype) == (
                1,
                128,
                torch.bfloat16,
            )
            assert layer.sliding_window_size is None

    # The class hook that sizes the attention block gives the same page.
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=_hf_config()),
        parallel_config=SimpleNamespace(tensor_parallel_size=DEVICE_TP),
    )
    factory_cls = src_package().Plamo2ForCausalLM
    specs = factory_cls.get_mamba_specs_from_config(vllm_config)
    assert len(specs) == 8
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == (
        conv_shape,
        ssm_shape,
    )
    page = specs[0].page_size_bytes
    assert page == 4 * (512 * 3 + 4 * 128 * 64) == 137216
    # One attention token at TP 8 is K and V of one 128-wide BF16 head.
    assert page <= 512 * (2 * 128 * 2)

    # Carve the state views from one raw page pool, as the runner does, and
    # bind them with K/V caches for the attention layers.
    num_pages = 4
    spec = MambaSpec(
        shapes=specs[0].shapes,
        dtypes=specs[0].dtypes,
        block_size=512,
        page_size_padded=512 * 512,
    )
    caches = {}
    for i, layer in enumerate(layers):
        if i % 2 == 0:
            raw = torch.zeros(num_pages * spec.page_size_bytes, dtype=torch.int8)
            caches[layer.name] = carve_mamba_state_views(raw, spec)
        else:
            kv = torch.zeros(num_pages, 1, 512, 128, dtype=torch.bfloat16)
            caches[layer.name] = [kv, kv.clone()]
    model.bind_kv_cache(caches)
    mamba = model.model.layers[0].mixer
    assert len(mamba.state_cache_bases) == 1
    assert mamba.state_cache_bases[0].dtype == torch.float32
    assert [entry[2] for entry in mamba.state_cache_layout] == [
        (num_pages, *conv_shape),
        (num_pages, *ssm_shape),
    ]
    assert model.model.layers[1].mixer.k_cache is caches["layers.1.mixer"][0]

    # A bfloat16 state view or an FP8 KV cache is refused.
    bad = dict(caches)
    bad["layers.0.mixer"] = [v.to(torch.bfloat16) for v in caches["layers.0.mixer"]]
    with pytest.raises(ValueError, match="state view"):
        model.bind_kv_cache(bad)
    bad = dict(caches)
    bad["layers.1.mixer"] = [
        torch.zeros(num_pages, 1, 512, 128, dtype=torch.float8_e4m3fn)
    ] * 2
    with pytest.raises(ValueError, match="kv-cache-dtype"):
        model.bind_kv_cache(bad)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch):
    """Each parameter maps to a checkpoint tensor. Each tensor is used."""
    model = _build(monkeypatch, DEVICE_TP)
    mappings = model.weight_mappings()
    assert set(mappings) == set(dict(model.named_parameters()))
    keys = checkpoint_keys(PINNED_CONFIG)
    assert len(keys) == PINNED_NUM_TENSORS
    used = set()
    for value in mappings.values():
        used.update([value] if isinstance(value, str) else value)
    assert used == set(keys)


# =============================================================================
# 7. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [checkpoint tensors, layers, loaded parameters].
    """
    from safetensors import safe_open
    from transformers import AutoConfig

    factory_cls = src_package().Plamo2ForCausalLM
    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    with torch.device("meta"):
        model = factory_cls.from_configs(hf_config, NeuronConfig())
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the HF tensors here, without the src/ loaders.
    with safe_open(os.path.join(checkpoint, "model.safetensors"), "pt") as f:
        hf = {k: f.get_tensor(k).to(torch.bfloat16) for k in f.keys()}
    cfg = TINY_CONFIG
    Dh = cfg["hidden_size_per_head"]
    nq = cfg["num_attention_heads"] // ws
    nh = cfg["mamba_num_heads"] // ws
    C = nh * Dh
    inter = cfg["intermediate_size"] // ws
    vocab = cfg["vocab_size"] // ws
    total_q = cfg["num_attention_heads"] * Dh

    def rows(w, size):
        return w[rank * size : (rank + 1) * size]

    def cols(w, size):
        return w[:, rank * size : (rank + 1) * size]

    m, a = "model.layers.layers.0", "model.layers.layers.1"
    qkv = hf[f"{a}.mixer.qkv_proj.weight"]
    gate_up = hf[f"{m}.mlp.gate_up_proj.weight"]
    full_inter = cfg["intermediate_size"]
    expected = {
        "in_proj": rows(hf[f"{m}.mixer.in_proj.weight"], 2 * C).T,
        "conv": rows(hf[f"{m}.mixer.conv1d.weight"], C)[:, 0, :],
        "bcdt": cols(hf[f"{m}.mixer.bcdt_proj.weight"], C).T,
        "dt_proj": rows(hf[f"{m}.mixer.dt_proj.weight"], nh).T,
        "A_log": rows(hf[f"{m}.mixer.A_log"], nh),
        "dt_bias": rows(hf[f"{m}.mixer.dt_bias"], nh),
        "B_norm": hf[f"{m}.mixer.B_norm_weight"],
        "out_proj": cols(hf[f"{m}.mixer.out_proj.weight"], C).T,
        "gate": rows(gate_up[:full_inter], inter).T,
        "up": rows(gate_up[full_inter:], inter).T,
        "down": cols(hf[f"{m}.mlp.down_proj.weight"], inter).T,
        "post_mlp_norm": hf[f"{m}.post_mlp_norm.weight"],
        # The KV head is replicated: each rank takes K and V of head 0.
        "qkv": torch.cat(
            [rows(qkv[:total_q], nq * Dh), qkv[total_q : total_q + 2 * Dh]], dim=0
        ).T,
        "q_weight": rows(hf[f"{a}.mixer.q_weight"], nq),
        "k_weight": hf[f"{a}.mixer.k_weight"],
        "o_proj": cols(hf[f"{a}.mixer.o_proj.weight"], nq * Dh).T,
        "final_norm": hf["model.norm.weight"],
        "embed": rows(hf["model.embed_tokens.weight"], vocab),
        # Tied embeddings: the LM head loads the embedding rows.
        "lm_head": rows(hf["model.embed_tokens.weight"], vocab),
    }
    mamba = model.model.layers[0]
    attn = model.model.layers[1]
    actual = {
        "in_proj": mamba.mixer.in_proj_weight,
        "conv": mamba.mixer.conv_weight,
        "bcdt": mamba.mixer.bcdt_proj_weight,
        "dt_proj": mamba.mixer.dt_proj_weight,
        "A_log": mamba.mixer.A_log,
        "dt_bias": mamba.mixer.dt_bias,
        "B_norm": mamba.mixer.B_norm_weight,
        "out_proj": mamba.mixer.out_proj_weight,
        "gate": mamba.mlp.gate_proj_weight,
        "up": mamba.mlp.up_proj_weight,
        "down": mamba.mlp.down_proj_weight,
        "post_mlp_norm": mamba.post_mlp_norm.weight,
        "qkv": attn.mixer.qkv_proj_weight,
        "q_weight": attn.mixer.q_weight,
        "k_weight": attn.mixer.k_weight,
        "o_proj": attn.mixer.o_proj_weight,
        "final_norm": model.model.norm.weight,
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
        [len(hf), len(model.model.layers), len(params)], dtype=torch.int64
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

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    # 2 Mamba layers with 17 tensors and 2 attention layers with 10 tensors,
    # the embedding and the final norm. The tied LM head is not in the file.
    num_keys = len(checkpoint_keys(TINY_CONFIG))
    assert num_keys == 2 * 17 + 2 * 10 + 2
    # gate_up_proj fills two parameters, and the LM head is a parameter of its
    # own, so each layer has one parameter more than tensors, plus the LM head.
    num_params = 2 * 18 + 2 * 11 + 3
    assert len(counts) == TINY_TP
    for rank_counts in counts:
        assert rank_counts.tolist() == [
            num_keys,
            TINY_CONFIG["num_hidden_layers"],
            num_params,
        ]
