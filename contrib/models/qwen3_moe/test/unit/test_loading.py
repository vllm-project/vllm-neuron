# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3-MoE loading tests (CPU).

1. ``test_registration_contract``: ``pyproject.toml`` declares the
   ``vllm.general_plugins`` entry point, ``src/plugin.py`` registers the lazy
   ``"module:Class"`` form for the architecture string of the checkpoint, and
   vLLM's ``ModelRegistry`` resolves the architecture to the factory.
   ``test_front_end_accepts_text_generation``: vLLM inspects the factory as a
   text-generation model, and builds a ``ModelConfig`` with the ``generate``
   runner for the pinned ``config.json``.
   ``test_checkpoint_is_pinned_revision``: the integration test pins the same
   40-character checkpoint revision, and keeps the argmax bound at 1e-5.
2. ``test_config_parse``: the config of ``src/`` for the pinned
   ``config.json``, read through transformers and read as raw JSON, keeps the
   MoE, attention and RoPE fields. ``rope_theta`` also comes through the
   transformers 5 ``rope_parameters`` form.
3. ``test_factory_accepts_pinned_config``, ``test_factory_rejects_unsupported``
   and ``test_factory_rejects_weight_quantization``: the factory accepts the
   pinned config at TP 16, and refuses the options that this implementation
   does not have and the tensor-parallel sizes that do not split the heads or
   the vocabulary.
4. ``test_chunked_prefill_needs_segmented_prefill``: the factory refuses a
   prefill step budget below the model length when segmented prefill is off.
   ``test_tp16_ep16_construction``: the real 48-layer model builds on the
   meta device for ranks of TP 16 with EP 16, with the expected shapes, KV
   spec and a mapping for every parameter.
5. ``test_checkpoint_mapping_coverage``: the mappings of the real geometry
   (48 layers, 128 experts) use each tensor name of the pinned checkpoint
   index exactly one time. The test compares with a fingerprint of the index
   names, so it needs no download.
6. ``test_expert_loader_layout``: the expert loaders fuse gate/up and stack
   down in the kernel layout, with and without the EP selection.
7. ``test_full_model_load``: a TP 2 CPU load of the tiny random-weight
   checkpoint through ``load_weights``, with EP 2 and without EP, checked
   against slices that the test takes from the checkpoint itself.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_moe/test/unit/test_loading.py -v
"""

import contextlib
import importlib.util
import json
import os
import re
import sys
import tomllib
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from vllm_neuron import envs
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_qwen3_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_test_utils()

ARCHITECTURE = _utils.ARCHITECTURE
CHECKPOINT_NAMES_SHA256 = _utils.CHECKPOINT_NAMES_SHA256
COLLECT_TIMEOUT_S = _utils.COLLECT_TIMEOUT_S
NUM_CHECKPOINT_TENSORS = _utils.NUM_CHECKPOINT_TENSORS
PINNED_CONFIG = _utils.PINNED_CONFIG
TINY_OVERRIDES = _utils.TINY_OVERRIDES
TINY_TP = _utils.TINY_TP
FOLDER = Path(__file__).resolve().parents[2]
# The tensor-parallel size of the device test.
DEVICE_TP = 16

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# The parameters without a mapping load the checkpoint tensor of the same name.
PASSTHROUGH = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}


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
    return _utils.write_pinned_config(str(tmp_path_factory.mktemp("qwen3_moe_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return _utils.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_qwen3_moe")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry

    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    plugin = _local_src.load("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(_local_src.load(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # pyproject.toml declares the entry point and installs src/ as the package
    # that the lazy registration string names.
    with open(FOLDER / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"qwen3_moe_neuron": "qwen3_moe_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"qwen3_moe_neuron": "src"}

    # The entry point registers the lazy "<package>.factory:<class>" string.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "qwen3_moe_neuron.factory:Qwen3MoeForCausalLM")]
    monkeypatch.undo()

    # After a registration, vLLM resolves the architecture to the factory.
    previous = ModelRegistry.models.get(ARCHITECTURE)
    try:
        ModelRegistry.register_model(ARCHITECTURE, factory_cls)
        assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory_cls
        assert factory_cls.__module__ == f"{_local_src.SRC_PACKAGE}.factory"
    finally:
        if previous is not None:
            ModelRegistry.models[ARCHITECTURE] = previous


def test_front_end_accepts_text_generation(pinned_config_dir):
    """vLLM's front end takes the registered factory as a text-generation model.

    ``LLM(...)`` and ``vllm serve`` build a ``ModelConfig`` before the engine
    starts. It inspects the registered class and refuses a class without the
    text-generation interface with "This model does not support `--runner
    generate`".
    """
    from vllm import ModelRegistry
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    previous = ModelRegistry.models.get(ARCHITECTURE)
    try:
        ModelRegistry.register_model(ARCHITECTURE, factory_cls)
        info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
        assert info.is_text_generation_model
        assert not info.is_pooling_model

        model_config = EngineArgs(
            model=pinned_config_dir,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=2048,
        ).create_model_config()
        assert model_config.runner_type == "generate"
        assert model_config.architectures == [ARCHITECTURE]
    finally:
        if previous is not None:
            ModelRegistry.models[ARCHITECTURE] = previous


def test_checkpoint_is_pinned_revision():
    """The integration test pins the checkpoint revision that these tests use."""
    path = FOLDER / "test" / "integration" / "test_model.py"
    spec = importlib.util.spec_from_file_location("contrib_qwen3_moe_it", path)
    integration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(integration)

    assert re.fullmatch(r"[0-9a-f]{40}", integration.HF_REVISION)
    assert integration.HF_REVISION == _utils.HF_REVISION
    assert integration.MODEL_ID == _utils.MODEL_ID
    assert integration.CHECKPOINT_ENV == _utils.CHECKPOINT_ENV
    assert integration.ARCHITECTURE == ARCHITECTURE
    # The tolerance map has the four keys, and the argmax bound stays 1e-5.
    assert set(integration.TOL_MAP) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in integration.TOL_MAP.values())
    assert integration.TOPOLOGIES == {"tp16_ep16": (16, True), "tp4": (4, False)}
    assert integration.OUTPUT_LENGTH == 16
    assert len(integration.PROMPTS) == 2


# =============================================================================
# 2. Config
# =============================================================================


def _check_real_geometry(config) -> None:
    assert config.num_hidden_layers == 48
    assert config.hidden_size == 2048
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 4
    assert config.head_dim == 128
    assert config.num_experts == 128
    assert config.num_experts_per_tok == 8
    assert config.moe_intermediate_size == 768
    assert config.norm_topk_prob is True
    assert config.decoder_sparse_step == 1
    assert config.mlp_only_layers == []
    assert config.vocab_size == 151936
    assert config.rms_norm_eps == 1e-6
    assert config.rope_theta == 1_000_000.0
    assert config.max_position_embeddings == 40960
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


def test_config_parse(pinned_config_dir):
    """The config of src/ keeps the fields of the pinned config.json."""
    config_cls = _local_src.load("config").Qwen3MoeConfig
    neuron_config = NeuronConfig()

    # Through transformers (transformers 5 moves rope_theta into
    # rope_parameters), as the model runner reads it.
    hf_config = _utils.load_hf_config(pinned_config_dir)
    config = config_cls.from_configs(hf_config, neuron_config)
    _check_real_geometry(config)
    assert config.neuron_config is neuron_config

    # As raw JSON.
    config = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), neuron_config
    )
    _check_real_geometry(config)

    # The real geometry equals the dataclass defaults, so a field that the
    # conversion drops would still pass above. Values that differ from every
    # default must come through: the tiny config through transformers
    # (transformers 5 stores num_experts as num_local_experts), as its
    # to_dict(), and as raw JSON.
    tiny_hf = _utils.tiny_hf_config(rope_theta=5.0e5)
    for source in (tiny_hf, tiny_hf.to_dict(), dict(PINNED_CONFIG, **TINY_OVERRIDES)):
        config = config_cls.from_configs(source, neuron_config)
        for key, value in TINY_OVERRIDES.items():
            if hasattr(config, key):
                assert getattr(config, key) == value, (key, type(source))
        assert config.num_experts == TINY_OVERRIDES["num_experts"]
    assert config_cls.from_configs(tiny_hf).rope_theta == 5.0e5

    # A theta that only rope_parameters carries is not replaced by the default.
    raw = dict(PINNED_CONFIG, rope_theta=None)
    raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 5.0e5}
    assert config_cls.from_configs(raw).rope_theta == 5.0e5


# =============================================================================
# 3. Factory validation
# =============================================================================


def test_factory_accepts_pinned_config(pinned_config_dir):
    """The pinned config passes, as a dict and through transformers, at TP 16."""
    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    factory_cls._validate_config(dict(PINNED_CONFIG), NeuronConfig(), 16)
    factory_cls._validate_config(
        _utils.load_hf_config(pinned_config_dir), NeuronConfig(), 16
    )
    factory_cls._validate_config(
        dict(PINNED_CONFIG), NeuronConfig(quantization="bf16"), 16
    )


_YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}


@pytest.mark.parametrize(
    "override, tp_size",
    [
        pytest.param({"quantization_config": {"quant_method": "fp8"}}, 16, id="fp8"),
        pytest.param({"torch_dtype": "float16"}, 16, id="float16"),
        pytest.param({"mlp_only_layers": [3]}, 16, id="dense-mlp-layer"),
        pytest.param({"decoder_sparse_step": 2}, 16, id="sparse-step-2"),
        pytest.param({"norm_topk_prob": False}, 16, id="no-topk-renorm"),
        pytest.param(
            {"use_sliding_window": True, "sliding_window": 4096}, 16, id="sliding"
        ),
        pytest.param({"layer_types": ["sliding_attention"] * 48}, 16, id="layer-types"),
        pytest.param({"attention_bias": True}, 16, id="attention-bias"),
        pytest.param({"tie_word_embeddings": True}, 16, id="tied-lm-head"),
        pytest.param({"hidden_act": "gelu"}, 16, id="gelu"),
        pytest.param({"rope_scaling": _YARN}, 16, id="yarn-rope"),
        pytest.param({}, 3, id="tp3-heads"),
        pytest.param({"num_attention_heads": 48}, 32, id="tp32-48-heads"),
        pytest.param(
            {"num_key_value_heads": 6, "num_attention_heads": 48}, 4, id="kv6-tp4"
        ),
        pytest.param({"vocab_size": 151930}, 16, id="vocab-tp16"),
    ],
)
def test_factory_rejects_unsupported(override: dict, tp_size: int):
    """The factory refuses each option that the implementation does not have."""
    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    with pytest.raises(ValueError):
        factory_cls._validate_config(
            dict(PINNED_CONFIG, **override), NeuronConfig(), tp_size
        )


def test_factory_rejects_weight_quantization():
    """A neuron_config quantization other than None or bf16 is refused."""
    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(
            dict(PINNED_CONFIG), NeuronConfig(quantization="fp8"), 16
        )


def test_chunked_prefill_needs_segmented_prefill():
    """A step budget below the model length needs segmented prefill.

    The runner turns segmented prefill on by itself when the step budget is a
    supported segment size. Otherwise a long prompt would prefill in steps
    that do not read the earlier tokens, so the factory refuses it.
    """
    check = _local_src.load().Qwen3MoeForCausalLM._validate_prefill_chunking
    # One prefill step for the whole model length.
    check({}, 2048, 2048, "auto")
    # The runner defaults segmented prefill on for a supported step budget.
    check({}, 2048, 9216, "auto")
    # Explicit segment buckets.
    check({"kv_segment_size_buckets": [2048]}, 3000, 9216, "auto")
    # Not a supported segment size: no segmented prefill.
    with pytest.raises(ValueError, match="segmented prefill"):
        check({}, 3000, 9216, "auto")
    # A non-packed FP8 KV cache keeps the default segmented prefill off.
    with pytest.raises(ValueError, match="segmented prefill"):
        check({}, 2048, 9216, "fp8_e4m3")


# =============================================================================
# 4. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage():
    """The mappings use each tensor name of the pinned checkpoint exactly once."""
    mappings_fn = _local_src.load("model").qwen3_moe_checkpoint_mappings
    mappings = mappings_fn(
        PINNED_CONFIG["num_hidden_layers"], PINNED_CONFIG["num_experts"]
    )
    mapped = []
    for keys in mappings.values():
        mapped.extend(keys if isinstance(keys, list) else [keys])

    assert len(mapped) == len(set(mapped)), "A checkpoint key maps twice."
    assert _utils.names_fingerprint(mapped) == (
        NUM_CHECKPOINT_TENSORS,
        CHECKPOINT_NAMES_SHA256,
    ), "The mapped keys are not the tensor names of the pinned checkpoint."


@contextlib.contextmanager
def _fake_tp16_ep16(rank: int):
    """Give the model the TP 16 / EP 16 groups of the device, without processes.

    The TP group has 16 ranks. With ``--enable-expert-parallel`` the EP degree
    is 16 and each EP partition has a TP group of one rank.
    """
    tp_group = MagicMock()
    tp_group.world_size = DEVICE_TP
    tp_group.rank_in_group = rank
    ep_tp_group = MagicMock()
    ep_tp_group.world_size = 1
    vllm_config = MagicMock()
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.data_parallel_size = 1
    state = "vllm_neuron.parallel.neuron_parallel_state"
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch(f"{_local_src.SRC_PACKAGE}.model.get_tp_group", return_value=tp_group)
        )
        stack.enter_context(
            patch("vllm.config.get_current_vllm_config", return_value=vllm_config)
        )
        stack.enter_context(
            patch(f"{state}.get_neuron_ep_degree", return_value=DEVICE_TP)
        )
        stack.enter_context(patch(f"{state}.get_neuron_ep_rank", return_value=rank))
        stack.enter_context(
            patch(f"{state}.get_neuron_ep_tp_group", return_value=ep_tp_group)
        )
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=DEVICE_TP)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield


@pytest.mark.parametrize("rank", [0, DEVICE_TP - 1])
def test_tp16_ep16_construction(pinned_config_dir, rank: int):
    """The real 48-layer geometry builds at TP 16 / EP 16 with the expected shapes."""
    model_mod = _local_src.load("model")
    hf_config = _utils.load_hf_config(pinned_config_dir)
    with _fake_tp16_ep16(rank), torch.device("meta"):
        model = _local_src.load().Qwen3MoeForCausalLM.from_configs(
            hf_config, NeuronConfig()
        )
    assert type(model) is model_mod.Qwen3MoeForCausalLM

    hidden, vocab, head_dim = 2048, 151936, 128
    assert len(model.model.layers) == 48
    attn = model.model.layers[0].self_attn
    # 32 Q heads and 4 KV heads: 2 Q heads and 1 KV head per rank.
    assert attn.num_attention_heads_per_rank == 2
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 4
    assert tuple(attn.qkv_proj_weight.shape) == (hidden, 4 * head_dim)
    assert tuple(attn.o_proj_weight.shape) == (2 * head_dim, hidden)

    # 128 experts over EP 16: 8 complete experts per rank.
    mlp = model.model.layers[0].mlp
    assert (mlp.ep_degree, mlp.ep_rank, mlp.tp_degree) == (DEVICE_TP, rank, 1)
    assert mlp.num_local_experts == 8
    assert tuple(mlp.router_weight.shape) == (128, hidden)
    assert tuple(mlp.gate_up_proj_weight.shape) == (8, hidden, 2 * 768)
    assert tuple(mlp.down_proj_weight.shape) == (8, 768, hidden)

    assert tuple(model.model.embed_tokens.weight.shape) == (vocab // DEVICE_TP, hidden)
    assert tuple(model.lm_head.weight.shape) == (vocab // DEVICE_TP, hidden)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())

    # Every parameter has a mapping, and every mapping names a parameter.
    params = {n for n, _ in model.named_parameters()}
    assert set(model.checkpoint_mappings()) == params

    kv_spec = model.get_kv_spec()
    assert len(kv_spec.layers) == 48
    assert {(layer.num_kv_heads, layer.head_size) for layer in kv_spec.layers} == {
        (1, head_dim)
    }
    assert all(layer.sliding_window_size is None for layer in kv_spec.layers)


# =============================================================================
# 5. Expert loaders
# =============================================================================


def test_expert_loader_layout():
    """The loaders give [E_L, H, 2 * I_r] and [E_L, I_r, H], with the EP selection."""
    from vllm_neuron.utils.weight_loader import expert_parallel_grouped_loader

    model_mod = _local_src.load("model")
    num_experts, hidden, inter = 8, 16, 12
    gates = [torch.randn(inter, hidden) for _ in range(num_experts)]
    ups = [torch.randn(inter, hidden) for _ in range(num_experts)]
    downs = [torch.randn(hidden, inter) for _ in range(num_experts)]
    gate_up_slices = [MockSlice(t) for t in gates + ups]
    down_slices = [MockSlice(t) for t in downs]

    # No EP: the intermediate dim is split over 2 ranks.
    tp = 2
    r = inter // tp
    for rank in range(tp):
        gate_up = model_mod.expert_gate_up_loader(tp).transform(gate_up_slices, rank)
        assert gate_up.shape == (num_experts, hidden, 2 * r)
        rows = slice(rank * r, (rank + 1) * r)
        for e in range(num_experts):
            torch.testing.assert_close(gate_up[e, :, :r], gates[e][rows].T)
            torch.testing.assert_close(gate_up[e, :, r:], ups[e][rows].T)
        down = model_mod.expert_down_loader(tp).transform(down_slices, rank)
        assert down.shape == (num_experts, r, hidden)
        for e in range(num_experts):
            torch.testing.assert_close(down[e], downs[e][:, rows].T)

    # EP 4: complete experts on each rank.
    ep = 4
    local = num_experts // ep
    for ep_rank in range(ep):
        indices = list(range(ep_rank * local, (ep_rank + 1) * local))
        gate_up = expert_parallel_grouped_loader(
            indices, model_mod.expert_gate_up_loader(1), num_experts
        ).transform(gate_up_slices, ep_rank)
        down = expert_parallel_grouped_loader(
            indices, model_mod.expert_down_loader(1), num_experts
        ).transform(down_slices, ep_rank)
        assert gate_up.shape == (local, hidden, 2 * inter)
        assert down.shape == (local, inter, hidden)
        for i, e in enumerate(indices):
            torch.testing.assert_close(gate_up[i, :, :inter], gates[e].T)
            torch.testing.assert_close(gate_up[i, :, inter:], ups[e].T)
            torch.testing.assert_close(down[i], downs[e].T)


# =============================================================================
# 6. Full-model TP 2 load of the tiny checkpoint
# =============================================================================


def _check_full_model_load(checkpoint: str, device: str, ep: bool) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [layers, loaded parameters, local experts].
    """
    _utils.set_mock_vllm_config(ep_enabled=ep)
    factory_cls = _local_src.load().Qwen3MoeForCausalLM
    model_cls = _local_src.load("model").Qwen3MoeForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = _utils.load_hf_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(hf_config, NeuronConfig())
    if not isinstance(model, model_cls):
        raise AssertionError(f"The factory built {type(model).__name__}")
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    mappings = model.checkpoint_mappings()
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in params.items() if not torch.isfinite(p.float()).all().item()
        ],
        "unmapped": sorted(set(params) - set(mappings) - PASSTHROUGH),
        "missing": sorted(set(mappings) - set(params)),
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    # Independent checks: slice the checkpoint tensors here, without the src/
    # loaders.
    num_experts = hf_config.num_experts
    inter = hf_config.moe_intermediate_size
    if ep:
        local = num_experts // ws
        experts = range(rank * local, (rank + 1) * local)
        cols = slice(0, inter)
    else:
        experts = range(num_experts)
        shard = inter // ws
        cols = slice(rank * shard, (rank + 1) * shard)

    head_dim = hf_config.head_dim
    q_size = hf_config.num_attention_heads // ws * head_dim
    # At TP 2 the 2 KV heads of the tiny checkpoint give 1 KV head per rank.
    assert ws == hf_config.num_key_value_heads
    kv_head = rank
    vocab = hf_config.vocab_size // ws

    prefix = "model.layers.1"
    tensors = _utils.read_checkpoint_tensors(checkpoint)
    attn = f"{prefix}.self_attn"
    layer = model.model.layers[1]

    def expert(name: str, e: int) -> torch.Tensor:
        return tensors[f"{prefix}.mlp.experts.{e}.{name}.weight"]

    expected = {
        "router": tensors[f"{prefix}.mlp.gate.weight"],
        "gate_up": torch.stack(
            [
                torch.cat(
                    [expert("gate_proj", e)[cols].T, expert("up_proj", e)[cols].T],
                    dim=-1,
                )
                for e in experts
            ]
        ),
        "down": torch.stack([expert("down_proj", e)[:, cols].T for e in experts]),
        "qkv": torch.cat(
            [
                tensors[f"{attn}.q_proj.weight"][rank * q_size : (rank + 1) * q_size].T,
                tensors[f"{attn}.k_proj.weight"][
                    kv_head * head_dim : (kv_head + 1) * head_dim
                ].T,
                tensors[f"{attn}.v_proj.weight"][
                    kv_head * head_dim : (kv_head + 1) * head_dim
                ].T,
            ],
            dim=1,
        ),
        "o": tensors[f"{attn}.o_proj.weight"][:, rank * q_size : (rank + 1) * q_size].T,
        "q_norm": tensors[f"{attn}.q_norm.weight"],
        "k_norm": tensors[f"{attn}.k_norm.weight"],
        "post_norm": tensors[f"{prefix}.post_attention_layernorm.weight"],
        "final_norm": tensors["model.norm.weight"],
        "embed": tensors["model.embed_tokens.weight"][
            rank * vocab : (rank + 1) * vocab
        ],
        "lm_head": tensors["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    }
    actual = {
        "router": layer.mlp.router_weight,
        "gate_up": layer.mlp.gate_up_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "qkv": layer.self_attn.qkv_proj_weight,
        "o": layer.self_attn.o_proj_weight,
        "q_norm": layer.self_attn.q_norm.weight,
        "k_norm": layer.self_attn.k_norm.weight,
        "post_norm": layer.post_attention_layernorm.weight,
        "final_norm": model.model.norm.weight,
        "embed": model.model.embed_tokens.weight,
        "lm_head": model.lm_head.weight,
    }
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if got.shape != want.shape or not torch.equal(got, want):
            raise AssertionError(
                f"Rank {rank}: {name} does not match the checkpoint "
                f"(shape {tuple(got.shape)}, expected {tuple(want.shape)})."
            )
    # The LM head is not tied to the embedding.
    if torch.equal(model.lm_head.weight.detach().cpu(), expected["embed"]):
        raise AssertionError(f"Rank {rank}: lm_head is tied to the embedding.")

    return torch.tensor(
        [len(model.model.layers), len(params), layer.mlp.num_local_experts],
        dtype=torch.int64,
    )


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str, device: str, ep: bool):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint, device, ep)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str, device: str, ep: bool) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint, device, ep)


@pytest.mark.parametrize("ep", [True, False], ids=["ep2", "tp2"])
def test_full_model_load(tiny_checkpoint, ep: bool):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(
            _full_model_load, checkpoint=tiny_checkpoint, device="cpu", ep=ep
        ),
        device="cpu",
        ep_degree=TINY_TP if ep else 1,
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    # Per layer: fused QKV, O, Q/K norms, 2 layer norms, router, gate/up, down.
    num_params = 3 + 9 * num_layers
    num_experts = TINY_OVERRIDES["num_experts"]
    local_experts = num_experts // TINY_TP if ep else num_experts
    assert len(counts) == TINY_TP
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_layers, num_params, local_experts], f"rank {rank}: {c}"
