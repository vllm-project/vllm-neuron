# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Laguna registration, config, factory and loading tests (CPU).

1. ``test_registration_contract``: ``pyproject.toml`` declares the
   ``vllm.general_plugins`` entry point, and ``src/plugin.py`` registers the
   config class for the model type ``laguna`` and the lazy ``"module:Class"``
   form for the architecture string of the checkpoint. vLLM's
   ``ModelRegistry`` then resolves the architecture to the factory.
   ``test_transformers_config_rejects_the_sliding_window_reset`` and
   ``test_front_end_builds_the_model_config``: vLLM 0.32.0 cannot build a
   ``ModelConfig`` for the pinned ``config.json`` with the transformers
   ``LagunaConfig``, and builds one with the config class of ``src/``.
   ``test_checkpoint_is_pinned_revision``: the integration test pins the same
   40-character checkpoint revision, keeps the argmax bound at 1e-5, and
   keeps the template upper bounds except K5 0.04.
   ``test_readmes_pin_the_tested_setup``: both READMEs name that revision and
   the tested setup.
2. ``test_config_parse``: the config of ``src/`` keeps the fields of the
   pinned ``config.json``, read through the config class and as raw JSON.
3. ``test_factory_accepts_pinned_config``, ``test_factory_rejects_unsupported``,
   ``test_factory_rejects_quantization_and_fp8_kv_cache`` and
   ``test_chunked_prefill_needs_segmented_prefill``: the factory accepts the
   pinned config at TP 64 with EP, and refuses what this implementation does
   not have.
4. ``test_checkpoint_mapping_coverage``: the mappings of the real geometry use
   each tensor name of the pinned checkpoint index exactly one time (checked
   against a fingerprint of the index names, so no download is needed).
   ``test_tp64_ep64_construction``: the real 70-layer model builds on the meta
   device for ranks of TP 64 with EP 64, with the expected shapes, the KV spec,
   a mapping for every parameter and the per-rank weight size.
5. ``test_expert_loader_layout``: the expert loaders give the kernel layout,
   with and without the EP selection.
6. ``test_full_model_load``: a TP 2 CPU load of the tiny random-weight
   checkpoint through ``load_weights``, with EP 2 and without EP, checked
   against slices that the test takes from the checkpoint itself.
7. ``test_reference_loader_matches_manual_load``: the ``model_loader`` of the
   integration test (``from_pretrained`` of the transformers class) gives the
   same logits as a reference built from the checkpoint tensors by hand.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/laguna/test/unit/test_loading.py -v
"""

import contextlib
import importlib.util
import json
import os
import pickle
import re
import sys
import tomllib
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_laguna_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_test_utils()

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = _utils.ARCHITECTURE
PINNED_CONFIG = _utils.PINNED_CONFIG
TINY_OVERRIDES = _utils.TINY_OVERRIDES
TINY_TP = _utils.TINY_TP
NUM_CHECKPOINT_TENSORS = _utils.NUM_CHECKPOINT_TENSORS
CHECKPOINT_NAMES_SHA256 = _utils.CHECKPOINT_NAMES_SHA256
COLLECT_TIMEOUT_S = _utils.COLLECT_TIMEOUT_S
DEVICE_TP = 64


class MockSlice:
    """A safetensors slice stand-in over a torch tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def __getitem__(self, idx):
        return self._t[idx]

    def get_shape(self):
        return list(self._t.shape)


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    return _utils.write_pinned_config(str(tmp_path_factory.mktemp("laguna_pinned")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return _utils.make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_laguna_loading"))
    )


@contextlib.contextmanager
def _registered_config_class():
    """Register the config class of src/ for ``laguna``, as the plugin does.

    The transformers config mapping is restored afterwards, so other tests
    see the transformers class.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    extra = CONFIG_MAPPING._extra_content
    had = "laguna" in extra
    previous = extra.get("laguna")
    config_cls = _local_src.load().LagunaNeuronHFConfig
    AutoConfig.register("laguna", config_cls, exist_ok=True)
    try:
        yield config_cls
    finally:
        if had:
            extra["laguna"] = previous
        else:
            extra.pop("laguna", None)


# =============================================================================
# 1. Registration and the vLLM model config
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the config class and the factory."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    factory_cls = _local_src.load().LagunaForCausalLM
    config_cls = _local_src.load().LagunaNeuronHFConfig
    plugin = _local_src.load("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert PINNED_CONFIG["model_type"] == config_cls.model_type == "laguna"
    assert getattr(_local_src.load(), ARCHITECTURE) is factory_cls

    # pyproject.toml declares the entry point and installs src/ as the package
    # that the lazy registration string names.
    with open(FOLDER / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"laguna_neuron": "laguna_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"laguna_neuron": "src"}

    # register() puts the config class into AutoConfig and the lazy
    # "<package>.factory:<class>" string into the ModelRegistry. Twice is safe.
    model_calls, config_calls = [], []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: model_calls.append(args)
    )
    monkeypatch.setattr(
        AutoConfig,
        "register",
        lambda *args, **kwargs: config_calls.append((args, kwargs)),
    )
    plugin.register()
    plugin.register()
    assert (
        model_calls == [(ARCHITECTURE, "laguna_neuron.factory:LagunaForCausalLM")] * 2
    )
    assert config_calls == [(("laguna", config_cls), {"exist_ok": True})] * 2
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


def test_transformers_config_rejects_the_sliding_window_reset(pinned_config_dir):
    """The reason for the config class of src/.

    vLLM 0.32.0 sets ``hf_text_config.sliding_window = None`` for the
    ``sliding_window: 0`` of the checkpoint. The strict transformers
    ``LagunaConfig`` refuses that value, so vLLM cannot build its model
    config. The config class of src/ accepts ``None`` and keeps the other
    validation.
    """
    from huggingface_hub.errors import StrictDataclassFieldValidationError
    from vllm.config import ModelConfig

    native = _utils.native_config(pinned_config_dir)
    assert native.sliding_window == 0
    with pytest.raises(StrictDataclassFieldValidationError, match="sliding_window"):
        native.sliding_window = None
    # vLLM's model config fails in the same way with the transformers class.
    with pytest.raises(StrictDataclassFieldValidationError, match="sliding_window"):
        ModelConfig(model=pinned_config_dir, skip_tokenizer_init=True, dtype="bfloat16")

    config_cls = _local_src.load().LagunaNeuronHFConfig
    assert issubclass(config_cls, _utils.native_config_class())
    config = config_cls.from_pretrained(pinned_config_dir)
    assert config.sliding_window == 0
    config.sliding_window = None
    assert config.sliding_window is None
    with pytest.raises(StrictDataclassFieldValidationError):
        config.sliding_window = "128"
    with pytest.raises(StrictDataclassFieldValidationError):
        config.hidden_size = "4096"
    # The engine sends the config to its processes with pickle.
    restored = pickle.loads(pickle.dumps(config))
    assert restored.sliding_window is None
    assert type(restored) is config_cls
    # Every other value is the one of the transformers class. (The helper
    # that builds the transformers config drops ``auto_map``.)
    values = {k: v for k, v in config.to_dict().items() if k != "auto_map"}
    assert values == dict(native.to_dict(), sliding_window=None)


def test_front_end_builds_the_model_config(pinned_config_dir):
    """vLLM's front end builds the model config and accepts the factory.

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

    factory_cls = _local_src.load().LagunaForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    previous = ModelRegistry.models.get(ARCHITECTURE)
    try:
        ModelRegistry.register_model(ARCHITECTURE, factory_cls)
        info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
        assert info.is_text_generation_model
        assert not info.is_pooling_model

        with _registered_config_class() as config_cls:
            model_config = EngineArgs(
                model=pinned_config_dir,
                skip_tokenizer_init=True,
                dtype="bfloat16",
                max_model_len=2048,
            ).create_model_config()
        assert type(model_config.hf_config) is config_cls
        assert model_config.runner_type == "generate"
        assert model_config.architectures == [ARCHITECTURE]
        assert model_config.max_model_len == 2048
        assert model_config.dtype == torch.bfloat16
        # The sliding window of 0 means none: vLLM resets it to None.
        assert model_config.get_sliding_window() is None
        # vLLM sees a MoE model, which --enable-expert-parallel needs.
        assert model_config.is_moe
        assert model_config.get_num_experts() == 256
        assert model_config.hf_text_config.layer_types == ["full_attention"] * 70
    finally:
        if previous is not None:
            ModelRegistry.models[ARCHITECTURE] = previous


def test_checkpoint_is_pinned_revision():
    """The integration test pins the checkpoint revision that these tests use."""
    path = FOLDER / "test" / "integration" / "test_model.py"
    spec = importlib.util.spec_from_file_location("contrib_laguna_it", path)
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
    # The upper bounds are the template's, except K5 (see the TOL_MAP comment).
    assert {key: rtol for key, (_, rtol) in integration.TOL_MAP.items()} == {
        "5": 0.04,
        "50": 0.05,
        "1000": 0.08,
        "all": 0.09,
    }
    assert integration.TENSOR_PARALLEL_SIZE == DEVICE_TP
    assert integration.LOGICAL_NC_CONFIG == 2
    assert integration.OUTPUT_LENGTH == 16
    assert len(integration.PROMPTS) == 2
    # The pinned config is the file of the pinned revision.
    assert _utils.config_sha256(PINNED_CONFIG) == _utils.PINNED_CONFIG_SHA256


def test_readmes_pin_the_tested_setup():
    """Both READMEs name the pinned revision and the TP 64 / LNC 2 / EP setup."""
    readme = (FOLDER / "README.md").read_text()
    card = (FOLDER / "src" / "README.md").read_text()
    for text in (readme, card):
        assert _utils.HF_REVISION in text
        assert "TP 64" in text and "LNC 2" in text
    # The serve command of the README has the flags of the integration test.
    for flag in (
        f"--revision {_utils.HF_REVISION}",
        "--tensor-parallel-size 64",
        "--enable-expert-parallel",
        "--max-model-len 2048",
        "--max-num-batched-tokens 2048",
        '"logical_nc_config": 2',
        "--host 127.0.0.1",
    ):
        assert flag in readme, flag
    # The integration test command and the checkpoint variable.
    assert "pytest contrib/models/laguna/test/integration/test_model.py" in readme
    assert _utils.CHECKPOINT_ENV in readme


# =============================================================================
# 2. Config
# =============================================================================


def _check_real_geometry(config) -> None:
    assert config.num_hidden_layers == 70
    assert config.hidden_size == 4096
    assert config.intermediate_size == 16384
    assert config.num_attention_heads == 64
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.vocab_size == 100352
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 16
    assert config.moe_intermediate_size == 1024
    assert config.shared_expert_intermediate_size == 1024
    assert config.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 67
    assert config.layer_types == ["full_attention"] * 70
    assert config.gating == "per-element" and not config.gate_per_head
    assert config.rms_norm_eps == 1e-6
    assert config.rope_type == "yarn"
    assert config.rope_theta == 500000.0
    assert config.factor == 64.0
    assert config.original_max_position_embeddings == 4096
    assert config.beta_fast == 64.0 and config.beta_slow == 1.0
    assert config.attention_factor == pytest.approx(1.4158883083359672)
    assert config.partial_rotary_factor == 1.0
    assert config.max_position_embeddings == 262144
    assert config.moe_routed_scaling_factor == 1.0
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


def test_config_parse(pinned_config_dir, tiny_checkpoint):
    """The config of src/ keeps the fields of the pinned config.json."""
    config_cls = _local_src.load("config").LagunaConfig
    neuron_config = NeuronConfig()

    hf_config = _local_src.load().LagunaNeuronHFConfig.from_pretrained(
        pinned_config_dir
    )
    config = config_cls.from_configs(hf_config, neuron_config)
    _check_real_geometry(config)
    assert config.neuron_config is neuron_config

    config = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), neuron_config
    )
    _check_real_geometry(config)

    # The real geometry equals most dataclass defaults, so a field that the
    # conversion drops would still pass above. Values that differ from the
    # defaults must come through.
    tiny = _local_src.load().LagunaNeuronHFConfig.from_pretrained(tiny_checkpoint)
    for source in (tiny, tiny.to_dict(), _utils.tiny_config_dict()):
        config = config_cls.from_configs(source, neuron_config)
        for key, value in TINY_OVERRIDES.items():
            if hasattr(config, key):
                assert getattr(config, key) == value, (key, type(source))
        assert config.factor == 16.0
        assert config.torch_dtype == torch.bfloat16


# =============================================================================
# 3. Factory validation
# =============================================================================


def test_factory_accepts_pinned_config(pinned_config_dir):
    """The pinned config passes, as a dict and as a config object, at TP 64 with EP."""
    factory_cls = _local_src.load().LagunaForCausalLM
    hf_config = _local_src.load().LagunaNeuronHFConfig.from_pretrained(
        pinned_config_dir
    )
    for source in (dict(PINNED_CONFIG), hf_config):
        factory_cls._validate_config(source, NeuronConfig(), DEVICE_TP, True)
    factory_cls._validate_config(
        dict(PINNED_CONFIG), NeuronConfig(quantization="bf16"), DEVICE_TP, True
    )


_LLAMA3_ROPE = {"full_attention": {"rope_type": "llama3", "rope_theta": 5.0e5}}
_PARTIAL_ROPE = {
    "full_attention": dict(
        PINNED_CONFIG["rope_parameters"]["full_attention"], partial_rotary_factor=0.5
    )
}


@pytest.mark.parametrize(
    "override, tp_size",
    [
        pytest.param({"quantization_config": {"quant_method": "fp8"}}, 64, id="fp8"),
        pytest.param({"torch_dtype": "float16"}, 64, id="float16"),
        pytest.param({"gating": "per-token"}, 64, id="gating"),
        pytest.param(
            {"layer_types": ["full_attention"] * 69 + ["sliding_attention"]},
            64,
            id="sliding-layer",
        ),
        pytest.param(
            {"num_attention_heads_per_layer": [64] * 69 + [32]}, 64, id="head-count"
        ),
        pytest.param(
            {"mlp_layer_types": ["dense"] * 70 + ["sparse"]}, 64, id="mlp-len"
        ),
        pytest.param({"mlp_layer_types": ["dense"] * 69 + ["moe"]}, 64, id="mlp-type"),
        pytest.param(
            {"moe_apply_router_weight_on_input": True}, 64, id="weight-on-input"
        ),
        pytest.param({"attention_bias": True}, 64, id="attention-bias"),
        pytest.param({"tie_word_embeddings": True}, 64, id="tied-lm-head"),
        pytest.param({"hidden_act": "gelu"}, 64, id="gelu"),
        pytest.param({"rope_parameters": _LLAMA3_ROPE}, 64, id="llama3-rope"),
        pytest.param({"rope_parameters": _PARTIAL_ROPE}, 64, id="partial-rope"),
        pytest.param({}, 128, id="tp128-heads"),
        pytest.param({}, 48, id="tp48-heads"),
        pytest.param({"num_key_value_heads": 6}, 64, id="kv6-tp64"),
        pytest.param({"vocab_size": 100350}, 64, id="vocab-tp64"),
        pytest.param({"shared_expert_intermediate_size": 1000}, 64, id="shared-tp64"),
    ],
)
def test_factory_rejects_unsupported(override: dict, tp_size: int):
    """The factory refuses each option that the implementation does not have."""
    factory_cls = _local_src.load().LagunaForCausalLM
    with pytest.raises(ValueError):
        factory_cls._validate_config(
            dict(PINNED_CONFIG, **override), NeuronConfig(), tp_size, True
        )


def test_factory_rejects_quantization_and_fp8_kv_cache():
    """A weight quantization or an FP8 KV cache is refused."""
    factory_cls = _local_src.load().LagunaForCausalLM
    with pytest.raises(ValueError, match="quantization"):
        factory_cls._validate_config(
            dict(PINNED_CONFIG), NeuronConfig(quantization="fp8"), DEVICE_TP, True
        )
    for cache_dtype in ("auto", "bfloat16", None):
        factory_cls._validate_kv_cache_dtype(cache_dtype)
    for cache_dtype in ("fp8", "fp8_e4m3"):
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_kv_cache_dtype(cache_dtype)


def test_chunked_prefill_needs_segmented_prefill():
    """A step budget below the model length needs segmented prefill.

    The runner turns segmented prefill on by itself when the step budget is a
    supported segment size. Otherwise a long prompt would prefill in steps
    that do not read the earlier tokens, so the factory refuses it.
    """
    check = _local_src.load().LagunaForCausalLM._validate_prefill_chunking
    # One prefill step for the whole model length.
    check({}, 2048, 2048, "auto")
    # The runner defaults segmented prefill on for a supported step budget.
    check({}, 2048, 9216, "auto")
    # Explicit segment buckets.
    check({"kv_segment_size_buckets": [2048]}, 3000, 9216, "auto")
    # Not a supported segment size: no segmented prefill.
    with pytest.raises(ValueError, match="segmented prefill"):
        check({}, 3000, 9216, "auto")


# =============================================================================
# 4. Checkpoint mappings and the TP 64 / EP 64 geometry
# =============================================================================


def test_checkpoint_mapping_coverage():
    """The mappings use each tensor name of the pinned checkpoint exactly once."""
    mappings_fn = _local_src.load("model").laguna_checkpoint_mappings
    mappings = mappings_fn(
        PINNED_CONFIG["mlp_layer_types"], PINNED_CONFIG["num_experts"]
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
def _fake_tp64_ep64(rank: int):
    """Give the model the TP 64 / EP 64 groups of the device, without processes.

    The TP group has 64 ranks. With ``--enable-expert-parallel`` the EP degree
    is 64 and each EP partition has a TP group of one rank.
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
def test_tp64_ep64_construction(pinned_config_dir, rank: int):
    """The real 70-layer geometry builds at TP 64 / EP 64 with the expected shapes."""
    model_mod = _local_src.load("model")
    hf_config = _local_src.load().LagunaNeuronHFConfig.from_pretrained(
        pinned_config_dir
    )
    with _fake_tp64_ep64(rank), torch.device("meta"):
        model = _local_src.load().LagunaForCausalLM.from_configs(
            hf_config, NeuronConfig()
        )
    assert type(model) is model_mod.LagunaForCausalLM

    hidden, vocab, head_dim = 4096, 100352, 128
    assert len(model.model.layers) == 70
    attn = model.model.layers[0].self_attn
    # 64 Q heads and 8 KV heads: 1 Q head and 1 KV head per rank.
    assert attn.num_attention_heads_per_rank == 1
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 8
    assert tuple(attn.qkv_proj_weight.shape) == (hidden, 3 * head_dim)
    # The per-element gate: one gate per element of the rank's Q head.
    assert tuple(attn.g_proj_weight.shape) == (hidden, head_dim)
    assert tuple(attn.o_proj_weight.shape) == (head_dim, hidden)

    # Layers 0-2: the dense MLP with 16384 / 64 = 256 columns per rank.
    dense = model.model.layers[2].mlp
    assert isinstance(dense, model_mod.LagunaMLP)
    assert tuple(dense.gate_proj_weight.shape) == (hidden, 256)
    assert tuple(dense.down_proj_weight.shape) == (256, hidden)

    # 256 experts over EP 64: 4 complete experts per rank.
    moe = model.model.layers[3].mlp
    assert isinstance(moe, model_mod.LagunaSparseMoe)
    assert (moe.ep_degree, moe.ep_rank, moe.tp_degree) == (DEVICE_TP, rank, 1)
    assert moe.num_local_experts == 4
    assert moe.local_expert_ids() == list(range(4 * rank, 4 * rank + 4))
    assert tuple(moe.router_weight.shape) == (256, hidden)
    assert tuple(moe.e_score_correction_bias.shape) == (256,)
    assert tuple(moe.gate_up_proj_weight.shape) == (4, hidden, 2 * 1024)
    assert tuple(moe.down_proj_weight.shape) == (4, 1024, hidden)
    # The shared expert: 1024 / 64 = 16 columns per rank.
    assert tuple(moe.shared_gate_proj_weight.shape) == (hidden, 16)
    assert tuple(moe.shared_down_proj_weight.shape) == (16, hidden)

    assert tuple(model.model.embed_tokens.weight.shape) == (vocab // DEVICE_TP, hidden)
    assert tuple(model.lm_head.weight.shape) == (vocab // DEVICE_TP, hidden)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())

    # Every parameter has a mapping, and every mapping names a parameter.
    params = {n for n, _ in model.named_parameters()}
    assert set(model.checkpoint_mappings()) == params

    # About 7.3 GB of BF16 weights per rank, within the 24 GiB of HBM of one
    # logical NeuronCore at LNC 2.
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    assert 7.0e9 < weight_bytes < 7.6e9, weight_bytes

    kv_spec = model.get_kv_spec()
    assert len(kv_spec.layers) == 70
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
    factory_cls = _local_src.load().LagunaForCausalLM
    model_cls = _local_src.load("model").LagunaForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    hf_config = _local_src.load().LagunaNeuronHFConfig.from_pretrained(checkpoint)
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
        "unmapped": sorted(set(params) - set(mappings)),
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
    # The tiny checkpoint has 1 KV head: every rank holds it.
    assert hf_config.num_key_value_heads == 1
    shared = hf_config.shared_expert_intermediate_size // ws
    dense = hf_config.intermediate_size // ws
    vocab = hf_config.vocab_size // ws
    rows = slice(rank * q_size, (rank + 1) * q_size)

    tensors = _utils.read_checkpoint_tensors(checkpoint)
    prefix = "model.layers.1"
    attn = f"{prefix}.self_attn"
    layer = model.model.layers[1]
    dense_layer = model.model.layers[0]

    def expert(name: str, e: int) -> torch.Tensor:
        return tensors[f"{prefix}.mlp.experts.{e}.{name}.weight"]

    def t(name: str) -> torch.Tensor:
        return tensors[name]

    expected = {
        "router": t(f"{prefix}.mlp.gate.weight"),
        "bias": t(f"{prefix}.mlp.experts.e_score_correction_bias"),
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
        "shared_gate": t(f"{prefix}.mlp.shared_expert.gate_proj.weight")[
            rank * shared : (rank + 1) * shared
        ].T,
        "shared_up": t(f"{prefix}.mlp.shared_expert.up_proj.weight")[
            rank * shared : (rank + 1) * shared
        ].T,
        "shared_down": t(f"{prefix}.mlp.shared_expert.down_proj.weight")[
            :, rank * shared : (rank + 1) * shared
        ].T,
        "dense_gate": t("model.layers.0.mlp.gate_proj.weight")[
            rank * dense : (rank + 1) * dense
        ].T,
        "dense_down": t("model.layers.0.mlp.down_proj.weight")[
            :, rank * dense : (rank + 1) * dense
        ].T,
        "qkv": torch.cat(
            [
                t(f"{attn}.q_proj.weight")[rows].T,
                t(f"{attn}.k_proj.weight").T,
                t(f"{attn}.v_proj.weight").T,
            ],
            dim=1,
        ),
        "g": t(f"{attn}.g_proj.weight")[rows].T,
        "o": t(f"{attn}.o_proj.weight")[:, rows].T,
        "q_norm": t(f"{attn}.q_norm.weight"),
        "k_norm": t(f"{attn}.k_norm.weight"),
        "post_norm": t(f"{prefix}.post_attention_layernorm.weight"),
        "final_norm": t("model.norm.weight"),
        "embed": t("model.embed_tokens.weight")[rank * vocab : (rank + 1) * vocab],
        "lm_head": t("lm_head.weight")[rank * vocab : (rank + 1) * vocab],
    }
    actual = {
        "router": layer.mlp.router_weight,
        "bias": layer.mlp.e_score_correction_bias,
        "gate_up": layer.mlp.gate_up_proj_weight,
        "down": layer.mlp.down_proj_weight,
        "shared_gate": layer.mlp.shared_gate_proj_weight,
        "shared_up": layer.mlp.shared_up_proj_weight,
        "shared_down": layer.mlp.shared_down_proj_weight,
        "dense_gate": dense_layer.mlp.gate_proj_weight,
        "dense_down": dense_layer.mlp.down_proj_weight,
        "qkv": layer.self_attn.qkv_proj_weight,
        "g": layer.self_attn.g_proj_weight,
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
    outputs = [torch.as_tensor(o) for o in executor.collect(COLLECT_TIMEOUT_S)]
    num_experts = TINY_OVERRIDES["num_experts"]
    local = num_experts // TINY_TP if ep else num_experts
    for counts in outputs:
        assert counts[0].item() == TINY_OVERRIDES["num_hidden_layers"]
        assert counts[2].item() == local


# =============================================================================
# 7. The reference loader of the integration test
# =============================================================================


def test_reference_loader_matches_manual_load(tiny_checkpoint):
    """``NativeLagunaReference`` loads every weight of the hand-built reference.

    The integration test computes its goldens with ``NativeLagunaReference``:
    ``from_pretrained`` of the transformers class, which converts the
    per-expert tensors, the correction bias and the shared expert of the Hub
    layout. The hand-built reference reads the same tensors without that
    conversion, so equal state dicts show that the conversion loads every
    weight to the right place.
    """
    loader = _utils.NativeLagunaReference()
    for dtype in (torch.float32, torch.bfloat16):
        loaded = loader(
            tiny_checkpoint, dtype, config=_utils.native_config(tiny_checkpoint)
        )
        manual = _utils.load_hf_reference(tiny_checkpoint, dtype)
        assert type(loaded.config) is _utils.native_config_class()
        got, want = loaded.state_dict(), manual.state_dict()
        assert set(got) == set(want)
        for name, tensor in want.items():
            assert got[name].dtype == dtype, name
            assert torch.equal(got[name], tensor), name
