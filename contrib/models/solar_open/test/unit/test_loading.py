# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Solar-Open loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint with the factory of ``src/``, and the
   factory satisfies vLLM's model protocol for a text generation model.
2. ``test_config_parse``: the config of ``src/`` for the pinned
   ``config.json``, read through transformers and as raw JSON, keeps the MoE,
   attention and YaRN RoPE fields.
3. ``test_factory_rejects_unsupported``: the factory refuses the options that
   this implementation does not have.
4. ``test_checkpoint_mapping_coverage``: at the TP 32 / EP 32 layout of the
   integration test, the mappings of the 48 layers and 128 experts use each
   tensor name of the pinned checkpoint index, and each expert tensor loads on
   exactly one rank. The test compares with a fingerprint of the index names,
   so it needs no download.
5. ``test_expert_loader_layout``: the expert loaders stack gate/up and down in
   the layout of the MoE kernels and keep the values.
6. ``test_full_model_load``: a TP 2 / EP 2 CPU load of the tiny random-weight
   checkpoint through ``load_weights``, checked against slices that the test
   takes from the checkpoint itself.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar_open/test/unit/test_loading.py -v
"""

import importlib.util
import pathlib
import sys
import tomllib
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron import envs
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_solar_open_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("solar_open_test_utils")

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

MODEL_DIR = pathlib.Path(__file__).resolve().parents[2]

# The parameters without a mapping load the checkpoint tensor of the same name.
TOP_LEVEL = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
LAYER_NORMS = ("input_layernorm", "post_attention_layernorm")

# The layout of the integration test: TP 32 with EP 32.
DEVICE_TP = 32


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return utils.write_pinned_config(str(tmp_path_factory.mktemp("solar_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return utils.make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_solar")))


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

    factory_cls = _local_src.load().SolarOpenForCausalLM
    plugin = _local_src.load("plugin")

    assert utils.PINNED_CONFIG["architectures"] == [utils.ARCHITECTURE]
    assert getattr(_local_src.load(), utils.ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {utils.ARCHITECTURE}."
    )

    # The entry point registers the lazy "<package>.factory:<class>" string.
    # The package name comes from pyproject.toml.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [
        (utils.ARCHITECTURE, "solar_open_neuron.factory:SolarOpenForCausalLM")
    ]
    with open(MODEL_DIR / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"solar_open_neuron": "solar_open_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "solar_open_neuron": "src"
    }

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    monkeypatch.undo()
    ModelRegistry.register_model(utils.ARCHITECTURE, factory_cls)
    assert utils.ARCHITECTURE in ModelRegistry.get_supported_archs()


# =============================================================================
# 2. Config
# =============================================================================


def _check_real_geometry(config) -> None:
    assert config.num_hidden_layers == 48
    assert config.hidden_size == 4096
    assert config.num_attention_heads == 64
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.vocab_size == 196608
    assert config.n_routed_experts == 128
    assert config.n_shared_experts == 1
    assert config.num_experts_per_tok == 8
    assert config.moe_intermediate_size == 1280
    assert config.shared_intermediate_size == 1280
    assert config.norm_topk_prob is True
    assert config.routed_scaling_factor == 1.0
    assert config.rms_norm_eps == 1e-5
    assert config.rope_theta == 1_000_000
    assert config.max_position_embeddings == 131072
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16
    assert config.rope_type == "yarn"
    assert config.rope_scaling["factor"] == 2.0
    assert config.rope_scaling["original_max_position_embeddings"] == 65536


def test_config_parse(pinned_config_dir):
    """The config of src/ keeps the fields of the pinned config.json."""
    config_cls = _local_src.load("config").SolarOpenConfig
    neuron_config = NeuronConfig()

    # Through transformers (transformers 5 moves the RoPE settings into
    # rope_parameters), as the model runner reads it.
    hf_config = utils.load_hf_config(pinned_config_dir)
    config = config_cls.from_configs(hf_config, neuron_config)
    _check_real_geometry(config)
    assert config.neuron_config is neuron_config

    # As raw JSON, from a path and from a dict.
    _check_real_geometry(
        config_cls.from_configs(str(pathlib.Path(pinned_config_dir) / "config.json"))
    )
    _check_real_geometry(config_cls.from_configs(dict(utils.PINNED_CONFIG)))

    # The real geometry equals the dataclass defaults, so a field that the
    # conversion drops would still pass above. Values that differ from every
    # default must come through, through transformers and as raw JSON.
    tiny = utils.tiny_raw_config(rope_theta=5.0e5, routed_scaling_factor=2.5)
    tiny_dir = utils.write_config(str(pathlib.Path(pinned_config_dir) / "tiny"), tiny)
    for source in (utils.load_hf_config(tiny_dir), tiny):
        config = config_cls.from_configs(source, neuron_config)
        for key in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "moe_intermediate_size",
            "n_routed_experts",
            "num_experts_per_tok",
            "vocab_size",
            "max_position_embeddings",
        ):
            assert getattr(config, key) == tiny[key], (key, type(source))
        assert config.rope_theta == 5.0e5
        assert config.routed_scaling_factor == 2.5
        assert config.rope_scaling["original_max_position_embeddings"] == 2048


# =============================================================================
# 3. Factory validation
# =============================================================================

UNSUPPORTED = [
    ({"torch_dtype": "float16"}, "bfloat16 only"),
    ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
    ({"n_group": 4}, "n_group == 1"),
    ({"topk_group": 2}, "topk_group == 1"),
    ({"first_k_dense_replace": 1}, "first_k_dense_replace"),
    ({"tie_word_embeddings": True}, "untied lm_head"),
    ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
    ({"attention_bias": True}, "attention_bias"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"rope_scaling": {"type": "longrope", "factor": 2.0}}, "RoPE type"),
]


def test_factory_rejects_unsupported(pinned_config_dir):
    """The factory refuses each option that the implementation does not have."""
    factory = _local_src.load("factory")

    # The pinned config passes, as a dict and through transformers.
    factory.validate_config(dict(utils.PINNED_CONFIG))
    factory.validate_config(utils.load_hf_config(pinned_config_dir))
    assert factory.rope_type_of(utils.load_hf_config(pinned_config_dir)) == "yarn"

    for override, message in UNSUPPORTED:
        with pytest.raises(ValueError, match=message):
            factory.validate_config(dict(utils.PINNED_CONFIG, **override))

    factory.validate_neuron_config(None)
    factory.validate_neuron_config(NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="BF16 weights only"):
        factory.validate_neuron_config(NeuronConfig(quantization="mxfp4"))


def test_prefill_config_check():
    """A prompt that needs two prefill steps needs segmented prefill.

    Without segmented prefill the prefill attends only to the tokens of its
    own step, so the factory refuses a step budget below the model length.
    """
    check = _local_src.load("factory").check_prefill_config

    # One-step prefill: the step budget holds the whole model length.
    check(9216, 9216, {}, "auto")
    check(9216, 16384, {}, "bfloat16")
    # Segmented prefill on: by default for a supported step budget, or by
    # explicit KV segment buckets.
    check(9216, 2048, {}, "auto")
    check(9216, 3000, {"kv_segment_size_buckets": [2048]}, "auto")
    # Segmented prefill off with a smaller step budget.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(9216, 3000, {}, "auto")
    # FP8 KV cache.
    with pytest.raises(ValueError, match="BF16 KV cache only"):
        check(9216, 9216, {}, "fp8_e4m3")


# =============================================================================
# 4. Checkpoint coverage
# =============================================================================


def test_checkpoint_mapping_coverage():
    """The TP 32 / EP 32 mappings use every pinned checkpoint tensor name.

    Each expert tensor loads on exactly one EP rank, and each other mapped
    tensor loads on every rank.
    """
    model_mod = _local_src.load("model")
    layers = utils.PINNED_CONFIG["num_hidden_layers"]
    experts = utils.PINNED_CONFIG["n_routed_experts"]
    per_rank = experts // DEVICE_TP
    assert per_rank * DEVICE_TP == experts

    expert_loads: dict[str, int] = {}
    shared: set[str] = set(TOP_LEVEL)
    for layer in range(layers):
        for norm in LAYER_NORMS:
            shared.add(f"model.layers.{layer}.{norm}.weight")
        for ep_rank in range(DEVICE_TP):
            first = ep_rank * per_rank
            holder = SimpleNamespace(
                mlp=SimpleNamespace(local_expert_range=range(first, first + per_rank))
            )
            for name, keys in model_mod._layer_mappings(layer, holder).items():
                keys = keys if isinstance(keys, list) else [keys]
                if name.endswith(("mlp.gate_up_proj_weight", "mlp.down_proj_weight")):
                    for key in keys:
                        expert_loads[key] = expert_loads.get(key, 0) + 1
                else:
                    shared.update(keys)

    assert set(expert_loads.values()) == {1}, "An expert tensor loads twice."
    assert len(expert_loads) == layers * experts * 3
    assert not set(expert_loads) & shared
    assert utils.names_fingerprint(set(expert_loads) | shared) == (
        utils.NUM_CHECKPOINT_TENSORS,
        utils.CHECKPOINT_NAMES_SHA256,
    )


# =============================================================================
# 5. Expert loader layout
# =============================================================================


class _Slice:
    """A checkpoint slice: ``slice[:]`` returns the tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


def test_expert_loader_layout():
    """The expert loaders stack in the kernel layout and keep the values."""
    loaders = _local_src.load("weight_loaders")
    hidden, inter, local = 16, 8, 3
    torch.manual_seed(0)
    gate = [torch.randn(inter, hidden, dtype=torch.bfloat16) for _ in range(local)]
    up = [torch.randn(inter, hidden, dtype=torch.bfloat16) for _ in range(local)]
    down = [torch.randn(hidden, inter, dtype=torch.bfloat16) for _ in range(local)]

    gate_up = loaders.expert_gate_up_loader(local).transform(
        [_Slice(t) for t in gate + up], 0
    )
    stacked_down = loaders.expert_down_loader(local).transform(
        [_Slice(t) for t in down], 0
    )
    assert gate_up.shape == (local, hidden, 2, inter)
    assert stacked_down.shape == (local, inter, hidden)
    for e in range(local):
        assert torch.equal(gate_up[e, :, 0, :], gate[e].T)
        assert torch.equal(gate_up[e, :, 1, :], up[e].T)
        assert torch.equal(stacked_down[e], down[e].T)

    with pytest.raises(ValueError, match="expects 6"):
        loaders.expert_gate_up_loader(local).transform([_Slice(t) for t in gate], 0)
    keys = loaders.local_expert_keys("model.layers.3", range(4, 6))
    assert keys["gate_up_proj_weight"] == [
        "model.layers.3.mlp.experts.4.gate_proj.weight",
        "model.layers.3.mlp.experts.5.gate_proj.weight",
        "model.layers.3.mlp.experts.4.up_proj.weight",
        "model.layers.3.mlp.experts.5.up_proj.weight",
    ]
    assert keys["down_proj_weight"] == [
        "model.layers.3.mlp.experts.4.down_proj.weight",
        "model.layers.3.mlp.experts.5.down_proj.weight",
    ]


# =============================================================================
# 6. Full load of the tiny checkpoint
# =============================================================================


def _parameter_names(num_layers: int) -> list[str]:
    """Return the parameter names of the tiny model, in a fixed order."""
    names = sorted(TOP_LEVEL)
    for layer in range(num_layers):
        p = f"model.layers.{layer}"
        names += [f"{p}.{norm}.weight" for norm in LAYER_NORMS]
        names += [f"{p}.self_attn.qkv_proj_weight", f"{p}.self_attn.o_proj_weight"]
        names += [
            f"{p}.mlp.{name}"
            for name in (
                "router_weight",
                "e_score_correction_bias",
                "gate_up_proj_weight",
                "down_proj_weight",
                "shared_gate_proj_weight",
                "shared_up_proj_weight",
                "shared_down_proj_weight",
            )
        ]
    return names


class _Shards(torch.nn.Module):
    """Return the rank, its expert range and its loaded parameters.

    ``MPExecutor`` returns tensors only, so the parameters come back in the
    order of ``_parameter_names``. The worker checks that the model has exactly
    these parameters.
    """

    def __init__(self, model: torch.nn.Module, names: list[str]):
        super().__init__()
        self.model = model
        self.names = names

    def forward(self) -> tuple:
        state = self.model.state_dict()
        assert sorted(state) == sorted(self.names), sorted(set(state) ^ set(self.names))
        experts = self.model.model.layers[0].mlp.local_expert_range
        header = torch.tensor([dist.get_rank(), experts.start, experts.stop])
        return (header, *[state[name].detach().clone() for name in self.names])


def _load_shards(checkpoint: str) -> torch.nn.Module:
    """Top-level picklable model load: the full tiny model of this rank."""
    hf_config = utils.load_hf_config(checkpoint)
    neuron_config = NeuronConfig(on_device_sampling_config=None)
    with torch.device("meta"):
        model = _local_src.load().SolarOpenForCausalLM.from_configs(
            hf_config, neuron_config
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return _Shards(model, _parameter_names(hf_config.num_hidden_layers))


def test_full_model_load(tiny_checkpoint):
    """Every parameter of each rank holds its slice of the checkpoint."""
    from vllm_neuron.utils.executor import MPExecutor

    raw = utils.read_checkpoint_tensors(tiny_checkpoint)
    config = utils.tiny_raw_config()
    heads, kv_heads, head_dim = 4, 2, 128
    q_rank = heads // utils.TINY_TP * head_dim
    kv_rank = kv_heads // utils.TINY_TP * head_dim
    vocab_rank = config["vocab_size"] // utils.TINY_TP

    executor = MPExecutor(
        world_size=utils.TINY_TP,
        model_load=partial(_load_shards, checkpoint=tiny_checkpoint),
        device="cpu",
        ep_degree=utils.TINY_TP,
    )
    executor.dispatch()
    outputs = executor.collect(utils.COLLECT_TIMEOUT_S)
    names = _parameter_names(config["num_hidden_layers"])
    assert sorted(int(out[0][0]) for out in outputs) == list(range(utils.TINY_TP))

    for out in outputs:
        rank, first, stop = (int(x) for x in out[0])
        state = dict(zip(names, out[1:], strict=True))
        assert (first, stop) == (rank * 4, rank * 4 + 4)
        vocab = slice(rank * vocab_rank, (rank + 1) * vocab_rank)
        assert torch.equal(
            state["model.embed_tokens.weight"], raw["model.embed_tokens.weight"][vocab]
        )
        assert torch.equal(state["lm_head.weight"], raw["lm_head.weight"][vocab])
        assert torch.equal(state["model.norm.weight"], raw["model.norm.weight"])
        for layer in range(config["num_hidden_layers"]):
            p = f"model.layers.{layer}"
            for norm in LAYER_NORMS:
                assert torch.equal(
                    state[f"{p}.{norm}.weight"], raw[f"{p}.{norm}.weight"]
                )
            attn = f"{p}.self_attn"
            qkv = state[f"{attn}.qkv_proj_weight"]
            q = raw[f"{attn}.q_proj.weight"][rank * q_rank : (rank + 1) * q_rank]
            k = raw[f"{attn}.k_proj.weight"][rank * kv_rank : (rank + 1) * kv_rank]
            v = raw[f"{attn}.v_proj.weight"][rank * kv_rank : (rank + 1) * kv_rank]
            assert torch.equal(qkv, torch.cat([q, k, v]).T)
            o = raw[f"{attn}.o_proj.weight"][:, rank * q_rank : (rank + 1) * q_rank]
            assert torch.equal(state[f"{attn}.o_proj_weight"], o.T)

            mlp = f"{p}.mlp"
            assert state[f"{mlp}.router_weight"].dtype == torch.float32
            assert torch.equal(
                state[f"{mlp}.router_weight"], raw[f"{mlp}.gate.weight"].float()
            )
            bias = state[f"{mlp}.e_score_correction_bias"]
            assert bias.dtype == torch.float32
            assert torch.equal(bias, raw[f"{mlp}.gate.e_score_correction_bias"])
            for proj in ("gate", "up", "down"):
                assert torch.equal(
                    state[f"{mlp}.shared_{proj}_proj_weight"],
                    raw[f"{mlp}.shared_experts.{proj}_proj.weight"].T,
                )
            for i, e in enumerate(range(first, stop)):
                gate_up = state[f"{mlp}.gate_up_proj_weight"][i]
                assert torch.equal(
                    gate_up[:, 0], raw[f"{mlp}.experts.{e}.gate_proj.weight"].T
                )
                assert torch.equal(
                    gate_up[:, 1], raw[f"{mlp}.experts.{e}.up_proj.weight"].T
                )
                assert torch.equal(
                    state[f"{mlp}.down_proj_weight"][i],
                    raw[f"{mlp}.experts.{e}.down_proj.weight"].T,
                )
