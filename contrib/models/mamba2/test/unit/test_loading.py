# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-2 (Mamba-Codestral-7B) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model. The factory is neither
   attention-free nor hybrid for vLLM, because its state lives in paged
   cache blocks.
2. ``test_config_parse``: the ``Mamba2Config`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON).
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the engine settings that the state layout cannot serve. It passes the
   engine's block size to the model.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the 8 SSM groups build with the expected shard shapes; other TP
   sizes stop with a clear error.
5. ``test_kv_spec`` and ``test_bind_kv_cache_checks_the_block_shape``: one
   paged cache for each mixer, with the head count that holds one state per
   block, and the shape checks of ``bind_kv_cache``.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a
   checkpoint tensor, and the mappings use each tensor of the HF model. The
   HF tensor names come from an HF model built on the meta device.
7. ``test_in_proj_loader_transform`` and ``test_conv_loader_transform``: the
   loaders rebuild the ``[z | x | B | C | dt]`` and ``[x | B | C]`` shards
   of each rank. The tests use mock slices.
8. ``test_checkpoint_reads_the_indexed_files``: the checkpoint reads only the
   shards that ``model.safetensors.index.json`` names.
9. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against the tensors that the
   test reads from the safetensors files.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mamba2/test/unit/test_loading.py -v
"""

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from mamba2_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    PINNED_CONFIG,
    TINY_OVERRIDES,
    TINY_TP,
    UNINDEXED_FILE,
    checkpoint_tensors,
    make_tiny_checkpoint,
    write_pinned_config,
)

COLLECT_TIMEOUT_S = 1800.0

# Mamba-Codestral geometry: intermediate I, B/C width G*N, heads H.
_I, _GN, _H, _HIDDEN = 8192, 8 * 128, 128, 4096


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
    """Give the model code and its parallel layers the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The embedding and
    the LM head read the size and rank of their process group through
    ``torch.distributed``; the fake below answers for those modules only.
    """
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
    )
    for module in (cpl, embedding):
        monkeypatch.setattr(module, "dist", fake_dist)


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _engine_config(
    block_size: int = 2048,
    cache_dtype: str = "auto",
    prefix_caching: bool = False,
    speculative: bool = False,
    dtype: torch.dtype = torch.bfloat16,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype=cache_dtype,
            enable_prefix_caching=prefix_caching,
        ),
        model_config=SimpleNamespace(dtype=dtype),
        speculative_config=object() if speculative else None,
    )


def _build_model(directory: str, tp_size: int, monkeypatch, block_size: int = 2048):
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        return src_module("model").Mamba2ForCausalLM.from_configs(
            _hf_config(directory), NeuronConfig(), block_size=block_size
        )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("mamba2_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mamba2")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import (
        has_inner_state,
        is_attention_free,
        is_hybrid,
    )
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().Mamba2ForCausalLM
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
    assert calls == [(ARCHITECTURE, "mamba2_neuron.factory:Mamba2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'mamba2_neuron = "mamba2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"mamba2_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    # The state is in paged cache blocks (LayerSpec), so vLLM must plan an
    # ordinary paged cache: the class declares no attention-free, hybrid or
    # inner-state interface.
    assert not is_attention_free(factory_cls)
    assert not is_hybrid(factory_cls)
    assert not has_inner_state(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The Mamba2Config of the pinned config.json has the real geometry."""
    config_cls = src_module("config").Mamba2Config
    from_hf = config_cls.from_configs(_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == 32768
        assert config.hidden_size == _HIDDEN
        assert config.num_hidden_layers == 64
        assert config.expand == 2
        assert config.num_heads == _H
        assert config.head_dim == 64
        assert config.n_groups == 8
        assert config.state_size == 128
        assert config.conv_kernel == 4
        assert config.intermediate_size == _I
        assert config.conv_dim == _I + 2 * _GN
        assert config.layer_norm_epsilon == 1e-5
        assert config.residual_in_fp32 is True
        assert config.tie_word_embeddings is False
        assert config.time_step_limit == (0.0, float("inf"))
        assert config.use_bias is False
        assert config.use_conv_bias is True
        assert config.hidden_act == "silu"
        assert config.torch_dtype == torch.bfloat16


# =============================================================================
# 3. Factory refusals
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"use_bias": True}, "use_bias=True is not supported"),
        ({"use_conv_bias": False}, "use_conv_bias=False is not supported"),
        ({"hidden_act": "gelu"}, "Activation 'gelu' is not supported"),
        ({"quantization_config": {"quant_method": "fp8"}}, "no quantized weight"),
        ({"head_dim": 32}, "is not equal to expand"),
        ({"torch_dtype": torch.float32}, "reads bfloat16 checkpoints only"),
    ],
)
def test_factory_refuses_unsupported_config(pinned_config_dir, override, message):
    hf_config = _hf_config(pinned_config_dir)
    for key, value in override.items():
        setattr(hf_config, key, value)
    with pytest.raises(ValueError, match=message):
        src_package().Mamba2ForCausalLM.from_configs(hf_config, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="supports no neuron_config quantization"):
        src_package().Mamba2ForCausalLM.from_configs(
            _hf_config(pinned_config_dir), neuron_config
        )


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(cache_dtype="fp8"), "Leave it unset"),
        (_engine_config(prefix_caching=True), "--no-enable-prefix-caching"),
        (_engine_config(speculative=True), "speculative decoding"),
        (_engine_config(dtype=torch.float32), "Pass --dtype bfloat16"),
    ],
)
def test_factory_refuses_engine_config(monkeypatch, pinned_config_dir, engine, message):
    """The factory reads the engine config and refuses what the state cannot serve."""
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    with pytest.raises(ValueError, match=message):
        src_package().Mamba2ForCausalLM.from_configs(
            _hf_config(pinned_config_dir), NeuronConfig()
        )


@pytest.mark.parametrize("cache_dtype, block_size", [("auto", 2048), ("bfloat16", 32)])
def test_factory_accepts_engine_config(
    monkeypatch, pinned_config_dir, cache_dtype, block_size
):
    """The tested engine settings build the model with the engine's block size."""
    engine = _engine_config(cache_dtype=cache_dtype, block_size=block_size)
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_package().Mamba2ForCausalLM.from_configs(
            _hf_config(pinned_config_dir), NeuronConfig()
        )
    assert type(model) is src_module("model").Mamba2ForCausalLM
    assert model.block_size == block_size
    assert model.config.torch_dtype == torch.bfloat16


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """Each rank holds 8 / TP SSM groups, 128 / TP heads and 32768 / TP rows."""
    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    i, gn, h = _I // tp_size, _GN // tp_size, _H // tp_size
    mixer = model.backbone.layers[0].mixer
    assert mixer.n_groups == 8 // tp_size
    assert mixer.num_heads == h
    assert tuple(mixer.in_proj_weight.shape) == (_HIDDEN, 2 * i + 2 * gn + h)
    assert tuple(mixer.conv1d_weight.shape) == (i + 2 * gn, 4)
    assert mixer.conv1d_weight.dtype == torch.float32
    assert tuple(mixer.conv1d_bias.shape) == (i + 2 * gn,)
    for name in ("A_log", "D", "dt_bias"):
        param = getattr(mixer, name)
        assert tuple(param.shape) == (h,)
        assert param.dtype == torch.float32
    assert tuple(mixer.norm_weight.shape) == (i,)
    assert tuple(mixer.out_proj_weight.shape) == (i, _HIDDEN)
    assert mixer.conv_state_shape == (i + 2 * gn, 3)
    assert mixer.ssm_state_shape == (h, 64, 128)
    assert tuple(model.backbone.embeddings.weight.shape) == (32768 // tp_size, _HIDDEN)
    assert tuple(model.lm_head.weight.shape) == (32768 // tp_size, _HIDDEN)
    assert len(model.backbone.layers) == 64


@pytest.mark.parametrize("tp_size", [3, 16])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    with pytest.raises(ValueError, match="n_groups \\(8\\) is not divisible"):
        _build_model(pinned_config_dir, tp_size, monkeypatch)


# =============================================================================
# 5. KV spec
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, block_size, heads",
    [(8, 2048, 1), (8, 32, 33), (4, 2048, 2), (1, 2048, 5)],
)
def test_kv_spec(monkeypatch, pinned_config_dir, tp_size, block_size, heads):
    """One paged cache for each mixer, with heads for one state per block.

    A state of one rank is ``(128 / tp) * 64 * 128`` SSM values and
    ``(10240 / tp) * 3`` conv values, all float32. One head of a block holds
    ``block_size * 128`` values.
    """
    from vllm_neuron.model.kv_cache import LayerSpec

    model = _build_model(pinned_config_dir, tp_size, monkeypatch, block_size)
    spec = model.get_kv_spec()
    assert [layer.name for layer in spec.layers] == [
        f"layers.{i}.mixer" for i in range(64)
    ]
    cells = (_H // tp_size) * 64 * 128 + ((_I + 2 * _GN) // tp_size) * 3
    per_head = block_size * 128
    for layer in spec.layers:
        assert type(layer) is LayerSpec
        assert layer.num_kv_heads == heads
        assert layer.head_size == 128
        assert layer.dtype == torch.bfloat16
        assert layer.sliding_window_size is None
        assert layer.key_only is False
        assert heads * per_head >= cells > (heads - 1) * per_head


def test_bind_kv_cache_checks_the_block_shape(monkeypatch, pinned_config_dir):
    """bind_kv_cache binds [blocks, 1, 2048, 128] BF16 caches and refuses others."""
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch, block_size=2048)
    names = [layer.name for layer in model.get_kv_spec().layers]

    def caches(block_size: int, dtype=torch.bfloat16):
        return {
            n: [torch.zeros(3, 1, block_size, 128, dtype=dtype, device="meta")] * 2
            for n in names
        }

    with pytest.raises(ValueError, match="The state layout needs"):
        model.bind_kv_cache(caches(32))
    with pytest.raises(ValueError, match="The state layout needs torch.bfloat16"):
        model.bind_kv_cache(caches(2048, torch.float16))
    with pytest.raises(KeyError, match="not initialized"):
        model.bind_kv_cache({})
    bound = caches(2048)
    model.bind_kv_cache(bound)
    mixer = model.backbone.layers[5].mixer
    assert mixer.k_cache is bound["layers.5.mixer"][0]
    assert mixer.v_cache is bound["layers.5.mixer"][1]


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir):
    """Each parameter maps to an HF tensor, and each HF tensor is used."""
    from transformers import Mamba2ForCausalLM as HFMamba2ForCausalLM

    hf_config = _hf_config(pinned_config_dir)
    with torch.device("meta"):
        hf_names = set(HFMamba2ForCausalLM(hf_config).state_dict())

    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    mappings = model.checkpoint_key_mappings()
    used = {mappings[name] for name, _ in model.named_parameters()}
    assert used == hf_names
    # The index of the pinned checkpoint names 579 tensors: the embedding,
    # the final norm, the LM head and 9 tensors in each of the 64 layers.
    assert len(hf_names) == 3 + 9 * 64


# =============================================================================
# 7. Loader transforms
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_in_proj_loader_transform(monkeypatch, pinned_config_dir, tp_size: int):
    """Rank r gets [z_r | x_r | B_r | C_r | dt_r] of [z | x | B | C | dt], transposed."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    mixer = model.backbone.layers[0].mixer
    rows = 2 * _I + 2 * _GN + _H
    full = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    i, gn, h = _I // tp_size, _GN // tp_size, _H // tp_size
    offsets = (0, _I, 2 * _I, 2 * _I + _GN, 2 * _I + 2 * _GN)
    widths = (i, i, gn, gn, h)
    loader = get_weight_loader(mixer.in_proj_weight)
    for rank in range(tp_size):
        shard = loader.load([MockSlice(full)], rank)
        expected = torch.cat(
            [full[o + rank * w : o + (rank + 1) * w] for o, w in zip(offsets, widths)]
        ).T
        assert torch.equal(shard, expected)


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_conv_loader_transform(monkeypatch, pinned_config_dir, tp_size: int):
    """Rank r gets the [x_r | B_r | C_r] channels of the conv weight and bias."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    mixer = model.backbone.layers[0].mixer
    channels = _I + 2 * _GN
    weight = torch.arange(channels * 4, dtype=torch.float32).reshape(channels, 1, 4)
    bias = torch.arange(channels, dtype=torch.float32)
    i, gn = _I // tp_size, _GN // tp_size
    offsets, widths = (0, _I, _I + _GN), (i, gn, gn)
    for rank in range(tp_size):

        def select(t, r=rank):
            return torch.cat(
                [t[o + r * w : o + (r + 1) * w] for o, w in zip(offsets, widths)]
            )

        w_shard = get_weight_loader(mixer.conv1d_weight).load([MockSlice(weight)], rank)
        b_shard = get_weight_loader(mixer.conv1d_bias).load([MockSlice(bias)], rank)
        assert torch.equal(w_shard, select(weight).reshape(-1, 4))
        assert torch.equal(b_shard, select(bias))


# =============================================================================
# 8. Indexed checkpoint
# =============================================================================


def test_checkpoint_reads_the_indexed_files(tiny_checkpoint, tmp_path):
    """The checkpoint reads the index shards, not the second weight file."""
    import json
    import shutil

    checkpoint_cls = src_module("checkpoint").IndexedSafetensorsCheckpoint
    with open(os.path.join(tiny_checkpoint, "model.safetensors.index.json")) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    assert len(shards) > 1
    files = sorted(f for f in os.listdir(tiny_checkpoint) if f.endswith(".safetensors"))
    assert files == sorted(shards + [UNINDEXED_FILE])

    checkpoint = checkpoint_cls(tiny_checkpoint)
    assert checkpoint._safetensor_file_names == shards

    # A checkpoint without an index keeps all of its files.
    single = tmp_path / "single"
    single.mkdir()
    shutil.copy(os.path.join(tiny_checkpoint, UNINDEXED_FILE), single)
    assert checkpoint_cls(str(single))._safetensor_file_names == [UNINDEXED_FILE]

    # A shard that the index names but the folder lacks stops the load.
    partial_dir = tmp_path / "partial"
    shutil.copytree(tiny_checkpoint, partial_dir)
    os.remove(partial_dir / shards[0])
    with pytest.raises(FileNotFoundError, match="Download every shard"):
        checkpoint_cls(str(partial_dir))


# =============================================================================
# 9. Full load at TP 2
# =============================================================================


class _LoadReport(torch.nn.Module):
    """Return the loaded parameters of a model, in ``named_parameters`` order."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self):
        return tuple(v.detach().clone() for _, v in self.model.named_parameters())


def _full_model_load(checkpoint: str) -> torch.nn.Module:
    """MPExecutor ``model_load``: build the model on meta and load it on CPU."""
    from transformers import AutoConfig

    from _local_src import src_module as module

    with torch.device("meta"):
        model = module("model").Mamba2ForCausalLM.from_configs(
            AutoConfig.from_pretrained(checkpoint),
            NeuronConfig(on_device_sampling_config=None),
            block_size=32,
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    assert dist.get_world_size() == TINY_TP
    return _LoadReport(model)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(monkeypatch, tiny_checkpoint):
    """Each rank holds its shard of every checkpoint tensor, in its dtype."""
    from vllm_neuron.utils.executor import MPExecutor

    # The parameter names, in the order of named_parameters on each rank.
    with monkeypatch.context() as m:
        names = [
            n for n, _ in _build_model(tiny_checkpoint, TINY_TP, m).named_parameters()
        ]

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    reports = [
        dict(zip(names, report, strict=True))
        for report in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]
    assert len(reports) == TINY_TP

    ckpt = checkpoint_tensors(tiny_checkpoint)
    hidden = TINY_OVERRIDES["hidden_size"]
    full_i = TINY_OVERRIDES["expand"] * hidden
    full_gn = TINY_OVERRIDES["n_groups"] * TINY_OVERRIDES["state_size"]
    full_h = TINY_OVERRIDES["num_heads"]
    i, gn, h = full_i // TINY_TP, full_gn // TINY_TP, full_h // TINY_TP
    v = TINY_OVERRIDES["vocab_size"] // TINY_TP
    for rank, params in enumerate(reports):

        def part(t, offsets, widths, r=rank):
            return torch.cat(
                [t[o + r * w : o + (r + 1) * w] for o, w in zip(offsets, widths)]
            )

        vocab = slice(rank * v, (rank + 1) * v)
        assert torch.equal(
            params["backbone.embeddings.weight"],
            ckpt["backbone.embeddings.weight"][vocab],
        )
        assert torch.equal(params["lm_head.weight"], ckpt["lm_head.weight"][vocab])
        assert torch.equal(
            params["backbone.norm_f.weight"], ckpt["backbone.norm_f.weight"]
        )
        for layer in range(TINY_OVERRIDES["num_hidden_layers"]):
            p = f"backbone.layers.{layer}"
            m = f"{p}.mixer"
            assert torch.equal(params[f"{p}.norm.weight"], ckpt[f"{p}.norm.weight"])
            in_proj = part(
                ckpt[f"{m}.in_proj.weight"],
                (0, full_i, 2 * full_i, 2 * full_i + full_gn, 2 * full_i + 2 * full_gn),
                (i, i, gn, gn, h),
            ).T
            assert torch.equal(params[f"{m}.in_proj_weight"], in_proj)
            conv_offsets = (0, full_i, full_i + full_gn)
            conv_w = part(ckpt[f"{m}.conv1d.weight"], conv_offsets, (i, gn, gn))
            assert torch.equal(
                params[f"{m}.conv1d_weight"], conv_w.reshape(-1, 4).float()
            )
            conv_b = part(ckpt[f"{m}.conv1d.bias"], conv_offsets, (i, gn, gn))
            assert torch.equal(params[f"{m}.conv1d_bias"], conv_b.float())
            for name in ("A_log", "D", "dt_bias"):
                expected = ckpt[f"{m}.{name}"][rank * h : (rank + 1) * h].float()
                assert torch.equal(params[f"{m}.{name}"], expected)
                assert params[f"{m}.{name}"].dtype == torch.float32
            assert torch.equal(
                params[f"{m}.norm_weight"],
                ckpt[f"{m}.norm.weight"][rank * i : (rank + 1) * i],
            )
            out_proj = ckpt[f"{m}.out_proj.weight"][:, rank * i : (rank + 1) * i]
            assert torch.equal(params[f"{m}.out_proj_weight"], out_proj.T)
