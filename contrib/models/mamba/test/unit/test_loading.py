# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-1 (mamba-130m) registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model. The factory is neither
   attention-free nor hybrid for vLLM, because its state lives in paged
   cache blocks.
2. ``test_config_parse``: the ``MambaConfig`` of the pinned ``config.json``
   (read through transformers, and read as raw JSON).
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the engine settings that the state layout cannot serve.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the channels and the vocabulary build with the expected shard
   shapes; other TP sizes stop with a clear error.
5. ``test_kv_spec``: one paged cache for each mixer, with the head count that
   holds one state per block.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a
   checkpoint tensor, and the mappings use each tensor of the HF model. The
   HF tensor names come from an HF model built on the meta device.
7. ``test_in_proj_loader_transform``: the ``in_proj`` loader rebuilds the
   ``[x_r | z_r]`` shard of each rank. The test uses mock slices.
8. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against the tensors that the
   test reads from the safetensors file.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mamba/test/unit/test_loading.py -v
"""

import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from mamba_test_utils import (
    ARCHITECTURE,
    BLOCK_SIZE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    PINNED_CONFIG,
    TINY_TP,
    checkpoint_tensors,
    make_tiny_checkpoint,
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
    """Give the model code and its parallel layers the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The embedding, the
    row-parallel projections and the LM head read the size and rank of their
    process group through ``torch.distributed``; the fake below answers for
    those modules only, so all of them see ``world_size`` without a process
    group.
    """
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding
    import vllm_neuron.nn.rpl as rpl

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
    )
    for module in (cpl, embedding, rpl):
        monkeypatch.setattr(module, "dist", fake_dist)


def _hf_config(directory: str):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory)


def _build_model(directory: str, tp_size: int, monkeypatch):
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        return src_package().MambaForCausalLM.from_configs(
            _hf_config(directory), NeuronConfig(), torch_dtype=torch.bfloat16
        )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("mamba_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mamba")))


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces import is_attention_free, is_hybrid
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = src_package().MambaForCausalLM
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
    assert calls == [(ARCHITECTURE, "mamba_neuron.factory:MambaForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'mamba_neuron = "mamba_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"mamba_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    # The state is in paged cache blocks (LayerSpec), so vLLM must plan an
    # ordinary paged cache: the class declares no attention-free or hybrid
    # interface.
    assert not is_attention_free(factory_cls)
    assert not is_hybrid(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The MambaConfig of the pinned config.json has the real geometry."""
    config_cls = src_module("config").MambaConfig
    from_hf = config_cls.from_configs(
        _hf_config(pinned_config_dir), NeuronConfig(), torch_dtype=torch.bfloat16
    )
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"),
        NeuronConfig(),
        torch_dtype=torch.bfloat16,
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == 50280
        assert config.hidden_size == 768
        assert config.intermediate_size == 1536
        assert config.num_hidden_layers == 24
        assert config.state_size == 16
        assert config.conv_kernel == 4
        assert config.time_step_rank == 48
        assert config.layer_norm_epsilon == 1e-5
        assert config.residual_in_fp32 is True
        assert config.use_bias is False
        assert config.use_conv_bias is True
        assert config.hidden_act == "silu"
        assert config.torch_dtype == torch.bfloat16
    # config.json has no tie_word_embeddings key. The HF default ties them,
    # and the checkpoint has no lm_head.weight.
    assert from_hf.tie_word_embeddings is True
    # Without a serving dtype, the config keeps the checkpoint dtype.
    assert (
        config_cls.from_configs(_hf_config(pinned_config_dir)).torch_dtype
        == torch.float32
    )


# =============================================================================
# 3. Factory refusals
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"use_bias": True}, "use_bias=True is not supported"),
        ({"hidden_act": "gelu"}, "hidden_act 'gelu' is not supported"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized Mamba"),
    ],
)
def test_factory_refuses_unsupported_config(pinned_config_dir, override, message):
    hf_config = _hf_config(pinned_config_dir)
    for key, value in override.items():
        setattr(hf_config, key, value)
    with pytest.raises(ValueError, match=message):
        src_package().MambaForCausalLM.from_configs(hf_config, NeuronConfig())


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization 'fp8' is not supported"):
        src_package().MambaForCausalLM.from_configs(
            _hf_config(pinned_config_dir), neuron_config
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_factory_refuses_serving_dtype(pinned_config_dir, dtype):
    with pytest.raises(ValueError, match="bfloat16 serving dtype only"):
        src_package().MambaForCausalLM.from_configs(
            _hf_config(pinned_config_dir), NeuronConfig(), torch_dtype=dtype
        )


def _engine_config(
    block_size: int = BLOCK_SIZE,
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


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(block_size=16), "Pass --block-size 32"),
        (_engine_config(cache_dtype="fp8"), "Leave --kv-cache-dtype unset"),
        (_engine_config(prefix_caching=True), "--no-enable-prefix-caching"),
        (_engine_config(speculative=True), "speculative decoding"),
        (_engine_config(dtype=torch.float32), "Pass --dtype bfloat16"),
    ],
)
def test_factory_refuses_engine_config(monkeypatch, pinned_config_dir, engine, message):
    """The factory reads the engine config and refuses what the state cannot serve."""
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    with pytest.raises(ValueError, match=message):
        src_package().MambaForCausalLM.from_configs(
            _hf_config(pinned_config_dir), NeuronConfig()
        )


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16"])
def test_factory_accepts_engine_config(monkeypatch, pinned_config_dir, cache_dtype):
    """The tested engine settings build the model in the engine's dtype."""
    engine = _engine_config(cache_dtype=cache_dtype)
    monkeypatch.setattr(src_module("factory"), "_current_vllm_config", lambda: engine)
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    assert type(model) is src_module("model").MambaForCausalLM
    assert model.config.torch_dtype == torch.bfloat16


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """Each rank holds 1536 / TP channels and 50280 / TP vocabulary rows."""
    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    c = 1536 // tp_size
    mixer = model.backbone.layers[0].mixer
    assert mixer.channels_per_rank == c
    assert tuple(mixer.in_proj_weight.shape) == (2 * c, 768)
    assert tuple(mixer.conv1d_weight.shape) == (c, 1, 4)
    assert tuple(mixer.conv1d_bias.shape) == (c,)
    assert tuple(mixer.x_proj.weight.shape) == (48 + 2 * 16, c)
    assert tuple(mixer.dt_proj_weight.shape) == (c, 48)
    assert tuple(mixer.dt_proj_bias.shape) == (c,)
    assert tuple(mixer.A_log.shape) == (c, 16)
    assert mixer.A_log.dtype == torch.float32
    assert tuple(mixer.D.shape) == (c,)
    assert mixer.D.dtype == torch.float32
    assert tuple(mixer.out_proj.weight.shape) == (768, c)
    assert tuple(model.backbone.embeddings.weight.shape) == (50280 // tp_size, 768)
    assert tuple(model.lm_head.weight.shape) == (50280 // tp_size, 768)
    assert len(model.backbone.layers) == 24


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (5, "intermediate_size 1536 is not divisible"),
        (16, "vocab_size 50280 is not divisible"),
    ],
)
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int, message):
    with pytest.raises(ValueError, match=message):
        _build_model(pinned_config_dir, tp_size, monkeypatch)


# =============================================================================
# 5. KV spec
# =============================================================================


@pytest.mark.parametrize("tp_size, heads", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_kv_spec(monkeypatch, pinned_config_dir, tp_size: int, heads: int):
    """One paged cache for each mixer, with heads for one state per block.

    A state of one rank is ``c * (16 + 3)`` float32 values, with ``c`` the
    channels of the rank. One head of a 32-token block holds 32 * 128 values.
    """
    from vllm_neuron.model.kv_cache import LayerSpec

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    spec = model.get_kv_spec()
    assert [layer.name for layer in spec.layers] == [
        f"layers.{i}.mixer" for i in range(24)
    ]
    c = 1536 // tp_size
    for layer in spec.layers:
        assert type(layer) is LayerSpec
        assert layer.num_kv_heads == heads
        assert layer.head_size == 128
        assert layer.dtype == torch.bfloat16
        assert layer.sliding_window_size is None
        assert layer.key_only is False
        assert heads * BLOCK_SIZE * 128 >= c * 19 > (heads - 1) * BLOCK_SIZE * 128


def test_bind_kv_cache_checks_the_block_shape(monkeypatch, pinned_config_dir):
    """bind_kv_cache binds [blocks, heads, 32, 128] caches and refuses others."""
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    names = [layer.name for layer in model.get_kv_spec().layers]

    def caches(block_size: int):
        return {
            n: [torch.zeros(3, 4, block_size, 128, dtype=torch.bfloat16)] * 2
            for n in names
        }

    with pytest.raises(ValueError, match="Pass --block-size 32"):
        model.bind_kv_cache(caches(16))
    with pytest.raises(RuntimeError, match="not initialized"):
        model.bind_kv_cache({})
    bound = caches(BLOCK_SIZE)
    model.bind_kv_cache(bound)
    mixer = model.backbone.layers[5].mixer
    assert mixer.k_cache is bound["layers.5.mixer"][0]
    assert mixer.v_cache is bound["layers.5.mixer"][1]


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


@pytest.mark.parametrize("tied", [True, False])
def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir, tied: bool):
    """Each parameter maps to an HF tensor, and each HF tensor is used."""
    from transformers import MambaForCausalLM as HFMambaForCausalLM

    hf_config = _hf_config(pinned_config_dir)
    hf_config.tie_word_embeddings = tied
    with torch.device("meta"):
        hf_names = set(HFMambaForCausalLM(hf_config).state_dict())
    if tied:
        # A tied checkpoint stores the embedding only.
        hf_names.discard("lm_head.weight")

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").MambaForCausalLM.from_configs(
            hf_config, NeuronConfig(), torch_dtype=torch.bfloat16
        )
    mappings = model.checkpoint_mappings()
    used = {mappings.get(name, name) for name, _ in model.named_parameters()}
    assert used == hf_names


# =============================================================================
# 7. Loader transforms
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_in_proj_loader_transform(monkeypatch, pinned_config_dir, tp_size: int):
    """Rank r gets rows [x_r | z_r] of the [x | z] in_proj weight."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    mixer = model.backbone.layers[0].mixer
    full = torch.arange(2 * 1536 * 3, dtype=torch.float32).reshape(2 * 1536, 3)
    c = 1536 // tp_size
    loader = get_weight_loader(mixer.in_proj_weight)
    for rank in range(tp_size):
        shard = loader.load([MockSlice(full)], rank)
        expected = torch.cat(
            [
                full[rank * c : (rank + 1) * c],
                full[1536 + rank * c : 1536 + (rank + 1) * c],
            ]
        )
        assert torch.equal(shard, expected)


# =============================================================================
# 8. Full load at TP 2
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

    from _local_src import src_package as package

    with torch.device("meta"):
        model = package().MambaForCausalLM.from_configs(
            AutoConfig.from_pretrained(checkpoint),
            NeuronConfig(on_device_sampling_config=None),
            torch_dtype=torch.bfloat16,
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
    assert "lm_head.weight" not in ckpt
    c = 256 // TINY_TP
    v = 512 // TINY_TP
    for rank, params in enumerate(reports):
        rows = slice(rank * c, (rank + 1) * c)
        vocab = slice(rank * v, (rank + 1) * v)
        emb = ckpt["backbone.embeddings.weight"]
        assert torch.equal(params["backbone.embeddings.weight"], emb[vocab].bfloat16())
        assert torch.equal(params["lm_head.weight"], emb[vocab].bfloat16())
        for i in range(3):
            p = f"backbone.layers.{i}"
            m = f"{p}.mixer"
            in_proj = ckpt[f"{m}.in_proj.weight"]
            expected_in = torch.cat([in_proj[rows], in_proj[256:][rows]])
            assert torch.equal(params[f"{m}.in_proj_weight"], expected_in.bfloat16())
            assert torch.equal(
                params[f"{m}.conv1d_weight"],
                ckpt[f"{m}.conv1d.weight"][rows].bfloat16(),
            )
            assert torch.equal(
                params[f"{m}.conv1d_bias"], ckpt[f"{m}.conv1d.bias"][rows].bfloat16()
            )
            assert torch.equal(
                params[f"{m}.x_proj.weight"],
                ckpt[f"{m}.x_proj.weight"][:, rows].bfloat16(),
            )
            assert torch.equal(
                params[f"{m}.dt_proj_weight"],
                ckpt[f"{m}.dt_proj.weight"][rows].bfloat16(),
            )
            assert torch.equal(
                params[f"{m}.dt_proj_bias"], ckpt[f"{m}.dt_proj.bias"][rows].bfloat16()
            )
            # A_log and D keep the float32 values of the checkpoint.
            assert params[f"{m}.A_log"].dtype == torch.float32
            assert torch.equal(params[f"{m}.A_log"], ckpt[f"{m}.A_log"][rows])
            assert torch.equal(params[f"{m}.D"], ckpt[f"{m}.D"][rows])
            assert torch.equal(
                params[f"{m}.out_proj.weight"],
                ckpt[f"{m}.out_proj.weight"][:, rows].bfloat16(),
            )
            assert torch.equal(
                params[f"{p}.norm.weight"], ckpt[f"{p}.norm.weight"].bfloat16()
            )
        assert torch.equal(
            params["backbone.norm_f.weight"], ckpt["backbone.norm_f.weight"].bfloat16()
        )
