# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ZDTaichu5.0 registration, configuration, cache declaration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a hybrid text generation model.
2. ``test_config_parse``: the ``ZDTaichu5_0Config`` of the pinned
   ``config.json`` (read through transformers, and read as raw JSON).
3. ``test_factory_refuses_unsupported_config`` and the tests after it: the
   factory refuses the options that this implementation does not have, and
   the engine settings that the model code does not cover.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: the TP sizes that
   divide the heads build with the expected shard shapes; other TP sizes stop
   with a clear error.
5. ``test_kv_spec``: a K/V cache for each attention layer and a recurrent
   state page for each GDN layer, with the page that the factory reports to
   vLLM.
6. ``test_bind_kv_cache``: the binding of the K/V caches and of the state
   views, and the refusal of a KV block size that is not a power of two.
   ``test_decode_block_table_padding``: at LNC 1 and LNC 2, the decode block
   table is padded to a multiple of LNC blocks and to a context of a multiple
   of 128 * LNC tokens.
7. ``test_checkpoint_mapping_coverage``: each model parameter has checkpoint
   tensors, and the mappings use each text decoder tensor of the HF model. The
   HF tensor names come from an HF model built on the meta device.
8. ``test_attention_loader_transforms`` and ``test_gdn_loader_transforms``:
   the fused loaders rebuild the shard of each rank. The tests use mock slices.
9. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``, checked against the tensors that the
   test reads from the safetensors files.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zdtaichu5_0/test/unit/test_loading.py -v
"""

import json
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from zdtaichu_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_PREFIX,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    PINNED_TOP_CONFIG,
    TINY_TP,
    checkpoint_tensors,
    hf_text_config,
    load_hf_config,
    make_tiny_checkpoint,
    write_pinned_config,
)

FULL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
GDN_LAYERS = [i for i in range(32) if i not in FULL_LAYERS]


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


def _build_model(directory: str, tp_size: int, monkeypatch, rank: int = 0):
    _patch_tp_group(monkeypatch, tp_size, rank)
    with torch.device("meta"):
        return src_package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            load_hf_config(directory), NeuronConfig()
        )


@pytest.fixture(scope="module")
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("zdtaichu_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_zdtaichu")))


def _vllm_config(hf_config, tp_size: int):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch, pinned_config_dir):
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

    factory_cls = src_package().ZDTaichu5_0_ForConditionalGeneration
    plugin = src_module("plugin")

    assert PINNED_TOP_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [
        (
            ARCHITECTURE,
            "zdtaichu5_0_neuron.factory:ZDTaichu5_0_ForConditionalGeneration",
        )
    ]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'zdtaichu5_0_neuron = "zdtaichu5_0_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"zdtaichu5_0_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered, and reads
    # the hybrid interface to give the GDN layers their state pages.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    assert is_hybrid(factory_cls)
    assert has_inner_state(factory_cls)
    assert not is_attention_free(factory_cls)

    vllm_config = _vllm_config(load_hf_config(pinned_config_dir), DEVICE_TP)
    assert factory_cls.get_mamba_state_shape_from_config(vllm_config) == (
        (1024, 3),
        (4, 128, 128),
    )
    assert factory_cls.get_mamba_state_dtype_from_config(vllm_config) == (
        torch.bfloat16,
        torch.float32,
    )


# =============================================================================
# 2. Config
# =============================================================================


def test_config_parse(pinned_config_dir):
    """The ZDTaichu5_0Config of the pinned config.json has the 9B geometry."""
    config_cls = src_module("config").ZDTaichu5_0Config
    from_hf = config_cls.from_configs(load_hf_config(pinned_config_dir), NeuronConfig())
    from_json = config_cls.from_configs(
        os.path.join(pinned_config_dir, "config.json"), NeuronConfig()
    )
    for config in (from_hf, from_json):
        assert config.vocab_size == 248320
        assert config.hidden_size == 4096
        assert config.intermediate_size == 12288
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 16
        assert config.num_key_value_heads == 4
        assert config.head_dim == 256
        assert config.rotary_dim == 64
        assert config.rope_theta == 10_000_000
        assert config.rope_scaling is None
        assert config.rms_norm_eps == 1e-6
        assert config.full_attention_layers == FULL_LAYERS
        assert config.linear_attention_layers == GDN_LAYERS
        assert config.linear_conv_kernel_dim == 4
        assert config.linear_key_head_dim == 128
        assert config.linear_value_head_dim == 128
        assert config.linear_num_key_heads == 16
        assert config.linear_num_value_heads == 32
        assert config.conv_dim == 8192
        assert config.tie_word_embeddings is False
        assert config.torch_dtype == torch.bfloat16
    # A text decoder config on its own parses to the same values.
    from_text = config_cls.from_configs(dict(PINNED_TOP_CONFIG["llm_config"]))
    assert from_text.layer_types == from_json.layer_types
    assert from_text.rotary_dim == 64


# =============================================================================
# 3. Factory refusals
# =============================================================================


def _with_text_override(directory: str, tmp_path, **override) -> str:
    """Copy the pinned config with ``override`` applied to ``llm_config``."""
    with open(os.path.join(directory, "config.json")) as f:
        config = json.load(f)
    for key, value in override.items():
        if key.startswith("top."):
            config[key[4:]] = value
        else:
            config["llm_config"][key] = value
    path = str(tmp_path / "config.json")
    with open(path, "w") as f:
        json.dump(config, f)
    return path


@pytest.mark.parametrize(
    "override, message",
    [
        ({"tie_word_embeddings": True}, "tie_word_embeddings=True is not supported"),
        ({"attention_bias": True}, "attention_bias=True is not supported"),
        ({"hidden_act": "gelu"}, "hidden_act='gelu' is not supported"),
        (
            {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "rope_theta": 10000000,
                    "factor": 4.0,
                    "partial_rotary_factor": 0.25,
                }
            },
            "Use the default RoPE type",
        ),
        ({"dtype": "float32"}, "supports BF16 checkpoints"),
        ({"layer_types": ["linear_attention"] * 32}, "at least one full_attention"),
        (
            {"top.quantization_config": {"quant_method": "fp8"}},
            "quantized ZDTaichu5.0 checkpoint",
        ),
    ],
)
def test_factory_refuses_unsupported_config(
    pinned_config_dir, tmp_path, override, message
):
    path = _with_text_override(pinned_config_dir, tmp_path, **override)
    with open(path) as f:
        config = json.load(f)
    with pytest.raises(ValueError, match=message):
        src_package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            config, NeuronConfig()
        )


def test_factory_refuses_neuron_config_quantization(pinned_config_dir):
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization='fp8' is not supported"):
        src_package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            load_hf_config(pinned_config_dir), neuron_config
        )


def _engine_config(
    cache_dtype: str = "auto",
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    prefix_caching: bool = False,
    speculative: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 2048,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            mamba_cache_dtype=mamba_cache_dtype,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            enable_prefix_caching=prefix_caching,
        ),
        model_config=SimpleNamespace(dtype=dtype, max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        speculative_config=object() if speculative else None,
    )


@pytest.mark.parametrize(
    "engine, message",
    [
        (_engine_config(cache_dtype="fp8"), "Leave --kv-cache-dtype unset"),
        (_engine_config(mamba_cache_dtype="float32"), "mamba_cache_dtype='float32'"),
        (
            _engine_config(mamba_ssm_cache_dtype="bfloat16"),
            "mamba_ssm_cache_dtype='bfloat16'",
        ),
        (_engine_config(prefix_caching=True), "--no-enable-prefix-caching"),
        (_engine_config(speculative=True), "speculative decoding"),
        (_engine_config(dtype=torch.float32), "Pass --dtype bfloat16"),
        (
            _engine_config(max_num_batched_tokens=1024),
            "prefills each prompt in one step",
        ),
    ],
)
def test_factory_refuses_engine_config(monkeypatch, pinned_config_dir, engine, message):
    """The factory reads the engine config and refuses what the model cannot serve."""
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    with pytest.raises(ValueError, match=message):
        src_package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            load_hf_config(pinned_config_dir), NeuronConfig()
        )


def test_factory_refuses_segmented_prefill(monkeypatch, pinned_config_dir):
    import vllm.config

    engine = _engine_config()
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    neuron_config = NeuronConfig()
    neuron_config.kv_segment_size_buckets = [512]
    with pytest.raises(ValueError, match="does not support segmented prefill"):
        src_package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            load_hf_config(pinned_config_dir), neuron_config
        )


def test_factory_accepts_engine_config(monkeypatch, pinned_config_dir):
    """The tested engine settings build the model."""
    import vllm.config

    engine = _engine_config(mamba_ssm_cache_dtype="float32")
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    assert type(model) is src_module("model").ZDTaichu5_0ForCausalLM
    assert model.config.torch_dtype == torch.bfloat16


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """Each rank holds its share of the heads, the MLP and the vocabulary."""
    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    nh = 16 // tp_size
    nkh = max(1, 4 // tp_size)
    attn = model.model.layers[3].self_attn
    assert (attn.num_heads_per_rank, attn.num_kv_heads_per_rank) == (nh, nkh)
    assert tuple(attn.qkv_proj_weight.shape) == (4096, (nh + 2 * nkh) * 256)
    assert tuple(attn.gate_proj_weight.shape) == (4096, nh * 256)
    assert tuple(attn.o_proj_weight.shape) == (nh * 256, 4096)

    gdn = model.model.layers[0].linear_attn
    hk, hv = 16 // tp_size, 32 // tp_size
    conv = 2 * hk * 128 + hv * 128
    width = conv + hv * 128 + 2 * hv
    assert gdn.conv_dim_per_rank == conv
    assert tuple(gdn.in_proj_weight.shape) == (4096, -(-width // 128) * 128)
    assert tuple(gdn.conv1d_weight.shape) == (conv, 4)
    assert tuple(gdn.A_log.shape) == (hv,) and gdn.A_log.dtype == torch.float32
    assert tuple(gdn.dt_bias.shape) == (hv,) and gdn.dt_bias.dtype == torch.float32
    assert tuple(gdn.out_proj_weight.shape) == (hv * 128, 4096)

    mlp = model.model.layers[0].mlp
    assert tuple(mlp.gate_proj_weight.shape) == (4096, 12288 // tp_size)
    assert tuple(mlp.down_proj_weight.shape) == (12288 // tp_size, 4096)
    assert tuple(model.model.embed_tokens.weight.shape) == (248320 // tp_size, 4096)
    assert tuple(model.lm_head.weight.shape) == (248320 // tp_size, 4096)
    assert len(model.model.layers) == 32


@pytest.mark.parametrize("tp_size", [3, 32])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    with pytest.raises(ValueError, match=f"Tensor parallel size {tp_size} does not"):
        _build_model(pinned_config_dir, tp_size, monkeypatch)


# =============================================================================
# 5. KV spec
# =============================================================================


@pytest.mark.parametrize("tp_size", [2, 8])
def test_kv_spec(monkeypatch, pinned_config_dir, tp_size: int):
    """A K/V cache for each attention layer, a state page for each GDN layer."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import LayerSpec, RecurrentLayerSpec

    model = _build_model(pinned_config_dir, tp_size, monkeypatch)
    layers = model.get_kv_spec().layers
    assert len(layers) == 32
    conv = (2 * 16 * 128 + 32 * 128) // tp_size
    for i, layer in enumerate(layers):
        if i in FULL_LAYERS:
            assert type(layer) is LayerSpec
            assert layer.name == f"layers.{i}.self_attn"
            assert layer.num_kv_heads == max(1, 4 // tp_size)
            assert layer.head_size == 256
            assert layer.dtype == torch.bfloat16
            assert layer.sliding_window_size is None
            assert layer.key_only is False
        else:
            assert type(layer) is RecurrentLayerSpec
            assert layer.name == f"layers.{i}.linear_attn"
            assert layer.state_shapes == ((conv, 3), (32 // tp_size, 128, 128))
            assert layer.state_dtypes == (torch.bfloat16, torch.float32)
            assert layer.state_names == ("conv", "ssm")
            assert layer.state_backend_type == MambaAttentionBackendEnum.GDN_ATTN
            assert layer.state_num_prefill_checkpoint_blocks == 0

    # The factory reports the same state page to vLLM, for each GDN layer.
    factory_cls = src_package().ZDTaichu5_0_ForConditionalGeneration
    specs = factory_cls.get_mamba_specs_from_config(
        _vllm_config(load_hf_config(pinned_config_dir), tp_size)
    )
    assert len(specs) == 24
    page = conv * 3 * 2 + (32 // tp_size) * 128 * 128 * 4
    assert {spec.page_size_bytes for spec in specs} == {page}
    assert specs[0].shapes == layers[0].state_shapes
    assert specs[0].dtypes == layers[0].state_dtypes
    if tp_size == DEVICE_TP:
        assert page == 268288


def test_bind_kv_cache(monkeypatch, pinned_config_dir):
    """bind_kv_cache binds the K/V caches and the state views, and checks them."""
    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    layers = model.get_kv_spec().layers
    pages = 3

    def caches(kv_dtype=torch.bfloat16, conv_width=3, block_size=32):
        out = {}
        for layer in layers:
            if hasattr(layer, "state_shapes"):
                conv_shape, ssm_shape = layer.state_shapes
                out[layer.name] = [
                    torch.zeros(pages, conv_shape[0], conv_width, dtype=torch.bfloat16),
                    torch.zeros(pages, *ssm_shape, dtype=torch.float32),
                ]
            else:
                out[layer.name] = [
                    torch.zeros(pages, 1, block_size, 256, dtype=kv_dtype)
                    for _ in range(2)
                ]
        return out

    with pytest.raises(KeyError, match="not initialized"):
        model.bind_kv_cache({})
    with pytest.raises(NotImplementedError, match="kv_cache_dtype='auto'"):
        model.bind_kv_cache(caches(kv_dtype=torch.float16))
    with pytest.raises(ValueError, match="It needs \\(1024, 3\\)"):
        model.bind_kv_cache(caches(conv_width=4))
    # 288 tokens: the hybrid block that vLLM picks at TP 8 without --block-size.
    with pytest.raises(ValueError, match="Pass --block-size 512"):
        model.bind_kv_cache(caches(block_size=288))

    bound = caches()
    model.bind_kv_cache(bound)
    attn = model.model.layers[7].self_attn
    assert attn.k_cache is bound["layers.7.self_attn"][0]
    assert attn.v_cache is bound["layers.7.self_attn"][1]
    gdn = model.model.layers[5].linear_attn
    assert gdn.state_cache_bases
    assert len(gdn.state_cache_layout) == 2


@pytest.mark.parametrize(
    "lnc, block_size, width, padded",
    [
        (1, 128, 3, 3),
        (2, 128, 3, 4),
        (1, 32, 5, 8),
        (2, 32, 5, 8),
        (1, 512, 1, 1),
        (2, 512, 1, 2),
        (2, 512, 3, 4),
        (2, 512, 4, 4),
    ],
)
def test_decode_block_table_padding(monkeypatch, lnc, block_size, width, padded):
    """Block 0 pads the decode table to a multiple of LNC blocks and 128 * LNC tokens."""
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", str(lnc))
    table = torch.arange(1, width + 1, dtype=torch.int32).view(1, width)
    out = src_module("model")._pad_block_table(table, block_size)
    assert out.shape == (1, padded)
    assert (out[0, padded - 1] == 0) == (padded > width)
    assert torch.equal(out[:, :width], table)
    assert out.shape[1] % lnc == 0
    assert out.shape[1] * block_size % (128 * lnc) == 0


# =============================================================================
# 7. Checkpoint mappings
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, pinned_config_dir):
    """Each parameter maps to HF tensors, and each HF text tensor is used."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    with torch.device("meta"):
        hf_model = Qwen3_5ForCausalLM(hf_text_config(PINNED_TOP_CONFIG["llm_config"]))
    hf_names = {CHECKPOINT_PREFIX + name for name in hf_model.state_dict()}

    model = _build_model(pinned_config_dir, DEVICE_TP, monkeypatch)
    mappings = model.checkpoint_mappings()
    used = set()
    for name, _ in model.named_parameters():
        keys = mappings[name]
        used.update([keys] if isinstance(keys, str) else keys)
    assert used == hf_names


# =============================================================================
# 8. Loader transforms
# =============================================================================


@pytest.mark.parametrize("tp_size", [2, 8])
def test_attention_loader_transforms(monkeypatch, pinned_config_dir, tp_size: int):
    """Rank r gets the [q | k | v] rows and the gate rows of its heads.

    ``q_proj`` has the rows ``[q | gate]`` of each head. At TP 8 each KV head
    serves two ranks.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    d, nh = 256, 16 // tp_size
    q_proj = torch.arange(16 * 2 * d * 2, dtype=torch.float32).reshape(16 * 2 * d, 2)
    k_proj = -torch.arange(4 * d * 2, dtype=torch.float32).reshape(4 * d, 2)
    v_proj = 1e6 + torch.arange(4 * d * 2, dtype=torch.float32).reshape(4 * d, 2)
    slices = [MockSlice(q_proj), MockSlice(k_proj), MockSlice(v_proj)]
    heads = q_proj.reshape(16, 2, d, 2)
    for rank in range(tp_size):
        model = _build_model(pinned_config_dir, tp_size, monkeypatch, rank)
        attn = model.model.layers[3].self_attn
        kv_head = rank // (tp_size // 4) if tp_size >= 4 else None
        if kv_head is None:
            kv_rows = slice(rank * (4 // tp_size) * d, (rank + 1) * (4 // tp_size) * d)
        else:
            kv_rows = slice(kv_head * d, (kv_head + 1) * d)
        mine = heads[rank * nh : (rank + 1) * nh]
        expected_qkv = torch.cat(
            [mine[:, 0].reshape(nh * d, 2), k_proj[kv_rows], v_proj[kv_rows]]
        ).T
        expected_gate = mine[:, 1].reshape(nh * d, 2).T
        qkv = get_weight_loader(attn.qkv_proj_weight).load(slices, rank)
        gate = get_weight_loader(attn.gate_proj_weight).load(slices[:1], rank)
        assert torch.equal(qkv, expected_qkv)
        assert torch.equal(gate, expected_gate)


@pytest.mark.parametrize("tp_size", [2, 8])
def test_gdn_loader_transforms(monkeypatch, pinned_config_dir, tp_size: int):
    """Rank r gets [q_r | k_r | v_r | z_r | b_r | a_r | 0] and the conv rows of q_r, k_r, v_r."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    kd, vd, nv = 16 * 128 // tp_size, 32 * 128 // tp_size, 32 // tp_size
    qkv = torch.arange(8192 * 2, dtype=torch.float32).reshape(8192, 2)
    z = -torch.arange(4096 * 2, dtype=torch.float32).reshape(4096, 2)
    b = 1e6 + torch.arange(32 * 2, dtype=torch.float32).reshape(32, 2)
    a = 2e6 + torch.arange(32 * 2, dtype=torch.float32).reshape(32, 2)
    conv = torch.arange(8192 * 4, dtype=torch.float32).reshape(8192, 1, 4)
    for rank in range(tp_size):
        model = _build_model(pinned_config_dir, tp_size, monkeypatch, rank)
        gdn = model.model.layers[0].linear_attn
        channels = gdn.conv_channel_index(rank)
        assert torch.equal(channels[:kd], torch.arange(rank * kd, (rank + 1) * kd))
        assert torch.equal(
            channels[2 * kd :], 4096 + torch.arange(rank * vd, (rank + 1) * vd)
        )
        rows = torch.cat(
            [
                qkv[channels],
                z[rank * vd : (rank + 1) * vd],
                b[rank * nv : (rank + 1) * nv],
                a[rank * nv : (rank + 1) * nv],
            ]
        )
        loaded = get_weight_loader(gdn.in_proj_weight).load(
            [MockSlice(t) for t in (qkv, z, b, a)], rank
        )
        assert torch.equal(loaded[:, : rows.shape[0]], rows.T)
        assert not loaded[:, rows.shape[0] :].any()
        loaded_conv = get_weight_loader(gdn.conv1d_weight).load([MockSlice(conv)], rank)
        assert torch.equal(loaded_conv, conv[channels].reshape(-1, 4))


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
    from _local_src import src_package as package
    from zdtaichu_test_utils import load_hf_config as hf_config

    with torch.device("meta"):
        model = package().ZDTaichu5_0_ForConditionalGeneration.from_configs(
            hf_config(checkpoint), NeuronConfig(on_device_sampling_config=None)
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    assert dist.get_world_size() == TINY_TP
    return _LoadReport(model)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(monkeypatch, tiny_checkpoint):
    """Each rank holds its shard of every text decoder tensor, in its dtype."""
    from vllm_neuron.utils.executor import MPExecutor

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
    p = CHECKPOINT_PREFIX + "model."
    d = 256
    vocab = 512 // TINY_TP
    for rank, params in enumerate(reports):
        rows = slice(rank * vocab, (rank + 1) * vocab)
        assert torch.equal(
            params["model.embed_tokens.weight"], ckpt[f"{p}embed_tokens.weight"][rows]
        )
        assert torch.equal(
            params["lm_head.weight"], ckpt[CHECKPOINT_PREFIX + "lm_head.weight"][rows]
        )
        # Attention layer 3: 2 Q heads of this rank, the one KV head.
        a = f"{p}layers.3.self_attn"
        heads = ckpt[f"{a}.q_proj.weight"].reshape(4, 2, d, 256)[
            2 * rank : 2 * rank + 2
        ]
        qkv = torch.cat(
            [
                heads[:, 0].reshape(2 * d, 256),
                ckpt[f"{a}.k_proj.weight"],
                ckpt[f"{a}.v_proj.weight"],
            ]
        )
        attn = "model.layers.3.self_attn"
        assert torch.equal(params[f"{attn}.qkv_proj_weight"], qkv.T)
        assert torch.equal(
            params[f"{attn}.gate_proj_weight"], heads[:, 1].reshape(2 * d, 256).T
        )
        assert torch.equal(
            params[f"{attn}.o_proj_weight"],
            ckpt[f"{a}.o_proj.weight"][:, rank * 2 * d : (rank + 1) * 2 * d].T,
        )
        # GDN layer 0: 1 key head and 2 value heads of this rank.
        g = f"{p}layers.0.linear_attn"
        gdn = "model.layers.0.linear_attn"
        nv = 2
        assert torch.equal(
            params[f"{gdn}.A_log"],
            ckpt[f"{g}.A_log"][rank * nv : (rank + 1) * nv].float(),
        )
        assert params[f"{gdn}.A_log"].dtype == torch.float32
        assert torch.equal(
            params[f"{gdn}.dt_bias"],
            ckpt[f"{g}.dt_bias"][rank * nv : (rank + 1) * nv].float(),
        )
        assert torch.equal(
            params[f"{gdn}.out_proj_weight"],
            ckpt[f"{g}.out_proj.weight"][:, rank * 256 : (rank + 1) * 256].T,
        )
        assert torch.equal(params[f"{gdn}.norm.weight"], ckpt[f"{g}.norm.weight"])
        mlp = ckpt[f"{p}layers.0.mlp.gate_proj.weight"][rank * 256 : (rank + 1) * 256]
        assert torch.equal(params["model.layers.0.mlp.gate_proj_weight"], mlp.T)
        assert torch.equal(
            params["model.layers.3.input_layernorm.weight"],
            ckpt[f"{p}layers.3.input_layernorm.weight"],
        )
