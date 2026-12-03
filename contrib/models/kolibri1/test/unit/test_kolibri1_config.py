# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Kolibri 1 registration, config, guard and weight-mapping tests (CPU, no download).

The tests read the pinned ``config.json`` of ``Aleph-Alpha/Kolibri-1`` from
``kolibri1_test_utils.REAL_CONFIG``, so they need no checkpoint:

1. ``test_registration_contract``: the plugin entry point, the config class
   and the factory that ``register()`` registers, and the vLLM model protocol
   of the factory.
2. ``test_config_parse``: the config class and the dataclass on the published
   config, from a ``config.json`` file through ``AutoConfig``, and the block
   size after the ``quantization_config`` override.
3. ``test_vllm_model_config_override``: vLLM's ``ModelConfig`` rejects the
   block FP8 ``quantization_config`` on Neuron, and accepts the checkpoint
   with the ``quantization_config`` override of the README.
4. ``test_factory_guards``: the factory, the config and the model reject what
   the implementation does not support, including the TP sizes.
5. ``test_engine_config_guards``: the factory rejects the engine settings that
   the model code does not handle.
6. ``test_weight_mapping_coverage_tp16_ep16``: at TP 16 with EP 16, each rank
   maps every parameter, the routed-expert keys of the 16 ranks are disjoint,
   and together the ranks read each key of the published checkpoint.
7. ``test_weight_loader_shards_tp16``: the loaders that the model attaches give
   the dequantized shard of each TP 16 rank, with the KV head replication.
8. ``test_block_fp8_view``: the dequantizing view against a full dequantization.
9. ``test_router_matches_reference``: the router's top-6 selection with the
   bias and its weights against the reference router, on the published
   router shape.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/kolibri1/test/unit/test_kolibri1_config.py -v
"""

import copy
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_kolibri1_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("kolibri1_test_utils")
src_module = _local_src.src_module

ARCHITECTURE = utils.ARCHITECTURE
REAL_CONFIG = utils.REAL_CONFIG
FOLDER = Path(__file__).resolve().parents[2]
TP_SIZE = 16


class _FakeGroup:
    """Give the size and the rank of a group without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_parallel(monkeypatch, tp_size: int, rank: int, ep: bool) -> None:
    """Make the model see a TP group, the engine's EP setting and the EP groups."""
    import vllm.config

    import vllm_neuron.parallel.neuron_parallel_state as nps

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeGroup(tp_size, rank)
    )
    engine = SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=ep))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: engine)
    monkeypatch.setattr(nps, "get_neuron_ep_degree", lambda: tp_size)
    monkeypatch.setattr(nps, "get_neuron_ep_rank", lambda: rank)
    monkeypatch.setattr(nps, "get_neuron_ep_tp_group", lambda: _FakeGroup(1, 0))


def _hf_config(config: dict):
    return src_module("hf_config").Kolibri1HFConfig(**copy.deepcopy(config))


def test_registration_contract(monkeypatch):
    """The entry point registers the config class and the factory in ``src/``."""
    from transformers import AutoConfig
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    assert REAL_CONFIG["architectures"] == [ARCHITECTURE]

    # pyproject.toml installs src/ as ``kolibri1_neuron`` and points the
    # vllm.general_plugins entry point at ``kolibri1_neuron.plugin:register``.
    with open(FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    assert project["tool"]["setuptools"]["package-dir"] == {"kolibri1_neuron": "src"}
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"kolibri1_neuron": "kolibri1_neuron.plugin:register"}

    # register() hands vLLM the factory by its installed module path, and
    # registers the config class of model_type kolibri1 with AutoConfig.
    calls = []
    import vllm

    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, target: calls.append((arch, target)),
    )
    src_module("plugin").register()
    src_module("plugin").register()
    target = "kolibri1_neuron.factory:Kolibri1ForCausalLM"
    assert calls == [(ARCHITECTURE, target)] * 2
    hf_cls = src_module("hf_config").Kolibri1HFConfig
    assert type(AutoConfig.for_model("kolibri1")) is hf_cls

    # The factory satisfies the vLLM model protocol for a text generation model.
    factory_cls = src_module("factory").Kolibri1ForCausalLM
    assert getattr(_local_src.src_package(), ARCHITECTURE) is factory_cls
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


def _check_published_fields(cfg) -> None:
    assert (cfg.hidden_size, cfg.num_hidden_layers) == (2560, 50)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (48, 4)
    assert cfg.head_dim == 128
    assert (cfg.num_experts, cfg.num_experts_per_tok) == (384, 6)
    assert cfg.moe_intermediate_size == cfg.shared_expert_intermediate_size == 512
    assert cfg.norm_topk_prob is False
    assert cfg.vocab_size == 128000
    assert cfg.rope_theta == 10000.0
    assert cfg.sliding_window == 513
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.head_dtype == torch.float32
    assert cfg.fp8_block_size == (128, 128)
    # Four sliding-window layers, then one full-attention layer, 10 times.
    full = [i for i in range(50) if not cfg.is_sliding(i)]
    assert full == list(range(4, 50, 5))


def test_config_parse(tmp_path):
    """Parse the published config. The override keeps the FP8 block size."""
    from transformers import AutoConfig

    Kolibri1Config = src_module("config").Kolibri1Config

    hf_config = _hf_config(REAL_CONFIG)
    assert hf_config.fp8_weight_block_size == [128, 128]
    _check_published_fields(Kolibri1Config.from_configs(hf_config))
    _check_published_fields(Kolibri1Config.from_configs(dict(REAL_CONFIG)))

    path = tmp_path / "config.json"
    path.write_text(json.dumps(REAL_CONFIG))
    _check_published_fields(Kolibri1Config.from_configs(str(path)))
    src_module("hf_config").register_hf_config()
    auto = AutoConfig.from_pretrained(str(tmp_path))
    assert type(auto).__name__ == "Kolibri1HFConfig"
    _check_published_fields(Kolibri1Config.from_configs(auto))

    # The README's override clears quantization_config. vLLM normalizes the
    # empty dict to {"quant_method": ""}. The block size stays, also through
    # a to_dict / from_dict round trip.
    for cleared in ({}, {"quant_method": ""}):
        hf_config.update({"quantization_config": cleared})
        _check_published_fields(Kolibri1Config.from_configs(hf_config))
        again = _hf_config(hf_config.to_dict())
        assert again.fp8_weight_block_size == [128, 128]
        _check_published_fields(Kolibri1Config.from_configs(again))

    # A BF16 checkpoint (no quantization_config) loads without dequantization.
    bf16 = {k: v for k, v in REAL_CONFIG.items() if k != "quantization_config"}
    assert _hf_config(bf16).fp8_weight_block_size is None
    assert Kolibri1Config.from_configs(_hf_config(bf16)).fp8_block_size is None


def test_vllm_model_config_override(tmp_path):
    """vLLM rejects the FP8 quantization_config on Neuron; the override clears it."""
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    (tmp_path / "config.json").write_text(json.dumps(REAL_CONFIG))
    src_module("hf_config").register_hf_config()
    ModelRegistry.register_model(
        ARCHITECTURE, getattr(_local_src.src_package(), ARCHITECTURE)
    )

    with pytest.raises(ValueError, match="fp8 quantization is currently not supported"):
        ModelConfig(model=str(tmp_path), max_model_len=2048, skip_tokenizer_init=True)

    model_config = ModelConfig(
        model=str(tmp_path),
        max_model_len=2048,
        skip_tokenizer_init=True,
        hf_overrides={"quantization_config": {}},
    )
    assert model_config.quantization is None
    assert model_config.dtype == torch.bfloat16
    assert model_config.hf_config.fp8_weight_block_size == [128, 128]
    _check_published_fields(
        src_module("config").Kolibri1Config.from_configs(model_config.hf_config)
    )


def test_factory_guards(monkeypatch):
    """The factory, the config and the model reject what the implementation does not do."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = src_module("factory").Kolibri1ForCausalLM
    Kolibri1Config = src_module("config").Kolibri1Config
    model = src_module("model")

    Factory._validate_config(_hf_config(REAL_CONFIG), None)
    Factory._validate_config(_hf_config(REAL_CONFIG), NeuronConfig(quantization="bf16"))
    for override, match in (
        ({"dtype": "float16"}, "dtype"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"quantization_config": {"quant_method": "awq"}}, "quant_method"),
    ):
        bad = {**REAL_CONFIG, **override}
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(_hf_config(bad), None)
    with pytest.raises(ValueError, match="Quantization"):
        Factory._validate_config(
            _hf_config(REAL_CONFIG), NeuronConfig(quantization="fp8")
        )
    # transformers checks the RoPE and layer_types fields itself when it
    # builds a config, so check these guards on the plain dict form.
    for override, match in (
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE type"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4}}, "RoPE type"),
        ({"layer_types": REAL_CONFIG["layer_types"][:-1]}, "layer_types"),
        ({"layer_types": ["chunked_attention"] * 50}, "layer types"),
    ):
        with pytest.raises(ValueError, match=match):
            Factory._validate_config({**REAL_CONFIG, **override}, None)
    bad_block = copy.deepcopy(REAL_CONFIG)
    bad_block["quantization_config"]["weight_block_size"] = [128]
    with pytest.raises(ValueError, match="2-D block size"):
        Kolibri1Config.from_configs(bad_block)

    # 48 Q heads, 4 KV heads, a shared expert of 512 and 128000 vocabulary
    # rows. Each rank holds one KV head, so the TP size is a multiple of 4
    # that divides 48 and 512: TP 4, 8 and 16. TP 2 has two KV heads on a
    # rank, TP 12 does not divide the shared expert and TP 32 does not
    # divide the Q heads.
    cfg = Kolibri1Config.from_configs(REAL_CONFIG)
    for world_size in (4, 8, 16):
        _patch_parallel(monkeypatch, world_size, 0, ep=True)
        with torch.device("meta"):
            model.Kolibri1Attention(cfg, layer_idx=0)
            model.Kolibri1SharedExpert(cfg)
            model.Kolibri1Experts(cfg)
    for world_size, part in (
        (2, model.Kolibri1Attention),
        (32, model.Kolibri1Attention),
    ):
        _patch_parallel(monkeypatch, world_size, 0, ep=True)
        with pytest.raises(ValueError), torch.device("meta"):
            part(cfg, layer_idx=0)
    _patch_parallel(monkeypatch, 12, 0, ep=True)
    with pytest.raises(ValueError, match="shared_expert_intermediate_size"):
        with torch.device("meta"):
            model.Kolibri1SharedExpert(cfg)


def _engine_config(
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
    cache_dtype: str = "auto",
    prefix_caching: bool = False,
    dp: int = 1,
    speculative=None,
    neuron_config: dict | None = None,
):
    """Return a stand-in for the engine config with the fields the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, enable_prefix_caching=prefix_caching
        ),
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        speculative_config=speculative,
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": neuron_config or {}},
    )


def test_engine_config_guards():
    """The factory rejects the engine settings the model code does not handle."""
    check = src_module("factory").check_engine_config

    # No engine (a unit test that builds the model directly).
    check(None)
    # The integration-test shape: each prompt prefills in one step.
    check(_engine_config())
    check(_engine_config(cache_dtype="bfloat16"))
    check(_engine_config(max_num_batched_tokens=4096))

    for kwargs, match in (
        ({"cache_dtype": "fp8"}, "kv_cache_dtype"),
        ({"prefix_caching": True}, "prefix caching"),
        ({"max_num_batched_tokens": 1024}, "max_num_batched_tokens"),
        ({"neuron_config": {"kv_segment_size_buckets": [512]}}, "segmented prefill"),
        ({"dp": 2}, "data_parallel_size"),
        ({"speculative": object()}, "speculative decoding"),
    ):
        with pytest.raises(ValueError, match=match):
            check(_engine_config(**kwargs))


def _mapped_keys(mapping: dict) -> list[str]:
    keys = []
    for value in mapping.values():
        keys += value if isinstance(value, list) else [value]
    return keys


def test_weight_mapping_coverage_tp16_ep16(monkeypatch):
    """At TP 16 / EP 16 the 16 ranks together read each published key one time."""
    model = src_module("model")
    cfg = src_module("config").Kolibri1Config.from_configs(REAL_CONFIG)
    published = utils.published_checkpoint_keys(REAL_CONFIG)
    assert len(published) == 116303

    expert_owner: dict[str, int] = {}
    others = None
    covered: set[str] = set()
    for rank in range(TP_SIZE):
        _patch_parallel(monkeypatch, TP_SIZE, rank, ep=True)
        with torch.device("meta"):
            layers = [model.Kolibri1DecoderLayer(cfg, i) for i in range(50)]
        owner = SimpleNamespace(config=cfg, model=SimpleNamespace(layers=layers))
        mapping = model.Kolibri1ForCausalLM.checkpoint_mappings(owner)

        # Each parameter of the model has a mapping.
        names = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        for i, layer in enumerate(layers):
            names |= {f"model.layers.{i}.{n}" for n, _ in layer.named_parameters()}
        assert set(mapping) == names

        keys = _mapped_keys(mapping)
        assert len(keys) == len(set(keys)), f"rank {rank} maps a key twice"
        assert set(keys) <= published, sorted(set(keys) - published)[:5]
        experts = {k for k in keys if ".mlp.experts." in k}
        # 24 local experts x 3 projections x (weight, scale) x 50 layers.
        assert len(experts) == 24 * 3 * 2 * 50
        for key in experts:
            assert key not in expert_owner, f"{key}: ranks {expert_owner[key]}, {rank}"
            expert_owner[key] = rank
        rest = set(keys) - experts
        if others is None:
            others = rest
        assert rest == others, f"rank {rank} reads other non-expert keys"
        covered |= set(keys)
    assert covered == published


class _Slice:
    """Checkpoint slice stand-in that wraps a real tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


def test_weight_loader_shards_tp16(monkeypatch):
    """The attached loaders give the dequantized shard of each TP 16 rank.

    The HF layout is ``[out_features, in_features]``; the model stores the
    projections transposed. Rank ``r`` holds Q heads ``3r .. 3r+2`` and KV
    head ``r // 4``. A reduced hidden size (256) and intermediate size (160,
    10 rows on each rank) keep the tensors small; the head layout is the
    published one.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model = src_module("model")
    cfg = src_module("config").Kolibri1Config.from_configs(REAL_CONFIG)
    cfg.hidden_size = 256
    cfg.shared_expert_intermediate_size = 160
    cfg.moe_intermediate_size = 96
    cfg.num_experts = 32
    hidden, hd = cfg.hidden_size, cfg.head_dim
    q_full, kv_full = 48 * hd, 4 * hd
    inter = cfg.shared_expert_intermediate_size

    torch.manual_seed(0)
    raw = {
        "q": torch.randn(q_full, hidden),
        "k": torch.randn(kv_full, hidden),
        "v": torch.randn(kv_full, hidden),
        "o": torch.randn(hidden, q_full),
        "gate": torch.randn(inter, hidden),
        "down": torch.randn(hidden, inter),
        "eg": torch.randn(32, 96, hidden),
        "eu": torch.randn(32, 96, hidden),
        "ed": torch.randn(32, hidden, 96),
    }
    fp8 = {}
    real = {}
    for name in ("q", "k", "v", "o", "gate", "down"):
        q, s = utils.quantize_block_fp8(raw[name])
        fp8[name] = [_Slice(q), _Slice(s)]
        real[name] = utils.dequantize_block_fp8(q, s).to(torch.bfloat16)
    for name in ("eg", "eu", "ed"):
        fp8[name], real[name] = [], []
        for e in range(32):
            q, s = utils.quantize_block_fp8(raw[name][e])
            fp8[name].append([_Slice(q), _Slice(s)])
            real[name].append(utils.dequantize_block_fp8(q, s).to(torch.bfloat16))

    def load(param, slices, rank):
        return get_weight_loader(param).load(slices, rank)

    for rank in range(TP_SIZE):
        _patch_parallel(monkeypatch, TP_SIZE, rank, ep=True)
        with torch.device("meta"):
            attn = model.Kolibri1Attention(cfg, layer_idx=0)
            shared = model.Kolibri1SharedExpert(cfg)
            experts = model.Kolibri1Experts(cfg)
        q_rows = slice(rank * 3 * hd, (rank + 1) * 3 * hd)
        kv_rows = slice((rank // 4) * hd, (rank // 4 + 1) * hd)
        i_rows = slice(rank * 10, (rank + 1) * 10)
        qkv = load(attn.qkv_proj_weight, fp8["q"] + fp8["k"] + fp8["v"], rank)
        want_qkv = torch.cat(
            (real["q"][q_rows], real["k"][kv_rows], real["v"][kv_rows]), dim=0
        ).T
        assert torch.equal(qkv, want_qkv), rank
        assert torch.equal(
            load(attn.o_proj_weight, fp8["o"], rank), real["o"][:, q_rows].T
        )
        gate = load(shared.gate_proj_weight, fp8["gate"], rank)
        assert torch.equal(gate, real["gate"][i_rows].T), rank
        down = load(shared.down_proj_weight, fp8["down"], rank)
        assert torch.equal(down, real["down"][:, i_rows].T), rank

        # EP 16: rank r holds experts 2r and 2r+1, stacked as [L, H, 2, I].
        local = experts.local_expert_ids
        assert local == [2 * rank, 2 * rank + 1]
        gu_slices = []
        for e in local:
            gu_slices += fp8["eg"][e] + fp8["eu"][e]
        gate_up = load(experts.gate_up_proj_weight, gu_slices, rank)
        want = torch.stack(
            [torch.stack([real["eg"][e].T, real["eu"][e].T], dim=1) for e in local]
        )
        assert torch.equal(gate_up, want), rank
        d_slices = []
        for e in local:
            d_slices += fp8["ed"][e]
        down_e = load(experts.down_proj_weight, d_slices, rank)
        assert torch.equal(down_e, torch.stack([real["ed"][e].T for e in local])), rank


def test_block_fp8_view():
    """The dequantizing view against a full dequantization, and its errors."""
    weight_loaders = src_module("weight_loaders")
    View = weight_loaders.BlockFP8DequantView

    torch.manual_seed(1)
    # 300 x 200 has a partial block on both axes.
    q, s = utils.quantize_block_fp8(torch.randn(300, 200))
    full = utils.dequantize_block_fp8(q, s)
    view = View(_Slice(q), _Slice(s), (128, 128), torch.float32)
    assert view.shape == (300, 200)
    for key in (
        (slice(None), slice(None)),
        (slice(100, 260), slice(0, 200)),
        (slice(0, 300), slice(127, 129)),
        (5, slice(None)),
        (slice(None), -1),
        (Ellipsis, slice(10, 20)),
        (slice(250, 300),),
    ):
        torch.testing.assert_close(view[key], full[key], rtol=0, atol=0)

    with pytest.raises(ValueError, match="step 1"):
        view[0:10:2, :]
    with pytest.raises(ValueError, match="block scale shape"):
        View(_Slice(q), _Slice(s[:1]), (128, 128))
    loader = weight_loaders.block_fp8_dequant_loader(None, (128, 128), torch.float32)
    torch.testing.assert_close(loader.load([_Slice(q), _Slice(s)], 0), full)
    with pytest.raises(ValueError, match="odd"):
        loader.load([_Slice(q)], 0)


@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_router_matches_reference(norm_topk_prob):
    """The router selects on logits + bias and weights with sigmoid(logits)."""
    reference_router = _local_src.helper("reference_model").reference_router
    cfg = src_module("config").Kolibri1Config.from_configs(REAL_CONFIG)
    cfg.norm_topk_prob = norm_topk_prob
    router = src_module("model").Kolibri1Router(cfg)

    gen = torch.Generator().manual_seed(3)
    weight = (torch.randn(384, 2560, generator=gen) * 0.02).to(torch.bfloat16)
    bias = (torch.randn(384, generator=gen) * 0.5).to(torch.bfloat16)
    x = torch.randn(64, 2560, generator=gen)
    with torch.no_grad():
        router.weight.copy_(weight.float())
        router.expert_bias.copy_(bias.float())
        dense = router(x)

    ids, weights, _ = reference_router(x, weight, bias, 6, norm_topk_prob)
    expected = torch.zeros(64, 384).scatter(1, ids, weights)
    torch.testing.assert_close(dense, expected, rtol=1e-6, atol=1e-6)
    assert int((dense > 0).sum(dim=-1).min()) == 6

    # The bias changes the selection of some tokens.
    logits = x @ weight.float().T
    plain = torch.topk(logits, 6, dim=-1)[1].sort(dim=-1).values
    assert (plain != ids.sort(dim=-1).values).any(dim=-1).sum() > 0
