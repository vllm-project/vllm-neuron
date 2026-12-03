# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the DeepSeek-V4 registration, config, factory and weight loading.

The tests run on CPU only (``VLLM_NEURON_CPU_MODE=1``). They check:

1. The plugin entry point registers the checkpoint architecture.
2. The three config forms (raw ``config.json``, vLLM and transformers) give
   the same values, and the factory rejects what this implementation does
   not support.
3. The TP 64 / EP 64 layout of the integration test: every checkpoint key of
   the pinned checkpoint, except the ``mtp.*`` keys, loads on some rank, and
   the attention and expert slices of a rank are the right ones.
4. The FP8 and FP4 dequantization of ``src/weights.py`` against an
   independent decode of the bits, and against the reference loader of the
   tests.
5. The reference loader maps every tensor of the transformers model.

The pinned ``config.json`` and ``model.safetensors.index.json`` (about 6 MB)
come from the Hugging Face Hub, or from ``DEEPSEEK_V4_CHECKPOINT_DIR``. No
weight file is read.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v4/test/unit/test_loading.py -v
"""

import importlib.util
import json
import math
import os
import pathlib
import sys
import tomllib
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_deepseek_v4_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v4_test_utils")
MODEL_DIR = pathlib.Path(__file__).resolve().parents[2]

# The layout of the integration test: one trn2.48xlarge, TP 64 with EP 64.
WORLD_SIZE = 64
EP_DEGREE = 64


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")
    torch.manual_seed(42)


@pytest.fixture(scope="module")
def config_dir():
    return utils.resolve_config_dir()


@pytest.fixture(scope="module")
def raw_config(config_dir):
    with open(os.path.join(config_dir, "config.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def index_keys(config_dir):
    with open(os.path.join(config_dir, "model.safetensors.index.json")) as f:
        return set(json.load(f)["weight_map"])


class _StubGroup:
    """TP group stand-in. The model reads the size, the rank and ``device_group``."""

    device_group = None

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank


def _build_rank_model(monkeypatch, hf_config, rank: int, world_size: int, ep: int):
    """Build the model of one rank on the meta device, without a process group.

    The vocab-parallel embedding and LM head are replaced by modules with the
    same parameter shapes for ``world_size`` ranks.
    """
    model_mod = _local_src.load("model")

    class StubEmbedding(nn.Module):
        def __init__(self, vocab_size, embed_dim, dtype=None, tp_group=None):
            super().__init__()
            self.vocab_size_per_rank = math.ceil(vocab_size / world_size)
            self.weight = nn.Parameter(
                torch.empty(self.vocab_size_per_rank, embed_dim, dtype=dtype)
            )

    class StubColumnParallelLinear(nn.Module):
        def __init__(
            self,
            in_features,
            out_features,
            bias=False,
            dtype=None,
            gather_output=True,
            tp_group=None,
        ):
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(out_features // world_size, in_features, dtype=dtype)
            )

    ep_tp = world_size // ep
    monkeypatch.setattr(
        model_mod, "_tp_info", lambda: (_StubGroup(world_size, rank), world_size, rank)
    )
    monkeypatch.setattr(
        model_mod,
        "_ep_info",
        lambda tp_size, tp_rank: (ep, rank // ep_tp, ep_tp, rank % ep_tp),
    )
    monkeypatch.setattr(model_mod, "VocabDimShardedEmbedding", StubEmbedding)
    monkeypatch.setattr(
        model_mod,
        "neuron_nn",
        SimpleNamespace(ColumnParallelLinear=StubColumnParallelLinear),
    )
    with torch.device("meta"):
        return model_mod.DeepseekV4ForCausalLM.from_configs(hf_config, None)


def _mapped_keys(mappings: dict) -> set[str]:
    keys = set()
    for value in mappings.values():
        keys.update([value] if isinstance(value, str) else value)
    return keys


def _fp4_bits_to_float(codes: torch.Tensor) -> torch.Tensor:
    """Decode e2m1 codes from their sign, exponent and mantissa bits."""
    codes = codes.to(torch.int64)
    sign = 1.0 - 2.0 * ((codes >> 3) & 1).to(torch.float32)
    exponent = ((codes >> 1) & 3).to(torch.float32)
    mantissa = (codes & 1).to(torch.float32)
    magnitude = torch.where(
        exponent == 0,
        mantissa * 0.5,
        torch.exp2(exponent - 1) * (1 + mantissa * 0.5),
    )
    return sign * magnitude


def _bit_decode_fp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent FP4 dequantization. The low nibble holds the even column."""
    raw = packed.view(torch.uint8)
    rows, half = raw.shape
    out = torch.empty(rows, half * 2)
    out[:, 0::2] = _fp4_bits_to_float(raw & 0x0F)
    out[:, 1::2] = _fp4_bits_to_float(raw >> 4)
    block = out.shape[1] // scale.shape[1]
    exp = scale.view(torch.uint8).to(torch.float32) - 127.0
    return out * torch.exp2(exp).repeat_interleave(block, dim=1)


def _bit_decode_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent FP8 dequantization with one scale per [128, 128] block."""
    rows, cols = weight.shape
    exp = scale.view(torch.uint8).to(torch.float32) - 127.0
    s = torch.exp2(exp)[torch.arange(rows) // 128][:, torch.arange(cols) // 128]
    return weight.to(torch.float32) * s


# =============================================================================
# Registration, config and factory
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = _local_src.load().DeepseekV4ForCausalLM
    plugin = _local_src.load("plugin")

    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [
        (utils.ARCHITECTURE, "deepseek_v4_neuron.factory:DeepseekV4ForCausalLM")
    ]
    with open(MODEL_DIR / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"deepseek_v4_neuron": "deepseek_v4_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "deepseek_v4_neuron": "src"
    }

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)
    monkeypatch.undo()
    ModelRegistry.register_model(utils.ARCHITECTURE, factory_cls)
    assert utils.ARCHITECTURE in ModelRegistry.get_supported_archs()


def test_config_forms_agree(config_dir, raw_config):
    """The raw, the vLLM and the transformers config give the same values."""
    from vllm.transformers_utils.config import get_config

    DeepseekV4Config = _local_src.load("config").DeepseekV4Config

    assert raw_config["architectures"] == [utils.ARCHITECTURE]
    from_raw = DeepseekV4Config.from_configs(os.path.join(config_dir, "config.json"))
    from_hf = DeepseekV4Config.from_configs(utils.transformers_config(config_dir))
    from_vllm = DeepseekV4Config.from_configs(
        get_config(config_dir, trust_remote_code=False)
    )

    assert from_raw.num_hidden_layers == 43
    assert len(raw_config["compress_ratios"]) == 46
    assert from_raw.compress_ratios == raw_config["compress_ratios"][:43]
    assert from_raw.compress_ratios[:3] == [0, 0, 4]
    assert from_raw.compress_ratios.count(4) == 21
    assert from_raw.compress_ratios.count(128) == 20
    assert from_raw.num_hash_layers == 3
    assert from_raw.qk_rope_head_dim == 64
    assert from_raw.yarn_factor == 16.0
    assert from_raw.compress_rope_theta == 160000
    assert from_raw.torch_dtype == torch.bfloat16
    for name in (
        "compress_ratios",
        "num_hash_layers",
        "qk_rope_head_dim",
        "head_dim",
        "num_attention_heads",
        "o_groups",
        "o_lora_rank",
        "q_lora_rank",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "sliding_window",
        "index_topk",
        "hc_mult",
        "hc_sinkhorn_iters",
        "rope_theta",
        "compress_rope_theta",
        "yarn_factor",
        "yarn_original_max_position_embeddings",
        "yarn_beta_fast",
        "yarn_beta_slow",
        "swiglu_limit",
        "routed_scaling_factor",
        "vocab_size",
        "torch_dtype",
    ):
        assert getattr(from_raw, name) == getattr(from_hf, name), name
        assert getattr(from_raw, name) == getattr(from_vllm, name), name


def test_config_rejects_missing_ratios():
    DeepseekV4Config = _local_src.load("config").DeepseekV4Config

    with pytest.raises(ValueError, match="compress ratio"):
        DeepseekV4Config.from_configs({"num_hidden_layers": 2})
    with pytest.raises(ValueError, match="compress"):
        DeepseekV4Config.from_configs(
            {"num_hidden_layers": 3, "compress_ratios": [0, 4]}
        )


def test_factory_rejects_unsupported(monkeypatch, raw_config):
    """The factory rejects an unsupported dtype, ratio, parallel mode or length."""
    factory_mod = _local_src.load("factory")
    factory = factory_mod.DeepseekV4ForCausalLM

    with pytest.raises(ValueError, match="bfloat16"):
        factory._validate_config(dict(raw_config, torch_dtype="float32"), None)
    bad = dict(raw_config, compress_ratios=[0, 8] + raw_config["compress_ratios"][2:])
    with pytest.raises(ValueError, match="ratios 0, 4 and 128"):
        factory._validate_config(bad, None)

    def engine(max_len=2048, prefix=False, dp=1, pp=1, dcp=1, tp=64, spec=None):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=dp,
                pipeline_parallel_size=pp,
                decode_context_parallel_size=dcp,
                tensor_parallel_size=tp,
            ),
            speculative_config=spec,
            model_config=SimpleNamespace(max_model_len=max_len),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix),
        )

    cases = [
        (engine(), None),
        (engine(tp=32), None),
        (engine(max_len=2049), "max_model_len"),
        (engine(prefix=True), "prefix caching"),
        (engine(dp=2), "data parallelism"),
        (engine(pp=2), "pipeline parallelism"),
        (engine(dcp=2), "decode context parallelism"),
        (engine(tp=128), "does not divide"),
        (engine(tp=48), "does not divide"),
        (engine(spec=object()), "speculative decoding"),
    ]
    for vllm_config, error in cases:
        monkeypatch.setattr(
            factory_mod, "_current_vllm_config", lambda c=vllm_config: c
        )
        if error is None:
            factory._validate_config(raw_config, None)
        else:
            with pytest.raises(ValueError, match=error):
                factory._validate_config(raw_config, None)


# =============================================================================
# The TP 64 / EP 64 layout of the integration test
# =============================================================================


def test_checkpoint_key_coverage_tp64_ep64(monkeypatch, config_dir, index_keys):
    """Every checkpoint key, except the MTP keys, maps to a parameter of a rank.

    The test builds each of the 64 ranks on the meta device. Each mapped key
    must exist in the checkpoint index, and rank ``r`` must own the experts
    ``4r`` to ``4r + 3`` with their scales.
    """
    mtp_keys = {k for k in index_keys if k.startswith(utils.MTP_PREFIX)}
    assert mtp_keys, "The checkpoint has no MTP keys. Check the MTP key prefix."
    model_keys = index_keys - mtp_keys

    hf_config = utils.transformers_config(config_dir)
    covered = set()
    for rank in range(WORLD_SIZE):
        model = _build_rank_model(monkeypatch, hf_config, rank, WORLD_SIZE, EP_DEGREE)
        mappings = model.checkpoint_mappings(index_keys)
        assert set(mappings) == {n for n, _ in model.named_parameters()}, rank
        keys = _mapped_keys(mappings)
        missing = keys - index_keys
        assert not missing, f"rank {rank} maps unknown keys {sorted(missing)[:5]}"
        assert not keys & mtp_keys, f"rank {rank} maps MTP keys"
        assert mappings["model.layers.5.ffn.experts.w1"] == [
            f"layers.5.ffn.experts.{e}.w1.{s}"
            for e in range(4 * rank, 4 * rank + 4)
            for s in ("weight", "scale")
        ]
        covered |= keys
    not_covered = model_keys - covered
    assert not not_covered, (
        f"{len(not_covered)} keys load on no rank: {sorted(not_covered)[:10]}"
    )


def test_rank_shapes_tp64_ep64(monkeypatch, config_dir):
    """A rank owns one head, one o_lora block, 4 full experts and 1/64 of the rest."""
    hf_config = utils.transformers_config(config_dir)
    rank = 37
    model = _build_rank_model(monkeypatch, hf_config, rank, WORLD_SIZE, EP_DEGREE)
    params = {n: tuple(p.shape) for n, p in model.named_parameters()}
    attn = model.model.layers[2].attn
    lay = attn.layout
    assert (lay.num_heads, lay.head_base, lay.num_groups, lay.heads_in_group) == (
        1,
        rank,
        1,
        1,
    )
    # Head 37 is head 5 of output group 4.
    assert lay.group_slices() == [((4 * 1024, 5 * 1024), (5 * 512, 6 * 512))]
    assert params["model.layers.2.attn.wq_b.weight"] == (512, 1024)
    assert params["model.layers.2.attn.wo_a.weight"] == (1, 1024, 512)
    assert params["model.layers.2.attn.wo_b.weight"] == (1, 4096, 1024)
    assert params["model.layers.2.attn.attn_sink"] == (1,)
    assert params["model.layers.2.attn.wq_a.weight"] == (1024, 4096)
    assert params["model.layers.2.ffn.experts.w1"] == (4, 2048, 4096)
    assert params["model.layers.2.ffn.experts.w2"] == (4, 4096, 2048)
    assert params["model.layers.2.ffn.shared_experts.w1.weight"] == (32, 4096)
    assert params["model.layers.2.ffn.shared_experts.w2.weight"] == (4096, 32)
    assert params["model.embed.weight"] == (2020, 4096)
    assert params["lm_head.weight"] == (2020, 4096)
    assert model.model.layers[2].ffn.local_experts == list(range(148, 152))

    total = sum(p.numel() * p.element_size() for p in model.parameters())
    # 10.26 GiB of weights per rank. A logical NeuronCore at LNC 2 has 24 GiB.
    assert 10.0 * 2**30 < total < 10.5 * 2**30


# =============================================================================
# Dequantization
# =============================================================================


def test_fp8_dequant_matches_bit_decode():
    read_dequantized = _local_src.load("weights").read_dequantized

    weight = (torch.randn(384, 256) * 50).to(torch.float8_e4m3fn)
    scale = torch.randint(115, 135, (3, 2), dtype=torch.uint8)
    expected = _bit_decode_fp8(weight, scale)
    torch.testing.assert_close(
        read_dequantized(weight, scale), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        utils.dequantize_reference(weight, scale), expected, rtol=0, atol=0
    )
    for rows, cols in (
        ((100, 300), (5, 250)),
        ((128, 256), (0, 256)),
        ((0, 1), (255, 256)),
    ):
        got = read_dequantized(weight, scale, rows=rows, cols=cols)
        torch.testing.assert_close(
            got, expected[rows[0] : rows[1], cols[0] : cols[1]], rtol=0, atol=0
        )
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        torch.testing.assert_close(
            read_dequantized(weight, scale.view(e8m0)), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            utils.dequantize_reference(weight, scale.view(e8m0)),
            expected,
            rtol=0,
            atol=0,
        )


def test_fp4_dequant_matches_bit_decode():
    read_dequantized = _local_src.load("weights").read_dequantized

    packed = torch.randint(-128, 128, (32, 128), dtype=torch.int8)
    scale = torch.randint(118, 132, (32, 8), dtype=torch.uint8)
    expected = _bit_decode_fp4(packed, scale)
    torch.testing.assert_close(
        read_dequantized(packed, scale), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        utils.dequantize_reference(packed, scale), expected, rtol=0, atol=0
    )
    for rows, cols in (
        ((3, 17), (64, 160)),
        ((0, 32), (2, 30)),
        ((31, 32), (250, 256)),
    ):
        got = read_dequantized(packed, scale, rows=rows, cols=cols)
        torch.testing.assert_close(
            got, expected[rows[0] : rows[1], cols[0] : cols[1]], rtol=0, atol=0
        )


def test_tiny_checkpoint_round_trip():
    """The tiny checkpoint writer quantizes to values that decode back closely."""
    w = torch.randn(256, 256) * 0.05
    q8, s8 = utils.quantize_fp8_blocks(w)
    torch.testing.assert_close(_bit_decode_fp8(q8, s8), w, rtol=0.07, atol=1e-6)
    q4, s4 = utils.quantize_fp4_blocks(w)
    err = (_bit_decode_fp4(q4, s4) - w).abs().max()
    assert err <= w.abs().max() / 4


# =============================================================================
# Reference loader
# =============================================================================


def test_reference_loader_maps_every_hf_tensor(config_dir, index_keys):
    """Every tensor of the transformers model gets a checkpoint key.

    The test builds the transformers DeepSeek-V4 model of the pinned config on
    the meta device. The renamed non-MTP checkpoint keys must give exactly its
    parameters and persistent buffers, and the routed experts must be
    complete for each layer.
    """
    from transformers import AutoModelForCausalLM

    config = utils.transformers_config(config_dir)
    del config.quantization_config
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    expected = set(model.state_dict())

    renamed = {}
    for key in index_keys:
        if key.startswith(utils.MTP_PREFIX) or key.endswith(".scale"):
            continue
        renamed.setdefault(utils.checkpoint_key_to_hf(key), []).append(key)
    assert set(renamed) == expected
    for name, keys in renamed.items():
        if name.endswith("experts.gate_up_proj"):
            assert len(keys) == 2 * config.n_routed_experts, name
        elif name.endswith("experts.down_proj"):
            assert len(keys) == config.n_routed_experts, name
        else:
            assert len(keys) == 1, (name, keys)
