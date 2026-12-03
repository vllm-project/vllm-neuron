# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Glm4MoeLite registration, config, factory, construction and loader tests (CPU mode).

These tests need no Neuron device and no GLM-4.7-Flash weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   and the architecture resolves to the factory in ``src/factory.py``. vLLM
   ships its own class for the architecture, which the install replaces.
2. Config. The pinned ``config.json`` maps to ``Glm4MoeLiteConfig`` (from a
   dict, a file and a transformers config), and the factory rejects the
   configurations that the implementation does not support, including a
   prefill that would take more than one step.
3. Construction at the device geometry. The full 47-layer model is built on
   the meta device for TP 4. The test checks the parameter shapes, the KV
   spec, and that the weight mappings cover exactly the tensors of the
   published checkpoint, without the MTP layer.
4. Weight loaders. The attention, expert and router loaders give back the
   checkpoint tensors (with the RoPE rows permuted) when the shards of all 4
   ranks are put together, and the permuted RoPE rows with ``rotate_half``
   RoPE equal the transformers interleaved RoPE.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/glm4_moe_lite/test/unit/ -v
"""

import contextlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_glm4_moe_lite_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_lite_test_utils")

# The module name under which the loader registers ``src/``. ``mock.patch``
# needs it as a string, and so does the ``__module__`` check.
_SRC = _local_src.SRC_PACKAGE
_SRC_MODEL = f"{_SRC}.model"

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = utils.ARCHITECTURE
DEVICE_TP = utils.DEVICE_TP


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _group(world_size: int, rank: int) -> MagicMock:
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    return group


@contextlib.contextmanager
def _fake_tp(world_size: int, rank: int):
    """Give the model a TP group without a process group."""
    tp_group = _group(world_size, rank)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_MODEL}.get_tp_group", return_value=tp_group))
        if world_size > 1:
            stack.enter_context(
                patch("torch.distributed.is_initialized", return_value=True)
            )
            stack.enter_context(
                patch("torch.distributed.get_world_size", return_value=world_size)
            )
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield tp_group


class _TensorSlice:
    """Minimal ``PySafeSlice`` stand-in over a torch tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def get_shape(self):
        return list(self._t.shape)

    def __getitem__(self, idx):
        return self._t[idx]


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml installs src/ as glm4_moe_lite_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {
            "glm4_moe_lite_neuron": "glm4_moe_lite_neuron.plugin:register"
        }
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {
            "glm4_moe_lite_neuron": "src",
            "glm4_moe_lite_neuron.kernels": "src/kernels",
        }
        assert setuptools_cfg["packages"] == [
            "glm4_moe_lite_neuron",
            "glm4_moe_lite_neuron.kernels",
        ]

    def test_plugin_registers_lazy_factory(self):
        """register() adds the lazy factory entry, and a second call is safe."""
        from vllm import ModelRegistry

        register = _local_src.load("plugin").register
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            register()
            register()
            entry = ModelRegistry.models[ARCHITECTURE]
            assert type(entry).__name__ == "_LazyRegisteredModel"
            assert entry.module_name == "glm4_moe_lite_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_vllm_ships_its_own_class(self):
        """Without this folder, vLLM maps the architecture to its own class.

        The README says that the install replaces that entry.
        """
        from vllm.model_executor.models.registry import _VLLM_MODELS

        assert _VLLM_MODELS[ARCHITECTURE] == ("glm4_moe_lite", ARCHITECTURE)


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def _check(self, cfg):
        raw = utils.PINNED_CONFIG
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "moe_intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "n_routed_experts",
            "n_shared_experts",
            "num_experts_per_tok",
            "first_k_dense_replace",
            "tie_word_embeddings",
        ):
            assert getattr(cfg, field) == raw[field], field
        assert cfg.routed_scaling_factor == pytest.approx(1.8)
        assert cfg.rms_norm_eps == pytest.approx(1e-5)
        assert cfg.rope_theta == pytest.approx(1e6)
        assert cfg.rope_interleave is True
        assert cfg.torch_dtype == torch.bfloat16
        assert cfg.qk_head_dim == cfg.v_head_dim == 256

    def test_from_dict(self):
        config = _local_src.load("config")
        self._check(config.Glm4MoeLiteConfig.from_configs(dict(utils.PINNED_CONFIG)))

    def test_from_file(self, tmp_path):
        config = _local_src.load("config")
        path = tmp_path / "config.json"
        path.write_text(json.dumps(utils.PINNED_CONFIG))
        self._check(config.Glm4MoeLiteConfig.from_configs(str(path)))

    def test_from_transformers_config(self):
        """transformers 5 keeps the RoPE base under rope_parameters."""
        config = _local_src.load("config")
        hf = utils.hf_config()
        assert hf.rope_parameters["rope_theta"] == pytest.approx(1e6)
        self._check(config.Glm4MoeLiteConfig.from_configs(hf))

    def test_mlp_layer_types_set_the_dense_prefix(self):
        config = _local_src.load("config")
        cfg = config.Glm4MoeLiteConfig.from_configs(
            {"num_hidden_layers": 4, "mlp_layer_types": ["dense"] * 2 + ["sparse"] * 2}
        )
        assert cfg.first_k_dense_replace == 2
        with pytest.raises(ValueError, match="mlp_layer_types"):
            config.Glm4MoeLiteConfig.from_configs(
                {"mlp_layer_types": ["sparse", "dense"]}
            )

    def test_pinned_config_passes_validation(self):
        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        Factory._validate_config(utils.hf_config(), None)
        Factory._validate_config(dict(utils.PINNED_CONFIG), None)

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"dtype": "float16"}, "bfloat16"),
            ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
            ({"q_lora_rank": None}, "q_lora_rank"),
            ({"attention_bias": True}, "attention bias"),
            ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "default RoPE"),
            ({"n_group": 2, "topk_group": 1}, "n_group"),
            ({"topk_method": "greedy"}, "noaux_tc"),
            ({"hidden_act": "gelu"}, "silu"),
        ],
    )
    def test_factory_rejects_unsupported_config(self, overrides, match):
        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        cfg = dict(utils.PINNED_CONFIG)
        cfg.update(overrides)
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(cfg, None)

    def test_factory_rejects_neuron_quantization(self):
        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        neuron_config = MagicMock(quantization="fp8")
        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(dict(utils.PINNED_CONFIG), neuron_config)

    def test_prefill_config_validation(self):
        """A prefill must take one step: no segmented prefill, no smaller budget."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        Factory._validate_prefill_config(None, 2048, 2048)
        Factory._validate_prefill_config(NeuronConfig(), 4096, 2048)
        # Outside an engine there is no length to check.
        Factory._validate_prefill_config(NeuronConfig(), None, None)
        with pytest.raises(ValueError, match="at least max_model_len"):
            Factory._validate_prefill_config(NeuronConfig(), 1024, 2048)
        with pytest.raises(ValueError, match="segmented prefill"):
            Factory._validate_prefill_config(
                NeuronConfig(kv_segment_size_buckets=[1024]), 2048, 2048
            )

    def test_engine_config_validation(self):
        """The engine must size an expanded K/V cache and prefill in one step."""
        from types import SimpleNamespace

        Factory = _local_src.load().Glm4MoeLiteForCausalLM

        def engine(use_mla: bool, budget: int):
            return SimpleNamespace(
                model_config=SimpleNamespace(use_mla=use_mla, max_model_len=2048),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
            )

        Factory._validate_engine_config(None, engine(False, 2048))
        # A CPU test worker can have no engine config.
        Factory._validate_engine_config(None, None)
        with pytest.raises(ValueError, match="VLLM_MLA_DISABLE=1"):
            Factory._validate_engine_config(None, engine(True, 2048))
        with pytest.raises(ValueError, match="at least max_model_len"):
            Factory._validate_engine_config(None, engine(False, 1024))


# =============================================================================
# 3. Construction at the device geometry (meta device, TP 4)
# =============================================================================


@pytest.fixture(scope="module")
def tp4_model():
    """The full 47-layer model of rank 1 at TP 4, built on the meta device."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().Glm4MoeLiteForCausalLM
    with _fake_tp(DEVICE_TP, 1), torch.device("meta"):
        model = Factory.from_configs(
            utils.hf_config(), NeuronConfig(on_device_sampling_config=None)
        )
    return model


class TestConstruction:
    def test_model_class(self, tp4_model):
        assert type(tp4_model).__module__ == _SRC_MODEL
        assert len(tp4_model.model.layers) == 47

    def test_attention_shapes(self, tp4_model):
        attn = tp4_model.model.layers[0].self_attn
        # 20 heads at TP 4: 5 heads on each rank.
        assert attn.num_heads_per_rank == 5
        assert attn.num_key_value_heads_per_rank == 5
        assert attn.head_dim == 256
        assert attn.o_proj_head_tile == 128
        assert attn.scaling == pytest.approx(256**-0.5)
        assert tuple(attn.q_a_proj_weight.shape) == (2048, 768)
        assert tuple(attn.q_b_proj_weight.shape) == (768, 5 * 256)
        assert tuple(attn.kv_a_proj_with_mqa_weight.shape) == (2048, 512 + 64)
        assert tuple(attn.kv_b_proj_weight.shape) == (512, 5 * (192 + 256))
        assert tuple(attn.o_proj_weight.shape) == (5 * 256, 2048)

    def test_mlp_shapes(self, tp4_model):
        model = _local_src.load("model")
        dense = tp4_model.model.layers[0].mlp
        assert isinstance(dense, model.Glm4MoeLiteMLP)
        assert tuple(dense.gate_proj_weight.shape) == (2048, 10240 // 4)
        assert tuple(dense.down_proj_weight.shape) == (10240 // 4, 2048)
        for layer in tp4_model.model.layers[1:]:
            assert isinstance(layer.mlp, model.Glm4MoeLiteMoE)
        moe = tp4_model.model.layers[1].mlp
        assert moe.intermediate_size_per_rank == 384
        assert tuple(moe.experts_gate_up_proj.shape) == (64, 2048, 2, 384)
        assert tuple(moe.experts_down_proj.shape) == (64, 384, 2048)
        assert moe.router_weight.dtype == torch.float32
        assert tuple(moe.router_weight.shape) == (2048, 64)
        assert moe.e_score_correction_bias.dtype == torch.float32
        assert tuple(moe.shared_experts.gate_proj_weight.shape) == (2048, 384)

    def test_lm_head_and_embedding_shapes(self, tp4_model):
        assert tuple(tp4_model.lm_head.weight.shape) == (154880 // 4, 2048)
        assert tp4_model.model.embed_tokens.vocab_size_per_rank == 154880 // 4

    def test_kv_spec(self, tp4_model):
        spec = tp4_model.get_kv_spec()
        assert len(spec.layers) == 47
        for i, layer in enumerate(spec.layers):
            assert layer.name == f"layers.{i}.self_attn"
            assert layer.num_kv_heads == 5
            assert layer.head_size == 256
            assert layer.dtype == torch.bfloat16
            assert layer.sliding_window_size is None

    def test_weight_mappings_cover_the_checkpoint(self, tp4_model):
        """Every mapped key exists once, and every non-MTP checkpoint key is mapped."""
        model = _local_src.load("model")
        mappings = model.build_weight_mappings(tp4_model.config)
        params = {name for name, _ in tp4_model.named_parameters()}
        mapped = []
        for name, value in mappings.items():
            assert name in params, name
            mapped.extend(value if isinstance(value, list) else [value])
        # The embedding, the final norm and the LM head use the parameter name.
        identity = sorted(params - set(mappings))
        assert identity == [
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.norm.weight",
        ]
        mapped.extend(identity)
        assert len(mapped) == len(set(mapped)), "A checkpoint key is mapped twice."
        expected = utils.checkpoint_keys(47, 64)
        assert len(expected) == utils.NUM_MODEL_KEYS == 9491
        assert utils.NUM_CHECKPOINT_KEYS - utils.NUM_MTP_KEYS == 9491
        assert set(mapped) == expected
        assert not any(k.startswith("model.layers.47.") for k in mapped)

    def test_tp_that_does_not_divide_the_heads_is_rejected(self):
        """20 heads do not divide by 8."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load().Glm4MoeLiteForCausalLM
        with (
            _fake_tp(8, 0),
            torch.device("meta"),
            pytest.raises(ValueError, match="num_attention_heads"),
        ):
            Factory.from_configs(utils.hf_config(num_hidden_layers=2), NeuronConfig())


# =============================================================================
# 4. Weight loaders
# =============================================================================


def _rope_reference(x_rot: torch.Tensor, positions: torch.Tensor, theta: float):
    """Interleaved RoPE of transformers on [T, ..., Dr] (pairs (0, 1), (2, 3), ...)."""
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (
        apply_rotary_pos_emb_interleave,
    )

    rope = x_rot.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope, 2, dtype=torch.float64) / rope))
    emb = torch.cat([positions[:, None] * inv_freq[None, :]] * 2, dim=-1)
    cos, sin = emb.cos(), emb.sin()
    # [T, N, Dr] -> [1, N, T, Dr]
    q = x_rot.transpose(0, 1).unsqueeze(0)
    k = torch.zeros(1, 1, x_rot.shape[0], rope, dtype=x_rot.dtype)
    q_out, _ = apply_rotary_pos_emb_interleave(q, k, cos.unsqueeze(0), sin.unsqueeze(0))
    return q_out[0].transpose(0, 1), cos, sin


def test_rope_deinterleave_matches_transformers():
    """rotate_half RoPE on the permuted rows equals the interleaved RoPE."""
    model = _local_src.load("model")
    tokens, heads, rope_dim, in_dim = 7, 3, 64, 32
    x = torch.randn(tokens, in_dim, dtype=torch.float64)
    w = torch.randn(heads * rope_dim, in_dim, dtype=torch.float64)
    positions = torch.arange(100, 100 + tokens, dtype=torch.float64)

    ref, cos, sin = _rope_reference(
        (x @ w.T).view(tokens, heads, rope_dim), positions, 1e6
    )
    permuted = model.deinterleave_rope_rows(w, 0, rope_dim, rope_dim)
    out = model._apply_rotary_emb(
        (x @ permuted.T).view(tokens, heads, rope_dim),
        cos.unsqueeze(1),
        sin.unsqueeze(1),
    )
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)


def test_rotary_embedding_tables():
    """The cos and sin tables equal the transformers rotary embedding."""
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (
        Glm4MoeLiteRotaryEmbedding as HFRotary,
    )

    config = _local_src.load("config")
    model = _local_src.load("model")
    hf = utils.hf_config()
    cfg = config.Glm4MoeLiteConfig.from_configs(hf)
    rotary = model.Glm4MoeLiteRotaryEmbedding(cfg)
    positions = torch.tensor([0, 1, 37, 4095], dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    assert tuple(cos.shape) == (4, 64)
    x = torch.zeros(1, 4, 64)
    ref_cos, ref_sin = HFRotary(hf)(x, positions.long().unsqueeze(0))
    torch.testing.assert_close(cos, ref_cos[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, ref_sin[0], rtol=0, atol=1e-6)


def test_q_b_proj_shards_reconstruct_checkpoint():
    """The per-rank q_b_proj shards are the head shards with permuted RoPE rows."""
    model = _local_src.load("model")
    q_lora, heads, nope, rope = 768, 20, 192, 64
    qk = nope + rope
    full = torch.randn(heads * qk, q_lora, dtype=torch.bfloat16)
    per_rank = heads // DEVICE_TP
    loader = model.q_b_proj_weight_loader(per_rank, nope, rope, True)
    shards = [loader.load([_TensorSlice(full)], r) for r in range(DEVICE_TP)]
    for shard in shards:
        assert tuple(shard.shape) == (q_lora, per_rank * qk)
        assert shard.dtype == torch.bfloat16
    rows = torch.cat([s.T for s in shards], dim=0).view(heads, qk, q_lora)
    ref = full.view(heads, qk, q_lora)
    torch.testing.assert_close(rows[:, :nope], ref[:, :nope], rtol=0, atol=0)
    torch.testing.assert_close(rows[:, nope:, :][:, : rope // 2], ref[:, nope::2])
    torch.testing.assert_close(rows[:, nope:, :][:, rope // 2 :], ref[:, nope + 1 :: 2])

    # Without the interleaved layout, the loader is a plain head shard.
    plain = model.q_b_proj_weight_loader(per_rank, nope, rope, False)
    torch.testing.assert_close(
        torch.cat([plain.load([_TensorSlice(full)], r).T for r in range(4)]), full
    )


def test_kv_a_proj_is_replicated_with_permuted_rope_rows():
    model = _local_src.load("model")
    hidden, kv_lora, rope = 2048, 512, 64
    full = torch.randn(kv_lora + rope, hidden, dtype=torch.bfloat16)
    loader = model.kv_a_proj_weight_loader(kv_lora, rope, True)
    for rank in range(DEVICE_TP):
        shard = loader.load([_TensorSlice(full)], rank)
        assert tuple(shard.shape) == (hidden, kv_lora + rope)
        torch.testing.assert_close(shard[:, :kv_lora], full[:kv_lora].T)
        torch.testing.assert_close(
            shard[:, kv_lora:].T,
            torch.cat([full[kv_lora::2], full[kv_lora + 1 :: 2]]),
            rtol=0,
            atol=0,
        )


def test_kv_b_and_o_proj_shards_reconstruct_checkpoint(tp4_model):
    """kv_b_proj is column-sharded by head and o_proj is row-sharded by head."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    attn = tp4_model.model.layers[0].self_attn
    kv_b = torch.randn(20 * (192 + 256), 512, dtype=torch.bfloat16)
    o = torch.randn(2048, 20 * 256, dtype=torch.bfloat16)
    kv_b_loader = get_weight_loader(attn.kv_b_proj_weight)
    o_loader = get_weight_loader(attn.o_proj_weight)
    kv_b_shards = [kv_b_loader.load([_TensorSlice(kv_b)], r) for r in range(4)]
    o_shards = [o_loader.load([_TensorSlice(o)], r) for r in range(4)]
    assert tuple(kv_b_shards[0].shape) == (512, 5 * 448)
    assert tuple(o_shards[0].shape) == (5 * 256, 2048)
    torch.testing.assert_close(torch.cat(kv_b_shards, dim=1), kv_b.T)
    torch.testing.assert_close(torch.cat(o_shards, dim=0), o.T)


def test_expert_shards_reconstruct_checkpoint():
    """The fused gate/up and the down loaders shard the intermediate dim."""
    model = _local_src.load("model")
    num_experts, hidden, inter = 8, 256, 1536
    shard = inter // DEVICE_TP
    gates = [torch.randn(inter, hidden, dtype=torch.bfloat16) for _ in range(8)]
    ups = [torch.randn(inter, hidden, dtype=torch.bfloat16) for _ in range(8)]
    downs = [torch.randn(hidden, inter, dtype=torch.bfloat16) for _ in range(8)]
    fused_loader = model.fused_gate_up_expert_weight_loader(shard, num_experts)
    down_loader = model.stacked_expert_weight_loader(shard, is_down_proj=True)
    fused = [
        fused_loader.load([_TensorSlice(t) for t in gates + ups], r)
        for r in range(DEVICE_TP)
    ]
    down = [
        down_loader.load([_TensorSlice(t) for t in downs], r) for r in range(DEVICE_TP)
    ]
    assert tuple(fused[0].shape) == (num_experts, hidden, 2, shard)
    assert tuple(down[0].shape) == (num_experts, shard, hidden)
    fused_full = torch.cat(fused, dim=3)
    down_full = torch.cat(down, dim=1)
    for e in range(num_experts):
        torch.testing.assert_close(fused_full[e, :, 0, :], gates[e].T)
        torch.testing.assert_close(fused_full[e, :, 1, :], ups[e].T)
        torch.testing.assert_close(down_full[e], downs[e].T)
    with pytest.raises(ValueError, match="slices"):
        fused_loader.load([_TensorSlice(t) for t in gates], 0)


def test_router_loaders_keep_fp32():
    model = _local_src.load("model")
    weight = torch.randn(64, 2048, dtype=torch.bfloat16)
    bias = torch.rand(64, dtype=torch.float32)
    w = model.fp32_transposed_weight_loader().load([_TensorSlice(weight)], 3)
    b = model.fp32_weight_loader().load([_TensorSlice(bias)], 3)
    assert w.dtype == b.dtype == torch.float32
    torch.testing.assert_close(w, weight.float().T, rtol=0, atol=0)
    torch.testing.assert_close(b, bias, rtol=0, atol=0)
