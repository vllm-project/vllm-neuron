# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OLMoE registration, config, construction, loader and router tests (CPU mode).

These tests need no Neuron device and no OLMoE weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   and the architecture resolves to the factory in ``src/factory.py``.
2. Config. The published ``config.json`` maps to ``OlmoeConfig``, and the
   factory rejects configurations that the implementation does not support.
3. Construction at the device geometry. The full 16-layer model is built on
   the meta device for TP 8 ranks. The test checks the parameter shapes, the
   KV spec, and that the weight mappings cover exactly the 3,219 tensors of
   the published checkpoint.
4. Weight loaders. The expert, QK-norm and router loaders give back the
   checkpoint tensors when the shards of all TP 8 ranks are put together.
5. KV write. A padding slot (-1) in a prefill goes to the null block, not to
   the last KV block.
6. Router. The PyTorch path of ``src/router.py`` matches the HF OLMoE router
   (softmax over all experts, top-k, no renormalization).

``test/unit/test_tiny_olmoe_e2e.py`` runs the assembled model through vLLM.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/olmoe/test/unit/ -v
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
    name = "contrib_olmoe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The module name under which the loader registers ``src/``. ``mock.patch``
# needs it as a string, and so does the ``__module__`` check.
_SRC = _local_src.SRC_PACKAGE
_SRC_MODEL = f"{_SRC}.model"

FOLDER = Path(__file__).resolve().parents[2]
ARCHITECTURE = "OlmoeForCausalLM"
DEVICE_TP = 8

# Published config.json of allenai/OLMoE-1B-7B-0924 at revision
# 6d84c48581ece794365f2b8e9cfb043c68ade9c5.
OLMOE_1B_7B_CONFIG = {
    "architectures": ["OlmoeForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "clip_qkv": None,
    "eos_token_id": 50279,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 1024,
    "max_position_embeddings": 4096,
    "model_type": "olmoe",
    "norm_topk_prob": False,
    "num_attention_heads": 16,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 16,
    "num_key_value_heads": 16,
    "output_router_logits": False,
    "pad_token_id": 1,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "router_aux_loss_coef": 0.01,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.43.0.dev0",
    "use_cache": True,
    "vocab_size": 50304,
}

# Number of tensors in model.safetensors.index.json of the published checkpoint.
OLMOE_1B_7B_NUM_CHECKPOINT_KEYS = 3219


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _hf_config(**overrides):
    """Return the published config as a transformers ``OlmoeConfig``."""
    from transformers import OlmoeConfig

    cfg = dict(OLMOE_1B_7B_CONFIG)
    cfg.update(overrides)
    return OlmoeConfig(**cfg)


def _published_checkpoint_keys(num_layers: int, num_experts: int) -> set[str]:
    """Return the tensor names of the published OLMoE checkpoint."""
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys |= {
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.mlp.gate.weight",
        }
        for e in range(num_experts):
            keys |= {
                f"{p}.mlp.experts.{e}.{proj}.weight"
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
    return keys


@contextlib.contextmanager
def _fake_tp(world_size: int, rank: int):
    """Give the model a TP group of ``world_size`` without a process group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_MODEL}.get_tp_group", return_value=group))
        if world_size > 1:
            stack.enter_context(
                patch("torch.distributed.is_initialized", return_value=True)
            )
            stack.enter_context(
                patch("torch.distributed.get_world_size", return_value=world_size)
            )
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield group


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
        """pyproject.toml installs src/ as olmoe_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"olmoe_neuron": "olmoe_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {"olmoe_neuron": "src"}
        assert setuptools_cfg["packages"] == ["olmoe_neuron"]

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
            assert entry.module_name == "olmoe_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = _local_src.load().OlmoeForCausalLM
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def test_published_config_maps_all_fields(self, tmp_path):
        """config.json (a dict, a file path or a transformers config) maps fully."""
        OlmoeConfig = _local_src.load("config").OlmoeConfig

        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(OLMOE_1B_7B_CONFIG))
        for source in (dict(OLMOE_1B_7B_CONFIG), str(config_file), _hf_config()):
            cfg = OlmoeConfig.from_configs(source)
            assert cfg.vocab_size == 50304
            assert cfg.hidden_size == 2048
            assert cfg.intermediate_size == 1024
            assert cfg.num_hidden_layers == 16
            assert cfg.num_attention_heads == 16
            assert cfg.num_key_value_heads == 16
            assert cfg.head_dim == 128
            assert cfg.max_position_embeddings == 4096
            assert cfg.rms_norm_eps == 1e-5
            assert cfg.rope_theta == 10000.0
            assert cfg.num_experts == 64
            assert cfg.num_experts_per_tok == 8
            assert cfg.norm_topk_prob is False
            assert cfg.clip_qkv is None
            assert cfg.attention_bias is False
            assert cfg.tie_word_embeddings is False
            assert cfg.torch_dtype == torch.bfloat16

    def test_rope_theta_from_rope_parameters(self):
        """A transformers 5 config keeps rope_theta under rope_parameters."""
        OlmoeConfig = _local_src.load("config").OlmoeConfig

        hf = _hf_config(rope_theta=500000.0)
        assert "rope_theta" not in hf.to_dict()
        assert OlmoeConfig.from_configs(hf).rope_theta == 500000.0

    def test_factory_accepts_published_config(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").OlmoeForCausalLM

        Factory._validate_config(_hf_config(), None)
        Factory._validate_config(dict(OLMOE_1B_7B_CONFIG), NeuronConfig())
        Factory._validate_config(_hf_config(), NeuronConfig(quantization="bf16"))

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"norm_topk_prob": True}, "norm_topk_prob"),
            ({"clip_qkv": 8.0}, "clip_qkv"),
            ({"attention_bias": True}, "attention_bias"),
            ({"hidden_act": "gelu"}, "hidden_act"),
            ({"tie_word_embeddings": True}, "tie_word_embeddings"),
            ({"torch_dtype": "float32"}, "bfloat16"),
            (
                {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
                "rope_type",
            ),
            ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, match):
        Factory = _local_src.load("factory").OlmoeForCausalLM

        cfg = dict(OLMOE_1B_7B_CONFIG)
        cfg.update(override)
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(cfg, None)

    def test_factory_rejects_weight_quantization(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").OlmoeForCausalLM
        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(_hf_config(), NeuronConfig(quantization="mxfp8"))

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A prompt split over prefill steps needs segmented prefill."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        check = _local_src.load("factory").OlmoeForCausalLM._validate_prefill_chunking
        # One prefill step holds the whole context.
        check(NeuronConfig(), max_num_batched_tokens=4096, max_model_len=4096)
        # Segmented prefill reads the earlier tokens from the KV cache.
        check(
            NeuronConfig(kv_segment_size_buckets=[1024]),
            max_num_batched_tokens=1024,
            max_model_len=4096,
        )
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(NeuronConfig(), max_num_batched_tokens=1000, max_model_len=4096)
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(None, max_num_batched_tokens=2048, max_model_len=4096)


# =============================================================================
# 3. Construction at the device geometry (TP 8, meta device)
# =============================================================================


class TestTP8Construction:
    @pytest.mark.parametrize("rank", [0, DEVICE_TP - 1])
    def test_tp8_shapes_and_checkpoint_coverage(self, rank):
        Factory = _local_src.load("factory").OlmoeForCausalLM
        Impl = _local_src.load("model").OlmoeForCausalLM

        with _fake_tp(DEVICE_TP, rank), torch.device("meta"):
            model = Factory.from_configs(_hf_config(), None)
        assert type(model) is Impl
        assert type(model).__module__ == _SRC_MODEL

        H, I, V, Dh, E = 2048, 1024, 50304, 128, 64  # noqa: E741
        q_per_rank = 16 // DEVICE_TP * Dh
        kv_per_rank = 16 // DEVICE_TP * Dh
        qkv = q_per_rank + 2 * kv_per_rank

        attn = model.model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == 2
        assert attn.num_key_value_heads_per_rank == 2
        assert attn.num_kv_replicas == 1
        assert tuple(attn.qkv_proj_weight.shape) == (H, qkv)
        assert tuple(attn.o_proj_weight.shape) == (q_per_rank, H)
        assert tuple(attn.q_norm_weight.shape) == (q_per_rank,)
        assert tuple(attn.k_norm_weight.shape) == (kv_per_rank,)
        assert tuple(attn.decode_qkv_identity.shape) == (qkv, qkv)

        mlp = model.model.layers[0].mlp
        assert tuple(mlp.router_weight.shape) == (E, H)
        assert mlp.router_weight.dtype == torch.float32
        assert tuple(mlp.gate_up_proj_weight.shape) == (E, H, 2, I // DEVICE_TP)
        assert tuple(mlp.down_proj_weight.shape) == (E, I // DEVICE_TP, H)
        assert mlp.gate_up_proj_weight.dtype == torch.bfloat16

        assert tuple(model.model.embed_tokens.weight.shape) == (V // DEVICE_TP, H)
        assert tuple(model.lm_head.weight.shape) == (V // DEVICE_TP, H)

        # Every parameter has a mapping, and every mapping names a parameter.
        mappings = model.get_weight_mappings()
        param_names = {n for n, _ in model.named_parameters()}
        assert set(mappings) == param_names

        # The mapped checkpoint keys are exactly the published checkpoint keys.
        mapped_keys = set()
        for v in mappings.values():
            mapped_keys |= set(v) if isinstance(v, list) else {v}
        expected = _published_checkpoint_keys(16, E)
        assert len(expected) == OLMOE_1B_7B_NUM_CHECKPOINT_KEYS
        assert mapped_keys == expected

        kv_spec = model.get_kv_spec()
        assert len(kv_spec.layers) == 16
        assert kv_spec.layers[0].num_kv_heads == 2
        assert kv_spec.layers[0].head_size == Dh
        assert kv_spec.layers[0].sliding_window_size is None

    @pytest.mark.parametrize("world_size", [3, 32])
    def test_tp_degree_that_does_not_divide_raises(self, world_size):
        Factory = _local_src.load("factory").OlmoeForCausalLM

        with _fake_tp(world_size, 0), torch.device("meta"):
            with pytest.raises(ValueError, match="not divisible"):
                Factory.from_configs(_hf_config(), None)


# =============================================================================
# 4. Weight loaders at TP 8
# =============================================================================


class TestLoaders:
    E, H, I = 4, 16, 64  # noqa: E741

    def test_expert_gate_up_shards_reconstruct_checkpoint(self):
        model = _local_src.load("model")
        E, H, I = self.E, self.H, self.I  # noqa: E741
        shard = I // DEVICE_TP
        gate = [torch.randn(I, H) for _ in range(E)]
        up = [torch.randn(I, H) for _ in range(E)]
        loader = model._expert_gate_up_loader(E, shard)
        slices = [_TensorSlice(t) for t in gate + up]

        shards = [loader.load(slices, rank) for rank in range(DEVICE_TP)]
        for s in shards:
            assert tuple(s.shape) == (E, H, 2, shard)
        full = torch.cat(shards, dim=-1)  # [E, H, 2, I]
        for e in range(E):
            torch.testing.assert_close(full[e, :, 0, :], gate[e].T, rtol=0, atol=0)
            torch.testing.assert_close(full[e, :, 1, :], up[e].T, rtol=0, atol=0)

    def test_expert_down_shards_reconstruct_checkpoint(self):
        model = _local_src.load("model")
        E, H, I = self.E, self.H, self.I  # noqa: E741
        shard = I // DEVICE_TP
        down = [torch.randn(H, I) for _ in range(E)]
        loader = model._expert_down_loader(E, shard)
        slices = [_TensorSlice(t) for t in down]

        shards = [loader.load(slices, rank) for rank in range(DEVICE_TP)]
        for s in shards:
            assert tuple(s.shape) == (E, shard, H)
        full = torch.cat(shards, dim=1)  # [E, I, H]
        for e in range(E):
            torch.testing.assert_close(full[e], down[e].T, rtol=0, atol=0)

    def test_qk_norm_shards_follow_heads(self):
        """Each rank keeps the norm weights of its heads, also with KV replicas."""
        model = _local_src.load("model")
        weight = torch.randn(16 * 4)  # 16 heads of size 4

        q_loader = model._norm_shard_loader(shard_size=8, num_replicas=1)
        q = [q_loader.load([_TensorSlice(weight)], r) for r in range(DEVICE_TP)]
        torch.testing.assert_close(torch.cat(q), weight, rtol=0, atol=0)

        # Two ranks share one KV head shard.
        kv_loader = model._norm_shard_loader(shard_size=8, num_replicas=2)
        kv = [kv_loader.load([_TensorSlice(weight)], r) for r in range(DEVICE_TP)]
        for r in range(DEVICE_TP):
            torch.testing.assert_close(kv[r], weight[(r // 2) * 8 : (r // 2 + 1) * 8])

    def test_router_loader_keeps_full_weight_in_fp32(self):
        model = _local_src.load("model")
        weight = torch.randn(64, 32).to(torch.bfloat16)
        loader = model._router_loader()
        for rank in (0, DEVICE_TP - 1):
            loaded = loader.load([_TensorSlice(weight)], rank)
            assert loaded.dtype == torch.float32
            # The BF16 to FP32 cast is exact.
            assert torch.equal(loaded.to(torch.bfloat16), weight)


# =============================================================================
# 5. KV cache write with padding slots
# =============================================================================


class TestKVWrite:
    def test_prefill_kv_write_sends_padding_to_null_block(self):
        """A padding slot (-1) must not write into the last KV block.

        ``slot // block_size`` maps -1 to block -1, the last block, which then
        holds the K/V of a padding token. The model maps the slots through
        ``paged_slot_indices``, which sends -1 to the null block (slot 0).
        """
        model = _local_src.load("model")
        OlmoeConfig = _local_src.load("config").OlmoeConfig

        cfg = OlmoeConfig.from_configs(
            dict(
                OLMOE_1B_7B_CONFIG,
                hidden_size=256,
                num_attention_heads=2,
                num_key_value_heads=2,
                intermediate_size=128,
                num_experts=4,
                num_experts_per_tok=2,
            )
        )
        cfg.torch_dtype = torch.float32
        with _fake_tp(1, 0):
            attn = model.OlmoeAttention(cfg, layer_idx=0)
        with torch.no_grad():
            for param in attn.parameters():
                param.copy_(0.05 * torch.randn_like(param))

        num_blocks, block_size, real, pad = 4, 8, 12, 4
        shape = (num_blocks, 2, block_size, cfg.head_dim)
        attn.k_cache = torch.zeros(shape)
        attn.v_cache = torch.zeros(shape)
        # The real tokens go to blocks 1 and 2. Block 3 stays free.
        slots = torch.cat(
            [torch.arange(block_size, block_size + real), torch.full((pad,), -1)]
        )
        positions = torch.cat([torch.arange(real), torch.zeros(pad, dtype=torch.long)])
        metadata = {
            "layers.0.self_attn": {
                "max_query_len": real + pad,
                "decode_token_threshold": 1,
                "slot_mapping": slots,
                "block_size": block_size,
                "block_table_tensor": torch.tensor([[1, 2, 0, 0]]),
            }
        }
        rope = model.OlmoeRotaryEmbedding(cfg)
        hidden = torch.randn(real + pad, cfg.hidden_size)
        with torch.no_grad():
            out = attn.forward_prefill(
                hidden,
                positions,
                rope(positions, hidden.device, hidden.dtype),
                metadata,
            )

        assert out.shape == hidden.shape
        assert bool(torch.isfinite(out).all())
        assert not attn.k_cache[3].any(), "a padding token wrote into the last block"
        assert not attn.v_cache[3].any(), "a padding token wrote into the last block"
        k_blocks = attn.k_cache[1:3].transpose(0, 1).reshape(2, -1, cfg.head_dim)
        assert bool(k_blocks[:, :real].abs().sum(-1).gt(0).all())


# =============================================================================
# 6. Router
# =============================================================================


class TestRouter:
    def test_torch_router_matches_hf_router(self):
        """softmax over all experts, top-k, no renormalization, zeros elsewhere."""
        from transformers.models.olmoe.modeling_olmoe import OlmoeTopKRouter

        router = _local_src.load("router")
        hf_cfg = _hf_config(hidden_size=256, num_experts=16, num_experts_per_tok=4)
        hf_router = OlmoeTopKRouter(hf_cfg)
        with torch.no_grad():
            # Small logits, so that the top-4 probabilities sum well below 1.
            hf_router.weight.copy_(0.05 * torch.randn(16, 256))
        x = torch.randn(32, 256)

        assert not router.can_use_router_kernel(x, hf_router.weight.T, 4)
        got = router.softmax_topk_router(x, hf_router.weight.T, top_k=4)

        _, top_values, top_index = hf_router(x)
        expected = torch.zeros(32, 16).scatter(1, top_index, top_values)
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, expected)
        assert bool(((got != 0).sum(dim=-1) == 4).all())
        # No renormalization: the top-k probabilities sum to less than 1.
        assert bool((got.sum(dim=-1) < 0.99).all())

    def test_router_rejects_bad_shapes(self):
        router = _local_src.load("router")
        with pytest.raises(ValueError, match="Hidden size mismatch"):
            router.softmax_topk_router(torch.randn(4, 8), torch.randn(16, 4), 2)
        with pytest.raises(ValueError, match="top_k"):
            router.softmax_topk_router(torch.randn(4, 8), torch.randn(8, 4), 5)
