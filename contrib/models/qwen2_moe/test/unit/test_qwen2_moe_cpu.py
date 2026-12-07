# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2-MoE registration, config, construction, loader and component tests (CPU mode).

These tests need no Neuron device and no Qwen2-MoE weights. They check:

1. Registration. ``pyproject.toml`` declares the ``vllm.general_plugins``
   entry point, ``src/plugin.py`` registers the lazy ``"module:Class"`` form,
   the architecture resolves to the factory in ``src/factory.py``, and vLLM's
   front end accepts that factory as a text generation model.
2. Config. The published ``config.json`` maps to ``Qwen2MoeConfig``, and the
   factory rejects configurations that the implementation does not support.
3. Construction at the device geometry. The full 24-layer model is built on
   the meta device for TP 8 ranks. The test checks the parameter shapes, the
   KV spec, and that the weight mappings cover exactly the 4,659 tensors of
   the published checkpoint.
4. Weight loaders. The expert and QKV-bias loaders give back the checkpoint
   tensors when the shards of all TP ranks are put together.
5. KV write. A padding slot (-1) in a prefill goes to the null block, not to
   the last KV block.
6. Router. The PyTorch path of ``src/router.py`` matches the HF Qwen2-MoE
   router and the HF shared expert gate.
7. MoE block. The prefill and decode paths of the sparse MoE block match the
   HF ``Qwen2MoeSparseMoeBlock`` at TP 1.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/qwen2_moe/test/unit/ -v
"""

import contextlib
import copy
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
    name = "contrib_qwen2_moe_local_src"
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
ARCHITECTURE = "Qwen2MoeForCausalLM"
DEVICE_TP = 8

# Published config.json of Qwen/Qwen1.5-MoE-A2.7B at revision
# 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9.
QWEN15_MOE_CONFIG = {
    "architectures": ["Qwen2MoeForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 5632,
    "max_position_embeddings": 8192,
    "max_window_layers": 21,
    "model_type": "qwen2_moe",
    "num_attention_heads": 16,
    "num_hidden_layers": 24,
    "num_key_value_heads": 16,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "sliding_window": 32768,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.39.0.dev0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
    "decoder_sparse_step": 1,
    "moe_intermediate_size": 1408,
    "shared_expert_intermediate_size": 5632,
    "num_experts_per_tok": 4,
    "num_experts": 60,
    "norm_topk_prob": False,
    "output_router_logits": False,
    "router_aux_loss_coef": 0.001,
}

# Number of tensors in model.safetensors.index.json of the published
# checkpoint: 3 global tensors and 194 tensors in each of the 24 layers.
QWEN15_MOE_NUM_CHECKPOINT_KEYS = 4659


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _hf_config(**overrides):
    """Return the published config as a transformers ``Qwen2MoeConfig``."""
    from transformers import Qwen2MoeConfig

    cfg = dict(QWEN15_MOE_CONFIG)
    cfg.update(overrides)
    return Qwen2MoeConfig(**cfg)


def _published_checkpoint_keys(num_layers: int, num_experts: int) -> set[str]:
    """Return the tensor names of the published Qwen1.5-MoE checkpoint."""
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys |= {
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.q_proj.bias",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.k_proj.bias",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.v_proj.bias",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate.weight",
            f"{p}.mlp.shared_expert_gate.weight",
            f"{p}.mlp.shared_expert.gate_proj.weight",
            f"{p}.mlp.shared_expert.up_proj.weight",
            f"{p}.mlp.shared_expert.down_proj.weight",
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


def _small_config(**overrides):
    """Return a small ``Qwen2MoeConfig`` (the contrib dataclass) for components."""
    Qwen2MoeConfig = _local_src.load("config").Qwen2MoeConfig

    values = dict(
        QWEN15_MOE_CONFIG,
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        vocab_size=512,
    )
    values.update(overrides)
    return Qwen2MoeConfig.from_configs(values)


# =============================================================================
# 1. Registration
# =============================================================================


class TestRegistration:
    def test_entry_point_is_declared(self):
        """pyproject.toml installs src/ as qwen2_moe_neuron with a general plugin."""
        with open(FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        plugins = project["project"]["entry-points"]["vllm.general_plugins"]
        assert plugins == {"qwen2_moe_neuron": "qwen2_moe_neuron.plugin:register"}
        setuptools_cfg = project["tool"]["setuptools"]
        assert setuptools_cfg["package-dir"] == {"qwen2_moe_neuron": "src"}
        assert setuptools_cfg["packages"] == ["qwen2_moe_neuron"]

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
            assert entry.module_name == "qwen2_moe_neuron.factory"
            assert entry.class_name == ARCHITECTURE
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_arch_resolves_to_factory_after_registration(self):
        """After the registration, vLLM resolves the architecture to the factory."""
        from vllm import ModelRegistry

        Factory = _local_src.load().Qwen2MoeForCausalLM
        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            resolved = ModelRegistry._try_load_model_cls(ARCHITECTURE)
            assert resolved is Factory, f"Resolved class is {resolved!r}"
            assert Factory.__module__ == f"{_SRC}.factory"
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous

    def test_vllm_front_end_sees_a_text_generation_model(self):
        """vLLM's front end accepts the registered factory for ``--runner generate``.

        vLLM inspects the registered class before it starts the engine. Without
        the ``vllm_config`` keyword, the ``input_ids`` / ``positions`` forward
        arguments and the ``embed_input_ids`` / ``compute_logits`` methods, it
        stops with "This model does not support `--runner generate`".
        """
        from vllm import ModelRegistry
        from vllm.model_executor.models.interfaces_base import (
            is_text_generation_model,
            is_vllm_model,
        )

        Factory = _local_src.load().Qwen2MoeForCausalLM
        assert is_vllm_model(Factory)
        assert is_text_generation_model(Factory)

        previous = ModelRegistry.models.get(ARCHITECTURE)
        try:
            ModelRegistry.register_model(ARCHITECTURE, Factory)
            info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
            assert info.is_text_generation_model
            assert not info.is_pooling_model
        finally:
            if previous is not None:
                ModelRegistry.models[ARCHITECTURE] = previous


# =============================================================================
# 2. Config and factory validation
# =============================================================================


class TestConfig:
    def test_published_config_maps_all_fields(self, tmp_path):
        """config.json (a dict, a file path or a transformers config) maps fully."""
        Qwen2MoeConfig = _local_src.load("config").Qwen2MoeConfig

        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(QWEN15_MOE_CONFIG))
        for source in (dict(QWEN15_MOE_CONFIG), str(config_file), _hf_config()):
            cfg = Qwen2MoeConfig.from_configs(source)
            assert cfg.vocab_size == 151936
            assert cfg.hidden_size == 2048
            assert cfg.num_hidden_layers == 24
            assert cfg.num_attention_heads == 16
            assert cfg.num_key_value_heads == 16
            assert cfg.head_dim == 128
            assert cfg.max_position_embeddings == 8192
            assert cfg.rms_norm_eps == 1e-6
            assert cfg.rope_theta == 1_000_000.0
            assert cfg.num_experts == 60
            assert cfg.num_experts_per_tok == 4
            assert cfg.moe_intermediate_size == 1408
            assert cfg.shared_expert_intermediate_size == 5632
            assert cfg.norm_topk_prob is False
            assert cfg.decoder_sparse_step == 1
            assert cfg.mlp_only_layers == []
            assert cfg.use_sliding_window is False
            assert cfg.tie_word_embeddings is False
            assert cfg.torch_dtype == torch.bfloat16

    def test_rope_theta_from_rope_parameters(self):
        """A transformers 5 config keeps rope_theta under rope_parameters."""
        Qwen2MoeConfig = _local_src.load("config").Qwen2MoeConfig

        hf = _hf_config(rope_theta=500000.0)
        assert "rope_theta" not in hf.to_dict()
        assert Qwen2MoeConfig.from_configs(hf).rope_theta == 500000.0

    def test_factory_accepts_published_config(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").Qwen2MoeForCausalLM

        Factory._validate_config(_hf_config(), DEVICE_TP)
        Factory._validate_config(dict(QWEN15_MOE_CONFIG), DEVICE_TP, NeuronConfig())
        Factory._validate_config(
            _hf_config(), DEVICE_TP, NeuronConfig(quantization="bf16")
        )
        # TP 4 gives 4 Q heads and 4 KV heads for each rank.
        Factory._validate_config(_hf_config(), 4)

    @pytest.mark.parametrize(
        "override, tp_size, match",
        [
            ({"torch_dtype": "float16"}, 8, "bfloat16 only"),
            ({"quantization_config": {"quant_method": "gptq"}}, 8, "quantized"),
            ({"decoder_sparse_step": 2}, 8, "MoE block in each layer"),
            ({"mlp_only_layers": [3]}, 8, "MoE block in each layer"),
            ({"use_sliding_window": True}, 8, "sliding window"),
            ({"qkv_bias": False}, 8, "qkv_bias"),
            ({"tie_word_embeddings": True}, 8, "tie_word_embeddings"),
            ({"hidden_act": "gelu"}, 8, "hidden_act"),
            ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, 8, "rope_type"),
            ({}, 3, "num_attention_heads"),
            ({}, 16, "even count"),
            ({"num_key_value_heads": 12}, 8, "num_key_value_heads"),
            ({"moe_intermediate_size": 1404}, 8, "moe_intermediate_size"),
            (
                {"shared_expert_intermediate_size": 5636},
                8,
                "shared_expert_intermediate_size",
            ),
            ({"vocab_size": 151937}, 8, "vocab_size"),
        ],
    )
    def test_factory_rejects_unsupported_config(self, override, tp_size, match):
        Factory = _local_src.load("factory").Qwen2MoeForCausalLM

        cfg = dict(QWEN15_MOE_CONFIG)
        cfg.update(override)
        with pytest.raises(ValueError, match=match):
            Factory._validate_config(cfg, tp_size)

    def test_factory_rejects_weight_quantization(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        Factory = _local_src.load("factory").Qwen2MoeForCausalLM
        with pytest.raises(ValueError, match="quantization"):
            Factory._validate_config(
                _hf_config(), DEVICE_TP, NeuronConfig(quantization="mxfp8")
            )

    def test_chunked_prefill_needs_segmented_prefill(self):
        """A prompt split over prefill steps needs segmented prefill."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        check = _local_src.load(
            "factory"
        ).Qwen2MoeForCausalLM._validate_prefill_chunking
        # One prefill step holds the whole context.
        check(NeuronConfig(), max_num_batched_tokens=8192, max_model_len=8192)
        # Segmented prefill reads the earlier tokens from the KV cache.
        check(
            NeuronConfig(kv_segment_size_buckets=[4096]),
            max_num_batched_tokens=4096,
            max_model_len=8192,
        )
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(NeuronConfig(), max_num_batched_tokens=4000, max_model_len=8192)
        with pytest.raises(ValueError, match="segmented prefill is off"):
            check(None, max_num_batched_tokens=4096, max_model_len=8192)


# =============================================================================
# 3. Construction at the device geometry (TP 8, meta device)
# =============================================================================


class TestTP8Construction:
    @pytest.mark.parametrize("rank", [0, DEVICE_TP - 1])
    def test_tp8_shapes_and_checkpoint_coverage(self, rank):
        Factory = _local_src.load("factory").Qwen2MoeForCausalLM
        Impl = _local_src.load("model").Qwen2MoeForCausalLM

        with _fake_tp(DEVICE_TP, rank), torch.device("meta"):
            model = Factory.from_configs(_hf_config(), None)
        assert type(model) is Impl
        assert type(model).__module__ == _SRC_MODEL

        H, V, Dh, E = 2048, 151936, 128, 60
        I_tp, Is_tp = 1408 // DEVICE_TP, 5632 // DEVICE_TP
        q_per_rank = 16 // DEVICE_TP * Dh
        kv_per_rank = 16 // DEVICE_TP * Dh
        qkv = q_per_rank + 2 * kv_per_rank

        attn = model.model.layers[0].self_attn
        assert attn.num_attention_heads_per_rank == 2
        assert attn.num_key_value_heads_per_rank == 2
        assert attn.num_kv_replicas == 1
        assert tuple(attn.qkv_proj_weight.shape) == (H, qkv)
        assert tuple(attn.qkv_proj_bias.shape) == (qkv,)
        assert tuple(attn.o_proj_weight.shape) == (q_per_rank, H)

        mlp = model.model.layers[0].mlp
        assert tuple(mlp.router_weight.shape) == (E, H)
        assert tuple(mlp.gate_up_proj_weight.shape) == (E, H, 2 * I_tp)
        assert tuple(mlp.down_proj_weight.shape) == (E, I_tp, H)
        assert tuple(mlp.shared_gate_proj_weight.shape) == (H, Is_tp)
        assert tuple(mlp.shared_up_proj_weight.shape) == (H, Is_tp)
        assert tuple(mlp.shared_down_proj_weight.shape) == (Is_tp, H)
        assert tuple(mlp.shared_expert_gate_weight.shape) == (1, H)
        assert mlp.norm_topk_prob is False
        for param in model.parameters():
            assert param.dtype == torch.bfloat16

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
        expected = _published_checkpoint_keys(24, E)
        assert len(expected) == QWEN15_MOE_NUM_CHECKPOINT_KEYS
        assert mapped_keys == expected

        kv_spec = model.get_kv_spec()
        assert len(kv_spec.layers) == 24
        assert kv_spec.layers[0].num_kv_heads == 2
        assert kv_spec.layers[0].head_size == Dh
        assert kv_spec.layers[0].sliding_window_size is None


# =============================================================================
# 4. Weight loaders
# =============================================================================


class TestLoaders:
    E, H, I = 4, 16, 64  # noqa: E741

    def test_expert_gate_up_shards_reconstruct_checkpoint(self):
        loaders = _local_src.load("weight_loaders")
        E, H, I = self.E, self.H, self.I  # noqa: E741
        shard = I // DEVICE_TP
        gate = [torch.randn(I, H) for _ in range(E)]
        up = [torch.randn(I, H) for _ in range(E)]
        loader = loaders.stacked_expert_gate_up_loader(E, shard)
        slices = [_TensorSlice(t) for t in gate + up]

        shards = [loader.load(slices, rank) for rank in range(DEVICE_TP)]
        for s in shards:
            assert tuple(s.shape) == (E, H, 2 * shard)
        for e in range(E):
            full_gate = torch.cat([s[e, :, :shard] for s in shards], dim=-1)
            full_up = torch.cat([s[e, :, shard:] for s in shards], dim=-1)
            torch.testing.assert_close(full_gate, gate[e].T, rtol=0, atol=0)
            torch.testing.assert_close(full_up, up[e].T, rtol=0, atol=0)

    def test_expert_down_shards_reconstruct_checkpoint(self):
        loaders = _local_src.load("weight_loaders")
        E, H, I = self.E, self.H, self.I  # noqa: E741
        shard = I // DEVICE_TP
        down = [torch.randn(H, I) for _ in range(E)]
        loader = loaders.stacked_expert_down_loader(E, shard)
        slices = [_TensorSlice(t) for t in down]

        shards = [loader.load(slices, rank) for rank in range(DEVICE_TP)]
        for s in shards:
            assert tuple(s.shape) == (E, shard, H)
        full = torch.cat(shards, dim=1)  # [E, I, H]
        for e in range(E):
            torch.testing.assert_close(full[e], down[e].T, rtol=0, atol=0)

    def test_expert_loaders_reject_wrong_slice_count(self):
        loaders = _local_src.load("weight_loaders")
        slices = [_TensorSlice(torch.randn(8, 4)) for _ in range(3)]
        with pytest.raises(ValueError, match="gate/up loader got 3 slices"):
            loaders.stacked_expert_gate_up_loader(4, 1).load(slices, 0)
        with pytest.raises(ValueError, match="down loader got 3 slices"):
            loaders.stacked_expert_down_loader(4, 1).load(slices, 0)

    @pytest.mark.parametrize("num_kv_heads", [16, 4])
    def test_qkv_bias_follows_the_fused_qkv_weight(self, num_kv_heads):
        """Each rank's fused bias holds the Q, K and V bias of its heads.

        The bias columns must be in the order of the fused QKV weight. With 4
        KV heads at TP 8, two ranks share one KV head.
        """
        from vllm_neuron.utils.weight_loader import fused_qkv_weight_loader

        loaders = _local_src.load("weight_loaders")
        num_heads, head_dim, hidden = 16, 4, 8
        heads_per_rank = num_heads // DEVICE_TP
        kv_heads_per_rank = max(num_kv_heads // DEVICE_TP, 1)
        num_kv_replicas = max(DEVICE_TP // num_kv_heads, 1)
        q_size = heads_per_rank * head_dim
        kv_size = kv_heads_per_rank * head_dim

        q_b = torch.randn(num_heads * head_dim)
        k_b = torch.randn(num_kv_heads * head_dim)
        v_b = torch.randn(num_kv_heads * head_dim)
        # A weight whose row r holds bias value r: the fused weight then shows
        # which bias entry belongs to each output column.
        q_w = q_b[:, None].expand(-1, hidden).clone()
        k_w = k_b[:, None].expand(-1, hidden).clone()
        v_w = v_b[:, None].expand(-1, hidden).clone()

        bias_loader = loaders.fused_qkv_bias_loader(
            q_size=q_size,
            kv_size=kv_size,
            num_shards=DEVICE_TP,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_kv_replicas=num_kv_replicas,
        )
        weight_loader = fused_qkv_weight_loader(
            q_size=q_size,
            kv_size=kv_size,
            shard_dim=1,
            num_shards=DEVICE_TP,
            is_storage_transposed=True,
            num_kv_replicas=num_kv_replicas,
        )
        for rank in range(DEVICE_TP):
            bias = bias_loader.load(
                [_TensorSlice(q_b), _TensorSlice(k_b), _TensorSlice(v_b)], rank
            )
            weight = weight_loader.load(
                [_TensorSlice(q_w), _TensorSlice(k_w), _TensorSlice(v_w)], rank
            )
            assert tuple(bias.shape) == (q_size + 2 * kv_size,)
            torch.testing.assert_close(weight[0], bias, rtol=0, atol=0)
            kv_rank = rank // num_kv_replicas
            torch.testing.assert_close(
                bias[:q_size], q_b[rank * q_size : (rank + 1) * q_size]
            )
            torch.testing.assert_close(
                bias[q_size : q_size + kv_size],
                k_b[kv_rank * kv_size : (kv_rank + 1) * kv_size],
            )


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
        cfg = _small_config()
        cfg.torch_dtype = torch.float32
        with _fake_tp(1, 0):
            attn = model.Qwen2MoeAttention(cfg, layer_idx=0)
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
        rope = model.Qwen2MoeRotaryEmbedding(cfg)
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
    @pytest.mark.parametrize("norm_topk_prob", [False, True])
    def test_torch_router_matches_hf_router(self, norm_topk_prob):
        """BF16 router logits, FP32 softmax over all experts, top-k, BF16 values."""
        from transformers.models.qwen2_moe.modeling_qwen2_moe import (
            Qwen2MoeTopKRouter,
        )

        router = _local_src.load("router")
        hf_cfg = _hf_config(
            hidden_size=256,
            num_experts=16,
            num_experts_per_tok=4,
            norm_topk_prob=norm_topk_prob,
        )
        hf_router = Qwen2MoeTopKRouter(hf_cfg)
        with torch.no_grad():
            hf_router.weight.copy_(0.05 * torch.randn(16, 256))
        hf_router.to(torch.bfloat16)
        x = torch.randn(32, 256).to(torch.bfloat16)
        w = hf_router.weight.T

        assert not router.can_use_router_kernel(
            x, w, 4, "softmax", norm_topk_prob, torch.bfloat16
        )
        got = router.act_topk_router(
            x,
            w,
            top_k=4,
            activation="softmax",
            computation_dtype=torch.bfloat16,
            normalize_topk=norm_topk_prob,
        )

        _, top_values, top_index = hf_router(x)
        expected = torch.zeros(32, 16, dtype=torch.bfloat16).scatter(
            1, top_index, top_values
        )
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert bool(((got != 0).sum(dim=-1) == 4).all())
        sums = got.float().sum(dim=-1)
        if norm_topk_prob:
            torch.testing.assert_close(sums, torch.ones(32), rtol=0, atol=2e-2)
        else:
            # No renormalization: the top-4 probabilities sum to less than 1.
            assert bool((sums < 0.95).all())

    def test_shared_gate_matches_hf_sigmoid_gate(self):
        """One expert, top-1, sigmoid, no renormalization: sigmoid(x @ w.T)."""
        router = _local_src.load("router")
        x = torch.randn(16, 256).to(torch.bfloat16)
        gate = torch.nn.Linear(256, 1, bias=False).to(torch.bfloat16)

        got = router.act_topk_router(
            x,
            gate.weight.T,
            top_k=1,
            activation="sigmoid",
            computation_dtype=torch.bfloat16,
            normalize_topk=False,
        )
        with torch.no_grad():
            expected = torch.sigmoid(gate(x))
        assert tuple(got.shape) == (16, 1)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_kernel_padding_rule(self):
        """Zero padding to 8 experts is exact only for an all-expert sigmoid."""
        router = _local_src.load("router")
        assert router._can_pad_router_experts("sigmoid", 1, 1, False)
        assert not router._can_pad_router_experts("softmax", 1, 1, False)
        assert not router._can_pad_router_experts("sigmoid", 1, 2, False)
        assert not router._can_pad_router_experts("sigmoid", 1, 1, True)

    def test_router_rejects_bad_inputs(self):
        router = _local_src.load("router")
        with pytest.raises(ValueError, match="Hidden size mismatch"):
            router.act_topk_router(torch.randn(4, 8), torch.randn(16, 4), 2)
        with pytest.raises(ValueError, match="top_k"):
            router.act_topk_router(torch.randn(4, 8), torch.randn(8, 4), 5)
        with pytest.raises(ValueError, match="activation"):
            router.act_topk_router(
                torch.randn(4, 8), torch.randn(8, 4), 2, activation="relu"
            )


# =============================================================================
# 7. Sparse MoE block against HF
# =============================================================================


class TestMoeBlock:
    """``post_attention_layernorm`` + MoE block against HF at TP 1 (PyTorch paths)."""

    def _build(self):
        from transformers.models.qwen2_moe.modeling_qwen2_moe import (
            Qwen2MoeRMSNorm as HFRMSNorm,
        )
        from transformers.models.qwen2_moe.modeling_qwen2_moe import (
            Qwen2MoeSparseMoeBlock as HFBlock,
        )

        model = _local_src.load("model")
        cfg = _small_config()
        hf_cfg = _hf_config(
            hidden_size=cfg.hidden_size,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            moe_intermediate_size=cfg.moe_intermediate_size,
            shared_expert_intermediate_size=cfg.shared_expert_intermediate_size,
        )
        hf_block = HFBlock(hf_cfg)
        hf_norm = HFRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        with torch.no_grad():
            for name, param in hf_block.named_parameters():
                param.copy_(0.05 * torch.randn_like(param))
                if name == "gate.weight":
                    # Clear gaps between the expert scores, so that BF16
                    # rounding does not change the expert choice.
                    param.mul_(20.0)
            hf_norm.weight.copy_(1.0 + 0.1 * torch.randn_like(hf_norm.weight))
        hf_block.to(torch.bfloat16)
        hf_norm.to(torch.bfloat16)

        with _fake_tp(1, 0):
            block = model.Qwen2MoeSparseMoeBlock(cfg)
            norm = model.Qwen2MoeRMSNorm(
                cfg.hidden_size, cfg.rms_norm_eps, cfg.torch_dtype
            )
        E, H, I = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size  # noqa: E741
        gate_up = hf_block.experts.gate_up_proj.detach()  # [E, 2I, H]
        down = hf_block.experts.down_proj.detach()  # [E, H, I]
        with torch.no_grad():
            block.router_weight.copy_(hf_block.gate.weight)
            block.gate_up_proj_weight.copy_(gate_up.transpose(1, 2))  # [E, H, 2I]
            block.down_proj_weight.copy_(down.transpose(1, 2))  # [E, I, H]
            block.shared_gate_proj_weight.copy_(
                hf_block.shared_expert.gate_proj.weight.T
            )
            block.shared_up_proj_weight.copy_(hf_block.shared_expert.up_proj.weight.T)
            block.shared_down_proj_weight.copy_(
                hf_block.shared_expert.down_proj.weight.T
            )
            block.shared_expert_gate_weight.copy_(hf_block.shared_expert_gate.weight)
            norm.weight.copy_(hf_norm.weight)
        assert tuple(block.gate_up_proj_weight.shape) == (E, H, 2 * I)
        return block, norm, hf_block, hf_norm

    @staticmethod
    def _assert_three_way(got, hf_block, hf_norm, x):
        """The error against HF FP32 is at most 2x the HF BF16 error.

        The HF BF16 error has a floor of 1% of the largest FP32 output, about
        one BF16 ULP at the output scale.
        """
        fp32_block = copy.deepcopy(hf_block).float()
        fp32_norm = copy.deepcopy(hf_norm).float()
        with torch.no_grad():
            ref_fp32 = fp32_block(fp32_norm(x.float())[None])[0]
            ref_bf16 = hf_block(hf_norm(x)[None])[0].float()
        base_err = (ref_bf16 - ref_fp32).abs().max().item()
        floor = 0.01 * ref_fp32.abs().max().item()
        tgt_err = (got.float() - ref_fp32).abs().max().item()
        assert tgt_err <= 2.0 * max(base_err, floor), (
            f"The error against HF FP32 is {tgt_err:.5f}. The HF BF16 error is "
            f"{base_err:.5f} (floor {floor:.5f})."
        )

    def test_prefill_matches_hf(self):
        block, norm, hf_block, hf_norm = self._build()
        x = torch.randn(64, block.hidden_size).to(torch.bfloat16)
        with torch.no_grad():
            got = block.forward_prefill(norm(x), torch.arange(64))
        assert tuple(got.shape) == tuple(x.shape)
        self._assert_three_way(got, hf_block, hf_norm, x)

    @pytest.mark.parametrize("num_tokens", [1, 8])
    def test_decode_matches_hf(self, num_tokens):
        """T=1 runs the selective decode path, T=8 the all-expert path."""
        block, norm, hf_block, hf_norm = self._build()
        x = torch.randn(num_tokens, block.hidden_size).to(torch.bfloat16)
        with torch.no_grad():
            got = block.forward_decode(x, norm)
        assert tuple(got.shape) == tuple(x.shape)
        self._assert_three_way(got, hf_block, hf_norm, x)
