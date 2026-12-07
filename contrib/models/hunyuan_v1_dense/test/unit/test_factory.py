# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Unit tests for the HunYuan Dense V1 factory, config, and model helpers.

These tests use no checkpoint weights and no Neuron device. They check:
  - The registration contract: ``src/`` exports the factory, the factory
    satisfies vLLM's model protocol, and the plugin entry point in
    ``pyproject.toml`` registers it.
  - The ``hunyuan_v1_dense`` tokenizer mode: the plugin registers it, and it
    adds the BOS token that the checkpoint's tokenizer leaves out.
  - The factory routes to the BF16 implementation.
  - The factory rejects configurations that the implementation does not
    support, including a chunked prefill without segmented prefill.
  - The config parses the pre-v5 ``rope_scaling`` and the v5 ``rope_parameters``.
  - The NTK-alpha RoPE matches the HF rotary embedding.
  - The vocab pad math and the pad-logit mask.
  - The paged KV write sends padding slots (-1) to the null block.
  - ``src/`` uses the KV-cache and RoPE helpers that vLLM Neuron ships.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/hunyuan_v1_dense/test/unit/test_factory.py -v
"""

import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from _local_src import src_module, src_package
from hunyuan_test_utils import ARCHITECTURE, write_tiny_tokenizer

pytestmark = [pytest.mark.fast]

_FOLDER = Path(__file__).resolve().parents[2]

# Public config.json of tencent/Hunyuan-7B-Instruct (the fields that src/ reads).
HUNYUAN_7B_CONFIG = {
    "architectures": ["HunYuanDenseV1ForCausalLM"],
    "model_type": "hunyuan_v1_dense",
    "attention_bias": False,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "max_position_embeddings": 32768,
    "mlp_bias": False,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "alpha": 1000.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "type": "dynamic",
    },
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_cla": False,
    "use_qk_norm": True,
    "vocab_size": 128167,
}


def _hf_kwargs() -> dict:
    """Return the kwargs for the transformers config class."""
    return {
        k: v
        for k, v in HUNYUAN_7B_CONFIG.items()
        if k not in ("torch_dtype", "model_type")
    }


def _hf_config(**overrides) -> SimpleNamespace:
    values = dict(HUNYUAN_7B_CONFIG)
    values["torch_dtype"] = torch.bfloat16
    values.update(overrides)
    return SimpleNamespace(**values)


def _factory():
    return src_module("factory").HunYuanDenseV1ForCausalLM


class TestHunYuanRegistration:
    """The checkpoint's architecture string must reach this folder's factory.

    A contrib model is deliberately absent from the plugin's
    ``vllm_neuron.model.registry.get_models()``. It reaches vLLM through the
    ``vllm.general_plugins`` entry point of ``pyproject.toml`` (option 3 of
    ``contrib/README.md``) or through a ``ModelRegistry.register_model`` call in
    the user's own script (option 1). These tests check both paths.
    """

    def test_src_exports_factory(self):
        assert getattr(src_package(), ARCHITECTURE) is _factory()
        assert HUNYUAN_7B_CONFIG["architectures"] == [ARCHITECTURE]

    def test_factory_satisfies_vllm_model_protocol(self):
        """vLLM's front end rejects a class that fails these checks."""
        from vllm.model_executor.models.interfaces_base import (
            is_pooling_model,
            is_text_generation_model,
            is_vllm_model,
        )

        assert is_vllm_model(_factory())
        assert is_text_generation_model(_factory())
        assert not is_pooling_model(_factory())

    def test_registered_factory_is_text_generation_model(self, monkeypatch):
        from vllm import ModelRegistry

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        ModelRegistry.register_model(ARCHITECTURE, _factory())
        info = ModelRegistry.models[ARCHITECTURE].inspect_model_cls()
        assert info.is_text_generation_model
        assert not info.is_pooling_model
        assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is _factory()

    def test_plugin_entry_point_registers_factory(self, monkeypatch):
        """``pyproject.toml`` and ``src/plugin.py`` must name the same package."""
        from vllm import ModelRegistry

        with open(_FOLDER / "pyproject.toml", "rb") as f:
            project = tomllib.load(f)
        package_dir = project["tool"]["setuptools"]["package-dir"]
        assert list(package_dir.values()) == ["src"]
        (package,) = package_dir
        entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
        assert entry_points == {package: f"{package}.plugin:register"}

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        _isolate_tokenizer_registries(monkeypatch)
        plugin = src_module("plugin")
        plugin.register()
        plugin.register()  # idempotent
        registered = ModelRegistry.models[ARCHITECTURE]
        assert registered.module_name == f"{package}.factory"
        assert registered.class_name == ARCHITECTURE
        assert hasattr(src_module("factory"), registered.class_name)

    def test_factory_forward_delegates(self):
        """The factory's forward passes the call through to the implementation."""
        factory = _factory().__new__(_factory())
        torch.nn.Module.__init__(factory)
        impl = MagicMock(return_value="out")
        factory._model = impl
        ids = torch.tensor([1, 2])
        pos = torch.tensor([0, 1])
        assert factory(ids, pos, attn_metadata="meta") == "out"
        impl.assert_called_once_with(input_ids=ids, positions=pos, attn_metadata="meta")


def _isolate_tokenizer_registries(monkeypatch):
    """Give the test private copies of vLLM's tokenizer and renderer registries."""
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    monkeypatch.setattr(
        TokenizerRegistry, "tokenizers", dict(TokenizerRegistry.tokenizers)
    )
    monkeypatch.setattr(
        RENDERER_REGISTRY, "renderers", dict(RENDERER_REGISTRY.renderers)
    )


class TestHunYuanTokenizerMode:
    """The ``hunyuan_v1_dense`` tokenizer mode adds the BOS token.

    The checkpoint's tokenizer adds no special token, so a plain-text prompt
    reaches the model without ``<|startoftext|>``. The mode loads the same
    tokenizer with ``add_bos_token=True``.
    """

    def test_plugin_registers_tokenizer_mode(self, monkeypatch):
        from vllm import ModelRegistry
        from vllm.renderers.hf import HfRenderer
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry

        tokenizer = src_module("tokenizer")
        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        _isolate_tokenizer_registries(monkeypatch)
        src_module("plugin").register()
        src_module("plugin").register()  # idempotent

        mode = tokenizer.TOKENIZER_MODE
        assert mode == "hunyuan_v1_dense"
        assert (
            TokenizerRegistry.load_tokenizer_cls(mode)
            is tokenizer.HunYuanDenseV1Tokenizer
        )
        assert RENDERER_REGISTRY.load_renderer_cls(mode) is HfRenderer

    def test_mode_adds_bos_token(self, tmp_path, monkeypatch):
        """Only special-token encoding gets the BOS, as for completions vs chat."""
        from vllm.tokenizers.hf import CachedHfTokenizer
        from vllm.tokenizers.registry import get_tokenizer

        tokenizer = src_module("tokenizer")
        _isolate_tokenizer_registries(monkeypatch)
        tokenizer.register_tokenizer_mode()
        bos = write_tiny_tokenizer(tmp_path, vocab_size=16)

        plain = CachedHfTokenizer.from_pretrained(str(tmp_path))
        assert plain("w5 w6")["input_ids"] == [5, 6]

        with_bos = get_tokenizer(str(tmp_path), tokenizer_mode=tokenizer.TOKENIZER_MODE)
        assert with_bos("w5 w6")["input_ids"] == [bos, 5, 6]
        assert with_bos.encode("w5 w6", add_special_tokens=True) == [bos, 5, 6]
        assert with_bos("w5 w6", add_special_tokens=False)["input_ids"] == [5, 6]
        assert with_bos.decode([bos, 5, 6], skip_special_tokens=True) == "w5 w6"


class TestHunYuanFactory:
    """Check the factory selection and the config validation."""

    @pytest.mark.parametrize("has_neuron_config", [True, False])
    def test_selects_bf16_implementation(self, has_neuron_config):
        neuron_config = MagicMock() if has_neuron_config else None
        hf_config = _hf_config()

        with patch.object(
            src_module("model").HunYuanDenseV1ForCausalLM, "from_configs"
        ) as mock_impl:
            mock_impl.return_value = MagicMock()
            out = _factory().from_configs(hf_config, neuron_config)
            mock_impl.assert_called_once_with(hf_config, neuron_config)
            assert out is mock_impl.return_value

    def test_accepts_reference_config(self):
        _factory()._validate_config(_hf_config(), None)

    def test_accepts_v5_rope_parameters(self):
        cfg = _hf_config(
            rope_scaling=None,
            rope_parameters={
                "rope_type": "dynamic",
                "alpha": 1000.0,
                "rope_theta": 10000.0,
            },
        )
        _factory()._validate_config(cfg, None)

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"torch_dtype": torch.float16}, "bfloat16"),
            ({"use_cla": True}, "use_cla"),
            ({"use_qk_norm": False}, "use_qk_norm"),
            ({"attention_bias": True}, "attention_bias"),
            ({"mlp_bias": True}, "mlp_bias"),
            ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, "yarn"),
            ({"rope_scaling": {"type": "dynamic"}}, "alpha"),
        ],
    )
    def test_rejects_unsupported_config(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            _factory()._validate_config(_hf_config(**overrides), None)

    @pytest.mark.parametrize(
        "segments, max_num_batched_tokens, max_model_len",
        [
            (None, 2048, 2048),  # one prefill step, the integration test shape
            (None, 4096, 2048),
            ([512], 512, 1024),  # chunked prefill through segmented attention
        ],
    )
    def test_accepts_prefill_config(
        self, segments, max_num_batched_tokens, max_model_len
    ):
        neuron_config = SimpleNamespace(kv_segment_size_buckets=segments)
        _factory()._validate_prefill_config(
            neuron_config, max_num_batched_tokens, max_model_len
        )

    @pytest.mark.parametrize(
        "neuron_config", [None, SimpleNamespace(kv_segment_size_buckets=None)]
    )
    def test_rejects_chunked_prefill_without_segments(self, neuron_config):
        """A later prefill step without segments would not read the earlier ones."""
        with pytest.raises(ValueError, match="segmented prefill"):
            _factory()._validate_prefill_config(neuron_config, 512, 2048)

    def test_engine_check_reads_the_engine_config(self):
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        )
        with pytest.raises(ValueError, match="segmented prefill"):
            _factory()._validate_engine_config(None, vllm_config)
        # No engine config (a model built outside an engine): nothing to check.
        _factory()._validate_engine_config(None, None)
        _factory()._validate_engine_config(None, SimpleNamespace(model_config=None))


class TestHunYuanConfig:
    """Check the parse of the HF config into the Neuron dataclass."""

    def test_parse_rope_scaling_form(self):
        HunYuanDenseV1Config = src_module("config").HunYuanDenseV1Config

        cfg = HunYuanDenseV1Config.from_configs(dict(HUNYUAN_7B_CONFIG))
        assert cfg.vocab_size == 128167
        assert cfg.head_dim == 128
        assert cfg.num_key_value_heads == 8
        assert cfg.rope_alpha == 1000.0
        assert cfg.tie_word_embeddings is True
        assert cfg.torch_dtype is torch.bfloat16
        assert cfg.rope_base == pytest.approx(10000.0 * 1000.0 ** (128 / 126))

    def test_parse_rope_parameters_form(self):
        HunYuanDenseV1Config = src_module("config").HunYuanDenseV1Config

        d = dict(HUNYUAN_7B_CONFIG)
        d.pop("rope_scaling")
        d.pop("rope_theta")
        d["rope_parameters"] = {
            "rope_type": "dynamic",
            "alpha": 1000.0,
            "rope_theta": 10000.0,
        }
        cfg = HunYuanDenseV1Config.from_configs(d)
        assert cfg.rope_theta == 10000.0
        assert cfg.rope_alpha == 1000.0

    def test_parse_hf_pretrained_config(self):
        """Parse the real transformers config class, without weights."""
        from transformers import HunYuanDenseV1Config as HFConfig

        HunYuanDenseV1Config = src_module("config").HunYuanDenseV1Config

        hf = HFConfig(**_hf_kwargs())
        cfg = HunYuanDenseV1Config.from_configs(hf)
        assert cfg.rope_alpha == 1000.0
        assert cfg.rope_theta == 10000.0
        assert cfg.tie_word_embeddings is True
        assert cfg.head_dim == 128

    def test_default_rope_has_no_alpha(self):
        HunYuanDenseV1Config = src_module("config").HunYuanDenseV1Config

        d = dict(HUNYUAN_7B_CONFIG)
        d["rope_scaling"] = None
        cfg = HunYuanDenseV1Config.from_configs(d)
        assert cfg.rope_alpha is None
        assert cfg.rope_base == 10000.0


class TestHunYuanRotary:
    """The NTK-alpha RoPE must match the HF rotary embedding."""

    @pytest.mark.parametrize("seq_len", [16, 2048, 32768])
    def test_matches_hf_rotary(self, seq_len):
        from transformers import HunYuanDenseV1Config as HFConfig
        from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import (
            HunYuanDenseV1RotaryEmbedding,
        )

        HunYuanDenseV1Config = src_module("config").HunYuanDenseV1Config
        HunYuanRotaryEmbedding = src_module("model").HunYuanRotaryEmbedding

        hf_cfg = HFConfig(**_hf_kwargs())
        hf_rope = HunYuanDenseV1RotaryEmbedding(hf_cfg)
        ours = HunYuanRotaryEmbedding(HunYuanDenseV1Config.from_configs(hf_cfg))

        torch.testing.assert_close(
            ours._compute_inv_freq(torch.device("cpu")), hf_rope.inv_freq
        )

        positions = torch.arange(seq_len, dtype=torch.int64)
        x = torch.zeros(1, seq_len, 8, dtype=torch.float32)
        hf_cos, hf_sin = hf_rope(x, positions.unsqueeze(0))
        cos, sin = ours(positions, device=torch.device("cpu"), dtype=torch.float32)
        torch.testing.assert_close(cos, hf_cos[0])
        torch.testing.assert_close(sin, hf_sin[0])


class TestHunYuanVocabPadding:
    """The vocab (128167) does not divide by TP. Check the pad and the mask."""

    @pytest.mark.parametrize(
        "vocab, ws, expected",
        [(128167, 1, 128167), (128167, 8, 128168), (128167, 16, 128176), (256, 8, 256)],
    )
    def test_padded_vocab_size(self, vocab, ws, expected):
        assert src_module("model").padded_vocab_size(vocab, ws) == expected

    @pytest.mark.parametrize("ws", [2, 8])
    def test_mask_pad_logits_sharded(self, ws):
        model = src_module("model")

        torch.manual_seed(42)
        vocab = 1001
        padded = model.padded_vocab_size(vocab, ws)
        per_rank = padded // ws
        full = []
        for r in range(ws):
            self_ns = SimpleNamespace(
                vocab_size=vocab,
                padded_vocab_size=padded,
                vocab_size_per_rank=per_rank,
                world_size=ws,
                rank=0,  # The rank tensor must win over this attribute.
            )
            logits = torch.randn(3, per_rank)
            out = model.HunYuanDenseV1ForCausalLM._mask_pad_logits(
                self_ns, logits, torch.tensor([r], dtype=torch.int32)
            )
            full.append(out)
        full = torch.cat(full, dim=-1)
        assert full.shape[-1] == padded
        assert torch.isfinite(full[:, :vocab]).all()
        assert torch.isneginf(full[:, vocab:]).all()

    def test_mask_pad_logits_gathered(self):
        model = src_module("model")

        self_ns = SimpleNamespace(
            vocab_size=1001,
            padded_vocab_size=1008,
            vocab_size_per_rank=126,
            world_size=8,
            rank=3,
        )
        out = model.HunYuanDenseV1ForCausalLM._mask_pad_logits(
            self_ns, torch.zeros(2, 1008), None
        )
        assert (out[:, :1001] == 0).all()
        assert torch.isneginf(out[:, 1001:]).all()

    def test_mask_is_noop_without_padding(self):
        model = src_module("model")

        self_ns = SimpleNamespace(
            vocab_size=1000, padded_vocab_size=1000, vocab_size_per_rank=125
        )
        logits = torch.zeros(2, 125)
        assert (
            model.HunYuanDenseV1ForCausalLM._mask_pad_logits(self_ns, logits, None)
            is logits
        )


class TestHunYuanPagedKVWrite:
    """``write_paged_kv`` is the KV write of the prefill path and of TP >= 8 decode."""

    def test_writes_each_head_to_its_slot(self):
        model = src_module("model")

        # 3 blocks of 4 slots, 2 KV heads, head_dim 2.
        k_cache = torch.zeros(3, 2, 4, 2)
        v_cache = torch.zeros(3, 2, 4, 2)
        slots = torch.tensor([5, 10])  # block 1 slot 1, block 2 slot 2
        rows = torch.arange(8, dtype=torch.float32).view(4, 2)  # head-major
        model.write_paged_kv(k_cache, v_cache, rows, rows + 100, slots, 4, 2)
        for head in range(2):
            for t, (blk, pos) in enumerate(((1, 1), (2, 2))):
                row = rows[head * 2 + t]
                torch.testing.assert_close(k_cache[blk, head, pos], row)
                torch.testing.assert_close(v_cache[blk, head, pos], row + 100)
        assert int((k_cache != 0).sum()) == 4 * 2 - 1  # row 0 of head 0 is [0, 1]

    def test_padding_slots_go_to_the_null_block(self):
        """A -1 slot (PAD_SLOT_ID) writes the null block, not the last block."""
        model = src_module("model")

        k_cache = torch.zeros(3, 1, 4, 2)
        v_cache = torch.zeros(3, 1, 4, 2)
        slots = torch.tensor([9, -1, -1])  # one real token, two pad tokens
        rows = torch.tensor([[1.0, 2.0], [7.0, 7.0], [8.0, 8.0]])
        model.write_paged_kv(k_cache, v_cache, rows, rows, slots, 4, 1)
        torch.testing.assert_close(k_cache[2, 0, 1], rows[0])
        # The pad rows land in block 0, the null block. Blocks 1 and 2 hold only
        # the real token.
        assert int((k_cache[1:] != 0).sum()) == 2
        assert (k_cache[2, 0, 2:] == 0).all() and (k_cache[2, 0, 0] == 0).all()
        assert (k_cache[0, 0, 0] != 0).all()

    def test_uses_the_shipped_helpers(self):
        """``src/`` imports the helpers of vLLM Neuron, it does not copy them."""
        from vllm_neuron.model import config_utils, kv_cache

        model = src_module("model")
        config = src_module("config")
        assert model.paged_slot_indices is kv_cache.paged_slot_indices
        assert model.build_per_head_block_table is kv_cache.build_per_head_block_table
        assert model.scatter_new_kv is kv_cache.scatter_new_kv
        assert config.hoist_rope_parameters is config_utils.hoist_rope_parameters


class TestHunYuanCheckpointMappings:
    """Check the parameter to checkpoint key mapping without weights."""

    def test_mappings(self):
        model = src_module("model")

        self_ns = SimpleNamespace(
            config=SimpleNamespace(tie_word_embeddings=True),
            model=SimpleNamespace(layers=[None] * 32),
        )
        m = model.HunYuanDenseV1ForCausalLM.checkpoint_mappings(self_ns)
        assert m["lm_head.weight"] == "model.embed_tokens.weight"
        assert (
            m["model.layers.31.self_attn.q_norm.weight"]
            == "model.layers.31.self_attn.query_layernorm.weight"
        )
        assert (
            m["model.layers.0.self_attn.k_norm.weight"]
            == "model.layers.0.self_attn.key_layernorm.weight"
        )
        assert m["model.layers.0.self_attn.qkv_proj_weight"] == [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ]
        # 3 global entries + 9 entries for each layer.
        assert len(m) == 3 + 9 * 32
