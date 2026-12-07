# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""EleutherAI/gpt-neox-20b registration, config and loading checks.

These run on CPU and read no tensor data:

1. Registration contract: the checkpoint names the architecture, ``src/``
   exports the factory under that name, the factory satisfies vLLM's
   text-generation model protocol, and the ``vllm.general_plugins`` entry point
   of ``pyproject.toml`` and ``src/plugin.py`` registers the installed
   package's factory. vLLM 0.32 maps ``GPTNeoXForCausalLM`` to its
   Transformers backend, so a registration of the factory must replace it.
2. Config: ``GPTNeoXConfig`` gets the 20B geometry from the raw config.json
   (``rotary_pct`` / ``rotary_emb_base``) and from the transformers config
   (``rope_parameters``).
3. Factory: the GPT-NeoX variants that the implementation cannot run raise a
   ValueError at construction. So do a scheduler setup that can split a prompt
   across prefill steps without segmented prefill, an FP8 KV cache, and a TP
   size that does not divide the heads.
4. Prefill KV write: a padding slot (-1) goes to the null block and leaves the
   last block alone.
5. Key coverage: each model parameter maps to one checkpoint key, and each
   checkpoint key maps to one parameter or is a known HF buffer.
6. TP 8 shapes: each weight loader gives the parameter shape on the first and
   the last rank. The loaders run on meta tensors with the checkpoint shapes.
7. The README pins the revision of the tests, and the two prompts of the
   integration test have the token counts that the READMEs state.

The checks read config.json and the tokenizer files (about 4 MB, downloaded
without ``GPT_NEOX_20B_CHECKPOINT``) and the safetensors headers (local headers
with ``GPT_NEOX_20B_CHECKPOINT``, else the Hub's HTTP range API).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gpt_neox/test/unit/test_loading.py -v
"""

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import SRC_PACKAGE_NAME, src_module, src_package
from gpt_neox_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    TP,
    FakeSafeSlice,
    checkpoint_key_shapes,
    get_config_dir,
    mock_tp_group,
    read_raw_config,
    tiny_hf_config,
)

_FOLDER = Path(__file__).resolve().parents[2]

# The vocabulary-sharded embedding and the LM head read their TP size from
# torch.distributed, which a meta-device build does not start. The CPU
# full-model test (test_tiny_e2e.py) and the integration test cover them.
_DIST_SIZED_PARAMS = ("model.embed_tokens.weight", "lm_head.weight")


@pytest.fixture(scope="module")
def config_dir():
    return get_config_dir()


@pytest.fixture(scope="module")
def key_shapes():
    return checkpoint_key_shapes()


def _hf_config(config_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(config_dir)


def _build_meta_model(hf_config, world_size: int, rank: int):
    model_mod = src_module("model")
    config = src_module("config").GPTNeoXConfig.from_configs(hf_config, None)
    with (
        patch(
            f"{SRC_PACKAGE_NAME}.model.get_tp_group",
            return_value=mock_tp_group(world_size, rank),
        ),
        torch.device("meta"),
    ):
        return model_mod.GPTNeoXForCausalLM(config), config


# =============================================================================
# Registration, config and factory
# =============================================================================


def test_gpt_neox_vllm_model_protocol(config_dir):
    """The checkpoint's architecture resolves to the exported factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    raw = read_raw_config(config_dir)
    assert raw["architectures"] == [ARCHITECTURE]

    factory = getattr(src_package(), ARCHITECTURE)
    assert factory is src_module("factory").GPTNeoXForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    ModelRegistry.register_model(ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory


def test_gpt_neox_plugin_entry_point(monkeypatch):
    """The general-plugin entry point registers the installed factory."""
    from vllm import ModelRegistry

    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"gpt_neox_neuron": "gpt_neox_neuron.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {"gpt_neox_neuron": "src"}

    # register() must not leak into the other tests of this session.
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    src_module("plugin").register()
    registered = ModelRegistry.models[ARCHITECTURE]
    # The installed package is ``gpt_neox_neuron``, which maps to ``src/``.
    assert (registered.module_name, registered.class_name) == (
        "gpt_neox_neuron.factory",
        ARCHITECTURE,
    )


@pytest.mark.parametrize("source", ["raw", "transformers"])
def test_gpt_neox_20b_config(config_dir, source):
    """GPTNeoXConfig reads the 20B geometry from both config forms, in BF16."""
    GPTNeoXConfig = src_module("config").GPTNeoXConfig
    raw = read_raw_config(config_dir)
    hf_config = raw if source == "raw" else _hf_config(config_dir)

    cfg = GPTNeoXConfig.from_configs(hf_config, NeuronConfig())
    for name in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
        "layer_norm_eps",
        "hidden_act",
        "tie_word_embeddings",
    ):
        assert getattr(cfg, name) == raw[name], name
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.head_dim == 96
    assert cfg.kernel_head_dim == 128
    assert cfg.rotary_ndims == 24
    assert cfg.rope_theta == float(raw["rotary_emb_base"]) == 10000.0
    assert cfg.partial_rotary_factor == raw["rotary_pct"] == 0.25
    assert cfg.num_key_value_heads == 64
    assert cfg.use_parallel_residual is True
    assert cfg.neuron_config is not None


def test_gpt_neox_20b_factory_builds_native_model(config_dir):
    """The factory validates the 20B config and builds the model of ``src/``."""
    factory = src_module("factory").GPTNeoXForCausalLM
    with (
        patch(
            f"{SRC_PACKAGE_NAME}.model.get_tp_group",
            return_value=mock_tp_group(TP, 0),
        ),
        torch.device("meta"),
    ):
        model = factory.from_configs(_hf_config(config_dir), None)
    assert type(model).__module__ == f"{SRC_PACKAGE_NAME}.model"
    assert type(model).__qualname__ == "GPTNeoXForCausalLM"


@pytest.mark.parametrize(
    "override",
    [
        {"use_parallel_residual": False},
        {"hidden_act": "relu"},
        {"attention_bias": False},
        {"torch_dtype": "float32"},
        {"hidden_size": 6150, "num_attention_heads": 50},
        {"hidden_size": 6150, "num_attention_heads": 64},
        {"tie_word_embeddings": True},
        {
            "rope_parameters": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
            }
        },
    ],
    ids=[
        "serial_residual",
        "relu",
        "no_attention_bias",
        "fp32_checkpoint",
        "odd_head_dim",
        "heads_do_not_divide",
        "tied_embeddings",
        "linear_rope",
    ],
)
def test_gpt_neox_factory_rejects_unsupported_variant(config_dir, override):
    """The factory raises a ValueError for a GPT-NeoX variant that it cannot run.

    The variants are attribute objects, not ``transformers`` configs, because
    the transformers config already refuses some of them (heads that do not
    divide the hidden size) at construction.
    """
    factory = src_module("factory").GPTNeoXForCausalLM
    raw = dict(read_raw_config(config_dir))
    factory._validate_config(SimpleNamespace(**raw), None)
    raw.update(override)
    with pytest.raises(ValueError):
        factory._validate_config(SimpleNamespace(**raw), None)


def test_prefill_must_fit_one_step():
    """A prompt may span prefill steps only when segmented prefill is on."""
    check = src_module("factory").check_prefill_fits_one_step

    check(2048, 2048, segmented_prefill=False)
    check(4096, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(1000, 2048, segmented_prefill=False)


def _engine_config(
    max_num_batched_tokens: int,
    max_model_len: int,
    neuron_config: dict,
    cache_dtype: str = "auto",
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        additional_config={"neuron_config": neuron_config},
    )


def test_engine_config_checks(monkeypatch):
    """The factory checks vLLM's current engine config: prefill and KV dtype."""
    import vllm.config

    check = src_module("factory")._check_engine_config

    # Outside an engine there is no config, and nothing to check.
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    check()

    cases = (
        # (engine config, expected error message or None)
        (_engine_config(2048, 2048, {}), None),
        # 1024 is a segment size, so segmented prefill turns on.
        (_engine_config(1024, 2048, {}), None),
        # 1000 is not a segment size, so segmented prefill stays off.
        (_engine_config(1000, 2048, {}), "segmented prefill"),
        (_engine_config(1000, 2048, {"kv_segment_size_buckets": [512]}), None),
        (_engine_config(2048, 2048, {}, cache_dtype="fp8"), "kv_cache_dtype"),
        (_engine_config(2048, 2048, {}, cache_dtype="fp8_e4m3"), "kv_cache_dtype"),
    )
    for config, error in cases:
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda c=config: c
        )
        if error is None:
            check()
        else:
            with pytest.raises(ValueError, match=error):
                check()


def test_gpt_neox_20b_tp_validation(config_dir):
    """TP sizes that divide the 64 heads build; TP 3 and TP 128 are rejected."""
    hf_config = _hf_config(config_dir)
    for world_size in (1, 2, 4, 8):
        _build_meta_model(hf_config, world_size, 0)
    # TP 3 does not divide the heads. TP 128 is more ranks than heads.
    for world_size in (3, 128):
        with pytest.raises(ValueError, match="TP size"):
            _build_meta_model(hf_config, world_size, 0)


# =============================================================================
# Prefill KV write with a padding slot
# =============================================================================


def test_prefill_kv_write_pad_slot():
    """A padding slot (-1) writes to the null block, not to the last block.

    ``-1 // block_size`` is -1, and torch indexing wraps -1 to the last block.
    The write must go through ``paged_slot_indices``, which sends a padding
    slot to block 0, the null block that no sequence owns.
    """
    config = src_module("config").GPTNeoXConfig.from_configs(tiny_hf_config(), None)
    with patch(
        f"{SRC_PACKAGE_NAME}.model.get_tp_group", return_value=mock_tp_group(1, 0)
    ):
        attn = src_module("model").GPTNeoXAttention(config, layer_idx=0)

    num_blocks, block_size = 4, 4
    nkh, head_dim = attn.num_key_value_heads_per_rank, attn.head_dim
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)

    torch.manual_seed(42)
    k = torch.randn(nkh, 4, head_dim)
    v = torch.randn(nkh, 4, head_dim)
    # Tokens 0 and 1 go to block 1, token 2 is padding, and token 3 goes to
    # the last slot of the last block, where a wrapped -1 would also land.
    slot_mapping = torch.tensor([4, 5, -1, 15])
    attn.write_kv_cache(k, v, slot_mapping, block_size)

    for cache, ref in ((attn.k_cache, k), (attn.v_cache, v)):
        assert torch.equal(cache[1, :, 0], ref[:, 0])
        assert torch.equal(cache[1, :, 1], ref[:, 1])
        assert torch.equal(cache[3, :, 3], ref[:, 3])
        # The padding token went to the null block.
        assert torch.equal(cache[0, :, 0], ref[:, 2])
        # Nothing else changed.
        assert not cache[2].any()
        assert not cache[3, :, :3].any()
        assert not cache[1, :, 2:].any()


# =============================================================================
# Checkpoint keys and TP 8 shapes
# =============================================================================


def test_gpt_neox_20b_checkpoint_key_coverage(config_dir, key_shapes):
    """Each parameter has a checkpoint key, and no checkpoint key is unused."""
    model_mod = src_module("model")
    model, config = _build_meta_model(_hf_config(config_dir), TP, 0)
    mappings = model_mod.checkpoint_key_mappings(config.num_hidden_layers)

    param_names = {name for name, _ in model.named_parameters()}
    assert param_names == set(mappings), (
        f"Parameters without a mapping: {sorted(param_names - set(mappings))[:10]}; "
        f"mappings without a parameter: {sorted(set(mappings) - param_names)[:10]}"
    )

    mapped_keys = set(mappings.values())
    missing = sorted(k for k in mapped_keys if k not in key_shapes)
    assert not missing, f"Mapped keys absent from the checkpoint: {missing[:10]}"

    unused = sorted(
        k
        for k in key_shapes
        if k not in mapped_keys
        and not k.endswith(model_mod.IGNORED_CHECKPOINT_KEY_SUFFIXES)
    )
    assert not unused, f"Checkpoint keys that no parameter reads: {unused[:10]}"

    # The model has 4 top-level parameters (embedding, final norm weight and
    # bias, LM head). Each of the 44 layers has 12 parameters: 2 LayerNorms with
    # a weight and a bias, QKV and dense with a weight and a bias, and 2 MLP
    # projections with a weight and a bias.
    assert config.num_hidden_layers == 44
    assert len(mappings) == 4 + 12 * 44
    # The checkpoint stores float16 weights. The ignored HF buffers (the causal
    # mask) are uint8.
    assert {key_shapes[k][1] for k in mapped_keys} == {"F16"}


@pytest.mark.parametrize("rank", [0, TP - 1])
def test_gpt_neox_20b_tp8_loader_shapes(config_dir, key_shapes, rank):
    """Each loader gives the parameter shape at TP 8 on the first and last rank."""
    model_mod = src_module("model")
    model, config = _build_meta_model(_hf_config(config_dir), TP, rank)
    mappings = model_mod.checkpoint_key_mappings(config.num_hidden_layers)

    checked = 0
    for name, param in model.named_parameters():
        if name in _DIST_SIZED_PARAMS:
            continue
        shape, _dtype = key_shapes[mappings[name]]
        source = torch.empty(shape, dtype=torch.float16, device="meta")
        loaded = get_weight_loader(param).load([FakeSafeSlice(source)], rank)
        assert tuple(loaded.shape) == tuple(param.shape), (
            f"{name}: loader shape {tuple(loaded.shape)} != parameter shape "
            f"{tuple(param.shape)} at rank {rank}"
        )
        checked += 1
    # The two final-norm parameters, and 12 parameters in each layer.
    assert checked == 2 + 12 * config.num_hidden_layers

    # Each head is padded from 96 to 128 dims for the fused decode kernel.
    attn = model.model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 8
    assert attn.checkpoint_head_dim == 96
    assert attn.head_dim == 128
    assert tuple(attn.qkv_proj_weight.shape) == (6144, 3 * 8 * 128)
    assert tuple(attn.o_proj_weight.shape) == (8 * 128, 6144)
    mlp = model.model.layers[0].mlp
    assert tuple(mlp.up_proj_weight.shape) == (6144, 3072)
    assert tuple(mlp.down_proj_weight.shape) == (3072, 6144)
    assert config.vocab_size % TP == 0


# =============================================================================
# Pinned revision and the prompts of the integration test
# =============================================================================


def _integration_test_module():
    """Load ``test/integration/test_model.py`` under a name unique to GPT-NeoX."""
    name = "contrib_gpt_neox_integration_test_model"
    if name not in sys.modules:
        path = _FOLDER / "test" / "integration" / "test_model.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_checkpoint_is_pinned_revision():
    """The README pins the 40-character revision that the tests load."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    readme = (_FOLDER / "README.md").read_text()
    revisions = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
    assert revisions == {HF_REVISION}
    # The serve command, the offline example and the checkpoint list.
    assert readme.count(HF_REVISION) >= 3


def test_integration_prompt_lengths(config_dir):
    """The integration prompts have the token counts that the READMEs state."""
    from transformers import AutoTokenizer

    test_model = _integration_test_module()
    tokenizer = AutoTokenizer.from_pretrained(config_dir)
    counts = [
        len(tokenizer([prompt], padding=True, truncation=True)["input_ids"][0])
        for prompt in test_model.PROMPTS
    ]
    # README.md and src/README.md give these counts, and the longest validated
    # sequence (11 + 16 = 27 tokens).
    assert counts == [6, 11]
    assert max(counts) + test_model.OUTPUT_LENGTH == 27
    assert test_model.OUTPUT_LENGTH == 16
    assert test_model.MAX_MODEL_LEN == 2048
    assert test_model.TENSOR_PARALLEL_SIZE == TP == 8
