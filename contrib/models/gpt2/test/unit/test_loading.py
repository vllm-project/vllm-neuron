# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""openai-community/gpt2 registration, config and loading checks.

These run on CPU:

1. Registration contract: the checkpoint names the architecture, ``src/``
   exports the factory under that name, the factory satisfies vLLM's
   text-generation model protocol, and the ``vllm.general_plugins`` entry point
   of ``pyproject.toml`` and ``src/plugin.py`` registers the installed
   package's factory with the lazy ``"module:Class"`` string. vLLM 0.32 ships
   its own ``GPT2LMHeadModel``, so a registration of the factory replaces it.
2. Config: ``GPT2Config`` gets the GPT-2 geometry from the raw config.json,
   from its path and from the transformers config, in BF16.
3. Factory: the GPT-2 variants that the implementation cannot run raise a
   ValueError at construction. So do a model dtype other than BF16, a TP size
   that does not divide the heads or gives an odd head count per rank, a model
   length past the 1,024 positions, an FP8 KV cache, and a scheduler setup
   that can split a prompt across prefill steps without segmented prefill.
4. Prefill KV write: a padding slot (-1) goes to the null block and leaves the
   last block alone.
5. Key coverage: each model parameter maps to one checkpoint key, and each
   checkpoint key maps to a parameter or is an HF causal-mask buffer.
6. TP 2 shards: the shards of the fused ``c_attn`` weight and bias, of
   ``attn.c_proj`` and of both MLP projections, taken from the checkpoint by
   the weight loaders of rank 0 and rank 1, put back together give the
   checkpoint tensors of layer 0 in the Q|K|V layout of each rank.
7. The READMEs pin the revision of the tests, and the two prompts of the
   integration test have the token counts that the READMEs state.

The checks read the files of the pinned revision (``GPT2_CHECKPOINT``, or a
download of about 550 MB).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gpt2/test/unit/test_loading.py -v
"""

import ast
import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import SRC_PACKAGE_NAME, src_module, src_package
from gpt2_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    TP,
    get_checkpoint_dir,
    mock_tp_group,
    read_raw_config,
)

_FOLDER = Path(__file__).resolve().parents[2]

# Checkpoint keys that hold HF causal-mask buffers, not weights.
_HF_BUFFER_SUFFIXES = (".attn.bias", ".attn.masked_bias")


@pytest.fixture(scope="module")
def checkpoint_dir():
    return get_checkpoint_dir()


@pytest.fixture(scope="module")
def safetensors_path(checkpoint_dir):
    return str(Path(checkpoint_dir) / "model.safetensors")


def _hf_config(checkpoint_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint_dir)


def _build_meta_model(hf_config, world_size: int, rank: int):
    """Build the model of one rank on the meta device, without collectives."""
    model_mod = src_module("model")
    config = src_module("config").GPT2Config.from_configs(hf_config, None)
    with (
        patch(
            f"{SRC_PACKAGE_NAME}.model.get_tp_group",
            return_value=mock_tp_group(world_size, rank),
        ),
        torch.device("meta"),
    ):
        return model_mod.GPT2LMHeadModel(config), config


# =============================================================================
# Registration, config and factory
# =============================================================================


def test_gpt2_vllm_model_protocol(checkpoint_dir):
    """The checkpoint's architecture resolves to the exported factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    raw = read_raw_config(checkpoint_dir)
    assert raw["architectures"] == [ARCHITECTURE]

    factory = getattr(src_package(), ARCHITECTURE)
    assert factory is src_module("factory").GPT2LMHeadModel
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    ModelRegistry.register_model(ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory


def test_gpt2_plugin_entry_point(monkeypatch):
    """The general-plugin entry point registers the installed factory lazily."""
    from vllm import ModelRegistry

    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"gpt2_neuron": "gpt2_neuron.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {"gpt2_neuron": "src"}

    # vLLM ships its own GPT2LMHeadModel.
    assert ARCHITECTURE in ModelRegistry.models

    # register() must not leak into the other tests of this session.
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    src_module("plugin").register()
    src_module("plugin").register()  # a second call is safe
    registered = ModelRegistry.models[ARCHITECTURE]
    # The installed package is ``gpt2_neuron``, which maps to ``src/``. The
    # string form defers the import of the model code to the first use.
    assert (registered.module_name, registered.class_name) == (
        "gpt2_neuron.factory",
        ARCHITECTURE,
    )


@pytest.mark.parametrize("source", ["raw", "path", "transformers"])
def test_gpt2_config(checkpoint_dir, source):
    """GPT2Config reads the GPT-2 geometry from each config form, in BF16."""
    GPT2Config = src_module("config").GPT2Config
    raw = read_raw_config(checkpoint_dir)
    hf_config = {
        "raw": raw,
        "path": str(Path(checkpoint_dir) / "config.json"),
        "transformers": _hf_config(checkpoint_dir),
    }[source]

    cfg = GPT2Config.from_configs(hf_config, NeuronConfig())
    assert cfg.vocab_size == raw["vocab_size"] == 50257
    assert cfg.hidden_size == raw["n_embd"] == 768
    assert cfg.num_hidden_layers == raw["n_layer"] == 12
    assert cfg.num_attention_heads == raw["n_head"] == 12
    assert cfg.max_position_embeddings == raw["n_positions"] == 1024
    assert cfg.layer_norm_epsilon == raw["layer_norm_epsilon"]
    assert cfg.hidden_act == raw["activation_function"] == "gelu_new"
    # n_inner is unset, so HF uses 4 * n_embd.
    assert cfg.intermediate_size == 4 * 768
    assert cfg.head_dim == 64
    assert cfg.tie_word_embeddings is True
    assert cfg.scale_attn_weights is True
    assert cfg.scale_attn_by_inverse_layer_idx is False
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.neuron_config is not None


def test_gpt2_factory_builds_native_model(checkpoint_dir):
    """The factory validates the config at TP 2 and builds the model of ``src/``."""
    factory = src_module("factory").GPT2LMHeadModel
    with (
        patch(f"{SRC_PACKAGE_NAME}.factory._tp_size", return_value=TP),
        patch(
            f"{SRC_PACKAGE_NAME}.model.get_tp_group",
            return_value=mock_tp_group(TP, 0),
        ),
        torch.device("meta"),
    ):
        model = factory.from_configs(_hf_config(checkpoint_dir), None)
    assert type(model).__module__ == f"{SRC_PACKAGE_NAME}.model"
    assert type(model).__qualname__ == "GPT2LMHeadModel"
    attn = model.model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == attn.num_key_value_heads_per_rank == 6


@pytest.mark.parametrize(
    "override, match",
    [
        ({"activation_function": "relu"}, "activation"),
        ({"scale_attn_by_inverse_layer_idx": True}, "scale_attn_by_inverse_layer_idx"),
        ({"scale_attn_weights": False}, "scale_attn_weights"),
        ({"add_cross_attention": True}, "add_cross_attention"),
        ({"tie_word_embeddings": False}, "tie_word_embeddings"),
    ],
)
def test_gpt2_factory_rejects_unsupported_config(checkpoint_dir, override, match):
    """A GPT-2 variant that the implementation cannot run fails at construction."""
    factory = src_module("factory").GPT2LMHeadModel
    config = {**read_raw_config(checkpoint_dir), **override}
    with pytest.raises(ValueError, match=match):
        factory._validate_config(config, None, tp_size=TP)


def test_gpt2_factory_rejects_non_bf16_dtype(checkpoint_dir):
    """A model dtype other than BF16 fails at construction."""
    factory = src_module("factory").GPT2LMHeadModel
    with patch(f"{SRC_PACKAGE_NAME}.config.runtime_dtype", return_value=torch.float16):
        with pytest.raises(ValueError, match="bfloat16"):
            factory._validate_config(read_raw_config(checkpoint_dir), None, tp_size=TP)


@pytest.mark.parametrize(
    "tp_size, match",
    [(5, "does not divide"), (8, "does not divide"), (4, "is odd"), (12, "is odd")],
)
def test_gpt2_factory_rejects_tp_size(checkpoint_dir, tp_size, match):
    """A TP size that does not divide the 12 heads, or gives an odd count, fails."""
    factory = src_module("factory").GPT2LMHeadModel
    with pytest.raises(ValueError, match=match):
        factory._validate_config(read_raw_config(checkpoint_dir), None, tp_size=tp_size)


@pytest.mark.parametrize("tp_size", [1, 2, 6])
def test_gpt2_factory_accepts_tp_size(checkpoint_dir, tp_size):
    """TP 1, 2 and 6 give an even head count per rank (12, 6 and 2)."""
    factory = src_module("factory").GPT2LMHeadModel
    factory._validate_config(read_raw_config(checkpoint_dir), None, tp_size=tp_size)


def _fake_vllm_config(
    cache_dtype: str,
    max_num_batched_tokens: int,
    neuron_config,
    max_model_len: int = 1024,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": neuron_config},
    )


@pytest.mark.parametrize(
    "cache_dtype, max_num_batched_tokens, max_model_len, match",
    [
        ("auto", 1024, 1024, None),
        # A smaller token budget turns segmented prefill on by default.
        ("auto", 512, 1024, None),
        ("auto", 2048, 2048, "position table"),
        ("fp8_e4m3", 1024, 1024, "kv_cache_dtype"),
        ("fp8", 1024, 1024, "kv_cache_dtype"),
    ],
)
def test_gpt2_engine_config_check(
    cache_dtype, max_num_batched_tokens, max_model_len, match
):
    """The factory rejects an FP8 KV cache and a model length past the positions."""
    check = src_module("factory").check_engine_config
    vllm_config = _fake_vllm_config(
        cache_dtype, max_num_batched_tokens, {}, max_model_len=max_model_len
    )
    with patch("vllm.config.get_current_vllm_config_or_none", return_value=vllm_config):
        if match is None:
            check(1024)
        else:
            with pytest.raises(ValueError, match=match):
                check(1024)


def test_gpt2_prefill_must_fit_one_step_without_segmented_prefill():
    """A prompt that can span prefill steps needs segmented prefill."""
    check = src_module("factory").check_prefill_fits_one_step
    check(1024, 1024, segmented_prefill=False)
    check(512, 1024, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(512, 1024, segmented_prefill=False)


# =============================================================================
# KV write, key coverage and TP shards
# =============================================================================


def test_gpt2_prefill_kv_write_sends_padding_slot_to_null_block():
    """A -1 slot writes to the null block (block 0), never to the last block."""
    model_mod = src_module("model")
    config = src_module("config").GPT2Config(
        hidden_size=128, num_attention_heads=2, num_hidden_layers=1
    )
    with patch(
        f"{SRC_PACKAGE_NAME}.model.get_tp_group", return_value=mock_tp_group(1, 0)
    ):
        attn = model_mod.GPT2Attention(config, layer_idx=0)
    block_size, num_blocks, nkh, hd = 4, 3, 2, 64
    attn.k_cache = torch.full((num_blocks, nkh, block_size, hd), 7.0)
    attn.v_cache = torch.full((num_blocks, nkh, block_size, hd), 7.0)
    k = torch.arange(nkh * 3 * hd, dtype=torch.float32).view(nkh, 3, hd)
    v = -k
    attn.write_kv_cache(k, v, torch.tensor([4, 5, -1]), block_size)

    # The last block keeps its values: a -1 slot did not wrap around to it.
    assert torch.all(attn.k_cache[num_blocks - 1] == 7.0)
    assert torch.all(attn.v_cache[num_blocks - 1] == 7.0)
    # Slots 4 and 5 are block 1, positions 0 and 1, for each head.
    torch.testing.assert_close(attn.k_cache[1, :, :2], k[:, :2])
    torch.testing.assert_close(attn.v_cache[1, :, :2], v[:, :2])
    assert torch.all(attn.k_cache[1, :, 2:] == 7.0)


def test_gpt2_checkpoint_key_coverage(checkpoint_dir, safetensors_path):
    """Each parameter maps to a checkpoint key; each key is mapped or a buffer."""
    model_mod = src_module("model")
    with safe_open(safetensors_path, "pt") as f:
        keys = set(f.keys())
    prefix = model_mod.checkpoint_prefix(keys)
    assert prefix == ""

    model, config = _build_meta_model(_hf_config(checkpoint_dir), 1, 0)
    mappings = model_mod.weight_mappings(config.num_hidden_layers, prefix)
    param_names = {name for name, _ in model.named_parameters()}
    assert param_names == set(mappings), (
        f"unmapped parameters: {sorted(param_names - set(mappings))}, "
        f"mappings without a parameter: {sorted(set(mappings) - param_names)}"
    )
    mapped_keys = set(mappings.values())
    assert mapped_keys <= keys, f"missing keys: {sorted(mapped_keys - keys)}"
    unmapped = {k for k in keys - mapped_keys if not k.endswith(_HF_BUFFER_SUFFIXES)}
    assert not unmapped, f"checkpoint keys with no parameter: {sorted(unmapped)}"
    # The LM head is the token embedding.
    assert mappings["lm_head.weight"] == mappings["model.wte.weight"] == "wte.weight"


def _load_shard(param, f, key: str, rank: int) -> torch.Tensor:
    return get_weight_loader(param).load([f.get_slice(key)], rank)


def test_gpt2_tp2_weight_shards_reconstruct_checkpoint(
    checkpoint_dir, safetensors_path
):
    """The TP 2 shards of layer 0 put back together give the checkpoint tensors."""
    hf_config = _hf_config(checkpoint_dir)
    H = hf_config.n_embd
    q = H // TP  # Q (and K, V) columns of one rank
    shards = {}
    with safe_open(safetensors_path, "pt") as f:
        for rank in range(TP):
            model, _ = _build_meta_model(hf_config, TP, rank)
            attn = model.model.layers[0].self_attn
            mlp = model.model.layers[0].mlp
            params = {
                "h.0.attn.c_attn.weight": attn.c_attn_weight,
                "h.0.attn.c_attn.bias": attn.c_attn_bias,
                "h.0.attn.c_proj.weight": attn.c_proj_weight,
                "h.0.mlp.c_fc.weight": mlp.c_fc_weight,
                "h.0.mlp.c_fc.bias": mlp.c_fc_bias,
                "h.0.mlp.c_proj.weight": mlp.c_proj_weight,
            }
            for key, param in params.items():
                shard = _load_shard(param, f, key, rank)
                assert tuple(shard.shape) == tuple(param.shape), key
                shards.setdefault(key, []).append(shard)
        full = {key: f.get_tensor(key) for key in shards}

    # c_attn: each rank holds [Q_r | K_r | V_r]. Undo that to the checkpoint's
    # [Q | K | V] column order.
    for key in ("h.0.attn.c_attn.weight", "h.0.attn.c_attn.bias"):
        per_rank = [s.reshape(-1, 3 * q) for s in shards[key]]
        blocks = [
            torch.cat([s[:, b * q : (b + 1) * q] for s in per_rank], dim=-1)
            for b in range(3)
        ]
        rebuilt = torch.cat(blocks, dim=-1).reshape(full[key].shape)
        torch.testing.assert_close(rebuilt, full[key], rtol=0, atol=0)

    # Row-parallel projections shard the input rows; c_fc shards the columns.
    torch.testing.assert_close(
        torch.cat(shards["h.0.attn.c_proj.weight"], dim=0),
        full["h.0.attn.c_proj.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat(shards["h.0.mlp.c_proj.weight"], dim=0),
        full["h.0.mlp.c_proj.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat(shards["h.0.mlp.c_fc.weight"], dim=1),
        full["h.0.mlp.c_fc.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat(shards["h.0.mlp.c_fc.bias"], dim=1).reshape(-1),
        full["h.0.mlp.c_fc.bias"],
        rtol=0,
        atol=0,
    )


# =============================================================================
# README and prompts
# =============================================================================


def test_gpt2_readmes_pin_the_tested_revision():
    """Both READMEs give the Hub id and the 40-character revision of the tests."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    for readme in (_FOLDER / "README.md", _FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert MODEL_ID in text, readme
        revisions = set(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert revisions == {HF_REVISION}, f"{readme}: {revisions}"


def _integration_constant(name: str):
    """Read a literal constant of the integration test without importing it."""
    tree = ast.parse((_FOLDER / "test" / "integration" / "test_model.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_gpt2_integration_prompt_token_counts(checkpoint_dir):
    """The two integration prompts are 6 and 11 tokens, as the READMEs say."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    prompts = _integration_constant("PROMPTS")
    counts = [len(tokenizer(p)["input_ids"]) for p in prompts]
    assert counts == [6, 11]
    assert _integration_constant("OUTPUT_LENGTH") == 16
    tol_map = _integration_constant("TOL_MAP")
    assert set(tol_map) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in tol_map.values())
    # The tokenizer covers the model's vocabulary, so every logit row of
    # generate_fn has the model's width.
    assert (
        tokenizer.vocab_size
        == json.loads((Path(checkpoint_dir) / "config.json").read_text())["vocab_size"]
    )
