# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OLMo loading tests (CPU).

These tests check the loading path of ``allenai/OLMo-1B-hf`` at the TP size of
the integration test (TP 8) without the 4.7 GB of FP32 weights:

1. ``test_vllm_model_protocol``: the factory satisfies vLLM's model protocol
   for a text-generation model.
2. ``test_plugin_entry_point``: ``pyproject.toml`` points vLLM's
   ``vllm.general_plugins`` group at ``src/plugin.py``, and ``register()``
   maps the checkpoint's architecture string to the factory.
3. ``test_config_parse`` and ``test_factory_validation``: the config parse of
   the real ``config.json`` and the factory checks.
4. ``test_prefill_must_fit_one_step`` and ``test_engine_config_checks``: the
   factory rejects a scheduler setup that can split a prompt across prefill
   steps without segmented prefill, and an FP8 KV cache.
5. ``test_tp_validation``: the TP sizes that the model accepts and rejects.
6. ``test_prefill_kv_write_pad_slot``: a padding slot (-1) of the prefill KV
   write goes to the null block and leaves the last block alone.
7. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each checkpoint tensor (read from the safetensors
   header) exactly one time, with the expected shape.
8. ``test_tp8_weight_loader_shards``: the loaders give the expected TP 8 shard
   of each weight, on a small random checkpoint with the OLMo tensor names.
9. ``test_checkpoint_is_pinned_revision`` and
   ``test_integration_prompt_lengths``: the README pins the revision of the
   tests, and the two prompts of the integration test have the token counts
   that the READMEs state.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/olmo/test/unit/test_loading.py -v
"""

import copy
import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from _local_src import src_module, src_package
from olmo_test_utils import (
    HF_REVISION,
    TENSOR_PARALLEL_SIZE,
    checkpoint_tensor_shapes,
    config_dir,
    read_config_json,
)

ARCHITECTURE = "OlmoForCausalLM"
# A rank in the second half of the TP group. Its shards start at a non-zero
# offset, so a wrong offset gives a wrong shard.
SHARD_RANK = 5


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


def _patch_tp_group(monkeypatch, world_size: int, rank: int) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


@pytest.fixture(scope="module")
def checkpoint_dir() -> str:
    return config_dir()


@pytest.fixture(scope="module")
def hf_config(checkpoint_dir):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint_dir)


# =============================================================================
# 1-2. vLLM model protocol and plugin registration
# =============================================================================


def test_vllm_model_protocol():
    """The factory is a vLLM text-generation model."""
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory = getattr(src_package(), ARCHITECTURE)
    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)


def test_plugin_entry_point(checkpoint_dir, monkeypatch):
    """The general-plugin entry point registers the factory for the checkpoint."""
    from vllm import ModelRegistry

    assert read_config_json(checkpoint_dir)["architectures"] == [ARCHITECTURE]

    folder = Path(__file__).resolve().parents[2]
    with open(folder / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"olmo_neuron": "olmo_neuron.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {"olmo_neuron": "src"}

    # register() must not leak into the other tests of this session.
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    src_module("plugin").register()
    registered = ModelRegistry.models[ARCHITECTURE]
    # The installed package is ``olmo_neuron``, which maps to ``src/``.
    assert (registered.module_name, registered.class_name) == (
        "olmo_neuron.factory",
        ARCHITECTURE,
    )
    assert hasattr(src_module("factory"), ARCHITECTURE)
    assert getattr(src_package(), ARCHITECTURE) is getattr(
        src_module("factory"), ARCHITECTURE
    )


# =============================================================================
# 3. Config parse and factory validation
# =============================================================================


def test_config_parse(checkpoint_dir, hf_config):
    """The config dataclass reads every field of the real config.json."""
    OlmoConfig = src_module("config").OlmoConfig
    raw = read_config_json(checkpoint_dir)

    # Both the HF config object (transformers 5 moves rope_theta into
    # rope_parameters) and the raw JSON path must give the same fields.
    for source in (hf_config, str(Path(checkpoint_dir) / "config.json")):
        config = OlmoConfig.from_configs(source, None)
        for field in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
            "rope_theta",
            "tie_word_embeddings",
            "clip_qkv",
            "attention_bias",
        ):
            assert getattr(config, field) == raw[field], field
        assert config.head_dim == raw["hidden_size"] // raw["num_attention_heads"]
        # HF OlmoLayerNorm uses a fixed epsilon that the config does not hold.
        assert config.layer_norm_eps == 1e-5
        # The checkpoint stores FP32. The model computes in BF16.
        assert config.torch_dtype == torch.bfloat16


def test_factory_validation(hf_config):
    """The factory accepts the real config and rejects unsupported features."""
    factory = getattr(src_package(), ARCHITECTURE)
    factory._validate_config(hf_config, None)

    for field, value in (
        ("clip_qkv", 8.0),
        ("attention_bias", True),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
        (
            "rope_parameters",
            {"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0},
        ),
        ("torch_dtype", torch.float16),
    ):
        bad = copy.deepcopy(hf_config)
        setattr(bad, field, value)
        with pytest.raises(ValueError, match="OLMo"):
            factory._validate_config(bad, None)


# =============================================================================
# 4. Engine settings: prefill steps and the KV cache dtype
# =============================================================================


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


# =============================================================================
# 5. TP size checks
# =============================================================================


def test_tp_validation(monkeypatch, hf_config):
    """TP 1, 2, 4 and 8 are legal. TP 3 and TP 16 are rejected at construction."""
    OlmoConfig = src_module("config").OlmoConfig
    OlmoForCausalLM = src_module("model").OlmoForCausalLM
    config = OlmoConfig.from_configs(hf_config, None)

    for world_size in (1, 2, 4, 8):
        _patch_tp_group(monkeypatch, world_size, 0)
        with torch.device("meta"):
            OlmoForCausalLM(config)
    # 16 heads: TP 3 does not divide them, and TP 16 gives one head per rank,
    # while the decode kernel needs an even head count on each rank.
    for world_size in (3, 16):
        _patch_tp_group(monkeypatch, world_size, 0)
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            with torch.device("meta"):
                OlmoForCausalLM(config)


# =============================================================================
# 6. Prefill KV write with a padding slot
# =============================================================================


def test_prefill_kv_write_pad_slot(monkeypatch):
    """A padding slot (-1) writes to the null block, not to the last block.

    ``-1 // block_size`` is -1, and torch indexing wraps -1 to the last block.
    The write must go through ``paged_slot_indices``, which sends a padding
    slot to block 0, the null block that no sequence owns.
    """
    model_mod = src_module("model")
    config = _small_config()
    _patch_tp_group(monkeypatch, 1, 0)
    attn = model_mod.OlmoAttention(config, layer_idx=0)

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
# 7. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, hf_config):
    """Each parameter maps to a checkpoint tensor, and each tensor is used once."""
    OlmoConfig = src_module("config").OlmoConfig
    OlmoForCausalLM = src_module("model").OlmoForCausalLM
    config = OlmoConfig.from_configs(hf_config, None)

    _patch_tp_group(monkeypatch, TENSOR_PARALLEL_SIZE, 0)
    with torch.device("meta"):
        model = OlmoForCausalLM(config)
    mappings = OlmoForCausalLM.checkpoint_mappings(
        config.num_hidden_layers, config.tie_word_embeddings
    )
    param_names = {name for name, _ in model.named_parameters()}
    assert param_names == set(mappings), (
        f"Parameters without a mapping: {sorted(param_names - set(mappings))}. "
        f"Mappings without a parameter: {sorted(set(mappings) - param_names)}."
    )
    # The checkpoint has no norm tensors, so the model must have no norm weight.
    assert not any("norm" in name for name in param_names)

    referenced: list[str] = []
    for keys in mappings.values():
        referenced.extend(keys if isinstance(keys, list) else [keys])
    # The tied lm_head reads the embedding a second time. Every other key is
    # read exactly once.
    assert config.tie_word_embeddings
    assert referenced.count("model.embed_tokens.weight") == 2
    assert len(set(referenced)) == len(referenced) - 1

    shapes = checkpoint_tensor_shapes()
    missing = sorted(set(referenced) - set(shapes))
    assert not missing, f"Mapped keys that the checkpoint does not have: {missing}"
    unused = sorted(set(shapes) - set(referenced))
    assert not unused, f"Checkpoint tensors that no parameter loads: {unused}"

    H = hf_config.hidden_size
    inter = hf_config.intermediate_size
    kv_dim = hf_config.num_key_value_heads * (H // hf_config.num_attention_heads)
    expected = {"model.embed_tokens.weight": (hf_config.vocab_size, H)}
    for i in range(hf_config.num_hidden_layers):
        p = f"model.layers.{i}"
        expected[f"{p}.self_attn.q_proj.weight"] = (H, H)
        expected[f"{p}.self_attn.k_proj.weight"] = (kv_dim, H)
        expected[f"{p}.self_attn.v_proj.weight"] = (kv_dim, H)
        expected[f"{p}.self_attn.o_proj.weight"] = (H, H)
        expected[f"{p}.mlp.gate_proj.weight"] = (inter, H)
        expected[f"{p}.mlp.up_proj.weight"] = (inter, H)
        expected[f"{p}.mlp.down_proj.weight"] = (H, inter)
    assert shapes == expected


# =============================================================================
# 8. TP 8 weight-loader shards
# =============================================================================


def _small_config():
    """A small OLMo geometry with the 1B head layout (16 Q and 16 KV heads)."""
    OlmoConfig = src_module("config").OlmoConfig
    return OlmoConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        tie_word_embeddings=True,
    )


def test_tp8_weight_loader_shards(monkeypatch, tmp_path):
    """The TP 8 loaders give the same shards as an independent slice."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model_mod = src_module("model")
    config = _small_config()
    H, inter, head_dim = config.hidden_size, config.intermediate_size, config.head_dim

    torch.manual_seed(42)
    prefix = "model.layers.0."
    raw = {
        f"{prefix}self_attn.q_proj.weight": torch.randn(H, H),
        f"{prefix}self_attn.k_proj.weight": torch.randn(H, H),
        f"{prefix}self_attn.v_proj.weight": torch.randn(H, H),
        f"{prefix}self_attn.o_proj.weight": torch.randn(H, H),
        f"{prefix}mlp.gate_proj.weight": torch.randn(inter, H),
        f"{prefix}mlp.up_proj.weight": torch.randn(inter, H),
        f"{prefix}mlp.down_proj.weight": torch.randn(H, inter),
        "model.embed_tokens.weight": torch.randn(config.vocab_size, H),
    }
    save_file(raw, str(tmp_path / "model.safetensors"))

    _patch_tp_group(monkeypatch, TENSOR_PARALLEL_SIZE, SHARD_RANK)
    layer = model_mod.OlmoDecoderLayer(config, layer_idx=0)
    mappings = {
        name[len(prefix) :]: keys
        for name, keys in model_mod.OlmoForCausalLM.checkpoint_mappings(1, True).items()
        if name.startswith(prefix)
    }
    shards = (
        SafetensorsCheckpoint(str(tmp_path), None)
        .load_sharded(
            SHARD_RANK, TENSOR_PARALLEL_SIZE, layer, mappings, torch.device("cpu")
        )
        .state_dict
    )
    params = dict(layer.named_parameters())
    assert set(shards) == set(params)

    # Independent slices. HF stores [out_features, in_features]; the model
    # stores [in_features, out_features].
    heads = config.num_attention_heads // TENSOR_PARALLEL_SIZE
    rows = slice(SHARD_RANK * heads * head_dim, (SHARD_RANK + 1) * heads * head_dim)
    inter_rows = slice(
        SHARD_RANK * inter // TENSOR_PARALLEL_SIZE,
        (SHARD_RANK + 1) * inter // TENSOR_PARALLEL_SIZE,
    )
    expected = {
        "self_attn.qkv_proj_weight": torch.cat(
            [raw[f"{prefix}self_attn.{p}_proj.weight"][rows].T for p in "qkv"], dim=1
        ),
        "self_attn.o_proj_weight": raw[f"{prefix}self_attn.o_proj.weight"][:, rows].T,
        "mlp.gate_proj_weight": raw[f"{prefix}mlp.gate_proj.weight"][inter_rows].T,
        "mlp.up_proj_weight": raw[f"{prefix}mlp.up_proj.weight"][inter_rows].T,
        "mlp.down_proj_weight": raw[f"{prefix}mlp.down_proj.weight"][:, inter_rows].T,
    }
    for name, ref in expected.items():
        got = shards[name]
        assert got.shape == params[name].shape, (
            f"{name}: shard shape {tuple(got.shape)}, parameter shape "
            f"{tuple(params[name].shape)}"
        )
        assert torch.equal(got.float(), ref.float()), f"{name} shard is wrong"

    # The tied lm_head reads the vocab rows of the embedding at this rank. (The
    # embedding takes its shard size from the real process group, which this
    # test does not start; test_tiny_e2e.py loads it at TP 2.)
    with torch.device("meta"):
        model = model_mod.OlmoForCausalLM(config)
    embed = raw["model.embed_tokens.weight"]
    vocab_rows = config.vocab_size // TENSOR_PARALLEL_SIZE
    got = get_weight_loader(model.lm_head.weight).load([MockSlice(embed)], SHARD_RANK)
    assert torch.equal(
        got, embed[SHARD_RANK * vocab_rows : (SHARD_RANK + 1) * vocab_rows]
    )


# =============================================================================
# 9. Pinned revision and the prompts of the integration test
# =============================================================================

_FOLDER = Path(__file__).resolve().parents[2]


def _integration_test_module():
    """Load ``test/integration/test_model.py`` under a name unique to OLMo."""
    name = "contrib_olmo_integration_test_model"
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


def test_integration_prompt_lengths():
    """The integration prompts have the token counts that the READMEs state."""
    from transformers import AutoTokenizer

    test_model = _integration_test_module()
    tokenizer = AutoTokenizer.from_pretrained(config_dir())
    counts = [
        len(tokenizer([prompt], padding=True, truncation=True)["input_ids"][0])
        for prompt in test_model.PROMPTS
    ]
    # README.md and src/README.md give these counts, and the longest validated
    # sequence (29 + 16 = 45 tokens).
    assert counts == [29, 24]
    assert max(counts) + test_model.OUTPUT_LENGTH == 45
    assert test_model.OUTPUT_LENGTH == 16
    assert test_model.MAX_MODEL_LEN == 2048
