# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint and weight-loading tests of the Solar contrib model in CPU mode.

- The pinned revision: ``config.json``, the weight index and the remote config
  code of ``upstage/solar-pro-preview-instruct`` at the revision that the
  integration test and the README pin.
- The parameter mappings cover every tensor of the pinned checkpoint at TP 8,
  in both directions, with the per-rank shapes of TP 8. These tests read the
  metadata only (``SOLAR_CHECKPOINT_PATH``, or about 3 MB from the hub).
- The QKV, o_proj, MLP, embedding and LM-head shards that ``load_sharded``
  gives each rank of a random-weight tiny checkpoint put the checkpoint back
  together, with zeros in the padded KV groups.
- ``load_weights`` on the tiny checkpoint at TP 1, with the sequential
  ``load_sharded`` in place of ``load_sharded_pipelined``: the pipelined
  loader needs the store of a process group. ``test_tiny_e2e.py`` runs the
  pipelined loader in the engine.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar/test/unit/test_loading.py -v
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open

from _local_src import src_module
from solar_test_utils import (
    CHECKPOINT_TOTAL_SIZE,
    DEVICE_TP,
    PARAMS_PER_LAYER,
    PINNED_CONFIG,
    TOP_LEVEL_PARAMS,
    load_remote_config,
    make_tiny_checkpoint,
    metadata_path,
    read_raw_config,
    read_weight_index,
    tiny_config_dict,
)


def _fake_tp_group(world_size: int, rank: int = 0):
    return SimpleNamespace(world_size=world_size, rank_in_group=rank, device_group=None)


@contextlib.contextmanager
def _rank_of(world_size: int, rank: int):
    """Make the model code see rank ``rank`` of a TP group of ``world_size``.

    No process group exists in this test process. The model reads its TP group
    through ``get_tp_group``, and the plugin's embedding and LM-head layers read
    the group size and rank through ``torch.distributed``. Both are replaced
    while the model is built, so each layer gets the shard shapes and weight
    loaders of that rank.
    """
    model_module = src_module("model")
    with (
        patch.object(
            model_module, "get_tp_group", return_value=_fake_tp_group(world_size, rank)
        ),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        yield


def _build_model(config_dict, world_size, rank=0, device="meta"):
    """Build the src/ model for one rank of a TP group, without a process group."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    cfg = src_module("config").SolarConfig.from_configs(config_dict, NeuronConfig())
    with _rank_of(world_size, rank), torch.device(device):
        return src_module("model").SolarForCausalLM(cfg)


@pytest.fixture(scope="module")
def metadata() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_solar_loading")))


# =============================================================================
# Pinned checkpoint metadata
# =============================================================================


def test_checkpoint_is_pinned_revision(metadata):
    """config.json and the weight index are those of the pinned revision."""
    assert read_raw_config(metadata) == PINNED_CONFIG
    index = read_weight_index(metadata)
    assert index["metadata"]["total_size"] == CHECKPOINT_TOTAL_SIZE
    n_layers = PINNED_CONFIG["num_hidden_layers"]
    assert len(index["weight_map"]) == n_layers * PARAMS_PER_LAYER + TOP_LEVEL_PARAMS


def test_remote_config_maps_to_src_config(metadata):
    """The remote config class gives the same SolarConfig as config.json."""
    config_cls = src_module("config").SolarConfig
    hf_config = load_remote_config(metadata)
    assert hf_config.architectures == ["SolarForCausalLM"]
    from_remote = config_cls.from_configs(hf_config)
    from_json = config_cls.from_configs(PINNED_CONFIG)
    assert from_remote == from_json
    # The factory accepts the config object that vLLM builds.
    src_module("factory").SolarForCausalLM._validate_config(hf_config, None)


def test_checkpoint_key_coverage_tp8(metadata):
    """Each checkpoint tensor maps to one model parameter at TP 8, and the reverse."""
    model = _build_model(PINNED_CONFIG, DEVICE_TP)
    mappings = model.checkpoint_mappings(PINNED_CONFIG["num_hidden_layers"])
    keys = set(read_weight_index(metadata)["weight_map"])

    used, missing = set(), []
    for name, _ in model.named_parameters():
        src = mappings.get(name, name)
        for s in src if isinstance(src, list) else [src]:
            if s not in keys:
                missing.append(f"{name} -> {s}")
            used.add(s)
    assert not missing, f"Parameters with no checkpoint tensor: {missing[:10]}"
    assert keys == used, f"Unmapped checkpoint tensors: {sorted(keys - used)[:10]}"

    # Per-rank shapes at TP 8: 8 query heads and 2 KV heads (64 / 16 after the
    # zero KV-group padding), an MLP intermediate dim of 2240 and 4016
    # vocabulary rows, with no vocabulary padding.
    attn = model.model.layers[0].self_attn
    assert attn.num_padded_attention_heads == 64
    assert attn.num_padded_key_value_heads == 16
    assert attn.num_attention_heads_per_rank == 8
    assert attn.num_key_value_heads_per_rank == 2
    assert attn.num_kv_replicas == 1
    assert tuple(attn.qkv_proj_weight.shape) == (5120, (8 + 2 * 2) * 128)
    assert tuple(attn.o_proj_weight.shape) == (8 * 128, 5120)
    assert tuple(model.model.layers[0].mlp.gate_proj_weight.shape) == (5120, 2240)
    assert tuple(model.model.layers[0].mlp.down_proj_weight.shape) == (2240, 5120)
    assert model.vocab_size_per_rank == 4016
    assert model.padded_vocab_size == 32128
    assert len(model.model.layers) == 64

    spec = model.get_kv_spec()
    assert len(spec.layers) == 64
    assert all(layer.num_kv_heads == 2 for layer in spec.layers)
    assert all(layer.head_size == 128 for layer in spec.layers)
    assert all(layer.sliding_window_size is None for layer in spec.layers)


# =============================================================================
# Shards of a tiny checkpoint
# =============================================================================


def _read_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(f"{checkpoint}/model.safetensors", framework="pt") as f:
        for name in f.keys():
            out[name] = f.get_tensor(name)
    return out


def _rank_shards(checkpoint: str, world_size: int) -> list[dict]:
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    config_dict = read_raw_config(checkpoint)
    shards = []
    for rank in range(world_size):
        model = _build_model(config_dict, world_size, rank)
        mappings = model.checkpoint_mappings(config_dict["num_hidden_layers"])
        result = SafetensorsCheckpoint(checkpoint, None).load_sharded(
            rank, world_size, model, mappings, "cpu"
        )
        assert not result.unexpected_keys, result.unexpected_keys
        shards.append(result.state_dict)
    return shards


@pytest.mark.parametrize("world_size", [2, 4])
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, world_size):
    """The rank shards put every checkpoint tensor back together.

    The tiny checkpoint has 12 query heads and 3 KV heads (group size 4). TP 2
    pads them to 16 / 4 (8 query and 2 KV heads on each rank, rank 1 holds one
    zero KV group), and TP 4 to 16 / 4 (4 query heads and 1 KV head on each
    rank, rank 3 holds only zero heads).
    """
    tensors = _read_tensors(tiny_checkpoint)
    cfg = tiny_config_dict()
    shards = _rank_shards(tiny_checkpoint, world_size)
    hd = cfg["hidden_size"] // cfg["num_attention_heads"]
    padded_q, padded_kv = src_module("model").padded_head_counts(
        cfg["num_attention_heads"], cfg["num_key_value_heads"], world_size
    )
    q_rows = padded_q // world_size * hd
    kv_rows = max(1, padded_kv // world_size) * hd
    real_q = cfg["num_attention_heads"] * hd
    real_kv = cfg["num_key_value_heads"] * hd

    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        qkv = [s[f"{prefix}.self_attn.qkv_proj_weight"] for s in shards]
        q = torch.cat([w[:, :q_rows] for w in qkv], dim=1).T
        k = torch.cat([w[:, q_rows : q_rows + kv_rows] for w in qkv], dim=1).T
        v = torch.cat([w[:, q_rows + kv_rows :] for w in qkv], dim=1).T
        assert torch.equal(q[:real_q], tensors[f"{prefix}.self_attn.q_proj.weight"])
        assert torch.equal(k[:real_kv], tensors[f"{prefix}.self_attn.k_proj.weight"])
        assert torch.equal(v[:real_kv], tensors[f"{prefix}.self_attn.v_proj.weight"])
        assert not q[real_q:].any() and not k[real_kv:].any() and not v[real_kv:].any()

        o = torch.cat([s[f"{prefix}.self_attn.o_proj_weight"] for s in shards], dim=0)
        assert torch.equal(o[:real_q].T, tensors[f"{prefix}.self_attn.o_proj.weight"])
        assert not o[real_q:].any()

        for proj, dim in (("gate", 1), ("up", 1), ("down", 0)):
            full = torch.cat(
                [s[f"{prefix}.mlp.{proj}_proj_weight"] for s in shards], dim
            )
            assert torch.equal(full.T, tensors[f"{prefix}.mlp.{proj}_proj.weight"])
        for norm in ("input_layernorm", "post_attention_layernorm"):
            for s in shards:
                assert torch.equal(
                    s[f"{prefix}.{norm}.weight"], tensors[f"{prefix}.{norm}.weight"]
                )

    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        full = torch.cat([s[name] for s in shards], dim=0)
        assert torch.equal(full, tensors[name])
    for s in shards:
        assert torch.equal(s["model.norm.weight"], tensors["model.norm.weight"])


def test_full_model_load_weights(tiny_checkpoint):
    """load_weights at TP 1 gives the checkpoint tensors in the model layout."""
    tensors = _read_tensors(tiny_checkpoint)
    model = _build_model(read_raw_config(tiny_checkpoint), 1, device="cpu")
    with patch(
        "vllm_neuron.utils.checkpoints.SafetensorsCheckpoint.load_sharded_pipelined",
        lambda self, rank, world, module, mappings, device: self.load_sharded(
            rank, world, module, mappings, device
        ),
    ):
        model.load_weights(tiny_checkpoint, torch.device("cpu"), None)

    layer = model.model.layers[0]
    hd = 128
    q_rows = 12 * hd
    kv_rows = 3 * hd
    qkv = layer.self_attn.qkv_proj_weight.detach()
    assert torch.equal(
        qkv[:, :q_rows].T, tensors["model.layers.0.self_attn.q_proj.weight"]
    )
    assert torch.equal(
        qkv[:, q_rows : q_rows + kv_rows].T,
        tensors["model.layers.0.self_attn.k_proj.weight"],
    )
    assert torch.equal(
        layer.mlp.down_proj_weight.detach().T,
        tensors["model.layers.0.mlp.down_proj.weight"],
    )
    assert torch.equal(model.lm_head.weight.detach(), tensors["lm_head.weight"])
    for name, param in model.named_parameters():
        assert param.device.type == "cpu", name
        assert param.dtype == torch.bfloat16, name
