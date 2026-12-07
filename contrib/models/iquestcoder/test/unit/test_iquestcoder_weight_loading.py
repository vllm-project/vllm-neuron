# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""IQuest-Coder-V1-40B checkpoint loading tests (CPU only).

The tests use the TP 8 sharding of the integration test and the serve
example in README.md: 5 query heads, 1 KV head (no replication), 3456 MLP
columns and 9600 vocabulary rows on each rank. They replace the TP groups
with stubs, so they do not start a process group and they do not need a
Neuron device. The model is built on the meta device.

1. Key coverage: the parameters of the full 80-layer model refer to each
   checkpoint tensor once, and to no other key. This test reads only the
   weight index (``model.safetensors.index.json``).
2. Shapes: each TP 8 parameter has the per-rank shape of the 40B geometry.
3. Transforms: the loaders of the fused QKV, O, gate, up, down, embedding and
   LM head parameters of TP ranks 0, 3 and 7 give the same tensor as an
   independent slice of the full tensor. The source is random tensors of the
   checkpoint shapes (about 2.5 GB of host memory), and also the real
   checkpoint tensors of layer 0 when ``IQUESTCODER_CHECKPOINT_PATH`` is set.
4. Full rank load: with ``IQUESTCODER_CHECKPOINT_PATH`` set, the loaders of
   TP rank 7 give a finite BF16 tensor of the parameter shape for each
   parameter (about 10 GB of host memory).

Run with:
    VLLM_NEURON_CPU_MODE=1 IQUESTCODER_CHECKPOINT_PATH=/path/to/checkpoint \
        pytest contrib/models/iquestcoder/test/unit/test_iquestcoder_weight_loading.py -v
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _local_src import src_module
from iquestcoder_test_utils import (
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_CHECKPOINT_KEYS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    VOCAB_SIZE,
    FakeSafeSlice,
    metadata_path,
    read_raw_config,
    read_tensors,
    read_weight_map,
    weights_path,
)

TP = 8
Q_PER_RANK = NUM_Q_HEADS * HEAD_DIM // TP  # 640: 5 heads
KV_PER_RANK = NUM_KV_HEADS * HEAD_DIM // TP  # 128: 1 head
I_PER_RANK = INTERMEDIATE_SIZE // TP  # 3456
V_PER_RANK = VOCAB_SIZE // TP  # 9600

_NEURON_PARALLEL_STATE = "vllm_neuron.parallel.neuron_parallel_state"


def _group(world_size: int, rank: int) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        device_group=None,
        rank_in_group_tensor=torch.tensor(rank),
    )


@contextlib.contextmanager
def _stub_tp(world_size: int, rank: int):
    """Give the model a TP group of ``world_size`` without a process group.

    The attention, MLP, embedding and LM head use the TP group. The data
    parallel and decode context parallel groups have size 1.
    """
    tp = _group(world_size, rank)
    one = _group(1, 0)
    groups = {
        "get_neuron_attention_dp_group": one,
        "get_neuron_attention_tp_group": tp,
        "get_neuron_mlp_tp_group": tp,
        "get_neuron_mlp_dp_group": one,
        "get_neuron_embedding_tp_group": tp,
        "get_neuron_embedding_dp_group": one,
        "get_neuron_lm_head_tp_group": tp,
        "get_neuron_lm_head_dp_group": one,
    }
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(src_module("model"), "get_tp_group", return_value=tp)
        )
        stack.enter_context(
            patch("vllm.distributed.parallel_state.get_dcp_group", return_value=one)
        )
        for name, value in groups.items():
            stack.enter_context(
                patch(f"{_NEURON_PARALLEL_STATE}.{name}", return_value=value)
            )
        stack.enter_context(
            patch(
                f"{_NEURON_PARALLEL_STATE}.get_neuron_attention_dp_rank",
                return_value=0,
            )
        )
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=world_size)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        yield


def _config(checkpoint: str):
    return src_module("config").IQuestCoderConfig.from_configs(
        read_raw_config(checkpoint), None
    )


def _build_meta_model(config, rank: int):
    model_cls = src_module("model").IQuestCoderForCausalLM
    with _stub_tp(TP, rank), torch.device("meta"):
        return model_cls(config)


def _mappings(config) -> dict:
    return src_module("model").IQuestCoderForCausalLM.checkpoint_mappings(
        config.num_hidden_layers, config.tie_word_embeddings
    )


def test_checkpoint_key_coverage():
    """The model refers to each checkpoint tensor once, and to no other key."""
    checkpoint = metadata_path()
    config = _config(checkpoint)
    model = _build_meta_model(config, 0)
    mappings = _mappings(config)

    referenced: list[str] = []
    for name, _ in model.named_parameters():
        keys = mappings.get(name, name)
        referenced.extend(keys if isinstance(keys, list) else [keys])

    checkpoint_keys = set(read_weight_map(checkpoint))
    assert len(checkpoint_keys) == NUM_CHECKPOINT_KEYS
    missing = sorted(set(referenced) - checkpoint_keys)
    unused = sorted(checkpoint_keys - set(referenced))
    assert not missing, (
        f"Keys that the model needs but the checkpoint does not have: {missing[:20]}"
    )
    assert not unused, f"Checkpoint keys that the model does not load: {unused[:20]}"
    assert len(referenced) == len(set(referenced)), "A checkpoint key loads twice."
    # The untied LM head loads its own tensor.
    assert "lm_head.weight" not in mappings


def test_tp8_parameter_shapes():
    """Each TP 8 parameter has the per-rank shape of the 40B geometry."""
    model = _build_meta_model(_config(metadata_path()), 7)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert len(shapes) == NUM_LAYERS * 7 + 3
    expected = {
        "model.embed_tokens.weight": (V_PER_RANK, HIDDEN_SIZE),
        "lm_head.weight": (V_PER_RANK, HIDDEN_SIZE),
        "model.norm.weight": (HIDDEN_SIZE,),
    }
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}"
        expected.update(
            {
                f"{p}.self_attn.qkv_proj_weight": (
                    HIDDEN_SIZE,
                    Q_PER_RANK + 2 * KV_PER_RANK,
                ),
                f"{p}.self_attn.o_proj_weight": (Q_PER_RANK, HIDDEN_SIZE),
                f"{p}.mlp.gate_proj_weight": (HIDDEN_SIZE, I_PER_RANK),
                f"{p}.mlp.up_proj_weight": (HIDDEN_SIZE, I_PER_RANK),
                f"{p}.mlp.down_proj_weight": (I_PER_RANK, HIDDEN_SIZE),
                f"{p}.input_layernorm.weight": (HIDDEN_SIZE,),
                f"{p}.post_attention_layernorm.weight": (HIDDEN_SIZE,),
            }
        )
    assert shapes == expected
    attn = model.model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 5
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 1


_LAYER0 = "model.layers.0"
_SOURCE_SHAPES = {
    f"{_LAYER0}.self_attn.q_proj.weight": (NUM_Q_HEADS * HEAD_DIM, HIDDEN_SIZE),
    f"{_LAYER0}.self_attn.k_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE),
    f"{_LAYER0}.self_attn.v_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE),
    f"{_LAYER0}.self_attn.o_proj.weight": (HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM),
    f"{_LAYER0}.mlp.gate_proj.weight": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    f"{_LAYER0}.mlp.up_proj.weight": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    f"{_LAYER0}.mlp.down_proj.weight": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
    "model.embed_tokens.weight": (VOCAB_SIZE, HIDDEN_SIZE),
    "lm_head.weight": (VOCAB_SIZE, HIDDEN_SIZE),
}


@pytest.fixture(scope="module", params=["random", "checkpoint"])
def source_tensors(request):
    """The full source tensors of layer 0, the embedding and the LM head."""
    if request.param == "checkpoint":
        return read_tensors(weights_path(), list(_SOURCE_SHAPES))
    generator = torch.Generator().manual_seed(42)
    return {
        name: torch.randn(*shape, generator=generator, dtype=torch.bfloat16)
        for name, shape in _SOURCE_SHAPES.items()
    }


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_tp8_transforms_match_slices(source_tensors, rank: int):
    """The rank shards are equal to an independent slice of the full tensors."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    config = _config(metadata_path())
    model = _build_meta_model(config, rank)
    params = dict(model.named_parameters())
    mappings = _mappings(config)

    def load(name: str) -> torch.Tensor:
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        slices = [FakeSafeSlice(source_tensors[k]) for k in keys]
        tensor = get_weight_loader(params[name]).load(slices, rank)
        assert tuple(tensor.shape) == tuple(params[name].shape), name
        return tensor

    t = source_tensors
    q = t[f"{_LAYER0}.self_attn.q_proj.weight"]
    k = t[f"{_LAYER0}.self_attn.k_proj.weight"]
    v = t[f"{_LAYER0}.self_attn.v_proj.weight"]
    q_rows = slice(rank * Q_PER_RANK, (rank + 1) * Q_PER_RANK)
    kv_rows = slice(rank * KV_PER_RANK, (rank + 1) * KV_PER_RANK)
    qkv_ref = torch.cat([q[q_rows].T, k[kv_rows].T, v[kv_rows].T], dim=1)
    assert torch.equal(load(f"{_LAYER0}.self_attn.qkv_proj_weight"), qkv_ref)

    o = t[f"{_LAYER0}.self_attn.o_proj.weight"]
    assert torch.equal(load(f"{_LAYER0}.self_attn.o_proj_weight"), o[:, q_rows].T)

    i_rows = slice(rank * I_PER_RANK, (rank + 1) * I_PER_RANK)
    gate = t[f"{_LAYER0}.mlp.gate_proj.weight"]
    up = t[f"{_LAYER0}.mlp.up_proj.weight"]
    down = t[f"{_LAYER0}.mlp.down_proj.weight"]
    assert torch.equal(load(f"{_LAYER0}.mlp.gate_proj_weight"), gate[i_rows].T)
    assert torch.equal(load(f"{_LAYER0}.mlp.up_proj_weight"), up[i_rows].T)
    assert torch.equal(load(f"{_LAYER0}.mlp.down_proj_weight"), down[:, i_rows].T)

    v_rows = slice(rank * V_PER_RANK, (rank + 1) * V_PER_RANK)
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        assert torch.equal(load(name), t[name][v_rows]), name
    assert not torch.equal(t["model.embed_tokens.weight"], t["lm_head.weight"])


def test_full_rank_load():
    """Each loader of TP rank 7 gives a finite BF16 tensor of the parameter shape."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    checkpoint = weights_path()
    config = _config(checkpoint)
    model = _build_meta_model(config, 7)

    with _stub_tp(TP, 7):
        result = SafetensorsCheckpoint(checkpoint, None).load_sharded(
            7, TP, model, _mappings(config), torch.device("cpu"), strict=True
        )

    assert not result.missing_keys
    assert not result.unexpected_keys
    params = dict(model.named_parameters())
    assert set(result.state_dict) == set(params)
    for name, tensor in result.state_dict.items():
        assert tuple(tensor.shape) == tuple(params[name].shape), (
            f"{name}: loader shape {tuple(tensor.shape)} is not the parameter "
            f"shape {tuple(params[name].shape)}"
        )
        assert tensor.dtype == torch.bfloat16, f"{name}: dtype is {tensor.dtype}"
        assert torch.isfinite(tensor).all(), f"{name}: tensor has non-finite values"
        assert tensor.abs().sum() > 0, f"{name}: tensor is all zeros"
