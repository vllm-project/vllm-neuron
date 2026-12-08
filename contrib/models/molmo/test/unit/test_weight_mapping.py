# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping and loaders of the Molmo text decoder. CPU only.

These tests check:

1. The weight mapping against the tensor names and shapes of the pinned
   checkpoint (read from the safetensors headers, without the weights): each
   mapped key is a checkpoint tensor, and the keys that the model does not
   load are exactly the vision backbone tensors and the 128 extra embedding
   rows of the image tokens.
2. The fused ``att_proj`` loaders give each rank its Q heads and its one KV
   head, and the shards of TP 4 put back together give the checkpoint tensor.
3. The ``ff_proj`` and ``ff_out`` loaders give the up and the gate branch in
   kernel chunks, and the chunks of the 4 ranks put back together give the
   checkpoint tensors.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo_reference")
_model = _local_src.load("model")
_loaders = _local_src.load("weight_loaders")

HIDDEN = 3584
HEAD_DIM = 128
NUM_HEADS = 28
NUM_KV_HEADS = 4
BRANCH = 18944
VOCAB = 152064


@pytest.fixture(scope="module")
def shapes():
    return _reference.checkpoint_tensor_shapes()


def test_mapping_matches_checkpoint(shapes):
    """Every mapped key is a checkpoint tensor with the shape the loaders expect."""
    num_chunks = len(_model.mlp_chunks(BRANCH // 4))
    mappings = _model.MolmoTextForCausalLM.build_weight_mappings(28, num_chunks)
    mapped = set(mappings.values())
    for key in mapped:
        assert key in shapes, f"{key} is not in the checkpoint"

    p = _reference.HF_TEXT_PREFIX
    assert shapes[f"{p}.wte.embedding"] == (VOCAB, HIDDEN)
    assert shapes[f"{p}.ff_out.weight"] == (VOCAB, HIDDEN)
    assert shapes[f"{p}.ln_f.weight"] == (HIDDEN,)
    qkv_rows = HIDDEN + 2 * NUM_KV_HEADS * HEAD_DIM
    for layer in range(28):
        hf = f"{p}.blocks.{layer}"
        assert shapes[f"{hf}.att_proj.weight"] == (qkv_rows, HIDDEN)
        assert shapes[f"{hf}.att_proj.bias"] == (qkv_rows,)
        assert shapes[f"{hf}.attn_out.weight"] == (HIDDEN, HIDDEN)
        assert shapes[f"{hf}.ff_proj.weight"] == (2 * BRANCH, HIDDEN)
        assert shapes[f"{hf}.ff_out.weight"] == (HIDDEN, BRANCH)
        assert shapes[f"{hf}.attn_norm.weight"] == (HIDDEN,)
        assert shapes[f"{hf}.ff_norm.weight"] == (HIDDEN,)


def test_unloaded_keys_are_vision_and_extra_embedding(shapes):
    """The model skips the vision backbone and the extra embedding rows only."""
    num_chunks = len(_model.mlp_chunks(BRANCH // 4))
    mapped = set(
        _model.MolmoTextForCausalLM.build_weight_mappings(28, num_chunks).values()
    )
    unloaded = set(shapes) - mapped
    vision = {k for k in unloaded if k.startswith(_reference.HF_VISION_PREFIX)}
    assert vision, "the checkpoint has no vision backbone tensor"
    assert unloaded - vision == {_reference.HF_NEW_EMBEDDING}
    assert shapes[_reference.HF_NEW_EMBEDDING] == (128, HIDDEN)
    assert _model.HF_VISION_PREFIX == _reference.HF_VISION_PREFIX


def test_qkv_loaders_reconstruct_att_proj():
    """The rank shards of the fused QKV weight and bias give back the checkpoint."""
    torch.manual_seed(0)
    tp = 4
    rows = HIDDEN + 2 * NUM_KV_HEADS * HEAD_DIM
    weight = torch.randn(rows, HIDDEN)
    bias = torch.randn(rows)
    q_per_rank = NUM_HEADS // tp
    replicas = tp // NUM_KV_HEADS
    args = dict(
        hidden_size=HIDDEN,
        num_q_heads_per_rank=q_per_rank,
        num_kv_heads_per_rank=1,
        num_kv_heads=NUM_KV_HEADS,
        num_kv_replicas=replicas,
        head_dim=HEAD_DIM,
    )
    w_loader = _loaders.text_qkv_weight_loader(**args)
    b_loader = _loaders.text_qkv_bias_loader(**args)
    q_width = q_per_rank * HEAD_DIM

    q_parts, k_heads, v_heads = [], {}, {}
    for rank in range(tp):
        w = w_loader.load([weight], rank)
        b = b_loader.load([bias], rank)
        assert w.shape == (HIDDEN, q_width + 2 * HEAD_DIM)
        assert b.shape == (q_width + 2 * HEAD_DIM,)
        # The bias follows the same row order as the weight.
        fused = torch.cat([weight, bias[:, None]], dim=1)
        assert torch.equal(
            torch.cat([w.T, b[:, None]], dim=1),
            torch.cat(
                [
                    fused[rank * q_width : (rank + 1) * q_width],
                    fused[_kv_rows(HIDDEN, rank, replicas)],
                    fused[_kv_rows(HIDDEN + NUM_KV_HEADS * HEAD_DIM, rank, replicas)],
                ]
            ),
        )
        q_parts.append(w[:, :q_width])
        head = _loaders.kv_head_for_rank(rank, 1, replicas)
        k = w[:, q_width : q_width + HEAD_DIM]
        v = w[:, q_width + HEAD_DIM :]
        # The ranks that share a KV head hold the same K and V.
        if head in k_heads:
            assert torch.equal(k_heads[head], k)
            assert torch.equal(v_heads[head], v)
        k_heads[head], v_heads[head] = k, v

    assert sorted(k_heads) == list(range(NUM_KV_HEADS))
    rebuilt = torch.cat(
        [torch.cat(q_parts, dim=1)]
        + [k_heads[h] for h in range(NUM_KV_HEADS)]
        + [v_heads[h] for h in range(NUM_KV_HEADS)],
        dim=1,
    )
    assert torch.equal(rebuilt.T, weight)


def _kv_rows(offset: int, rank: int, replicas: int) -> slice:
    start = offset + (rank // replicas) * HEAD_DIM
    return slice(start, start + HEAD_DIM)


def test_mlp_loaders_reconstruct_ff_proj_and_ff_out():
    """The kernel chunks of the 4 ranks give back ``ff_proj`` and ``ff_out``."""
    torch.manual_seed(0)
    hidden = 64
    ff_proj = torch.randn(2 * BRANCH, hidden)
    ff_out = torch.randn(hidden, BRANCH)
    tp = 4
    shard = BRANCH // tp
    chunks = _model.mlp_chunks(shard)
    assert chunks == [(0, 4096), (4096, 640)]

    up, gate, down = [], [], []
    for rank in range(tp):
        for start, size in chunks:
            u = _loaders.text_ff_proj_loader("up", BRANCH, shard, start, size)
            g = _loaders.text_ff_proj_loader("gate", BRANCH, shard, start, size)
            d = _loaders.text_ff_out_loader(shard, start, size)
            up.append(u.load([ff_proj], rank))
            gate.append(g.load([ff_proj], rank))
            down.append(d.load([ff_out], rank))
            assert up[-1].shape == gate[-1].shape == (hidden, size)
            assert down[-1].shape == (size, hidden)

    # HF: x, gate = ff_proj(h).chunk(2) -> the up branch is the first half.
    assert torch.equal(torch.cat(up, dim=1).T, ff_proj[:BRANCH])
    assert torch.equal(torch.cat(gate, dim=1).T, ff_proj[BRANCH:])
    assert torch.equal(torch.cat(down, dim=0).T, ff_out)


def test_mlp_loader_rejects_bad_chunks():
    with pytest.raises(ValueError, match="branch"):
        _loaders.text_ff_proj_loader("down", BRANCH, 4736)
    with pytest.raises(ValueError, match="outside the rank shard"):
        _loaders.text_ff_proj_loader("up", BRANCH, 4736, 4096, 1024)
    with pytest.raises(ValueError, match="outside the rank shard"):
        _loaders.text_ff_out_loader(4736, 4096, 1024)
