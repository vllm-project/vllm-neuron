# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping, loaders and vocabulary padding of the Kanana-1.5-V text decoder. CPU only.

1. ``test_mapping_covers_the_checkpoint_text_tensors``: against the tensor
   names and shapes of the pinned checkpoint (the local snapshot of
   ``KANANA_V_CHECKPOINT_DIR``, or the safetensors headers on the HuggingFace
   Hub, without a download of the weights), the mappings name each
   ``language_model.*`` tensor once (the untied ``lm_head`` included) and no
   vision encoder or projector tensor.
2. ``test_tied_head_maps_the_embedding``: a checkpoint that ties the head
   loads the token embedding into it.
3. ``test_attention_loaders_match_reference``: at the head geometry of the
   checkpoint (32 Q heads, 8 KV heads, head_dim 128, hidden size 2048), the
   fused QKV and O loaders give each rank the slices of its heads, at TP 1,
   2, 4, 8 and 16.
4. ``test_lm_head_loader_pads_the_last_shard``: at TP 4 and 8, the ``lm_head``
   loader gives each rank its rows of the 128,259-row head, and zero rows
   after the end of the vocabulary.
5. ``test_pad_logits_are_masked``: the forward sets the logits of the pad
   columns of a vocabulary shard to the dtype minimum and keeps the others.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/kanana_v/test/unit -v
"""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_kanana_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("kanana_v_reference")
_model = _local_src.load("model")

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 2048, 128, 32, 8
NUM_LAYERS, INTERMEDIATE, VOCAB = 32, 9216, 128259


def test_mapping_covers_the_checkpoint_text_tensors():
    """Each language_model tensor is mapped once. No vision tensor is mapped."""
    shapes = _reference.checkpoint_tensor_shapes()
    mappings = _model.KananaVTextForCausalLM.build_weight_mappings(NUM_LAYERS)

    mapped = []
    for keys in mappings.values():
        mapped += keys if isinstance(keys, list) else [keys]
    assert len(mapped) == len(set(mapped))
    text_keys = {k for k in shapes if k.startswith("language_model.")}
    assert set(mapped) == text_keys
    assert len(text_keys) == NUM_LAYERS * 9 + 3
    other = set(shapes) - text_keys
    assert other and all(k.startswith(_reference.HF_VISION_PREFIXES) for k in other)

    embed = f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    assert mappings["lm_head.weight"] == _reference.HF_LM_HEAD
    assert shapes[_reference.HF_LM_HEAD] == (VOCAB, HIDDEN)
    assert shapes[embed] == (VOCAB, HIDDEN)

    layer = f"{_reference.HF_TEXT_PREFIX}.layers.0"
    assert shapes[f"{layer}.self_attn.q_proj.weight"] == (Q_HEADS * HEAD_DIM, HIDDEN)
    assert shapes[f"{layer}.self_attn.k_proj.weight"] == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert shapes[f"{layer}.self_attn.v_proj.weight"] == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert shapes[f"{layer}.self_attn.o_proj.weight"] == (HIDDEN, Q_HEADS * HEAD_DIM)
    assert f"{layer}.self_attn.q_proj.bias" not in shapes
    assert shapes[f"{layer}.mlp.gate_proj.weight"] == (INTERMEDIATE, HIDDEN)
    assert shapes[f"{layer}.mlp.up_proj.weight"] == (INTERMEDIATE, HIDDEN)
    assert shapes[f"{layer}.mlp.down_proj.weight"] == (HIDDEN, INTERMEDIATE)


def test_tied_head_maps_the_embedding():
    """With tie_word_embeddings, the head reads the embedding tensor."""
    tied = _model.KananaVTextForCausalLM.build_weight_mappings(2, True)
    untied = _model.KananaVTextForCausalLM.build_weight_mappings(2, False)
    embed = f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    assert tied["lm_head.weight"] == embed
    assert untied["lm_head.weight"] == _reference.HF_LM_HEAD
    assert {k: v for k, v in tied.items() if k != "lm_head.weight"} == {
        k: v for k, v in untied.items() if k != "lm_head.weight"
    }


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_attention_loaders_match_reference(tp):
    """The fused QKV and the O shards equal the reference slices of each rank."""
    from vllm_neuron.utils.weight_loader import (
        SliceView,
        fused_qkv_weight_loader,
        sharding_weight_loader,
    )

    torch.manual_seed(0)
    q_w = torch.randn(Q_HEADS * HEAD_DIM, HIDDEN)
    k_w = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN)
    v_w = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN)
    o_w = torch.randn(HIDDEN, Q_HEADS * HEAD_DIM)

    q_heads = Q_HEADS // tp
    kv_heads = max(1, KV_HEADS // tp)
    replicas = max(1, tp // KV_HEADS)
    qs, kvs = q_heads * HEAD_DIM, kv_heads * HEAD_DIM
    # The same arguments as KananaVAttention.
    qkv_loader = fused_qkv_weight_loader(
        q_size=qs,
        kv_size=kvs,
        shard_dim=1,
        num_shards=tp,
        is_storage_transposed=True,
        num_kv_replicas=replicas,
    )
    o_loader = sharding_weight_loader(
        shard_dim=0, shard_size=qs, num_shards=tp, is_storage_transposed=True
    )
    for rank in range(tp):
        kv_rank = rank // replicas
        q_rows = slice(rank * qs, (rank + 1) * qs)
        kv_rows = slice(kv_rank * kvs, (kv_rank + 1) * kvs)

        # SliceView gives a tensor the interface of a checkpoint slice.
        w = qkv_loader.load([SliceView(q_w), SliceView(k_w), SliceView(v_w)], rank)
        assert w.shape == (HIDDEN, qs + 2 * kvs)
        assert torch.equal(w[:, :qs], q_w[q_rows].T)
        assert torch.equal(w[:, qs : qs + kvs], k_w[kv_rows].T)
        assert torch.equal(w[:, qs + kvs :], v_w[kv_rows].T)

        o = o_loader.load([SliceView(o_w)], rank)
        assert o.shape == (qs, HIDDEN)
        assert torch.equal(o, o_w[:, q_rows].T)


@pytest.mark.parametrize("tp", [4, 8])
def test_lm_head_loader_pads_the_last_shard(tp):
    """Each rank gets its head rows. The rows past the vocabulary are zero."""
    from vllm_neuron.utils.weight_loader import SliceView, sharding_weight_loader

    width = 8  # A narrow head keeps the test small; the rows are the point.
    torch.manual_seed(0)
    head = torch.randn(VOCAB, width)
    padded = _model.padded_vocab_size(VOCAB, tp)
    per_rank = padded // tp
    # The same arguments as the lm_head of KananaVTextForCausalLM.
    loader = sharding_weight_loader(
        shard_dim=0,
        shard_size=per_rank,
        num_shards=tp,
        is_storage_transposed=False,
        pad_shard=True,
    )
    shards = [loader.load([SliceView(head)], rank) for rank in range(tp)]
    for shard in shards:
        assert shard.shape == (per_rank, width)
    full = torch.cat(shards, dim=0)
    assert torch.equal(full[:VOCAB], head)
    assert padded - VOCAB > 0
    assert torch.count_nonzero(full[VOCAB:]) == 0


def test_pad_logits_are_masked():
    """The pad columns of the last shard get the dtype minimum, the rest stay."""
    tp, per_rank = 4, 5
    stub = SimpleNamespace(padded_vocab_size=tp * per_rank, vocab_size=18, rank=3)
    mask = _model.KananaVTextForCausalLM._mask_pad_logits
    logits = torch.randn(2, per_rank, dtype=torch.bfloat16)
    minimum = torch.finfo(torch.bfloat16).min

    # The last rank holds columns 15-19. Columns 18 and 19 are padding.
    for rank in (None, torch.tensor([3], dtype=torch.int32)):
        out = mask(stub, logits, rank)
        assert torch.equal(out[:, :3], logits[:, :3])
        assert torch.all(out[:, 3:] == minimum)
    # The other ranks hold no padding.
    out = mask(stub, logits, torch.tensor([1], dtype=torch.int32))
    assert torch.equal(out, logits)
    # Without padding the logits pass through.
    no_pad = SimpleNamespace(padded_vocab_size=20, vocab_size=20, rank=3)
    assert mask(no_pad, logits, None) is logits
