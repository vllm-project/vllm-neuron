# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping and padded loaders of the InternVL contrib model. CPU only.

These tests check:

1. The weight mapping of the 24-layer text decoder names every
   ``language_model.*`` tensor of the pinned checkpoint exactly once, with the
   shapes of a 14-head, 2-KV-head decoder, and names no vision tower or
   projector tensor. The tensor names and shapes come from the safetensors
   headers, without a download of the weights.
2. A config with ``tie_word_embeddings`` maps the head to the embedding.
3. The padded QKV, QKV bias and O loaders give, for each rank at TP 1 and
   TP 2, the slices of an independent reference, with zero padded heads and
   zero hidden pad.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/internvl/test/unit -v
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
    name = "contrib_internvl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("internvl_reference")
_model = _local_src.load("model")
_loaders = _local_src.load("weight_loaders")

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 896, 64, 14, 2


def test_mapping_covers_the_checkpoint_text_tensors():
    """Each language_model tensor is mapped once. No vision tensor is mapped."""
    shapes = _reference.checkpoint_tensor_shapes()
    mappings = _model.InternVLTextForCausalLM.build_weight_mappings(24, False)

    mapped = []
    for keys in mappings.values():
        mapped += keys if isinstance(keys, list) else [keys]
    assert len(mapped) == len(set(mapped))
    text_keys = {k for k in shapes if k.startswith("language_model.")}
    assert set(mapped) == text_keys
    other = set(shapes) - text_keys
    assert other and all(k.startswith(_reference.HF_VISION_PREFIXES) for k in other)

    layer = "language_model.model.layers.0"
    assert shapes[f"{layer}.self_attn.q_proj.weight"] == (Q_HEADS * HEAD_DIM, HIDDEN)
    assert shapes[f"{layer}.self_attn.k_proj.weight"] == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert shapes[f"{layer}.self_attn.q_proj.bias"] == (Q_HEADS * HEAD_DIM,)
    assert shapes[f"{layer}.self_attn.o_proj.weight"] == (HIDDEN, Q_HEADS * HEAD_DIM)
    assert f"{layer}.self_attn.o_proj.bias" not in shapes
    assert shapes[f"{layer}.mlp.gate_proj.weight"] == (4864, HIDDEN)
    assert shapes[_reference.HF_LM_HEAD_KEY] == (151674, HIDDEN)
    assert shapes["language_model.model.embed_tokens.weight"] == (151674, HIDDEN)


def test_tied_head_maps_to_embedding():
    """With tie_word_embeddings the head loads the embedding tensor."""
    untied = _model.InternVLTextForCausalLM.build_weight_mappings(2, False)
    tied = _model.InternVLTextForCausalLM.build_weight_mappings(2, True)
    assert untied["lm_head.weight"] == _reference.HF_LM_HEAD_KEY
    assert tied["lm_head.weight"] == "language_model.model.embed_tokens.weight"
    assert {k: v for k, v in tied.items() if k != "lm_head.weight"} == {
        k: v for k, v in untied.items() if k != "lm_head.weight"
    }


def _per_rank(tp: int):
    """Return the per-rank head counts of the loaders at ``tp``."""
    q = Q_HEADS // tp
    q_padded = q + q % 2
    kv = max(1, KV_HEADS // tp)
    replicas = max(1, tp // KV_HEADS)
    return q, q_padded, kv, replicas


@pytest.mark.parametrize("tp", [1, 2])
def test_padded_attention_loaders_match_reference(tp):
    """The QKV, bias and O shards equal the reference slices with zero padding."""
    torch.manual_seed(0)
    q_w = torch.randn(Q_HEADS * HEAD_DIM, HIDDEN)
    k_w = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN)
    v_w = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN)
    q_b = torch.randn(Q_HEADS * HEAD_DIM)
    k_b = torch.randn(KV_HEADS * HEAD_DIM)
    v_b = torch.randn(KV_HEADS * HEAD_DIM)
    o_w = torch.randn(HIDDEN, Q_HEADS * HEAD_DIM)
    padded_hidden = 1024
    q, q_padded, kv, replicas = _per_rank(tp)

    qkv_loader = _loaders.padded_qkv_weight_loader(
        q, q_padded, kv, HEAD_DIM, replicas, hidden_size_padded=padded_hidden
    )
    bias_loader = _loaders.padded_qkv_bias_loader(q, q_padded, kv, HEAD_DIM, replicas)
    o_loader = _loaders.padded_o_proj_weight_loader(
        q, q_padded, HEAD_DIM, hidden_size_padded=padded_hidden
    )
    qs, qps, kvs = q * HEAD_DIM, q_padded * HEAD_DIM, kv * HEAD_DIM
    for rank in range(tp):
        kv_rank = rank // replicas
        q_rows = slice(rank * qs, (rank + 1) * qs)
        kv_rows = slice(kv_rank * kvs, (kv_rank + 1) * kvs)

        w = qkv_loader.load([q_w, k_w, v_w], rank)
        assert w.shape == (padded_hidden, qps + 2 * kvs)
        assert torch.count_nonzero(w[HIDDEN:]) == 0
        assert torch.equal(w[:HIDDEN, :qs], q_w[q_rows].T)
        assert torch.count_nonzero(w[:, qs:qps]) == 0
        assert torch.equal(w[:HIDDEN, qps : qps + kvs], k_w[kv_rows].T)
        assert torch.equal(w[:HIDDEN, qps + kvs :], v_w[kv_rows].T)

        b = bias_loader.load([q_b, k_b, v_b], rank)
        assert b.shape == (qps + 2 * kvs,)
        assert torch.equal(b[:qs], q_b[q_rows])
        assert torch.count_nonzero(b[qs:qps]) == 0
        assert torch.equal(b[qps : qps + kvs], k_b[kv_rows])
        assert torch.equal(b[qps + kvs :], v_b[kv_rows])

        o = o_loader.load([o_w], rank)
        assert o.shape == (qps, padded_hidden)
        assert torch.equal(o[:qs, :HIDDEN], o_w[:, q_rows].T)
        assert torch.count_nonzero(o[qs:]) == 0
        assert torch.count_nonzero(o[:, HIDDEN:]) == 0


def test_pad_rows_rejects_a_smaller_size():
    with pytest.raises(ValueError, match="smaller than the tensor size"):
        _loaders._pad_rows(torch.ones(4, 2), 3)
