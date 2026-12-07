# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping and loaders of the HyperCLOVAX-SEED-Vision text decoder. CPU only.

1. ``test_mapping_covers_the_checkpoint_text_tensors``: against the tensor
   names and shapes of the pinned checkpoint (the local snapshot of
   ``HCX_VISION_CHECKPOINT_DIR``, or the safetensors headers on the
   HuggingFace Hub, without a download of the weights), the mappings name each
   ``language_model.*`` tensor once and no vision tower, projector or
   ``image_newline`` tensor. The checkpoint has no ``lm_head`` tensor, and the
   head maps to the token embedding.
2. ``test_attention_loaders_match_reference``: at the head geometry of the
   checkpoint (24 Q heads, 8 KV heads, head_dim 128, hidden size 3072), the
   fused QKV and O loaders give each rank the slices of its heads, at TP 1, 2,
   4 and 8.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/hyperclovax_vision/test/unit -v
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
    name = "contrib_hyperclovax_vision_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("hcx_reference")
_model = _local_src.load("model")

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 3072, 128, 24, 8
NUM_LAYERS, INTERMEDIATE, VOCAB = 32, 7168, 110592


def test_mapping_covers_the_checkpoint_text_tensors():
    """Each language_model tensor is mapped once. No vision tensor is mapped."""
    shapes = _reference.checkpoint_tensor_shapes()
    mappings = _model.HCXTextForCausalLM.build_weight_mappings(NUM_LAYERS)

    mapped = []
    for name, keys in mappings.items():
        # The tied head reads the embedding tensor a second time.
        if name == "lm_head.weight":
            continue
        mapped += keys if isinstance(keys, list) else [keys]
    assert len(mapped) == len(set(mapped))
    text_keys = {k for k in shapes if k.startswith("language_model.")}
    assert set(mapped) == text_keys
    assert len(text_keys) == NUM_LAYERS * 9 + 2
    other = set(shapes) - text_keys
    assert other and all(k.startswith(_reference.HF_VISION_PREFIXES) for k in other)

    embed = f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    assert mappings["lm_head.weight"] == embed
    assert not any("lm_head" in k for k in shapes)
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


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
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
    # The same arguments as HCXAttention.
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
