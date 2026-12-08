# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping and loaders of the Molmo2 text decoder. CPU only.

1. ``test_mapping_covers_the_checkpoint_text_tensors``: against the tensor
   names and shapes of the pinned checkpoint (the local snapshot of
   ``MOLMO2_CHECKPOINT_DIR``, or the safetensors headers on the HuggingFace
   Hub, without a download of the weights), the mappings name each text tensor
   (``model.transformer.*`` and ``lm_head.weight``) and no vision tensor.
   ``ff_proj`` is the one tensor that two parameters read. The reference
   loader of the tests uses each text tensor once.
2. ``test_attention_loaders_match_reference``: at the head geometry of the
   checkpoint (32 Q heads, 8 KV heads, head_dim 128, hidden size 4096), the
   fused ``att_proj`` loader and the O loader give each rank the slices of
   its heads, at TP 1, 2, 4, 8 and 16. Above TP 8, ranks share a KV head.
3. ``test_ff_proj_loaders_split_up_and_gate``: the up and gate loaders take
   the first and the second half of ``ff_proj``, sharded on the intermediate
   dimension.
4. ``test_concat_embedding_loader``: the embedding loader gives each rank its
   rows of ``cat[embedding, new_embedding]``, also for a shard that crosses
   the boundary of the two parts, and zero rows past the end of the table.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo2/test/unit -v
"""

import importlib.util
import math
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
    name = "contrib_molmo2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo2_reference")
_model = _local_src.load("model")
_loaders = _local_src.load("weight_loaders")

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
NUM_LAYERS, INTERMEDIATE, VOCAB, EXTRA_VOCAB = 36, 12288, 151936, 128


def test_mapping_covers_the_checkpoint_text_tensors():
    """Each text tensor is mapped. No vision tensor is mapped."""
    shapes = _reference.checkpoint_tensor_shapes()
    mappings = _model.Molmo2TextForCausalLM.build_weight_mappings(NUM_LAYERS)

    mapped = []
    for keys in mappings.values():
        mapped += keys if isinstance(keys, list) else [keys]
    # ff_proj holds the up and the gate projection, so two parameters read it.
    ff_proj = {k for k in mapped if k.endswith(".mlp.ff_proj.weight")}
    assert len(ff_proj) == NUM_LAYERS
    assert len(mapped) == len(set(mapped)) + NUM_LAYERS
    text_keys = {k for k in shapes if k.startswith(_reference.text_tensor_prefixes())}
    assert set(mapped) == text_keys
    assert len(text_keys) == NUM_LAYERS * 8 + 4
    other = set(shapes) - text_keys
    assert other and all(k.startswith(_reference.HF_VISION_PREFIXES) for k in other)

    p = _reference.HF_TEXT_PREFIX
    assert mappings["lm_head.weight"] == _reference.HF_LM_HEAD
    assert shapes[_reference.HF_LM_HEAD] == (VOCAB, HIDDEN)
    assert shapes[f"{p}.wte.embedding"] == (VOCAB, HIDDEN)
    assert shapes[f"{p}.wte.new_embedding"] == (EXTRA_VOCAB, HIDDEN)
    assert shapes[f"{p}.ln_f.weight"] == (HIDDEN,)

    layer = f"{p}.blocks.0"
    assert shapes[f"{layer}.self_attn.att_proj.weight"] == (
        (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM,
        HIDDEN,
    )
    assert f"{layer}.self_attn.att_proj.bias" not in shapes
    assert shapes[f"{layer}.self_attn.attn_out.weight"] == (HIDDEN, Q_HEADS * HEAD_DIM)
    assert shapes[f"{layer}.self_attn.q_norm.weight"] == (HEAD_DIM,)
    assert shapes[f"{layer}.self_attn.k_norm.weight"] == (HEAD_DIM,)
    assert shapes[f"{layer}.mlp.ff_proj.weight"] == (2 * INTERMEDIATE, HIDDEN)
    assert shapes[f"{layer}.mlp.ff_out.weight"] == (HIDDEN, INTERMEDIATE)


def test_reference_remap_uses_each_text_tensor_once():
    """The HF reference maps every text tensor of the checkpoint layout."""
    shapes = _reference.checkpoint_tensor_shapes()
    text_config = _reference.read_config_json()["text_config"]
    tensors = {
        k: torch.empty(0) if len(v) == 1 else torch.empty(v[0], 0)
        for k, v in shapes.items()
        if k.startswith(_reference.text_tensor_prefixes())
    }
    state = _reference.remap_text_tensors(tensors, text_config)
    # embed, norm and lm_head, then 11 tensors in each layer.
    assert len(state) == 3 + 11 * NUM_LAYERS
    q, kv = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    assert state["model.layers.0.self_attn.q_proj.weight"].shape[0] == q
    assert state["model.layers.0.self_attn.k_proj.weight"].shape[0] == kv
    assert state["model.layers.0.self_attn.v_proj.weight"].shape[0] == kv
    assert state["model.layers.0.mlp.up_proj.weight"].shape[0] == INTERMEDIATE
    assert state["model.layers.0.mlp.gate_proj.weight"].shape[0] == INTERMEDIATE
    assert state["model.embed_tokens.weight"].shape[0] == VOCAB + EXTRA_VOCAB


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_attention_loaders_match_reference(tp):
    """The fused QKV and the O shards equal the reference slices of each rank."""
    from vllm_neuron.utils.weight_loader import SliceView, sharding_weight_loader

    hidden = 256  # A narrow input dimension keeps the test small.
    torch.manual_seed(0)
    q_w = torch.randn(Q_HEADS * HEAD_DIM, hidden)
    k_w = torch.randn(KV_HEADS * HEAD_DIM, hidden)
    v_w = torch.randn(KV_HEADS * HEAD_DIM, hidden)
    att_proj = torch.cat([q_w, k_w, v_w], dim=0)
    o_w = torch.randn(hidden, Q_HEADS * HEAD_DIM)

    q_heads = Q_HEADS // tp
    kv_heads = max(1, KV_HEADS // tp)
    replicas = max(1, tp // KV_HEADS)
    qs, kvs = q_heads * HEAD_DIM, kv_heads * HEAD_DIM
    # The same arguments as Molmo2Attention.
    qkv_loader = _loaders.fused_att_proj_weight_loader(
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        q_heads_per_rank=q_heads,
        kv_heads_per_rank=kv_heads,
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
        w = qkv_loader.load([SliceView(att_proj)], rank)
        assert w.shape == (hidden, qs + 2 * kvs)
        assert torch.equal(w[:, :qs], q_w[q_rows].T)
        assert torch.equal(w[:, qs : qs + kvs], k_w[kv_rows].T)
        assert torch.equal(w[:, qs + kvs :], v_w[kv_rows].T)

        o = o_loader.load([SliceView(o_w)], rank)
        assert o.shape == (qs, hidden)
        assert torch.equal(o, o_w[:, q_rows].T)


@pytest.mark.parametrize("tp", [1, 4, 16])
def test_ff_proj_loaders_split_up_and_gate(tp):
    """Up is the first half of ff_proj and gate the second, sharded per rank."""
    from vllm_neuron.utils.weight_loader import SliceView

    hidden = 64
    torch.manual_seed(0)
    up = torch.randn(INTERMEDIATE, hidden)
    gate = torch.randn(INTERMEDIATE, hidden)
    ff_proj = torch.cat([up, gate], dim=0)
    per_rank = INTERMEDIATE // tp
    up_loader = _loaders.ff_proj_half_weight_loader(INTERMEDIATE, per_rank, half=0)
    gate_loader = _loaders.ff_proj_half_weight_loader(INTERMEDIATE, per_rank, half=1)
    for rank in range(tp):
        rows = slice(rank * per_rank, (rank + 1) * per_rank)
        assert torch.equal(up_loader.load([SliceView(ff_proj)], rank), up[rows].T)
        assert torch.equal(gate_loader.load([SliceView(ff_proj)], rank), gate[rows].T)
    with pytest.raises(ValueError, match="half must be 0"):
        _loaders.ff_proj_half_weight_loader(INTERMEDIATE, per_rank, half=2)


@pytest.mark.parametrize(
    "parts, tp",
    [
        ((VOCAB, EXTRA_VOCAB), 16),  # Molmo2-8B: 9504 rows per rank, no padding
        ((VOCAB, EXTRA_VOCAB), 8),
        ((2048, 16), 4),  # The tiny checkpoint of the CPU test
        ((10, 3), 4),  # 4 rows per rank: rank 2 crosses the boundary, rank 3 pads
    ],
)
def test_concat_embedding_loader(parts, tp):
    """Each rank gets its rows of cat[embedding, new_embedding], then zeros."""
    from vllm_neuron.utils.weight_loader import SliceView

    width = 4
    torch.manual_seed(0)
    base = torch.randn(parts[0], width)
    extra = torch.randn(parts[1], width)
    table = torch.cat([base, extra], dim=0)
    rows = sum(parts)
    per_rank = math.ceil(rows / tp)
    loader = _loaders.concat_vocab_weight_loader(list(parts), per_rank)
    shards = [loader.load([SliceView(base), SliceView(extra)], r) for r in range(tp)]
    for shard in shards:
        assert shard.shape == (per_rank, width)
    full = torch.cat(shards, dim=0)
    assert torch.equal(full[:rows], table)
    assert torch.count_nonzero(full[rows:]) == 0
    with pytest.raises(ValueError, match="The embedding has 2 parts"):
        loader.load([SliceView(base)], 0)
