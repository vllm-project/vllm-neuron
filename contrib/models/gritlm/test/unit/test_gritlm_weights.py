# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GritLM-7B weight layout tests at TP 8 (CPU only, no checkpoint).

The tests use the TP 8 sharding of the integration test and the serve
example in README.md: 4 query heads, 1 KV head (no replication), 1792 MLP
columns and 4000 vocabulary rows on each rank. They replace the TP groups
with stubs, so they do not start a process group and they do not need a
Neuron device. The model is built on the meta device from the pinned
``config.json``.

1. Key coverage: the parameters of the full 32-layer model refer to each
   tensor of the transformers ``MistralForCausalLM`` state dict (the tensor
   names of the checkpoint) once, and to no other key.
2. Shapes: each TP 8 parameter has the per-rank shape of the 7B geometry.
3. Transforms: the loaders of the fused QKV, O, gate, up, down, embedding and
   LM head parameters of TP ranks 0, 3 and 7 give the same tensor as an
   independent slice of random full-size tensors of layer 0.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/gritlm/test/unit/test_gritlm_weights.py -v
"""

import pytest
import torch

from _local_src import src_module
from gritlm_test_utils import PINNED_CONFIG, FakeSafeSlice, hf_config, stub_tp

TP = 8
NUM_LAYERS = 32
HIDDEN = 4096
HEAD_DIM = 128
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
INTERMEDIATE = 14336
VOCAB = 32000
Q_PER_RANK = NUM_Q_HEADS * HEAD_DIM // TP  # 512: 4 heads
KV_PER_RANK = NUM_KV_HEADS * HEAD_DIM // TP  # 128: 1 head
I_PER_RANK = INTERMEDIATE // TP  # 1792
V_PER_RANK = VOCAB // TP  # 4000


def _config():
    return src_module("config").GritLMConfig.from_configs(dict(PINNED_CONFIG), None)


def _build_meta_model(config, rank: int):
    model_cls = src_module("model").GritLMForCausalLM
    with stub_tp(TP, rank), torch.device("meta"):
        return model_cls(config)


def _mappings(config) -> dict:
    return src_module("model").GritLMForCausalLM.checkpoint_mappings(
        config.num_hidden_layers, config.tie_word_embeddings
    )


def test_checkpoint_key_coverage():
    """The model refers to each checkpoint tensor once, and to no other key."""
    from transformers import MistralForCausalLM

    config = _config()
    model = _build_meta_model(config, 0)
    mappings = _mappings(config)

    referenced: list[str] = []
    for name, _ in model.named_parameters():
        keys = mappings.get(name, name)
        referenced.extend(keys if isinstance(keys, list) else [keys])

    with torch.device("meta"):
        hf_model = MistralForCausalLM(hf_config())
    checkpoint_keys = set(hf_model.state_dict())
    # 9 tensors per layer, the embedding, the final norm and the LM head.
    assert len(checkpoint_keys) == NUM_LAYERS * 9 + 3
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
    """Each TP 8 parameter has the per-rank shape of the 7B geometry."""
    model = _build_meta_model(_config(), 7)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert len(shapes) == NUM_LAYERS * 7 + 3
    expected = {
        "model.embed_tokens.weight": (V_PER_RANK, HIDDEN),
        "lm_head.weight": (V_PER_RANK, HIDDEN),
        "model.norm.weight": (HIDDEN,),
    }
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}"
        expected.update(
            {
                f"{p}.self_attn.qkv_proj_weight": (
                    HIDDEN,
                    Q_PER_RANK + 2 * KV_PER_RANK,
                ),
                f"{p}.self_attn.o_proj_weight": (Q_PER_RANK, HIDDEN),
                f"{p}.mlp.gate_proj_weight": (HIDDEN, I_PER_RANK),
                f"{p}.mlp.up_proj_weight": (HIDDEN, I_PER_RANK),
                f"{p}.mlp.down_proj_weight": (I_PER_RANK, HIDDEN),
                f"{p}.input_layernorm.weight": (HIDDEN,),
                f"{p}.post_attention_layernorm.weight": (HIDDEN,),
            }
        )
    assert shapes == expected
    attn = model.model.layers[0].self_attn
    assert attn.num_attention_heads_per_rank == 4
    assert attn.num_key_value_heads_per_rank == 1
    assert attn.num_kv_replicas == 1
    # Full-attention KV spec: one KV head of 128 per rank on every layer.
    spec = model.get_kv_spec()
    assert len(spec.layers) == NUM_LAYERS
    for layer in spec.layers:
        assert (layer.num_kv_heads, layer.head_size) == (1, HEAD_DIM)
        assert layer.sliding_window_size is None


_LAYER0 = "model.layers.0"
_SOURCE_SHAPES = {
    f"{_LAYER0}.self_attn.q_proj.weight": (NUM_Q_HEADS * HEAD_DIM, HIDDEN),
    f"{_LAYER0}.self_attn.k_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    f"{_LAYER0}.self_attn.v_proj.weight": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    f"{_LAYER0}.self_attn.o_proj.weight": (HIDDEN, NUM_Q_HEADS * HEAD_DIM),
    f"{_LAYER0}.mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
    f"{_LAYER0}.mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
    f"{_LAYER0}.mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
    "model.embed_tokens.weight": (VOCAB, HIDDEN),
    "lm_head.weight": (VOCAB, HIDDEN),
}


@pytest.fixture(scope="module")
def source_tensors():
    """Random full-size tensors of layer 0, the embedding and the LM head."""
    generator = torch.Generator().manual_seed(42)
    return {
        name: torch.randn(*shape, generator=generator, dtype=torch.bfloat16)
        for name, shape in _SOURCE_SHAPES.items()
    }


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_tp8_transforms_match_slices(source_tensors, rank: int):
    """The rank shards are equal to an independent slice of the full tensors."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    config = _config()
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
