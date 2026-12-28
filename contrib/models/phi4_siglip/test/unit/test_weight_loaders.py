# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight sharding of the fused Phi-3 projections. CPU only.

The checkpoint stores ``qkv_proj.weight`` as ``[q_all | k_all | v_all]`` and
``gate_up_proj.weight`` as ``[gate_all | up_all]`` on the rows. The tests check
that the per-rank shards of ``src/weight_loaders.py`` put back together give the
checkpoint tensors, at the geometry of the 15B checkpoint and the tested TP 2,
and that the parameter-to-key map of the model covers the text keys of the
checkpoint once each.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi4_siglip/test/unit/test_weight_loaders.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_phi4_siglip_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("phi4_siglip_test_utils")

# The geometry of the 15B checkpoint, with a small hidden size to keep the
# tensors small. The loaders slice only the rows.
NUM_Q_HEADS = 40
NUM_KV_HEADS = 10
HEAD_DIM = 128
INTERMEDIATE = 17920
HIDDEN = 64
TP = 2


def _transform(loader):
    """Return the per-rank ``load(slices, rank)`` of a ``SafetensorsWeightLoader``."""
    return loader.load


def test_qkv_shards_reconstruct_checkpoint():
    """The Q, K and V row slices of every rank put back together give the weight."""
    loaders = _local_src.load("weight_loaders")
    q_rows, kv_rows = NUM_Q_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
    weight = torch.randn(q_rows + 2 * kv_rows, HIDDEN)
    transform = _transform(
        loaders.phi3_qkv_weight_loader(NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, TP)
    )

    shards = [transform([weight], rank) for rank in range(TP)]
    q_rank, kv_rank = q_rows // TP, kv_rows // TP
    for shard in shards:
        # [H, (Nq + 2 * Nkv) * D / TP], laid out as q | k | v of the rank.
        assert shard.shape == (HIDDEN, q_rank + 2 * kv_rank)
    q = torch.cat([s.T[:q_rank] for s in shards])
    k = torch.cat([s.T[q_rank : q_rank + kv_rank] for s in shards])
    v = torch.cat([s.T[q_rank + kv_rank :] for s in shards])
    torch.testing.assert_close(torch.cat([q, k, v]), weight, rtol=0, atol=0)


def test_gate_up_shards_reconstruct_checkpoint():
    """The gate and up shards of every rank put back together give the weight."""
    loaders = _local_src.load("weight_loaders")
    weight = torch.randn(2 * INTERMEDIATE, HIDDEN)
    gate = _transform(loaders.phi3_gate_up_weight_loader(INTERMEDIATE, TP, "gate"))
    up = _transform(loaders.phi3_gate_up_weight_loader(INTERMEDIATE, TP, "up"))

    gate_shards = [gate([weight], rank) for rank in range(TP)]
    up_shards = [up([weight], rank) for rank in range(TP)]
    for shard in gate_shards + up_shards:
        assert shard.shape == (HIDDEN, INTERMEDIATE // TP)
    rebuilt = torch.cat(
        [torch.cat(gate_shards, dim=1).T, torch.cat(up_shards, dim=1).T]
    )
    torch.testing.assert_close(rebuilt, weight, rtol=0, atol=0)


def test_loaders_reject_degrees_that_do_not_divide():
    """A TP degree that does not divide the heads or the MLP is refused."""
    loaders = _local_src.load("weight_loaders")
    with pytest.raises(ValueError, match="do not divide"):
        loaders.phi3_qkv_weight_loader(NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, 4)
    with pytest.raises(ValueError, match="does not divide"):
        loaders.phi3_gate_up_weight_loader(INTERMEDIATE, 3, "gate")
    with pytest.raises(ValueError, match="not known"):
        loaders.phi3_gate_up_weight_loader(INTERMEDIATE, TP, "down")


def test_weight_mappings_cover_text_keys():
    """Each text key of the checkpoint layout has one model parameter or two.

    ``gate_up_proj.weight`` feeds both the gate and the up parameter. The
    vision tower and projector keys have no parameter.
    """
    model_cls = _local_src.load("model").Phi4ForCausalLMV
    layers = _utils.PINNED_CONFIG["num_hidden_layers"]
    mappings = model_cls.build_weight_mappings(layers)

    per_layer = (
        "self_attn.qkv_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_up_proj.weight",
        "mlp.down_proj.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
    )
    expected = {f"model.layers.{i}.{k}" for i in range(layers) for k in per_layer}
    expected |= {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    assert set(mappings.values()) == expected
    # 7 parameters per layer (gate and up share one key) and 3 outside them.
    assert len(mappings) == 7 * layers + 3
    assert not any(k.startswith(_utils.VISION_PREFIXES) for k in mappings.values())
