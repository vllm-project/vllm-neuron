# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint mapping and weight loader tests of MiniMax-M3. CPU only.

1. At TP 64, the parameter-to-checkpoint map covers every text tensor of the
   pinned checkpoint's weight index except the sparse attention indexer, maps
   no vision tensor, and places each routed expert on exactly one rank.
2. The weight loaders rebuild the checkpoint tensors from the TP 8 shards of a
   seeded tiny checkpoint in the same layout: the fused and permuted QKV with
   the zero padding head, the padded o_proj, the (1 + weight) QK norm gammas,
   the fused expert layout, the exact fp32 router split and the fp32 bias.

The weight index comes from ``MINIMAX_M3_CHECKPOINT_DIR`` or from the
Hugging Face Hub at the pinned revision. No weight shard of the real
checkpoint is read.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m3/test/unit/test_loading.py -v
"""

from collections import Counter

import pytest
import torch
from minimax_m3_test_utils import (
    TEXT_PREFIX,
    TinyDims,
    current_tp_group,
    read_checkpoint,
    read_config_json,
    read_weight_map,
    run_ranks,
    tiny_config_dict,
    write_tiny_checkpoint,
)

from vllm_neuron import envs

from _local_src import src_module

config_mod = src_module("config")
layers = src_module("layers")
moe_mod = src_module("moe")
model_mod = src_module("model")

DEVICE_TP = 64
INDEXER_SUFFIXES = (
    "self_attn.index_q_proj.weight",
    "self_attn.index_k_proj.weight",
    "self_attn.index_q_norm.weight",
    "self_attn.index_k_norm.weight",
)
DIMS = TinyDims()
TP = 8


def _mapped_keys(config, rank: int, tp: int) -> list[str]:
    keys = []
    for value in model_mod.build_checkpoint_mappings(config, rank, tp).values():
        keys.extend(value if isinstance(value, list) else [value])
    return keys


@pytest.fixture(scope="module")
def checkpoint_config():
    return config_mod.MiniMaxM3Config.from_configs(read_config_json())


def test_mappings_cover_every_text_tensor_of_the_checkpoint(checkpoint_config):
    """At TP 64, every text tensor is mapped, except the sparse attention indexer."""
    weight_map = read_weight_map()
    mapped = set()
    for rank in range(DEVICE_TP):
        mapped.update(_mapped_keys(checkpoint_config, rank, DEVICE_TP))
    assert mapped <= set(weight_map), sorted(mapped - set(weight_map))[:10]
    text = {k for k in weight_map if k.startswith("language_model.")}
    assert mapped <= text, "a vision tensor is mapped"
    unmapped = text - mapped
    assert unmapped and all(k.endswith(INDEXER_SUFFIXES) for k in unmapped), sorted(
        k for k in unmapped if not k.endswith(INDEXER_SUFFIXES)
    )[:10]
    # The indexer is on the 57 sparse attention layers only.
    assert len(unmapped) == 57 * len(INDEXER_SUFFIXES)


def test_each_expert_is_on_exactly_one_rank(checkpoint_config):
    counts = Counter()
    for rank in range(DEVICE_TP):
        for key in _mapped_keys(checkpoint_config, rank, DEVICE_TP):
            if ".experts." in key and "shared_experts" not in key:
                counts[key] += 1
    expected = {
        f"{TEXT_PREFIX}layers.{i}.block_sparse_moe.experts.{e}.{w}.weight"
        for i, moe in enumerate(checkpoint_config.moe_layers)
        if moe
        for e in range(checkpoint_config.num_local_experts)
        for w in ("w1", "w2", "w3")
    }
    assert set(counts) == expected
    assert set(counts.values()) == {1}
    # Rank 17 holds experts 34 and 35 of each MoE layer.
    rank17 = _mapped_keys(checkpoint_config, 17, DEVICE_TP)
    experts = {
        int(k.split(".")[6]) for k in rank17 if ".experts." in k and "shared" not in k
    }
    assert experts == {34, 35}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    return write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_minimax_m3_load")), DIMS, 1
    )


@pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")
def test_tp8_shards_rebuild_the_checkpoint(checkpoint, monkeypatch):
    """The TP 8 shards of every loaded parameter rebuild the checkpoint tensors."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    for module in (layers, moe_mod, model_mod):
        monkeypatch.setattr(module, "get_tp_group", current_tp_group)
    cfg = config_mod.MiniMaxM3Config.from_configs(tiny_config_dict(DIMS))
    ckpt = read_checkpoint(checkpoint)
    d, layer = DIMS.head_dim, 1
    perm = layers.rope_channel_permutation(d, DIMS.rotary_dim)

    def run(rank):
        attn = layers.MiniMaxM3Attention(cfg, layer)
        ffn = moe_mod.MiniMaxM3FeedForward(cfg, layer)
        out = {}
        full = model_mod.build_checkpoint_mappings(cfg, rank, TP)
        for prefix, module in (("self_attn", attn), ("ffn", ffn)):
            start = f"model.layers.{layer}.{prefix}."
            maps = {k[len(start) :]: v for k, v in full.items() if k.startswith(start)}
            state = (
                SafetensorsCheckpoint(checkpoint)
                .load_sharded(rank, TP, module, maps, torch.device("cpu"))
                .state_dict
            )
            assert set(state) == set(dict(module.named_parameters()))
            out[prefix] = state
        return out

    shards = run_ranks(run, TP)
    a = f"{TEXT_PREFIX}layers.{layer}.self_attn."
    q = ckpt[a + "q_proj.weight"].view(DIMS.num_attention_heads, d, -1)
    k = ckpt[a + "k_proj.weight"].view(DIMS.num_key_value_heads, d, -1)
    v = ckpt[a + "v_proj.weight"].view(DIMS.num_key_value_heads, d, -1)
    o = ckpt[a + "o_proj.weight"]
    for rank, shard in enumerate(shards):
        s = shard["self_attn"]
        kv = rank // (TP // DIMS.num_key_value_heads)
        # [H, q (real head, zero head) | k | v], with the RoPE permutation on q and k.
        qkv = s["qkv_proj_weight"]
        assert qkv.shape == (DIMS.hidden_size, 4 * d)
        torch.testing.assert_close(qkv[:, :d], q[rank][perm].T, rtol=0, atol=0)
        assert not qkv[:, d : 2 * d].any()
        torch.testing.assert_close(qkv[:, 2 * d : 3 * d], k[kv][perm].T, rtol=0, atol=0)
        torch.testing.assert_close(qkv[:, 3 * d :], v[kv].T, rtol=0, atol=0)
        torch.testing.assert_close(
            s["o_proj_weight"][:d], o[:, rank * d : (rank + 1) * d].T, rtol=0, atol=0
        )
        assert not s["o_proj_weight"][d:].any()
        for name in ("q", "k"):
            gamma = 1.0 + ckpt[a + f"{name}_norm.weight"].float()
            torch.testing.assert_close(
                s[f"{name}_norm_gamma"], gamma[perm].to(torch.bfloat16), rtol=0, atol=0
            )

    m = f"{TEXT_PREFIX}layers.{layer}.block_sparse_moe."
    per_rank = DIMS.num_local_experts // TP
    for rank, shard in enumerate(shards):
        f = shard["ffn"]
        split = f["block_sparse_moe.gate.weight_split"].float()
        assert torch.equal((split[0] + split[1]) + split[2], ckpt[m + "gate.weight"])
        bias = f["block_sparse_moe.gate.e_score_correction_bias"]
        assert bias.dtype == torch.float32
        assert torch.equal(bias, ckpt[m + "e_score_correction_bias"])
        gate_up = f["block_sparse_moe.experts.gate_up_proj_weight"]
        down = f["block_sparse_moe.experts.down_proj_weight"]
        for j in range(per_rank):
            e = rank * per_rank + j
            x = f"{m}experts.{e}."
            assert torch.equal(gate_up[j, :, 0], ckpt[x + "w1.weight"].T)
            assert torch.equal(gate_up[j, :, 1], ckpt[x + "w3.weight"].T)
            assert torch.equal(down[j], ckpt[x + "w2.weight"].T)
        inter = DIMS.shared_intermediate_size // TP
        cols = slice(rank * inter, (rank + 1) * inter)
        for proj in ("gate", "up"):
            assert torch.equal(
                f[f"block_sparse_moe.shared_experts.{proj}_proj_weight"],
                ckpt[f"{m}shared_experts.{proj}_proj.weight"][cols].T,
            )
        assert torch.equal(
            f["block_sparse_moe.shared_experts.down_proj_weight"],
            ckpt[f"{m}shared_experts.down_proj.weight"][:, cols].T,
        )
