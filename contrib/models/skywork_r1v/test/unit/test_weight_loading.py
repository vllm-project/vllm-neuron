# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders and checkpoint mappings of Skywork-R1V. CPU only.

These tests check:

1. The fused text QKV bias loader gives each TP 8 rank its 5 Q heads and its
   KV head, and the shards of all ranks give the checkpoint biases back.
2. The padded vision loaders at TP 8, with the 25 real heads of the encoder:
   each rank holds 4 head slots, the 7 pad heads are zero, and the real heads
   of all ranks give the fused QKV weight, the output projection and the QK
   norm weights back.
3. The text mappings name each tensor of the transformers ``Qwen2ForCausalLM``
   (under ``language_model.``) once, and the vision mappings name each
   ``vision_model.*`` and ``mlp1.*`` tensor of a checkpoint once.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/skywork_r1v/test/unit -v
"""

import importlib.util
import pathlib
import sys

import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_skywork_r1v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("skywork_r1v_reference")

TP = 8


def test_text_qkv_bias_shards_tp8():
    """40 Q heads and 8 KV heads: 5 Q heads and 1 KV head on each rank."""
    loaders = _local_src.load("weight_loaders")
    head_dim = 128
    q = torch.arange(40 * head_dim, dtype=torch.float32)
    k = -torch.arange(8 * head_dim, dtype=torch.float32)
    v = 1000 + torch.arange(8 * head_dim, dtype=torch.float32)
    q_size, kv_size = 5 * head_dim, head_dim
    loader = loaders.text_qkv_bias_loader(q_size, kv_size, num_kv_replicas=1)

    shards = [loader.load([q, k, v], rank) for rank in range(TP)]
    for shard in shards:
        assert shard.shape == (q_size + 2 * kv_size,)
    assert torch.equal(torch.cat([s[:q_size] for s in shards]), q)
    assert torch.equal(torch.cat([s[q_size : q_size + kv_size] for s in shards]), k)
    assert torch.equal(torch.cat([s[q_size + kv_size :] for s in shards]), v)

    # With KV replicas (more ranks than KV heads), rank r reads KV head r // 2.
    replicated = loaders.text_qkv_bias_loader(q_size, kv_size, num_kv_replicas=2)
    shard = replicated.load([q, k, v], 3)
    assert torch.equal(shard[q_size : q_size + kv_size], k[kv_size : 2 * kv_size])


def _real_heads(rank: int, heads_per_rank: int, num_heads: int) -> list:
    return [
        h
        for h in range(rank * heads_per_rank, (rank + 1) * heads_per_rank)
        if h < num_heads
    ]


def test_vision_padded_loaders_tp8():
    """25 heads pad to 32 at TP 8. The pad heads are zero."""
    loaders = _local_src.load("weight_loaders")
    num_heads, head_dim = 25, 4
    hidden = num_heads * head_dim
    hpr = 4  # ceil(25 / 8)
    torch.manual_seed(0)
    qkv = torch.randn(3 * hidden, hidden)
    proj = torch.randn(hidden, hidden)
    norm = torch.randn(hidden)

    qkv_loader = loaders.vis_padded_qkv_weight_loader(hpr, head_dim, num_heads, hidden)
    proj_loader = loaders.vis_padded_proj_weight_loader(hpr, head_dim, num_heads)
    norm_loader = loaders.vis_padded_head_vector_loader(hpr, head_dim, num_heads)

    q_rows, k_rows, v_rows, proj_cols, norm_parts = [], [], [], [], []
    pad_heads = 0
    local = hpr * head_dim
    for rank in range(TP):
        w = qkv_loader.load([qkv], rank)  # [hidden, 3 * hpr * head_dim]
        p = proj_loader.load([proj], rank)  # [hpr * head_dim, hidden]
        n = norm_loader.load([norm], rank)  # [hpr * head_dim]
        assert w.shape == (hidden, 3 * local)
        assert p.shape == (local, hidden)
        assert n.shape == (local,)
        real = _real_heads(rank, hpr, num_heads)
        for slot in range(hpr):
            cols = slice(slot * head_dim, (slot + 1) * head_dim)
            if slot < len(real):
                q_rows.append(w[:, cols].T)
                k_rows.append(
                    w[:, local + slot * head_dim : local + (slot + 1) * head_dim].T
                )
                v_rows.append(
                    w[
                        :,
                        2 * local + slot * head_dim : 2 * local + (slot + 1) * head_dim,
                    ].T
                )
                proj_cols.append(p[cols].T)
                norm_parts.append(n[cols])
            else:
                pad_heads += 1
                for block in range(3):
                    start = block * local + slot * head_dim
                    assert torch.all(w[:, start : start + head_dim] == 0)
                assert torch.all(p[cols] == 0)
                assert torch.all(n[cols] == 0)

    assert pad_heads == 32 - num_heads
    assert torch.equal(torch.cat(q_rows), qkv[:hidden])
    assert torch.equal(torch.cat(k_rows), qkv[hidden : 2 * hidden])
    assert torch.equal(torch.cat(v_rows), qkv[2 * hidden :])
    assert torch.equal(torch.cat(proj_cols, dim=1), proj)
    assert torch.equal(torch.cat(norm_parts), norm)


def _mapped_keys(mappings: dict) -> list[str]:
    keys = []
    for value in mappings.values():
        keys.extend(value if isinstance(value, list) else [value])
    return keys


def test_text_mappings_cover_transformers_qwen2():
    """The text mappings name each Qwen2ForCausalLM tensor exactly once."""
    from transformers import Qwen2ForCausalLM

    model_module = _local_src.load("model")
    llm_config = dict(_reference.TINY_TEXT_CONFIG)
    with torch.device("meta"):
        hf = Qwen2ForCausalLM(_reference.qwen2_config(llm_config))
    expected = {f"language_model.{name}" for name in hf.state_dict()}

    mappings = model_module.SkyworkR1VChatModel.build_text_weight_mappings(
        llm_config["num_hidden_layers"], tie_word_embeddings=False
    )
    keys = _mapped_keys(mappings)
    assert len(keys) == len(set(keys)), "A checkpoint tensor is mapped twice"
    assert set(keys) == expected

    tied = model_module.SkyworkR1VChatModel.build_text_weight_mappings(
        1, tie_word_embeddings=True
    )
    assert tied["lm_head.weight"] == "language_model.model.embed_tokens.weight"


def test_vision_mappings_cover_checkpoint_keys():
    """The vision mappings name each vision_model.* and mlp1.* tensor once."""
    vision = _local_src.load("vision_encoder")
    v = _reference.TINY_VISION_CONFIG
    mappings = vision.SkyworkR1VVisionModel.build_weight_mappings(
        v["num_hidden_layers"], v["qk_normalization"]
    )
    keys = _mapped_keys(mappings)
    assert len(keys) == len(set(keys))
    expected = {
        k
        for k in _reference.tiny_state()
        if k.startswith((_reference.VISION_PREFIX, _reference.PROJECTOR_PREFIX))
    }
    assert set(keys) == expected
