# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the DeepSeek-V4-Flash components.

- The FP8 and FP4 dequantization of ``src/weights.py`` gives the same values
  as the HuggingFace ``Fp8Dequantize`` routine.
- The rank layout at TP 64 (the tested TP) places each of the 64 heads, each
  routed expert and each ``wo_a`` / ``wo_b`` block on exactly one rank.
- The weight loaders reconstruct the tiny checkpoint from its TP 4 shards.
- The sink attention NKI kernel and the clamped shared-expert MLP kernel, run
  in the NKI simulator, match their torch paths. The shapes use the head size
  512 of the checkpoint, and the shared expert runs at a prefill token count
  (TKG mode above 128 tokens, where the clamps are active).
- The KV-cache write sends a padding slot (-1) to the null block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/deepseek_v4_flash/test/unit/test_components.py -v
"""

import os

import pytest
import torch

from _local_src import src_module
from dsv4f_test_utils import (
    FLASH_CONFIG,
    TINY_CONFIG,
    tiny_state,
    write_tiny_checkpoint,
)

TP = 64


@pytest.fixture
def nki_simulator(monkeypatch):
    """Run the NKI kernels in the simulator on the CPU."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_dsv4f")))


def _cfg(raw: dict):
    return src_module("config").DeepseekV4FlashConfig.from_configs(raw)


# -- Dequantization ----------------------------------------------------------


def test_dequant_matches_hf_routine():
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    weights = src_module("weights")
    hf = Fp8Dequantize(None)._dequantize_one
    state = tiny_state(TINY_CONFIG)
    for key in ("layers.1.attn.wq_b", "layers.2.ffn.shared_experts.w2"):
        q, s = state[f"{key}.weight"], state[f"{key}.scale"]
        ours = weights.dequant_fp8_block(q, s)
        assert torch.equal(ours, hf(q, s, torch.bfloat16)), key
        rows = slice(128, 256)
        part = weights.dequant_fp8_block(q[rows], s[1:2], row0=128)
        assert torch.equal(part, ours[rows]), key
    for key in ("layers.3.ffn.experts.5.w1", "layers.0.ffn.experts.2.w2"):
        q, s = state[f"{key}.weight"], state[f"{key}.scale"]
        ours = weights.dequant_fp4(q, s)
        assert ours.shape == (q.shape[0], 2 * q.shape[1])
        assert torch.equal(ours, hf(q, s, torch.bfloat16)), key


# -- Rank layout at the tested TP --------------------------------------------


def test_tp64_layout_covers_heads_experts_and_output_blocks():
    weights = src_module("weights")
    cfg = _cfg(FLASH_CONFIG)
    d, o_rank = cfg.head_dim, cfg.o_lora_rank
    heads, experts = [], []
    wo_a = torch.zeros(
        cfg.o_groups * o_rank, cfg.num_attention_heads // cfg.o_groups * d
    )
    wo_b = torch.zeros(cfg.o_groups * o_rank)
    for rank in range(TP):
        lay = weights.AttnLayout.make(rank, TP, cfg.num_attention_heads, cfg.o_groups)
        assert lay.heads == [rank] and lay.groups == [rank // 8]
        heads += lay.heads
        experts += weights.local_experts(rank, TP, cfg.n_routed_experts)
        _, boxes = weights.wo_a_tiles(lay, d, o_rank)
        for r0, r1, c0, c1 in boxes:
            wo_a[r0:r1, c0:c1] += 1
        _, boxes = weights.wo_b_tiles(lay, o_rank)
        for _, _, c0, c1 in boxes:
            wo_b[c0:c1] += 1
    assert heads == list(range(64))
    assert sorted(experts) == list(range(256))
    # Each wo_a element sits on one rank. Each wo_b column block sits on the
    # 8 ranks of its group, which sum different head contributions.
    assert torch.equal(wo_a, torch.ones_like(wo_a))
    assert torch.equal(wo_b, torch.full_like(wo_b, 8.0))


# -- Weight loaders at TP 4 ----------------------------------------------------


def _load(module, mappings, path, rank):
    """Load ``module`` with its weight loaders and return the loaded tensors."""
    import json

    from safetensors import safe_open

    from vllm_neuron.utils.weight_loader import get_weight_loader

    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        files = json.load(f)["weight_map"]
    out = {}
    for name, param in module.named_parameters():
        keys = mappings[name]
        keys = [keys] if isinstance(keys, str) else keys
        handles = {
            fn: safe_open(os.path.join(path, fn), framework="pt")
            for fn in {files[k] for k in keys}
        }
        slices = [handles[files[k]].get_slice(k) for k in keys]
        out[name] = get_weight_loader(param).load(slices, rank)
        assert out[name].shape == param.shape, name
    return out


def test_loaders_reconstruct_tp4_shards(tiny_dir):
    attention = src_module("attention")
    moe = src_module("moe")
    mappings_mod = src_module("mappings")
    weights = src_module("weights")
    cfg = _cfg(TINY_CONFIG)
    state = tiny_state(TINY_CONFIG)
    layer, ws, d = 1, 4, cfg.head_dim
    wq_b, wo_a_cols, experts, shared = [], {}, {}, []
    for rank in range(ws):
        m = mappings_mod.layer_mappings(cfg, layer, rank, ws)
        prefix = f"model.layers.{layer}."
        attn = attention.DeepseekV4Attention(cfg, layer, rank, ws)
        attn_maps = {
            k.removeprefix(prefix + "attn."): v
            for k, v in m.items()
            if k.startswith(prefix + "attn.")
        }
        got = _load(attn, attn_maps, tiny_dir, rank)
        wq_b.append(got["wq_b_weight"])
        lay = attn.layout
        wo_a_cols[rank] = (lay, got["wo_a_weight"])
        ffn = moe.DeepseekV4MoE(cfg, layer, rank, ws)
        ffn_maps = {
            k.removeprefix(prefix + "ffn."): v
            for k, v in m.items()
            if k.startswith(prefix + "ffn.")
        }
        got = _load(ffn, ffn_maps, tiny_dir, rank)
        for i, e in enumerate(ffn.experts):
            experts[e] = (got["gate_up_weight"][i], got["down_weight"][i])
        shared.append(got["shared_w1"][:, : ffn.shared_inter])

    def full(key):
        return weights.dequant_fp8_block(state[f"{key}.weight"], state[f"{key}.scale"])

    p = f"layers.{layer}"
    # wq_b: the kernel layout [in, out] of each rank's heads, in rank order.
    assert torch.equal(torch.cat(wq_b, dim=1), full(f"{p}.attn.wq_b").t())
    # wo_a: each rank holds the columns of its head in its group.
    wo_a = full(f"{p}.attn.wo_a")
    for rank, (lay, got) in wo_a_cols.items():
        (g,) = lay.groups
        cols = slice(lay.head_in_group0 * d, (lay.head_in_group0 + 1) * d)
        rows = slice(g * cfg.o_lora_rank, (g + 1) * cfg.o_lora_rank)
        assert torch.equal(got[0], wo_a[rows, cols].t()), rank
    # Routed experts: every expert, in the gate-up [H, 2, I] and down [I, H] layouts.
    assert sorted(experts) == list(range(cfg.n_routed_experts))
    for e, (gate_up, down) in experts.items():
        x = f"{p}.ffn.experts.{e}"
        w1 = weights.dequant_fp4(state[f"{x}.w1.weight"], state[f"{x}.w1.scale"])
        w3 = weights.dequant_fp4(state[f"{x}.w3.weight"], state[f"{x}.w3.scale"])
        w2 = weights.dequant_fp4(state[f"{x}.w2.weight"], state[f"{x}.w2.scale"])
        assert torch.equal(gate_up[:, 0], w1.t()) and torch.equal(gate_up[:, 1], w3.t())
        assert torch.equal(down, w2.t())
    # Shared expert: the intermediate slices of the ranks, without the zero pad.
    assert torch.equal(torch.cat(shared, dim=1), full(f"{p}.ffn.shared_experts.w1").t())


# -- Kernels in the NKI simulator --------------------------------------------


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_sink_attention_kernel_matches_torch(nki_simulator, monkeypatch, phase):
    sa = src_module("sink_attention")
    calls = []
    kernel_impl = sa._kernel_impl
    monkeypatch.setattr(
        sa, "_kernel_impl", lambda *a: calls.append(1) or kernel_impl(*a)
    )
    gen = torch.Generator().manual_seed(0)
    d, heads = 512, 1
    if phase == "prefill":
        n, n_keys = 160, 200
        keys = torch.randn(n_keys, d, generator=gen).to(torch.bfloat16)
        allowed = torch.rand(n, n_keys, generator=gen) < 0.5
    else:
        n, n_keys = 2, 300
        keys = torch.randn(n, n_keys, d, generator=gen).to(torch.bfloat16)
        allowed = torch.arange(n_keys).view(1, -1) < torch.tensor([[17], [300]])
    q = torch.randn(n, heads, d, generator=gen).to(torch.bfloat16)
    sink = torch.randn(heads, generator=gen)
    allowed[:, 0] = True
    assert sa.kernel_refusal(q, keys) == ""
    want = sa.torch_sink_attention(q, keys, allowed, sink, d**-0.5).float()
    got = sa.sink_attention(q, keys, allowed, sink, d**-0.5).float()
    assert calls == [1], "sink_attention did not call the NKI kernel"
    assert got.shape == (n, heads, d)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_shared_expert_kernel_applies_clamps(nki_simulator):
    dense = src_module("dense")
    gen = torch.Generator().manual_seed(0)
    t, h, i, limit = 256, 512, 128, 10.0
    x = torch.randn(t, h, generator=gen).to(torch.bfloat16)
    gate_w = (torch.randn(h, i, generator=gen) * 0.5).to(torch.bfloat16)
    up_w = (torch.randn(h, i, generator=gen) * 0.5).to(torch.bfloat16)
    down_w = (torch.randn(i, h, generator=gen) * 0.05).to(torch.bfloat16)
    gate = x.float() @ gate_w.float()
    assert (gate > limit).any(), "the inputs must reach the clamp"
    assert dense.shared_expert_uses_kernel(x, gate_w)
    got = dense.shared_expert(x, gate_w, up_w, down_w, limit).float()
    up = (x.float() @ up_w.float()).clamp(-limit, limit)
    want = (torch.nn.functional.silu(gate.clamp(max=limit)) * up) @ down_w.float()
    # BF16 activations and output: allow 2% of the output scale.
    err = (got - want).abs().max().item()
    assert err <= 0.02 * want.abs().max().item(), err
    # Without the clamps the output is far from the kernel result.
    unclamped = (
        torch.nn.functional.silu(gate) * (x.float() @ up_w.float())
    ) @ down_w.float()
    assert (got - unclamped).abs().max().item() > 10 * err


# -- KV cache write ------------------------------------------------------------


def test_kv_write_sends_padding_slots_to_null_block():
    attention = src_module("attention")
    cfg = _cfg(TINY_CONFIG)
    attn = attention.DeepseekV4Attention(cfg, 1, 0, 1)
    num_blocks, block = 4, 8
    width = attention.KV_HEAD_SIZE
    attn.k_cache = torch.zeros(num_blocks, 1, block, width, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(num_blocks, 1, block, width, dtype=torch.bfloat16)
    k_row = torch.ones(3, width, dtype=torch.bfloat16)
    v_row = 2 * torch.ones(3, width, dtype=torch.bfloat16)
    slots = torch.tensor([block * 3 + 5, -1, -1])
    attn._write_cache(k_row, v_row, {"slot_mapping": slots, "block_size": block})
    assert torch.equal(attn.k_cache[3, 0, 5], k_row[0])
    assert torch.equal(attn.v_cache[3, 0, 5], v_row[0])
    # The padding rows land in the null block 0 only.
    written = attn.k_cache.abs().sum(dim=(1, 3)) > 0
    assert written[3].sum() == 1
    assert not written[1:3].any()
    assert written[0].sum() == 1
