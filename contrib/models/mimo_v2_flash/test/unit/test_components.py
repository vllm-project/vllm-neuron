# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the MiMo-V2-Flash components against the transformers modules.

The reference is the transformers implementation
(``transformers.models.mimo_v2_flash``). Each test copies the same weights
into the transformers module and into the module of ``src/``, and compares
the outputs. CPU mode runs the PyTorch fallbacks of the NF ops, so these tests
check the model code and its layouts, not the NKI kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mimo_v2_flash/test/unit/test_components.py -v
"""

import dataclasses

import pytest
import torch
from mimo_v2_flash_test_utils import (
    BLOCK_SIZE,
    EMPTY_SLOT_VALUE,
    NUM_BLOCKS,
    TINY_CONFIG,
    make_metadata,
    slots_for,
)
from transformers import MiMoV2FlashConfig as HFConfig
from transformers.models.mimo_v2_flash import modeling_mimo_v2_flash as hf

from _local_src import src_module

attention_mod = src_module("attention")
config_mod = src_module("config")
model_mod = src_module("model")
moe_mod = src_module("moe")

TOL = dict(rtol=1e-4, atol=1e-4)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _cfg(dtype=torch.float32):
    return dataclasses.replace(
        config_mod.MiMoV2FlashConfig.from_configs(TINY_CONFIG), torch_dtype=dtype
    )


def _hf_config():
    cfg = HFConfig(**TINY_CONFIG)
    cfg._attn_implementation = "eager"
    return cfg


def _randomize(module, std=0.05):
    for p in module.parameters():
        p.data.normal_(0.0, std)
    for b in module.buffers():
        if b.is_floating_point() and b.numel() and "inv_freq" not in str(b):
            b.data.normal_(0.0, 0.1)


# ── RoPE and the head slot ──────────────────────────────────────────────


def test_qk_slot_index_layout():
    """The rotary halves go to slot channels 0-31 and 128-159."""
    index = attention_mod.qk_slot_index(192, 64, 256)
    assert index.tolist() == (
        list(range(0, 32))
        + list(range(128, 160))
        + list(range(32, 128))
        + list(range(160, 192))
    )
    with pytest.raises(ValueError):
        attention_mod.qk_slot_index(300, 64, 256)


@pytest.mark.parametrize("layer_type", ["full_attention", "sliding_attention"])
def test_slot_rope_equals_partial_rope(layer_type):
    """A full-slot RoPE with the slot tables equals the transformers partial RoPE."""
    hf_cfg, cfg = _hf_config(), _cfg()
    rope = hf.MiMoV2FlashRotaryEmbedding(hf_cfg)
    t = 37
    pos = torch.arange(t) * 13
    q = torch.randn(1, 3, t, cfg.head_dim)
    k = torch.randn(1, 2, t, cfg.head_dim)
    cos, sin = rope(q, pos[None], layer_type)
    q_ref, k_ref = hf.apply_rotary_pos_emb(q, k, cos, sin)

    slot = attention_mod.padded_head_dim(cfg.head_dim)
    index = attention_mod.qk_slot_index(cfg.head_dim, cfg.rotary_dim, slot)
    theta = cfg.swa_rope_theta if layer_type == "sliding_attention" else cfg.rope_theta
    tables = attention_mod.rope_tables(pos, cfg.rotary_dim, theta, slot, torch.float32)
    half = cfg.rotary_dim // 2
    torch.testing.assert_close(tables[0][:, :half], cos[0, :, :half])
    torch.testing.assert_close(tables[1][:, :half], sin[0, :, :half])

    def slotted(x):  # [1, h, t, d] -> [t, h, slot]
        out = x.new_zeros(t, x.shape[1], slot)
        out[..., index] = x[0].transpose(0, 1)
        return out

    q_out = attention_mod.apply_rope(slotted(q), *tables)
    k_out = attention_mod.apply_rope(slotted(k), *tables)
    torch.testing.assert_close(q_out[..., index], q_ref[0].transpose(0, 1))
    torch.testing.assert_close(k_out[..., index], k_ref[0].transpose(0, 1))
    free = torch.ones(slot, dtype=torch.bool)
    free[index] = False
    assert not q_out[..., free].any()


def test_rmsnorm_matches_hf():
    """RMSNorm gives the transformers bf16 result bit for bit."""
    x = torch.randn(7, 256, dtype=torch.bfloat16) * 3
    ref = hf.MiMoV2FlashRMSNorm(256, eps=1e-5).to(torch.bfloat16)
    ref.weight.data.normal_(1.0, 0.1)
    ours = model_mod.MiMoV2FlashRMSNorm(256, 1e-5, torch.bfloat16)
    ours.weight.data.copy_(ref.weight.data)
    assert torch.equal(ours(x), ref(x))


def test_router_matches_hf():
    """The fp32 sigmoid router selects the transformers experts and weights."""
    hf_cfg = _hf_config()
    ref = hf.MiMoV2FlashTopkRouter(hf_cfg).to(torch.bfloat16)
    ref.weight.data.normal_(0.0, 1.0)
    ref.e_score_correction_bias = torch.randn(hf_cfg.n_routed_experts) * 0.1
    x = torch.randn(9, hf_cfg.hidden_size, dtype=torch.bfloat16)
    _, ref_w, ref_idx = ref(x)
    dense, idx = moe_mod.route_tokens(
        x, ref.weight.data, ref.e_score_correction_bias, 2, True, 1.0
    )
    assert torch.equal(idx.sort(-1).values, ref_idx.sort(-1).values)
    expected = torch.zeros_like(dense).scatter(1, ref_idx, ref_w)
    torch.testing.assert_close(dense, expected, rtol=0, atol=0)


# ── Attention ───────────────────────────────────────────────────────────


def _attention_pair(layer_idx):
    hf_cfg, cfg = _hf_config(), _cfg()
    ref = hf.MiMoV2FlashAttention(hf_cfg, layer_idx).float().eval()
    _randomize(ref)
    attn = attention_mod.MiMoV2FlashAttention(cfg, layer_idx)
    qkv = attention_mod.fuse_qkv_weight(
        ref.q_proj.weight.detach(),
        ref.k_proj.weight.detach(),
        ref.v_proj.weight.detach(),
        attn.heads_per_rank,
        attn.kv_per_rank,
        attn.head_dim,
        attn.v_head_dim,
        attn.rotary_dim,
    )
    sd = {"qkv_proj_weight": qkv, "o_proj_weight": ref.o_proj.weight.detach().t()}
    if ref.sinks is not None:
        sd["sinks"] = ref.sinks.detach()
    attn.load_state_dict({k: v.detach().clone() for k, v in sd.items()})
    shape = (NUM_BLOCKS, attn.kv_per_rank, BLOCK_SIZE, attn.padded_head_dim)
    attn.k_cache = torch.full(shape, EMPTY_SLOT_VALUE)
    attn.v_cache = torch.full(shape, EMPTY_SLOT_VALUE)
    return hf_cfg, cfg, ref, attn


def _hf_attention(hf_cfg, ref, x, pos):
    rope = hf.MiMoV2FlashRotaryEmbedding(hf_cfg)
    cos, sin = rope(x[None], pos[None], ref.layer_type)
    allowed = pos[None, :] <= pos[:, None]
    if ref.sliding_window is not None:
        allowed &= pos[None, :] > pos[:, None] - ref.sliding_window
    mask = torch.zeros(len(pos), len(pos)).masked_fill(~allowed, float("-inf"))
    with torch.no_grad():
        return ref(x[None], (cos, sin), attention_mask=mask[None, None])[0][0]


def _rope(cfg, attn, pos):
    theta = cfg.swa_rope_theta if attn.is_sliding else cfg.rope_theta
    return attention_mod.rope_tables(
        pos, cfg.rotary_dim, theta, attn.padded_head_dim, torch.float32
    )


@pytest.mark.parametrize("layer_idx", [0, 1], ids=["full", "sliding_sinks"])
def test_attention_prefill_decode_matches_hf(layer_idx):
    """Prefill and decode through the paged cache match one transformers forward.

    The sequence (24 tokens) is longer than the window (8) and crosses cache
    block boundaries, so the window mask and the block reads take effect.
    """
    hf_cfg, cfg, ref, attn = _attention_pair(layer_idx)
    prefill, decode = 20, 4
    total = prefill + decode
    x = torch.randn(total, cfg.hidden_size)
    pos = torch.arange(total)
    expected = _hf_attention(hf_cfg, ref, x, pos)

    table = torch.tensor([[3, 7]])
    outs = []
    steps = [(0, prefill)] + [(t, t + 1) for t in range(prefill, total)]
    with torch.no_grad():
        for start, end in steps:
            p = pos[start:end]
            meta = make_metadata(
                layer_idx + 1, table, slots_for(table[0], p, BLOCK_SIZE), end - start
            )
            outs.append(
                attn(x[start:end], p, _rope(cfg, attn, p), meta, end > start + 1)
            )
    torch.testing.assert_close(torch.cat(outs), expected, **TOL)


@pytest.mark.parametrize("layer_idx", [0, 1], ids=["full", "sliding_sinks"])
def test_attention_segmented_prefill_matches_hf(layer_idx):
    """A prefill in two segments reads the first segment from the paged cache."""
    hf_cfg, cfg, ref, attn = _attention_pair(layer_idx)
    first, second = 16, 12
    total = first + second
    x = torch.randn(total, cfg.hidden_size)
    pos = torch.arange(total)
    expected = _hf_attention(hf_cfg, ref, x, pos)

    table = torch.tensor([[5, 2]])
    outs = []
    with torch.no_grad():
        for start, end in ((0, first), (first, total)):
            p = pos[start:end]
            extra = {}
            if start:
                extra = {
                    "kv_segment_size": 2 * BLOCK_SIZE,
                    "cached_seq_len": torch.tensor([[start]], dtype=torch.int32),
                }
            meta = make_metadata(
                layer_idx + 1,
                table,
                slots_for(table[0], p, BLOCK_SIZE),
                end - start,
                **extra,
            )
            outs.append(attn(x[start:end], p, _rope(cfg, attn, p), meta, True))
    torch.testing.assert_close(torch.cat(outs), expected, **TOL)


def test_attention_decode_row_groups_match_one_call(monkeypatch):
    """Decode in row groups (the path for more than 128 rows) gives one call's output.

    ``P_MAX`` of 1 makes the decode call the kernel op once for each row,
    as the kernel path does for a batch above 128 rows.
    """
    _, cfg, _, attn = _attention_pair(1)
    b, prompt = 3, 10
    x = torch.randn(b, prompt + 1, cfg.hidden_size)
    table = torch.tensor([[1, 2], [3, 4], [5, 6]])
    with torch.no_grad():
        for i in range(b):
            p = torch.arange(prompt)
            meta = make_metadata(
                2, table[i : i + 1], slots_for(table[i], p, BLOCK_SIZE), prompt
            )
            attn(x[i, :prompt], p, _rope(cfg, attn, p), meta, True)
        caches = (attn.k_cache.clone(), attn.v_cache.clone())
        pos = torch.full((b,), prompt)
        slots = torch.stack(
            [slots_for(table[i], pos[i : i + 1], BLOCK_SIZE)[0] for i in range(b)]
        )
        meta = make_metadata(2, table, slots, 1)
        rope = _rope(cfg, attn, pos)
        one_call = attn(x[:, prompt], pos, rope, meta, False)
        written = (attn.k_cache.clone(), attn.v_cache.clone())
        attn.k_cache, attn.v_cache = caches
        monkeypatch.setattr(attention_mod, "P_MAX", 1)
        grouped = attn(x[:, prompt], pos, rope, meta, False)
    torch.testing.assert_close(grouped, one_call, rtol=1e-6, atol=1e-6)
    assert torch.equal(attn.k_cache, written[0])
    assert torch.equal(attn.v_cache, written[1])


def test_kv_write_maps_padding_slot_to_null_block():
    """A padding slot (-1) writes the null block 0, not the last block."""
    _, cfg, _, attn = _attention_pair(0)
    k = torch.ones(3, attn.kv_per_rank, attn.padded_head_dim)
    v = 2 * torch.ones_like(k)
    slots = torch.tensor([BLOCK_SIZE * 3 + 1, -1, BLOCK_SIZE * 4])
    attn._write_cache(k, v, slots, BLOCK_SIZE)
    assert torch.equal(attn.k_cache[3, :, 1], k[0])
    assert torch.equal(attn.v_cache[4, :, 0], v[2])
    assert (attn.k_cache[NUM_BLOCKS - 1] == EMPTY_SLOT_VALUE).all()
    assert (attn.v_cache[NUM_BLOCKS - 1] == EMPTY_SLOT_VALUE).all()


def test_decode_block_table_padding():
    """The decode table pads with -1 to a multiple of 256 context tokens."""
    table = torch.tensor([[4, 5, 6]], dtype=torch.int32)
    padded = attention_mod.pad_decode_block_table(table, BLOCK_SIZE)
    assert padded.shape == (1, 16)
    assert padded[0, :3].tolist() == [4, 5, 6]
    assert (padded[0, 3:] == -1).all()
    same = attention_mod.pad_decode_block_table(padded, BLOCK_SIZE)
    assert same is padded


# ── MoE ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_moe_matches_hf(is_prefill):
    """The sigmoid-routed MoE block matches the transformers MoE block."""
    hf_cfg, cfg = _hf_config(), _cfg()
    ref = hf.MiMoV2FlashMoE(hf_cfg).float().eval()
    _randomize(ref)
    moe = moe_mod.MiMoV2FlashMoE(cfg)
    moe.load_state_dict(
        {
            "gate_weight": ref.gate.weight.detach().clone(),
            "e_score_correction_bias": ref.gate.e_score_correction_bias.clone(),
            # transformers gate_up_proj is [E, 2I, H] with the gate first. The
            # NF layout is [E, H, 2, I].
            "gate_up_proj": ref.experts.gate_up_proj.detach()
            .transpose(1, 2)
            .reshape(cfg.n_routed_experts, cfg.hidden_size, 2, -1),
            "down_proj": ref.experts.down_proj.detach().transpose(1, 2),
        }
    )
    x = torch.randn(12, cfg.hidden_size)
    with torch.no_grad():
        out = moe(x, positions=torch.arange(12), is_prefill=is_prefill)
        torch.testing.assert_close(out, ref(x[None])[0], **TOL)
