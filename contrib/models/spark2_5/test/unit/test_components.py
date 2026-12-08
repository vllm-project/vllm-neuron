# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the Spark2.5 components against the independent reference.

One attention layer of each type (sliding window and full) runs a prefill and
a decode step through the paged KV cache, on CPU with the torch paths of the
NF APIs, at TP 1. The test compares the outputs and the cached K/V with
``spark2_5_reference.py``. The block tables are scrambled, the prefill is
padded with ``PAD_SLOT_ID`` (-1) slots, and the decode of the sliding layer
reads a block table that is trimmed to the window, as the model runner gives
it.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/spark2_5/test/unit/test_components.py -v
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

import spark2_5_reference as reference
import spark2_5_test_utils as utils
from _local_src import SRC_PACKAGE_NAME, src_module

BLOCK_SIZE = 32
NUM_BLOCKS = 12
# Prompt lengths of the two sequences of the decode batch. The window of the
# tiny config is 32 tokens, so both prompts are past it.
PROMPT_LENS = (100, 45)
# Scrambled block tables. Block 0 is the null block, and block 11 holds a
# sentinel that a -1 slot would overwrite (-1 wraps to the last block).
BLOCK_TABLES = ([5, 2, 7, 1], [9, 4, 3, 6])
SENTINEL_BLOCK = NUM_BLOCKS - 1
SENTINEL = 7.0
# Bound on the error of a layer output against the reference in the same
# dtype, relative to the largest absolute value of the reference output.
REL_TOL = 0.02


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@contextlib.contextmanager
def _tp1():
    group = MagicMock()
    group.world_size = 1
    group.rank_in_group = 0
    with patch(f"{SRC_PACKAGE_NAME}.model.get_tp_group", return_value=group):
        yield


def _config():
    return src_module("config").Spark2_5Config.from_configs(dict(utils.TINY_CONFIG))


def _reference_cfg():
    cfg = dict(utils.TINY_CONFIG)
    rope = {}
    for layer_type, params in cfg["rope_parameters"].items():
        rope[layer_type] = (
            int(cfg["head_dim"] * params["partial_rotary_factor"]),
            float(params["rope_theta"]),
        )
    return SimpleNamespace(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        layer_types=cfg["layer_types"],
        sliding_window=cfg["sliding_window"],
        rope=rope,
    )


def _layer_weights(layer_idx: int) -> dict[str, torch.Tensor]:
    shapes = utils.checkpoint_shapes(utils.TINY_CONFIG)
    weights = {}
    for name, shape in shapes.items():
        if name.startswith(f"model.layers.{layer_idx}.self_attn."):
            scale = 4.0 if name.endswith("g_proj.weight") else 1.0
            weights[name] = (scale * torch.randn(shape) / shape[-1] ** 0.5).to(
                torch.bfloat16
            )
    return weights


def _build_attention(layer_idx: int, weights: dict[str, torch.Tensor]):
    """Return a TP 1 ``Spark2_5Attention`` with ``weights`` and a fresh cache."""
    model_module = src_module("model")
    prefix = f"model.layers.{layer_idx}.self_attn"
    with _tp1():
        attn = model_module.Spark2_5Attention(_config(), layer_idx=layer_idx)
    gate = weights[f"{prefix}.g_proj.weight"].T
    padded_gate = torch.zeros(attn.hidden_size, model_module.GATE_PROJ_PADDED_COLS)
    padded_gate[:, : gate.shape[1]] = gate
    attn.qkv_proj_weight.data = weights[f"{prefix}.q_k_v_proj.weight"].T.contiguous()
    attn.g_proj_weight.data = padded_gate.to(torch.bfloat16)
    attn.o_proj_weight.data = weights[f"{prefix}.out_proj.weight"].T.contiguous()
    shape = (NUM_BLOCKS, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.k_cache[SENTINEL_BLOCK] = SENTINEL
    attn.v_cache[SENTINEL_BLOCK] = SENTINEL
    return attn


def _slots(table: list[int], positions: torch.Tensor) -> torch.Tensor:
    blocks = torch.tensor(table)[positions // BLOCK_SIZE]
    return blocks * BLOCK_SIZE + positions % BLOCK_SIZE


def _rope(attn, positions: torch.Tensor):
    model_module = src_module("model")
    config = _config()
    layer_type = config.layer_type(attn.layer_idx)
    return model_module.compute_rope_cos_sin(
        positions,
        config.get_rope_dim(layer_type),
        config.get_rope_theta(layer_type),
    )


def _meta(attn, **fields):
    meta = {"block_size": BLOCK_SIZE, "decode_token_threshold": 1, **fields}
    return {f"layers.{attn.layer_idx}.self_attn": meta}


def _prefill(attn, hidden: torch.Tensor, table: list[int], padded_len: int):
    """Prefill ``hidden`` ``[P, H]``, padded to ``padded_len`` with -1 slots."""
    P = hidden.shape[0]
    positions = torch.arange(padded_len)
    slots = _slots(table, torch.arange(P))
    slots = torch.cat([slots, torch.full((padded_len - P,), -1)])
    x = torch.cat([hidden, torch.zeros(padded_len - P, hidden.shape[1])]).to(
        torch.bfloat16
    )
    meta = _meta(attn, max_query_len=padded_len, slot_mapping=slots)
    out = attn.forward_prefill(x, positions, _rope(attn, positions), meta)
    return out[:P].float()


def _decode(attn, hidden: torch.Tensor, positions: list[int], tables, offsets):
    """Decode one token for each row. ``tables`` are the (maybe trimmed) tables."""
    pos = torch.tensor(positions)
    slots = torch.stack(
        [_slots(full, p.view(1))[0] for full, p in zip(BLOCK_TABLES, pos)]
    )
    width = max(len(t) for t in tables)
    table = torch.tensor(
        [t + [0] * (width - len(t)) for t in tables], dtype=torch.int32
    )
    fields = {"max_query_len": 1, "slot_mapping": slots, "block_table_tensor": table}
    if offsets is not None:
        fields["swa_kv_pos_offset"] = torch.tensor(offsets)
    out = attn.forward_decode(
        hidden.to(torch.bfloat16), pos, _rope(attn, pos), _meta(attn, **fields)
    )
    return out.float()


def _reference_layer(layer_idx: int, weights, hidden: torch.Tensor):
    """Reference attention output and post-RoPE K, V of one sequence ``[T, H]``."""
    ref = reference.Spark2_5Reference(_reference_cfg(), weights, torch.bfloat16)
    x = hidden.to(torch.bfloat16).unsqueeze(0)
    out, (k, v) = ref._attention(layer_idx, x, torch.arange(hidden.shape[0]), None)
    return out[0].float(), k[0], v[0]


def _assert_close(got: torch.Tensor, want: torch.Tensor, what: str):
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= REL_TOL * scale, (
        f"{what}: max error {err:.5f} is more than {REL_TOL} x {scale:.4f}."
    )


def _swa_trim(table: list[int], position: int, window: int):
    """Trim a block table to the window, as the model runner does for an SWA layer.

    Returns the trimmed table and ``swa_kv_pos_offset`` (start_block * block_size).
    """
    start_block = max(0, position - window + 1) // BLOCK_SIZE
    return table[start_block:], start_block * BLOCK_SIZE


@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding", "full"])
def test_prefill_and_batched_decode_match_reference(layer_idx):
    """Prefill each sequence, then decode both in one batch, against the reference."""
    weights = _layer_weights(layer_idx)
    attn = _build_attention(layer_idx, weights)
    window = utils.TINY_SLIDING_WINDOW
    sliding = layer_idx % 4 != 3
    assert (attn.sliding_window == window) is sliding

    H = attn.hidden_size
    seqs = [torch.randn(n + 1, H) for n in PROMPT_LENS]
    refs = [_reference_layer(layer_idx, weights, s) for s in seqs]

    for seq, table, (ref_out, _, _), n in zip(seqs, BLOCK_TABLES, refs, PROMPT_LENS):
        got = _prefill(attn, seq[:n], table, padded_len=128)
        _assert_close(got, ref_out[:n], f"prefill of {n} tokens")

    # The -1 slots of the padded prefill went to the null block.
    assert torch.all(attn.k_cache[SENTINEL_BLOCK] == SENTINEL)
    assert torch.all(attn.v_cache[SENTINEL_BLOCK] == SENTINEL)

    positions = list(PROMPT_LENS)
    if sliding:
        trimmed = [_swa_trim(t, p, window) for t, p in zip(BLOCK_TABLES, positions)]
        tables = [t for t, _ in trimmed]
        offsets = [o for _, o in trimmed]
        assert offsets[0] > 0, "The first row must read a trimmed table."
    else:
        tables, offsets = [list(t) for t in BLOCK_TABLES], None
    hidden = torch.stack([s[n] for s, n in zip(seqs, PROMPT_LENS)])
    got = _decode(attn, hidden, positions, tables, offsets)
    for row, ((ref_out, ref_k, ref_v), n) in enumerate(zip(refs, PROMPT_LENS)):
        _assert_close(got[row], ref_out[n], f"decode row {row} at position {n}")
        # The decode step wrote the post-RoPE K and the V of the new token.
        slot = _slots(BLOCK_TABLES[row], torch.tensor([n]))[0]
        block, offset = divmod(slot.item(), BLOCK_SIZE)
        _assert_close(
            attn.k_cache[block, :, offset].float(), ref_k[:, n].float(), "cached K"
        )
        _assert_close(
            attn.v_cache[block, :, offset].float(), ref_v[:, n].float(), "cached V"
        )


def test_sliding_decode_ignores_keys_outside_the_window():
    """Changing the cached K/V before the window does not change a sliding decode."""
    layer_idx = 0
    weights = _layer_weights(layer_idx)
    attn = _build_attention(layer_idx, weights)
    n = PROMPT_LENS[0]
    seq = torch.randn(n + 1, attn.hidden_size)
    _prefill(attn, seq[:n], BLOCK_TABLES[0], padded_len=128)

    def decode():
        cache = (attn.k_cache.clone(), attn.v_cache.clone())
        out = _decode(attn, seq[n : n + 1], [n], [list(BLOCK_TABLES[0])], [0])
        attn.k_cache, attn.v_cache = cache
        return out

    before = decode()
    # Overwrite the first block (positions 0 to 31), far before the window.
    attn.k_cache[BLOCK_TABLES[0][0]] = 50.0
    attn.v_cache[BLOCK_TABLES[0][0]] = 50.0
    torch.testing.assert_close(decode(), before, rtol=0, atol=0)


def test_apply_partial_rotary_matches_reference():
    model_module = src_module("model")
    x = torch.randn(3, 7, 256)
    positions = torch.arange(7) + 1000
    cos, sin = model_module.compute_rope_cos_sin(positions, 64, 5e6)
    ref_cos, ref_sin = reference._rope_cos_sin(positions, 64, 5e6)
    torch.testing.assert_close(cos, ref_cos)
    got = model_module.apply_partial_rotary(x, cos, sin)
    want = reference._apply_rope(x.unsqueeze(0), ref_cos, ref_sin)[0]
    torch.testing.assert_close(got, want)
    # Only the first 64 dimensions rotate.
    torch.testing.assert_close(got[..., 64:], x[..., 64:], rtol=0, atol=0)


def test_rms_norm_matches_reference():
    model_module = src_module("model")
    norm = model_module.Spark2_5RMSNorm(256, 1e-6, torch.bfloat16)
    norm.weight.data = (1.0 + 0.1 * torch.randn(256)).to(torch.bfloat16)
    x = torch.randn(5, 256)
    torch.testing.assert_close(
        norm(x), reference._rms_norm(x, norm.weight, 1e-6), rtol=0, atol=0
    )
    assert norm(x).dtype == torch.float32


def test_mlp_matches_reference_with_prefill_chunks():
    """The chunked prefill MLP and the decode MLP give the reference result."""
    config = src_module("config").Spark2_5Config.from_configs(
        dict(utils.TINY_CONFIG, intermediate_size=10240, hidden_size=128)
    )
    with _tp1():
        mlp = src_module("model").Spark2_5MLP(config)
    assert mlp.num_prefill_chunks == 4
    gate = (torch.randn(10240, 128) / 128**0.5).to(torch.bfloat16)
    up = (torch.randn(10240, 128) / 128**0.5).to(torch.bfloat16)
    down = (torch.randn(128, 10240) / 10240**0.5).to(torch.bfloat16)
    mlp.gate_proj_weight.data = gate.T.contiguous()
    mlp.up_proj_weight.data = up.T.contiguous()
    mlp.down_proj_weight.data = down.T.contiguous()
    x = torch.randn(16, 128).to(torch.bfloat16)
    want = F.linear(F.gelu(F.linear(x, gate)) * F.linear(x, up), down).float()
    for is_prefill in (True, False):
        _assert_close(mlp(x, is_prefill=is_prefill), want, f"MLP {is_prefill=}")


@pytest.mark.parametrize("size, chunks", [(4096, 1), (5120, 2), (2560, 1), (10240, 4)])
def test_mlp_intermediate_chunks(size, chunks):
    assert src_module("model").mlp_intermediate_chunks(size) == chunks
