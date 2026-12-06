# SPDX-License-Identifier: Apache-2.0
"""Tests of attention_decode_ragged (decode attention over the real context of each row).

Without NKI_SIMULATOR=1 the tests check the item layout, the merge, the kernel selection and the torch path. With
NKI_SIMULATOR=1 and VLLM_NEURON_CPU_MODE=1 both ragged kernels (K transposed on the Tensor Engine, decode_ragged.py,
and K transposed by DMA, decode_ragged_kt.py) run in the NKI simulator, against a float64 reference and against the
attention_tkg kernel:
    NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 VLLM_NEURON_CPU_MODE=1 \
        pytest test/vllm_neuron/functional/attention/test_attention_decode_ragged.py
"""

import functools
import os

import pytest
import torch

from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.functional.attention.attention_decode_block_kv import (
    attention_decode_block_kv,
)
from vllm_neuron.functional.attention import attention_decode_ragged as adr
from vllm_neuron.functional.attention.attention_decode_ragged import (
    ITEM_BLOCKS,
    attention_decode_ragged,
    attention_decode_ragged_from_layouts,
    can_use_attention_decode_ragged,
    merge_ragged_partials,
    ragged_items,
)

SIM = os.environ.get("NKI_SIMULATOR") == "1"


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    # Each test compiles the ops at new shapes. Without a reset, the shapes of all tests of the file count toward
    # the recompile limit of one code object, and fullgraph=True turns that limit into an error.
    torch._dynamo.reset()
    yield


H, D, BL = 3, 256, 64
ITEM_TOKENS = ITEM_BLOCKS * BL


def _inputs(lens, nb, seed=0):
    """Return the op inputs for rows with `lens` cached tokens and a table of nb blocks.

    Each row gets its own blocks (only the blocks that it uses). The new token of a row is in the cache at its
    position, as the model writes it. Spikes test the ends of the context: a key with a high score at the last
    cached token (it must count) and at the token after the new token (it must not count).
    """
    gen = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    B = len(lens)
    need = [
        (n + BL) // BL if n > 0 else 0 for n in lens
    ]  # the block of the new token too
    num_blocks = sum(need) + 1
    perm = 1 + torch.randperm(
        num_blocks - 1, generator=gen
    )  # block 0 is the null block
    table = torch.full((B, nb), -1, dtype=torch.int32)
    o = 0
    for b, k in enumerate(need):
        table[b, :k] = perm[o : o + k].to(torch.int32)
        o += k
    q = torch.randn(B, H, D, generator=gen).to(bf)
    k_new = torch.randn(B, D, generator=gen).to(bf)
    v_new = torch.randn(B, D, generator=gen).to(bf)
    k_cache = torch.randn(num_blocks, 1, BL, D, generator=gen).to(bf)
    v_cache = torch.randn(num_blocks, 1, BL, D, generator=gen).to(bf)
    positions = torch.tensor(lens, dtype=torch.int64)

    def at(b, p):
        return int(table[b, p // BL]), p % BL

    for b, p in enumerate(lens):
        if p == 0:
            continue
        # A key of 0.4 q (head 0) gives a score of about 0.4 * |q|^2 / 16 = 6 for head 0.
        spike = (q[b, 0].float() * 0.4).to(bf)
        blk, t = at(b, p - 1)
        k_cache[blk, 0, t] = spike
        v_cache[blk, 0, t] = 4.0
        if p + 1 < need[b] * BL:
            blk, t = at(b, p + 1)
            k_cache[blk, 0, t] = spike
            v_cache[blk, 0, t] = -4.0
        blk, t = at(b, p)
        k_cache[blk, 0, t] = k_new[b]
        v_cache[blk, 0, t] = v_new[b]
    return q, k_new, v_new, k_cache, v_cache, table, positions


def _reference(q, k_cache, v_cache, table, positions):
    """float64 attention of each row over its cache positions 0 to positions[b] (the new token included)."""
    B = q.shape[0]
    out = torch.zeros(B, H * D, dtype=torch.float64)
    for b in range(B):
        n = int(positions[b]) + 1
        ids = table[b].clamp_min(0).long()[: (n + BL - 1) // BL]
        k = k_cache[ids, 0].reshape(-1, D)[:n].double()
        v = v_cache[ids, 0].reshape(-1, D)[:n].double()
        s = (q[b].double() * D**-0.5) @ k.t()
        out[b] = (torch.softmax(s, dim=-1) @ v).reshape(-1)
    return out


def _rel_rms(x, ref):
    x, ref = x.double(), ref.double()
    return float((x - ref).norm() / ref.norm())


def _compiled(fn):
    return torch.compile(fn, backend=get_compile_backend_name(), fullgraph=True)


def _loop_records(it, items_per_iter):
    """The records of each program in the order of the kernel loops (main loop, then the smaller loops)."""
    meta, trips = it["meta"], it["trips"][0].tolist()
    U = items_per_iter
    NJ = meta.shape[1] // U - 1
    out = []
    for g in range(meta.shape[0]):
        recs = [meta[g, r] for r in range(trips[0] * U)]
        off = NJ * U
        for li in range(1, len(trips)):
            n = U >> li
            if trips[li]:
                recs += [meta[g, off + u] for u in range(n)]
            off += n
        out.append(recs)
    return out


@pytest.mark.parametrize("grid", (1, 2))
@pytest.mark.parametrize("items_per_iter", (1, 2, 4, 8))
def test_ragged_items_give_each_item_to_one_loop_iteration(items_per_iter, grid):
    for seed in range(40):
        gen = torch.Generator().manual_seed(seed)
        B = int(torch.randint(1, 17, (1,), generator=gen))
        nb = int(torch.randint(1, 700, (1,), generator=gen))
        pos = torch.randint(0, nb * BL, (B,), generator=gen)
        pos[torch.rand(B, generator=gen) < 0.3] = 0  # padded rows
        table = torch.randint(1, 1000, (B, nb), generator=gen).to(torch.int32)
        it = ragged_items(table, pos, BL, H, grid, items_per_iter)
        NF = it["valid"].shape[1]
        per_prog = _loop_records(it, items_per_iter)
        total = sum((int(p) + ITEM_TOKENS - 1) // ITEM_TOKENS for p in pos)
        # All programs run the same number of items, the fewest that hold all items.
        assert {len(r) for r in per_prog} == {(total + grid - 1) // grid}
        seen = []
        for recs in per_prog:
            for rec in recs:
                offset, q_col, nval, slot = rec.tolist()
                if nval == 0:  # an empty item writes the extra slot and reads no block
                    assert slot == B * NF and offset == B * NF * ITEM_BLOCKS
                    continue
                b, f = divmod(slot, NF)
                assert q_col == b * H and offset == slot * ITEM_BLOCKS
                assert nval == int(pos[b]) - f * ITEM_TOKENS
                seen.append(slot)
        assert len(seen) == total and len(set(seen)) == total
        assert int(it["valid"].sum()) == total
        assert torch.all(it["table"][B * NF * ITEM_BLOCKS :] == -1)


def test_ragged_items_mark_blocks_without_cached_tokens():
    table = torch.tensor([[3, 5, 7, 0], [2, 4, 6, 8]], dtype=torch.int32)
    it = ragged_items(table, torch.tensor([70, 0]), BL, H, 2, 2)
    t = it["table"].reshape(-1)
    # Row 0: blocks 0 and 1 hold tokens 0 to 127 and the position is 70; block 2 starts at 128.
    assert t[:4].tolist() == [3, 5, -1, -1] and torch.all(t[4:ITEM_BLOCKS] == -1)
    # Row 1 is a padded row (position 0): it has no item and no block.
    assert torch.all(t[ITEM_BLOCKS:] == -1)
    assert it["valid"].tolist() == [[True], [False]]
    assert it["trips"].tolist() == [[0, 1]]


def _merge_valid(B, NF):
    """The valid slots of a merge test: a few rows with 2, 1 and 0 items, or random items for each row."""
    if (B, NF) == (3, 4):
        return torch.tensor(
            [[True, True, False, False], [True, False, False, False], [False] * 4]
        )
    n = torch.randint(0, NF + 1, (B,))
    return torch.arange(NF).reshape(1, NF) < n.reshape(B, 1)


# (8, 16) takes the one-pass form of the merge (B * NF >= 128), (3, 4) the slices form.
@pytest.mark.parametrize("B,NF", [(3, 4), (8, 16)])
def test_merge_gives_the_softmax_of_the_items_and_the_new_token(B, NF):
    torch.manual_seed(0)
    n_tok = 50
    scores = torch.randn(B, NF, H, n_tok, dtype=torch.float64) * 3
    values = torch.randn(B, NF, n_tok, D, dtype=torch.float64)
    valid = _merge_valid(B, NF)
    s_new = torch.randn(B, H, dtype=torch.float64)
    v_new = torch.randn(B, D, dtype=torch.float64)
    m = scores.amax(-1)
    p = torch.exp(scores - m.unsqueeze(-1))
    part = torch.cat(
        [
            torch.einsum("bfht,bftd->bfhd", p, values),
            m.unsqueeze(-1),
            p.sum(-1, keepdim=True),
        ],
        -1,
    )
    part = part.float().reshape(B * NF, H, D + 2)
    part = torch.cat([part, torch.full((1, H, D + 2), float("nan"))])  # the extra slot
    part[(~valid).reshape(-1).nonzero().reshape(-1)] = float(
        "nan"
    )  # slots with no item hold any value
    big_o, big_m, big_l = merge_ragged_partials(
        part, valid, s_new.float(), v_new.float()
    )
    for b in range(B):
        f = valid[b].nonzero().reshape(-1)
        s = torch.cat(
            [scores[b, f].permute(1, 0, 2).reshape(H, -1), s_new[b].unsqueeze(-1)],
            dim=-1,
        )
        v = torch.cat([values[b, f].reshape(-1, D), v_new[b].unsqueeze(0)])
        ref = torch.softmax(s, dim=-1) @ v
        assert torch.allclose(
            (big_o[b] / big_l[b].unsqueeze(-1)).double(), ref, atol=1e-5, rtol=1e-5
        )
        assert torch.allclose(big_m[b].double(), s.amax(-1), atol=1e-6)


def test_rejects_unsupported_shapes():
    bf = torch.bfloat16
    if not SIM:
        # Without the simulator on CPU, the NKI kernels do not run.
        assert not can_use_attention_decode_ragged(
            torch.randn(2, 3, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf)
        )
        return
    assert can_use_attention_decode_ragged(
        torch.randn(2, 3, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf)
    )
    assert not can_use_attention_decode_ragged(
        torch.randn(2, 3, 192).to(bf), torch.randn(9, 1, 64, 192).to(bf)
    )
    assert not can_use_attention_decode_ragged(
        torch.randn(2, 3, 256).to(bf), torch.randn(9, 2, 64, 256).to(bf)
    )
    # 9 q heads of 64 tokens: 576 score columns in 2 PSUM tiles.
    assert can_use_attention_decode_ragged(
        torch.randn(2, 9, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf)
    )
    # 17 q heads fit the K^T DMA kernel (1088 <= 1536 score columns), not the other kernel (1024).
    assert can_use_attention_decode_ragged(
        torch.randn(2, 17, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf)
    )
    assert not can_use_attention_decode_ragged(
        torch.randn(2, 17, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf), kt_dma=False
    )
    assert not can_use_attention_decode_ragged(
        torch.randn(2, 25, 256).to(bf), torch.randn(9, 1, 64, 256).to(bf)
    )
    # Only a bf16 cache.
    fp8 = torch.randn(9, 1, 64, 256).to(torch.float8_e4m3fn)
    assert not can_use_attention_decode_ragged(torch.randn(2, 3, 256).to(bf), fp8)


@pytest.mark.skipif(SIM, reason="This test checks the torch path.")
def test_torch_path_is_the_torch_path_of_attention_decode_block_kv():
    q, k_new, v_new, k_cache, v_cache, table, positions = _inputs(
        [300, 70, 0], 8, seed=2
    )
    args = (q, k_new, v_new, k_cache, v_cache, table, positions, D**-0.5)
    out = _compiled(attention_decode_ragged)(*args)
    assert torch.equal(out, _compiled(attention_decode_block_kv)(*args))
    real = slice(0, 2)
    assert (
        _rel_rms(
            out[real].float(), _reference(q, k_cache, v_cache, table, positions)[real]
        )
        < 1e-2
    )


def _bf16_steps(x, ref):
    """Number of bf16 values between x and ref (0 if equal, 1 for adjacent values), both rounded to bf16."""

    def index(t):
        i = t.to(torch.bfloat16).view(torch.int16).to(torch.int64)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (index(x.float()) - index(ref.float())).abs()


@pytest.mark.skipif(not SIM, reason="Set NKI_SIMULATOR=1 to run the ragged kernel.")
@pytest.mark.parametrize(
    "lens,nb",
    (
        ((9000, 300, 0), 256),
        ((8191, 8192, 8193), 256),
        ((63, 64, 65, 1), 4),
        ((0, 16383, 0, 24576), 512),
    ),
    ids=("padded_row", "item_boundary", "block_boundary", "padded_rows_first"),
)
@pytest.mark.parametrize("kt_dma", (False, True), ids=("pe_transpose", "kt_dma"))
def test_kernel_matches_reference_and_tkg_kernel(lens, nb, kt_dma):
    q, k_new, v_new, k_cache, v_cache, table, positions = _inputs(
        lens, nb, seed=sum(lens) % 997
    )
    args = (q, k_new, v_new, k_cache, v_cache, table, positions, D**-0.5)
    out = _compiled(functools.partial(attention_decode_ragged, kt_dma=kt_dma))(*args)
    tkg = _compiled(attention_decode_block_kv)(*args)
    ref = _reference(q, k_cache, v_cache, table, positions)
    real = [b for b, n in enumerate(lens) if n > 0]
    assert out.shape == (len(lens), H * D) and out.dtype == torch.bfloat16
    assert torch.isfinite(out[real]).all()
    err, err_tkg = (
        _rel_rms(out[real].float(), ref[real]),
        _rel_rms(tkg[real].float(), ref[real]),
    )
    assert err < 1e-2 and err <= 1.5 * err_tkg + 1e-4
    # The order of the sums is different from attention_tkg, so a value can differ by a bf16 step or more from the
    # tkg value: in rows of 16K-24K tokens (lens (0, 16383, 0, 24576)) about 9% of the values differ by more than
    # one step, with the same error against float64 as tkg (relative and largest absolute error). So compare the
    # errors of both kernels against the float64 reference, not the two kernels with each other.
    steps = _bf16_steps(out[real], tkg[real])
    max_err = (out[real].double() - ref[real]).abs().max().item()
    max_err_tkg = (tkg[real].double() - ref[real]).abs().max().item()
    print(
        f"lens {lens}: rel err {err:.3e} (tkg {err_tkg:.3e}), max abs err {max_err:.3e} (tkg {max_err_tkg:.3e}); "
        f"against tkg: equal {float((steps == 0).double().mean()):.4f}, "
        f"<= 1 step {float((steps <= 1).double().mean()):.4f}, <= 2 steps {float((steps <= 2).double().mean()):.4f}"
    )
    assert max_err <= 1.1 * max_err_tkg + 1e-6


@pytest.mark.skipif(not SIM, reason="Set NKI_SIMULATOR=1 to run the ragged kernel.")
@pytest.mark.parametrize("kt_dma", (False, True), ids=("pe_transpose", "kt_dma"))
def test_kernel_with_a_262144_token_row_next_to_short_rows(kt_dma):
    lens = (262143, 100, 0, 5000)
    q, k_new, v_new, k_cache, v_cache, table, positions = _inputs(lens, 4096, seed=5)
    run = _compiled(functools.partial(attention_decode_ragged, kt_dma=kt_dma))
    out = run(q, k_new, v_new, k_cache, v_cache, table, positions, D**-0.5)
    ref = _reference(q, k_cache, v_cache, table, positions)
    for b in (0, 1, 3):
        assert _rel_rms(out[b].float(), ref[b]) < 1e-2


@pytest.mark.skipif(not SIM, reason="Set NKI_SIMULATOR=1 to run the ragged kernel.")
def test_stats_give_the_output_and_the_maximum_score():
    lens = (9000, 300, 0)
    q, k_new, v_new, k_cache, v_cache, table, positions = _inputs(lens, 256, seed=9)
    q_t = (q * D**-0.5).permute(2, 0, 1).reshape(D, -1).contiguous()
    k_t = k_new.t().contiguous()
    v1 = v_new.contiguous()
    run = _compiled(attention_decode_ragged_from_layouts)
    out = run(q_t, k_t, v1, k_cache, v_cache, table, positions)
    big_o, big_m, big_l = run(
        q_t, k_t, v1, k_cache, v_cache, table, positions, return_stats=True
    )
    assert (
        big_o.dtype == torch.float32 and big_m.shape == (3, H) and big_l.shape == (3, H)
    )
    real = slice(0, 2)
    assert torch.equal(
        (big_o / big_l.unsqueeze(-1)).to(torch.bfloat16).reshape(3, -1)[real], out[real]
    )
    for b in range(2):
        n = lens[b] + 1
        ids = table[b].clamp_min(0).long()[: (n + BL - 1) // BL]
        k = k_cache[ids, 0].reshape(-1, D)[:n].double()
        s = q_t[:, b * H : (b + 1) * H].double().t() @ k.t()
        assert torch.allclose(big_m[b].double(), s.amax(-1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kt_dma", (False, True), ids=("pe_transpose", "kt_dma"))
def test_kt_dma_selects_the_kernel(kt_dma, monkeypatch):
    calls = []

    def fake_wrap(kernel):
        class Launch:
            def __getitem__(self, grid):
                def run(*args, **kwargs):
                    calls.append((kernel, grid, kwargs))
                    table = args[3]
                    return torch.zeros(
                        table.shape[0] // ITEM_BLOCKS,
                        kwargs["num_q_heads"],
                        args[1].shape[-1] + 2,
                    )

                return run

        return Launch()

    monkeypatch.setattr(adr, "wrap_nki", fake_wrap)
    monkeypatch.setattr(adr, "get_logical_nc_config", lambda: 2)
    kc = torch.zeros(9, 1, BL, D, dtype=torch.bfloat16)
    q_t = torch.zeros(D, 2 * H, dtype=torch.bfloat16)
    table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    part, valid = adr._ragged_kernel_call(
        q_t, kc, kc, table, torch.tensor([70, 10]), H, kt_dma
    )
    ((kernel, grid, kwargs),) = calls
    assert grid == 2 and kwargs["num_q_heads"] == H and kwargs["num_q_groups"] == 1
    name = getattr(kernel, "__name__", None) or getattr(
        getattr(kernel, "func", None), "__name__", repr(kernel)
    )
    if kt_dma:
        assert "attention_decode_ragged_kt" in name, name
        assert kwargs["items_per_iter"] == adr.KT_ITEMS_PER_ITER
        assert (kwargs["pe_tokens"], kwargs["k_chunks"]) == adr._kt_kernel_params(BL)
        assert kwargs["small_dma_hwdge"] == adr.KT_SMALL_DMA_HWDGE
    else:
        assert "attention_decode_ragged_kt" not in name, name
        assert kwargs["items_per_iter"] == adr.ITEMS_PER_ITER
        assert "k_chunks" not in kwargs
    assert valid.tolist() == [[True], [True]]


def test_kt_kernel_params_fit_each_block_length():
    for block_len in (16, 32, 48, 64, 128, 256):
        pe_tokens, k_chunks = adr._kt_kernel_params(block_len)
        assert 0 <= pe_tokens < block_len and pe_tokens % 16 == 0
        assert k_chunks >= 1 and (block_len - pe_tokens) % k_chunks == 0
    assert adr._kt_kernel_params(64) == (adr.KT_PE_TOKENS, adr.KT_K_CHUNKS)
