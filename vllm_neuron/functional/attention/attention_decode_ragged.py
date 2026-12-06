# SPDX-License-Identifier: Apache-2.0
"""Decode attention over the real context of each row (ragged), with one KV head on the rank.

`attention_decode_block_kv` (nkilib attention_tkg) does the work of the padded shape: all rows of the batch
bucket and all tiles of the context bucket. The kernel skips the DMA of the K blocks that are not used, but it
reads all V blocks and does all the compute, and it transposes K on the Tensor Engine. This op does the work of
the cached tokens of each row only.

The op cuts the cached context of each row into items of 128 blocks (8192 tokens at a block of 64). The NKI kernel
(`vllm_neuron/nki/attention/decode_ragged_kt.py`, or `decode_ragged.py` without the K^T DMA) runs dynamic loops
over the items. Each item gives a partial result: the output that is not normalized, the maximum and the sum of
exp(score - maximum) of each q column. The op then merges the partial results of each row and the new token of the
row in fp32, as flash attention does, and divides by the sum. A padded row (position 0) has no item.

The softmax is the same as in attention_tkg: fp32 scores and statistics, exp in bf16 for the P @ V matmul, fp32
accumulation, a bf16 output. The order of the sums is different, so the output can differ by a bf16 rounding step.

Ported from the qwen3_next ragged decode attention of the AgentX campaign (bf16 cache and one new token per row
only: no FP8 cache, no speculative verify steps).
"""

import torch
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.functional.attention.attention_decode_block_kv import (
    _attention_decode_block_kv_torch,
    kernel_block_table,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The blocks of one item: one block on each SBUF partition.
ITEM_BLOCKS = 128
_P_MAX = 128
# The items in one iteration of the main kernel loop (a power of 2). The DMA of an item overlaps the compute of the
# items before it in the same iteration only, so a larger value hides more DMA time.
ITEMS_PER_ITER = 4
# The most score columns of an item (block_len x q columns of a row). The kernel keeps the scores of 2 items in
# SBUF in fp32.
_MAX_SCORE_COLS = 1024
# The same limit for the kernel that loads K transposed by DMA. It has no PSUM tiles and no SBUF copies for K
# transposes.
_KT_MAX_SCORE_COLS = 1536
# Kernel parameters of the K^T DMA kernel (see decode_ragged_kt.py): items in one iteration of the main loop (a
# power of 2), the DMA chunks of K^T for each item and head-dimension tile, the tokens of each block of 64 that get
# a plain K DMA and a transpose on the Tensor Engine, and the hardware DGE for the small DMAs. Kernel time on one
# Trn2 core (b8 with rows of 64K-128K tokens, 4 new tokens of 6 q heads, ms per call):
#   U 4, 4 chunks 1.031; U 8, 2 chunks 0.916; + hardware DGE 0.851; + 16 PE tokens 0.818; + 32 PE tokens 0.814
#   (48 PE tokens 0.846; 1 chunk 0.821; 4 chunks 0.858; U 16 0.795, with 2x the kernel code and the compile time).
KT_ITEMS_PER_ITER = 8
KT_K_CHUNKS = 2
KT_PE_TOKENS = 32
KT_SMALL_DMA_HWDGE = True


def _kt_kernel_params(block_len: int) -> tuple[int, int]:
    """Return (pe_tokens, k_chunks) of the K^T DMA kernel for a block length.

    The PE tokens scale with the block length (KT_PE_TOKENS for a block of 64), as a multiple of 16. The number of
    K^T chunks is the largest value up to KT_K_CHUNKS that divides the other tokens of the block.

    Example:
        >>> _kt_kernel_params(64), _kt_kernel_params(16), _kt_kernel_params(32)
        ((32, 2), (0, 2), (16, 2))
    """
    pe_tokens = (KT_PE_TOKENS * block_len // 64) // 16 * 16
    if pe_tokens >= block_len:
        pe_tokens = 0
    k_chunks = max(KT_K_CHUNKS, 1)
    while k_chunks > 1 and (block_len - pe_tokens) % k_chunks != 0:
        k_chunks -= 1
    return pe_tokens, k_chunks


def ragged_max_score_cols(kt_dma: bool = True) -> int:
    """Return the most score columns (block_len x q columns of a row) of one item of the ragged kernel.

    Example:
        >>> ragged_max_score_cols(), ragged_max_score_cols(kt_dma=False)
        (1536, 1024)
    """
    return _KT_MAX_SCORE_COLS if kt_dma else _MAX_SCORE_COLS


def ragged_items(
    block_table: Tensor,
    positions: Tensor,
    block_len: int,
    num_q_heads: int,
    grid: int,
    items_per_iter: int = 4,
) -> dict:
    """Cut the cached context of each row into items of ITEM_BLOCKS blocks for the ragged kernel.

    Row b attends to the cached tokens 0 to positions[b] - 1, so it has ceil(positions[b] / (ITEM_BLOCKS *
    block_len)) items. Slot r = b * NF + f is item f of row b. The items are numbered in the order of the rows, and
    item k is item k // grid of program k % grid. Each program does n = ceil(N / grid) items (N items in total;
    a program with fewer items gets an empty item: no valid token, no block read, it writes the extra slot B * NF).
    The main kernel loop does U = items_per_iter items in each iteration, n // U times. Then the loop of U / 2
    items, the loop of U / 4 items, ... and the loop of one item run once if the bit of their size is set in
    n % U. All shapes are static: they depend on the shape of block_table only.

    Args:
        block_table: [B, nb] block IDs. 0 or -1 marks an unused entry.
        positions: [B] position of the new token of each row (the number of cached tokens before it).
        block_len: Number of tokens in one block.
        num_q_heads: Number of q columns of a row. The first q column of row b is b * num_q_heads.
        grid: Number of programs of the kernel (the logical core size).
        items_per_iter: Number of items in one iteration of the main kernel loop (U, a power of 2).

    Returns:
        A dict with:
        - "table": [(B * NF + 1) * ITEM_BLOCKS, 1] int32 block IDs of the slots, -1 for a block with no cached
          token. The extra slot has -1 only.
        - "meta": [grid, U * (NJ + 1), 4] int32 item records: table offset, q column, valid tokens, slot. Records
          U * j to U * j + U - 1 of program g are its items of iteration j of the main loop. The last U records
          are the items of the other loops (U / 2 records, U / 4 records, ..., 1 record, 1 unused record).
          The valid tokens of an item are the cached tokens from the start of the item (more than ITEM_BLOCKS *
          block_len if the row has more items).
        - "trips": [1, log2(U) + 1] int32 iterations of each loop: n // U, then 0 or 1 for each other loop.
        - "valid": [B, NF] bool, True for a slot that holds an item.

    Example:
        >>> it = ragged_items(torch.tensor([[3, 5, 0, 0]]), torch.tensor([70]), 64, 3, 2, 2)
        >>> it["trips"].tolist(), it["meta"][0, 0].tolist(), it["meta"][1, 0].tolist()
        ([[0, 1]], [0, 0, 70, 0], [128, 0, 0, 1])
    """
    U = items_per_iter
    assert U >= 1 and (U & (U - 1)) == 0, "items_per_iter must be a power of 2"
    B, nb = block_table.shape
    dev = block_table.device
    nbp = (nb + ITEM_BLOCKS - 1) // ITEM_BLOCKS * ITEM_BLOCKS
    NF = nbp // ITEM_BLOCKS
    item_tokens = ITEM_BLOCKS * block_len
    pos = positions.reshape(B).to(torch.int64)
    table = block_table
    if nbp > nb:
        table = torch.cat(
            [table, torch.full((B, nbp - nb), -1, dtype=table.dtype, device=dev)], dim=1
        )
    blk = torch.arange(nbp, device=dev).unsqueeze(0)
    # A block with no cached token (start at or after the position) is not read.
    dead = (table <= 0) | (blk * block_len >= pos.unsqueeze(1))
    table = (
        torch.where(dead, torch.full_like(table, -1), table)
        .to(torch.int32)
        .reshape(B * nbp, 1)
    )
    table = torch.cat(
        [table, torch.full((ITEM_BLOCKS, 1), -1, dtype=torch.int32, device=dev)], dim=0
    )

    n = (pos + item_tokens - 1) // item_tokens  # items of each row
    cum = torch.cumsum(n, dim=0)
    total = cum[-1]
    n_prog = (total + grid - 1) // grid  # items of each program
    NI = (B * NF + grid - 1) // grid  # the most items of one program
    NJ = NI // U  # the most iterations of the main loop
    t_main = n_prog // U
    rem = n_prog - t_main * U
    # Local item index of each record: the main records, then the records of the other loops.
    idx = [torch.arange(NJ * U, device=dev)]
    used = t_main * U
    trips = [t_main]
    size = U // 2
    while size >= 1:
        bit = (rem // size) % 2
        idx.append(used + torch.arange(size, device=dev))
        used = used + bit * size
        trips.append(bit)
        size //= 2
    # The unused record (to U records after the main records): an empty item.
    idx.append(torch.full((1,), NI * U + U, dtype=torch.int64, device=dev))
    i_loc = torch.cat([x.reshape(-1).to(torch.int64) for x in idx])  # [U * (NJ + 1)]
    k = i_loc.unsqueeze(0) * grid + torch.arange(grid, device=dev).unsqueeze(1)
    before = cum.reshape(1, 1, B) <= k.unsqueeze(
        -1
    )  # [grid, records, B]: rows that end at or before item k
    row = before.to(torch.int64).sum(-1)
    f = k - (n.reshape(1, 1, B) * before).sum(-1)
    ok = k < total
    row = torch.where(ok, row, torch.zeros_like(row))
    f = torch.where(ok, f, torch.zeros_like(f))
    onehot = row.unsqueeze(-1) == torch.arange(B, device=dev).reshape(1, 1, B)
    nval = torch.where(
        ok,
        (pos.reshape(1, 1, B) * onehot).sum(-1) - f * item_tokens,
        torch.zeros_like(f),
    )
    slot = torch.where(ok, row * NF + f, torch.full_like(f, B * NF))
    meta = torch.stack([slot * ITEM_BLOCKS, row * num_q_heads, nval, slot], dim=-1).to(
        torch.int32
    )
    trips = (
        torch.stack([torch.as_tensor(x, device=dev).reshape(()) for x in trips])
        .to(torch.int32)
        .reshape(1, -1)
    )
    valid = torch.arange(NF, device=dev).unsqueeze(0) < n.unsqueeze(1)
    return {"table": table, "meta": meta, "trips": trips, "valid": valid}


def can_use_attention_decode_ragged(
    q: Tensor, k_cache: Tensor, kt_dma: bool = True
) -> bool:
    """Check if the ragged decode kernel can run this decode attention (one new token in each row).

    Args:
        q: [B, H, d] query of the new token of each row (H q heads for one KV head).
        k_cache: [num_blocks, block_len, d] or [num_blocks, 1, block_len, d] bfloat16 cache.
        kt_dma: True for the kernel that loads K transposed by DMA (a larger score limit).

    Returns:
        True if the kernel supports the shapes, the dtypes and the device: NKI kernels on, a bf16 q and cache, one
        KV head, d a multiple of 128 (at most 512), block_len a multiple of 16, H <= 128 and
        H * block_len <= `ragged_max_score_cols(kt_dma)`.

    Example:
        >>> can_use_attention_decode_ragged(torch.randn(4, 3, 256), torch.randn(9, 1, 64, 256))
        False
    """
    if not can_run_kernel(q):
        return False
    if q.dim() != 3 or k_cache.dim() not in (3, 4):
        return False
    if k_cache.dim() == 4 and k_cache.shape[1] != 1:
        return False
    H, d = q.shape[1], q.shape[2]
    block_len = k_cache.shape[-2]
    if d % _P_MAX != 0 or d > 512 or k_cache.shape[-1] != d:
        return False
    if (
        block_len % 16 != 0
        or H > _P_MAX
        or H * block_len > ragged_max_score_cols(kt_dma)
    ):
        return False
    return q.dtype == torch.bfloat16 and k_cache.dtype == torch.bfloat16


def merge_ragged_partials(
    part: Tensor, valid: Tensor, s_new: Tensor, v_new: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Merge the partial results of the items of each row and the new token of the row, in fp32.

    Args:
        part: [B * NF (+ extra slots), HQ, D + 2] partial result of each slot and q column: the output that is
            not normalized (0:D), the maximum score m (D) and the sum of exp(score - m) (D + 1).
        valid: [B, NF] True for a slot that holds an item. The other slots can hold any value.
        s_new: [B, HQ] score of the new token of each row.
        v_new: [B, D] value of the new token of each row.

    Returns:
        (O [B, HQ, D], M [B, HQ], L [B, HQ]) in fp32: O / L is the attention output, M is the maximum score
        and L is the sum of exp(score - M) of each row and q column.

    Example:
        >>> part = torch.cat([torch.zeros(2, 1, 4), torch.zeros(2, 1, 1), torch.ones(2, 1, 1)], dim=-1)
        >>> o, m, l = merge_ragged_partials(part, torch.tensor([[True, False]]), torch.zeros(1, 1), torch.ones(1, 4))
        >>> (o / l.unsqueeze(-1)).tolist()
        [[[0.5, 0.5, 0.5, 0.5]]]
    """
    B, NF = valid.shape
    H, D = part.shape[1], part.shape[2] - 2
    ok = valid.reshape(B, NF, 1)
    R = B * NF
    p = part[:R].reshape(B, NF, H, D + 2).float()
    zero = torch.zeros((1, 1, 1, 1), device=valid.device)
    # Two forms of the same sums. The device time of each form changes much with B and NF (4 new tokens, HQ = 12,
    # one Trn2 core, ms per layer for the op):
    #   B x NF    4 x 16  2 x 16  16 x 16  4 x 32  8 x 16  8 x 32
    #   slices     0.469   0.654    2.629   0.538   0.905   1.148
    #   one pass   0.697   0.904    3.509   0.462   0.793   0.797
    # The one-pass form masks all slots one time (a slot with no item can hold any value, also NaN) and does one
    # weighted sum over the slots of the contiguous [B, NF, HQ, D + 2] tensor. The slices form masks and sums the
    # O, m and s slices one at a time. Use the faster form of the measured shapes.
    one_pass = B * NF >= 128 and B <= 8
    if one_pass:
        p = torch.where(ok.unsqueeze(-1), p, zero)
    m = torch.where(
        ok, p[..., D], torch.full((1, 1, 1), float("-inf"), device=valid.device)
    )
    s_new = s_new.float()
    big_m = torch.maximum(
        m.amax(dim=1), s_new
    )  # finite: the new token has a finite score
    a = torch.exp(s_new - big_m)
    new_o = a.unsqueeze(-1) * v_new.float().unsqueeze(1)
    new_l = a
    w = torch.exp(m - big_m.unsqueeze(1))  # 0 for an empty slot
    if one_pass:
        acc = (w.unsqueeze(-1) * p).sum(
            dim=1
        )  # [B, HQ, D + 2]: O in 0:D, the sum of w * s in D + 1
        return new_o + acc[..., :D], big_m, new_l + acc[..., D + 1]
    s = torch.where(ok, p[..., D + 1], torch.zeros((1, 1, 1), device=valid.device))
    o = torch.where(ok.unsqueeze(-1), p[..., :D], zero)
    return new_o + (w.unsqueeze(-1) * o).sum(dim=1), big_m, new_l + (w * s).sum(dim=1)


def _ragged_kernel_call(
    q_t, k_cache, v_cache, block_table, positions, num_q_heads, kt_dma
):
    block_len = k_cache.shape[-2]
    grid = get_logical_nc_config()
    if kt_dma:
        # K transposed by DMA (decode_ragged_kt.py): the same inputs, items and output.
        from vllm_neuron.nki.attention.decode_ragged_kt import (
            attention_decode_ragged_kt as kernel,
        )

        pe_tokens, k_chunks = _kt_kernel_params(block_len)
        it = ragged_items(
            block_table, positions, block_len, num_q_heads, grid, KT_ITEMS_PER_ITER
        )
        part = wrap_nki(kernel)[grid](
            q_t, k_cache, v_cache, it["table"], it["meta"], it["trips"], num_q_heads=num_q_heads,
            items_per_iter=KT_ITEMS_PER_ITER, num_q_groups=1, k_chunks=k_chunks,
            pe_tokens=pe_tokens, small_dma_hwdge=KT_SMALL_DMA_HWDGE,
        )  # fmt: skip
        return part, it["valid"]
    from vllm_neuron.nki.attention.decode_ragged import (
        attention_decode_ragged as kernel,
    )

    it = ragged_items(
        block_table, positions, block_len, num_q_heads, grid, ITEMS_PER_ITER
    )
    part = wrap_nki(kernel)[grid](
        q_t, k_cache, v_cache, it["table"], it["meta"], it["trips"], num_q_heads=num_q_heads,
        items_per_iter=ITEMS_PER_ITER, num_q_groups=1,
    )  # fmt: skip
    return part, it["valid"]


def attention_decode_ragged_from_layouts(
    q_t: Tensor,
    k_t: Tensor,
    v_new: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    kt_dma: bool = True,
    return_stats: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """Do decode attention over the real context of each row, with the inputs in the kernel layouts.

    The new token of row b attends to the cached tokens 0 to positions[b] - 1 and to itself (k_t, v_new). The op
    does not read the cache slot of the new token. The caller checks `can_use_attention_decode_ragged` first. The
    cache must hold finite values.

    Args:
        q_t: [d, B * H] query, times the softmax scale. Column b * H + h is head h of row b.
        k_t: [d, B] key of the new token of each row.
        v_new: [B, d] value of the new token of each row.
        k_cache: [num_blocks, 1, block_len, d] bfloat16 key cache.
        v_cache: Same shape as k_cache.
        block_table: [B, nb] block IDs. 0 or -1 marks an unused entry.
        positions: [B] position of the new token of each row.
        kt_dma: True for the kernel that loads K transposed by DMA.
        return_stats: If True, return (O, M, L) in fp32 instead of the output: O [B, H, d] is the output that is
            not normalized, M [B, H] the maximum score and L [B, H] the sum of exp(score - M).

    Returns:
        [B, H * d] attention output in the dtype of q_t, or (O, M, L) if return_stats.
    """
    d, BH = q_t.shape
    B = block_table.shape[0]
    H = BH // B
    part, valid = _ragged_kernel_call(
        q_t, k_cache, v_cache, block_table, positions, H, kt_dma
    )
    # Score of the new token: fp32 sum of the bf16 products.
    s_new = (q_t.float().reshape(d, B, H) * k_t.float().reshape(d, B, 1)).sum(dim=0)
    big_o, big_m, big_l = merge_ragged_partials(part, valid, s_new, v_new.reshape(B, d))
    if return_stats:
        return big_o, big_m, big_l
    return (big_o / big_l.unsqueeze(-1)).to(q_t.dtype).reshape(B, H * d)


def attention_decode_ragged(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    softmax_scale: float,
    kt_dma: bool = True,
) -> Tensor:
    """Do decode attention for one new token in each row over the real context of each row.

    The same contract as `attention_decode_block_kv`: row b attends to the cached tokens at positions 0 to
    positions[b] - 1 and to its new token (k_active, v_active). The ragged kernel runs when
    `can_use_attention_decode_ragged` is True. Otherwise the torch implementation of attention_decode_block_kv runs.

    Every value in the caches at the positions before the new token of a row must be finite when the kernel runs.

    Args:
        q: [B, H, d] query, not scaled.
        k_active: [B, d] key of the new token.
        v_active: [B, d] value of the new token.
        k_cache: [num_blocks, block_len, d] or [num_blocks, 1, block_len, d] bfloat16 cache.
        v_cache: Same shape as k_cache.
        block_table: [B, nb] block IDs. 0 or -1 marks an unused entry.
        positions: [B] position of the new token of each row.
        softmax_scale: Scale of q @ k^T, for example head_dim ** -0.5.
        kt_dma: True (the default) for the kernel that loads K transposed by DMA, False for the kernel that
            transposes K on the Tensor Engine.

    Returns:
        [B, H * d] attention output, in the dtype of q.

    Example:
        >>> B, H, d, L = 2, 4, 128, 64
        >>> kc = torch.randn(5, L, d)
        >>> out = attention_decode_ragged(
        ...     torch.randn(B, H, d), torch.randn(B, d), torch.randn(B, d), kc, kc.clone(),
        ...     torch.tensor([[1, 2], [3, 4]]), torch.tensor([70, 10]), d ** -0.5)
        >>> out.shape
        torch.Size([2, 512])
    """
    B, H, d = q.shape
    block_len = k_cache.shape[-2]
    if block_table.shape[0] != B:
        raise ValueError(
            f"q has {B} rows and block_table has {block_table.shape[0]}: give one token per row."
        )
    if not can_use_attention_decode_ragged(q, k_cache, kt_dma):
        table = kernel_block_table(block_table, positions, block_len)
        return _attention_decode_block_kv_torch(
            q, k_active, v_active, k_cache, v_cache, table, positions, softmax_scale
        )
    num_blocks = k_cache.shape[0]
    # Column b * H + h: the q columns of a row are next to each other.
    q_t = (q * softmax_scale).permute(2, 0, 1).reshape(d, B * H).contiguous()
    k_t = k_active.to(q.dtype).t().contiguous()
    v_new = v_active.to(q.dtype).reshape(B, d).contiguous()
    kc = k_cache.reshape(num_blocks, 1, block_len, d)
    vc = v_cache.reshape(num_blocks, 1, block_len, d)
    return attention_decode_ragged_from_layouts(
        q_t, k_t, v_new, kc, vc, block_table, positions, kt_dma
    )
