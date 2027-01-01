# SPDX-License-Identifier: Apache-2.0
"""Batch-sharded decode attention for ONE config (``MISTRAL_ATTN_TKG_BATCH_SHARD=1``, default off).

At decode batch 8, context bucket 1,024 and LNC=2, nkilib's ``attention_block_tkg`` folds the
2 KV heads into the batch (16 x 4 q heads) and shards the KV context across the two cores
(``is_batch_sharded``: 16 * 4 * 1 < 128 and 1,024 > 256). Each core then reads its 512 tokens
in 4-token blocks (the block-32 cache is resized 8x), with PE transposes for K and two
cross-core exchanges per layer. The vendored copy in ``kernels/attn_tkg_bs`` adds nkilib's
``batch_shard_sprior_max`` override (shipped for gemma4), so each core takes 8 folded batches
over the full context, with 8-token blocks, DMA-transposed K and one output exchange.

The decode mask is laid out for the kernel's resized block length, so the mask changes with
the kernel under the same guard: a vendored ``gen_mask_tkg_hbm`` takes the same
``batch_shard_sprior_max`` and builds the batch-sharded layout (block 8) on the LNC=2 grid (a
grid-1 mask kernel is rejected inside an LNC=2 graph, NCC_EVRF066), and the torch mask fallback
uses :func:`resize_block_len` with the same override.

The config (Mistral-Small-24B at TP=4, LNC=2): B 8, q heads 8 and KV heads 2 per rank, d_head
128, one decode token, context 1,024 (32 blocks of 32), BF16 activations, weights and KV
cache, no quantization, no packed FP8, no DCP / attention DP, update_cache on, O-proj in the
kernel. Every other call goes to stock ``NF.attention_decode`` / ``NF.gen_attention_decode_mask``.
The batch-vs-context split changes the softmax accumulation order, so the output is
within BF16 rounding of stock, not bitwise.

The K/V gather table (block table resized 4x, transposed onto partitions, padding spread) is the
same in every layer, so :func:`build_kernel_block_table` builds it once per decode step and the
kernel loads it instead of re-deriving it in each of the 40 layers. The new V token of the 2 KV
heads also stays in SBUF (``keep_v_sbuf``), where nkilib round-trips it through HBM for kv_heads > 1.
"""

from __future__ import annotations

import functools
import os

import torch

BS_BATCH = 8
BS_Q_HEADS = 8
BS_KV_HEADS = 2
BS_D_HEAD = 128
BS_S_ACTIVE = 1
BS_S_CTX = 1024
BS_BLOCK_LEN = 32
BS_LNC = 2
BS_HIDDEN = 5120
P_MAX = 128


def attn_tkg_batch_shard() -> bool:
    """``MISTRAL_ATTN_TKG_BATCH_SHARD=1``: the batch-sharded decode attention for its one config."""
    return os.environ.get("MISTRAL_ATTN_TKG_BATCH_SHARD") == "1"


def use_batch_shard(
    *,
    enabled: bool,
    B: int,
    S_tkg: int,
    H: int,
    q_heads: int,
    kv_heads: int,
    d_head: int,
    S_ctx: int,
    block_len: int,
    lnc: int,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    fp8_packed: bool,
    has_k_scale: bool,
    has_norm: bool,
    attention_dp: int,
    dcp_size: int,
    kv_needs_a2a: bool,
    on_device: bool,
) -> bool:
    """Exact-config guard. Decided once per decode step; the mask and the kernel both follow it."""
    return (
        enabled
        and on_device
        and B == BS_BATCH
        and S_tkg == BS_S_ACTIVE
        and H == BS_HIDDEN
        and q_heads == BS_Q_HEADS
        and kv_heads == BS_KV_HEADS
        and d_head == BS_D_HEAD
        and S_ctx == BS_S_CTX
        and block_len == BS_BLOCK_LEN
        and lnc == BS_LNC
        and x_dtype == torch.bfloat16
        and weight_dtype == torch.bfloat16
        and kv_dtype == torch.bfloat16
        and not fp8_packed
        and not has_k_scale
        and has_norm
        and attention_dp == 1
        and dcp_size == 1
        and not kv_needs_a2a
    )


def resize_block_len(block_len: int, bs: int, q_head: int, s_active: int, s_prior: int, kv_heads: int = 1) -> int:
    """vLLM ``_resize_block_len`` with the batch-shard override (s_prior <= BS_S_CTX batch-shards).

    Only called for the guarded geometry, where it returns 8 (stock vLLM returns 4).
    """
    import math

    from vllm_neuron.functional.attention.attention_decode_mask import (
        _resize_cache_block_len_for_attention_tkg_kernel,
    )

    bs, q_head = bs * kv_heads, q_head // kv_heads
    lnc = BS_LNC
    batch_sharded = (bs % lnc == 0) and (bs * q_head * s_active >= P_MAX or s_prior <= max(BS_S_CTX, lnc * P_MAX))
    sprior_n_prgs = lnc if (not batch_sharded and s_prior >= lnc * P_MAX) else 1
    num_blocks = s_prior // block_len
    if (num_blocks * block_len) % (sprior_n_prgs * P_MAX) != 0:
        return block_len
    new_len, _ = _resize_cache_block_len_for_attention_tkg_kernel(num_blocks, block_len, sprior_n_prgs, P_MAX)
    assert new_len == math.gcd(block_len, s_prior // P_MAX)
    return new_len


def _torch_mask(pos_ids: torch.Tensor, bs: int, q_head: int, s_active: int, s_prior: int, block_len: int):
    """Torch build of the decode mask in the batch-sharded block layout (stock torch impl, override block)."""
    from vllm_neuron.functional.attention.attention_decode_mask import (
        _build_block_kv_iota,
        _seq_pos_to_linear_idx,
    )

    bl = resize_block_len(block_len, bs, q_head, s_active, s_prior)
    iota = _build_block_kv_iota(s_prior, bl, pos_ids.device, torch.float32)
    min_pos = pos_ids.view(bs, s_active).min(dim=1, keepdim=True).values.unsqueeze(0).unsqueeze(2)
    mask = (iota < min_pos).to(torch.float32).expand(s_prior, bs, q_head, s_active).contiguous()
    active = torch.triu(torch.ones(s_active, s_active, dtype=torch.float32, device=pos_ids.device))
    for k in range(s_active):
        mask[_seq_pos_to_linear_idx(s_prior - s_active + k, bl), :, :, :] = active[k][None, None, :]
    return mask


@functools.lru_cache(maxsize=None)
def _wrapped_gen_mask_bs(lnc: int):
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .kernels.attn_tkg_bs.gen_mask_tkg import gen_mask_tkg_hbm

    return wrap_nki(nki.jit()(gen_mask_tkg_hbm))[lnc]


def gen_decode_mask(pos_ids: torch.Tensor, *, bs: int, q_head: int, s_active: int, s_prior: int, block_len: int):
    """Decode mask for the batch-sharded kernel: vendored ``gen_mask_tkg_hbm`` with the override (block 8).

    Args:
        pos_ids: [1, bs * s_active] float32 prior-token count per active token.

    Returns:
        [s_prior, bs, q_head, s_active] mask.
    """
    from vllm_neuron.functional.attention.attention_decode_mask import _can_use_kernel

    if not _can_use_kernel(pos_ids, bs, s_active, s_prior):
        return _torch_mask(pos_ids.to(torch.float32), bs, q_head, s_active, s_prior, block_len)
    active = torch.triu(torch.ones(s_active, s_active, dtype=torch.float32, device=pos_ids.device))
    active = active[:, None, None, :].expand(s_active, bs, q_head, s_active).contiguous()
    mask = _wrapped_gen_mask_bs(BS_LNC)(
        pos_ids.to(torch.float32),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        start_pos_hbm=None,
        block_len=block_len,
        active_mask=active,
        batch_shard_sprior_max=BS_S_CTX,
    )
    return mask.reshape(s_prior, bs, q_head, s_active)


def build_kernel_block_table(block_table: torch.Tensor, *, kv_heads: int, block_len: int, num_cache_blocks: int):
    """The batch-sharded kernel's K/V gather table, built once per decode step (layer-invariant).

    Reproduces what attention_tkg derives in every layer from the per-head table
    (``_load_and_reshape_active_blk_table`` + ``_fill_inactive_block_slots_with_spread``) for the
    guarded geometry: folded batch ``fb = b * kv_heads + h`` (16), resized block 8 (factor 4),
    one 128-block fold per batch, batch-sharded LNC2 (8 folded batches per core).

    Args:
        block_table: [B, num_blocks] int32 shared vLLM table, -1 for unused blocks.
        kv_heads: KV heads of the cache (2).
        block_len: cache block length (32).
        num_cache_blocks: cache blocks (dim 0 of the 4D cache).

    Returns:
        [128, B * kv_heads] uint32; column fb, partition p holds the resized block index of sub-block p.
    """
    bs, nblk = block_table.shape
    rf = block_len // resize_block_len(block_len, bs, BS_Q_HEADS, BS_S_ACTIVE, nblk * block_len, kv_heads)
    n_sub = nblk * rf
    assert n_sub == P_MAX, f"one fold per batch expected, got {n_sub} sub-blocks"
    device = block_table.device
    bt = block_table.to(torch.int64)
    h = torch.arange(kv_heads, device=device, dtype=torch.int64).view(1, kv_heads, 1)
    per_head = torch.where(bt.unsqueeze(1) < 0, bt.unsqueeze(1), bt.unsqueeze(1) * kv_heads + h)  # [B, kv, nblk]
    folded = per_head.reshape(bs * kv_heads, nblk)
    r = torch.arange(rf, device=device, dtype=torch.int64).view(1, 1, rf)
    sub = (folded.unsqueeze(-1) * rf + r).reshape(bs * kv_heads, n_sub)  # [fb, p]; < 0 for unused
    # Spread fill: inactive slot -> p + (local column % valid columns) * 128 (local = column on its core).
    bs_per_nc = bs * kv_heads // BS_LNC
    valid_cols = min(bs_per_nc, num_cache_blocks * kv_heads * rf // P_MAX)
    p = torch.arange(P_MAX, device=device, dtype=torch.int64).view(1, P_MAX)
    local_col = (torch.arange(bs * kv_heads, device=device, dtype=torch.int64) % bs_per_nc).view(-1, 1)
    spread = p + (local_col % valid_cols) * P_MAX
    sub = torch.where(sub < 0, spread, sub)
    return sub.transpose(0, 1).contiguous().to(torch.int32).to(torch.uint32)


@functools.lru_cache(maxsize=None)
def _wrapped_attention_block_tkg_bs(lnc: int):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .kernels.attn_tkg_bs.entry import attention_block_tkg_bs

    return wrap_nki(attention_block_tkg_bs)[lnc]


def attention_decode(
    *,
    X: torch.Tensor,
    X_hidden_dim_actual: int,
    rmsnorm_X_eps: float,
    rmsnorm_X_gamma: torch.Tensor,
    W_qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    active_blocks_table: torch.Tensor,
    K_cache: torch.Tensor,
    V_cache: torch.Tensor,
    attention_mask: torch.Tensor,
    softmax_scale: float,
    kv_cache_update_idx: torch.Tensor,
    W_out: torch.Tensor,
    kernel_block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """The guarded decode attention block (update_cache=True): returns the O-proj partial [B*S, H].

    ``kernel_block_table`` is :func:`build_kernel_block_table` of this step's table (built once
    per step and shared by all layers); None lets the kernel derive it from the table.
    """
    from vllm_neuron.functional.attention.attention_decode import _to_kernel_kv_mapping

    assert active_blocks_table.dtype == torch.int32
    table, slots = _to_kernel_kv_mapping(active_blocks_table, kv_cache_update_idx, V_cache, True)
    out = _wrapped_attention_block_tkg_bs(BS_LNC)(
        X,
        X_hidden_dim_actual=X_hidden_dim_actual,
        rmsnorm_X_enabled=True,
        rmsnorm_X_eps=rmsnorm_X_eps,
        rmsnorm_X_gamma=rmsnorm_X_gamma,
        W_qkv=W_qkv,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        active_blocks_table=table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        kv_cache_update_idx=slots,
        W_out=W_out,
        batch_shard_sprior_max=BS_S_CTX,
        active_blocks_table_u32=kernel_block_table,
        keep_v_sbuf=True,
    )
    return out[0]
