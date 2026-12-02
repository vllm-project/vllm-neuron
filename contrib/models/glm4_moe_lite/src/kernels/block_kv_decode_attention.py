# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel: block KV decode attention for precomputed Q, K and V.

This kernel is part of this contrib model; vLLM Neuron 0.32.0.1.3.0 does not
ship it. ``src/block_kv_decode_attention.py`` gates and launches it.

The nkilib decode megakernel (``attention_block_tkg``) fuses the QKV
projection, so a model that computes Q, K and V in a different way cannot use
it. Multi-latent attention (MLA) with an expanded K/V cache is an example.
This kernel accepts the projected, RoPE-applied Q, K and V. It moves Q and K
into the d-tiled SBUF layout of the nkilib core ``attention_tkg`` kernel. Then
it runs ``attention_tkg`` on the paged block KV cache.

The kernel supports multi-head attention with one K/V head for each query head.
It folds the heads into the batch dimension, so each folded batch item has one
query head. A head dim larger than 128 uses the d-tiling of ``attention_tkg``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.attention.attention_tkg import attention_tkg
from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.logging import get_logger

# Partition-dim tile height. The compiler needs a Python int for SBUF shapes.
P_MAX = 128

# The largest head dim of the d-tiling in attention_tkg.
MAX_D_HEAD = 512


def _transpose_heads_to_d_tiled(
    rows_sb: nl.ndarray,
    dst_sb: nl.ndarray,
    n_heads: int,
    d_head: int,
    batch: int,
    s_active: int,
) -> None:
    """Transpose ``[B * S, n_heads * d]`` rows into the attention_tkg Q/K layout.

    The destination is ``[d_tile, n_d_tiles * B * n_heads * S]``. The d-tile
    index is the outermost free index. Inside a d-tile the order is
    ``(b, h, s)``.

    Args:
        rows_sb: ``[B * S, n_heads * d]`` @ SBUF input. One row for each token.
        dst_sb: ``[d_tile, n_d_tiles * B * n_heads * S]`` @ SBUF output.
        n_heads: Number of heads in each row.
        d_head: Head dimension.
        batch: Batch size B.
        s_active: Active tokens S for each sequence.
    """
    d_tile = min(d_head, P_MAX)
    n_d_tiles = d_head // d_tile
    tokens = batch * s_active
    dst_5d = dst_sb.reshape((d_tile, n_d_tiles, batch, n_heads, s_active))
    for head_idx in range(n_heads):
        for d_idx in range(n_d_tiles):
            psum = nl.ndarray((d_tile, tokens), dtype=rows_sb.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                dst=psum,
                data=rows_sb[
                    0:tokens, nl.ds(head_idx * d_head + d_idx * d_tile, d_tile)
                ],
            )
            nisa.tensor_copy(
                dst=dst_5d[:, d_idx, :, head_idx, :],
                src=psum.reshape((d_tile, batch, s_active)),
            )


@nki.jit
def block_kv_decode_attention(
    q: nl.ndarray,
    k_active: nl.ndarray,
    v_active: nl.ndarray,
    k_cache: nl.ndarray,
    v_cache: nl.ndarray,
    active_blocks_table: nl.ndarray,
    pos_ids: nl.ndarray,
    active_mask: nl.ndarray,
) -> nl.ndarray:
    """Decode attention on a block KV cache with precomputed Q, K and V.

    Dimensions:
        B: Batch size.
        S: Active tokens for each sequence (1 for plain decode).
        H: Query heads. Each query head has its own K/V head.
        d: Head dimension. It is 128 or less, or a multiple of 128 up to 512.
        NB: Number of cache blocks.
        BL: Block length.
        M: Blocks in the block table of each sequence.

    Args:
        q: ``[B * S, H * d]`` query. The row order is ``(b, s)``. The caller
            applies RoPE and the softmax scale.
        k_active: ``[B * S, H * d]`` key of the active tokens, after RoPE.
        v_active: ``[B * H, 1, S, d]`` value of the active tokens.
        k_cache: ``[NB, H, BL, d]`` paged key cache.
        v_cache: ``[NB, H, BL, d]`` paged value cache.
        active_blocks_table: ``[B * H, M]`` int32 table. Entry ``(b * H + h, i)``
            is ``block * H + h``. A value of -1 marks an inactive block.
        pos_ids: ``[B * H, S]`` float32 count of prior tokens of each query.
            Prior slot ``j`` is visible when ``j < pos``.
        active_mask: ``[S, B * H, 1, S]`` float32 causal mask of the active
            tokens. The value is 1 at ``[k, b, 0, q]`` when ``k <= q``.

    Returns:
        ``[B * H, 1, d, S]`` attention output in the dtype of ``q``.

    Notes:
        - ``attention_tkg`` puts the active K/V in the last S slots of the
          gathered prior. The caller must keep ``pos + S <= M * BL``.
        - ``M * BL`` must be a multiple of 256, so that the LNC2 split of the
          prior can tile it.

    Pseudocode:
        q_sb = d_tiled_transpose(q)
        k_sb = d_tiled_transpose(k_active)
        out = attention_tkg(q_sb, k_sb, v_active, k_cache, v_cache, mask(pos_ids))
    """
    tokens, q_width = q.shape
    num_blocks, n_heads, block_len, d_head = k_cache.shape
    folded_batch, s_active = pos_ids.shape
    blocks_per_seq = active_blocks_table.shape[1]
    batch = tokens // s_active

    kernel_assert(tokens <= P_MAX, f"B * S ({tokens}) must be {P_MAX} or less.")
    kernel_assert(q_width == n_heads * d_head, "q width must equal H * d.")
    kernel_assert(k_active.shape[1] == q_width, "k_active width must equal H * d.")
    kernel_assert(folded_batch == batch * n_heads, "pos_ids rows must equal B * H.")
    kernel_assert(
        active_blocks_table.shape[0] == folded_batch,
        "active_blocks_table rows must equal B * H.",
    )
    kernel_assert(
        d_head <= P_MAX or (d_head % P_MAX == 0 and d_head <= MAX_D_HEAD),
        f"Head dim {d_head} must be {P_MAX} or less, or a multiple of {P_MAX} up to {MAX_D_HEAD}.",
    )

    d_tile = min(d_head, P_MAX)
    n_d_tiles = d_head // d_tile
    s_prior = blocks_per_seq * block_len

    sbm = create_auto_alloc_manager(logger=get_logger("block-kv-decode-attn"))
    sbm.open_scope(name="block-kv-decode-attn-scope")

    # Load the token rows. Tokens go on the partitions.
    q_rows = sbm.alloc_stack((tokens, q_width), dtype=q.dtype, buffer=nl.sbuf)
    k_rows = sbm.alloc_stack((tokens, q_width), dtype=k_active.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_rows, src=q[0:tokens, 0:q_width])
    nisa.dma_copy(dst=k_rows, src=k_active[0:tokens, 0:q_width])

    # Move d to the partitions. The (b, h) order equals the folded batch order.
    q_sb = sbm.alloc_stack(
        (d_tile, n_d_tiles * folded_batch * s_active), dtype=q.dtype, buffer=nl.sbuf
    )
    k_sb = sbm.alloc_stack(
        (d_tile, n_d_tiles * folded_batch * s_active),
        dtype=k_active.dtype,
        buffer=nl.sbuf,
    )
    _transpose_heads_to_d_tiled(q_rows, q_sb, n_heads, d_head, batch, s_active)
    _transpose_heads_to_d_tiled(k_rows, k_sb, n_heads, d_head, batch, s_active)

    # Fold the heads into the block pool. Pool index = block * H + h.
    k_prior = k_cache.reshape((num_blocks * n_heads, block_len, d_head))
    v_prior = v_cache.reshape((num_blocks * n_heads, block_len, d_head))

    out = nl.ndarray(
        (folded_batch, 1, d_head, s_active), dtype=q.dtype, buffer=nl.shared_hbm
    )

    cfg = AttnTKGConfig(
        bs=folded_batch,
        q_head=1,
        s_active=s_active,
        curr_sprior=s_prior,
        full_sprior=s_prior,
        d_head=d_head,
        block_len=block_len,
        # Block KV loads always transpose K.
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=True,
        fuse_rope=False,
        use_gpsimd_sb2sb=True,
        qk_in_sb=True,
        k_out_in_sb=False,
        # The d-tiled store of attention_tkg writes to HBM only.
        out_in_sb=False,
        enable_fa_s_prior_tiling=True,
        fp8_packed=False,
    )

    attention_tkg(
        q=q_sb,
        k_active=k_sb,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=active_mask,
        out=out,
        cfg=cfg,
        sbm=sbm,
        rope_pos_ids=pos_ids,
        active_blocks_table=active_blocks_table,
    )

    sbm.close_scope()
    return out
