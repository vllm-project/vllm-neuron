# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention NKI kernel that takes a precomputed Q, K and V.

This kernel runs the attention core of the nkilib decode megakernel
(``attention_block_tkg``) without its QKV projection. The caller computes Q, K
and V with a separate projection kernel and applies RoPE. The kernel then does
these steps:

1. Load Q and K into SBUF in the layout of ``attention_tkg``.
2. Scale Q by ``softmax_scale`` in the I/O dtype, as the megakernel does.
3. Call nkilib ``attention_tkg`` with the block KV cache. The configuration is
   the same as the configuration that ``attention_block_tkg`` builds for a block
   KV cache, one KV head, and ``d_head <= 128``.

Why a separate kernel: for a small ``B * S``, the megakernel routes its QKV
projection to ``qkv_tkg``. ``qkv_tkg`` adds each array-tiled fp32 PSUM partial
into a bf16 output buffer, so each projection output gets one bf16 rounding for
each partial. A model with a large hidden size and a QKV bias then diverges from
a reference that rounds the projection one time. The caller can use ``qkv_cte``,
which accumulates the full contraction in PSUM, and then call this kernel.

The kernel does not write the KV cache. The caller writes the new K and V into
the cache after the kernel. The mask must hold the active section in its tail,
as ``gen_attention_decode_mask`` gives it. ``attention_tkg`` then puts the
active K and V in the last ``s_active`` slots of the window, the same as the
megakernel.

Layouts
-------
- ``q``: ``[d_head, B * q_heads * S]`` in HBM. The index of column
  ``b * q_heads * S + h * S + s`` is batch ``b``, head ``h`` and token ``s``.
- ``k``: ``[d_head, B * S]`` in HBM. The index of column ``b * S + s`` is batch
  ``b`` and token ``s``.
- ``v``: ``[B, 1, S, d_head]`` in HBM.
- ``K_cache`` and ``V_cache``: ``[num_blocks, block_len, d_head]`` in HBM.
- ``attention_mask``: ``[S_ctx, B, q_heads, S]``, or ``[B, q_heads, S, S_ctx]``
  for the QK-swap path. ``S_ctx = num_active_blocks * block_len``.
- ``active_blocks_table``: int32 ``[B, num_active_blocks]``.
- Output: ``[B, q_heads, d_head, S]`` in HBM.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.attention.attention_tkg import AttnTKGConfig, attention_tkg
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.logging import get_logger

__all__ = ["attention_tkg_qkv_in"]


@nki.jit
def attention_tkg_qkv_in(
    q: nl.ndarray,
    k: nl.ndarray,
    v: nl.ndarray,
    K_cache: nl.ndarray,
    V_cache: nl.ndarray,
    attention_mask: nl.ndarray,
    active_blocks_table: nl.ndarray,
    softmax_scale: float = None,
) -> nl.ndarray:
    """Run decode attention on a precomputed Q, K and V with a block KV cache.

    Args:
        q: ``[d_head, B * q_heads * S]`` query after RoPE, not scaled.
        k: ``[d_head, B * S]`` active key after RoPE.
        v: ``[B, 1, S, d_head]`` active value.
        K_cache: ``[num_blocks, block_len, d_head]`` key cache of one KV head.
        V_cache: ``[num_blocks, block_len, d_head]`` value cache of one KV head.
        attention_mask: ``[S_ctx, B, q_heads, S]`` mask from
            ``gen_attention_decode_mask``. The QK-swap path uses
            ``[B, q_heads, S, S_ctx]``.
        active_blocks_table: int32 ``[B, num_active_blocks]`` block table.
        softmax_scale: Scale for Q. ``None`` gives ``d_head ** -0.5``.

    Returns:
        ``[B, q_heads, d_head, S]`` attention output in the dtype of ``q``.

    Example:
        >>> # out = wrap_nki(attention_tkg_qkv_in)[lnc](q, k, v, kc, vc, mask, table, 0.088)
    """
    d_head, n_q_cols = q.shape
    B, _, S, _ = v.shape
    kernel_assert(
        d_head <= nl.tile_size.pmax,
        f"attention_tkg_qkv_in supports d_head <= {nl.tile_size.pmax}, got {d_head}",
    )
    kernel_assert(
        tuple(k.shape) == (d_head, B * S),
        f"k must have shape ({d_head}, {B * S}), got {k.shape}",
    )
    kernel_assert(
        n_q_cols % (B * S) == 0,
        f"q columns ({n_q_cols}) must be a multiple of B * S ({B * S})",
    )
    q_heads = n_q_cols // (B * S)
    kernel_assert(
        len(V_cache.shape) == 3 and tuple(K_cache.shape) == tuple(V_cache.shape),
        f"K_cache and V_cache must be [num_blocks, block_len, d_head], got "
        f"K={K_cache.shape} V={V_cache.shape}",
    )
    kernel_assert(
        len(active_blocks_table.shape) == 2 and active_blocks_table.shape[0] == B,
        f"active_blocks_table must be [{B}, num_blocks], got {active_blocks_table.shape}",
    )
    blk_len = V_cache.shape[1]
    S_ctx = active_blocks_table.shape[-1] * blk_len

    sbm = create_auto_alloc_manager(logger=get_logger("attn-tkg-qkv-in"))
    sbm.open_scope(name="attn-tkg-qkv-in-scope")

    # Load Q and K into SBUF. attention_tkg needs them in SBUF for a block KV cache.
    q_sb = sbm.alloc_stack((d_head, n_q_cols), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q[0:d_head, 0:n_q_cols])
    k_sb = sbm.alloc_stack((d_head, B * S), dtype=k.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_sb, src=k[0:d_head, 0 : B * S])

    # Scale Q in the I/O dtype. attention_block_tkg does the same before attention_tkg.
    # The NKI kernel frontend compares with ``!= None``.
    scale = softmax_scale if softmax_scale != None else d_head ** (-0.5)  # noqa: E711
    nisa.tensor_scalar(dst=q_sb, data=q_sb, op0=nl.multiply, operand0=scale)

    attn_out = nl.ndarray(
        (B, q_heads, d_head, S),
        dtype=q.dtype,
        buffer=nl.shared_hbm,
        name="attn_tkg_qkv_in_out",
    )

    # Use the configuration of attention_block_tkg for a block KV cache, one KV
    # head, a pre-generated mask, and an HBM output.
    cfg = AttnTKGConfig(
        bs=B,
        q_head=q_heads,
        s_active=S,
        curr_sprior=S_ctx,
        full_sprior=S_ctx,
        d_head=d_head,
        block_len=blk_len,
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=False,
        fuse_rope=False,
        use_gpsimd_sb2sb=True,
        qk_in_sb=True,
        k_out_in_sb=False,
        out_in_sb=False,
        enable_fa_s_prior_tiling=True,
        fp8_packed=False,
        return_cp_softmax_stats=False,
    )

    attention_tkg(
        q=q_sb,
        k_active=k_sb,
        v_active=v,
        k_prior=K_cache,
        v_prior=V_cache,
        mask=attention_mask,
        out=attn_out,
        cfg=cfg,
        sbm=sbm,
        active_blocks_table=active_blocks_table,
    )

    sbm.close_scope()
    return attn_out
