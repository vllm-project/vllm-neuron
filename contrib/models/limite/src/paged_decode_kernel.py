# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention core over the paged KV cache, on the nkilib ``attention_tkg`` kernel.

This module runs only the attention core of a decode step:
``softmax(scale * Q @ K^T + mask) @ V`` over a paged block KV cache plus the
K/V of the active tokens. The caller computes Q, K and V, and the caller
writes the cache. The Limite attention then applies its own operations before
and after the core: a value embedding that changes V before the cache write,
the exclusive self attention and an output gate before the output projection.
The fused ``vllm_neuron.functional.attention_decode`` kernel cannot express
these operations, and vLLM Neuron 0.32.0.1.3.0 has no function for the core
alone, so this folder has its own.

Mask rules (the rules of ``attention_tkg`` with ``use_pos_id=True``):

- A query of sequence ``b`` sees the cache keys at logical positions
  ``k < positions[b, 0]``. The cache must hold these keys.
- The query sees the active tokens of its own sequence causally.
- With ``sliding_window = W``, a query at position ``p`` also needs
  ``k >= p - (W - 1)``. Thus it sees ``W`` keys, itself included. This is the
  convention of ``flash_attention`` and ``segmented_attention``.

The kernel supports one KV head for each call. The wrapper folds the KV heads
into the batch dimension. KV head ``h`` of block ``n`` is physical block
``n * kv_heads + h`` of the cache view ``[num_blocks * kv_heads, block_size, D]``
(``build_per_head_block_table`` of ``vllm_neuron.model.kv_cache``).

If the kernel cannot serve a call (CPU mode without the NKI simulator, or a
shape that the kernel does not support), the wrapper uses an inline torch
implementation with the same mask rules. See ``_can_use_paged_decode_kernel``.
"""

import logging
import math

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron.model.kv_cache import build_per_head_block_table
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

_PMAX = 128
_MAX_D_HEAD = 128
# A finite fill keeps a fully masked row (a padding row) free of NaN.
_MASK_FILL = -1.0e30
# The key position of a key that no query can see. It is larger than each
# query position, so one compare removes the key.
_INVALID_POS = 1 << 22

# Build the kernel at module import from the installed nkilib. Guard the
# import, so that an environment without NKI still loads the module and uses
# the torch implementation.
_attention_decode_core_kernel = None
_wrapped_attention_decode_core = None
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.attention.attention_tkg import attention_tkg
    from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
    from nkilib.core.utils.allocator import create_auto_alloc_manager

    @nki.jit
    def _attention_decode_core_kernel(
        q_t,
        k_t,
        v_active,
        k_prior,
        v_prior,
        active_mask,
        active_blocks_table,
        pos_ids,
        start_pos_ids=None,
        q_head: int = 1,
        block_len: int = 32,
    ):
        """Load Q and the active K into SBUF, then run ``attention_tkg``.

        Args:
            q_t: [d, B * q_head * S] @ HBM. Pre-scaled Q. Index
                ``b * q_head * S + h * S + s``.
            k_t: [d, B * S] @ HBM. Active K. Index ``b * S + s``.
            v_active: [B, 1, S, d] @ HBM. Active V.
            k_prior: [num_blocks, block_len, d] @ HBM. Key cache.
            v_prior: [num_blocks, block_len, d] @ HBM. Value cache.
            active_mask: [S, B, q_head, S] @ HBM. Causal mask of the active
                tokens.
            active_blocks_table: [B, W] int32 @ HBM. -1 is an inactive block.
            pos_ids: [B, S] float32 @ HBM. The prior-token count of each query.
            start_pos_ids: Optional [B, S] float32 @ HBM. The first visible key
                position of each query (inclusive).
            q_head: Q heads for each KV head.
            block_len: Tokens in each cache block.

        Returns:
            out: [B, q_head, d, S] @ HBM.
        """
        d_head = q_t.shape[0]
        bs = active_blocks_table.shape[0]
        s_active = k_t.shape[1] // bs
        curr_sprior = active_blocks_table.shape[1] * block_len

        sbm = create_auto_alloc_manager()
        sbm.open_scope(name="attn-decode-core-scope")

        q_sb = sbm.alloc_stack(
            (d_head, bs * q_head * s_active), dtype=q_t.dtype, buffer=nl.sbuf
        )
        nisa.dma_copy(dst=q_sb, src=q_t)
        k_sb = sbm.alloc_stack((d_head, bs * s_active), dtype=k_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_sb, src=k_t)

        out = nl.ndarray(
            (bs, q_head, d_head, s_active), dtype=q_t.dtype, buffer=nl.shared_hbm
        )

        cfg = AttnTKGConfig(
            bs=bs,
            q_head=q_head,
            s_active=s_active,
            curr_sprior=curr_sprior,
            full_sprior=curr_sprior,
            d_head=d_head,
            block_len=block_len,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            fuse_rope=False,
            use_gpsimd_sb2sb=True,
            qk_in_sb=True,
            k_out_in_sb=False,
            out_in_sb=False,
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
            start_pos_ids=start_pos_ids,
            active_blocks_table=active_blocks_table,
        )

        sbm.close_scope()
        return out

    _wrapped_attention_decode_core = wrap_nki(_attention_decode_core_kernel)
except Exception as e:  # noqa: BLE001
    logger.debug("attention_tkg decode core is not available. Torch is used: %s", e)


def _can_use_paged_decode_kernel(
    q: Tensor,
    k_cache: Tensor,
    block_size: int,
    sliding_window: int | None,
) -> bool:
    """Return True if the ``attention_tkg`` kernel can serve this call.

    Example:
        >>> _can_use_paged_decode_kernel(q, k_cache, 32, None)
        False
    """
    if not can_run_kernel(q):
        return False
    if _wrapped_attention_decode_core is None:
        return False
    s_active, d_head = q.shape[1], q.shape[3]
    if d_head > _MAX_D_HEAD:
        return False
    if q.dtype != torch.bfloat16 or k_cache.dtype != q.dtype:
        return False
    # The kernel applies the window to the prior keys only. The active keys
    # must all fit in the window.
    if sliding_window and s_active > sliding_window:
        return False
    if (_PMAX % block_size != 0) and (block_size % _PMAX != 0):
        return False
    return True


def _padded_table_width(width: int, s_active: int, block_size: int) -> int:
    """Return the block-table width that the kernel needs.

    The kernel puts the active tokens at the tail of the context, so add the
    blocks for ``s_active`` slots after the last cache key. Each LNC shard of
    the context must also be a multiple of 128 tokens.

    Example:
        >>> _padded_table_width(288, 1, 32)  # at LNC 1
        292
    """
    lnc = get_logical_nc_config()
    multiple = math.lcm(lnc * _PMAX, block_size) // block_size
    needed = width + (s_active + block_size - 1) // block_size
    return (needed + multiple - 1) // multiple * multiple


def _kernel_paged_decode_attention(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    sliding_window: int | None,
) -> Tensor:
    B, S, Hq, D = q.shape
    num_blocks, Hkv, block_size, _ = k_cache.shape
    g = Hq // Hkv
    B_folded = B * Hkv

    # Block table: pad with -1 to the kernel width, then fold the KV heads.
    table = block_table.to(torch.int32)
    width = table.shape[1]
    padded = _padded_table_width(width, S, block_size)
    if padded > width:
        table = torch.cat(
            [
                table,
                torch.full(
                    (B, padded - width), -1, dtype=torch.int32, device=table.device
                ),
            ],
            dim=1,
        )
    if Hkv > 1:
        table = build_per_head_block_table(table, Hkv)
    table = table.reshape(B_folded, padded).contiguous()

    k_prior = k_cache.reshape(num_blocks * Hkv, block_size, D)
    v_prior = v_cache.reshape(num_blocks * Hkv, block_size, D)

    # Q is not scaled inside the kernel (fuse_rope=False). Scale in float32
    # and round once to the cache dtype.
    q_scaled = (q.float() * scale).to(q.dtype)
    # [B, S, Hkv, g, D] -> [D, B, Hkv, g, S] -> [D, B_folded * g * S]
    q_t = (
        q_scaled.reshape(B, S, Hkv, g, D)
        .permute(4, 0, 2, 3, 1)
        .reshape(D, B_folded * g * S)
    )
    # [B, S, Hkv, D] -> [D, B, Hkv, S] -> [D, B_folded * S]
    k_t = k_active.to(q.dtype).permute(3, 0, 2, 1).reshape(D, B_folded * S)
    # [B, S, Hkv, D] -> [B, Hkv, S, D] -> [B_folded, 1, S, D]
    v_t = v_active.to(q.dtype).permute(0, 2, 1, 3).reshape(B_folded, 1, S, D)

    # active_mask[k, b, h, q] = 1 when the active key k <= the active query q.
    triu = torch.triu(torch.ones(S, S, dtype=torch.float32, device=q.device))
    active_mask = triu[:, None, None, :].expand(S, B_folded, g, S).contiguous()

    pos = positions.reshape(B, S).to(torch.float32)
    pos_ids = pos.repeat_interleave(Hkv, dim=0).contiguous()
    start_pos_ids = None
    if sliding_window:
        start = torch.clamp(pos - float(sliding_window - 1), min=0.0)
        start_pos_ids = start.repeat_interleave(Hkv, dim=0).contiguous()

    out = _wrapped_attention_decode_core[get_logical_nc_config()](
        q_t=q_t.contiguous(),
        k_t=k_t.contiguous(),
        v_active=v_t.contiguous(),
        k_prior=k_prior,
        v_prior=v_prior,
        active_mask=active_mask,
        active_blocks_table=table,
        pos_ids=pos_ids,
        start_pos_ids=start_pos_ids,
        q_head=g,
        block_len=block_size,
    )
    # [B_folded, g, D, S] -> [B, Hkv, g, D, S] -> [B, S, Hq, D]
    return out.reshape(B, Hkv, g, D, S).permute(0, 4, 1, 2, 3).reshape(B, S, Hq, D)


def _torch_paged_decode_attention(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    sliding_window: int | None,
) -> Tensor:
    """Torch implementation with the mask rules of the kernel.

    The scores are computed in float32, as the kernel accumulates them. The
    mask uses one compare on key positions and no broadcast boolean AND,
    which the Neuron compiler can lower incorrectly.
    """
    B, S, Hq, D = q.shape
    _, Hkv, block_size, _ = k_cache.shape
    g = Hq // Hkv
    table = block_table.to(torch.long)
    width = table.shape[1]
    ctx = width * block_size
    keys = ctx + S

    valid_block = table >= 0
    safe_table = torch.where(valid_block, table, torch.zeros_like(table))
    # [B, W, Hkv, bs, D] -> [B, Hkv, W * bs, D]
    k_ctx = (
        k_cache[safe_table].permute(0, 2, 1, 3, 4).reshape(B, Hkv, ctx, D).to(q.dtype)
    )
    v_ctx = (
        v_cache[safe_table].permute(0, 2, 1, 3, 4).reshape(B, Hkv, ctx, D).to(q.dtype)
    )
    k_all = torch.cat([k_ctx, k_active.to(q.dtype).permute(0, 2, 1, 3)], dim=2)
    v_all = torch.cat([v_ctx, v_active.to(q.dtype).permute(0, 2, 1, 3)], dim=2)

    # [B, S, Hkv, g, D] -> [B, Hkv, g * S, D]
    q_grouped = (
        q.reshape(B, S, Hkv, g, D).permute(0, 2, 3, 1, 4).reshape(B, Hkv, g * S, D)
    )
    scores = (
        torch.matmul(q_grouped.float(), k_all.float().transpose(-1, -2)) * scale
    ).reshape(B, Hkv, g, S, keys)

    step_pos = positions.reshape(B, S).to(torch.int32)
    invalid = torch.full_like(step_pos[:, :1], _INVALID_POS)
    prior_len = step_pos[:, :1]
    k_pos = torch.arange(ctx, dtype=torch.int32, device=q.device).reshape(1, ctx)
    cache_pos = torch.where(k_pos < prior_len, k_pos, invalid)
    cache_pos = torch.where(
        valid_block.repeat_interleave(block_size, dim=1), cache_pos, invalid
    )
    kv_pos = torch.cat([cache_pos, step_pos], dim=1)

    rel = step_pos.reshape(B, 1, 1, S, 1) - kv_pos.reshape(B, 1, 1, 1, keys)
    if sliding_window:
        span = sliding_window - 1
        # 0 <= rel <= span is the same as |2 * rel - span| <= span.
        allowed = torch.abs(2 * rel - span) <= span
    else:
        allowed = rel >= 0
    scores = torch.where(allowed, scores, torch.full_like(scores, _MASK_FILL))

    probs = torch.softmax(scores, dim=-1).to(q.dtype)
    # A masked key has a probability of 0, but 0 * NaN is NaN. Set V to 0 at
    # each invalid key. An invalid slot can hold stale data.
    key_ok = (kv_pos < _INVALID_POS).reshape(B, 1, keys, 1)
    v_all = torch.where(key_ok, v_all, torch.zeros_like(v_all))
    attn = torch.matmul(probs.reshape(B, Hkv, g * S, keys), v_all)
    # [B, Hkv, g * S, D] -> [B, S, Hq, D]
    return attn.reshape(B, Hkv, g, S, D).permute(0, 3, 1, 2, 4).reshape(B, S, Hq, D)


def paged_decode_attention(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    sliding_window: int | None = None,
) -> Tensor:
    """Run the decode attention core over a paged KV cache.

    The function does not write the cache. Write the active K/V into the cache
    before or after the call. The mask removes the slots of the active tokens
    from the cache keys, so both orders give the same result.

    Args:
        q: [B, S, Hq, D] post-RoPE queries of the active tokens.
        k_active: [B, S, Hkv, D] post-RoPE keys of the active tokens.
        v_active: [B, S, Hkv, D] values of the active tokens.
        k_cache: [num_blocks, Hkv, block_size, D] key cache.
        v_cache: [num_blocks, Hkv, block_size, D] value cache.
        block_table: [B, W] logical-to-physical block table. -1 is an
            inactive block.
        positions: [B, S] absolute position of each active token.
            ``positions[b, 0]`` is the number of cache keys of sequence ``b``.
        scale: Softmax scale.
        sliding_window: Number of visible keys, the query included. None or 0
            gives full causal attention.

    Returns:
        [B, S, Hq, D] attention output in the dtype of ``q``.

    Example:
        >>> q = torch.randn(2, 1, 5, 128, dtype=torch.bfloat16)
        >>> k = torch.randn(2, 1, 1, 128, dtype=torch.bfloat16)
        >>> v = torch.randn(2, 1, 1, 128, dtype=torch.bfloat16)
        >>> cache = torch.zeros(8, 1, 32, 128, dtype=torch.bfloat16)
        >>> table = torch.tensor([[1, 2], [3, -1]])
        >>> pos = torch.tensor([[40], [5]])
        >>> paged_decode_attention(q, k, v, cache, cache, table, pos, 0.1).shape
        torch.Size([2, 1, 5, 128])
    """
    block_size = k_cache.shape[2]
    if _can_use_paged_decode_kernel(q, k_cache, block_size, sliding_window):
        return _kernel_paged_decode_attention(
            q,
            k_active,
            v_active,
            k_cache,
            v_cache,
            block_table,
            positions,
            scale,
            sliding_window,
        )
    return _torch_paged_decode_attention(
        q,
        k_active,
        v_active,
        k_cache,
        v_cache,
        block_table,
        positions,
        scale,
        sliding_window,
    )
