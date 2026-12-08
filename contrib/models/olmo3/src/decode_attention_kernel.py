# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention over the paged KV cache for a Q, K and V that the caller prepared.

``NF.attention_decode`` fuses the QKV projection, a per-head QK norm and RoPE
in front of the attention. OLMo-3 applies its QK norm over the full width of
all heads, which needs a TP collective between the projection and RoPE, so it
cannot use the fused path. This module runs the same nkilib ``attention_tkg``
decode kernel on the Q, K and V that the model has already projected,
normalized and rotated. When the kernel does not support the inputs, a torch
implementation gives the same result.

The kernel folds the KV heads into the batch dimension, as
``attention_block_tkg`` does. The KV cache is a 4D block cache
``[num_blocks, kv_heads, block_len, d_head]``.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from torch import Tensor

from nkilib.core.attention.attention_tkg import attention_tkg
from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.common_types import DtypeMode
from nkilib.core.utils.logging import get_logger

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.functional.attention.attention_decode_mask import (
    gen_attention_decode_mask,
    maybe_transpose_mask_for_qk_swap,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

_PMAX = 128
# attention_tkg is a token-generation kernel. Keep the active length small.
_MAX_S_ACTIVE = 8


@nki.jit
def _attention_decode_prenormed_kernel(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    mask: Tensor,
    active_blocks_table: Tensor,
    softmax_scale: float = 1.0,
    q_per_group: int = 1,
    s_active: int = 1,
):
    """Run attention_tkg on folded Q, K and V with a block KV cache.

    Args:
        q: [d_head, B_folded * q_per_group * s_active] @ HBM, after RoPE.
        k_active: [d_head, B_folded * s_active] @ HBM, after RoPE.
        v_active: [B_folded, 1, s_active, d_head] @ HBM.
        k_cache: [num_blocks, kv_heads, block_len, d_head] @ HBM.
        v_cache: [num_blocks, kv_heads, block_len, d_head] @ HBM.
        mask: [S_ctx, B_folded, q_per_group, s_active] @ HBM, or the QK-swap
            layout [B_folded, q_per_group, s_active, S_ctx].
        active_blocks_table: [B_folded, num_active_blocks] int32 @ HBM. Each
            entry is an index into the folded pool ``[num_blocks * kv_heads]``.
        softmax_scale: Scale for the QK product.
        q_per_group: Number of Q heads for each KV head.
        s_active: Number of active tokens for each sequence.

    Returns:
        [B_folded, q_per_group, d_head, s_active] @ HBM.
    """
    d_head = q.shape[0]
    n_q = q.shape[1]
    n_k = k_active.shape[1]
    B_folded = v_active.shape[0]
    num_blocks = k_cache.shape[0]
    kv_heads = k_cache.shape[1]
    block_len = k_cache.shape[2]
    S_ctx = active_blocks_table.shape[1] * block_len

    sbm = create_auto_alloc_manager(logger=get_logger("attn-decode-prenormed"))
    sbm.open_scope(name="attn-decode-prenormed-scope")

    # attention_tkg reads Q and K from SBUF (qk_in_sb=True).
    q_sb = sbm.alloc_stack((d_head, n_q), dtype=q.dtype, buffer=nl.sbuf, name="q_sb")
    nisa.dma_copy(dst=q_sb, src=q)
    k_sb = sbm.alloc_stack(
        (d_head, n_k), dtype=k_active.dtype, buffer=nl.sbuf, name="k_sb"
    )
    nisa.dma_copy(dst=k_sb, src=k_active)
    # attention_tkg expects a Q that has the softmax scale.
    nisa.tensor_scalar(dst=q_sb, data=q_sb, op0=nl.multiply, operand0=softmax_scale)

    out = nl.ndarray(
        (B_folded, q_per_group, d_head, s_active),
        dtype=q.dtype,
        buffer=nl.shared_hbm,
        name="attn_decode_prenormed_out",
    )

    # Merge the KV-head dimension into the block dimension (head inner).
    k_prior = k_cache.reshape((num_blocks * kv_heads, block_len, d_head))
    v_prior = v_cache.reshape((num_blocks * kv_heads, block_len, d_head))

    cfg = AttnTKGConfig(
        bs=B_folded,
        q_head=q_per_group,
        s_active=s_active,
        curr_sprior=S_ctx,
        full_sprior=S_ctx,
        d_head=d_head,
        block_len=block_len,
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
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=mask,
        out=out,
        cfg=cfg,
        sbm=sbm,
        rope_pos_ids=None,
        start_pos_ids=None,
        sink=None,
        active_blocks_table=active_blocks_table,
        max_context_len=None,
        dtype_mode=DtypeMode.NON_OCP,
    )
    sbm.close_scope()
    return out


def _can_use_kernel(
    q: Tensor,
    k_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
) -> bool:
    """Return True when the attention_tkg kernel supports the inputs."""
    if not can_run_kernel(q):
        return False
    if q.dim() != 4 or k_active.dim() != 4 or k_cache.dim() != 4:
        return False
    if block_table.dim() != 2:
        return False
    if k_cache.shape != v_cache.shape:
        return False
    B, Hq, S, d_head = q.shape
    kv_heads = k_cache.shape[1]
    block_len = k_cache.shape[2]
    if Hq % kv_heads != 0 or k_active.shape[1] != kv_heads:
        return False
    if d_head > _PMAX or d_head % 2 != 0 or k_cache.shape[-1] != d_head:
        return False
    if S > _MAX_S_ACTIVE:
        return False
    # The mask kernel needs a context length that is a multiple of 128.
    if (block_table.shape[-1] * block_len) % _PMAX != 0:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if k_active.dtype != q.dtype or k_cache.dtype != q.dtype:
        return False
    return True


def _torch_attention_decode_prenormed_impl(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    sliding_window: Optional[int],
) -> Tensor:
    """Torch fallback. It gives the same result as the kernel.

    The kernel puts the active tokens in the last ``S`` slots of the ``S_ctx``
    context. This function keeps all ``S_ctx`` prior slots and appends the
    active tokens after them. The prior keys before the first active position
    are valid. Each of these keys is before slot ``S_ctx - S``, so the two
    layouts give the same result. A sliding window also masks the keys before
    ``pos - window + 1``. The positions stay int32.
    """
    B, Hq, S, d_head = q.shape
    num_blocks, kv_heads, block_len, _ = k_cache.shape
    n_blocks = block_table.shape[-1]
    S_ctx = n_blocks * block_len

    idx = torch.clamp(block_table.to(torch.int64), 0, num_blocks - 1).reshape(-1)
    k_prior = torch.index_select(k_cache, 0, idx)
    v_prior = torch.index_select(v_cache, 0, idx)
    # [B * blocks, kvh, bl, d] -> [B, kvh, S_ctx, d]
    k_prior = (
        k_prior.view(B, n_blocks, kv_heads, block_len, d_head)
        .permute(0, 2, 1, 3, 4)
        .reshape(B, kv_heads, S_ctx, d_head)
    )
    v_prior = (
        v_prior.view(B, n_blocks, kv_heads, block_len, d_head)
        .permute(0, 2, 1, 3, 4)
        .reshape(B, kv_heads, S_ctx, d_head)
    )

    pos = positions.view(B, S).to(torch.int32)
    key_pos = torch.arange(S_ctx, dtype=torch.int32, device=q.device)
    prior_valid = key_pos.view(1, 1, S_ctx) < pos[:, :1].unsqueeze(-1)
    if sliding_window is not None:
        window_start = pos.unsqueeze(-1) - sliding_window  # [B, S, 1]
        prior_valid = prior_valid & (key_pos.view(1, 1, S_ctx) > window_start)
    else:
        prior_valid = prior_valid.expand(B, S, S_ctx)
    active_idx = torch.arange(S, dtype=torch.int32, device=q.device)
    active_valid = active_idx.view(1, S) <= active_idx.view(S, 1)
    active_valid = active_valid.unsqueeze(0).expand(B, S, S)
    valid = torch.cat([prior_valid, active_valid], dim=-1)  # [B, S, S_ctx + S]

    # A masked stale row can hold NaN. Set the rows that are not valid to zero.
    v_prior = torch.where(
        (key_pos.view(1, S_ctx) < pos[:, :1]).view(B, 1, S_ctx, 1),
        v_prior,
        torch.zeros_like(v_prior),
    )

    group = Hq // kv_heads
    keys = torch.cat([k_prior, k_active], dim=2).float()
    values = torch.cat([v_prior, v_active], dim=2).float()
    if group > 1:
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
    scores = torch.matmul(q.float(), keys.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, values)  # [B, Hq, S, d]
    return out.transpose(2, 3).to(q.dtype).contiguous()  # [B, Hq, d, S]


def attention_decode_prenormed(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    sliding_window: Optional[int] = None,
) -> Tensor:
    """Compute decode attention for a Q, K and V that the caller prepared.

    The function selects the nkilib ``attention_tkg`` kernel when the inputs
    satisfy its constraints. Otherwise, it uses a torch implementation.

    The function reads the prior K and V from the block cache. It does not
    write the active K and V into the cache. The caller writes them.

    The active tokens use the last ``S`` slots of the ``S_ctx`` context, where
    ``S_ctx = num_active_blocks * block_len``. Thus the prior context of each
    sequence must be shorter than ``S_ctx - S + 1`` tokens.

    Args:
        q: [B, Hq, S, d_head]. Q after the QK transformation and RoPE.
        k_active: [B, kv_heads, S, d_head]. Active K after RoPE.
        v_active: [B, kv_heads, S, d_head]. Active V.
        k_cache: [num_blocks, kv_heads, block_len, d_head]. Block K cache.
        v_cache: [num_blocks, kv_heads, block_len, d_head]. Block V cache.
        block_table: [B, num_active_blocks]. Block indices into the cache. An
            inactive entry is -1.
        positions: [B, S] or [B * S]. Position of each active token.
        scale: Softmax scale for the QK product.
        sliding_window: Window size. Key ``j`` is valid for the query at
            position ``p`` when ``j > p - sliding_window``. None gives full
            causal attention.

    Returns:
        [B, Hq, d_head, S] in the dtype of ``q``. This is the BNdS layout of
        ``NF.o_proj``.

    Example:
        >>> import torch
        >>> B, Hq, kvh, S, d, nb, bl = 1, 2, 2, 1, 128, 8, 32
        >>> q = torch.randn(B, Hq, S, d, dtype=torch.bfloat16)
        >>> k = torch.randn(B, kvh, S, d, dtype=torch.bfloat16)
        >>> v = torch.randn(B, kvh, S, d, dtype=torch.bfloat16)
        >>> kc = torch.randn(nb, kvh, bl, d, dtype=torch.bfloat16)
        >>> vc = torch.randn(nb, kvh, bl, d, dtype=torch.bfloat16)
        >>> table = torch.arange(4, dtype=torch.int32).view(1, 4)
        >>> pos = torch.tensor([[40]])
        >>> out = attention_decode_prenormed(q, k, v, kc, vc, table, pos, d**-0.5)
        >>> out.shape
        torch.Size([1, 2, 128, 1])
    """
    B, Hq, S, d_head = q.shape
    positions = positions.reshape(B, S)

    if not _can_use_kernel(q, k_active, k_cache, v_cache, block_table):
        return _torch_attention_decode_prenormed_impl(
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

    kv_heads = k_cache.shape[1]
    block_len = k_cache.shape[2]
    q_per_group = Hq // kv_heads
    B_folded = B * kv_heads
    S_ctx = block_table.shape[-1] * block_len

    # Fold the KV heads into the batch. Q head h belongs to KV head
    # h // q_per_group, so the (B, Hq) order is the (B_folded, q_per_group) order.
    q_folded = q.permute(3, 0, 1, 2).reshape(d_head, B_folded * q_per_group * S)
    k_folded = k_active.permute(3, 0, 1, 2).reshape(d_head, B_folded * S)
    v_folded = v_active.reshape(B_folded, 1, S, d_head)

    # Per-head pool table: entry (b, h) is base * kv_heads + h. Keep -1.
    base = block_table.to(torch.int32).unsqueeze(1)  # [B, 1, nb]
    head = torch.arange(kv_heads, dtype=torch.int32, device=q.device).view(1, -1, 1)
    table_folded = (
        torch.where(base == -1, base, base * kv_heads + head)
        .reshape(B_folded, block_table.shape[-1])
        .contiguous()
    )

    # The mask uses the folded geometry, because attention_tkg checks it
    # against the folded batch and the heads of one group.
    pos_folded = (
        positions.unsqueeze(1).expand(B, kv_heads, S).reshape(1, B_folded * S)
    ).to(torch.float32)
    start_folded = None
    # A window that is not smaller than the context masks no key.
    if sliding_window is not None and sliding_window < S_ctx:
        start_folded = torch.clamp(pos_folded - (sliding_window - 1), min=0.0)
    mask = gen_attention_decode_mask(
        pos_ids=pos_folded,
        bs=B_folded,
        q_head=q_per_group,
        s_active=S,
        s_prior=S_ctx,
        start_pos=start_folded,
        block_len=block_len,
    )
    mask = maybe_transpose_mask_for_qk_swap(mask, d_head=d_head)

    out = wrap_nki(_attention_decode_prenormed_kernel)[get_logical_nc_config()](
        q_folded.contiguous(),
        k_folded.contiguous(),
        v_folded.contiguous(),
        k_cache,
        v_cache,
        mask,
        table_folded,
        softmax_scale=float(scale),
        q_per_group=q_per_group,
        s_active=S,
    )
    # [B_folded, q_per_group, d, S] -> [B, Hq, d, S]
    return out.reshape(B, Hq, d_head, S)
