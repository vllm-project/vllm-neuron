# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch decode attention for partial rotary, used when the NKI decode kernel cannot run.

Adapted from ``_torch_apply_rope`` and ``_torch_attention_decode_impl`` in
``vllm_neuron/functional/attention/attention_decode.py``, reduced to the one
call that ``StableLmAttention.forward_decode`` makes.

Why a copy: the model passes ``cos``/``sin`` with ``rotary_half`` rows (32),
fewer than ``d_head // 2`` (40), because the decode kernel needs a 32-aligned
rotary half (see the module docstring of ``model.py``). The kernel accepts any
``rotary_half <= d_head // 2`` and rotates the first ``2 * rotary_half``
channels. The torch fallback inside ``NF.attention_decode`` expands ``cos`` to
``2 * rotary_half`` channels and multiplies it with the full ``d_head``, so in
CPU mode it stops with a shape error. This file keeps the same inputs and
outputs as that fallback, and adds two changes:

- RoPE rotates the first ``2 * rotary_half`` channels and passes the other
  channels through, as the kernel does.
- The attention scores are computed in FP32, as the kernel accumulates them.

The supported call is the one of the model: block KV cache
``[num_blocks, kv_heads, block_len, d_head]``, the shared 2D block table, an
explicit mask from ``NF.gen_attention_decode_mask(kv_heads=...)``, no norms, no
biases, no sink, no FP8 and no cache update (the caller writes the new K/V).
"""

import torch
from torch import Tensor

from vllm_neuron.functional.attention.attention_decode_mask import (
    P_MAX,
    _resize_block_len,
)


def _rotate_half(x: Tensor) -> Tensor:
    """Rotate half the channels of ``x`` (contiguous layout)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_decode(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply RoPE in the decode kernel layout (``rope_contiguous_layout=True``).

    Args:
        q: ``[B, q_heads, S_tkg, d_head]``.
        k: ``[B, kv_heads, S_tkg, d_head]``.
        cos: ``[rotary_half, B, S_tkg]``. ``rotary_half`` is ``d_head // 2``
            for full rotary. A smaller value rotates the first
            ``2 * rotary_half`` channels and keeps the other channels.
        sin: ``[rotary_half, B, S_tkg]``.

    Returns:
        ``(q, k)`` with RoPE applied, in the shapes and dtype of the inputs.

    Example::

        >>> q, k = apply_rope_decode(q, k, cos, sin)  # cos: [32, 1, 1], d_head 80
    """
    rotary_dim = 2 * cos.shape[0]
    if rotary_dim < q.shape[-1]:
        q_rot, k_rot = apply_rope_decode(
            q[..., :rotary_dim], k[..., :rotary_dim], cos, sin
        )
        return (
            torch.cat([q_rot, q[..., rotary_dim:]], dim=-1),
            torch.cat([k_rot, k[..., rotary_dim:]], dim=-1),
        )

    # [rotary_half, B, S] -> [B, 1, S, rotary_half] -> [B, 1, S, rotary_dim]
    cos_r = cos.permute(1, 2, 0).unsqueeze(1)
    sin_r = sin.permute(1, 2, 0).unsqueeze(1)
    cos_full = torch.cat([cos_r, cos_r], dim=-1).to(q.dtype)
    sin_full = torch.cat([sin_r, sin_r], dim=-1).to(q.dtype)
    q_rotated = q * cos_full + _rotate_half(q) * sin_full
    k_rotated = k * cos_full + _rotate_half(k) * sin_full
    return q_rotated, k_rotated


def torch_attention_decode(
    X: Tensor,
    W_qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    active_blocks_table: Tensor,
    K_cache: Tensor,
    V_cache: Tensor,
    attention_mask: Tensor,
    softmax_scale: float,
    W_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run one decode attention step in torch: QKV, RoPE, attention and O proj.

    The inputs are the ones that ``NF.attention_decode`` takes for this model.

    Args:
        X: ``[B, S_tkg, H]`` hidden states.
        W_qkv: ``[H, (q_heads + 2 * kv_heads) * d_head]`` fused QKV weight.
        cos, sin: ``[rotary_half, B, S_tkg]`` RoPE tables.
        active_blocks_table: ``[B, num_blocks]`` block table; -1 marks an
            unused entry.
        K_cache, V_cache: ``[num_blocks_total, kv_heads, block_len, d_head]``.
        attention_mask: ``[S_ctx, B, q_heads, S_tkg]`` from
            ``NF.gen_attention_decode_mask`` with ``kv_heads`` of the cache.
        softmax_scale: Scale of the attention scores.
        W_out: ``[q_heads * d_head, H]`` output projection.

    Returns:
        ``(output [B * S_tkg, H], K_new [d_head, B * kv_heads, S_tkg],
        V_new [B, kv_heads, S_tkg, d_head])``, the output layout of the kernel.
        The caller writes ``K_new`` and ``V_new`` into the cache.

    Example::

        >>> out, k_new, v_new = torch_attention_decode(X, W_qkv, cos, sin, ...)
    """
    B, S_tkg, _ = X.shape
    _, kv_heads, block_len, d_head = V_cache.shape
    q_heads = W_qkv.shape[1] // d_head - 2 * kv_heads
    num_kv_groups = q_heads // kv_heads

    # QKV projection and split to [B, heads, S_tkg, d_head].
    qkv = X @ W_qkv
    q_end = q_heads * d_head
    k_end = q_end + kv_heads * d_head
    q = qkv[..., :q_end].view(B, S_tkg, q_heads, d_head).transpose(1, 2)
    k = qkv[..., q_end:k_end].view(B, S_tkg, kv_heads, d_head).transpose(1, 2)
    v = qkv[..., k_end:].view(B, S_tkg, kv_heads, d_head).transpose(1, 2)

    q, k = apply_rope_decode(q, k, cos, sin)

    # Gather the context of each request: [B, kv_heads, S_ctx, d_head]. An
    # unused table entry (-1) reads block 0; the mask removes it.
    num_blocks_per_seq = active_blocks_table.shape[-1]
    S_ctx = num_blocks_per_seq * block_len
    flat_idx = active_blocks_table.clamp(min=0).long().reshape(-1)

    def gather(cache: Tensor) -> Tensor:
        blocks = cache.to(X.dtype)[flat_idx]
        blocks = blocks.view(B, num_blocks_per_seq, kv_heads, block_len, d_head)
        return blocks.permute(0, 2, 1, 3, 4).reshape(B, kv_heads, S_ctx, d_head)

    K_ctx = gather(K_cache)
    V_ctx = gather(V_cache)
    # The new tokens take the last S_tkg positions. The mask that
    # gen_attention_decode_mask builds holds their causal pattern there.
    K_ctx[:, :, -S_tkg:, :] = k
    V_ctx[:, :, -S_tkg:, :] = v
    K_full = K_ctx.repeat_interleave(num_kv_groups, dim=1)
    V_full = V_ctx.repeat_interleave(num_kv_groups, dim=1)

    # FP32 scores, as the kernel accumulates them in PSUM.
    scores = torch.matmul(q.float(), K_full.transpose(-2, -1).float()) * softmax_scale

    # The mask is [S_ctx, B, q_heads, S_tkg] in the partition-major layout of
    # the decode kernel. Convert it to the block and offset order of K_ctx.
    resized_bl = _resize_block_len(
        block_len, B, q_heads, S_tkg, S_ctx, kv_heads=kv_heads
    )
    if resized_bl > 0:
        mask = (
            attention_mask.permute(1, 2, 3, 0)
            .reshape(-1, resized_bl, P_MAX)
            .swapaxes(-1, -2)
            .reshape(B, q_heads, S_tkg, S_ctx)
        )
    else:
        mask = attention_mask.permute(1, 2, 3, 0)
    scores = scores.masked_fill(mask == 0, float("-inf"))

    attn_weights = torch.softmax(scores, dim=-1).to(q.dtype)
    attn_out = torch.matmul(attn_weights, V_full)  # [B, q_heads, S_tkg, d_head]

    output = attn_out.transpose(1, 2).reshape(B * S_tkg, q_heads * d_head) @ W_out
    K_new = k.reshape(B * kv_heads, S_tkg, d_head).permute(2, 0, 1).contiguous()
    return output, K_new, v
