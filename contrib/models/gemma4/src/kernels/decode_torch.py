# SPDX-License-Identifier: Apache-2.0
"""PyTorch decode attention of the Gemma 4 layers (the head_dim 512 default, ``GEMMA4_D256_DECODE=0``, and the fallback).

Kept free of nki / vLLM imports so the NKI kernel test (``test/unit/test_swa_decode_sim.py``) checks the kernel
against exactly the function ``Gemma4Attention`` runs.
"""

import torch


def grouped_decode_attention_torch(
    q,
    k,
    v,
    positions,
    swa_kv_pos_offset,
    B,
    S_decode,
    S_ctx,
    nkh,
    groups,
    scaling,
    sliding_window,
):
    """Decode attention without materializing GQA-expanded K/V.

    q: [Nh, B*S_decode, Dh]; k, v: [B, Nkv, S_ctx, Dh] (cache dtype, bf16).
    Math stays in fp32 (Gemma 4 uses scaling=1.0 with QK-norm, so scores are large and bf16 scores would change
    the softmax), but K/V are converted once per KV head instead of once per query head.
    Returns [B*S_decode, Nh*Dh].
    """
    dh = q.shape[-1]
    # [Nh, B*S, Dh] -> [B, Nkv, G*S, Dh]; heads are ordered kv-major (h = kv*G + g).
    qg = (
        q.view(nkh, groups, B, S_decode, dh)
        .permute(2, 0, 1, 3, 4)
        .reshape(B, nkh, groups * S_decode, dh)
    )
    scores = torch.matmul(qg.float(), k.float().transpose(-2, -1)) * scaling

    pos = positions.view(B, 1, S_decode)
    ctx_pos = torch.arange(S_ctx, device=positions.device).view(1, S_ctx, 1)
    if swa_kv_pos_offset is not None:
        ctx_pos = ctx_pos + swa_kv_pos_offset.view(B, 1, 1)
    keep = ctx_pos.transpose(1, 2) <= pos.transpose(1, 2)  # [B, S_decode, S_ctx]
    if sliding_window is not None:
        keep = keep & (ctx_pos.transpose(1, 2) > pos.transpose(1, 2) - sliding_window)
    keep = (
        keep.unsqueeze(1).repeat(1, 1, groups, 1).view(B, 1, groups * S_decode, S_ctx)
    )
    scores = scores.masked_fill(~keep, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float()).to(q.dtype)  # [B, Nkv, G*S, Dh]
    return (
        out.view(B, nkh, groups, S_decode, dh)
        .permute(0, 3, 1, 2, 4)
        .reshape(B * S_decode, nkh * groups * dh)
    )
