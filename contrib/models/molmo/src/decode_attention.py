# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention ops of the Molmo text decoder.

``NF.attention_decode`` of vLLM Neuron 0.32.0.1.3.0 fuses the QKV projection
into the nkilib decode kernel ``attention_block_tkg``. For a small ``B * S``
that kernel computes the projection with ``qkv_tkg``, which adds each
array-tiled FP32 partial sum into a BF16 buffer. The Molmo decoder has a
hidden size of 3584 and a QKV bias, and it computes the decode QKV with
``NF.qkv_proj`` instead, the same projection as prefill. This module then
gives the two remaining steps of the decode attention:

- ``attention_decode_qkv_in``: attention on the precomputed Q, K and V with
  the block KV cache. On a Neuron device it runs the
  ``kernels.attention_tkg_qkv_in`` kernel, which calls nkilib ``attention_tkg``
  with the configuration that ``attention_block_tkg`` uses for a block KV cache
  and one KV head. Off-device it runs ``attention_tkg_qkv_in_torch_ref``.
- ``o_proj_fp32``: the output projection with an FP32 result, so that the TP
  all-reduce adds unrounded partial sums. On a Neuron device it runs the
  nkilib ``output_projection_cte`` kernel that ``NF.o_proj`` runs, with
  ``output_dtype`` FP32; off-device it computes the matmul in FP32.

``attention_decode_qkv_in`` does not write the KV cache. The caller writes the
new K and V into the cache after the call.
"""

from __future__ import annotations

import torch
from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

__all__ = [
    "attention_decode_qkv_in",
    "attention_tkg_qkv_in_torch_ref",
    "can_use_attention_tkg_qkv_in_kernel",
    "o_proj_fp32",
]

_PMAX = 128


# =============================================================================
# Decode attention on a precomputed Q, K and V
# =============================================================================


def can_use_attention_tkg_qkv_in_kernel(
    q: Tensor,
    V_cache: Tensor,
    active_blocks_table: Tensor | None,
    attention_mask: Tensor | None = None,
) -> bool:
    """Return whether the ``attention_tkg_qkv_in`` kernel supports the inputs.

    Args:
        q: ``[B, q_heads, S, d_head]`` query.
        V_cache: Value cache. The kernel needs ``[num_blocks, block_len, d_head]``.
        active_blocks_table: ``[B, num_blocks]`` block table.
        attention_mask: Optional ``[S_ctx, B, q_heads, S]`` mask.

    Example:
        >>> q = torch.empty(1, 7, 1, 128, dtype=torch.bfloat16)
        >>> vc = torch.empty(64, 128, 128, dtype=torch.bfloat16)
        >>> table = torch.empty(1, 16, dtype=torch.int32)
        >>> can_use_attention_tkg_qkv_in_kernel(q, vc, table)  # CPU tensors
        False
    """
    if not can_run_kernel(q):
        return False
    if q.dim() != 4:
        return False
    B, _, _, d_head = q.shape
    # The kernel loads Q and K into one partition tile of d_head rows.
    if d_head > _PMAX or d_head % 2 != 0:
        return False
    # One KV head on each rank: the kernel takes a 3D cache.
    if V_cache.dim() != 3 or V_cache.shape[-1] != d_head:
        return False
    if V_cache.dtype != q.dtype:
        return False
    if active_blocks_table is None or active_blocks_table.dim() != 2:
        return False
    if active_blocks_table.shape[0] != B:
        return False
    S_ctx = active_blocks_table.shape[-1] * V_cache.shape[1]
    if S_ctx % _PMAX != 0:
        return False
    if attention_mask is not None and attention_mask.shape[0] != S_ctx:
        return False
    return True


def attention_tkg_qkv_in_torch_ref(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    K_cache: Tensor,
    V_cache: Tensor,
    attention_mask: Tensor,
    active_blocks_table: Tensor,
    softmax_scale: float | None = None,
) -> dict[str, Tensor]:
    """Compute the ``attention_tkg_qkv_in`` kernel in torch.

    The arguments have the layouts of the kernel. The function gathers the
    prior K and V with the block table, puts the active K and V in the last
    ``S`` slots of the window, and applies the mask in the partition-major
    layout of ``gen_attention_decode_mask``, as the torch fallback of
    ``NF.attention_decode`` does.

    Args:
        q: ``[d_head, B * q_heads * S]`` query after RoPE, not scaled.
        k: ``[d_head, B * S]`` active key after RoPE.
        v: ``[B, 1, S, d_head]`` active value.
        K_cache: ``[num_blocks, block_len, d_head]`` key cache.
        V_cache: ``[num_blocks, block_len, d_head]`` value cache.
        attention_mask: ``[S_ctx, B, q_heads, S]`` mask from
            ``gen_attention_decode_mask``. The value 0 masks a slot.
        active_blocks_table: int32 ``[B, num_active_blocks]`` block table.
        softmax_scale: Scale for Q. ``None`` gives ``d_head ** -0.5``.

    Returns:
        ``{"out": [B, q_heads, d_head, S]}`` in the dtype of ``q``.
    """
    from vllm_neuron.functional.attention.attention_decode_mask import (
        P_MAX as _MASK_P_MAX,
    )
    from vllm_neuron.functional.attention.attention_decode_mask import (
        _resize_block_len as _mask_resize_block_len,
    )

    d_head, n_q_cols = q.shape
    B, _, S, _ = v.shape
    q_heads = n_q_cols // (B * S)
    block_len = V_cache.shape[1]
    num_blocks_per_seq = active_blocks_table.shape[-1]
    S_ctx = num_blocks_per_seq * block_len
    dtype = q.dtype

    # [d, B * H * S] -> [B, H, S, d]
    q_bhsd = q.reshape(d_head, B, q_heads, S).permute(1, 2, 3, 0)
    # [d, B * S] -> [B, 1, S, d]
    k_bsd = k.reshape(d_head, B, S).permute(1, 2, 0).unsqueeze(1)

    # Clamp the -1 entries of the block table to block 0. The mask hides
    # these slots.
    safe_idx = torch.where(
        active_blocks_table < 0,
        torch.zeros_like(active_blocks_table),
        active_blocks_table,
    )
    flat_idx = safe_idx.long().reshape(-1)
    K_full = K_cache.to(dtype)[flat_idx].reshape(B, 1, S_ctx, d_head).clone()
    V_full = V_cache.to(dtype)[flat_idx].reshape(B, 1, S_ctx, d_head).clone()
    K_full[:, :, -S:, :] = k_bsd.to(dtype)
    V_full[:, :, -S:, :] = v.to(dtype)

    scale = softmax_scale if softmax_scale is not None else d_head**-0.5
    # Scale Q in the I/O dtype, as the kernel does.
    q_scaled = (q_bhsd * scale).to(dtype)
    scores = torch.matmul(q_scaled, K_full.transpose(-2, -1)).to(torch.float32)

    resized_bl = _mask_resize_block_len(block_len, B, q_heads, S, S_ctx)
    if resized_bl > 0:
        mask = (
            attention_mask.permute(1, 2, 3, 0)
            .reshape(-1, resized_bl, _MASK_P_MAX)
            .swapaxes(-1, -2)
            .reshape(B, q_heads, S, S_ctx)
        )
    else:
        mask = attention_mask.permute(1, 2, 3, 0)
    scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = torch.softmax(scores, dim=-1).to(dtype)
    out = torch.matmul(weights, V_full)  # [B, H, S, d]
    return {"out": out.permute(0, 1, 3, 2).contiguous()}


def attention_decode_qkv_in(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    K_cache: Tensor,
    V_cache: Tensor,
    attention_mask: Tensor,
    active_blocks_table: Tensor,
    softmax_scale: float | None = None,
) -> Tensor:
    """Run decode attention on a precomputed Q, K and V.

    The cache holds one KV head. The active K and V go into the last ``S``
    slots of the window, so ``attention_mask`` must hold the active section in
    its tail, as ``NF.gen_attention_decode_mask`` gives it. The function does
    not write the cache.

    Args:
        q: ``[B, q_heads, S, d_head]`` query after RoPE, not scaled.
        k: ``[B, 1, S, d_head]`` active key after RoPE.
        v: ``[B, 1, S, d_head]`` active value.
        K_cache: ``[num_blocks, block_len, d_head]`` key cache.
        V_cache: ``[num_blocks, block_len, d_head]`` value cache.
        attention_mask: ``[S_ctx, B, q_heads, S]`` mask from
            ``NF.gen_attention_decode_mask``.
        active_blocks_table: int32 ``[B, num_blocks]`` block table.
        softmax_scale: Scale for Q. ``None`` gives ``d_head ** -0.5``.

    Returns:
        ``[B, q_heads, d_head, S]`` attention output, the layout that
        ``NF.o_proj`` takes.
    """
    B, q_heads, S, d_head = q.shape
    # [B, H, S, d] -> [d, B * H * S] and [B, 1, S, d] -> [d, B * S]. These are
    # the SBUF layouts of attention_tkg.
    q_t = q.permute(3, 0, 1, 2).reshape(d_head, B * q_heads * S).contiguous()
    k_t = k.reshape(B, S, d_head).permute(2, 0, 1).reshape(d_head, B * S).contiguous()
    v_bsd = v.reshape(B, 1, S, d_head).contiguous()

    if can_use_attention_tkg_qkv_in_kernel(
        q, V_cache, active_blocks_table, attention_mask
    ):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.functional.attention.attention_decode_mask import (
            maybe_transpose_mask_for_qk_swap,
        )
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        from .kernels.attention_tkg_qkv_in import attention_tkg_qkv_in

        # nkilib can select the QK-swap path for this shape. That path needs
        # the transposed mask, so apply the layout decision of
        # NF.attention_decode.
        mask = maybe_transpose_mask_for_qk_swap(
            attention_mask,
            d_head=int(d_head),
            is_fp8_kv=False,
            fp8_packed=False,
        )
        wrapped = wrap_nki(attention_tkg_qkv_in)
        return wrapped[get_logical_nc_config()](
            q_t,
            k_t,
            v_bsd,
            K_cache,
            V_cache,
            mask,
            active_blocks_table.to(torch.int32),
            softmax_scale=softmax_scale,
        )

    K_cache_3d = K_cache.reshape(-1, K_cache.shape[-2], K_cache.shape[-1])
    V_cache_3d = V_cache.reshape(-1, V_cache.shape[-2], V_cache.shape[-1])
    return attention_tkg_qkv_in_torch_ref(
        q_t,
        k_t,
        v_bsd,
        K_cache_3d,
        V_cache_3d,
        attention_mask,
        active_blocks_table,
        softmax_scale=softmax_scale,
    )["out"]


# =============================================================================
# Output projection with an FP32 result
# =============================================================================


def o_proj_fp32(active: Tensor, weight: Tensor) -> Tensor:
    """Return ``active @ weight`` in FP32, for a row-parallel partial sum.

    ``NF.o_proj`` returns the dtype of ``active``. The nkilib kernel
    accumulates in FP32 PSUM, and this function asks it for an FP32 output, so
    the partial sum reaches the TP reduction without a BF16 rounding.

    Args:
        active: ``[B, N, D, S]`` attention output (the layout of
            ``attention_decode_qkv_in``).
        weight: ``[N * D, H]`` output projection shard.

    Returns:
        ``[B, S, H]`` in FP32.
    """
    from nkilib.core.utils.common_types import QuantizationType

    from vllm_neuron.functional.attention.o_proj import (
        _can_use_kernel as _o_proj_can_use_kernel,
    )

    if _o_proj_can_use_kernel(active, weight, QuantizationType.NONE, None):
        import nki.language as nl
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.output_projection.output_projection_cte import (
            output_projection_cte,
        )
        from nkilib.core.utils.common_types import DtypeMode

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        return wrap_nki(output_projection_cte)[get_logical_nc_config()](
            attention=active,
            weight=weight,
            bias=None,
            quantization_type=QuantizationType.NONE,
            input_scales=None,
            weight_scales=None,
            output_dtype=nl.float32,
            dtype_mode=DtypeMode.NON_OCP,
            compact_weight_scales=False,
            attention_layout=None,
        )

    # A BF16 to FP32 cast is exact, so the FP32 matmul gives the accumulated
    # value without the BF16 rounding of the output.
    B, N, D, S = active.shape
    x = active.permute(0, 3, 1, 2).reshape(B, S, N * D).float()
    return x @ weight.float()
