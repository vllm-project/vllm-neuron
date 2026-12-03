# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel of the ERNIE 4.5 MoE router: FP32 logits, softmax, biased top-k.

The kernel also renormalizes the selected weights.

The kernel implements the router of the HF ``Ernie4_5_MoeSparseMoeBlock``::

    logits = x @ W.T                       # FP32
    probs = softmax(logits)                # FP32
    index = topk(probs + bias, k)          # the bias changes the selection only
    weights = probs[index] / max(sum(probs[index]), norm_min)
    affinities = scatter(zeros[T, E], index, weights)

The router weight is FP32 in the checkpoint. The tensor engine multiplies BF16
values, so the caller splits the weight into ``num_parts`` parts with exact
BF16 values (hi, mid, lo). The hidden states are BF16, so each product is
exact, and the FP32 PSUM accumulation gives FP32-quality logits. The kernel
adds the parts from the smallest to the largest to keep their low bits.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

# Partition-dim tile height. The token tile is the PSUM partition dimension.
P_MAX = 128

# PSUM free-dim limit for one FP32 matmul result (one PSUM bank on Trn2).
PSUM_F_MAX = 512

# max8 and nc_find_index8 return 8 values for each partition.
TOPK_MAX = 8


@nki.jit
def ernie45_router_topk(
    x: nl.ndarray,
    w: nl.ndarray,
    bias: nl.ndarray,
    top_k: int,
    norm_min: float,
    num_parts: int,
) -> tuple:
    """Compute the ERNIE 4.5 router for a [T, H] BF16 input.

    Dimensions:
        T: Token count. Any size. The kernel tiles T by 128. With two
            programs (LNC2) and T >= 2, each program does one half of T.
        H: Hidden size. Must be a multiple of 128.
        E: Expert count. ``E >= 8`` and ``num_parts * E <= 512``.

    Args:
        x: [T, H] BF16 hidden states on HBM.
        w: [H, num_parts * E] BF16 router weight parts on HBM. Column
            ``p * E + e`` holds part ``p`` of expert ``e``. The sum of the
            parts in FP32 is the FP32 router weight.
        bias: [1, E] FP32 correction bias on HBM. It changes the selection
            only.
        top_k: Number of selected experts. ``1 <= top_k <= 8``.
        norm_min: Lower limit of the sum of the selected probabilities.
        num_parts: Number of weight parts.

    Returns:
        router_logits: [T, E] FP32 logits.
        expert_affinities: [T, E] FP32 renormalized probabilities of the
            selected experts. Zero for the other experts.
        expert_index: [T, top_k] int32 indices of the selected experts, in
            the order of decreasing ``probs + bias``.

    Example:
        >>> # x: [T, 2560] bf16, w: [2560, 192] bf16, bias: [1, 64] fp32
        >>> logits, aff, idx = ernie45_router_topk(x, w, bias, 6, 1e-12, 3)

    Pseudocode:
        load w as [128, H/128, P*E] (row h = p * H/128 + j)
        for each token tile:
            load x as [128, tile, H/128] (same row order as w)
            psum[tile, P*E] = sum_j x[:, :, j].T @ w[:, j, :]
            logits = psum[:, (P-1)E:PE] + ... + psum[:, 0:E]
            probs = softmax(logits)
            index = top-k of (probs + bias)
            mask = one-hot(index); weights = probs * mask
            affinities = weights / max(sum(weights), norm_min)
    """
    T, H = x.shape
    H_w, PE = w.shape
    kernel_assert(x.dtype == nl.bfloat16, f"x must be bfloat16, got {x.dtype}")
    kernel_assert(w.dtype == nl.bfloat16, f"w must be bfloat16, got {w.dtype}")
    kernel_assert(H_w == H, f"w rows ({H_w}) must equal the hidden size ({H})")
    kernel_assert(H % P_MAX == 0, f"H ({H}) must be a multiple of {P_MAX}")
    kernel_assert(num_parts >= 1, f"num_parts ({num_parts}) must be >= 1")
    kernel_assert(
        PE % num_parts == 0, f"w columns ({PE}) must divide by num_parts ({num_parts})"
    )
    E = PE // num_parts
    kernel_assert(E >= TOPK_MAX, f"E ({E}) must be >= {TOPK_MAX}")
    kernel_assert(PE <= PSUM_F_MAX, f"num_parts * E ({PE}) must be <= {PSUM_F_MAX}")
    kernel_assert(
        1 <= top_k and top_k <= TOPK_MAX, f"top_k ({top_k}) must be in [1, {TOPK_MAX}]"
    )
    kernel_assert(
        tuple(bias.shape) == (1, E), f"bias must be [1, {E}], got {bias.shape}"
    )

    num_h_tiles = H // P_MAX

    # Split T between the programs. With one token, each program computes the
    # same token and writes the same values.
    _, n_prgs, prg_id = get_verified_program_sharding_info(
        "ernie45_router_topk", (0, 1), 2
    )
    if n_prgs > 1 and T >= n_prgs:
        t_first = div_ceil(T, n_prgs)
        t_offset = 0 if prg_id == 0 else t_first
        t_local = t_first if prg_id == 0 else T - t_first
    else:
        t_offset = 0
        t_local = T

    router_logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
    expert_affinities = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
    expert_index = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.shared_hbm)

    # Row p of w_sb holds the rows p * num_h_tiles + j of w. This is a
    # contiguous load. The x load below uses the same row order.
    w_sb = nl.ndarray((P_MAX, num_h_tiles, PE), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.reshape((P_MAX, num_h_tiles, PE)))

    # Copy the bias row to each partition.
    bias_row_sb = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_row_sb, src=bias)
    bias_sb = nl.ndarray((P_MAX, E), dtype=nl.float32, buffer=nl.sbuf)
    stream_shuffle_broadcast(bias_row_sb, bias_sb)

    # Each row holds 0, 1, ..., E - 1. The one-hot mask compares it with the
    # selected indices.
    expert_iota_sb = nl.ndarray((P_MAX, E), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=expert_iota_sb, pattern=[[1, E]], offset=0, channel_multiplier=0)

    num_t_tiles = div_ceil(t_local, P_MAX)
    for t_tile_idx in range(num_t_tiles):
        t_start = t_offset + t_tile_idx * P_MAX
        t_size = min(P_MAX, t_offset + t_local - t_start)

        # x_sb[p, t, j] = x[t_start + t, p * num_h_tiles + j]
        x_sb = nl.ndarray((P_MAX, t_size, num_h_tiles), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x_sb,
            src=x.ap(
                pattern=[[num_h_tiles, P_MAX], [H, t_size], [1, num_h_tiles]],
                offset=t_start * H,
            ),
        )

        # BF16 x BF16 products are exact. PSUM accumulates them in FP32.
        parts_psum = nl.ndarray((t_size, PE), dtype=nl.float32, buffer=nl.psum)
        for h_tile_idx in range(num_h_tiles):
            nisa.nc_matmul(
                dst=parts_psum,
                stationary=x_sb.select(dim=2, index=h_tile_idx),
                moving=w_sb[:, h_tile_idx, :],
                accumulate=(h_tile_idx > 0),
            )

        # Add the parts from the smallest (last) to the largest (first). The
        # torch reference ernie45_router_topk_torch_ref uses the same order.
        logits_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        # An operation can read one PSUM operand only, so copy the last part
        # to SBUF first.
        last = num_parts - 1
        nisa.tensor_copy(dst=logits_sb, src=parts_psum[:, last * E : (last + 1) * E])
        for part_idx in range(last - 1, -1, -1):
            nisa.tensor_tensor(
                dst=logits_sb,
                data1=logits_sb,
                data2=parts_psum[:, part_idx * E : (part_idx + 1) * E],
                op=nl.add,
            )
        nisa.dma_copy(dst=router_logits[t_start : t_start + t_size, :], src=logits_sb)

        # Softmax in FP32: exp(logits - max) / sum.
        negmax_sb = nl.ndarray((t_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=negmax_sb,
            op=nl.maximum,
            data=logits_sb,
            axis=1,
            negate=True,
            keepdims=True,
        )
        exp_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        exp_sum_sb = nl.ndarray((t_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=exp_sb,
            op=nl.exp,
            data=logits_sb,
            bias=negmax_sb,
            reduce_op=nl.add,
            reduce_res=exp_sum_sb,
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
        nisa.reciprocal(dst=exp_sum_sb, data=exp_sum_sb)
        probs_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=probs_sb, data=exp_sb, op0=nl.multiply, operand0=exp_sum_sb
        )

        # Select with probs + bias.
        select_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=select_sb, data1=probs_sb, data2=bias_sb[0:t_size, :], op=nl.add
        )
        top8_sb = nl.ndarray((t_size, TOPK_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=top8_sb, src=select_sb)
        index8_sb = nl.ndarray((t_size, TOPK_MAX), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=index8_sb, data=select_sb, vals=top8_sb)

        index_f32_sb = nl.ndarray((t_size, top_k), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=index_f32_sb, src=index8_sb[:, 0:top_k])
        index_i32_sb = nl.ndarray((t_size, top_k), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=index_i32_sb, src=index_f32_sb)
        nisa.dma_copy(dst=expert_index[t_start : t_start + t_size, :], src=index_i32_sb)

        # One-hot mask of the selected experts. The mask uses the same indices
        # as expert_index, so the two outputs always agree.
        mask_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=mask_sb, value=0.0)
        hit_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        for k_idx in range(top_k):
            nisa.tensor_scalar(
                dst=hit_sb,
                data=expert_iota_sb[0:t_size, :],
                op0=nl.equal,
                operand0=index_f32_sb[:, k_idx : k_idx + 1],
            )
            nisa.tensor_tensor(dst=mask_sb, data1=mask_sb, data2=hit_sb, op=nl.add)

        # Renormalize the unbiased probabilities of the selected experts.
        weights_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=weights_sb, data1=probs_sb, data2=mask_sb, op=nl.multiply
        )
        weight_sum_sb = nl.ndarray((t_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=weight_sum_sb, op=nl.add, data=weights_sb, axis=1, keepdims=True
        )
        nisa.tensor_scalar(
            dst=weight_sum_sb, data=weight_sum_sb, op0=nl.maximum, operand0=norm_min
        )
        nisa.reciprocal(dst=weight_sum_sb, data=weight_sum_sb)
        affinities_sb = nl.ndarray((t_size, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=affinities_sb, data=weights_sb, op0=nl.multiply, operand0=weight_sum_sb
        )
        nisa.dma_copy(
            dst=expert_affinities[t_start : t_start + t_size, :], src=affinities_sb
        )

    return router_logits, expert_affinities, expert_index


def ernie45_router_topk_torch_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    norm_min: float,
    num_parts: int,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`ernie45_router_topk`.

    The signature matches the kernel. The return is a dict keyed by output
    name.

    Example:
        >>> x = torch.randn(4, 128).to(torch.bfloat16)
        >>> w = torch.randn(128, 3 * 8).to(torch.bfloat16)
        >>> out = ernie45_router_topk_torch_ref(x, w, torch.zeros(1, 8), 2, 1e-12, 3)
        >>> out["expert_index"].shape
        torch.Size([4, 2])
    """
    E = w.shape[1] // num_parts
    products = x.to(torch.float32) @ w.to(torch.float32)
    logits = None
    for part_idx in reversed(range(num_parts)):
        term = products[:, part_idx * E : (part_idx + 1) * E]
        logits = term if logits is None else logits + term
    probs = torch.softmax(logits, dim=-1)
    _, expert_index = torch.topk(
        probs + bias.reshape(1, E).to(torch.float32), top_k, dim=-1
    )
    weights = torch.gather(probs, dim=-1, index=expert_index)
    weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=norm_min)
    affinities = torch.zeros_like(probs).scatter(-1, expert_index, weights)
    return {
        "router_logits": logits,
        "expert_affinities": affinities,
        "expert_index": expert_index.to(torch.int32),
    }
