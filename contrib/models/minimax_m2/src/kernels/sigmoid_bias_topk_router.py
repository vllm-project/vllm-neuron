# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP32 sigmoid router with a selection-only bias and top-8 selection."""

from typing import List

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

#: max8 and nc_match_replace8 give exactly 8 values in each partition.
TOP_K = 8
#: The fp32 matmul output for one token tile must fit in one PSUM bank.
MAX_EXPERTS = 512


@nki.jit
def sigmoid_bias_topk_router(
    hidden: nl.NkiTensor,
    gate_weight: nl.NkiTensor,
    correction_bias: nl.NkiTensor,
) -> List[nl.NkiTensor]:
    """
    FP32 router projection, sigmoid, biased top-8 selection and L1 renormalization.

    The bias changes only the expert selection. The routing weights are the
    unbiased sigmoid scores of the selected experts, divided by their sum. The
    kernel writes 0 for an expert that a token did not select.

    All arithmetic is in float32. A bfloat16 ``hidden`` becomes float32 without
    rounding before the matmul. The Tensor Engine accumulates in float32.

    Dimensions:
        T: Token count
        H: Hidden size, a multiple of 128
        E: Expert count, a multiple of 128 and at most 512

    Args:
        hidden (nl.NkiTensor): [T, H], bfloat16 or float32 hidden states on HBM
        gate_weight (nl.NkiTensor): [E, H], float32 router weight on HBM, in the
            layout of ``torch.nn.functional.linear``
        correction_bias (nl.NkiTensor): [1, E], float32 selection bias on HBM

    Returns:
        affinities (nl.NkiTensor): [T, E], float32 dense routing weights
        top_index (nl.NkiTensor): [T, 8], int32 indices of the selected experts,
            in the order of descending biased score

    Example:
        >>> # hidden is a [T, 3072] bfloat16 HBM tensor.
        >>> # gate_weight is a [256, 3072] float32 HBM tensor.
        >>> # correction_bias is a [1, 256] float32 HBM tensor.
        >>> affinities, top_index = sigmoid_bias_topk_router(
        ...     hidden, gate_weight, correction_bias
        ... )

    Notes:
        - Tie order: nc_match_replace8 pairs equal values with ascending
          expert indices. This is the same as torch.topk on CPU.
        - The sigmoid runs on the Scalar Engine in float32.
    """
    kernel_assert(len(hidden.shape) == 2, f"hidden must be [T, H], got {hidden.shape}")
    T, H = hidden.shape
    kernel_assert(
        len(gate_weight.shape) == 2 and gate_weight.shape[1] == H,
        f"gate_weight must be [E, {H}], got {gate_weight.shape}",
    )
    E = gate_weight.shape[0]
    kernel_assert(
        tuple(correction_bias.shape) == (1, E),
        f"correction_bias must be [1, {E}], got {correction_bias.shape}",
    )
    kernel_assert(
        gate_weight.dtype == nl.float32 and correction_bias.dtype == nl.float32,
        "gate_weight and correction_bias must be float32",
    )
    P = nl.tile_size.pmax
    kernel_assert(H % P == 0, f"H ({H}) must be a multiple of {P}")
    kernel_assert(
        E % P == 0 and E <= MAX_EXPERTS,
        f"E ({E}) must be a multiple of {P} and at most {MAX_EXPERTS}",
    )
    n_k_tiles = H // P
    n_e_tiles = E // P
    n_t_tiles = div_ceil(T, P)

    affinities = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
    top_index = nl.ndarray((T, TOP_K), dtype=nl.int32, buffer=nl.shared_hbm)

    # Each program takes every n_prgs-th token tile.
    _, n_prgs, prg_id = get_verified_program_sharding_info(
        "sigmoid_bias_topk_router", (0, 1)
    )

    # Put H on the partitions of the weight. The Tensor Engine transpose is a
    # bit-accurate copy from NeuronCore-v3.
    weight_sb = nl.ndarray((P, n_e_tiles, H), dtype=nl.float32, buffer=nl.sbuf)
    for e_tile in nl.affine_range(n_e_tiles):
        nisa.dma_copy(
            dst=weight_sb[0:P, e_tile, 0:H],
            src=gate_weight[e_tile * P : (e_tile + 1) * P, 0:H],
        )
    weight_t = nl.ndarray((P, n_k_tiles, E), dtype=nl.float32, buffer=nl.sbuf)
    for k_tile in nl.affine_range(n_k_tiles):
        for e_tile in nl.affine_range(n_e_tiles):
            weight_psum = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(
                dst=weight_psum[0:P, 0:P],
                data=weight_sb[0:P, e_tile, k_tile * P : (k_tile + 1) * P],
                engine=nisa.tensor_engine,
            )
            nisa.tensor_copy(
                dst=weight_t[0:P, k_tile, e_tile * P : (e_tile + 1) * P],
                src=weight_psum[0:P, 0:P],
            )

    # Copy the bias row to all partitions with a stride-0 DMA.
    bias_sb = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=bias_sb[0:P, 0:E],
        src=correction_bias.ap(pattern=[[0, P], [1, E]], offset=0),
    )

    for t_tile in range(prg_id, n_t_tiles, n_prgs):
        t_start = t_tile * P
        t_size = min(P, T - t_start)

        hidden_sb = nl.ndarray((P, H), dtype=hidden.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=hidden_sb[0:t_size, 0:H], src=hidden[t_start : t_start + t_size, 0:H]
        )
        hidden_f32 = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hidden_f32[0:t_size, 0:H], src=hidden_sb[0:t_size, 0:H])

        # Put H on the partitions of the hidden states.
        hidden_t = nl.ndarray((P, n_k_tiles, P), dtype=nl.float32, buffer=nl.sbuf)
        for k_tile in nl.affine_range(n_k_tiles):
            hidden_psum = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(
                dst=hidden_psum[0:P, 0:t_size],
                data=hidden_f32[0:t_size, k_tile * P : (k_tile + 1) * P],
                engine=nisa.tensor_engine,
            )
            nisa.tensor_copy(
                dst=hidden_t[0:P, k_tile, 0:t_size], src=hidden_psum[0:P, 0:t_size]
            )

        # logits[t, e] = sum over h of hidden[t, h] * gate_weight[e, h], in fp32.
        logits_psum = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)
        for k_tile in nl.affine_range(n_k_tiles):
            nisa.nc_matmul(
                dst=logits_psum[0:t_size, 0:E],
                stationary=hidden_t[0:P, k_tile, 0:t_size],
                moving=weight_t[0:P, k_tile, 0:E],
                accumulate=(k_tile > 0),
            )

        scores = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=scores[0:t_size, 0:E], op=nl.sigmoid, data=logits_psum[0:t_size, 0:E]
        )
        choice = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=choice[0:t_size, 0:E],
            data1=scores[0:t_size, 0:E],
            data2=bias_sb[0:t_size, 0:E],
            op=nl.add,
        )

        # Select the 8 largest biased scores. The replace step marks exactly
        # 8 positions, also when two values are equal.
        top_vals = nl.ndarray((P, TOP_K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=top_vals[0:t_size, 0:TOP_K], src=choice[0:t_size, 0:E])
        replaced = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        index_u32 = nl.ndarray((P, TOP_K), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_match_replace8(
            dst=replaced[0:t_size, 0:E],
            data=choice[0:t_size, 0:E],
            vals=top_vals[0:t_size, 0:TOP_K],
            imm=float("-inf"),
            dst_idx=index_u32[0:t_size, 0:TOP_K],
        )
        selected = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=selected[0:t_size, 0:E],
            data1=replaced[0:t_size, 0:E],
            data2=choice[0:t_size, 0:E],
            op=nl.not_equal,
        )

        # Keep the unbiased scores of the selected experts, then divide by their sum.
        weights = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=weights[0:t_size, 0:E],
            data1=scores[0:t_size, 0:E],
            data2=selected[0:t_size, 0:E],
            op=nl.multiply,
        )
        weight_sum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=weight_sum[0:t_size, 0:1],
            op=nl.add,
            data=weights[0:t_size, 0:E],
            axis=1,
            keepdims=True,
        )
        inv_sum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv_sum[0:t_size, 0:1], data=weight_sum[0:t_size, 0:1])
        nisa.tensor_scalar(
            dst=weights[0:t_size, 0:E],
            data=weights[0:t_size, 0:E],
            op0=nl.multiply,
            operand0=inv_sum[0:t_size, 0:1],
        )
        nisa.dma_copy(
            dst=affinities[t_start : t_start + t_size, 0:E],
            src=weights[0:t_size, 0:E],
        )

        index_i32 = nl.ndarray((P, TOP_K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=index_i32[0:t_size, 0:TOP_K], src=index_u32[0:t_size, 0:TOP_K]
        )
        nisa.dma_copy(
            dst=top_index[t_start : t_start + t_size, 0:TOP_K],
            src=index_i32[0:t_size, 0:TOP_K],
        )

    return [affinities, top_index]
