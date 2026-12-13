# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Attention output projection NKI kernel with an fp32 output.

Compute the o_proj partial of one tensor-parallel rank::

    out[T, H] (fp32) = attention[T, N * D] (bf16) @ weight[N * D, H] (bf16)

The nkilib output projection kernels copy PSUM into an SBUF tile of the
attention dtype before the store. A bf16 attention input thus gives a bf16
partial, also when ``output_dtype`` is fp32. This kernel copies the fp32 PSUM
result into an fp32 SBUF tile and stores it to an fp32 HBM output. The caller
then sums the fp32 partials across the ranks and rounds one time.

The bf16 inputs are exact in fp32, and the PE array accumulates in fp32. The
result is thus equal to an fp32 matmul of the same inputs, except for the
order of the fp32 sums.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# Moving free-dim tile width. One fp32 PSUM bank holds 512 values.
_H_TILE_SIZE = 512


@nki.jit
def o_proj_fp32_partial(attention: nl.ndarray, weight: nl.ndarray) -> nl.ndarray:
    """Project the attention output of one rank, and give an fp32 result.

    Dimensions:
        N: number of attention heads of this rank.
        D: head dimension, at most 128.
        T: number of tokens. The kernel tiles T by 128.
        H: hidden size. The LNC programs shard H, so H must divide by the
            number of programs.

    Args:
        attention: bf16 or fp16 HBM tensor ``[N, D, T]``. This is the layout
            of ``flash_attention(tp_out=True)``.
        weight: HBM tensor ``[N * D, H]`` of the same dtype as ``attention``.

    Returns:
        fp32 HBM tensor ``[T, H]``.

    Pseudocode:
        for each program p: h_shard = H[p * H / P : (p + 1) * H / P]
            w[n] = load(weight[n * D : (n + 1) * D, h_shard])     for each head n
            for each t_tile of T (128):
                a[n] = load(attention[n, :, t_tile])               for each head n
                for each h_tile of h_shard (512):
                    psum = sum over n of a[n].T @ w[n][:, h_tile]  (fp32)
                    res[:, h_tile] = psum                          (fp32 copy)
                store(out[t_tile, h_shard], res)
    """
    num_heads, head_dim, num_tokens = attention.shape
    nd_size, hidden = weight.shape
    p_max = nl.tile_size.pmax

    kernel_assert(
        nd_size == num_heads * head_dim,
        f"weight rows ({nd_size}) must equal N * D ({num_heads} * {head_dim}).",
    )
    kernel_assert(
        head_dim <= p_max, f"Head dimension {head_dim} is larger than {p_max}."
    )
    kernel_assert(
        attention.dtype == weight.dtype,
        f"attention dtype {attention.dtype} must equal weight dtype {weight.dtype}.",
    )

    _, num_shards, shard_id = get_verified_program_sharding_info(
        "o_proj_fp32_partial", (0, 1)
    )
    kernel_assert(
        hidden % num_shards == 0,
        f"Hidden size {hidden} does not divide by the program count {num_shards}.",
    )
    h_shard = hidden // num_shards
    h_offset = shard_id * h_shard

    out = nl.ndarray((num_tokens, hidden), dtype=nl.float32, buffer=nl.shared_hbm)

    attention_2d = attention.reshape((num_heads * head_dim, num_tokens))

    # Keep the weight shard of each head in SBUF for all token tiles.
    weight_sb = []
    for head_idx in range(num_heads):
        w_tile = nl.ndarray((p_max, h_shard), dtype=weight.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=w_tile[0:head_dim, 0:h_shard],
            src=weight[
                head_idx * head_dim : (head_idx + 1) * head_dim,
                h_offset : h_offset + h_shard,
            ],
        )
        weight_sb.append(w_tile)

    num_h_tiles = div_ceil(h_shard, _H_TILE_SIZE)

    for t_start in range(0, num_tokens, p_max):
        tile_t = min(p_max, num_tokens - t_start)

        attn_sb = []
        for head_idx in range(num_heads):
            a_tile = nl.ndarray((p_max, p_max), dtype=attention.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=a_tile[0:head_dim, 0:tile_t],
                src=attention_2d[
                    head_idx * head_dim : (head_idx + 1) * head_dim,
                    t_start : t_start + tile_t,
                ],
            )
            attn_sb.append(a_tile)

        result_sb = nl.ndarray((p_max, h_shard), dtype=nl.float32, buffer=nl.sbuf)
        for h_idx in range(num_h_tiles):
            h_start = h_idx * _H_TILE_SIZE
            tile_h = min(_H_TILE_SIZE, h_shard - h_start)

            res_psum = nl.ndarray(
                (p_max, _H_TILE_SIZE), dtype=nl.float32, buffer=nl.psum
            )
            # The heads are the contraction tiles. The first head overwrites
            # PSUM, and each other head accumulates into it.
            for head_idx in range(num_heads):
                nisa.nc_matmul(
                    dst=res_psum[0:tile_t, 0:tile_h],
                    stationary=attn_sb[head_idx][0:head_dim, 0:tile_t],
                    moving=weight_sb[head_idx][0:head_dim, h_start : h_start + tile_h],
                    accumulate=(head_idx > 0),
                )

            # Copy PSUM into an fp32 SBUF tile. This keeps the fp32 partial.
            nisa.tensor_copy(
                dst=result_sb[0:tile_t, h_start : h_start + tile_h],
                src=res_psum[0:tile_t, 0:tile_h],
            )

        nisa.dma_copy(
            dst=out[t_start : t_start + tile_t, h_offset : h_offset + h_shard],
            src=result_sb[0:tile_t, 0:h_shard],
        )

    return out
