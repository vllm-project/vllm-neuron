# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernel: the clamped SwiGLU MLP of one tensor-parallel rank, in [T, H] layout.

The kernel computes this MLP for one tensor-parallel rank:

    gate = min(x @ gate_w, gate_limit)
    up = clamp(x @ up_w, -up_limit, up_limit)
    out = ((up + 1) * gate * sigmoid(1.702 * gate)) @ down_w

The clamps and the activation run in fp32 on the PSUM values of the gate and
up projections. The down projection accumulates in fp32 PSUM, and the kernel
writes that fp32 value to HBM. The caller adds the fp32 values of the ranks
in the TP collective and rounds the sum to the activation dtype (see
``clamped_swiglu_mlp.py`` in the folder above).
"""

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

# The largest intermediate size of one rank. The kernel keeps all the weights
# of the rank in SBUF.
_MAX_INTERMEDIATE = 512
# The number of output columns in one down projection matmul (one PSUM bank).
_DOWN_TILE = 512


@nki.jit
def clamped_swiglu_mlp(
    hidden: nl.ndarray,
    gate_w: nl.ndarray,
    up_w: nl.ndarray,
    down_w: nl.ndarray,
    gate_limit: float = 7.0,
    up_limit: float = 7.0,
) -> nl.ndarray:
    """Compute the clamped SwiGLU MLP of one rank. Give an fp32 output.

    The kernel divides T across the programs of the launch grid (LNC 1 or 2).
    Each program loads all the weights into SBUF one time. It then processes
    its tokens in tiles of 128 tokens:

    1. Transpose the token tile on the Tensor Engine, so that H is on the
       partition axis.
    2. Compute gate^T and up^T [I, T] in fp32 PSUM over the H tiles.
    3. Apply the clamps and the activation in fp32. Round the activation to
       the weight dtype for the down projection.
    4. Compute the down projection [T, H] in fp32 PSUM over the I tiles.
       Copy it to an fp32 SBUF tile, then write it to HBM.

    Dimensions:
        T: Token count.
        H: Hidden size. H must be a multiple of 128.
        I: Intermediate size of one rank. I must be 512 or less.

    Args:
        hidden (nl.ndarray): [T, H] bf16 activation on HBM.
        gate_w (nl.ndarray): [H, I] bf16 gate weight on HBM.
        up_w (nl.ndarray): [H, I] bf16 up weight on HBM.
        down_w (nl.ndarray): [I, H] bf16 down weight on HBM.
        gate_limit (float): Upper clamp limit of the gate projection.
        up_limit (float): Absolute clamp limit of the up projection.

    Returns:
        out (nl.ndarray): [T, H] fp32 partial output of this rank.

    Example:
        >>> # hidden is a [T, 6144] bf16 HBM tensor. gate_w and up_w are
        >>> # [6144, I] bf16 HBM tensors. down_w is an [I, 6144] bf16 HBM tensor.
        >>> out = clamped_swiglu_mlp(hidden, gate_w, up_w, down_w, 7.0, 7.0)
    """
    kernel_assert(len(hidden.shape) == 2, f"hidden must be [T, H], got {hidden.shape}")
    T, H = hidden.shape
    kernel_assert(
        len(gate_w.shape) == 2 and gate_w.shape[0] == H,
        f"gate_w must be [{H}, I], got {gate_w.shape}",
    )
    I = gate_w.shape[1]  # noqa: E741 (the intermediate size, as in the docstring)
    kernel_assert(
        tuple(up_w.shape) == (H, I), f"up_w must be [{H}, {I}], got {up_w.shape}"
    )
    kernel_assert(
        tuple(down_w.shape) == (I, H),
        f"down_w must be [{I}, {H}], got {down_w.shape}",
    )
    P = nl.tile_size.pmax
    kernel_assert(H % P == 0, f"H must be a multiple of {P}, got {H}")
    kernel_assert(
        0 < I <= _MAX_INTERMEDIATE,
        f"I must be in (0, {_MAX_INTERMEDIATE}], got {I}",
    )
    kernel_assert(
        hidden.dtype == gate_w.dtype
        and gate_w.dtype == up_w.dtype
        and up_w.dtype == down_w.dtype,
        "hidden, gate_w, up_w and down_w must have the same dtype",
    )

    w_dtype = gate_w.dtype
    num_h_tiles = H // P
    num_i_tiles = div_ceil(I, P)
    num_out_tiles = div_ceil(H, _DOWN_TILE)

    _, num_shards, shard_id = get_verified_program_sharding_info(
        "clamped_swiglu_mlp", (0, 1)
    )
    nominal_shard = div_ceil(T, num_shards)
    shard_offset = shard_id * nominal_shard
    shard_size = min(nominal_shard, T - shard_offset) if shard_offset < T else 0

    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    if shard_size > 0:
        # Load the gate and up weights as [128, H / 128, I]. Element [p, k, i]
        # holds W[k * 128 + p, i]. Each row of I values is contiguous in HBM.
        gate_sb = nl.ndarray((P, num_h_tiles, I), dtype=w_dtype, buffer=nl.sbuf)
        up_sb = nl.ndarray((P, num_h_tiles, I), dtype=w_dtype, buffer=nl.sbuf)
        weight_pattern = [[I, P], [P * I, num_h_tiles], [1, I]]
        nisa.dma_copy(
            dst=gate_sb[0:P, 0:num_h_tiles, 0:I],
            src=gate_w.ap(pattern=weight_pattern, offset=0),
        )
        nisa.dma_copy(
            dst=up_sb[0:P, 0:num_h_tiles, 0:I],
            src=up_w.ap(pattern=weight_pattern, offset=0),
        )
        # Load the down weight as [128, I tiles, H]. Element [p, j, h] holds
        # down_w[j * 128 + p, h].
        down_sb = nl.ndarray((P, num_i_tiles, H), dtype=w_dtype, buffer=nl.sbuf)
        for i_tile in range(num_i_tiles):
            i_start = i_tile * P
            i_size = min(P, I - i_start)
            nisa.dma_copy(
                dst=down_sb[0:i_size, i_tile, 0:H],
                src=down_w[i_start : i_start + i_size, 0:H],
            )

        num_t_tiles = div_ceil(shard_size, P)
        for t_tile in range(num_t_tiles):
            t_start = shard_offset + t_tile * P
            t_size = min(P, shard_offset + shard_size - t_start)

            x_sb = nl.ndarray((P, H), dtype=w_dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_sb[0:t_size, 0:H], src=hidden[t_start : t_start + t_size, 0:H]
            )

            # Transpose the token tile to [128, H / 128, t_size]. The Tensor
            # Engine transpose is exact from NeuronCore-v3.
            x_t = nl.ndarray((P, num_h_tiles, P), dtype=w_dtype, buffer=nl.sbuf)
            for h_tile in range(num_h_tiles):
                x_t_psum = nl.ndarray((P, P), dtype=w_dtype, buffer=nl.psum)
                nisa.nc_transpose(
                    dst=x_t_psum[0:P, 0:t_size],
                    data=x_sb[0:t_size, h_tile * P : (h_tile + 1) * P],
                )
                nisa.tensor_copy(
                    dst=x_t[0:P, h_tile, 0:t_size], src=x_t_psum[0:P, 0:t_size]
                )

            # Compute the activation [I, t_size] for each I tile.
            act_t = nl.ndarray((P, num_i_tiles, P), dtype=w_dtype, buffer=nl.sbuf)
            for i_tile in range(num_i_tiles):
                i_start = i_tile * P
                i_size = min(P, I - i_start)
                gate_psum = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
                up_psum = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
                for h_tile in range(num_h_tiles):
                    nisa.nc_matmul(
                        dst=gate_psum[0:i_size, 0:t_size],
                        stationary=gate_sb[0:P, h_tile, i_start : i_start + i_size],
                        moving=x_t[0:P, h_tile, 0:t_size],
                        accumulate=(h_tile > 0),
                    )
                    nisa.nc_matmul(
                        dst=up_psum[0:i_size, 0:t_size],
                        stationary=up_sb[0:P, h_tile, i_start : i_start + i_size],
                        moving=x_t[0:P, h_tile, 0:t_size],
                        accumulate=(h_tile > 0),
                    )

                # gate = min(gate, gate_limit). glu = gate * sigmoid(1.702 * gate).
                gate_sb_f32 = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=gate_sb_f32[0:i_size, 0:t_size],
                    data=gate_psum[0:i_size, 0:t_size],
                    op0=nl.minimum,
                    operand0=gate_limit,
                )
                glu_sb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(
                    dst=glu_sb[0:i_size, 0:t_size],
                    op=nl.gelu_apprx_sigmoid,
                    data=gate_sb_f32[0:i_size, 0:t_size],
                )
                # up = clamp(up, -up_limit, up_limit).
                up_sb_f32 = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=up_sb_f32[0:i_size, 0:t_size],
                    data=up_psum[0:i_size, 0:t_size],
                    op0=nl.minimum,
                    operand0=up_limit,
                    op1=nl.maximum,
                    operand1=-up_limit,
                )
                # act = (up + 1) * glu. Round to the weight dtype for the matmul.
                nisa.scalar_tensor_tensor(
                    dst=act_t[0:i_size, i_tile, 0:t_size],
                    data=up_sb_f32[0:i_size, 0:t_size],
                    op0=nl.add,
                    operand0=1.0,
                    op1=nl.multiply,
                    operand1=glu_sb[0:i_size, 0:t_size],
                )

            # Down projection: out[t, h] = sum over I of act_t[i, t] * down[i, h].
            for o_tile in range(num_out_tiles):
                o_start = o_tile * _DOWN_TILE
                o_size = min(_DOWN_TILE, H - o_start)
                out_psum = nl.ndarray((P, _DOWN_TILE), dtype=nl.float32, buffer=nl.psum)
                for i_tile in range(num_i_tiles):
                    i_size = min(P, I - i_tile * P)
                    nisa.nc_matmul(
                        dst=out_psum[0:t_size, 0:o_size],
                        stationary=act_t[0:i_size, i_tile, 0:t_size],
                        moving=down_sb[0:i_size, i_tile, o_start : o_start + o_size],
                        accumulate=(i_tile > 0),
                    )
                out_sb = nl.ndarray((P, _DOWN_TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=out_sb[0:t_size, 0:o_size], src=out_psum[0:t_size, 0:o_size]
                )
                nisa.dma_copy(
                    dst=out[t_start : t_start + t_size, o_start : o_start + o_size],
                    src=out_sb[0:t_size, 0:o_size],
                )

    return out
