# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Non-gated xIELU MLP NKI kernel for one tensor-parallel rank.

Computes the Apertus MLP on the intermediate shard of one rank::

    out = xielu(x @ up_w) @ down_w

The kernel has no gate projection. xIELU (https://arxiv.org/abs/2411.13010) is
elementwise. It uses four scalars that the caller transforms already::

    y = alpha_p * h * h + beta * h                          for h > 0
    y = (exp(min(h, eps)) - 1 - h) * alpha_n + beta * h     for h <= 0

The kernel keeps the up projection, xIELU and the down projection on chip. It
writes one FP32 partial sum. The caller reduces the partial sums across the
tensor-parallel ranks in FP32, then casts to BF16 one time.

Data flow for each token tile of up to ``_T_TILE`` tokens:

1. Load ``x`` rows and transpose each 128-column block on the PE (identity
   matmul) into ``xT[h, t]``.
2. Up projection: ``inter[i, t] = sum_h up_w[h, i] * xT[h, t]``, with FP32
   accumulation in PSUM. The intermediate axis is on the partitions.
3. xIELU in FP32 on the vector and scalar engines. Store the result as BF16
   ``interT[i, t]``, which is the stationary operand of step 4.
4. Down projection: ``out[t, h] = sum_i interT[i, t] * down_w[i, h]``, with FP32
   accumulation in PSUM. Store FP32 rows to HBM.

LNC sharding: a grid of 2 splits the token axis when each core gets a minimum
of 128 tokens. A smaller token count (decode) splits the output H axis of the
down projection, and each core computes the full up projection.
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

# Partition-dim tile height. The compiler needs Python ints for SBUF shapes.
_P = 128

# Token tile width. It is the moving free size of the up projection, so it
# must not exceed the PSUM bank width of 512 FP32 elements.
_T_TILE = 512

# Number of intermediate columns that one weight load of the up projection
# holds (4 PE tiles of 128 columns).
_I_GROUP = 512

# Output H tile width of the down projection (one PSUM bank).
_H_TILE = 512

# SBUF limits of this tiling, for each partition at H = I = 4096: xT and the up
# weight group use 32 KiB each, interT and the down weight tile use 32 KiB
# each, and the FP32 xIELU temporaries use 16 KiB. The total stays below the
# 192 KiB of one Trn2 partition.
_MAX_H = 4096
_MAX_I = 4096

# Column order of the ``params`` input.
_ALPHA_P, _ALPHA_N, _BETA, _EPS = 0, 1, 2, 3
_NUM_PARAMS = 4


def _identity(dtype) -> nl.ndarray:
    """Build a ``[128, 128]`` identity matrix in SBUF for a PE transpose.

    Args:
        dtype: Element type of the matrix.

    Returns:
        SBUF tensor with 1 on the diagonal and 0 elsewhere.

    Example:
        >>> # ident = _identity(nl.bfloat16)
    """
    rows = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=rows, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    cols = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=cols, pattern=[[1, _P]], offset=0, channel_multiplier=0)
    ident = nl.ndarray((_P, _P), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=cols, op0=nl.equal, operand0=rows)
    return ident


def _xielu_tile(dst, h_psum, params_sb, rows: int, cols: int) -> None:
    """Apply xIELU in FP32 to one PSUM tile and write the result to ``dst``.

    Args:
        dst: SBUF destination view with shape ``[rows, cols]``.
        h_psum: PSUM tile that holds the up projection, ``[rows, cols]``.
        params_sb: SBUF ``[128, 4]`` FP32 scalars (alpha_p, alpha_n, beta, eps).
        rows: Number of valid partitions.
        cols: Number of valid tokens.

    Example:
        >>> # _xielu_tile(inter_t[0:128, 0, 0:512], psum, params_sb, 128, 512)
    """
    alpha_p = params_sb[0:rows, _ALPHA_P : _ALPHA_P + 1]
    alpha_n = params_sb[0:rows, _ALPHA_N : _ALPHA_N + 1]
    beta = params_sb[0:rows, _BETA : _BETA + 1]
    eps = params_sb[0:rows, _EPS : _EPS + 1]

    h = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=h[0:rows, 0:cols], src=h_psum[0:rows, 0:cols])

    pos_mask = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pos_mask[0:rows, 0:cols],
        data=h[0:rows, 0:cols],
        op0=nl.greater,
        operand0=0.0,
    )
    neg_mask = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=neg_mask[0:rows, 0:cols],
        data=h[0:rows, 0:cols],
        op0=nl.less_equal,
        operand0=0.0,
    )

    # Positive branch: alpha_p * h * h, masked to h > 0.
    square = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=square[0:rows, 0:cols], op=nl.square, data=h[0:rows, 0:cols])
    pos = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=pos[0:rows, 0:cols],
        data=square[0:rows, 0:cols],
        op0=nl.multiply,
        operand0=alpha_p,
        op1=nl.multiply,
        operand1=pos_mask[0:rows, 0:cols],
    )

    # Negative branch: (exp(min(h, eps)) - 1 - h) * alpha_n, masked to h <= 0.
    # The min() keeps exp() finite on the masked positive values. In FP32, the
    # absolute error of exp() - 1 against expm1() is approximately 1e-7. This
    # is much smaller than one BF16 step of the output.
    clamped = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=clamped[0:rows, 0:cols],
        data=h[0:rows, 0:cols],
        op0=nl.minimum,
        operand0=eps,
    )
    expo = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=expo[0:rows, 0:cols], op=nl.exp, data=clamped[0:rows, 0:cols])
    diff = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=diff[0:rows, 0:cols],
        data=expo[0:rows, 0:cols],
        op0=nl.subtract,
        operand0=1.0,
        op1=nl.subtract,
        operand1=h[0:rows, 0:cols],
    )
    neg = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=neg[0:rows, 0:cols],
        data=diff[0:rows, 0:cols],
        op0=nl.multiply,
        operand0=alpha_n,
        op1=nl.multiply,
        operand1=neg_mask[0:rows, 0:cols],
    )

    # Linear term of both branches: beta * h. Add the positive branch here.
    lin_pos = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=lin_pos[0:rows, 0:cols],
        data=h[0:rows, 0:cols],
        op0=nl.multiply,
        operand0=beta,
        op1=nl.add,
        operand1=pos[0:rows, 0:cols],
    )
    nisa.tensor_tensor(
        dst=dst,
        data1=lin_pos[0:rows, 0:cols],
        data2=neg[0:rows, 0:cols],
        op=nl.add,
    )


@nki.jit
def xielu_mlp(
    x: nl.ndarray,
    up_w: nl.ndarray,
    down_w: nl.ndarray,
    params: nl.ndarray,
) -> nl.ndarray:
    """Compute ``xielu(x @ up_w) @ down_w`` with an FP32 output.

    Dimensions:
        T: Token count, any size.
        H: Hidden size. It must be a multiple of 128 and at most 4096.
        I: Intermediate size of this rank, at most 4096. The last PE tile can
            be partial (for example I = 1344 = 10 * 128 + 64).

    Args:
        x: BF16 HBM ``[T, H]`` activation.
        up_w: BF16 HBM ``[H, I]`` up projection shard.
        down_w: BF16 HBM ``[I, H]`` down projection shard.
        params: FP32 HBM ``[128, 4]`` xIELU scalars after the transform. The
            columns are ``alpha_p = softplus(raw_p)``,
            ``alpha_n = beta + softplus(raw_n)``, ``beta`` and ``eps``. Each
            row holds the same values.

    Returns:
        FP32 HBM ``[T, H]`` partial sum of this rank.

    Pseudocode:
        for each token tile t:
            xT = transpose(x[t])
            for each intermediate tile i:
                inter[i, t] = xielu(sum_h up_w[h, i] * xT[h, t])
            for each 128-token subtile s, each H tile j:
                out[s, j] = sum_i inter[i, s] * down_w[i, j]

    Example:
        >>> # out = xielu_mlp(x, up_w, down_w, params)
    """
    t_size, h_size = x.shape
    kernel_assert(
        tuple(up_w.shape)[0] == h_size,
        f"up_w must be [H={h_size}, I]. Got {tuple(up_w.shape)}.",
    )
    i_size = up_w.shape[1]
    kernel_assert(
        tuple(down_w.shape) == (i_size, h_size),
        f"down_w must be [I={i_size}, H={h_size}]. Got {tuple(down_w.shape)}.",
    )
    kernel_assert(
        tuple(params.shape) == (_P, _NUM_PARAMS),
        f"params must be [{_P}, {_NUM_PARAMS}]. Got {tuple(params.shape)}.",
    )
    kernel_assert(
        h_size % _P == 0 and h_size <= _MAX_H,
        f"H ({h_size}) must be a multiple of {_P} and at most {_MAX_H}.",
    )
    kernel_assert(i_size <= _MAX_I, f"I ({i_size}) must be at most {_MAX_I}.")

    n_h_tiles = h_size // _P
    n_i_tiles = div_ceil(i_size, _P)

    # LNC sharding. Split the tokens when each core gets 128 tokens or more.
    # Otherwise split the output H axis. Both splits write disjoint slices of
    # ``out``, so the cores need no reduction.
    _, num_shards, shard_id = get_verified_program_sharding_info("xielu_mlp", (0, 1))
    t_begin = 0
    t_end = t_size
    h_begin = 0
    h_end = h_size
    if num_shards > 1 and t_size >= num_shards * _P:
        t_per_shard = div_ceil(t_size, num_shards)
        t_begin = shard_id * t_per_shard
        t_end = min(t_size, t_begin + t_per_shard)
    elif num_shards > 1:
        kernel_assert(
            h_size % num_shards == 0,
            f"H ({h_size}) must divide by the LNC grid ({num_shards}).",
        )
        h_per_shard = h_size // num_shards
        h_begin = shard_id * h_per_shard
        h_end = h_begin + h_per_shard

    out = nl.ndarray((t_size, h_size), dtype=nl.float32, buffer=nl.shared_hbm)

    ident = _identity(x.dtype)
    params_sb = nl.ndarray((_P, _NUM_PARAMS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=params_sb, src=params[0:_P, 0:_NUM_PARAMS])

    for t0 in range(t_begin, t_end, _T_TILE):
        tt = min(_T_TILE, t_end - t0)
        n_t_sub = div_ceil(tt, _P)

        # Step 1: transpose the activation into xT[h, k, t].
        x_t = nl.ndarray((_P, n_h_tiles, _T_TILE), dtype=x.dtype, buffer=nl.sbuf)
        for ts in range(n_t_sub):
            s0 = ts * _P
            tsz = min(_P, tt - s0)
            x_sb = nl.ndarray((_P, h_size), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_sb[0:tsz, 0:h_size],
                src=x[t0 + s0 : t0 + s0 + tsz, 0:h_size],
            )
            for k in range(n_h_tiles):
                tr_psum = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=tr_psum[0:_P, 0:tsz],
                    stationary=x_sb[0:tsz, k * _P : (k + 1) * _P],
                    moving=ident[0:tsz, 0:tsz],
                    accumulate=False,
                )
                nisa.tensor_copy(
                    dst=x_t[0:_P, k, s0 : s0 + tsz], src=tr_psum[0:_P, 0:tsz]
                )

        # Steps 2 and 3: up projection and xIELU into interT[i, j, t].
        inter_t = nl.ndarray((_P, n_i_tiles, _T_TILE), dtype=x.dtype, buffer=nl.sbuf)
        for g0 in range(0, i_size, _I_GROUP):
            gsz = min(_I_GROUP, i_size - g0)
            w_up = nl.ndarray(
                (_P, n_h_tiles, _I_GROUP), dtype=up_w.dtype, buffer=nl.sbuf
            )
            for k in range(n_h_tiles):
                nisa.dma_copy(
                    dst=w_up[0:_P, k, 0:gsz],
                    src=up_w[k * _P : (k + 1) * _P, g0 : g0 + gsz],
                )
            for c0 in range(0, gsz, _P):
                isz = min(_P, gsz - c0)
                i_tile = (g0 + c0) // _P
                up_psum = nl.ndarray((_P, _T_TILE), dtype=nl.float32, buffer=nl.psum)
                for k in range(n_h_tiles):
                    nisa.nc_matmul(
                        dst=up_psum[0:isz, 0:tt],
                        stationary=w_up[0:_P, k, c0 : c0 + isz],
                        moving=x_t[0:_P, k, 0:tt],
                        accumulate=(k > 0),
                    )
                _xielu_tile(inter_t[0:isz, i_tile, 0:tt], up_psum, params_sb, isz, tt)

        # Step 4: down projection, accumulated over the intermediate tiles.
        for h0 in range(h_begin, h_end, _H_TILE):
            hsz = min(_H_TILE, h_end - h0)
            w_down = nl.ndarray(
                (_P, n_i_tiles, _H_TILE), dtype=down_w.dtype, buffer=nl.sbuf
            )
            for j in range(n_i_tiles):
                ksz = min(_P, i_size - j * _P)
                nisa.dma_copy(
                    dst=w_down[0:ksz, j, 0:hsz],
                    src=down_w[j * _P : j * _P + ksz, h0 : h0 + hsz],
                )
            for ts in range(n_t_sub):
                s0 = ts * _P
                tsz = min(_P, tt - s0)
                down_psum = nl.ndarray((_P, _H_TILE), dtype=nl.float32, buffer=nl.psum)
                for j in range(n_i_tiles):
                    ksz = min(_P, i_size - j * _P)
                    nisa.nc_matmul(
                        dst=down_psum[0:tsz, 0:hsz],
                        stationary=inter_t[0:ksz, j, s0 : s0 + tsz],
                        moving=w_down[0:ksz, j, 0:hsz],
                        accumulate=(j > 0),
                    )
                out_sb = nl.ndarray((_P, _H_TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=out_sb[0:tsz, 0:hsz], src=down_psum[0:tsz, 0:hsz])
                nisa.dma_copy(
                    dst=out[t0 + s0 : t0 + s0 + tsz, h0 : h0 + hsz],
                    src=out_sb[0:tsz, 0:hsz],
                )

    return out


def xielu_mlp_torch_ref(
    x: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    params: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`xielu_mlp`.

    The signature matches the kernel. The reference uses ``torch.expm1`` and ``torch.where`` as in the HF
    ``XIELUActivation``. It rounds the intermediate to the input dtype, as the
    kernel does before the down projection.

    Args:
        x: ``[T, H]`` activation.
        up_w: ``[H, I]`` up projection shard.
        down_w: ``[I, H]`` down projection shard.
        params: ``[128, 4]`` or ``[4]`` transformed scalars
            (alpha_p, alpha_n, beta, eps).

    Returns:
        Dict with key ``"out"`` that holds the FP32 ``[T, H]`` result.

    Example:
        >>> import torch
        >>> x = torch.zeros(2, 128, dtype=torch.bfloat16)
        >>> up = torch.zeros(128, 64, dtype=torch.bfloat16)
        >>> down = torch.zeros(64, 128, dtype=torch.bfloat16)
        >>> p = torch.tensor([0.8, 0.8, 0.5, -1e-6]).expand(128, 4)
        >>> xielu_mlp_torch_ref(x, up, down, p)["out"].shape
        torch.Size([2, 128])
    """
    scalars = params.reshape(-1, _NUM_PARAMS)[0].float()
    alpha_p, alpha_n, beta, eps = (scalars[i] for i in range(_NUM_PARAMS))
    h = torch.matmul(x.float(), up_w.float())
    y = torch.where(
        h > 0,
        alpha_p * h * h + beta * h,
        (torch.expm1(torch.minimum(h, eps)) - h) * alpha_n + beta * h,
    )
    out = torch.matmul(y.to(x.dtype).float(), down_w.float())
    return {"out": out}
