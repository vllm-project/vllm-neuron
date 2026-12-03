# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode linear projection with one rounding of the result (NKI kernel).

Computes::

    out = ((x @ w) + bias) * scale      # scale applies to columns [0, scale_cols)

The kernel accumulates the full contraction in FP32 PSUM. It adds the bias in
FP32, applies the column scale in FP32, and casts the result once to the output
dtype. With ``fp32_out=True`` the result stays in FP32, so a caller can keep a
tensor-parallel partial in FP32 through the all-reduce.

Sharding: at grid 2 each core computes one half of the output columns over the
full contraction. No cross-core reduction occurs. At grid 1 one core computes
all columns.

Layout: the contraction index is ``k = k0 * K1 + k1`` with ``k0`` on the
partition axis. Each partition then reads one contiguous ``K1 * n`` block of
the weight.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert

# Partition height. The compiler needs Python ints for SBUF tile shapes.
P_MAX = 128

# PSUM bank width in FP32 elements on Trn2.
N_TILE = 512

# Largest contraction that the kernel keeps in SBUF for one column tile
# (K1 * N_TILE * 2 bytes = 64 KiB for each partition at K = 8192).
MAX_K = 8192


@nki.jit
def linear_fp32_acc_tkg(
    x: nl.ndarray,
    w: nl.ndarray,
    bias: nl.ndarray = None,
    scale_cols: int = 0,
    col_scale: float = 1.0,
    fp32_out: bool = False,
) -> nl.ndarray:
    """Compute ``((x @ w) + bias) * scale`` with FP32 accumulation and one cast.

    Dimensions:
        M: number of decode tokens, 1 to 128.
        K: contraction size, a multiple of 128, a maximum of ``MAX_K``.
        N: output columns, divisible by the launch grid size.

    Args:
        x: ``[M, K]`` activation in HBM (bf16 or fp16).
        w: ``[K, N]`` weight in HBM, the same dtype as ``x``.
        bias: Optional ``[1, N]`` bias in HBM, any float dtype. The kernel adds
            it in FP32.
        scale_cols: Number of leading columns that ``col_scale`` multiplies.
        col_scale: FP32 scale for the columns ``[0, scale_cols)``. The kernel
            applies it after the bias.
        fp32_out: Keep the output in FP32. Otherwise the output has the dtype
            of ``x``.

    Returns:
        ``[M, N]`` output in HBM.

    Pseudocode:
        for each core column shard, for each 512-column tile:
            psum = sum over k1 of x[:, k0 * K1 + k1].T @ w[k0 * K1 + k1, tile]
            acc = fp32(psum) + fp32(bias[tile])
            acc[:, scaled] *= col_scale
            out[:, tile] = cast(acc)

    Example:
        >>> # out = wrap_nki(linear_fp32_acc_tkg)[lnc](x=x, w=w, bias=b)
    """
    M, K = x.shape
    K_w, N = w.shape
    num_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)

    kernel_assert(
        K == K_w, f"x has K={K}, but w has K={K_w}. Use the same contraction size."
    )
    kernel_assert(
        M <= P_MAX, f"M={M} is larger than {P_MAX}. Use 128 or fewer decode tokens."
    )
    kernel_assert(K % P_MAX == 0, f"K={K} is not a multiple of {P_MAX}. Pad K to 128.")
    kernel_assert(
        K <= MAX_K, f"K={K} is larger than {MAX_K}. Use a smaller contraction."
    )
    kernel_assert(
        N % num_shards == 0,
        (f"N={N} does not divide by the grid size {num_shards}. Use LNC 1."),
    )
    kernel_assert(x.dtype == w.dtype, "x and w must have the same dtype.")

    K1 = K // P_MAX
    n_shard = N // num_shards
    n_offset = shard_id * n_shard
    num_n_tiles = (n_shard + N_TILE - 1) // N_TILE
    out_dtype = nl.float32 if fp32_out else x.dtype

    out = nl.ndarray((M, N), dtype=out_dtype, buffer=nl.shared_hbm)

    # Load x transposed: x_sb[k0, m, k1] = x[m, k0 * K1 + k1]. Each (k0, m)
    # pair reads one contiguous run of K1 elements.
    x_sb = nl.ndarray((P_MAX, M, K1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=x_sb,
        src=x.ap(pattern=[[K1, P_MAX], [K, M], [1, K1]], offset=0),
    )

    for n_idx in nl.affine_range(num_n_tiles):
        n_start = n_offset + n_idx * N_TILE
        n_size = min(N_TILE, n_shard - n_idx * N_TILE)

        # w_sb[k0, k1, n] = w[k0 * K1 + k1, n_start + n]
        w_sb = nl.ndarray((P_MAX, K1, N_TILE), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=w_sb[0:P_MAX, 0:K1, 0:n_size],
            src=w.ap(
                pattern=[[K1 * N, P_MAX], [N, K1], [1, n_size]],
                offset=n_start,
            ),
        )

        psum = nl.ndarray((P_MAX, N_TILE), dtype=nl.float32, buffer=nl.psum)
        for k1 in nl.affine_range(K1):
            nisa.nc_matmul(
                dst=psum[0:M, 0:n_size],
                stationary=x_sb[0:P_MAX, 0:M, k1],
                moving=w_sb[0:P_MAX, k1, 0:n_size],
                accumulate=(k1 > 0),
            )

        acc = nl.ndarray((P_MAX, N_TILE), dtype=nl.float32, buffer=nl.sbuf)
        # The NKI kernel pattern of the plugin, whose ruff config ignores E711
        # for its kernels.
        if bias != None:  # noqa: E711
            bias_sb = nl.ndarray((P_MAX, N_TILE), dtype=bias.dtype, buffer=nl.sbuf)
            # Broadcast the bias row to the M token partitions.
            nisa.dma_copy(
                dst=bias_sb[0:M, 0:n_size],
                src=bias.ap(pattern=[[0, M], [1, n_size]], offset=n_start),
            )
            bias_f32 = nl.ndarray((P_MAX, N_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=bias_f32[0:M, 0:n_size], src=bias_sb[0:M, 0:n_size])
            nisa.tensor_tensor(
                dst=acc[0:M, 0:n_size],
                data1=psum[0:M, 0:n_size],
                data2=bias_f32[0:M, 0:n_size],
                op=nl.add,
            )
        else:
            nisa.tensor_copy(dst=acc[0:M, 0:n_size], src=psum[0:M, 0:n_size])

        # Scale the part of this tile that is inside [0, scale_cols).
        s_end = min(scale_cols - n_start, n_size)
        if s_end > 0:
            nisa.tensor_scalar(
                dst=acc[0:M, 0:s_end],
                data=acc[0:M, 0:s_end],
                op0=nl.multiply,
                operand0=col_scale,
            )

        if fp32_out:
            nisa.dma_copy(
                dst=out[0:M, n_start : n_start + n_size], src=acc[0:M, 0:n_size]
            )
        else:
            # The only rounding of the result.
            res = nl.ndarray((P_MAX, N_TILE), dtype=out_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res[0:M, 0:n_size], src=acc[0:M, 0:n_size])
            nisa.dma_copy(
                dst=out[0:M, n_start : n_start + n_size], src=res[0:M, 0:n_size]
            )

    return out


def linear_fp32_acc_tkg_torch_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor = None,
    scale_cols: int = 0,
    col_scale: float = 1.0,
    fp32_out: bool = False,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`linear_fp32_acc_tkg`.

    The signature matches the kernel. The result is a dict keyed by output name.

    Args:
        x: ``[M, K]`` activation.
        w: ``[K, N]`` weight.
        bias: Optional ``[1, N]`` bias.
        scale_cols: Number of leading columns that ``col_scale`` multiplies.
        col_scale: Scale for the columns ``[0, scale_cols)``.
        fp32_out: Keep the output in FP32.

    Returns:
        Dict with key ``"out"`` that holds the ``[M, N]`` result.

    Example:
        >>> import torch
        >>> x = torch.ones(1, 128)
        >>> w = torch.ones(128, 4)
        >>> linear_fp32_acc_tkg_torch_ref(x=x, w=w)["out"].shape
        torch.Size([1, 4])
    """
    acc = x.float() @ w.float()
    if bias is not None:
        acc = acc + bias.float()
    if scale_cols > 0:
        acc[:, :scale_cols] = acc[:, :scale_cols] * col_scale
    return {"out": acc if fp32_out else acc.to(x.dtype)}
