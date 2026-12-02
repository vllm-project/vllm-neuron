# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels for the gated short convolution of the LFM2 ShortConv mixer.

The LFM2 ShortConv mixer projects each token to three channel blocks ``B``,
``C`` and ``x``. It then computes::

    bx[t]  = B[t] * x[t]
    out[t] = sum_j w[:, j] * bx[t - (K - 1) + j]      # causal depthwise FIR
    y[t]   = C[t] * out[t]

The FIR has no bias and no activation. The ``K - 1`` values before the first
token come from ``prior``, which the caller reads from the paged cache. A zero
``prior`` gives the zero left padding of a new sequence.

Two entry points are available:

- ``lfm2_short_conv_prefill`` processes one sequence of ``S`` tokens. It
  returns ``y`` channel-major (``[C, S]``), which is the ``BNdS`` layout of the
  output projection kernel, and ``bx`` token-major (``[S, C]``) for the cache.
- ``lfm2_short_conv_decode`` processes one token for each of ``N`` sequences.
  It returns ``y`` and ``bx`` token-major (``[N, C]``).

Channels map to the partition axis. At LNC2 the two programs each take one
half of the channels, so no cross-core data exchange occurs.

The FIR reads ``bx`` after a bf16 rounding. The cache also holds bf16 ``bx``,
so prefill and decode read the same values. The FIR accumulates in fp32.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info
from nkilib.core.utils.tiled_range import TiledRange

# Partition-dim tile height. The compiler needs a Python int for SBUF shapes.
_PMAX = 128

# Free-dim tile width of the FIR pass in prefill.
_F_TILE = 512

# Largest prefill length. The fp32 FIR buffer and the bf16 C buffer use
# 6 bytes for each token in each partition, so 16384 tokens use 96 KiB.
MAX_PREFILL_TOKENS = 16384


def _channel_shard(num_channels: int):
    """Return ``(c_start, c_size)`` of the channel shard for this program."""
    _, num_shards, shard_id = get_verified_program_sharding_info(
        "lfm2_short_conv", (0, 1), 2
    )
    kernel_assert(
        num_channels % num_shards == 0,
        f"Channel count {num_channels} is not divisible by the LNC degree "
        f"{num_shards}. Use a channel count that divides evenly.",
    )
    c_size = num_channels // num_shards
    kernel_assert(
        c_size <= _PMAX,
        f"Channel shard {c_size} is larger than {_PMAX} partitions. Use more "
        f"tensor-parallel ranks or a higher LNC degree.",
    )
    return shard_id * c_size, c_size


def _transpose_to_sbuf(dst_sb, src_sb, rows: int, cols: int):
    """Copy ``src_sb[0:rows, 0:cols]`` transposed into ``dst_sb[0:cols, 0:rows]``.

    The Tensor Engine writes the transpose to PSUM in the input dtype. The
    PSUM to SBUF copy casts to the dtype of ``dst_sb``.
    """
    psum = nl.ndarray((_PMAX, _PMAX), dtype=src_sb.dtype, buffer=nl.psum)
    nisa.nc_transpose(
        dst=psum[0:cols, 0:rows],
        data=src_sb[0:rows, 0:cols],
        engine=nisa.tensor_engine,
    )
    nisa.tensor_copy(dst=dst_sb, src=psum[0:cols, 0:rows])


def _load_weight_fp32(conv_weight, c0: int, cs: int, taps: int):
    """Load ``conv_weight[c0:c0+cs, :]`` into SBUF and cast it to fp32.

    The DMA keeps the HBM dtype. A Vector Engine copy then does the cast.
    """
    w_raw = nl.ndarray((_PMAX, taps), dtype=conv_weight.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_raw[0:cs, 0:taps], src=conv_weight[c0 : c0 + cs, 0:taps])
    w_sb = nl.ndarray((_PMAX, taps), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w_sb[0:cs, 0:taps], src=w_raw[0:cs, 0:taps])
    return w_sb


@nki.jit
def lfm2_short_conv_prefill(
    bcx: nl.ndarray,
    prior: nl.ndarray,
    conv_weight: nl.ndarray,
):
    """Gated causal short convolution for one prefill sequence.

    Dimensions:
        S: Number of tokens in the sequence chunk. 1 < S <= 16384.
        C: Channels on this tensor-parallel rank. C / LNC <= 128.
        K: Convolution width (3 for LFM2).

    Args:
        bcx: bf16 ``[S, 3 * C]`` @ HBM. The in-projection output, in the order
            ``B | C | x``.
        prior: bf16 ``[K - 1, C]`` @ HBM. The ``bx`` values of the ``K - 1``
            positions before the first token. Zero for a new sequence.
        conv_weight: ``[C, K]`` @ HBM. The depthwise convolution weight.

    Returns:
        y: bf16 ``[C, S]`` @ HBM. The gated convolution output, channel-major.
        bx: bf16 ``[S, C]`` @ HBM. The ``B * x`` values for the cache.

    Pseudocode:
        ext[:, 0:K-1] = prior.T
        for each 128-token tile:
            bx_tile = B * x                       # token-major, bf16
            store bx_tile
            ext[:, K-1+t] = bx_tile.T             # channel-major, fp32
            c_cm[:, t] = C.T
        for each 512-column tile:
            acc = sum_j w[:, j] * ext[:, t + j]
            y[:, t] = c_cm[:, t] * bf16(acc)
    """
    S, three_c = bcx.shape
    C = three_c // 3
    K = conv_weight.shape[1]
    kernel_assert(three_c == 3 * C, f"bcx width {three_c} is not 3 * C.")
    kernel_assert(
        tuple(prior.shape) == (K - 1, C),
        f"prior shape {tuple(prior.shape)} is not ({K - 1}, {C}).",
    )
    kernel_assert(
        conv_weight.shape[0] == C,
        f"conv_weight has {conv_weight.shape[0]} channels. bcx has {C}.",
    )
    kernel_assert(
        S <= MAX_PREFILL_TOKENS,
        f"Prefill length {S} is larger than {MAX_PREFILL_TOKENS}. Use a "
        f"smaller prefill chunk.",
    )
    kernel_assert(K >= 2 and K - 1 <= _PMAX, f"Convolution width {K} is not valid.")

    y_out = nl.ndarray((C, S), dtype=bcx.dtype, buffer=nl.shared_hbm)
    bx_out = nl.ndarray((S, C), dtype=bcx.dtype, buffer=nl.shared_hbm)

    c0, cs = _channel_shard(C)

    w_sb = _load_weight_fp32(conv_weight, c0, cs, K)

    # Channel-major buffers for the full sequence. ext holds the prior in
    # columns 0..K-2 and the bx of token t in column K-1+t.
    ext = nl.ndarray((_PMAX, S + K - 1), dtype=nl.float32, buffer=nl.sbuf)
    c_cm = nl.ndarray((_PMAX, S), dtype=bcx.dtype, buffer=nl.sbuf)

    prior_tok = nl.ndarray((_PMAX, _PMAX), dtype=prior.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=prior_tok[0 : K - 1, 0:cs], src=prior[0 : K - 1, c0 : c0 + cs])
    _transpose_to_sbuf(ext[0:cs, 0 : K - 1], prior_tok, K - 1, cs)

    # Pass 1: gate B * x, store bx, and fill the channel-major buffers.
    for t_tile in TiledRange(S, _PMAX):
        t0 = t_tile.start_offset
        ts = t_tile.size

        b_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        c_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        x_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_tok[0:ts, 0:cs], src=bcx[t0 : t0 + ts, c0 : c0 + cs])
        nisa.dma_copy(
            dst=c_tok[0:ts, 0:cs], src=bcx[t0 : t0 + ts, C + c0 : C + c0 + cs]
        )
        nisa.dma_copy(
            dst=x_tok[0:ts, 0:cs],
            src=bcx[t0 : t0 + ts, 2 * C + c0 : 2 * C + c0 + cs],
        )

        bx_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=bx_tok[0:ts, 0:cs],
            data1=b_tok[0:ts, 0:cs],
            data2=x_tok[0:ts, 0:cs],
            op=nl.multiply,
        )
        nisa.dma_copy(dst=bx_out[t0 : t0 + ts, c0 : c0 + cs], src=bx_tok[0:ts, 0:cs])

        _transpose_to_sbuf(ext[0:cs, K - 1 + t0 : K - 1 + t0 + ts], bx_tok, ts, cs)
        _transpose_to_sbuf(c_cm[0:cs, t0 : t0 + ts], c_tok, ts, cs)

    # Pass 2: causal FIR and C gate. It only reads the buffers of pass 1.
    for f_tile in TiledRange(S, _F_TILE):
        f0 = f_tile.start_offset
        fs = f_tile.size

        acc = nl.ndarray((_PMAX, _F_TILE), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=acc[0:cs, 0:fs],
            data=ext[0:cs, K - 1 + f0 : K - 1 + f0 + fs],
            op0=nl.multiply,
            operand0=w_sb[0:cs, K - 1 : K],
        )
        for tap_idx in range(K - 1):
            nisa.scalar_tensor_tensor(
                dst=acc[0:cs, 0:fs],
                data=ext[0:cs, tap_idx + f0 : tap_idx + f0 + fs],
                op0=nl.multiply,
                operand0=w_sb[0:cs, tap_idx : tap_idx + 1],
                op1=nl.add,
                operand1=acc[0:cs, 0:fs],
            )

        conv_bf = nl.ndarray((_PMAX, _F_TILE), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=conv_bf[0:cs, 0:fs], src=acc[0:cs, 0:fs])

        y_sb = nl.ndarray((_PMAX, _F_TILE), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=y_sb[0:cs, 0:fs],
            data1=c_cm[0:cs, f0 : f0 + fs],
            data2=conv_bf[0:cs, 0:fs],
            op=nl.multiply,
        )
        nisa.dma_copy(dst=y_out[c0 : c0 + cs, f0 : f0 + fs], src=y_sb[0:cs, 0:fs])

    return y_out, bx_out


@nki.jit
def lfm2_short_conv_decode(
    bcx: nl.ndarray,
    prior: nl.ndarray,
    conv_weight: nl.ndarray,
):
    """Gated causal short convolution for one decode token of each sequence.

    Dimensions:
        N: Number of sequences (decode batch).
        C: Channels on this tensor-parallel rank. C / LNC <= 128.
        K: Convolution width (3 for LFM2).

    Args:
        bcx: bf16 ``[N, 3 * C]`` @ HBM. The in-projection output of the current
            token, in the order ``B | C | x``.
        prior: bf16 ``[K - 1, N, C]`` @ HBM. ``prior[j]`` holds the ``bx`` of
            position ``p - (K - 1) + j`` for each sequence at position ``p``.
            Zero for a position before the sequence start.
        conv_weight: ``[C, K]`` @ HBM. The depthwise convolution weight.

    Returns:
        y: bf16 ``[N, C]`` @ HBM. The gated convolution output, token-major.
        bx: bf16 ``[N, C]`` @ HBM. The ``B * x`` values for the cache.

    Pseudocode:
        for each 128-sequence tile:
            bx = B * x
            store bx
            acc = w[:, K-1] * bx.T + sum_{j<K-1} w[:, j] * prior[j].T
            y = (C.T * bf16(acc)).T
    """
    N, three_c = bcx.shape
    C = three_c // 3
    K = conv_weight.shape[1]
    kernel_assert(three_c == 3 * C, f"bcx width {three_c} is not 3 * C.")
    kernel_assert(
        tuple(prior.shape) == (K - 1, N, C),
        f"prior shape {tuple(prior.shape)} is not ({K - 1}, {N}, {C}).",
    )
    kernel_assert(
        conv_weight.shape[0] == C,
        f"conv_weight has {conv_weight.shape[0]} channels. bcx has {C}.",
    )

    y_out = nl.ndarray((N, C), dtype=bcx.dtype, buffer=nl.shared_hbm)
    bx_out = nl.ndarray((N, C), dtype=bcx.dtype, buffer=nl.shared_hbm)

    c0, cs = _channel_shard(C)

    w_sb = _load_weight_fp32(conv_weight, c0, cs, K)

    for n_tile in TiledRange(N, _PMAX):
        n0 = n_tile.start_offset
        ns = n_tile.size

        b_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        c_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        x_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_tok[0:ns, 0:cs], src=bcx[n0 : n0 + ns, c0 : c0 + cs])
        nisa.dma_copy(
            dst=c_tok[0:ns, 0:cs], src=bcx[n0 : n0 + ns, C + c0 : C + c0 + cs]
        )
        nisa.dma_copy(
            dst=x_tok[0:ns, 0:cs],
            src=bcx[n0 : n0 + ns, 2 * C + c0 : 2 * C + c0 + cs],
        )

        bx_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=bx_tok[0:ns, 0:cs],
            data1=b_tok[0:ns, 0:cs],
            data2=x_tok[0:ns, 0:cs],
            op=nl.multiply,
        )
        nisa.dma_copy(dst=bx_out[n0 : n0 + ns, c0 : c0 + cs], src=bx_tok[0:ns, 0:cs])

        bx_cm = nl.ndarray((_PMAX, _PMAX), dtype=nl.float32, buffer=nl.sbuf)
        _transpose_to_sbuf(bx_cm[0:cs, 0:ns], bx_tok, ns, cs)
        c_cm = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        _transpose_to_sbuf(c_cm[0:cs, 0:ns], c_tok, ns, cs)

        # The current token is the last tap.
        acc = nl.ndarray((_PMAX, _PMAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=acc[0:cs, 0:ns],
            data=bx_cm[0:cs, 0:ns],
            op0=nl.multiply,
            operand0=w_sb[0:cs, K - 1 : K],
        )
        for tap_idx in range(K - 1):
            p_tok = nl.ndarray((_PMAX, _PMAX), dtype=prior.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=p_tok[0:ns, 0:cs],
                src=prior[tap_idx, n0 : n0 + ns, c0 : c0 + cs],
            )
            p_cm = nl.ndarray((_PMAX, _PMAX), dtype=nl.float32, buffer=nl.sbuf)
            _transpose_to_sbuf(p_cm[0:cs, 0:ns], p_tok, ns, cs)
            nisa.scalar_tensor_tensor(
                dst=acc[0:cs, 0:ns],
                data=p_cm[0:cs, 0:ns],
                op0=nl.multiply,
                operand0=w_sb[0:cs, tap_idx : tap_idx + 1],
                op1=nl.add,
                operand1=acc[0:cs, 0:ns],
            )

        conv_bf = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=conv_bf[0:cs, 0:ns], src=acc[0:cs, 0:ns])
        y_cm = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=y_cm[0:cs, 0:ns],
            data1=c_cm[0:cs, 0:ns],
            data2=conv_bf[0:cs, 0:ns],
            op=nl.multiply,
        )

        y_tok = nl.ndarray((_PMAX, _PMAX), dtype=bcx.dtype, buffer=nl.sbuf)
        _transpose_to_sbuf(y_tok[0:ns, 0:cs], y_cm, cs, ns)
        nisa.dma_copy(dst=y_out[n0 : n0 + ns, c0 : c0 + cs], src=y_tok[0:ns, 0:cs])

    return y_out, bx_out


def _short_conv_reference(
    bcx: torch.Tensor, prior: torch.Tensor, conv_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(y, bx)`` token-major for one sequence with plain torch ops.

    ``bcx`` is ``[S, 3C]`` and ``prior`` is ``[K - 1, C]``. The FIR reads the
    bf16-rounded ``bx`` and accumulates in fp32, the same as the kernels.
    """
    channels = bcx.shape[-1] // 3
    b, c, x = bcx.split(channels, dim=-1)
    bx = b * x
    ext = torch.cat([prior.to(bx.dtype), bx], dim=0).float()  # [S + K - 1, C]
    taps = conv_weight.shape[1]
    seq = bcx.shape[0]
    acc = torch.zeros(seq, channels, dtype=torch.float32, device=bcx.device)
    for tap_idx in range(taps):
        acc = acc + ext[tap_idx : tap_idx + seq] * conv_weight[:, tap_idx].float()
    y = c * acc.to(bcx.dtype)
    return y, bx


def lfm2_short_conv_prefill_torch_ref(
    bcx: torch.Tensor,
    prior: torch.Tensor,
    conv_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`lfm2_short_conv_prefill`.

    Args:
        bcx: ``[S, 3C]`` in-projection output (``B | C | x``).
        prior: ``[K - 1, C]`` ``bx`` values before the first token.
        conv_weight: ``[C, K]`` depthwise weight.

    Returns:
        Dict with ``"y"`` (``[C, S]``) and ``"bx"`` (``[S, C]``).

    Example:
        >>> import torch
        >>> out = lfm2_short_conv_prefill_torch_ref(
        ...     torch.ones(4, 6), torch.zeros(2, 2), torch.ones(2, 3)
        ... )
        >>> out["y"].shape, out["bx"].shape
        (torch.Size([2, 4]), torch.Size([4, 2]))
    """
    y, bx = _short_conv_reference(bcx, prior, conv_weight)
    return {"y": y.transpose(0, 1).contiguous(), "bx": bx}


def lfm2_short_conv_decode_torch_ref(
    bcx: torch.Tensor,
    prior: torch.Tensor,
    conv_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`lfm2_short_conv_decode`.

    Args:
        bcx: ``[N, 3C]`` in-projection output of the current token.
        prior: ``[K - 1, N, C]`` ``bx`` values of the previous positions.
        conv_weight: ``[C, K]`` depthwise weight.

    Returns:
        Dict with ``"y"`` (``[N, C]``) and ``"bx"`` (``[N, C]``).

    Example:
        >>> import torch
        >>> out = lfm2_short_conv_decode_torch_ref(
        ...     torch.ones(3, 6), torch.zeros(2, 3, 2), torch.ones(2, 3)
        ... )
        >>> out["y"].shape
        torch.Size([3, 2])
    """
    channels = bcx.shape[-1] // 3
    b, c, x = bcx.split(channels, dim=-1)
    bx = b * x
    # ext[j] is the bx of tap j. The current token is the last tap.
    ext = torch.cat([prior.to(bx.dtype), bx.unsqueeze(0)], dim=0).float()
    acc = (ext * conv_weight.float().t().unsqueeze(1)).sum(dim=0)
    return {"y": c * acc.to(bcx.dtype), "bx": bx}
