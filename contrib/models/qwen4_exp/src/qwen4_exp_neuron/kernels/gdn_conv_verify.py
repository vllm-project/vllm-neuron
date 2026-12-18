# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Multi-token (MTP verify) causal depthwise conv of the GDN layers as one NKI kernel (a layout boundary).

``_gdn_verify_multi_unchunked`` does the conv of the 1 + k verify tokens in plain torch. Then neuronx-cc takes the
layout of the conv windows from their consumers. At B >= 2 it splits the windows across the two LNC programs on the
taps axis (8-byte interleaved stores). That split gives wrong values in a later state-write kernel. A kernel call is a
boundary for that layout analysis. In this kernel, ONE program writes all of the outputs of a request.
This is the multi-token sibling of :mod:`gdn_conv_decode`.

Semantics::

    x = cat(conv_state, mixed.transpose(1, 2))              # [B, C, K + T]
    wins[:, t] = x[..., t + 1 : t + 1 + K]                  # [B, T, C, K], the window that ends at token t
    out = silu(sum_k(wins.float() * weight.float())).to(mixed.dtype)   # [B, T, C], k = 0, 1, ..., K-1 left to right

Layout: channel ``c = p * J + j`` (``p`` is the partition, ``J = C / 128``). Then the state of one request is one
contiguous ``[128, J * K]`` access, the input of one token is ``[128, J]``, a window of one token is ``[128, J * K]``,
and the weight is ``[128, J * K]``. Program ``p`` takes the requests ``[p * ceil(B / P), (p + 1) * ceil(B / P))``.
Each program does 5 DMAs: weight, state, mixed, out and wins (each DMA covers all of the requests and tokens of the
program).
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


def div_ceil(n: int, d: int) -> int:
    """Return ``ceil(n / d)`` for positive integers."""
    return (n + d - 1) // d


def gdn_conv_verify(mixed: nl.NkiTensor, conv_state: nl.NkiTensor, weight: nl.NkiTensor):
    """Causal depthwise conv + silu for T tokens, and the conv window that ends at each token.

    Args:
        mixed: ``[B, T, C]`` the T verify inputs of each request (bf16, the model dtype; the in_proj_qkv output).
        conv_state: ``[B, C, K]`` the last K inputs of each request before token 0, in the dtype of ``mixed``.
        weight: ``[C, K]`` the depthwise conv weight (fp32 or bf16; the products are fp32).

    Returns:
        ``(out, wins)``: ``out`` is ``[B, T, C]`` in the dtype of ``mixed``. ``wins`` is ``[B, T, C, K]`` in the dtype of
        ``conv_state``. ``wins[b, t]`` is the conv window that ends at token ``t`` (the conv state after token ``t``).

    Notes:
        ``C`` must be a multiple of 128. The sum is ``((p0 + p1) + p2) + p3`` in fp32 (for K = 4), as ``.sum(-1)`` on CPU.
        The window copies have the same dtype on both sides, so they copy the bits (also NaN and Inf).
        There is no keep / select. The caller discards the rows past the valid count.

    Example:
        >>> out, wins = gdn_conv_verify(mixed, conv_state, weight)  # doctest: +SKIP
    """
    kernel_assert(len(mixed.shape) == 3, "mixed must be [B, T, C].")
    batch, tokens, channels = mixed.shape
    kernel_assert(len(conv_state.shape) == 3, "conv_state must be [B, C, K].")
    sb, sc, taps = conv_state.shape
    kernel_assert(sb == batch and sc == channels, "conv_state must be [B, C, K] with the B and C of mixed.")
    kernel_assert(tuple(weight.shape) == (channels, taps), "weight must be [C, K].")
    kernel_assert(mixed.dtype == conv_state.dtype, "mixed and conv_state must have the same dtype.")
    kernel_assert(taps >= 2, "K must be 2 or more.")
    kernel_assert(tokens >= 1, "T must be 1 or more.")
    kernel_assert(channels % nl.tile_size.pmax == 0, "C must be a multiple of 128.")

    parts = nl.tile_size.pmax
    per_part = channels // parts  # J: channels on one partition
    row = per_part * taps  # J * K: elements of one window (or one state) on one partition
    ext = taps + tokens  # K + T: the state taps followed by the T new inputs

    out = nl.ndarray((batch, tokens, channels), dtype=mixed.dtype, buffer=nl.shared_hbm, name="gdn_cv_out")
    wins = nl.ndarray((batch, tokens, channels, taps), dtype=conv_state.dtype, buffer=nl.shared_hbm,
                      name="gdn_cv_wins")

    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    per = div_ceil(batch, programs)
    r0 = min(batch, program * per)
    r1 = min(batch, r0 + per)
    if r0 >= r1:
        return out, wins  # no request for this program (for example B = 1 with LNC = 2)
    n = r1 - r0
    nt = n * tokens  # (request, token) pairs of this program; the HBM stride of one pair is C (mixed, out)
    kernel_assert(nt * row * 4 * 4 <= nl.tile_size.sbuf_fmax_bytes, "Too many requests for one program. Reduce B.")

    # Loads: one DMA for each tensor. The (request, token) axes of mixed merge into one axis with stride C.
    w_sb = nl.ndarray((parts, row), dtype=weight.dtype, buffer=nl.sbuf, name="gdn_cv_w")
    nisa.dma_copy(dst=w_sb, src=weight.ap(pattern=[[row, parts], [1, row]], offset=0))
    st_sb = nl.ndarray((parts, n, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="gdn_cv_state")
    nisa.dma_copy(dst=st_sb, src=conv_state.ap(pattern=[[row, parts], [channels * taps, n], [1, row]],
                                               offset=r0 * channels * taps))
    mix_sb = nl.ndarray((parts, nt, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="gdn_cv_mixed")
    nisa.dma_copy(dst=mix_sb, src=mixed.ap(pattern=[[per_part, parts], [channels, nt], [1, per_part]],
                                           offset=r0 * tokens * channels))

    # The extended input x [128, n, J, K + T]: the K state taps, then the T new inputs.
    # The copies have the same dtype on both sides, so the Vector engine copies the bits.
    x_size = n * per_part * ext
    x_sb = nl.ndarray((parts, n, per_part * ext), dtype=conv_state.dtype, buffer=nl.sbuf, name="gdn_cv_x")
    nisa.tensor_copy(dst=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [ext, per_part], [1, taps]], offset=0),
                     src=st_sb.ap(pattern=[[n * row, parts], [row, n], [taps, per_part], [1, taps]], offset=0),
                     engine=nisa.engine.vector)
    nisa.tensor_copy(dst=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [1, tokens], [ext, per_part]],
                                 offset=taps),
                     src=mix_sb.ap(pattern=[[nt * per_part, parts], [tokens * per_part, n], [per_part, tokens],
                                            [1, per_part]], offset=0),
                     engine=nisa.engine.vector)

    # The windows [128, n * T, J * K]: the window of token t is x[..., t + 1 : t + 1 + K]. One bit copy per token.
    win_size = nt * row
    win_sb = nl.ndarray((parts, nt, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="gdn_cv_win")
    for t in range(tokens):
        nisa.tensor_copy(dst=win_sb.ap(pattern=[[win_size, parts], [tokens * row, n], [taps, per_part], [1, taps]],
                                       offset=t * row),
                         src=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [ext, per_part], [1, taps]],
                                     offset=t + 1),
                         engine=nisa.engine.vector)

    # out = silu(sum_k win[k] * w[k]). The engine computes in fp32. The sum goes k = 0, 1, ..., K-1 from the left.
    prod = nl.ndarray((parts, nt, row), dtype=nl.float32, buffer=nl.sbuf, name="gdn_cv_prod")
    nisa.tensor_tensor(dst=prod, data1=win_sb, data2=w_sb.expand_dim(1).broadcast(1, nt), op=nl.multiply)
    acc = nl.ndarray((parts, nt, per_part), dtype=nl.float32, buffer=nl.sbuf, name="gdn_cv_acc")

    def tap(k):
        """The fp32 products of tap ``k`` as a ``[128, n * T, J]`` view."""
        return prod.ap(pattern=[[win_size, parts], [row, nt], [taps, per_part]], offset=k)

    nisa.tensor_tensor(dst=acc, data1=tap(0), data2=tap(1), op=nl.add)
    for k in range(2, taps):
        nisa.tensor_tensor(dst=acc, data1=acc, data2=tap(k), op=nl.add)
    out_sb = nl.ndarray((parts, nt, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="gdn_cv_out_sb")
    nisa.activation(dst=out_sb, op=nl.silu, data=acc)

    # Stores: one DMA for each output, all requests and tokens of this program.
    nisa.dma_copy(dst=out.ap(pattern=[[per_part, parts], [channels, nt], [1, per_part]],
                             offset=r0 * tokens * channels),
                  src=out_sb)
    nisa.dma_copy(dst=wins.ap(pattern=[[row, parts], [channels * taps, nt], [1, row]],
                              offset=r0 * tokens * channels * taps),
                  src=win_sb)
    return out, wins
