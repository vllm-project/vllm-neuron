# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The MTP-verify PLE conv (+ silu) and the conv windows as one NKI kernel.

``layers._ple_verify`` builds the conv input ``x = cat(conv_state, norm_conv(gated)^T)`` as ``[B, C, S + T]`` (C = 10240,
S + T = 12 for MTP k = 2). Each channel then has only 24 bytes. With the default compiler flags, neuronx-cc reads the
conv taps of the state part from HBM as ``[128 channels, 3 tokens]`` tiles (6-byte DMA elements). The kernels
ple_conv_prefill + ple_windows_verify use the same channel tiles (``c = i * 128 + p``): many DMAs of 6 to 24 bytes per
partition.

This kernel uses the layout of :mod:`gdn_conv_verify`: channel ``c = p * J + j`` (``p`` is the partition,
``J = C / 128``). Then the state of one request is one contiguous ``[128, J * S]`` access, the input of one token is
``[128, J]`` and a window of one token is ``[128, J * S]``. Each program does 5 DMAs (weight, state, inputs, out, wins).
The inputs come in token-major (``[B, T, C]``, as the model computes them), so the transpose of the torch path goes away.

Semantics (the torch path of ``_ple_verify`` with the slice form of ``_ple_conv1d``)::

    S = (K - 1) * dilation;  x = cat(conv_state, mixed.transpose(1, 2))     # [B, C, S + T]
    acc = w[:, 0] * x[..., 0:T]  (fp32);  acc = acc + w[:, j] * x[..., j * dilation: j * dilation + T]   # j = 1..K-1
    out = silu(acc.to(mixed.dtype)).transpose(1, 2)                         # [B, T, C]
    wins[:, t] = x[..., t + 1 : t + 1 + S]                                   # [B, T, C, S]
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


def ple_conv_verify(mixed: nl.NkiTensor, conv_state: nl.NkiTensor, weight: nl.NkiTensor, dilation: int = 3):
    """Dilated causal depthwise conv + silu for T tokens, and the conv window that ends at each token.

    Args:
        mixed: ``[B, T, C]`` the conv inputs of the T verify tokens (``norm_conv(gated)``, bf16).
        conv_state: ``[B, C, S]`` the PLE conv state before token 0 (``S = (K - 1) * dilation``), dtype of ``mixed``.
        weight: ``[C, K]`` the depthwise weight (``conv1d.weight.squeeze(1)``; bf16 or fp32). The products are fp32.
        dilation: the conv dilation.

    Returns:
        ``(out, wins)``: ``out`` ``[B, T, C]`` = silu of the conv (dtype of ``mixed``); ``wins`` ``[B, T, C, S]``,
        the conv state after each token (bit copies).

    Example:
        >>> out, wins = ple_conv_verify(mixed, conv_state, weight, dilation=3)  # doctest: +SKIP
    """
    kernel_assert(len(mixed.shape) == 3, "mixed must be [B, T, C].")
    batch, tokens, channels = mixed.shape
    kernel_assert(len(conv_state.shape) == 3, "conv_state must be [B, C, S].")
    sb, sc, state_len = conv_state.shape
    kernel_assert(sb == batch and sc == channels, "conv_state must be [B, C, S] with the B and C of mixed.")
    kernel_assert(len(weight.shape) == 2 and weight.shape[0] == channels, "weight must be [C, K].")
    taps = weight.shape[1]
    kernel_assert(taps >= 2 and dilation >= 1, "K must be 2 or more and dilation 1 or more.")
    kernel_assert(state_len == (taps - 1) * dilation, "S must be (K - 1) * dilation.")
    kernel_assert(mixed.dtype == conv_state.dtype, "mixed and conv_state must have the same dtype.")
    kernel_assert(channels % nl.tile_size.pmax == 0, "C must be a multiple of 128.")

    parts = nl.tile_size.pmax
    per_part = channels // parts  # J
    row = per_part * state_len  # J * S: one state (or one window) on one partition
    ext = state_len + tokens  # S + T

    out = nl.ndarray((batch, tokens, channels), dtype=mixed.dtype, buffer=nl.shared_hbm, name="ple_cv_out")
    wins = nl.ndarray((batch, tokens, channels, state_len), dtype=conv_state.dtype, buffer=nl.shared_hbm,
                      name="ple_cv_wins")

    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    per = div_ceil(batch, programs)
    r0 = min(batch, program * per)
    r1 = min(batch, r0 + per)
    if r0 >= r1:
        return out, wins  # no request for this program (for example B = 1 with LNC = 2)
    n = r1 - r0
    nt = n * tokens
    sbuf_use = (per_part * taps * 8 + n * row * 2 + nt * per_part * 2 + n * per_part * ext * 2 + nt * row * 2
                + nt * per_part * 4 * 2 + nt * per_part * 2 * 2)
    kernel_assert(sbuf_use <= nl.tile_size.sbuf_fmax_bytes, "Too many requests for one program. Reduce B.")

    # Loads: one DMA for each tensor.
    w_sb = nl.ndarray((parts, per_part * taps), dtype=weight.dtype, buffer=nl.sbuf, name="ple_cv_w")
    nisa.dma_copy(dst=w_sb, src=weight.ap(pattern=[[per_part * taps, parts], [1, per_part * taps]], offset=0))
    w32 = nl.ndarray((parts, per_part * taps), dtype=nl.float32, buffer=nl.sbuf, name="ple_cv_w32")
    nisa.tensor_copy(dst=w32, src=w_sb, engine=nisa.engine.vector)  # exact (bf16 -> fp32 or a copy)
    st_sb = nl.ndarray((parts, n, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="ple_cv_state")
    nisa.dma_copy(dst=st_sb, src=conv_state.ap(pattern=[[row, parts], [channels * state_len, n], [1, row]],
                                               offset=r0 * channels * state_len))
    mix_sb = nl.ndarray((parts, nt, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="ple_cv_mixed")
    nisa.dma_copy(dst=mix_sb, src=mixed.ap(pattern=[[per_part, parts], [channels, nt], [1, per_part]],
                                           offset=r0 * tokens * channels))

    # x [128, n, J, S + T]: the S state columns, then the T new inputs (bit copies on the Vector engine).
    x_size = n * per_part * ext
    x_sb = nl.ndarray((parts, n, per_part * ext), dtype=conv_state.dtype, buffer=nl.sbuf, name="ple_cv_x")
    nisa.tensor_copy(dst=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [ext, per_part], [1, state_len]],
                                 offset=0),
                     src=st_sb.ap(pattern=[[n * row, parts], [row, n], [state_len, per_part], [1, state_len]], offset=0),
                     engine=nisa.engine.vector)
    nisa.tensor_copy(dst=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [1, tokens], [ext, per_part]],
                                 offset=state_len),
                     src=mix_sb.ap(pattern=[[nt * per_part, parts], [tokens * per_part, n], [per_part, tokens],
                                            [1, per_part]], offset=0),
                     engine=nisa.engine.vector)

    # Windows [128, n * T, J * S]: the window of token t is x[..., t + 1 : t + 1 + S].
    win_size = nt * row
    win_sb = nl.ndarray((parts, nt, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="ple_cv_win")
    for t in range(tokens):
        nisa.tensor_copy(dst=win_sb.ap(pattern=[[win_size, parts], [tokens * row, n], [state_len, per_part],
                                                [1, state_len]], offset=t * row),
                         src=x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [ext, per_part], [1, state_len]],
                                     offset=t + 1),
                         engine=nisa.engine.vector)

    # Conv, in the [128, n, T, J] order of out. Tap j of token t is x[..., t + j * dilation].
    def tap(j):
        return x_sb.ap(pattern=[[x_size, parts], [per_part * ext, n], [1, tokens], [ext, per_part]], offset=j * dilation)

    def w_tap(j):
        return w32.ap(pattern=[[per_part * taps, parts], [0, n], [0, tokens], [taps, per_part]], offset=j)

    acc = nl.ndarray((parts, n, tokens, per_part), dtype=nl.float32, buffer=nl.sbuf, name="ple_cv_acc")
    prod = nl.ndarray((parts, n, tokens, per_part), dtype=nl.float32, buffer=nl.sbuf, name="ple_cv_prod")
    pre = nl.ndarray((parts, n, tokens, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="ple_cv_pre")
    nisa.tensor_tensor(dst=acc, data1=tap(0), data2=w_tap(0), op=nl.multiply)
    for j in range(1, taps):
        nisa.tensor_tensor(dst=prod, data1=tap(j), data2=w_tap(j), op=nl.multiply)
        # The last add writes the model dtype: the fp32 -> bf16 cast of acc.to(x.dtype) before the silu.
        nisa.tensor_tensor(dst=pre if j == taps - 1 else acc, data1=acc, data2=prod, op=nl.add)
    out_sb = nl.ndarray((parts, n, tokens, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="ple_cv_out_sb")
    nisa.activation(dst=out_sb, op=nl.silu, data=pre)

    # Stores: one DMA for each output.
    nisa.dma_copy(dst=out.ap(pattern=[[per_part, parts], [channels, nt], [1, per_part]], offset=r0 * tokens * channels),
                  src=out_sb.ap(pattern=[[nt * per_part, parts], [per_part, nt], [1, per_part]], offset=0))
    nisa.dma_copy(dst=wins.ap(pattern=[[row, parts], [channels * state_len, nt], [1, row]],
                              offset=r0 * tokens * channels * state_len),
                  src=win_sb)
    return out, wins
