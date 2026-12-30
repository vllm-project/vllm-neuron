# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""One-token decode causal depthwise conv of the GDN layers as one NKI kernel (a layout boundary).

``Qwen4ExpGatedDeltaNet._conv`` does the one-token decode conv in plain torch. Then neuronx-cc takes the layout of the
new window from its consumers. At B >= 2 it splits the window across the two LNC programs on the taps axis (8-byte
interleaved stores). That split gives extra weight transposes and wrong values in a later state-write kernel. A kernel
call is a boundary for that layout analysis. In this kernel, ONE program writes all of the outputs of a request.

Semantics::

    win = cat(conv_state[..., 1:], mixed[..., None])        # [B, C, K]
    out = silu(sum_k(win.float() * weight.float())).to(mixed.dtype)   # [B, C], k = 0, 1, ..., K-1 left to right in fp32
    new = where(keep > 0, win, conv_state)                  # [B, C, K], an exact select

Layout: channel ``c = p * J + j`` (``p`` is the partition, ``J = C / 128``). Then the state of one request is one
contiguous ``[128, J * K]`` access, its input is ``[128, J]``, and the weight is ``[128, J * K]``. Program ``p`` takes the
requests ``[p * ceil(B / P), (p + 1) * ceil(B / P))``. Each program does 6 DMAs: keep, weight, state, input, out and new
(each DMA covers all of the requests of the program).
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


def gdn_conv_decode(mixed: nl.NkiTensor, conv_state: nl.NkiTensor, weight: nl.NkiTensor, keep: nl.NkiTensor):
    """One-token causal depthwise conv + silu, and the new conv window.

    Args:
        mixed: ``[B, C]`` the new input of each request (bf16, the model dtype).
        conv_state: ``[B, C, K]`` the last K inputs of each request, in the dtype of ``mixed``.
        weight: ``[C, K]`` the depthwise conv weight (fp32 or bf16; the products are fp32).
        keep: ``[B, 1]`` int32. A row with ``keep > 0`` takes the new window. A row with ``keep <= 0`` (a padding row)
            keeps ``conv_state`` bit for bit, also when its inputs hold NaN or Inf.

    Returns:
        ``(out, new_state)``: ``out`` is ``[B, C]`` in the dtype of ``mixed``. ``new_state`` is ``[B, C, K]`` in the dtype of
        ``conv_state``.

    Notes:
        ``C`` must be a multiple of 128. The sum is ``((p0 + p1) + p2) + p3`` in fp32 (for K = 4), as ``.sum(-1)`` on CPU.
        The select is a predicated copy, not ``keep * win + (1 - keep) * state``, so NaN in a padding row cannot leak.

    Example:
        >>> out, new_state = gdn_conv_decode(mixed, conv_state, weight, keep)  # doctest: +SKIP
    """
    batch, channels = mixed.shape
    kernel_assert(len(conv_state.shape) == 3, "conv_state must be [B, C, K].")
    sb, sc, taps = conv_state.shape
    kernel_assert(sb == batch and sc == channels, "conv_state must be [B, C, K] with the B and C of mixed.")
    kernel_assert(tuple(weight.shape) == (channels, taps), "weight must be [C, K].")
    kernel_assert(tuple(keep.shape) == (batch, 1), "keep must be [B, 1] int32.")
    kernel_assert(keep.dtype == nl.int32, "keep must be int32. Convert a bool mask with .to(torch.int32).")
    kernel_assert(mixed.dtype == conv_state.dtype, "mixed and conv_state must have the same dtype.")
    kernel_assert(taps >= 2, "K must be 2 or more.")
    kernel_assert(channels % nl.tile_size.pmax == 0, "C must be a multiple of 128.")

    parts = nl.tile_size.pmax
    per_part = channels // parts  # J: channels on one partition
    row = per_part * taps  # J * K: state elements of one request on one partition

    out = nl.ndarray((batch, channels), dtype=mixed.dtype, buffer=nl.shared_hbm, name="gdn_conv_out")
    new_state = nl.ndarray((batch, channels, taps), dtype=conv_state.dtype, buffer=nl.shared_hbm, name="gdn_conv_new")

    programs = nl.num_programs(0) if nl.program_ndim() != 0 else 1
    program = nl.program_id(0) if nl.program_ndim() != 0 else 0
    per = div_ceil(batch, programs)
    r0 = min(batch, program * per)
    r1 = min(batch, r0 + per)
    if r0 >= r1:
        return out, new_state  # no request for this program (for example B = 1 with LNC = 2)
    n = r1 - r0
    kernel_assert(n * row * 4 * 4 <= nl.tile_size.sbuf_fmax_bytes, "Too many requests for one program. Reduce B.")

    # Loads: one DMA for each tensor. The keep value of each request goes to all partitions (partition stride 0).
    keep_sb = nl.ndarray((parts, n), dtype=nl.int32, buffer=nl.sbuf, name="gdn_conv_keep")
    nisa.dma_copy(dst=keep_sb, src=keep.ap(pattern=[[0, parts], [1, n]], offset=r0))
    w_sb = nl.ndarray((parts, row), dtype=weight.dtype, buffer=nl.sbuf, name="gdn_conv_w")
    nisa.dma_copy(dst=w_sb, src=weight.ap(pattern=[[row, parts], [1, row]], offset=0))
    st_sb = nl.ndarray((parts, n, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="gdn_conv_state")
    nisa.dma_copy(dst=st_sb, src=conv_state.ap(pattern=[[row, parts], [channels * taps, n], [1, row]],
                                               offset=r0 * channels * taps))
    mix_sb = nl.ndarray((parts, n, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="gdn_conv_mixed")
    nisa.dma_copy(dst=mix_sb, src=mixed.ap(pattern=[[per_part, parts], [channels, n], [1, per_part]],
                                           offset=r0 * channels))

    # The new window: shift the state one tap to the left and put the new input in the last tap.
    # The copies have the same dtype on both sides, so the Vector engine copies the bits.
    tile_size = n * row
    win_sb = nl.ndarray((parts, n, row), dtype=conv_state.dtype, buffer=nl.sbuf, name="gdn_conv_win")
    nisa.tensor_copy(dst=win_sb.ap(pattern=[[tile_size, parts], [row, n], [taps, per_part], [1, taps - 1]], offset=0),
                     src=st_sb.ap(pattern=[[tile_size, parts], [row, n], [taps, per_part], [1, taps - 1]], offset=1),
                     engine=nisa.engine.vector)
    nisa.tensor_copy(dst=win_sb.ap(pattern=[[tile_size, parts], [row, n], [taps, per_part]], offset=taps - 1),
                     src=mix_sb, engine=nisa.engine.vector)

    # out = silu(sum_k win[k] * w[k]). The engine computes in fp32. The sum goes k = 0, 1, ..., K-1 from the left.
    prod = nl.ndarray((parts, n, row), dtype=nl.float32, buffer=nl.sbuf, name="gdn_conv_prod")
    nisa.tensor_tensor(dst=prod, data1=win_sb, data2=w_sb.expand_dim(1).broadcast(1, n), op=nl.multiply)
    acc = nl.ndarray((parts, n, per_part), dtype=nl.float32, buffer=nl.sbuf, name="gdn_conv_acc")

    def tap(k):
        """The fp32 products of tap ``k`` as a ``[128, n, J]`` view."""
        return prod.ap(pattern=[[tile_size, parts], [row, n], [taps, per_part]], offset=k)

    nisa.tensor_tensor(dst=acc, data1=tap(0), data2=tap(1), op=nl.add)
    for k in range(2, taps):
        nisa.tensor_tensor(dst=acc, data1=acc, data2=tap(k), op=nl.add)
    out_sb = nl.ndarray((parts, n, per_part), dtype=mixed.dtype, buffer=nl.sbuf, name="gdn_conv_out_sb")
    nisa.activation(dst=out_sb, op=nl.silu, data=acc)

    # new = where(keep > 0, win, state): a predicated copy of win over the state tile. A padding row stays as loaded.
    pred = nl.ndarray((parts, n), dtype=nl.uint32, buffer=nl.sbuf, name="gdn_conv_pred")
    nisa.tensor_scalar(dst=pred, data=keep_sb, op0=nl.greater, operand0=0)
    nisa.tensor_copy_predicated(dst=st_sb, src=win_sb, predicate=pred.expand_dim(2).broadcast(2, row))

    # Stores: one DMA for each output, all requests of this program.
    nisa.dma_copy(dst=out.ap(pattern=[[per_part, parts], [channels, n], [1, per_part]], offset=r0 * channels),
                  src=out_sb)
    nisa.dma_copy(dst=new_state.ap(pattern=[[row, parts], [channels * taps, n], [1, row]], offset=r0 * channels * taps),
                  src=st_sb)
    return out, new_state
