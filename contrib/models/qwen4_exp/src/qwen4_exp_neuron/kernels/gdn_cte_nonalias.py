# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""nkilib ``gdn_cte`` (Schur) that reads an initial state and writes the final state to a NEW buffer (prefix caching).

nkilib ``gdn_cte`` treats ``recurrent_state`` as a MUTABLE IN/OUT: the kernel updates the caller's buffer in place and
returns it as output 1. A prefix-cache prefill step has two passes over the SAME state tensor (the checkpoint pass with
the gates masked past the offset, then the main pass). The model runs both passes as the two batch halves of ONE call
of this kernel (``layers.Qwen4ExpGatedDeltaNet._delta_rule``). It does not change ``initial_state``.

Design (no copy of the nkilib math)::

    state_out = nl.ndarray([B, Hv, Dk, Dv], fp32, shared_hbm)     # a new output, not an alias of an input
    state_out[my lanes] = initial_state[my lanes]                  # one HBM -> HBM DMA in each program
    out, state_out = gdn_cte_schur(..., recurrent_state=state_out) # the nkilib function, in place on the NEW buffer

``gdn_cte_schur`` is the plain (not ``@nki.jit``) function that nkilib ``gdn_cte`` calls for ``algorithm="schur"``. With
a ``recurrent_state`` it loads the state of each lane from that buffer, then stores the final state of the lane back to
the same buffer. So the values are those of nkilib ``gdn_cte`` on a copy of ``initial_state``.

Order of the copy: ``gdn_cte_schur`` gives each LNC program a contiguous range of lanes (a lane is one (batch, value
head) pair, flat index ``b * Hv + h``). Each program copies ONLY its own lanes, with the same split formula, before the
call. The copy and the later load of a lane are then in the same program, on the same HBM tensor, so the compiler
orders them by the normal data dependency (write, then read of the same addresses). No program reads a lane that the
other program writes, so no ``core_barrier`` is necessary. If nkilib changes its lane split, update
:func:`_program_lanes`.

The state output is fresh, so the kernel has no input-output alias: libtorch_neuronx_lite ``wrap_nki`` must derive
``operand_output_aliases == {}`` (nki aliases an output only when it is the same value as an argument).
"""

from __future__ import annotations

from typing import Optional

import nki.isa as nisa
import nki.language as nl
from nkilib.experimental.gdn.gdn_cte_schur import DEFAULT_GROUP_SIZE, gdn_cte_schur
from nkilib.experimental.gdn.gdn_cte_utils import ALGORITHM_SCHUR, DEFAULT_ALGORITHM


def kernel_assert(condition: bool, error_text: str) -> None:
    """Raise an NKI kernel validation error (NCC_INKI016) if ``condition`` is false."""
    if not condition:
        raise AssertionError(f"[NCC_INKI016] Kernel validation exception: {error_text}")


def _program_lanes(n_lanes: int) -> tuple[int, int]:
    """Return ``(first, count)``: the lanes of this LNC program, as ``gdn_cte_schur`` splits them.

    This is a copy of the split in ``nkilib/experimental/gdn/gdn_cte_schur.py`` (``n_shards`` .. ``lane_start``).
    """
    n_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)
    count, extra = divmod(n_lanes, n_shards)
    if shard_id < extra:
        count += 1
    first = shard_id * (n_lanes // n_shards) + min(shard_id, extra)
    return first, count


def _copy_state_lanes(state_out: nl.NkiTensor, initial_state: nl.NkiTensor) -> None:
    """Copy the lanes of this program from ``initial_state`` to ``state_out`` (one HBM -> HBM DMA)."""
    batch, n_v_heads, key_head_dim, value_head_dim = initial_state.shape
    n_lanes = batch * n_v_heads
    first, count = _program_lanes(n_lanes)
    if count == 0:
        return  # no lane for this program
    src = initial_state.reshape((n_lanes, key_head_dim, value_head_dim))
    dst = state_out.reshape((n_lanes, key_head_dim, value_head_dim))
    nisa.dma_copy(dst=dst[first:first + count, :, :], src=src[first:first + count, :, :])


def gdn_cte_nonalias(
    query: nl.NkiTensor,
    key: nl.NkiTensor,
    value: nl.NkiTensor,
    g_log: nl.NkiTensor,
    beta: nl.NkiTensor,
    scale: float = 1.0,
    algorithm: str = DEFAULT_ALGORITHM,
    mask_pack: Optional[nl.NkiTensor] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    initial_state: Optional[nl.NkiTensor] = None,
):
    """Chunked gated delta-rule prefill (nkilib ``gdn_cte``, Schur) with a read-only initial state.

    The arguments are those of nkilib ``gdn_cte``, but ``recurrent_state`` is ``initial_state``. The kernel only reads
    ``initial_state``. The final state is a new fp32 HBM tensor.

    Args:
        query: ``[B, Hk, S, Dk]`` TOKEN-major, L2-normalized. Its dtype is the compute dtype (bf16 in the model).
        key: ``[B, Hk, S, Dk]`` TOKEN-major, L2-normalized, the dtype of ``query``.
        value: ``[B, Hv, S, Dv]`` the dtype of ``query``.
        g_log: ``[B, Hv, S]`` fp32 log decay (0 or negative).
        beta: ``[B, Hv, S]`` fp32 update strength.
        scale: the query scale, usually ``Dk ** -0.5``.
        algorithm: must be ``"schur"`` (only that algorithm can start from a state).
        mask_pack: ``[N_MASKS, 128, 128]`` fp32 from nkilib ``build_mask_pack()``. Necessary.
        group_size: chunks for each grouped inverse (as in nkilib ``gdn_cte``).
        initial_state: ``[B, Hv, Dk, Dv]`` fp32, READ ONLY. Necessary. The kernel does not write to it.

    Returns:
        ``(out, final_state)``: ``out`` is ``[B, Hv, S, Dv]`` in the compute dtype (HEAD-major). ``final_state`` is
        ``[B, Hv, Dk, Dv]`` fp32 in a new buffer (no alias of any input).

    Notes:
        A masked call (``beta = 0`` and ``g_log = 0`` past an offset) gives the state after ``offset`` tokens: such a
        token does not change the state (decay 1, update 0). ``S`` must be a multiple of 128.

    Example:
        >>> out, st = gdn_cte_nonalias(q, k, v, g, b, scale=s, mask_pack=m, initial_state=st0)  # doctest: +SKIP
    """
    kernel_assert(algorithm == ALGORITHM_SCHUR, f"algorithm must be {ALGORITHM_SCHUR!r} (got {algorithm!r}).")
    kernel_assert(mask_pack is not None, "mask_pack is necessary. Build it with nkilib build_mask_pack().")
    kernel_assert(initial_state is not None, "initial_state is necessary. For a zero state, use nkilib gdn_cte.")
    batch, _, _, key_head_dim = query.shape
    n_v_heads = value.shape[1]
    value_head_dim = value.shape[-1]
    kernel_assert(
        tuple(initial_state.shape) == (batch, n_v_heads, key_head_dim, value_head_dim),
        f"initial_state must be [B, Hv, Dk, Dv] = {(batch, n_v_heads, key_head_dim, value_head_dim)}, "
        f"got {tuple(initial_state.shape)}.",
    )
    kernel_assert(initial_state.dtype == nl.float32, "initial_state must be fp32.")

    state_out = nl.ndarray(initial_state.shape, dtype=nl.float32, buffer=nl.shared_hbm, name="gdn_cte_na_state")
    # 1. The initial state of the lanes of this program goes to the new buffer.
    _copy_state_lanes(state_out, initial_state)
    # 2. nkilib updates the new buffer in place. It reads each lane after step 1 wrote it (same program, same tensor).
    return gdn_cte_schur(
        query,
        key,
        value,
        g_log,
        beta,
        mask_pack,
        scale=scale,
        group_size=group_size,
        recurrent_state=state_out,
    )
