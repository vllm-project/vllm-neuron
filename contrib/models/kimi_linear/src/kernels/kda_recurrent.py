# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Exact sequential KDA (Kimi delta attention) recurrence NKI kernel.

The kernel runs the gated delta rule of a Kimi-Linear KDA layer, one token
after the other, for ``N`` independent heads::

    for each head n, token t:
        S = S * exp(g[t])[:, None]          # per-dk decay, gate has no bound
        kv = k[t] @ S                       # [dv]
        S = S + outer(k[t], (v[t] - kv) * beta[t])
        o[t] = q[t] @ S                     # [dv]

The caller gives ``exp(g)`` and not ``g``, and applies the l2 norm and the
query scale before the call. The kernel keeps the state ``S[dk, dv]`` in
float32 in SBUF for all tokens. It does not use a chunked (WY) form, because
that form needs a lower bound on the gate, and the Kimi-Linear gate has no
lower bound. Thus the result agrees with the token-by-token reference to
float32 rounding.

The same kernel serves prefill (``N`` = heads of one request, ``T`` = prompt
length) and decode (``N`` = requests x heads, ``T`` = 1).
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert

# Partition-dim limit. The compiler requires a Python int for SBUF tile shapes.
P_MAX = 128

# Largest number of tokens in one DMA chunk. The kernel unrolls the tokens of
# one chunk, and a sequential loop runs over the chunks.
MAX_CHUNK = 16


@nki.jit
def kimi_linear_kda_recurrent(
    q_t: nl.ndarray,
    k_t: nl.ndarray,
    k_r: nl.ndarray,
    g_t: nl.ndarray,
    v_r: nl.ndarray,
    beta_r: nl.ndarray,
    state_in: nl.ndarray,
):
    """Run the KDA recurrence for ``N`` heads and ``T`` tokens.

    Dimensions:
        N: independent heads (requests x heads). The SPMD grid shards N.
        T: tokens in each head. Any size.
        dk: key head dimension, at most 128.
        dv: value head dimension, at most 128.

    Args:
        q_t: ``[N, dk, T]`` float32 normed and scaled queries (dk major).
        k_t: ``[N, dk, T]`` float32 normed keys (dk major).
        k_r: ``[N, 1, T * dk]`` float32 normed keys (token major).
        g_t: ``[N, dk, T]`` float32 decay factors ``exp(g)`` (dk major).
        v_r: ``[N, 1, T * dv]`` float32 values (token major).
        beta_r: ``[N, 1, T]`` float32 write strengths.
        state_in: ``[N, dk, dv]`` float32 initial state.

    Returns:
        ``(out, state_out)``. ``out`` is ``[N, 1, T * dv]`` float32 and holds
        the outputs in token-major order. ``state_out`` is ``[N, dk, dv]``
        float32 and holds the state after the last token.

    Pseudocode:
        for n in shard:
            S = load(state_in[n])
            for chunk in sequential(T // C):
                load q, k, g [dk, C]; k, v [1, C * d]; beta [1, C]
                for j in C:
                    S_dec = S * g[:, j]
                    kv = matmul(k[:, j], S_dec)              # [1, dv]
                    d = (v[j] - kv) * beta[j]                # [1, dv]
                    S = S_dec + matmul(k_row[j], d)          # [dk, dv]
                    o[j] = matmul(q[:, j], S)                # [1, dv]
                store o
            store S
    """
    N, dk, T = q_t.shape
    dv = state_in.shape[2]

    kernel_assert(dk <= P_MAX, f"dk must be <= {P_MAX}, got {dk}")
    kernel_assert(dv <= P_MAX, f"dv must be <= {P_MAX}, got {dv}")
    kernel_assert(N >= 1, f"N must be at least 1, got {N}")
    kernel_assert(T >= 1, f"T must be at least 1, got {T}")
    kernel_assert(
        tuple(k_t.shape) == (N, dk, T) and tuple(g_t.shape) == (N, dk, T),
        f"k_t and g_t must be [{N}, {dk}, {T}], got {k_t.shape} and {g_t.shape}",
    )
    kernel_assert(
        tuple(k_r.shape) == (N, 1, T * dk),
        f"k_r must be [{N}, 1, {T * dk}], got {k_r.shape}",
    )
    kernel_assert(
        tuple(v_r.shape) == (N, 1, T * dv),
        f"v_r must be [{N}, 1, {T * dv}], got {v_r.shape}",
    )
    kernel_assert(
        tuple(beta_r.shape) == (N, 1, T),
        f"beta_r must be [{N}, 1, {T}], got {beta_r.shape}",
    )
    kernel_assert(
        tuple(state_in.shape) == (N, dk, dv),
        f"state_in must be [{N}, {dk}, {dv}], got {state_in.shape}",
    )

    out = nl.ndarray((N, 1, T * dv), dtype=nl.float32, buffer=nl.shared_hbm)
    state_out = nl.ndarray((N, dk, dv), dtype=nl.float32, buffer=nl.shared_hbm)

    # Shard the heads over the SPMD grid. The last program takes the remainder.
    # A program with an empty range emits no work.
    if nl.program_ndim() != 0:
        n_progs = nl.num_programs(axes=0)
        prog_id = nl.program_id(axis=0)
    else:
        n_progs = 1
        prog_id = 0
    shard_size = N // n_progs
    n_start = prog_id * shard_size
    n_end = N if prog_id == n_progs - 1 else n_start + shard_size

    # C divides T, so each chunk is full and no chunk needs a bound check.
    chunk = math.gcd(T, MAX_CHUNK)
    num_chunks = T // chunk

    for n in range(n_start, n_end):
        state_sb = nl.ndarray((dk, dv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=state_sb, src=state_in[n, 0:dk, 0:dv])

        for chunk_idx in nl.sequential_range(num_chunks):
            t0 = chunk_idx * chunk

            q_sb = nl.ndarray((dk, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_sb, src=q_t[n, 0:dk, nl.ds(t0, chunk)])
            k_sb = nl.ndarray((dk, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=k_sb, src=k_t[n, 0:dk, nl.ds(t0, chunk)])
            g_sb = nl.ndarray((dk, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_sb, src=g_t[n, 0:dk, nl.ds(t0, chunk)])
            kr_sb = nl.ndarray((1, chunk * dk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kr_sb, src=k_r[n, 0:1, nl.ds(t0 * dk, chunk * dk)])
            v_sb = nl.ndarray((1, chunk * dv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_sb, src=v_r[n, 0:1, nl.ds(t0 * dv, chunk * dv)])
            beta_sb = nl.ndarray((1, chunk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=beta_sb, src=beta_r[n, 0:1, nl.ds(t0, chunk)])

            o_sb = nl.ndarray((1, chunk * dv), dtype=nl.float32, buffer=nl.sbuf)

            # Each token depends on the state of the token before it. The
            # tokens of one chunk are unrolled in order.
            for j in range(chunk):
                # Decay: each dk row of S has its own factor exp(g[t, row]).
                s_dec = nl.ndarray((dk, dv), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=s_dec,
                    data=state_sb,
                    op0=nl.multiply,
                    operand0=g_sb[0:dk, j : j + 1],
                )

                # kv[1, dv] = k[:, j]^T @ S_dec. The contraction runs over dk.
                kv_ps = nl.ndarray((1, dv), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=kv_ps,
                    stationary=k_sb[0:dk, j : j + 1],
                    moving=s_dec,
                    accumulate=False,
                )

                # diff = (v - kv) * beta, on partition 0.
                diff_sb = nl.ndarray((1, dv), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(
                    dst=diff_sb,
                    data=kv_ps,
                    op0=nl.multiply,
                    operand0=-1.0,
                    op1=nl.add,
                    operand1=v_sb[0:1, j * dv : (j + 1) * dv],
                )
                diffb_sb = nl.ndarray((1, dv), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=diffb_sb,
                    data=diff_sb,
                    op0=nl.multiply,
                    operand0=beta_sb[0:1, j : j + 1],
                )

                # outer[dk, dv] = k_row^T @ diffb. The contraction length is 1.
                outer_ps = nl.ndarray((dk, dv), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=outer_ps,
                    stationary=kr_sb[0:1, j * dk : (j + 1) * dk],
                    moving=diffb_sb,
                    accumulate=False,
                )
                nisa.tensor_tensor(dst=state_sb, data1=s_dec, data2=outer_ps, op=nl.add)

                # o[1, dv] = q[:, j]^T @ S, with the updated state.
                o_ps = nl.ndarray((1, dv), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=o_ps,
                    stationary=q_sb[0:dk, j : j + 1],
                    moving=state_sb,
                    accumulate=False,
                )
                nisa.tensor_copy(dst=o_sb[0:1, j * dv : (j + 1) * dv], src=o_ps)

            nisa.dma_copy(dst=out[n, 0:1, nl.ds(t0 * dv, chunk * dv)], src=o_sb)

        nisa.dma_copy(dst=state_out[n, 0:dk, 0:dv], src=state_sb)

    return out, state_out


def kimi_linear_kda_recurrent_torch_ref(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    k_r: torch.Tensor,
    g_t: torch.Tensor,
    v_r: torch.Tensor,
    beta_r: torch.Tensor,
    state_in: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`kimi_linear_kda_recurrent`.

    The signature agrees with the kernel signature, and the result is a dict
    keyed by output name. The reference reads only ``q_t``, ``k_t``, ``g_t``,
    ``v_r``, ``beta_r`` and ``state_in``. ``k_r`` is a second layout of
    ``k_t`` that only the kernel reads.

    Args:
        q_t: ``[N, dk, T]`` normed and scaled queries.
        k_t: ``[N, dk, T]`` normed keys.
        k_r: ``[N, 1, T * dk]`` normed keys in token-major order.
        g_t: ``[N, dk, T]`` decay factors ``exp(g)``.
        v_r: ``[N, 1, T * dv]`` values in token-major order.
        beta_r: ``[N, 1, T]`` write strengths.
        state_in: ``[N, dk, dv]`` initial state.

    Returns:
        Dict with ``"out"`` (``[N, 1, T * dv]``) and ``"state_out"``
        (``[N, dk, dv]``), both float32.

    Example:
        >>> import torch
        >>> N, dk, dv, T = 1, 2, 2, 3
        >>> res = kimi_linear_kda_recurrent_torch_ref(
        ...     torch.ones(N, dk, T), torch.ones(N, dk, T),
        ...     torch.ones(N, 1, T * dk), torch.ones(N, dk, T),
        ...     torch.ones(N, 1, T * dv), torch.ones(N, 1, T),
        ...     torch.zeros(N, dk, dv))
        >>> res["out"].shape, res["state_out"].shape
        (torch.Size([1, 1, 6]), torch.Size([1, 2, 2]))
    """
    N, dk, T = q_t.shape
    dv = state_in.shape[2]
    q = q_t.float().transpose(1, 2)  # [N, T, dk]
    k = k_t.float().transpose(1, 2)
    decay = g_t.float().transpose(1, 2)
    v = v_r.float().reshape(N, T, dv)
    beta = beta_r.float().reshape(N, T)
    state = state_in.float().clone()
    outs = []
    for t in range(T):
        state = state * decay[:, t, :, None]
        kv = torch.einsum("nk,nkv->nv", k[:, t], state)
        diff = (v[:, t] - kv) * beta[:, t, None]
        state = state + k[:, t, :, None] * diff[:, None, :]
        outs.append(torch.einsum("nk,nkv->nv", q[:, t], state))
    out = torch.stack(outs, dim=1).reshape(N, 1, T * dv)
    return {"out": out, "state_out": state}
