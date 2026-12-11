# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared-KV attention with a per-row sink logit (DeepSeek-V4 attention core).

The kernel computes this operation for each group ``g`` and each row ``r``::

    s[k]   = (q[g, r] . keys[g, k]) * scale + bias[g, r, k]
    p      = softmax([s, sink[r]])[:-1]
    out[g, r] = p @ keys[g]

The keys are also the values (one shared K=V head). ``bias`` is an additive
mask: 0 for a visible key, and ``MASK_BIAS`` for a hidden key. The sink adds
one extra logit to the softmax denominator and has no value row.

The caller maps the two attention phases onto the groups and the rows:

- Prefill: one group. The rows are the ``T * H`` query rows, and all rows
  read the same ``K`` keys.
- Decode: one group for each sequence. The rows are the ``H`` heads.

Head dimension 512 is larger than the 128 limit of the shared flash
attention kernels, so this kernel tiles the head dimension in 128-row chunks
for the score matmul and keeps the full 512 columns in one PSUM bank for the
value matmul.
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

# Partition tile height and contraction chunk of the Tensor Engine.
P_MAX = 128

# Free width of one fp32 PSUM bank.
PSUM_F_MAX = 512

# Largest head dimension. The value matmul keeps all D columns in one PSUM bank.
D_MAX = 512

# Largest key count. At this count the per-partition SBUF use is about 104 KB.
K_MAX = 4096

# Additive bias of a hidden key. exp(MASK_BIAS + s - m) underflows to 0 in fp32
# for every bounded score, so the result is the same as a -inf mask.
MASK_BIAS = -30000.0


@nki.jit
def dsv4_sink_attention(
    q: nl.ndarray,
    keys: nl.ndarray,
    bias: nl.ndarray,
    sink: nl.ndarray,
    scale: float,
) -> nl.ndarray:
    """Compute shared-KV attention with a sink logit for each row.

    Dimensions:
        G: groups (1 for prefill, the batch size for decode).
        R: query rows of each group.
        K: keys of each group. K must be a multiple of 128 and at most 4096.
        D: head dimension. D must be a multiple of 128 and at most 512.

    Args:
        q: Queries ``[G, R, D]`` in bfloat16.
        keys: Keys and values ``[G, K, D]`` in bfloat16.
        bias: Additive mask ``[G, R, K]`` in bfloat16 (0 or ``MASK_BIAS``).
        sink: Sink logit of each row ``[R, 1]`` in float32.
        scale: Score scale, ``D ** -0.5`` for DeepSeek-V4.

    Returns:
        Output ``[G, R, D]`` in the dtype of ``q``.

    Notes:
        The grid can have 1 or 2 programs. The programs split the
        ``(group, row tile)`` pairs. Each program loads the keys of each group
        that it uses.

    Pseudocode:
        for g:
            kn = keys[g]; kT = transpose(kn)
            for row tile rt of this program:
                s = q[rt] @ kT * scale + bias[g, rt]
                m = max(rowmax(s), sink)
                p = exp(s - m); l = sum(p) + exp(sink - m)
                out[g, rt] = (p @ kn) / l
    """
    n_groups, n_rows, head_dim = q.shape
    n_keys = keys.shape[1]
    kernel_assert(keys.shape[0] == n_groups, "keys must have one group per q group")
    kernel_assert(keys.shape[2] == head_dim, "keys and q must have the same D")
    kernel_assert(head_dim % P_MAX == 0, "head_dim must be a multiple of 128")
    kernel_assert(head_dim <= D_MAX, "head_dim must be at most 512")
    kernel_assert(n_keys % P_MAX == 0, "the key count must be a multiple of 128")
    kernel_assert(n_keys <= K_MAX, "the key count must be at most 4096")
    kernel_assert(
        tuple(bias.shape) == (n_groups, n_rows, n_keys), "bias must be [G, R, K]"
    )
    kernel_assert(tuple(sink.shape) == (n_rows, 1), "sink must be [R, 1]")

    _, n_prgs, prg_id = get_verified_program_sharding_info(
        "dsv4_sink_attention", max_sharding=2
    )

    out = nl.ndarray((n_groups, n_rows, head_dim), dtype=q.dtype, buffer=nl.shared_hbm)

    n_d = head_dim // P_MAX
    n_kc = n_keys // P_MAX
    n_rt = div_ceil(n_rows, P_MAX)

    for g in range(n_groups):
        my_tiles = [rt for rt in range(n_rt) if (g * n_rt + rt) % n_prgs == prg_id]
        if len(my_tiles) == 0:
            continue

        # Natural keys [128, n_kc, D]: key chunk c is in partitions 0..127.
        kn = nl.ndarray((P_MAX, n_kc, head_dim), dtype=keys.dtype, buffer=nl.sbuf)
        for c in range(n_kc):
            nisa.dma_copy(
                dst=kn[0:P_MAX, c, 0:head_dim],
                src=keys[g, c * P_MAX : (c + 1) * P_MAX, 0:head_dim],
            )

        # Transposed keys [128, n_d, K]: head-dimension chunk d is in partitions.
        k_t = nl.ndarray((P_MAX, n_d, n_keys), dtype=keys.dtype, buffer=nl.sbuf)
        for c in range(n_kc):
            for d in range(n_d):
                tp_ps = nl.ndarray((P_MAX, P_MAX), dtype=keys.dtype, buffer=nl.psum)
                nisa.nc_transpose(
                    tp_ps[0:P_MAX, 0:P_MAX],
                    kn[0:P_MAX, c, d * P_MAX : (d + 1) * P_MAX],
                )
                nisa.tensor_copy(
                    dst=k_t[0:P_MAX, d, c * P_MAX : (c + 1) * P_MAX],
                    src=tp_ps[0:P_MAX, 0:P_MAX],
                )

        for rt in my_tiles:
            r0 = rt * P_MAX
            rs = min(P_MAX, n_rows - r0)
            _row_tile(q, bias, sink, out, kn, k_t, g, r0, rs, scale)

    return out


def _row_tile(q, bias, sink, out, kn, k_t, g, r0, rs, scale):
    """Compute the output rows ``r0 .. r0 + rs`` of group ``g``."""
    head_dim = q.shape[2]
    n_keys = bias.shape[2]
    n_d = head_dim // P_MAX
    n_kc = n_keys // P_MAX
    n_kt = div_ceil(n_keys, PSUM_F_MAX)

    # Queries [rs, D] and their transpose [128, n_d, rs].
    q_sb = nl.ndarray((P_MAX, head_dim), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb[0:rs, 0:head_dim], src=q[g, r0 : r0 + rs, 0:head_dim])
    q_t = nl.ndarray((P_MAX, n_d, P_MAX), dtype=q.dtype, buffer=nl.sbuf)
    for d in range(n_d):
        tp_ps = nl.ndarray((P_MAX, P_MAX), dtype=q.dtype, buffer=nl.psum)
        nisa.nc_transpose(tp_ps[0:P_MAX, 0:rs], q_sb[0:rs, d * P_MAX : (d + 1) * P_MAX])
        nisa.tensor_copy(dst=q_t[0:P_MAX, d, 0:rs], src=tp_ps[0:P_MAX, 0:rs])

    bias_sb = nl.ndarray((P_MAX, n_keys), dtype=bias.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sb[0:rs, 0:n_keys], src=bias[g, r0 : r0 + rs, 0:n_keys])
    sink_sb = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sink_sb[0:rs, 0:1], src=sink[r0 : r0 + rs, 0:1])

    # Scores s = q . k * scale + bias, in fp32.
    s_sb = nl.ndarray((P_MAX, n_keys), dtype=nl.float32, buffer=nl.sbuf)
    for kt in range(n_kt):
        k0 = kt * PSUM_F_MAX
        ks = min(PSUM_F_MAX, n_keys - k0)
        s_ps = nl.ndarray((P_MAX, PSUM_F_MAX), dtype=nl.float32, buffer=nl.psum)
        for d in range(n_d):
            nisa.nc_matmul(
                dst=s_ps[0:rs, 0:ks],
                stationary=q_t[0:P_MAX, d, 0:rs],
                moving=k_t[0:P_MAX, d, k0 : k0 + ks],
                accumulate=(d > 0),
            )
        nisa.scalar_tensor_tensor(
            dst=s_sb[0:rs, k0 : k0 + ks],
            data=s_ps[0:rs, 0:ks],
            op0=nl.multiply,
            operand0=scale,
            op1=nl.add,
            operand1=bias_sb[0:rs, k0 : k0 + ks],
        )

    # Row max over the keys and the sink. The sink keeps the max finite.
    row_max = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(
        dst=row_max[0:rs, 0:1], op=nl.maximum, data=s_sb[0:rs, 0:n_keys], axis=1
    )
    nisa.tensor_tensor(
        dst=row_max[0:rs, 0:1],
        data1=row_max[0:rs, 0:1],
        data2=sink_sb[0:rs, 0:1],
        op=nl.maximum,
    )
    neg_max = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=neg_max[0:rs, 0:1], data=row_max[0:rs, 0:1], op0=nl.multiply, operand0=-1.0
    )

    # p = exp(s - m) with its row sum, then the sink term exp(sink - m).
    p_sb = nl.ndarray((P_MAX, n_keys), dtype=kn.dtype, buffer=nl.sbuf)
    p_sum = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=p_sb[0:rs, 0:n_keys],
        op=nl.exp,
        data=s_sb[0:rs, 0:n_keys],
        bias=neg_max[0:rs, 0:1],
        scale=1.0,
        reduce_op=nl.add,
        reduce_res=p_sum[0:rs, 0:1],
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    sink_exp = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=sink_exp[0:rs, 0:1],
        op=nl.exp,
        data=sink_sb[0:rs, 0:1],
        bias=neg_max[0:rs, 0:1],
        scale=1.0,
    )
    denom = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=denom[0:rs, 0:1],
        data1=p_sum[0:rs, 0:1],
        data2=sink_exp[0:rs, 0:1],
        op=nl.add,
    )
    inv_denom = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv_denom[0:rs, 0:1], data=denom[0:rs, 0:1])

    # Transpose p to [128, n_kc, rs], so the key chunk is the contraction axis.
    p_t = nl.ndarray((P_MAX, n_kc, P_MAX), dtype=kn.dtype, buffer=nl.sbuf)
    for c in range(n_kc):
        tp_ps = nl.ndarray((P_MAX, P_MAX), dtype=kn.dtype, buffer=nl.psum)
        nisa.nc_transpose(tp_ps[0:P_MAX, 0:rs], p_sb[0:rs, c * P_MAX : (c + 1) * P_MAX])
        nisa.tensor_copy(dst=p_t[0:P_MAX, c, 0:rs], src=tp_ps[0:P_MAX, 0:rs])

    # out = (p @ keys) / denom. All D columns fit in one fp32 PSUM bank.
    o_ps = nl.ndarray((P_MAX, head_dim), dtype=nl.float32, buffer=nl.psum)
    for c in range(n_kc):
        nisa.nc_matmul(
            dst=o_ps[0:rs, 0:head_dim],
            stationary=p_t[0:P_MAX, c, 0:rs],
            moving=kn[0:P_MAX, c, 0:head_dim],
            accumulate=(c > 0),
        )
    o_sb = nl.ndarray((P_MAX, head_dim), dtype=q.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=o_sb[0:rs, 0:head_dim],
        data=o_ps[0:rs, 0:head_dim],
        op0=nl.multiply,
        operand0=inv_denom[0:rs, 0:1],
    )
    nisa.dma_copy(dst=out[g, r0 : r0 + rs, 0:head_dim], src=o_sb[0:rs, 0:head_dim])


def dsv4_sink_attention_torch_ref(
    q: torch.Tensor,
    keys: torch.Tensor,
    bias: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`dsv4_sink_attention`.

    The signature is the same as the kernel signature. The function computes
    in fp32 and casts the result to the dtype of ``q``.

    Args:
        q: Queries ``[G, R, D]``.
        keys: Keys and values ``[G, K, D]``.
        bias: Additive mask ``[G, R, K]``.
        sink: Sink logit of each row ``[R, 1]``.
        scale: Score scale.

    Returns:
        Dict with key ``"out"`` that holds the ``[G, R, D]`` output.

    Example:
        >>> q = torch.randn(1, 4, 128)
        >>> k = torch.randn(1, 128, 128)
        >>> b = torch.zeros(1, 4, 128)
        >>> s = torch.zeros(4, 1)
        >>> dsv4_sink_attention_torch_ref(q, k, b, s, 128**-0.5)["out"].shape
        torch.Size([1, 4, 128])
    """
    kf = keys.float()
    scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * scale + bias.float()
    sink_col = sink.float().view(1, -1, 1).expand(scores.shape[0], -1, 1)
    probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
    return {"out": torch.matmul(probs, kf).to(q.dtype)}
