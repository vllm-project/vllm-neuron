# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch entry point for the exact KDA recurrence kernel in ``kernels/kda_recurrent.py``.

The model calls :func:`kda_recurrent` for prefill (the heads of one request,
``T`` tokens) and for decode (``B`` requests x heads, one token each). The
kernel runs on Neuron. A torch loop with the same arithmetic runs when NKI
kernels cannot run (CPU mode without the NKI simulator).
"""

import torch
from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

__all__ = ["kda_recurrent", "kda_recurrent_torch"]

_P_MAX = 128


def _can_use_nki_kda_recurrent(q: Tensor, v: Tensor) -> bool:
    """Return True when the NKI KDA recurrence kernel can run for these inputs.

    The kernel keeps one ``[dk, dv]`` state tile on the partitions, so ``dk``
    and ``dv`` must each be at most 128.

    Args:
        q: ``[N, T, dk]`` queries.
        v: ``[N, T, dv]`` values.

    Returns:
        True when the kernel can run.
    """
    if not can_run_kernel(q):
        return False
    return q.shape[-1] <= _P_MAX and v.shape[-1] <= _P_MAX


def kda_recurrent_torch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run the KDA recurrence in torch, one token after the other.

    Args:
        q: ``[N, T, dk]`` normed and scaled queries.
        k: ``[N, T, dk]`` normed keys.
        v: ``[N, T, dv]`` values.
        g: ``[N, T, dk]`` log decay (``S`` decays by ``exp(g)``).
        beta: ``[N, T]`` write strengths.
        state: ``[N, dk, dv]`` initial state.

    Returns:
        ``(out, new_state)``: ``[N, T, dv]`` and ``[N, dk, dv]``, both float32.

    Example:
        >>> import torch
        >>> o, s = kda_recurrent_torch(torch.ones(1, 3, 2), torch.ones(1, 3, 2),
        ...     torch.ones(1, 3, 2), torch.zeros(1, 3, 2), torch.ones(1, 3),
        ...     torch.zeros(1, 2, 2))
        >>> o.shape, s.shape
        (torch.Size([1, 3, 2]), torch.Size([1, 2, 2]))
    """
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    s = state.float()
    outs = []
    for t in range(q.shape[1]):
        s = s * torch.exp(g[:, t]).unsqueeze(-1)
        kv = torch.einsum("nk,nkv->nv", k[:, t], s)
        diff = (v[:, t] - kv) * beta[:, t, None]
        s = s + k[:, t].unsqueeze(-1) * diff.unsqueeze(1)
        outs.append(torch.einsum("nk,nkv->nv", q[:, t], s))
    return torch.stack(outs, dim=1), s


def kda_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run the exact KDA recurrence for ``N`` heads and ``T`` tokens.

    The function selects the NKI kernel when
    :func:`_can_use_nki_kda_recurrent` is True. Otherwise it uses
    :func:`kda_recurrent_torch`. Both paths compute in float32.

    Args:
        q: ``[N, T, dk]`` normed and scaled queries.
        k: ``[N, T, dk]`` normed keys.
        v: ``[N, T, dv]`` values.
        g: ``[N, T, dk]`` log decay. The gate can have any negative value.
        beta: ``[N, T]`` write strengths.
        state: ``[N, dk, dv]`` initial state.

    Returns:
        ``(out, new_state)``: ``[N, T, dv]`` and ``[N, dk, dv]``, both float32.

    Example:
        >>> import torch
        >>> o, s = kda_recurrent(torch.ones(1, 3, 2), torch.ones(1, 3, 2),
        ...     torch.ones(1, 3, 2), torch.zeros(1, 3, 2), torch.ones(1, 3),
        ...     torch.zeros(1, 2, 2))
        >>> o.shape
        torch.Size([1, 3, 2])
    """
    n, t, dk = q.shape
    dv = v.shape[-1]
    if not _can_use_nki_kda_recurrent(q, v):
        return kda_recurrent_torch(q, k, v, g, beta, state)

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .kernels.kda_recurrent import kimi_linear_kda_recurrent

    qf = q.float()
    kf = k.float()
    # The kernel reads q, k and exp(g) with dk on the partitions, and reads
    # k, v and beta as token-major rows on partition 0.
    result = wrap_nki(kimi_linear_kda_recurrent)[get_logical_nc_config()](
        q_t=qf.transpose(1, 2).contiguous(),
        k_t=kf.transpose(1, 2).contiguous(),
        k_r=kf.reshape(n, 1, t * dk).contiguous(),
        g_t=torch.exp(g.float()).transpose(1, 2).contiguous(),
        v_r=v.float().reshape(n, 1, t * dv).contiguous(),
        beta_r=beta.float().reshape(n, 1, t).contiguous(),
        state_in=state.float().contiguous(),
    )
    out, new_state = result[0], result[1]
    return out.reshape(n, t, dv), new_state
