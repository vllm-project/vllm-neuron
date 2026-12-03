# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch entry point for dense absorbed-latent MLA attention over one request.

This module wraps the nkilib DeepSeek MLA latent attention kernel
(``mla_sparse_attention_cte_kernel`` with ``dense=True`` and BF16 precision).
The kernel attends query row ``i`` to every cache row at or before position
``prior + i``. The caller gives absorbed queries (``q_nope @ W_UK``), RoPE
queries, the latent cache and the RoPE keys of one request in position
order. The result is the attention output in latent space. The caller applies
``W_UV`` and the output projection.

The wrapper pads the inputs to the kernel contract:

- It pads the heads to a multiple of 16 with zero queries.
- It pads ``S`` to a multiple of the LNC degree. It repeats the last query.
- It pads ``S_kv`` to a multiple of 128 with zero rows. The causal mask removes
  each pad row, because the position of a pad row is larger than the
  position of every query.

The wrapper then removes the pad rows and the pad heads from the result.

Before it selects a path, the wrapper sets to zero each cache row after the
last real token of the request. A paged cache row that the request has not
written can hold any bytes, also a value that is not finite, and a weight of
zero times NaN is NaN.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

__all__ = ["mla_dense_attention", "mla_dense_attention_torch"]

_HEAD_ALIGN = 16
_KV_ALIGN = 128
_LATENT_DIM = 512
_P_MAX = 128
# The dense path keeps the whole latent and RoPE cache in SBUF. The nkilib
# kernel limits the bf16 resident cache to this length.
_MAX_DENSE_S_KV = 10240


def _round_up(x: int, align: int) -> int:
    return -(-x // align) * align


def _can_use_nki_mla_attention(q_lift: Tensor, q_pe: Tensor, c_kv: Tensor) -> bool:
    """Return True when the nkilib dense MLA kernel can run for these inputs.

    Args:
        q_lift: ``[S, H, L]`` absorbed queries.
        q_pe: ``[S, H, R]`` RoPE queries.
        c_kv: ``[S_kv, L]`` latent cache.

    Returns:
        True when the kernel can run after the wrapper pads the inputs.
    """
    if not can_run_kernel(q_lift):
        return False
    _, h, latent = q_lift.shape
    return (
        latent == _LATENT_DIM
        and _round_up(h, _HEAD_ALIGN) <= _P_MAX
        and q_pe.shape[-1] <= _P_MAX
        and _round_up(c_kv.shape[0], _KV_ALIGN) <= _MAX_DENSE_S_KV
    )


def _zero_unread_rows(
    c_kv: Tensor, k_pe: Tensor, last: Tensor
) -> tuple[Tensor, Tensor]:
    """Set to zero each cache row after position ``last``.

    The causal mask gives these rows a weight of zero for each real query.
    A select removes a value that is not finite, and a multiply does not.

    Args:
        c_kv: ``[S_kv, L]`` latent cache.
        k_pe: ``[S_kv, R]`` RoPE keys.
        last: ``[1]`` position of the last real token of the request. ``-1``
            sets every row to zero.

    Returns:
        ``(c_kv, k_pe)`` with zero in each row after ``last``.

    Example:
        >>> import torch
        >>> c, k = _zero_unread_rows(torch.full((3, 2), float("nan")),
        ...     torch.ones(3, 1), torch.zeros(1, dtype=torch.long))
        >>> c[1:].abs().sum().item(), k[:, 0].tolist()
        (0.0, [1.0, 0.0, 0.0])
    """
    k_pos = torch.arange(c_kv.shape[0], device=c_kv.device)
    unread = (k_pos > last.reshape(1).to(torch.long))[:, None]
    return c_kv.masked_fill(unread, 0), k_pe.masked_fill(unread, 0)


def mla_dense_attention_torch(
    q_lift: Tensor,
    q_pe: Tensor,
    c_kv: Tensor,
    k_pe: Tensor,
    softmax_scale: float,
    prior: Tensor,
) -> Tensor:
    """Compute dense absorbed-latent MLA attention in torch.

    Args:
        q_lift: ``[S, H, L]`` absorbed queries.
        q_pe: ``[S, H, R]`` RoPE queries.
        c_kv: ``[S_kv, L]`` latent cache.
        k_pe: ``[S_kv, R]`` RoPE keys.
        softmax_scale: Scale of the attention scores.
        prior: ``[1, 1]`` int32 position of query row 0.

    Returns:
        ``[S, H, L]`` latent attention output in the dtype of ``q_lift``.

    Example:
        >>> import torch
        >>> out = mla_dense_attention_torch(torch.ones(2, 1, 4), torch.ones(2, 1, 2),
        ...     torch.ones(2, 4), torch.ones(2, 2), 1.0,
        ...     torch.zeros(1, 1, dtype=torch.int32))
        >>> out.shape
        torch.Size([2, 1, 4])
    """
    s = q_lift.shape[0]
    s_kv = c_kv.shape[0]
    scores = torch.einsum("shl,jl->shj", q_lift.float(), c_kv.float())
    scores = scores + torch.einsum("shr,jr->shj", q_pe.float(), k_pe.float())
    scores = scores * softmax_scale
    q_pos = prior.reshape(1).to(torch.long) + torch.arange(s, device=q_lift.device)
    k_pos = torch.arange(s_kv, device=q_lift.device)
    future = k_pos[None, :] > q_pos[:, None]
    scores = scores.masked_fill(future[:, None, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("shj,jl->shl", weights, c_kv.float())
    return out.to(q_lift.dtype)


def mla_dense_attention(
    q_lift: Tensor,
    q_pe: Tensor,
    c_kv: Tensor,
    k_pe: Tensor,
    softmax_scale: float,
    prior: Tensor,
    last: Tensor,
) -> Tensor:
    """Compute dense absorbed-latent MLA attention for one request.

    The function selects the nkilib kernel when
    :func:`_can_use_nki_mla_attention` is True. Otherwise it uses
    :func:`mla_dense_attention_torch`.

    Args:
        q_lift: ``[S, H, L]`` absorbed queries (``L`` = 512 for the kernel).
        q_pe: ``[S, H, R]`` RoPE queries.
        c_kv: ``[S_kv, L]`` latent cache in position order.
        k_pe: ``[S_kv, R]`` RoPE keys in position order.
        softmax_scale: Scale of the attention scores.
        prior: ``[1, 1]`` int32 position of query row 0.
        last: ``[1]`` position of the last real token of the request. The
            cache rows after it are set to zero first.

    Returns:
        ``[S, H, L]`` latent attention output in the dtype of ``q_lift``.

    Example:
        >>> import torch
        >>> out = mla_dense_attention(torch.ones(2, 1, 512), torch.ones(2, 1, 64),
        ...     torch.ones(2, 512), torch.ones(2, 64), 0.1,
        ...     torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, dtype=torch.long))
        >>> out.shape
        torch.Size([2, 1, 512])
    """
    c_kv, k_pe = _zero_unread_rows(c_kv, k_pe, last)
    if not _can_use_nki_mla_attention(q_lift, q_pe, c_kv):
        return mla_dense_attention_torch(q_lift, q_pe, c_kv, k_pe, softmax_scale, prior)

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.experimental.mla.deepseek.mla_common_cte import MlaPrecision
    from nkilib.experimental.mla.deepseek.mla_sparse_attention_cte import (
        mla_sparse_attention_cte_kernel,
    )

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    lnc = get_logical_nc_config()
    s, h, latent = q_lift.shape
    s_kv = c_kv.shape[0]
    s_pad = _round_up(s, lnc) - s
    h_pad = _round_up(h, _HEAD_ALIGN) - h
    kv_pad = _round_up(s_kv, _KV_ALIGN) - s_kv

    if s_pad:
        q_lift = torch.cat([q_lift, q_lift[-1:].expand(s_pad, -1, -1)], dim=0)
        q_pe = torch.cat([q_pe, q_pe[-1:].expand(s_pad, -1, -1)], dim=0)
    if h_pad:
        q_lift = F.pad(q_lift, (0, 0, 0, h_pad))
        q_pe = F.pad(q_pe, (0, 0, 0, h_pad))
    if kv_pad:
        c_kv = F.pad(c_kv, (0, 0, 0, kv_pad))
        k_pe = F.pad(k_pe, (0, 0, 0, kv_pad))

    result = wrap_nki(mla_sparse_attention_cte_kernel)[lnc](
        q_lift_hbm=q_lift.to(torch.bfloat16).unsqueeze(0).contiguous(),
        q_pe_hbm=q_pe.to(torch.bfloat16).unsqueeze(0).contiguous(),
        c_kv_hbm=c_kv.to(torch.bfloat16).unsqueeze(0).contiguous(),
        k_pe_hbm=k_pe.to(torch.bfloat16).unsqueeze(0).contiguous(),
        softmax_scale=softmax_scale,
        dense=True,
        prior_tokens_hbm=prior.reshape(1, 1).to(torch.int32),
        precision=MlaPrecision.BF16,
    )
    out = result[0] if isinstance(result, (tuple, list)) else result
    # The BF16 layout is natural: column h * L + l.
    out = out.reshape(s + s_pad, h + h_pad, latent)
    return out[:s, :h].to(q_lift.dtype)
