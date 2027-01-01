# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared-KV attention with a sink logit for each head (the DeepSeek-V4 core).

The attention has one K=V head that all query heads read, a sink logit for
each head, and a boolean visibility mask. On a Neuron device it calls the NKI
kernel in ``kernels/dsv4_sink_attention.py`` of this folder. The kernel
accepts head dimension 512, which is larger than the 128 limit of the shared
``flash_attention`` kernel. The torch path serves the CPU mode and the shapes
that the kernel does not accept.
"""

import torch
import torch.nn.functional as F

from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.dsv4_sink_attention import D_MAX, K_MAX, MASK_BIAS, P_MAX
from .kernels.dsv4_sink_attention import dsv4_sink_attention as _sink_kernel


def _padded_keys(n_keys: int) -> int:
    return -(-n_keys // P_MAX) * P_MAX


def kernel_refusal(q: torch.Tensor, keys: torch.Tensor) -> str:
    """Return the reason that the kernel cannot serve the inputs, or ``""``.

    Example:
        >>> q = torch.zeros(4, 1, 512, dtype=torch.bfloat16)
        >>> kernel_refusal(q, torch.zeros(4, 512, dtype=torch.bfloat16))
        ''
    """
    if q.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        return f"dtype q={q.dtype} keys={keys.dtype} is not bfloat16"
    head_dim = q.shape[-1]
    if head_dim % P_MAX != 0 or head_dim > D_MAX:
        return f"head_dim {head_dim} is not a multiple of {P_MAX} up to {D_MAX}"
    n_keys = _padded_keys(keys.shape[-2])
    if n_keys > K_MAX:
        return f"padded key count {n_keys} is larger than {K_MAX}"
    return ""


def sink_attention(
    q: torch.Tensor,
    keys: torch.Tensor,
    allowed: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attend with one shared K=V head and a sink logit for each head.

    Args:
        q: Queries ``[N, H, D]``.
        keys: Keys and values. Prefill uses ``[K, D]``, which all ``N``
            queries share. Decode uses ``[N, K, D]``, one key set for each
            sequence.
        allowed: Visible keys ``[N, K]`` (bool) of each query.
        sink: Sink logit ``[H]`` of each head.
        scale: Score scale.

    Returns:
        Output ``[N, H, D]`` in the dtype of ``keys``.

    Example:
        >>> q = torch.randn(4, 1, 512, dtype=torch.bfloat16)
        >>> keys = torch.randn(4, 512, dtype=torch.bfloat16)
        >>> allowed = torch.ones(4, 4, dtype=torch.bool)
        >>> sink = torch.zeros(1)
        >>> sink_attention(q, keys, allowed, sink, 512**-0.5).shape
        torch.Size([4, 1, 512])
    """
    if can_run_kernel(q) and kernel_refusal(q, keys) == "":
        return _kernel_impl(q, keys, allowed, sink, scale)
    return torch_sink_attention(q, keys, allowed, sink, scale)


def _kernel_impl(q, keys, allowed, sink, scale) -> torch.Tensor:
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    n, h, d = q.shape
    n_keys = keys.shape[-2]
    pad = _padded_keys(n_keys) - n_keys
    zero = torch.zeros((), dtype=torch.bfloat16, device=q.device)
    mask = torch.full((), MASK_BIAS, dtype=torch.bfloat16, device=q.device)
    bias = torch.where(allowed, zero, mask)
    if pad:
        bias = F.pad(bias, (0, pad), value=MASK_BIAS)
        keys = F.pad(keys, (0, 0, 0, pad))
    k_pad = n_keys + pad
    if keys.dim() == 2:
        # Prefill: one group. Row t * H + h is head h of token t.
        q_k = q.reshape(1, n * h, d)
        keys_k = keys.unsqueeze(0)
        bias_k = bias.unsqueeze(1).expand(n, h, k_pad).reshape(1, n * h, k_pad)
        sink_k = sink.float().view(1, h).expand(n, h).reshape(n * h, 1)
    else:
        # Decode: one group for each sequence. The rows are the heads.
        q_k = q
        keys_k = keys
        bias_k = bias.unsqueeze(1).expand(n, h, k_pad)
        sink_k = sink.float().view(h, 1)
    # wrap_nki(...)[N] selects the LNC grid. The grid must match the configured
    # LNC. The kernel splits its row tiles across 1 or 2 programs.
    outs = wrap_nki(_sink_kernel)[get_logical_nc_config()](
        q=q_k.contiguous(),
        keys=keys_k.contiguous(),
        bias=bias_k.contiguous(),
        sink=sink_k.contiguous(),
        scale=float(scale),
    )
    out = outs[0] if isinstance(outs, (list, tuple)) else outs
    return out.reshape(n, h, d).to(keys.dtype)


def torch_sink_attention(q, keys, allowed, sink, scale) -> torch.Tensor:
    """Compute the same attention in torch, with a -inf mask.

    Example:
        >>> q = torch.randn(2, 1, 8)
        >>> out = torch_sink_attention(q, torch.randn(2, 8),
        ...                            torch.ones(2, 2, dtype=torch.bool),
        ...                            torch.zeros(1), 8**-0.5)
        >>> out.shape
        torch.Size([2, 1, 8])
    """
    scores = torch.matmul(q, keys.transpose(-1, -2)).float() * scale
    scores = scores.masked_fill(~allowed.unsqueeze(-2), float("-inf"))
    sink_col = sink.float().view(-1, 1).expand(*scores.shape[:-1], 1)
    logits = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1].to(keys.dtype)
    return torch.matmul(probs, keys)
