# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch implementations of the Mamba-2 operations of PLaMo-2.

The file has three operations: the causal depthwise conv with a carried state,
the prefill SSD scan and the one-token decode step. Each operation computes in
float32 and returns float32. The model rounds the results to the model dtype
at the same points as the HF reference.

The state layouts are the ones of ``Plamo2Mamba.state_shapes``:

- The conv state is ``[B, channels, kernel - 1]``. It holds the last
  ``kernel - 1`` conv inputs, the oldest first.
- The SSM state is ``[B, heads, head_dim, d_state]``.
"""

import torch


def causal_depthwise_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    num_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a causal depthwise conv1d that continues from a carried state.

    The function applies no activation and no bias.

    Args:
        x: ``[batch, channels, seqlen]`` new conv inputs.
        weight: ``[channels, kernel]`` depthwise filter (the HF
            ``conv1d.weight`` without its middle dimension).
        conv_state: ``[batch, channels, kernel - 1]`` last inputs of the
            previous step, the oldest first. Zeros for a new sequence.
        num_valid: ``[batch]`` count of the real tokens at the start of ``x``.
            The new state ends at the last real token. Default: ``seqlen``.

    Returns:
        ``(y, new_conv_state)`` in float32. ``y`` is ``[batch, channels,
        seqlen]``. ``new_conv_state`` has the shape of ``conv_state``.

    Example:
        >>> y, s = causal_depthwise_conv1d(
        ...     torch.ones(1, 2, 3), torch.ones(2, 4), torch.zeros(1, 2, 3)
        ... )
        >>> y[0, 0].tolist(), tuple(s.shape)
        ([1.0, 2.0, 3.0], (1, 2, 3))
    """
    batch, channels, seqlen = x.shape
    width = weight.shape[-1] - 1
    xpad = torch.cat([conv_state.float(), x.float()], dim=-1)  # [b, c, width + T]
    w = weight.float()
    # A sum of shifted inputs: elementwise operations only, no grouped conv.
    y = xpad[..., :seqlen] * w[:, 0:1]
    for k in range(1, width + 1):
        y = y + xpad[..., k : k + seqlen] * w[:, k : k + 1]

    if num_valid is None:
        new_state = xpad[..., seqlen : seqlen + width]
    else:
        # For n real tokens, the new state is xpad[:, :, n : n + width].
        idx = num_valid.to(torch.int64).view(batch, 1, 1) + torch.arange(
            width, device=x.device
        ).view(1, 1, width)
        new_state = torch.gather(xpad, 2, idx.expand(batch, channels, width))
    return y, new_state


def ssd_prefill(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the Mamba-2 SSD scan over a prefill sequence (one B/C group).

    The recurrence for each head ``h`` and each step ``t`` is::

        state = exp(dt[t] * A[h]) * state + dt[t] * x[t] (outer) B[t]
        y[t] = state @ C[t] + D[h] * x[t]

    The scan is one chunk of the full length. It uses the decay of the
    differences of the cumulative ``dt * A`` under a causal mask, so every
    exponent is 0 or less and no term overflows.

    Args:
        x: ``[batch, heads, seqlen, head_dim]`` input.
        dt: ``[batch, heads, seqlen]`` time step after the softplus. A pad
            token has ``dt = 0`` and ``x = 0``, so it keeps the state.
        A: ``[heads]`` negative decay rates.
        B: ``[batch, seqlen, d_state]`` input projection.
        C: ``[batch, seqlen, d_state]`` output projection.
        D: ``[heads]`` skip weights.
        initial_state: ``[batch, heads, head_dim, d_state]`` state.

    Returns:
        ``(y, final_state)`` in float32: ``[batch, heads, seqlen, head_dim]``
        and ``[batch, heads, head_dim, d_state]``.

    Example:
        >>> y, s = ssd_prefill(
        ...     torch.randn(1, 2, 8, 4), torch.rand(1, 2, 8), -torch.rand(2),
        ...     torch.randn(1, 8, 3), torch.randn(1, 8, 3), torch.ones(2),
        ...     torch.zeros(1, 2, 4, 3),
        ... )
        >>> tuple(y.shape), tuple(s.shape)
        ((1, 2, 8, 4), (1, 2, 4, 3))
    """
    x = x.float()
    dt = dt.float()
    B = B.float()
    C = C.float()
    state0 = initial_state.float()
    seqlen = x.shape[2]
    # cs[b, h, t] = sum_{u <= t} dt[b, h, u] * A[h]
    cs = torch.cumsum(dt * A.float().view(1, -1, 1), dim=-1)
    # decay[b, h, t, u] = exp(cs[t] - cs[u]) for u <= t, else 0.
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    causal = torch.ones(seqlen, seqlen, dtype=torch.bool, device=x.device).tril()
    decay = torch.exp(torch.where(causal, diff, torch.full_like(diff, -float("inf"))))
    cb = torch.einsum("btn,bun->btu", C, B).unsqueeze(1)
    dtx = dt.unsqueeze(-1) * x
    y = torch.einsum("bhtu,bhup->bhtp", cb * decay, dtx)
    # The contribution of the initial state.
    y = y + torch.exp(cs).unsqueeze(-1) * torch.einsum("btn,bhpn->bhtp", C, state0)
    y = y + D.float().view(1, -1, 1, 1) * x
    # The final state.
    to_end = torch.exp(cs[..., -1:] - cs)
    final_state = torch.exp(cs[..., -1]).view(*cs.shape[:2], 1, 1) * state0
    final_state = final_state + torch.einsum(
        "bhtp,btn->bhpn", dtx * to_end.unsqueeze(-1), B
    )
    return y, final_state


def selective_scan_decode(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one Mamba-2 decode step for each request (one B/C group).

    Args:
        x: ``[batch, heads, head_dim]`` input of the step.
        dt: ``[batch, heads]`` time step after the softplus. 0 for a pad row.
        A: ``[heads]`` negative decay rates.
        B: ``[batch, d_state]`` input projection.
        C: ``[batch, d_state]`` output projection.
        D: ``[heads]`` skip weights.
        state: ``[batch, heads, head_dim, d_state]`` state.

    Returns:
        ``(y, new_state)`` in float32: ``[batch, heads, head_dim]`` and the
        shape of ``state``.

    Example:
        >>> y, s = selective_scan_decode(
        ...     torch.randn(2, 4, 8), torch.rand(2, 4), -torch.rand(4),
        ...     torch.randn(2, 16), torch.randn(2, 16), torch.ones(4),
        ...     torch.zeros(2, 4, 8, 16),
        ... )
        >>> tuple(y.shape), tuple(s.shape)
        ((2, 4, 8), (2, 4, 8, 16))
    """
    x = x.float()
    dt = dt.float()
    decay = torch.exp(dt * A.float().view(1, -1))  # [b, h]
    new_state = state.float() * decay.view(*decay.shape, 1, 1) + (
        (dt.unsqueeze(-1) * x).unsqueeze(-1) * B.float().view(B.shape[0], 1, 1, -1)
    )
    y = torch.einsum("bhpn,bn->bhp", new_state, C.float())
    y = y + D.float().view(1, -1, 1) * x
    return y, new_state
