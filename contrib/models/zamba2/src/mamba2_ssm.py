# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-2 mixer compute of one rank: the causal conv1d and the SSD scan.

Each function runs an NKI kernel when the kernel can run (on a Neuron device,
or on CPU with ``NKI_SIMULATOR=1``), and a torch path otherwise. The conv runs
the nkilib ``depthwise_conv1d_implicit_gemm`` kernel. The SSD scan runs the
kernels in ``kernels/``. Both paths compute the conv in FP32 and the scan and
its state in FP32.

The functions take one group of ``B`` and ``C``. The mixer calls them once
for each group that a rank holds.
"""

from typing import Optional

import nki
import nki.language as nl
import torch
from nkilib.experimental.conv.depthwise_conv1d import depthwise_conv1d_implicit_gemm
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels import (
    CHUNK,
    MAX_HEAD_DIM,
    MAX_STATE,
    ssd_decode_impl,
    ssd_prefill_impl,
)

__all__ = [
    "mamba2_conv1d_decode",
    "mamba2_conv1d_prefill",
    "mamba2_ssd_decode",
    "mamba2_ssd_prefill",
    "time_step_softplus",
]

# SBUF bytes that the decode kernel uses for the FP32 state of one head on one
# partition. Keep this value well below the per-partition SBUF size.
_MAX_DECODE_STATE_BYTES = 64 * 1024

# Largest conv filter width that the depthwise conv path sends to the kernel:
# one partition tile of taps.
_MAX_TAPS = 128

# Use the series for log1p(u) when u is below this value. The degree 8 series
# then has a relative truncation error below 1.8e-6.
_LOG1P_SERIES_LIMIT = 0.25


# ---------------------------------------------------------------------------
# Time step
# ---------------------------------------------------------------------------


def time_step_softplus(x: Tensor) -> Tensor:
    """Return ``softplus(x)`` in FP32 with a small relative error.

    The Mamba2 time step ``dt = softplus(x)`` is often between 1e-3 and 1e-2.
    The input of each scan step is proportional to ``dt``, so the scan keeps
    the relative error of ``dt``. A device ``log`` can have an absolute error
    that is large next to such a small value, and in BF16 ``1 + u`` is 1 for
    ``u`` below 2**-8. The function therefore computes
    ``max(x, 0) + log1p(exp(-|x|))`` in FP32, with a series of multiply and
    add operations for a small ``log1p`` argument.

    Args:
        x: Input of any shape and floating dtype.

    Returns:
        ``softplus(x)`` with the shape of ``x``, in FP32.

    Example:
        >>> x = torch.tensor([-12.0, -6.9, -3.0, 0.0, 2.0, 30.0])
        >>> torch.allclose(time_step_softplus(x), torch.nn.functional.softplus(x))
        True
    """
    x = x.float()
    u = torch.exp(-x.abs())  # (0, 1]
    # log1p(u) / u = 1 - u/2 + u^2/3 - ... - u^7/8
    series = torch.full_like(u, -1.0 / 8.0)
    for k in range(6, -1, -1):
        series = (-1.0) ** k / (k + 1) + u * series
    log1p_u = torch.where(u < _LOG1P_SERIES_LIMIT, u * series, torch.log(1.0 + u))
    return torch.clamp(x, min=0.0) + log1p_u


# ---------------------------------------------------------------------------
# Trace entries
# ---------------------------------------------------------------------------


@nki.jit(mode="trace")
def _ssd_prefill_trace(
    x: nl.ndarray,
    dt: nl.ndarray,
    dt_a: nl.ndarray,
    b_mat: nl.ndarray,
    b_t: nl.ndarray,
    c_t: nl.ndarray,
    d_bc: nl.ndarray,
    tri: nl.ndarray,
    init_state: nl.ndarray,
):
    """Trace entry of the SSD prefill kernel."""
    return ssd_prefill_impl(x, dt, dt_a, b_mat, b_t, c_t, d_bc, tri, init_state)


@nki.jit(mode="trace")
def _ssd_decode_trace(
    state: nl.ndarray,
    x: nl.ndarray,
    dt: nl.ndarray,
    dt_a: nl.ndarray,
    b_mat: nl.ndarray,
    c_mat: nl.ndarray,
    d_bc: nl.ndarray,
):
    """Trace entry of the SSD decode kernel."""
    return ssd_decode_impl(state, x, dt, dt_a, b_mat, c_mat, d_bc)


def _launch(kernel_fn, *args, **kwargs):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    # The launch grid is the LNC degree of the graph. The kernels shard the
    # heads or the channels over the grid.
    return wrap_nki(kernel_fn)[get_logical_nc_config()](*args, **kwargs)


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def _can_use_ssd_kernel(x: Tensor, num_heads: int, state_size: int) -> bool:
    """Return True if the SSD prefill and decode kernels can run.

    Args:
        x: ``[T, H * P]`` mixer input on this rank.
        num_heads: Heads on this rank.
        state_size: State size N.

    Example:
        >>> _can_use_ssd_kernel(torch.zeros(4, 448), 7, 64)  # CPU, no simulator
        False
    """
    # The kernels take their launch grid from the LNC degree of the process.
    if not can_run_kernel(x, is_lnc1_kernel=True):
        return False
    head_dim = x.shape[-1] // num_heads
    if head_dim * num_heads != x.shape[-1]:
        return False
    if head_dim > MAX_HEAD_DIM or state_size > MAX_STATE:
        return False
    return state_size * head_dim * 4 <= _MAX_DECODE_STATE_BYTES


def _can_use_conv1d_kernel(img: Tensor, taps: int) -> bool:
    """Return True if the depthwise conv1d kernel can run on ``img``.

    The kernel shards the channels over the launch grid, so the channel count
    must divide by the LNC degree. The filter fits one partition tile and is
    not wider than the input.

    Args:
        img: FP32 ``[N, C, W]`` input: the conv state, then the tokens.
        taps: Filter width.

    Example:
        >>> _can_use_conv1d_kernel(torch.zeros(1, 576, 7), 4)  # CPU, no simulator
        False
    """
    if not can_run_kernel(img, is_lnc1_kernel=True):
        return False
    channels, width = img.shape[1], img.shape[2]
    if channels % get_logical_nc_config() != 0:
        return False
    return taps <= _MAX_TAPS and taps <= width


def _depthwise_conv1d(img: Tensor, weight: Tensor) -> Tensor:
    """Depthwise conv1d with no padding and no bias, in FP32.

    Args:
        img: FP32 ``[N, C, W]`` input.
        weight: FP32 ``[C, K]`` filter. Tap ``K - 1`` multiplies the newest
            input of a window.

    Returns:
        FP32 ``[N, C, W - K + 1]`` output.

    Example:
        >>> _depthwise_conv1d(torch.ones(1, 2, 5), torch.ones(2, 4)).shape
        torch.Size([1, 2, 2])
    """
    channels, taps = weight.shape
    if _can_use_conv1d_kernel(img, taps):
        out = _launch(
            depthwise_conv1d_implicit_gemm,
            img.unsqueeze(2).contiguous(),
            weight.reshape(channels, 1, 1, taps).contiguous(),
            feature_group_count=channels,
        )
        return out.squeeze(2)
    return torch.nn.functional.conv1d(img, weight.unsqueeze(1), groups=channels)


# ---------------------------------------------------------------------------
# Torch paths
# ---------------------------------------------------------------------------


def _torch_ssd_prefill(
    x: Tensor,
    dt: Tensor,
    dt_a: Tensor,
    b_mat: Tensor,
    c_mat: Tensor,
    d: Tensor,
    init_state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Chunked SSD scan in torch. T must be a multiple of ``CHUNK``."""
    T, H = dt.shape
    N = b_mat.shape[1]
    P = x.shape[1] // H
    nc = T // CHUNK
    xs = x.view(nc, CHUNK, H, P)
    xdt = xs * dt.view(nc, CHUNK, H, 1)
    bs = b_mat.view(nc, CHUNK, N)
    cs_mat = c_mat.view(nc, CHUNK, N)
    cs = torch.cumsum(dt_a.view(nc, CHUNK, H), dim=1)  # [c, L, H]

    # seg[c, t, s, h] = cs[t] - cs[s]. Clamp before exp, then mask s > t.
    seg = cs.unsqueeze(2) - cs.unsqueeze(1)
    causal = torch.tril(torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=x.device))
    decay = torch.exp(seg.clamp(max=0.0)) * causal.view(1, CHUNK, CHUNK, 1)
    gram = torch.einsum("ctn,csn->cts", cs_mat, bs)
    y = torch.einsum("cts,ctsh,cshp->cthp", gram, decay, xdt)

    decay_to_end = torch.exp((cs[:, -1:, :] - cs).clamp(max=0.0))  # [c, L, H]
    chunk_update = torch.einsum("csn,csh,cshp->chnp", bs, decay_to_end, xdt)
    chunk_decay = torch.exp(cs[:, -1, :])  # [c, H]

    state = init_state.view(H, N, P)
    prev_states = []
    for c in range(nc):
        prev_states.append(state)
        state = chunk_decay[c].view(H, 1, 1) * state + chunk_update[c]
    prev = torch.stack(prev_states)  # [c, H, N, P]
    y = y + torch.einsum("ctn,chnp->cthp", cs_mat, prev) * torch.exp(cs).unsqueeze(-1)
    y = y + d.view(1, 1, H, 1) * xs
    return y.reshape(T, H * P), state.reshape(H * N, P)


def _torch_ssd_decode(
    state: Tensor,
    x: Tensor,
    dt: Tensor,
    dt_a: Tensor,
    b_mat: Tensor,
    c_mat: Tensor,
    d: Tensor,
) -> tuple[Tensor, Tensor]:
    batch, H = dt.shape
    N = b_mat.shape[1]
    P = x.shape[1] // H
    s = state.float().view(batch, H, N, P)
    xs = x.view(batch, H, P)
    xdt = xs * dt.unsqueeze(-1)
    s = torch.exp(dt_a).view(batch, H, 1, 1) * s + b_mat.view(
        batch, 1, N, 1
    ) * xdt.view(batch, H, 1, P)
    y = torch.einsum("bn,bhnp->bhp", c_mat, s) + d.view(1, H, 1) * xs
    return y.reshape(batch, H * P), s.reshape(batch, H * N * P).to(state.dtype)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def mamba2_ssd_prefill(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    init_state: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Run the Mamba-2 SSD scan over one prefill sequence.

    The function pads T to a multiple of 128 tokens with ``dt = 0``. A token
    with ``dt = 0`` does not change the state. The caller must also set
    ``dt = 0`` for each pad token of the sequence.

    Args:
        x: ``[T, H * P]`` conv output for the heads, head-major.
        dt: FP32 ``[T, H]`` step size after softplus and clamp.
        A: FP32 ``[H]`` decay rate, ``-exp(A_log)``.
        B: ``[T, N]`` input matrix of the group.
        C: ``[T, N]`` output matrix of the group.
        D: FP32 ``[H]`` skip weight.
        init_state: Optional FP32 ``[H, N, P]`` state. None gives zeros.

    Returns:
        A tuple ``(y, final_state)``. ``y`` is FP32 ``[T, H * P]``.
        ``final_state`` is FP32 ``[H, N, P]``, the state after token ``T - 1``.

    Example:
        >>> T, H, P, N = 8, 2, 4, 4
        >>> y, s = mamba2_ssd_prefill(
        ...     torch.randn(T, H * P), torch.rand(T, H), -torch.rand(H),
        ...     torch.randn(T, N), torch.randn(T, N), torch.ones(H))
        >>> y.shape, s.shape
        (torch.Size([8, 8]), torch.Size([2, 4, 4]))
    """
    T, H = dt.shape
    N = B.shape[1]
    P = x.shape[1] // H
    x = x.float()
    dt = dt.float()
    B = B.float()
    C = C.float()
    dt_a = dt * A.float().view(1, H)
    if init_state is None:
        init_state = torch.zeros(H, N, P, dtype=torch.float32, device=x.device)
    init_flat = init_state.float().reshape(H * N, P)

    pad = (-T) % CHUNK
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        dt = torch.nn.functional.pad(dt, (0, 0, 0, pad))
        dt_a = torch.nn.functional.pad(dt_a, (0, 0, 0, pad))
        B = torch.nn.functional.pad(B, (0, 0, 0, pad))
        C = torch.nn.functional.pad(C, (0, 0, 0, pad))

    if _can_use_ssd_kernel(x, H, N):
        tri = torch.triu(torch.ones(CHUNK, CHUNK, dtype=torch.float32, device=x.device))
        d_bc = D.float().view(1, H).expand(CHUNK, H).contiguous()
        y, final_flat = _launch(
            _ssd_prefill_trace,
            x=x.contiguous(),
            dt=dt.contiguous(),
            dt_a=dt_a.contiguous(),
            b_mat=B.contiguous(),
            b_t=B.t().contiguous(),
            c_t=C.t().contiguous(),
            d_bc=d_bc,
            tri=tri,
            init_state=init_flat.contiguous(),
        )
    else:
        y, final_flat = _torch_ssd_prefill(x, dt, dt_a, B, C, D.float(), init_flat)
    return y[:T], final_flat.view(H, N, P)


def mamba2_ssd_decode(
    state: Tensor,
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run one Mamba-2 selective state update for each decode sequence.

    Args:
        state: ``[Bs, H * N * P]`` state before the step. Column
            ``(h * N + n) * P + p`` holds ``state[h, n, p]``.
        x: ``[Bs, H * P]`` conv output for the heads, head-major.
        dt: FP32 ``[Bs, H]`` step size after softplus.
        A: FP32 ``[H]`` decay rate, ``-exp(A_log)``.
        B: ``[Bs, N]`` input matrix of the group.
        C: ``[Bs, N]`` output matrix of the group.
        D: FP32 ``[H]`` skip weight.

    Returns:
        A tuple ``(y, new_state)``. ``y`` is FP32 ``[Bs, H * P]``. ``new_state``
        has the shape and the dtype of ``state``.

    Example:
        >>> Bs, H, P, N = 2, 2, 4, 4
        >>> y, s = mamba2_ssd_decode(
        ...     torch.zeros(Bs, H * N * P), torch.randn(Bs, H * P),
        ...     torch.rand(Bs, H), -torch.rand(H), torch.randn(Bs, N),
        ...     torch.randn(Bs, N), torch.ones(H))
        >>> y.shape, s.shape
        (torch.Size([2, 8]), torch.Size([2, 32]))
    """
    batch, H = dt.shape
    N = B.shape[1]
    x = x.float()
    dt = dt.float()
    B = B.float()
    C = C.float()
    dt_a = dt * A.float().view(1, H)

    if _can_use_ssd_kernel(x, H, N):
        d_bc = D.float().view(1, H).expand(128, H).contiguous()
        y, new_state = _launch(
            _ssd_decode_trace,
            state=state.contiguous(),
            x=x.contiguous(),
            dt=dt.contiguous(),
            dt_a=dt_a.contiguous(),
            b_mat=B.contiguous(),
            c_mat=C.contiguous(),
            d_bc=d_bc,
        )
        return y, new_state
    return _torch_ssd_decode(state, x, dt, dt_a, B, C, D.float())


def mamba2_conv1d_prefill(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    conv_state: Optional[Tensor] = None,
) -> Tensor:
    """Run the causal depthwise conv1d with bias and SiLU over one sequence.

    Args:
        x: ``[T, C]`` conv input of one sequence.
        weight: ``[C, K]`` filter. Tap ``K - 1`` multiplies the newest token.
        bias: ``[C]`` bias.
        conv_state: Optional ``[C, K - 1]`` tokens before the sequence. None
            gives zeros.

    Returns:
        ``[T, C]`` output with the dtype of ``x``.

    Example:
        >>> out = mamba2_conv1d_prefill(
        ...     torch.randn(5, 3), torch.randn(3, 4), torch.zeros(3))
        >>> out.shape
        torch.Size([5, 3])
    """
    T, C = x.shape
    K = weight.shape[1]
    if conv_state is None:
        conv_state = torch.zeros(C, K - 1, dtype=x.dtype, device=x.device)
    xpad = torch.cat([conv_state.to(x.dtype), x.t()], dim=1)  # [C, K - 1 + T]
    acc = _depthwise_conv1d(xpad.float().unsqueeze(0), weight.float())[0]  # [C, T]
    out = torch.nn.functional.silu(acc + bias.float().view(C, 1))
    return out.to(x.dtype).t()


def mamba2_conv1d_decode(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run one causal conv1d step with bias and SiLU for each decode sequence.

    Args:
        x: ``[Bs, C]`` new token of each sequence.
        conv_state: ``[Bs, C, K - 1]`` previous tokens, oldest first.
        weight: ``[C, K]`` filter.
        bias: ``[C]`` bias.

    Returns:
        A tuple ``(out, new_conv_state)``. ``out`` is ``[Bs, C]`` with the dtype
        of ``x``. ``new_conv_state`` is ``[Bs, C, K - 1]`` with the dtype of
        ``conv_state``.

    Example:
        >>> out, st = mamba2_conv1d_decode(
        ...     torch.randn(2, 3), torch.zeros(2, 3, 3), torch.randn(3, 4),
        ...     torch.zeros(3))
        >>> out.shape, st.shape
        (torch.Size([2, 3]), torch.Size([2, 3, 3]))
    """
    batch, C = x.shape
    window = torch.cat([conv_state.to(x.dtype), x.unsqueeze(-1)], dim=-1)  # [Bs, C, K]
    new_conv_state = window[:, :, 1:].to(conv_state.dtype)
    acc = _depthwise_conv1d(window.float(), weight.float())[:, :, 0]  # [Bs, C]
    out = torch.nn.functional.silu(acc + bias.float().view(1, C))
    return out.to(x.dtype), new_conv_state
