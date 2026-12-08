# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-2 mixer operations: the SSD scan and the causal depthwise conv.

Each public function uses the NKI kernel of ``kernels/`` when
``can_run_kernel`` is true and the shape is in the range of the kernel.
Otherwise it uses a torch path with the same math. The torch path is the
CPU-mode path.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.causal_conv1d_prefill import (
    causal_conv1d_prefill as nki_causal_conv1d_prefill,
)
from .kernels.ssd_scan import ssd_scan as nki_ssd_scan

# Partition limit of the SSD kernel for chunk_size and dstate.
_SSD_P_MAX = 128
# PSUM free limit of the SSD kernel for headdim.
_SSD_MAX_HEADDIM = 512
# Largest tap count of the conv kernel.
_CONV_MAX_TAPS = 16

# The SSD kernel applies the causal mask before the exp of the segment decay,
# as the torch path does, so a large decay does not overflow. It keeps the
# state of each head in SBUF and splits the heads over the launch grid.
wrapped_ssd = wrap_nki(nki_ssd_scan)
# The conv kernel accumulates the taps and the bias in fp32 and gives an fp32
# output.
wrapped_causal_conv1d = wrap_nki(nki_causal_conv1d_prefill)


def _kernel_grid() -> int:
    """Return the launch grid. Use 1 in CPU mode and the LNC degree on device."""
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


# ---------------------------------------------------------------------------
# SSD scan
# ---------------------------------------------------------------------------
def _can_use_nki_ssd(x: Tensor, B: Tensor, chunk_size: int) -> bool:
    """Return True when the SSD kernel accepts the shapes.

    Example:
        >>> import torch
        >>> _can_use_nki_ssd(torch.zeros(1, 2, 4, 3), torch.zeros(1, 4, 5), 2)
        False
    """
    if not can_run_kernel(x):
        return False
    seqlen = x.shape[2]
    if chunk_size < 1 or chunk_size > _SSD_P_MAX or seqlen % chunk_size != 0:
        return False
    if B.shape[-1] > _SSD_P_MAX:
        return False
    if x.shape[3] > _SSD_MAX_HEADDIM:
        return False
    return True


def ssd_scan(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    initial_state: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Run the Mamba-2 SSD scan for one group of B/C (``ngroups == 1``).

    The recurrence for each head ``h`` and each token ``t`` is::

        state_t = exp(dt_t * A_h) * state_{t-1} + B_t^T (dt_t * x_t)
        y_t = C_t state_t + D_h * x_t

    Use the ``ssd_scan`` NKI kernel when the gate accepts the shapes. The
    kernel and the torch path apply the causal mask before the ``exp`` of the
    segment decay, so a large decay does not overflow.

    Args:
        x: ``[batch, nheads, seqlen, headdim]`` fp32 input.
        dt: ``[batch, nheads, seqlen]`` fp32 step after softplus. A zero step
            leaves the state unchanged, so use zero for a pad token.
        A: ``[nheads]`` fp32 negative decay rate.
        B: ``[batch, seqlen, dstate]`` fp32 input projection.
        C: ``[batch, seqlen, dstate]`` fp32 output projection.
        D: ``[nheads]`` fp32 skip weight.
        initial_state: ``[batch, nheads, dstate, headdim]`` fp32 state.
        chunk_size: Chunk length. ``seqlen`` must be a multiple of it.

    Returns:
        ``(y, final_state)``. ``y`` is ``[batch, nheads, seqlen, headdim]`` with
        the dtype of ``x``. ``final_state`` is fp32
        ``[batch, nheads, dstate, headdim]``.

    Example:
        >>> import torch
        >>> b, h, t, hd, ds = 1, 2, 4, 3, 5
        >>> y, s = ssd_scan(
        ...     torch.randn(b, h, t, hd), torch.rand(b, h, t), -torch.rand(h),
        ...     torch.randn(b, t, ds), torch.randn(b, t, ds), torch.ones(h),
        ...     torch.zeros(b, h, ds, hd), chunk_size=2)
        >>> y.shape, s.shape
        (torch.Size([1, 2, 4, 3]), torch.Size([1, 2, 5, 3]))
    """
    if x.shape[2] % chunk_size != 0:
        raise ValueError(
            f"Sequence length {x.shape[2]} is not a multiple of chunk_size "
            f"{chunk_size}. Pad the sequence to a multiple of chunk_size."
        )
    if _can_use_nki_ssd(x, B, chunk_size):
        causal_mask = torch.tril(
            torch.ones(chunk_size, chunk_size, dtype=torch.float32, device=x.device)
        )
        # The kernel reads its inputs with flat offsets. Give contiguous inputs.
        return wrapped_ssd[_kernel_grid()](
            x.contiguous(),
            dt.contiguous(),
            A.contiguous(),
            B.contiguous(),
            C.contiguous(),
            D.contiguous(),
            initial_state.contiguous(),
            causal_mask,
        )
    return _ssd_scan_torch(x, dt, A, B, C, D, initial_state, chunk_size)


def _ssd_scan_torch(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    initial_state: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute the chunked SSD scan in torch. The math is the same as the kernel.

    The intra-chunk decay uses ``exp(cs_i - cs_j)`` with a mask before the
    ``exp``, so this path does not overflow for a large decay.
    """
    out_dtype = x.dtype
    b, h, seqlen, hd = x.shape
    ds = B.shape[-1]
    q = chunk_size
    nc = seqlen // q

    xf = x.float().reshape(b, h, nc, q, hd)
    dtf = dt.float().reshape(b, h, nc, q)
    Bf = B.float().reshape(b, nc, q, ds)
    Cf = C.float().reshape(b, nc, q, ds)
    Af = A.float().view(1, h, 1, 1)

    cs = torch.cumsum(dtf * Af, dim=-1)  # [b, h, nc, q]
    tril = torch.tril(torch.ones(q, q, dtype=torch.bool, device=x.device))
    seg = cs.unsqueeze(-1) - cs.unsqueeze(-2)  # [b, h, nc, q, q]
    decay = torch.exp(torch.where(tril, seg, torch.full_like(seg, float("-inf"))))

    dtx = dtf.unsqueeze(-1) * xf  # [b, h, nc, q, hd]
    cb = torch.matmul(Cf, Bf.transpose(-1, -2))  # [b, nc, q, q]
    y_intra = torch.matmul(cb.unsqueeze(1) * decay, dtx)  # [b, h, nc, q, hd]

    decay_to_end = torch.exp(cs[..., -1:] - cs)  # [b, h, nc, q]
    chunk_states = torch.einsum(
        "bcqs,bhcqd->bhcsd", Bf, dtx * decay_to_end.unsqueeze(-1)
    )  # [b, h, nc, ds, hd]
    chunk_decay = torch.exp(cs[..., -1])  # [b, h, nc]

    state = initial_state.float()
    y_off = []
    for c in range(nc):
        y_off.append(
            torch.exp(cs[:, :, c]).unsqueeze(-1)
            * torch.einsum("bqs,bhsd->bhqd", Cf[:, c], state)
        )
        state = chunk_decay[:, :, c, None, None] * state + chunk_states[:, :, c]
    y_off_t = torch.stack(y_off, dim=2)  # [b, h, nc, q, hd]

    y = (y_intra + y_off_t).reshape(b, h, seqlen, hd)
    y = y + D.float().view(1, h, 1, 1) * x.float()
    return y.to(out_dtype), state


# ---------------------------------------------------------------------------
# Causal depthwise conv
# ---------------------------------------------------------------------------
def _can_use_nki_depthwise_conv(x: Tensor, kernel_size: int) -> bool:
    """Return True when the causal conv kernel accepts the shapes.

    Example:
        >>> import torch
        >>> _can_use_nki_depthwise_conv(torch.zeros(4, 8), 4)
        False
    """
    if not can_run_kernel(x):
        return False
    channels, width = x.shape
    if channels % _kernel_grid() != 0:
        return False
    if width < kernel_size or kernel_size > _CONV_MAX_TAPS:
        return False
    return True


def causal_conv1d_prefill(x_ext: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Run a depthwise conv with no padding over a sequence that has its history.

    ``x_ext`` holds the ``K - 1`` previous inputs, then the new inputs. The
    output has one value for each new input. The caller applies the
    activation.

    Args:
        x_ext: ``[channels, K - 1 + seqlen]`` input.
        weight: ``[channels, K]`` depthwise filter.
        bias: ``[channels]`` bias.

    Returns:
        ``[channels, seqlen]`` fp32 output. The taps and the bias accumulate
        in fp32.

    Example:
        >>> import torch
        >>> out = causal_conv1d_prefill(
        ...     torch.ones(2, 6), torch.ones(2, 3), torch.zeros(2))
        >>> out.tolist()
        [[3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0]]
    """
    channels, _ = x_ext.shape
    k = weight.shape[-1]
    if _can_use_nki_depthwise_conv(x_ext, k):
        # The kernel adds the bias in fp32 and gives an fp32 output. It reads
        # its inputs with flat offsets, so give contiguous inputs.
        return wrapped_causal_conv1d[_kernel_grid()](
            x_ext.contiguous(),
            weight.to(x_ext.dtype).contiguous(),
            bias.reshape(channels, 1).contiguous(),
        )
    out = _causal_conv1d_torch(x_ext, weight)
    return out + bias.float().unsqueeze(-1)


def _causal_conv1d_torch(x_ext: Tensor, weight: Tensor) -> Tensor:
    """Compute a depthwise conv with no padding as a sum of shifted products.

    The output is fp32.
    """
    k = weight.shape[-1]
    out_len = x_ext.shape[-1] - k + 1
    xf = x_ext.float()
    wf = weight.float()
    out = wf[:, 0:1] * xf[:, 0:out_len]
    for tap in range(1, k):
        out = out + wf[:, tap : tap + 1] * xf[:, tap : tap + out_len]
    return out


def causal_conv1d_decode(window: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Compute one conv output for each request from its last ``K`` inputs.

    This is an elementwise torch path. One token for each request needs only
    ``K`` multiplies for each channel.

    Args:
        window: ``[batch, K, channels]``. Row ``K - 1`` is the new input.
        weight: ``[channels, K]`` depthwise filter.
        bias: ``[channels]`` bias.

    Returns:
        ``[batch, channels]`` fp32 output. The taps and the bias accumulate in
        fp32.

    Example:
        >>> import torch
        >>> causal_conv1d_decode(
        ...     torch.ones(1, 4, 2), torch.ones(2, 4), torch.ones(2)).tolist()
        [[5.0, 5.0]]
    """
    out = (window.float() * weight.float().t().unsqueeze(0)).sum(dim=1)
    return out + bias.float()
