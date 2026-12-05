# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Selective scan and causal depthwise convolution of the Mamba-2 mixer.

Each operator runs an nkilib NKI kernel when its eligibility predicate accepts
the inputs, and a torch fallback otherwise (CPU mode, or
``VLLM_NEURON_DISABLE_NKI_KERNELS``):

- ``selective_scan``: nkilib ``experimental.scan.selective_scan``. Prefill and
  decode use the same kernel.
- ``depthwise_conv1d``: nkilib ``experimental.conv.depthwise_conv1d_implicit_gemm``.
"""

import torch
import torch.nn.functional as F
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.conv.depthwise_conv1d import depthwise_conv1d_implicit_gemm
from nkilib.experimental.scan.selective_scan import (
    selective_scan as nki_selective_scan,
)

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The kernels tile the channel dimension at the partition size.
_P_MAX = 128
# The scan kernel keeps a [128, state_size] fp32 block of A and of the carry in
# SBUF.
_MAX_STATE_SIZE = 512


def _grid() -> int:
    """Return the NKI launch grid: the LNC degree of the process.

    The grid must match the runtime LNC. A different grid leaves output shards
    without data.
    """
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


# ---------------------------------------------------------------------------
# Selective scan
# ---------------------------------------------------------------------------


def can_use_nki_selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    initial_state: torch.Tensor,
) -> bool:
    """Return True if the nkilib selective_scan kernel accepts the inputs.

    Constraints:
    - ``can_run_kernel`` accepts the device.
    - The channel count is a multiple of 128, and the 128-channel tiles divide
      equally across the LNC cores.
    - ``A`` and ``initial_state`` are fp32.
    - ``dt``, ``B`` and ``C`` have the dtype of ``x``.
    - The state size is not larger than 512.
    """
    if not can_run_kernel(x):
        return False
    channels = x.shape[1]
    if channels % _P_MAX != 0:
        return False
    if (channels // _P_MAX) % _grid() != 0:
        return False
    if A.dtype != torch.float32 or initial_state.dtype != torch.float32:
        return False
    if any(t.dtype != x.dtype for t in (dt, B, C)):
        return False
    return A.shape[1] <= _MAX_STATE_SIZE


def torch_selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the selective scan with torch operations, one time step at a time."""
    state = initial_state.float()
    xf, dtf, Bf, Cf = x.float(), dt.float(), B.float(), C.float()
    outputs = []
    for t in range(x.shape[2]):
        decay = torch.exp(dtf[:, :, t, None] * A)
        update = (dtf[:, :, t] * xf[:, :, t])[:, :, None] * Bf[:, None, :, t]
        state = state * decay + update
        outputs.append((state * Cf[:, None, :, t]).sum(-1))
    y = torch.stack(outputs, dim=-1) + D.float()[None, :, None] * xf
    return y.to(x.dtype), state


def selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the Mamba selective scan for one group of channels.

    For each channel c, state dimension n and time step t::

        state[c, n] = exp(dt[c, t] * A[c, n]) * state[c, n] + dt[c, t] * x[c, t] * B[n, t]
        y[c, t] = sum_n C[n, t] * state[c, n] + D[c] * x[c, t]

    ``B`` and ``C`` are shared across all channels, so the caller gives one
    SSM group for each call. A time step with ``dt == 0`` keeps the state, so
    a pad token with ``dt == 0`` does not change it.

    Args:
        x: Input of shape [batch, channels, L].
        dt: Positive time step of shape [batch, channels, L].
        A: Negative state transition of shape [channels, state_size], fp32.
        B: Input projection of shape [batch, state_size, L].
        C: Output projection of shape [batch, state_size, L].
        D: Skip weight of shape [channels].
        initial_state: State before the first step, of shape
            [batch, channels, state_size], fp32.

    Returns:
        A tuple (y, final_state). ``y`` has the shape and dtype of ``x``.
        ``final_state`` has shape [batch, channels, state_size] and is fp32.

    Example:
        >>> x = torch.randn(1, 128, 4)
        >>> dt = torch.rand(1, 128, 4)
        >>> A = -torch.rand(128, 16)
        >>> B = torch.randn(1, 16, 4)
        >>> C = torch.randn(1, 16, 4)
        >>> y, state = selective_scan(
        ...     x, dt, A, B, C, torch.ones(128), torch.zeros(1, 128, 16)
        ... )
        >>> y.shape, state.shape
        (torch.Size([1, 128, 4]), torch.Size([1, 128, 16]))
    """
    if can_use_nki_selective_scan(x, dt, A, B, C, initial_state):
        y, final_state = wrap_nki(nki_selective_scan)[_grid()](
            x, dt, A, B, C, D, initial_state
        )
        return y, final_state
    return torch_selective_scan(x, dt, A, B, C, D, initial_state)


# ---------------------------------------------------------------------------
# Depthwise causal convolution
# ---------------------------------------------------------------------------


def can_use_nki_depthwise_conv1d(img: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return True if the nkilib depthwise_conv1d kernel accepts the inputs.

    Constraints:
    - ``can_run_kernel`` accepts the device.
    - The channel count divides equally across the LNC cores.
    - The input and the filter have the same dtype.
    - The kernel size is not larger than 128 and not larger than the width.
    """
    if not can_run_kernel(img):
        return False
    channels, kernel_size = weight.shape
    if img.shape[1] != channels or channels % _grid() != 0:
        return False
    if img.dtype != weight.dtype:
        return False
    return kernel_size <= _P_MAX and kernel_size <= img.shape[2]


def depthwise_conv1d(img: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run a depthwise 1D convolution with no padding and stride 1.

    The caller puts the causal left context in front of ``img``. For a
    Mamba-2 mixer, this context is the conv state of the request (the last
    ``kernel_size - 1`` inputs).

    Args:
        img: Input of shape [batch, channels, W].
        weight: Filter of shape [channels, kernel_size].

    Returns:
        Output of shape [batch, channels, W - kernel_size + 1] in the dtype of
        ``img``. There is no bias.

    Example:
        >>> img = torch.randn(2, 256, 7)
        >>> weight = torch.randn(256, 4)
        >>> depthwise_conv1d(img, weight).shape
        torch.Size([2, 256, 4])
    """
    channels, kernel_size = weight.shape
    if can_use_nki_depthwise_conv1d(img, weight):
        out = wrap_nki(depthwise_conv1d_implicit_gemm)[_grid()](
            img.unsqueeze(2).contiguous(),
            weight.reshape(channels, 1, 1, kernel_size).contiguous(),
            feature_group_count=channels,
        )
        return out.squeeze(2)
    return F.conv1d(img, weight.unsqueeze(1), groups=channels)
