# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Selective scan (the Mamba-1 SSM recurrence) on the nkilib NKI kernel.

``selective_scan`` runs the recurrence of a Mamba-1 mixer with the kernel
``nkilib.experimental.scan.selective_scan.selective_scan``. The kernel does the
discretization, the linear recurrence and the output projection in one call:

    decay[t] = exp(dt[t] * A)
    state[t] = decay[t] * state[t-1] + dt[t] * x[t] * B[t]
    y[t] = sum_n(C[t, n] * state[t, n]) + D * x[t]

The torch loop runs only when ``can_run_kernel()`` is False, for example in CPU
mode without the NKI simulator, or with ``VLLM_NEURON_DISABLE_NKI_KERNELS=1``.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.scan.selective_scan import (
    selective_scan as _selective_scan_kernel,
)
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel


def can_use_kernel(x: Tensor, A: Tensor, B: Tensor) -> bool:
    """Return True when the NKI selective scan kernel can run.

    The checks are:

    - ``can_run_kernel()`` is True (Neuron device, or CPU with the simulator).
    - ``x`` has the shape [batch, channels, L], ``A`` has the shape
      [channels, state_size], and ``B`` has the shape [batch, state_size, L].

    Args:
        x: Scan input of shape [batch, channels, L].
        A: State matrix of shape [channels, state_size].
        B: Input projection of shape [batch, state_size, L].

    Returns:
        True if the kernel can run, otherwise False.

    Example:
        >>> x = torch.zeros(1, 768, 16)
        >>> A = torch.zeros(768, 16)
        >>> B = torch.zeros(1, 16, 16)
        >>> can_use_kernel(x, A, B)  # False on CPU without the simulator
        False
    """
    if not can_run_kernel(x):
        return False
    if x.dim() != 3 or A.dim() != 2 or B.dim() != 3:
        return False
    if A.shape[0] != x.shape[1] or B.shape[1] != A.shape[1]:
        return False
    return B.shape[0] == x.shape[0] and B.shape[2] == x.shape[2]


def _selective_scan_nki(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None,
    initial_state: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Run the nkilib selective scan kernel.

    ``wrap_nki(...)[N]`` selects the grid. The kernel shards the channel tiles
    over the logical cores, so the grid is the configured LNC degree.
    """
    batch, channels, _ = x.shape
    # Give the kernel real tensors for the optional inputs. A zero skip weight
    # and a zero start state give the same result as no input.
    if D is None:
        D = torch.zeros(channels, dtype=torch.float32, device=x.device)
    if initial_state is None:
        initial_state = torch.zeros(
            batch, channels, A.shape[1], dtype=torch.float32, device=x.device
        )
    return wrap_nki(_selective_scan_kernel)[get_logical_nc_config()](
        x=x.contiguous(),
        dt=dt.contiguous(),
        A=A.contiguous(),
        B=B.contiguous(),
        C=C.contiguous(),
        D=D.contiguous(),
        initial_state=initial_state.contiguous(),
    )


def selective_scan_torch(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None,
    initial_state: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Run the recurrence as a float32 torch loop over the sequence.

    The arguments and the results are the same as for ``selective_scan``.
    """
    batch, channels, length = x.shape
    x_f = x.float()
    dt_f = dt.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()
    if initial_state is None:
        state = torch.zeros(
            batch, channels, A.shape[1], dtype=torch.float32, device=x.device
        )
    else:
        state = initial_state.float()
    outputs = []
    for t in range(length):
        decay = torch.exp(dt_f[:, :, t, None] * A_f[None])
        update = (dt_f[:, :, t] * x_f[:, :, t])[:, :, None] * B_f[:, None, :, t]
        state = decay * state + update
        outputs.append(torch.einsum("bcn,bn->bc", state, C_f[:, :, t]))
    y = torch.stack(outputs, dim=-1)
    if D is not None:
        y = y + D.float()[None, :, None] * x_f
    return y.to(x.dtype), state


def selective_scan(
    x: Tensor,
    dt: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor | None = None,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run the Mamba-1 selective scan.

    The function uses the NKI kernel when ``can_use_kernel`` returns True.
    Otherwise it uses ``selective_scan_torch``.

    Give ``A`` and ``D`` in float32, because the kernel loads them into float32
    buffers. ``B`` and ``C`` must have the same dtype.

    Args:
        x: Scan input of shape [batch, channels, L].
        dt: Time step of shape [batch, channels, L], 0 or more. A zero time
            step keeps the state unchanged and adds no input.
        A: State matrix of shape [channels, state_size]. The values are
            negative for a stable recurrence.
        B: Input projection of shape [batch, state_size, L].
        C: Output projection of shape [batch, state_size, L].
        D: Optional skip weight of shape [channels].
        initial_state: Optional float32 start state of shape
            [batch, channels, state_size]. Zero when None.

    Returns:
        A tuple ``(y, final_state)``. ``y`` has the shape [batch, channels, L]
        and the dtype of ``x``. ``final_state`` has the shape
        [batch, channels, state_size] and the dtype float32.

    Example:
        >>> x = torch.randn(1, 128, 8)
        >>> dt = torch.rand(1, 128, 8)
        >>> A = -torch.rand(128, 16)
        >>> B = torch.randn(1, 16, 8)
        >>> C = torch.randn(1, 16, 8)
        >>> y, state = selective_scan(x, dt, A, B, C)
        >>> y.shape, state.shape
        (torch.Size([1, 128, 8]), torch.Size([1, 128, 16]))
    """
    if B.dtype != C.dtype:
        raise ValueError(
            f"B has dtype {B.dtype} and C has dtype {C.dtype}. "
            "Give B and C the same dtype."
        )
    if can_use_kernel(x, A, B):
        return _selective_scan_nki(x, dt, A, B, C, D, initial_state)
    return selective_scan_torch(x, dt, A, B, C, D, initial_state)
