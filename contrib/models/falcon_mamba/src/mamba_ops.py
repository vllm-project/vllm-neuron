# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Selective scan pieces of the FalconMamba mixer: decay, softplus and the recurrence.

- ``exp_nonpositive``: ``exp(z)`` for ``z <= 0`` with a small absolute error
  near 0, for the decay ``exp(dt * A)`` of the scan.
- ``time_step_softplus``: ``softplus(x)`` with a small relative error for a
  small result, for the time step ``dt``.
- ``scan_operands``: the float32 decay and input of the recurrence.
- ``linear_recurrence``: ``state[t] = decay[t] * state[t-1] + data[t]`` along
  the last dimension. On a Neuron device it runs the nkilib NKI kernel
  ``nkilib.experimental.scan.linear_scan``. On CPU (without the NKI
  simulator), or with ``VLLM_NEURON_DISABLE_NKI_KERNELS=1``, it runs a torch
  loop with the same math.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.scan.linear_scan import linear_scan as _linear_scan_kernel
from torch import Tensor

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# Use the series for exp(z) when z is in (-_EXP_SERIES_LIMIT, 0]. The degree 6
# series then has a truncation error below 1.3e-8.
_EXP_SERIES_LIMIT = 0.25

# Use the series for log1p(u) when u is below _LOG1P_SERIES_LIMIT. The degree 8
# series then has a relative truncation error below 1.8e-6.
_LOG1P_SERIES_LIMIT = 0.25


def exp_nonpositive(z: Tensor) -> Tensor:
    """Return ``exp(z)`` for ``z <= 0`` with a small absolute error near 0.

    The scan multiplies the state by ``exp(z)`` at each step. When ``|z|`` is
    small, the state keeps about ``1 / |z|`` steps, and an absolute error of
    ``exp(z)`` grows by the same factor. A device ``exp`` can have a larger
    absolute error than float32 rounding, so a small ``|z|`` uses a Taylor
    series with float32 multiply and add operations.

    Example:
        >>> z = torch.tensor([0.0, -1e-3, -2.0])
        >>> torch.allclose(exp_nonpositive(z), torch.exp(z))
        True
    """
    series = 1.0 + z / 6.0
    for k in (5.0, 4.0, 3.0, 2.0):
        series = 1.0 + (z / k) * series
    series = 1.0 + z * series
    return torch.where(z > -_EXP_SERIES_LIMIT, series, torch.exp(z))


def time_step_softplus(x: Tensor) -> Tensor:
    """Return ``softplus(x)`` in float32 with a small relative error.

    The time step ``dt = softplus(x)`` is often near 1e-3. Each input of the
    recurrence is proportional to ``dt``, so a long-memory channel keeps the
    relative error of ``dt``. A device ``log`` can have an absolute error that
    is large next to such a small value, so the function computes
    ``max(x, 0) + log1p(exp(-|x|))`` with a series with float32 multiply and
    add operations for a small ``log1p`` argument.

    Args:
        x: Input of any shape.

    Returns:
        ``softplus(x)`` with the shape of ``x``, in float32.

    Example:
        >>> import torch.nn.functional as F
        >>> x = torch.tensor([-12.0, -3.0, 0.0, 2.0, 30.0])
        >>> torch.allclose(time_step_softplus(x), F.softplus(x))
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


def scan_operands(x: Tensor, dt: Tensor, A: Tensor, B: Tensor) -> tuple[Tensor, Tensor]:
    """Return the float32 decay and input of the recurrence.

    ``decay = exp(dt * A)`` and ``data = (dt * B) * x``, in the order of the
    HF reference.

    Args:
        x: Scan input of shape [batch, channels, L].
        dt: Time step of shape [batch, channels, L].
        A: State matrix of shape [channels, state_size], float32.
        B: Input projection of shape [batch, state_size, L].

    Returns:
        ``(decay, data)``, both float32 with the shape
        [batch, state_size, channels, L].
    """
    dt_f = dt.float()[:, None, :, :]
    decay = exp_nonpositive(dt_f * A.float().t()[None, :, :, None])
    data = (dt_f * B.float()[:, :, None, :]) * x.float()[:, None, :, :]
    return decay, data


def can_use_kernel(decay: Tensor) -> bool:
    """Return True when the nkilib linear scan kernel can run.

    The kernel runs when ``can_run_kernel()`` is True (a Neuron device, or CPU
    mode with the NKI simulator) and the recurrence has more than one step.
    A single step is one multiply-add, which torch does directly.

    Example:
        >>> can_use_kernel(torch.zeros(1, 256, 8))  # CPU without the simulator
        False
    """
    return decay.shape[-1] > 1 and can_run_kernel(decay, is_lnc1_kernel=True)


def _kernel_grid() -> int:
    # The launch grid must match the LNC of the graph. The kernel does not
    # shard the rows across the logical cores, so each core writes the same
    # values.
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


def linear_recurrence_torch(
    decay: Tensor, data: Tensor, initial: Tensor
) -> tuple[Tensor, Tensor]:
    """Run ``state[t] = decay[t] * state[t-1] + data[t]`` as a torch loop.

    The arguments and the results are the same as for ``linear_recurrence``.
    """
    state = initial[..., 0].float()
    states = []
    for t in range(decay.shape[-1]):
        state = decay[..., t] * state + data[..., t]
        states.append(state)
    return torch.stack(states, dim=-1), state.unsqueeze(-1)


def linear_recurrence(
    decay: Tensor, data: Tensor, initial: Tensor
) -> tuple[Tensor, Tensor]:
    """Run the first-order linear recurrence along the last dimension.

    Args:
        decay: float32 multipliers of shape [batch, rows, L].
        data: float32 inputs of shape [batch, rows, L].
        initial: float32 state before step 0, of shape [batch, rows, 1].

    Returns:
        ``(states, final_state)``: the float32 state after each step, of shape
        [batch, rows, L], and the state after the last step, of shape
        [batch, rows, 1].

    Example:
        >>> decay = torch.full((1, 2, 3), 0.5)
        >>> data = torch.ones(1, 2, 3)
        >>> states, final = linear_recurrence(decay, data, torch.zeros(1, 2, 1))
        >>> states[0, 0].tolist()
        [1.0, 1.5, 1.75]
    """
    if decay.shape != data.shape or decay.ndim != 3:
        raise ValueError(
            f"decay and data must have the same 3D shape [batch, rows, L]. "
            f"Got decay {tuple(decay.shape)} and data {tuple(data.shape)}."
        )
    if can_use_kernel(decay):
        return wrap_nki(_linear_scan_kernel)[_kernel_grid()](
            decay=decay.contiguous(),
            data=data.contiguous(),
            initial=initial.float().contiguous(),
        )
    return linear_recurrence_torch(decay, data, initial)
