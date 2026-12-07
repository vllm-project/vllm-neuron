# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LFM2 short convolution: the NKI kernel call and its torch fallback.

This is the gated depthwise causal convolution of the LFM2 conv layers. The
tensors are channel-major (``[B, C, T]``). ``short_conv`` runs the
``short_conv_gated`` NKI kernel of ``kernels/short_conv_gated.py``. The kernel
computes ``bx = b * x``, a causal depthwise convolution over
``concat(prev_bx, bx)``, and ``y = c * fir``. It returns ``y`` and ``bx``. The
caller writes ``bx`` to the paged state cache.

When the kernel cannot run (CPU without the NKI simulator, kernels disabled,
or a channel count that the kernel does not tile), this function uses a torch
implementation of the same math, ``short_conv_gated_torch_ref`` of the kernel
module.
"""

import torch

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.short_conv_gated import (
    P_MAX,
    short_conv_gated as _short_conv_gated_kernel,
    short_conv_gated_torch_ref,
)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _can_use_kernel(x: torch.Tensor, conv_weight: torch.Tensor, lnc: int) -> bool:
    """Report if the short-conv kernel can run for these inputs.

    Each program of the launch grid takes ``C / lnc`` channels. That count must
    be a multiple of the partition tile height, or smaller than one tile.

    Example:
        >>> import torch
        >>> _can_use_kernel(torch.zeros(1, 128, 4), torch.zeros(128, 3), 2)  # doctest: +SKIP
        False
    """
    if not can_run_kernel(x):
        return False
    if x.dim() != 3 or conv_weight.dim() != 2:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    channels = x.shape[1]
    if conv_weight.shape[0] != channels or conv_weight.shape[1] < 2:
        return False
    if channels % lnc != 0:
        return False
    per_program = channels // lnc
    return per_program % min(P_MAX, per_program) == 0


def short_conv(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    prev_bx: torch.Tensor,
    conv_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the gated depthwise causal short convolution.

    Args:
        b: [B, C, T] input gate.
        c: [B, C, T] output gate.
        x: [B, C, T] convolution input.
        prev_bx: [B, C, K - 1] values of ``b * x`` for the K - 1 positions
            before the first token, oldest first. Use zeros for a new sequence.
        conv_weight: [C, K] depthwise taps. Tap K - 1 multiplies the current token.

    Returns:
        ``(y, bx)``. Both are [B, C, T] in the dtype of ``x``.

    Example:
        >>> import torch
        >>> b = c = x = torch.ones(1, 2, 4, dtype=torch.bfloat16)
        >>> y, bx = short_conv(b, c, x, torch.zeros(1, 2, 2, dtype=torch.bfloat16),
        ...                    torch.ones(2, 3, dtype=torch.bfloat16))
        >>> y.shape
        torch.Size([1, 2, 4])
    """
    # Check the kernel contract on both paths, so that a bad input fails the same
    # way on the CPU fallback and on the device.
    assert b.shape == x.shape and c.shape == x.shape, (
        f"b {tuple(b.shape)}, c {tuple(c.shape)} and x {tuple(x.shape)} must have "
        "the same shape"
    )
    halo = conv_weight.shape[-1] - 1
    assert tuple(prev_bx.shape) == (x.shape[0], x.shape[1], halo), (
        f"prev_bx {tuple(prev_bx.shape)} must be [{x.shape[0]}, {x.shape[1]}, {halo}]"
    )

    lnc = get_logical_nc_config()
    if not _can_use_kernel(x, conv_weight, lnc):
        out = short_conv_gated_torch_ref(b, c, x, prev_bx, conv_weight)
        return out["y"], out["bx"]

    # wrap_nki(...)[N] selects the LNC degree (grid size). The grid must match the
    # configured LNC, and the kernel splits the channels across the programs.
    y, bx = wrap_nki(_short_conv_gated_kernel)[lnc](
        b=b.contiguous(),
        c=c.contiguous(),
        x=x.contiguous(),
        prev_bx=prev_bx.to(x.dtype).contiguous(),
        conv_weight=conv_weight.contiguous(),
    )
    return y, bx
