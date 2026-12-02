# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch entry points of the gated causal short convolution (LFM2 ShortConv core).

Wraps the NKI kernels in ``short_conv_kernel.py`` of this folder.
The mixer computes ``y = C * conv(B * x)``, where ``conv`` is a causal depthwise
FIR with no bias. The ``K - 1`` values before the first token come from
``prior``, which the caller reads from the cache.

When the kernel cannot run (CPU, CPU simulation off, kernels disabled, or a
shape the kernel does not accept) this falls back to a torch reference with
the same math.
"""

import torch

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .short_conv_kernel import (
    MAX_PREFILL_TOKENS,
    lfm2_short_conv_decode_torch_ref,
    lfm2_short_conv_prefill_torch_ref,
)
from .short_conv_kernel import lfm2_short_conv_decode as _short_conv_decode_kernel
from .short_conv_kernel import lfm2_short_conv_prefill as _short_conv_prefill_kernel

# The kernel maps channels to the 128 SBUF partitions.
_MAX_CHANNELS_PER_CORE = 128


def can_use_short_conv_kernel(bcx: torch.Tensor, is_prefill: bool) -> bool:
    """Return True when the short convolution kernel accepts ``bcx``.

    Args:
        bcx: ``[T, 3 * C]`` in-projection output.
        is_prefill: True for the prefill kernel, False for the decode kernel.

    Returns:
        True when the kernel can run. False selects the torch fallback.

    Example:
        >>> import torch
        >>> can_use_short_conv_kernel(torch.zeros(8, 384), is_prefill=True)
        False
    """
    if not can_run_kernel(bcx):
        return False
    if bcx.dtype != torch.bfloat16 or bcx.dim() != 2 or bcx.shape[-1] % 3 != 0:
        return False
    channels = bcx.shape[-1] // 3
    lnc = get_logical_nc_config()
    if channels % lnc != 0 or channels // lnc > _MAX_CHANNELS_PER_CORE:
        return False
    if is_prefill and bcx.shape[0] > MAX_PREFILL_TOKENS:
        return False
    return True


def short_conv_prefill(
    bcx: torch.Tensor,
    prior: torch.Tensor,
    conv_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated causal short convolution for one prefill sequence.

    Args:
        bcx: ``[S, 3 * C]`` in-projection output in the order ``B | C | x``.
        prior: ``[K - 1, C]`` ``B * x`` values of the positions before the
            first token. Zero for a new sequence.
        conv_weight: ``[C, K]`` depthwise convolution weight.

    Returns:
        ``(y, bx)``. ``y`` is ``[C, S]`` (channel-major) and ``bx`` is
        ``[S, C]`` (token-major, for the cache).

    Example:
        >>> import torch
        >>> y, bx = short_conv_prefill(
        ...     torch.ones(4, 6), torch.zeros(2, 2), torch.ones(2, 3)
        ... )
        >>> y.shape, bx.shape
        (torch.Size([2, 4]), torch.Size([4, 2]))
    """
    channels = bcx.shape[-1] // 3
    taps = conv_weight.shape[-1]
    assert tuple(prior.shape) == (taps - 1, channels), (
        f"prior {tuple(prior.shape)} is not ({taps - 1}, {channels})."
    )
    if not can_use_short_conv_kernel(bcx, is_prefill=True):
        out = lfm2_short_conv_prefill_torch_ref(bcx, prior, conv_weight)
        return out["y"], out["bx"]

    y, bx = wrap_nki(_short_conv_prefill_kernel)[get_logical_nc_config()](
        bcx=bcx.contiguous(),
        prior=prior.to(bcx.dtype).contiguous(),
        conv_weight=conv_weight.contiguous(),
    )
    return y, bx


def short_conv_decode(
    bcx: torch.Tensor,
    prior: torch.Tensor,
    conv_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated causal short convolution for one decode token of each sequence.

    Args:
        bcx: ``[N, 3 * C]`` in-projection output in the order ``B | C | x``.
        prior: ``[K - 1, N, C]``. ``prior[j]`` holds the ``B * x`` value of
            position ``p - (K - 1) + j`` for a sequence at position ``p``.
        conv_weight: ``[C, K]`` depthwise convolution weight.

    Returns:
        ``(y, bx)``, both ``[N, C]`` (token-major).

    Example:
        >>> import torch
        >>> y, bx = short_conv_decode(
        ...     torch.ones(3, 6), torch.zeros(2, 3, 2), torch.ones(2, 3)
        ... )
        >>> y.shape
        torch.Size([3, 2])
    """
    num_seqs, three_c = bcx.shape
    taps = conv_weight.shape[-1]
    assert tuple(prior.shape) == (taps - 1, num_seqs, three_c // 3), (
        f"prior {tuple(prior.shape)} is not ({taps - 1}, {num_seqs}, {three_c // 3})."
    )
    if not can_use_short_conv_kernel(bcx, is_prefill=False):
        out = lfm2_short_conv_decode_torch_ref(bcx, prior, conv_weight)
        return out["y"], out["bx"]

    y, bx = wrap_nki(_short_conv_decode_kernel)[get_logical_nc_config()](
        bcx=bcx.contiguous(),
        prior=prior.to(bcx.dtype).contiguous(),
        conv_weight=conv_weight.contiguous(),
    )
    return y, bx
