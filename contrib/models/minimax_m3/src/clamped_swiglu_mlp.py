# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Clamped SwiGLU MLP of one tensor-parallel rank: the kernel dispatch and its torch fallback.

The dense MLP and the shared expert of MiniMax-M3 compute

    out = ((clamp(x @ up_w, -up_limit, up_limit) + 1)
           * swish(min(x @ gate_w, gate_limit))) @ down_w

with swish(g) = g * sigmoid(1.702 * g). The plugin's ``vllm_neuron.functional.mlp``
has no prefill path for a gate or up clamp, and its torch fallback ignores the
clamps, so this module runs the NKI kernel in ``kernels/clamped_swiglu_mlp.py``
in both phases. The kernel gives the fp32 PSUM value of the down projection.
The kernel shards T across the cores of the logical NeuronCore. When the kernel
cannot run (CPU mode, or ``VLLM_NEURON_DISABLE_NKI_KERNELS``), the torch
implementation below computes the same math with the precision of the kernel.
"""

import torch

# The kernel keeps the weights of one rank in SBUF. These are its limits.
_PMAX = 128
_MAX_INTERMEDIATE = 512
# The sigmoid scale of the Swish activation (gelu_apprx_sigmoid).
_SWISH_ALPHA = 1.702


def can_use_clamped_swiglu_mlp_kernel(
    hidden: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
) -> bool:
    """Return True when :func:`clamped_swiglu_mlp` runs the NKI kernel.

    The check calls ``can_run_kernel`` first, so
    ``VLLM_NEURON_DISABLE_NKI_KERNELS`` disables the kernel. The kernel then
    needs a 2-D bf16 activation, bf16 weights, an H that is a multiple of 128,
    and an intermediate size of 512 or less.

    Args:
        hidden: [T, H] activation.
        gate_w: [H, I] gate weight.
        up_w: [H, I] up weight.
        down_w: [I, H] down weight.

    Returns:
        True if the kernel runs, False if the torch implementation runs.

    Example:
        >>> import torch
        >>> x = torch.zeros(4, 256, dtype=torch.bfloat16)
        >>> w = torch.zeros(256, 64, dtype=torch.bfloat16)
        >>> can_use_clamped_swiglu_mlp_kernel(x, w, w, w.T)  # CPU tensors
        False
    """
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    if not can_run_kernel(hidden):
        return False
    if hidden.dim() != 2 or gate_w.dim() != 2:
        return False
    t, h = hidden.shape
    inter = gate_w.shape[1]
    if t == 0 or h % _PMAX != 0 or not 0 < inter <= _MAX_INTERMEDIATE:
        return False
    if tuple(gate_w.shape) != (h, inter) or tuple(up_w.shape) != (h, inter):
        return False
    if tuple(down_w.shape) != (inter, h):
        return False
    return all(w.dtype == torch.bfloat16 for w in (hidden, gate_w, up_w, down_w))


def clamped_swiglu_mlp(
    hidden: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    gate_limit: float,
    up_limit: float,
) -> torch.Tensor:
    """Compute the clamped SwiGLU MLP of one rank. Return an fp32 partial.

    The caller adds the fp32 partials of the ranks in the TP collective and
    rounds the sum to the activation dtype.

    Args:
        hidden: [T, H] bf16 activation.
        gate_w: [H, I] bf16 gate weight.
        up_w: [H, I] bf16 up weight.
        down_w: [I, H] bf16 down weight.
        gate_limit: Upper clamp limit of the gate projection.
        up_limit: Absolute clamp limit of the up projection.

    Returns:
        [T, H] fp32 partial output of this rank.

    Example:
        >>> import torch
        >>> x = torch.randn(4, 256, dtype=torch.bfloat16)
        >>> g = torch.randn(256, 64, dtype=torch.bfloat16)
        >>> u = torch.randn(256, 64, dtype=torch.bfloat16)
        >>> d = torch.randn(64, 256, dtype=torch.bfloat16)
        >>> clamped_swiglu_mlp(x, g, u, d, 7.0, 7.0).dtype
        torch.float32
    """
    if not can_use_clamped_swiglu_mlp_kernel(hidden, gate_w, up_w, down_w):
        return _torch_impl(hidden, gate_w, up_w, down_w, gate_limit, up_limit)

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .kernels.clamped_swiglu_mlp import clamped_swiglu_mlp as _kernel

    # wrap_nki(...)[N] selects the LNC degree (the grid size). The grid must
    # agree with the LNC of the graph. The kernel shards T across the grid.
    out = wrap_nki(_kernel)[get_logical_nc_config()](
        hidden=hidden,
        gate_w=gate_w,
        up_w=up_w,
        down_w=down_w,
        gate_limit=float(gate_limit),
        up_limit=float(up_limit),
    )
    return out[0] if isinstance(out, (list, tuple)) else out


def _torch_impl(
    hidden: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    gate_limit: float,
    up_limit: float,
) -> torch.Tensor:
    """Compute the kernel math in torch, with the precision of the kernel.

    The projections accumulate in fp32. The activation is fp32, and the
    function rounds it to the weight dtype before the down projection.
    """
    x = hidden.float()
    gate = (x @ gate_w.float()).clamp(max=gate_limit)
    up = (x @ up_w.float()).clamp(min=-up_limit, max=up_limit)
    act = (up + 1.0) * (gate * torch.sigmoid(_SWISH_ALPHA * gate))
    return act.to(down_w.dtype).float() @ down_w.float()
