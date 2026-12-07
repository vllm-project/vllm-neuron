# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The CLIP MLP, with ``_get_activation_fn`` adapted from ``vllm_neuron/functional/mlp.py``.

The vision MLP runs the NKI MLP kernel with ``ActFnType.Swish``, which the
kernel computes as ``x * sigmoid(1.702 * x)``: the ``quick_gelu`` of CLIP.
Where the kernel cannot run (CPU mode), ``NF.mlp`` takes its torch path, and
that path maps ``Swish`` to SiLU. ``vision_mlp`` therefore takes the torch path
of this file instead, which applies the activation of the kernel.
"""

from __future__ import annotations

import torch
from torch import Tensor

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.functional.mlp import _can_use_kernel


def _get_activation_fn(act_fn: ActFnType):
    """Return the torch function of an NKI MLP activation.

    Raises:
        ValueError: If the activation type is unsupported.

    Example:
        >>> fn = _get_activation_fn(ActFnType.SiLU)
        >>> fn(torch.tensor([1.0]))
        tensor([0.7311])
    """
    if act_fn == ActFnType.SiLU:
        return torch.nn.functional.silu
    elif act_fn == ActFnType.Swish:
        # The kernel maps Swish to nl.gelu_apprx_sigmoid, x * sigmoid(1.702 * x).
        # This is the quick_gelu of CLIP, not SiLU.
        return lambda x: x * torch.sigmoid(1.702 * x)
    elif act_fn == ActFnType.GELU:
        return torch.nn.functional.gelu
    elif act_fn == ActFnType.GELU_Tanh_Approx:
        return lambda x: torch.nn.functional.gelu(x, approximate="tanh")
    else:
        raise ValueError(f"Unsupported activation function: {act_fn}")


def vision_mlp(
    hidden: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
    fc2_bias: Tensor | None,
) -> Tensor:
    """Run ``fc2(quick_gelu(fc1(hidden)))`` on ``[T, H]``.

    The NKI kernel runs with ``skip_gate=True`` when it can run the shape.
    Otherwise the same computation runs in torch.

    Args:
        hidden: ``[T, H]`` input.
        fc1_weight: ``[H, I]`` weight of fc1 (the kernel's up projection).
        fc1_bias: ``[I]`` bias of fc1.
        fc2_weight: ``[I, H]`` weight of fc2 (the kernel's down projection).
        fc2_bias: ``[H]`` bias of fc2, or None when the caller adds it after
            a TP reduction.

    Returns:
        ``[T, H]`` output.

    Example:
        >>> h = torch.randn(4, 8)
        >>> vision_mlp(h, torch.randn(8, 16), torch.zeros(16), torch.randn(16, 8), None).shape
        torch.Size([4, 8])
    """
    up_b = fc1_bias.view(1, -1)
    down_b = fc2_bias.view(1, -1) if fc2_bias is not None else None
    if _can_use_kernel(hidden, fc1_weight, None, up_b, down_b):
        # skip_gate=True: the kernel ignores the gate weight.
        return NF.mlp(
            hidden,
            fc1_weight,
            fc1_weight,
            fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.Swish,
            up_b=up_b,
            down_b=down_b,
            norm_type=NormType.NO_NORM,
        )
    act = _get_activation_fn(ActFnType.Swish)
    x = act(hidden @ fc1_weight + up_b) @ fc2_weight
    if down_b is not None:
        x = x + down_b
    return x
