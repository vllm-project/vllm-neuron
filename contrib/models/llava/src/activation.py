# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The CLIP vision MLP, with ``_get_activation_fn`` adapted from ``vllm_neuron/functional/mlp.py``.

The vision MLP runs the NKI MLP kernel with ``ActFnType.Swish``, which the
kernel computes as ``x * sigmoid(1.702 * x)``: the ``quick_gelu`` of CLIP.
Where the kernel cannot run (CPU mode, or a shape that the kernel rejects),
``NF.mlp`` takes its torch path, and that path maps ``Swish`` to SiLU. So
``vision_mlp`` runs the torch path of this file instead, which applies the
activation that the kernel applies.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.functional.mlp import _can_use_kernel


def _get_activation_fn(act_fn: ActFnType):
    """Return the torch function of an NKI MLP activation.

    Raises:
        ValueError: If the activation type is unsupported.

    Example:
        >>> fn = _get_activation_fn(ActFnType.Swish)
        >>> fn(torch.tensor([1.0]))
        tensor([0.8458])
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
    ln_weight: Tensor,
    ln_bias: Tensor,
    eps: float,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
) -> Tensor:
    """Run ``fc2(quick_gelu(fc1(layer_norm(hidden))))`` on ``[T, H]``, without the fc2 bias.

    The NKI kernel runs the whole block, the LayerNorm included, with
    ``skip_gate=True`` when it can run the shape. Otherwise the same
    computation runs in torch. The caller adds the fc2 bias after the TP
    reduction.

    Args:
        hidden: ``[T, H]`` input, not normalized.
        ln_weight: ``[H]`` LayerNorm weight.
        ln_bias: ``[H]`` LayerNorm bias.
        eps: LayerNorm epsilon.
        fc1_weight: ``[H, I]`` weight of fc1 (the kernel's up projection).
        fc1_bias: ``[I]`` bias of fc1.
        fc2_weight: ``[I, H]`` weight of fc2 (the kernel's down projection).

    Returns:
        ``[T, H]`` output.

    Example:
        >>> h = torch.randn(4, 8)
        >>> out = vision_mlp(h, torch.ones(8), torch.zeros(8), 1e-5,
        ...                  torch.randn(8, 16), torch.zeros(16), torch.randn(16, 8))
        >>> out.shape
        torch.Size([4, 8])
    """
    up_b = fc1_bias.view(1, -1)
    if _can_use_kernel(hidden, fc1_weight, None, up_b, None):
        # skip_gate=True applies the activation to the up projection. The
        # kernel still reads gate_w for its shape, so give it the up weight.
        return NF.mlp(
            hidden,
            fc1_weight,
            fc1_weight,
            fc2_weight,
            eps=eps,
            ln_w=ln_weight.view(1, -1),
            norm_b=ln_bias.view(1, -1),
            norm_type=NormType.LAYER_NORM,
            skip_gate=True,
            act_fn=ActFnType.Swish,
            up_b=up_b,
        )
    act = _get_activation_fn(ActFnType.Swish)
    x = F.layer_norm(hidden, (hidden.shape[-1],), ln_weight, ln_bias, eps)
    return act(x @ fc1_weight + up_b) @ fc2_weight
