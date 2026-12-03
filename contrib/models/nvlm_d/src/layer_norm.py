# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PyTorch LayerNorm with FP32 statistics for the ``mlp1`` projector off device.

Adapted from ``_torch_layer_norm`` in ``vllm_neuron/functional/mlp.py`` of vLLM
Neuron 0.32.0.1.3.0, which computes the statistics in the input dtype. This
copy computes them in FP32, as ``torch.nn.functional.layer_norm`` does for a
BF16 input. The projector calls it only when the NKI MLP kernel cannot run
(for example in CPU mode); on a Neuron device the kernel runs the LayerNorm.
"""

from __future__ import annotations

import torch
from torch import Tensor


def torch_layer_norm(
    x: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float
) -> Tensor:
    """LayerNorm over the last dim with FP32 statistics and affine step.

    Args:
        x: ``[T, H]``.
        weight: ``[1, H]`` or None.
        bias: ``[1, H]`` or None.
        eps: The variance epsilon.

    Returns:
        ``[T, H]`` in the dtype of ``x``.

    Example:
        >>> x = torch.randn(4, 64, dtype=torch.bfloat16)
        >>> w = torch.ones(1, 64, dtype=torch.bfloat16)
        >>> torch_layer_norm(x, w, None, 1e-6).dtype
        torch.bfloat16
    """
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    variance = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    x_normed = (xf - mean) * torch.rsqrt(variance + eps)
    if weight is not None:
        x_normed = x_normed * weight.float()
    if bias is not None:
        x_normed = x_normed + bias.float()
    return x_normed.to(x.dtype)
