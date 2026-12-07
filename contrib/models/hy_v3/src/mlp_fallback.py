# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU-mode SiLU MLP with a wide down-projection output, adapted from ``_torch_mlp_impl`` in ``vllm_neuron/functional/mlp.py``.

The plugin fallback rounds the down projection to the input dtype. Under TP,
each rank then rounds its partial sum before the reduction. This copy keeps
the no-norm, no-bias SiLU case of that fallback and adds ``output_dtype``, so
that a TP caller in CPU mode can reduce float32 partial sums. On Neuron the
model calls ``vllm_neuron.functional.mlp`` instead (see ``HYV3MLP.forward``).
"""

import torch
from torch import nn


def silu_mlp_torch(
    hidden: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``(silu(hidden @ gate_w) * (hidden @ up_w)) @ down_w``.

    Args:
        hidden: ``[T, H]``.
        gate_w: ``[H, I]``.
        up_w: ``[H, I]``.
        down_w: ``[I, H]``.
        output_dtype: The dtype of the down projection and of the output. When
            ``None``, the input dtype.

    Returns:
        ``[T, H]`` in ``output_dtype``.

    Example:
        >>> h = torch.randn(4, 8)
        >>> out = silu_mlp_torch(h, torch.randn(8, 16), torch.randn(8, 16),
        ...                      torch.randn(16, 8), output_dtype=torch.float32)
        >>> out.shape
        torch.Size([4, 8])
    """
    activated = nn.functional.silu(hidden @ gate_w) * (hidden @ up_w)
    if output_dtype is None or output_dtype == activated.dtype:
        return activated @ down_w
    compute_dtype = torch.promote_types(activated.dtype, output_dtype)
    output = activated.to(compute_dtype) @ down_w.to(compute_dtype)
    return output.to(output_dtype)
