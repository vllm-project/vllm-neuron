# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP32 RMSNorm for the torch path of the decode MLP.

Adapted from ``_torch_rms_norm`` in ``vllm_neuron/functional/mlp.py``.

``NF.mlp`` folds the post-attention RMSNorm into the NKI kernel on Neuron. When
the kernel cannot run (CPU mode), its torch path normalizes in the input dtype,
which in BF16 differs from HF's FP32 ``Qwen3RMSNorm``. The decode MLP then
calls this copy first, which computes in FP32 and casts back.
"""

import torch
from torch import Tensor


def rms_norm_fp32(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm over the last dimension, computed in FP32.

    Args:
        x: ``[T, H]`` activations.
        weight: ``[H]`` or ``[1, H]`` gamma.
        eps: Variance epsilon.

    Returns:
        ``[T, H]`` in the dtype of ``x``.

    Example:
        >>> out = rms_norm_fp32(torch.ones(2, 4, dtype=torch.bfloat16), torch.ones(4), 1e-6)
        >>> out.dtype
        torch.bfloat16
    """
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + eps)
    x_normed = x_normed * weight.to(torch.float32)
    return x_normed.to(input_dtype)
