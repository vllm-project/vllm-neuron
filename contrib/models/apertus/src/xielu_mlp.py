# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Non-gated xIELU MLP for one tensor-parallel rank.

vLLM Neuron 0.32.0.1.3.0 has no xIELU activation (the ``ActFnType`` of the
shared MLP kernel has no such entry), so this folder has its own MLP.

Computes ``xielu(x @ up_w) @ down_w`` and returns the FP32 partial sum of the
rank. The caller reduces the partial sums across the ranks in FP32 and casts to
the model dtype one time.

The main path is the NKI kernel in ``kernels/xielu_mlp.py``. The torch
fallback applies on the CPU (unless the NKI simulator is on), when the NKI
kernels are disabled, and for a shape or dtype that is outside the kernel
envelope.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.xielu_mlp import _MAX_H, _MAX_I, _NUM_PARAMS, _P
from .kernels.xielu_mlp import xielu_mlp as _xielu_mlp_kernel

__all__ = ["xielu_mlp", "xielu_transformed_params"]


def kernel_refusal_reason(x: Tensor, up_w: Tensor, down_w: Tensor) -> str:
    """Return the reason that the kernel cannot run, or ``""`` if it can run.

    The first check is ``can_run_kernel``, so ``VLLM_NEURON_DISABLE_NKI_KERNELS``
    disables this kernel. The kernel takes its launch grid from the process LNC
    degree, so it also runs where only LNC-1 kernels are allowed.

    Args:
        x: ``[T, H]`` activation.
        up_w: ``[H, I]`` up projection shard.
        down_w: ``[I, H]`` down projection shard.

    Returns:
        An empty string when the kernel can run. Otherwise a short reason.

    Example:
        >>> import torch
        >>> x = torch.zeros(2, 128, dtype=torch.bfloat16)
        >>> up = torch.zeros(128, 64, dtype=torch.bfloat16)
        >>> down = torch.zeros(64, 128, dtype=torch.bfloat16)
        >>> kernel_refusal_reason(x, up, down)  # doctest: +SKIP
        'kernels-unavailable'
    """
    if not can_run_kernel(x, is_lnc1_kernel=True):
        return "kernels-unavailable"
    if not (
        x.dtype == torch.bfloat16
        and up_w.dtype == torch.bfloat16
        and down_w.dtype == torch.bfloat16
    ):
        return "dtype"
    if x.dim() != 2 or up_w.dim() != 2 or down_w.dim() != 2:
        return "rank"
    h_size, i_size = up_w.shape
    if x.shape[1] != h_size or tuple(down_w.shape) != (i_size, h_size):
        return "shape-mismatch"
    if h_size % _P != 0 or h_size > _MAX_H:
        return "hidden-size"
    if i_size > _MAX_I:
        return "intermediate-size"
    if h_size % get_logical_nc_config() != 0:
        return "hidden-size"
    return ""


def xielu_transformed_params(
    alpha_p_raw: Tensor, alpha_n_raw: Tensor, beta: Tensor, eps: Tensor
) -> Tensor:
    """Apply the HF xIELU transforms and return the four FP32 scalars.

    The transforms are ``alpha_p = softplus(alpha_p_raw)`` and
    ``alpha_n = beta + softplus(alpha_n_raw)``.

    Args:
        alpha_p_raw: Raw positive-branch scalar with one element.
        alpha_n_raw: Raw negative-branch scalar with one element.
        beta: Linear scalar with one element.
        eps: Clamp scalar of the negative branch with one element.

    Returns:
        FP32 ``[4]`` tensor in the order (alpha_p, alpha_n, beta, eps).

    Example:
        >>> import torch
        >>> one = torch.ones(1)
        >>> xielu_transformed_params(one, one, one, -one).shape
        torch.Size([4])
    """
    beta32 = beta.reshape(1).float()
    alpha_p = F.softplus(alpha_p_raw.reshape(1).float())
    alpha_n = beta32 + F.softplus(alpha_n_raw.reshape(1).float())
    return torch.cat([alpha_p, alpha_n, beta32, eps.reshape(1).float()])


def xielu_mlp(
    x: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    alpha_p_raw: Tensor,
    alpha_n_raw: Tensor,
    beta: Tensor,
    eps: Tensor,
) -> Tensor:
    """Compute the non-gated xIELU MLP of one rank. Return an FP32 partial sum.

    Args:
        x: ``[..., H]`` activation. The function flattens the leading dims.
        up_w: ``[H, I]`` up projection shard.
        down_w: ``[I, H]`` down projection shard.
        alpha_p_raw: Raw checkpoint scalar ``alpha_p`` with one element.
        alpha_n_raw: Raw checkpoint scalar ``alpha_n`` with one element.
        beta: Checkpoint scalar ``beta`` with one element.
        eps: Checkpoint scalar ``eps`` with one element.

    Returns:
        FP32 tensor with the shape of ``x``. The caller does the TP reduction.

    Example:
        >>> import torch
        >>> x = torch.randn(4, 128, dtype=torch.bfloat16)
        >>> up = torch.randn(128, 64, dtype=torch.bfloat16)
        >>> down = torch.randn(64, 128, dtype=torch.bfloat16)
        >>> s = torch.ones(1)
        >>> xielu_mlp(x, up, down, s, s, 0.5 * s, -1e-6 * s).dtype
        torch.float32
    """
    lead_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    h_size = x2d.shape[1]
    params = xielu_transformed_params(alpha_p_raw, alpha_n_raw, beta, eps)

    if kernel_refusal_reason(x2d, up_w, down_w):
        out = _torch_impl(x2d, up_w, down_w, params)
        return out.reshape(*lead_shape, h_size)

    # The kernel reads each scalar as a per-partition column, so give each of
    # the 128 partitions one copy of the four scalars.
    params_tile = params.reshape(1, _NUM_PARAMS).expand(_P, _NUM_PARAMS).contiguous()

    # wrap_nki(...)[N] selects the LNC grid. The grid must match the LNC of the
    # graph, else neuronx-cc rejects the kernel.
    result = wrap_nki(_xielu_mlp_kernel)[get_logical_nc_config()](
        x=x2d.contiguous(),
        up_w=up_w,
        down_w=down_w,
        params=params_tile,
    )
    out = result[0] if isinstance(result, (tuple, list)) else result
    return out.reshape(*lead_shape, h_size)


def _torch_impl(x: Tensor, up_w: Tensor, down_w: Tensor, params: Tensor) -> Tensor:
    """Torch fallback with the HF xIELU math. Return an FP32 ``[T, H]`` result.

    The up projection uses the input dtype, as the HF BF16 module does. xIELU
    and the down projection use FP32.

    Args:
        x: ``[T, H]`` activation.
        up_w: ``[H, I]`` up projection shard.
        down_w: ``[I, H]`` down projection shard.
        params: FP32 ``[4]`` transformed scalars (alpha_p, alpha_n, beta, eps).

    Returns:
        FP32 ``[T, H]`` partial sum.

    Example:
        >>> # out = _torch_impl(x, up_w, down_w, params)
    """
    alpha_p, alpha_n, beta, eps = (params[i] for i in range(_NUM_PARAMS))
    h = torch.matmul(x.to(up_w.dtype), up_w).float()
    y = torch.where(
        h > 0,
        alpha_p * h * h + beta * h,
        (torch.expm1(torch.minimum(h, eps)) - h) * alpha_n + beta * h,
    )
    return torch.matmul(y, down_w.float())
