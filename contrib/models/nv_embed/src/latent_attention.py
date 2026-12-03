# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Latent cross attention of the NV-Embed head: NKI kernel or torch reference.

The latent head shards each attention head along the head dimension, so one
rank computes only partial scores. The attention has two calls:

1. ``latent_attn_scores`` gives the partial float32 scores of the local slice.
   The caller sums them across the tensor-parallel group.
2. ``latent_attn_softmax_pv`` gives ``softmax(scale * scores) @ v`` for the
   local slice of ``v``.

Each function runs the kernel in ``kernels/latent_attn.py`` when the shapes and
dtypes allow it, and the torch reference of that file otherwise.
"""

import torch

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.latent_attn import (
    latent_attn_scores as _latent_attn_scores_kernel,
)
from .kernels.latent_attn import (
    latent_attn_scores_torch,
    latent_attn_softmax_pv_torch,
)
from .kernels.latent_attn import (
    latent_attn_softmax_pv as _latent_attn_softmax_pv_kernel,
)

# Partition-dim tile height of both kernels.
_P_MAX = 128

# Largest float32 free dimension of one PSUM bank.
_PSUM_FMAX = 512


def _grid() -> int:
    """Return the launch grid. It must match the LNC that the graph compiles at."""
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


def can_use_latent_scores_kernel(q: torch.Tensor, k_t: torch.Tensor) -> bool:
    """Report if ``latent_attn_scores`` can use the NKI kernel.

    Args:
        q: Query tensor of shape ``[N, T, D]``.
        k_t: Key tensor of shape ``[N, D, S]``.

    Returns:
        True if the kernel accepts the shapes and the dtypes.

    Example:
        >>> q = torch.randn(8, 128, 256, dtype=torch.float16)
        >>> k_t = torch.randn(8, 256, 512, dtype=torch.float16)
        >>> can_use_latent_scores_kernel(q, k_t)  # False on CPU
        False
    """
    if not can_run_kernel(q):
        return False
    if q.dim() != 3 or k_t.dim() != 3:
        return False
    num_heads, num_tokens, head_dim = q.shape
    if tuple(k_t.shape[:2]) != (num_heads, head_dim):
        return False
    if q.dtype != k_t.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if num_heads % _grid() != 0:
        return False
    if head_dim % _P_MAX != 0 or num_tokens % _P_MAX != 0:
        return False
    num_latents = k_t.shape[2]
    return num_latents % _P_MAX == 0 and num_latents <= _PSUM_FMAX


def can_use_latent_softmax_pv_kernel(scores: torch.Tensor, v: torch.Tensor) -> bool:
    """Report if ``latent_attn_softmax_pv`` can use the NKI kernel.

    Args:
        scores: Float32 tensor of shape ``[N, T, S]``.
        v: Value tensor of shape ``[N, S, D]``.

    Returns:
        True if the kernel accepts the shapes and the dtypes.

    Example:
        >>> scores = torch.randn(8, 128, 512)
        >>> v = torch.randn(8, 512, 256, dtype=torch.float16)
        >>> can_use_latent_softmax_pv_kernel(scores, v)  # False on CPU
        False
    """
    if not can_run_kernel(scores):
        return False
    if scores.dim() != 3 or v.dim() != 3:
        return False
    num_heads, num_tokens, num_latents = scores.shape
    if tuple(v.shape[:2]) != (num_heads, num_latents):
        return False
    if scores.dtype != torch.float32 or v.dtype not in (torch.float16, torch.bfloat16):
        return False
    if num_heads % _grid() != 0:
        return False
    if num_tokens % _P_MAX != 0:
        return False
    if num_latents % _P_MAX != 0 or num_latents > _PSUM_FMAX:
        return False
    return v.shape[2] <= _PSUM_FMAX


def latent_attn_scores(q: torch.Tensor, k_t: torch.Tensor) -> torch.Tensor:
    """Compute the partial float32 scores ``q @ k^T`` of the local head slice.

    Args:
        q: Query tensor of shape ``[N, T, D]``.
        k_t: Key tensor of shape ``[N, D, S]``. The model keeps the keys in this
            layout, because they are constant after the weight load.

    Returns:
        Float32 tensor of shape ``[N, T, S]``. Sum it across the ranks that
        share the head dimension before ``latent_attn_softmax_pv``.

    Example:
        >>> q = torch.randn(8, 128, 256, dtype=torch.float16)
        >>> k_t = torch.randn(8, 256, 512, dtype=torch.float16)
        >>> latent_attn_scores(q, k_t).shape
        torch.Size([8, 128, 512])
    """
    if not can_use_latent_scores_kernel(q, k_t):
        return latent_attn_scores_torch(q.transpose(1, 2), k_t)
    # The kernel loads the contraction axis onto the partitions, so it needs D before T.
    q_t = q.transpose(1, 2).contiguous()
    return wrap_nki(_latent_attn_scores_kernel)[_grid()](q_t=q_t, k_t=k_t)


def latent_attn_softmax_pv(
    scores: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Compute ``softmax(scale * scores) @ v`` over the latent axis.

    Args:
        scores: Float32 tensor of shape ``[N, T, S]`` that holds the full scores.
        v: Value tensor of shape ``[N, S, D]``.
        scale: Softmax scale.

    Returns:
        Tensor of shape ``[N, T, D]``, with the same dtype as ``v``.

    Example:
        >>> scores = torch.randn(8, 128, 512)
        >>> v = torch.randn(8, 512, 256, dtype=torch.float16)
        >>> latent_attn_softmax_pv(scores, v, 4096**-0.5).shape
        torch.Size([8, 128, 256])
    """
    if not can_use_latent_softmax_pv_kernel(scores, v):
        return latent_attn_softmax_pv_torch(scores, v, scale)
    return wrap_nki(_latent_attn_softmax_pv_kernel)[_grid()](
        scores=scores, v=v, scale=float(scale)
    )
