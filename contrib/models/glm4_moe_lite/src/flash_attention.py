# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill flash attention for a head dim above 128, adapted from ``NF.flash_attention``.

Adapted from ``flash_attention`` in ``vllm_neuron/functional/attention/attention_cte.py``
of vLLM Neuron 0.32.0.1.3.0. That function sends a head dim above 128 to its
PyTorch fallback. The nkilib ``attention_cte`` kernel tiles the head dim in
128-wide tiles up to 512, so this function sends a head dim of 256 (the MLA
head of this model) to the kernel. Everything else goes to
``NF.flash_attention`` unchanged.
"""

import torch
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_cte import jitted_attention_cte
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# Kernel constraints of nkilib attention_cte (the same values as attention_cte.py).
MAX_BS = 512
MAX_SEQLEN = 131072
# The kernel tiles a head dim larger than 128 into 128-wide tiles, up to 512.
D_TILE_SIZE = 128
MAX_HEAD_DIM = 512


def can_use_d_tiled_kernel(v: Tensor) -> bool:
    """Return True when the nkilib kernel takes ``v`` with a head dim above 128.

    ``v`` is ``[B, S, D]``. The kernel takes a head dim of 128 or less, or a
    multiple of 128 up to 512.

    Example:
        >>> can_use_d_tiled_kernel(torch.zeros(5, 16, 256))  # CPU, no simulator
        False
    """
    if not can_run_kernel(v):
        return False
    batch, seq_len, head_dim = v.shape
    if batch > MAX_BS or seq_len > MAX_SEQLEN:
        return False
    if head_dim <= D_TILE_SIZE:
        return False
    return head_dim % D_TILE_SIZE == 0 and head_dim <= MAX_HEAD_DIM


def flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
) -> Tensor:
    """Causal attention over the prefill tokens, ``softmax(scale * Q K^T) V``.

    Args:
        q: ``[B, S, D]`` query (B folds the heads).
        k: ``[B, S, D]`` key.
        v: ``[B, S, D]`` value.
        scale: Softmax scale.

    Returns:
        ``[B, S, D]`` attention output in the dtype of ``q``.

    Example:
        >>> q = torch.randn(2, 8, 256)
        >>> tuple(flash_attention(q, q, q, 256**-0.5).shape)
        (2, 8, 256)
    """
    if can_use_d_tiled_kernel(v):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        # The arguments of the kernel call in NF.flash_attention for causal
        # attention without a prior, a sink, a window or context parallelism:
        # scale Q, then run the kernel with a scale of 1.0 and an FP32 softmax.
        wrapped_attention_cte = wrap_nki(jitted_attention_cte)
        return wrapped_attention_cte[get_logical_nc_config()](
            q=q * scale,
            k=k,
            v=v,
            scale=1.0,
            causal_mask=True,
            k_prior=None,
            v_prior=None,
            prior_used_len=None,
            sink=None,
            sliding_window=0,
            tp_q=True,
            tp_k=True,
            tp_out=False,
            cache_softmax=False,
            softmax_dtype=torch.float32,
            cp_offset=None,
            global_cp_deg=None,
            cp_strided_q_slicing=False,
            bound_min=None,
            bound_max=None,
            allow_vector_exp=True,
        )
    return NF.flash_attention(
        q, k, v, scale=scale, causal_mask=True, tp_q=True, tp_k=True
    )
