# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill flash attention with the softmax scale in the kernel, adapted from ``flash_attention`` of ``vllm_neuron/functional/attention/attention_cte.py`` (0.32.0.1.3.0).

The shared ``NF.flash_attention`` multiplies Q by the softmax scale in the
input dtype (BF16) and calls the ``attention_cte`` kernel with scale 1.0,
because the kernel needs scale 1.0 for a sliding window, prefix caching or
context parallelism. The prefill of this decoder uses none of them, so this
function gives the scale (``head_dim ** -0.5``, which is not a power of two)
to the kernel instead. The kernel applies it to the FP32 scores, and the BF16
rounding of ``q * scale`` goes away. It covers only that call: causal, full
attention, no sink, no prefix, no context parallelism. When the kernel cannot
run the call (CPU mode without the NKI simulator, or a shape outside the
kernel limits), it falls back to ``NF.flash_attention``, whose torch path
applies the scale to the scores too.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_cte import (
    MAX_BS,
    MAX_HEAD_DIM,
    MAX_SEQLEN,
    jitted_attention_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel


def can_use_kernel(v: Tensor) -> bool:
    """Whether the ``attention_cte`` kernel can run a call with this V.

    The checks are those of ``_can_use_flash_attention_kernel`` in
    ``vllm_neuron/functional/attention/attention_cte.py``: the kernels can run
    on the device of ``v``, and the batch, the sequence length and the head
    dimension are within the kernel limits.

    Args:
        v: The value tensor, ``[B, S, D]``.

    Example:
        >>> # A CPU tensor in CPU mode, outside the NKI simulator.
        >>> can_use_kernel(torch.zeros(4, 16, 128, dtype=torch.bfloat16))
        False
    """
    if not can_run_kernel(v):
        return False
    batch, seq_len, head_dim = v.shape
    return batch <= MAX_BS and seq_len <= MAX_SEQLEN and head_dim <= MAX_HEAD_DIM


def causal_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
    *,
    tp_q: bool = True,
    tp_out: bool = False,
) -> Tensor:
    """Causal attention ``softmax(scale * Q @ K^T + mask) @ V`` with the scale in the kernel.

    Args:
        q: Query, ``[B, S, D]`` with ``tp_q=True`` or ``[B, D, S]`` with
            ``tp_q=False``.
        k: Key, ``[B_kv, D, S]``.
        v: Value, ``[B_kv, S, D]``.
        scale: Softmax scale.
        tp_q: Whether Q is ``[B, S, D]``.
        tp_out: Whether the output is ``[B, D, S]`` (else ``[B, S, D]``).

    Returns:
        The attention output in the layout that ``tp_out`` selects.

    Example:
        >>> q = torch.randn(4, 128, 16)  # [B, D, S]
        >>> k = torch.randn(4, 128, 16)  # [B, D, S]
        >>> v = torch.randn(4, 16, 128)  # [B, S, D]
        >>> causal_flash_attention(q, k, v, 128**-0.5, tp_q=False, tp_out=True).shape
        torch.Size([4, 128, 16])
    """
    if not can_use_kernel(v):
        return NF.flash_attention(
            q, k, v, scale=scale, causal_mask=True, tp_q=tp_q, tp_out=tp_out
        )

    wrapped_attention_cte = wrap_nki(jitted_attention_cte)
    return wrapped_attention_cte[get_logical_nc_config()](
        q=q,
        k=k,
        v=v,
        scale=scale,
        causal_mask=True,
        k_prior=None,
        v_prior=None,
        prior_used_len=None,
        sink=None,
        sliding_window=0,
        tp_q=tp_q,
        tp_k=False,
        tp_out=tp_out,
        cache_softmax=False,
        softmax_dtype=torch.float32,
        cp_offset=None,
        global_cp_deg=None,
        cp_strided_q_slicing=False,
        bound_min=None,
        bound_max=None,
        allow_vector_exp=True,
    )
