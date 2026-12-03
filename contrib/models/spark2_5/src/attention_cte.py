# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill flash attention for head dimension 256.

Adapted from ``flash_attention`` and ``_can_use_flash_attention_kernel`` in
``vllm_neuron/functional/attention/attention_cte.py``. The plugin wrapper sends
a head dimension above 128 to its torch fallback. The installed nkilib
``attention_cte`` kernel accepts a head dimension up to its ``_MAX_HEAD_DIM``
(512), so this wrapper reads the limit from the kernel module and calls the
kernel for the 256-wide heads of Spark2.5. Off a NeuronCore, or for a shape
outside the kernel limits, it calls ``NF.flash_attention``, which then runs
its torch fallback.
"""

import importlib

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_cte import (
    MAX_BS,
    MAX_SEQLEN,
    jitted_attention_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The head dimension limit of the installed attention_cte kernel. A kernel
# module without the constant accepts 128 only.
KERNEL_MAX_HEAD_DIM = getattr(
    importlib.import_module("nkilib.core.attention.attention_cte"),
    "_MAX_HEAD_DIM",
    128,
)


def can_use_kernel(v: Tensor) -> bool:
    """Return True when the attention_cte kernel accepts ``v`` ``[B, S, D]``.

    Example:
        >>> can_use_kernel(torch.zeros(2, 16, 256))  # CPU tensor
        False
    """
    if not can_run_kernel(v):
        return False
    B, S, D = v.shape
    return B <= MAX_BS and S <= MAX_SEQLEN and D <= KERNEL_MAX_HEAD_DIM


def prefill_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
    sliding_window: int | None,
) -> Tensor:
    """Causal attention with native GQA, output ``[B, D, S_q]``.

    Args:
        q: ``[B, D, S_q]`` (``tp_q=False``).
        k: ``[B_kv, D, S_k]`` (``tp_k=False``).
        v: ``[B_kv, S_k, D]``.
        scale: The softmax scale.
        sliding_window: The window of a sliding layer, or None for full
            attention. Key ``j`` is masked for query ``i`` when
            ``i - j >= sliding_window``.

    Returns:
        The attention output ``[B, D, S_q]`` (``tp_out=True``).
    """
    if not can_use_kernel(v):
        return NF.flash_attention(
            q,
            k,
            v,
            scale=scale,
            sliding_window=sliding_window,
            tp_q=False,
            tp_out=True,
        )

    # The kernel requires scale 1.0 with a sliding window, so the query
    # carries the scale, as in the plugin wrapper.
    q = q * scale
    wrapped_attention_cte = wrap_nki(jitted_attention_cte)
    return wrapped_attention_cte[get_logical_nc_config()](
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        k_prior=None,
        v_prior=None,
        prior_used_len=None,
        sink=None,
        sliding_window=sliding_window or 0,
        tp_q=False,
        tp_k=False,
        tp_out=True,
        cache_softmax=False,
        softmax_dtype=torch.float32,
        cp_offset=None,
        global_cp_deg=None,
        cp_strided_q_slicing=False,
        bound_min=None,
        bound_max=None,
        allow_vector_exp=True,
    )
