# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill attention with the nkilib ``attention_cte`` kernel at head_dim 256.

Adapted from ``_can_use_flash_attention_kernel`` and the kernel branch of
``flash_attention`` in ``vllm_neuron/functional/attention/attention_cte.py``.
That predicate accepts a head dimension up to 128, so ``NF.flash_attention``
runs its PyTorch path for the 256-dim heads of this model. The nkilib kernel
accepts a head dimension up to 512 (``_MAX_HEAD_DIM`` in
``nkilib/core/attention/attention_cte.py``). This copy checks the kernel
limit and calls the plugin's jitted kernel with the arguments of the
plugin's kernel branch.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron.functional.attention.attention_cte import (
    MAX_BS,
    MAX_SEQLEN,
    jitted_attention_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

#: The head-dim limit of the nkilib attention_cte kernel.
MAX_HEAD_DIM = 512


def can_use_attention_cte(v: Tensor) -> bool:
    """Return True when the attention_cte kernel can run for ``v`` [B, S, D].

    Example:
        >>> can_use_attention_cte(torch.zeros(1, 16, 256))  # CPU tensor
        False
    """
    if not can_run_kernel(v):
        return False
    batch, seq, dim = v.shape
    return batch <= MAX_BS and seq <= MAX_SEQLEN and dim <= MAX_HEAD_DIM


def attention_cte(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
    k_prior: Tensor | None = None,
    v_prior: Tensor | None = None,
    prior_used_len: Tensor | None = None,
) -> Tensor:
    """Run causal attention with the kernel. Call it when the predicate holds.

    Args:
        q: [B, S_q, D] queries.
        k: [B_kv, D, S_k] keys.
        v: [B_kv, S_k, D] values.
        scale: The softmax scale. The kernel gets ``q * scale`` and scale 1.
        k_prior: [B_kv, D, S_prior] cached keys, or None.
        v_prior: [B_kv, S_prior, D] cached values, or None.
        prior_used_len: [1] fp32 count of the valid prior tokens, or None.

    Returns:
        The output [B, S_q, D].

    Example:
        >>> out = attention_cte(q, k, v, 256**-0.5)  # doctest: +SKIP
    """
    return wrap_nki(jitted_attention_cte)[get_logical_nc_config()](
        q=q * scale,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        k_prior=k_prior,
        v_prior=v_prior,
        prior_used_len=prior_used_len,
        sink=None,
        sliding_window=0,
        tp_q=True,
        tp_k=False,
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
