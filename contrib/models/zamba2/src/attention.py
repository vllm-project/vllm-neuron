# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Causal prefill attention for a head dimension above 128.

``vllm_neuron.functional.flash_attention`` sends a head dimension above 128 to
its torch path. The nkilib ``attention_cte`` kernel itself tiles the head
dimension in 128-row tiles up to 512. ``causal_prefill_attention`` calls the
kernel for such a head dimension (Zamba2 pads its 224-dim heads to 256), with
the arguments that ``flash_attention`` passes for causal attention without a
prior context, and uses ``flash_attention`` (its torch path) when the kernel
cannot run.
"""

import nki
import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.attention.attention_cte import attention_cte
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The head-dimension tile and the head-dimension limit of attention_cte, and
# the largest batch (heads) that flash_attention sends to the kernel.
HEAD_DIM_TILE = 128
MAX_HEAD_DIM = 512
MAX_BATCH = 512

_jitted_attention_cte = nki.jit()(attention_cte)


def can_use_wide_head_kernel(v: Tensor) -> bool:
    """Return True if the kernel runs for ``v`` of the shape ``[B, S, D]``.

    Example:
        >>> can_use_wide_head_kernel(torch.zeros(4, 128, 256))  # CPU tensor
        False
    """
    if not can_run_kernel(v):
        return False
    batch, _, head_dim = v.shape
    return (
        batch <= MAX_BATCH
        and head_dim <= MAX_HEAD_DIM
        and head_dim % HEAD_DIM_TILE == 0
    )


def causal_prefill_attention(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Run causal self-attention over one prefill sequence.

    Args:
        q: ``[Nh, D, T]`` queries (the ``tp_q=False`` layout).
        k: ``[Nkv, D, T]`` keys.
        v: ``[Nkv, T, D]`` values.
        scale: Softmax scale.

    Returns:
        ``[Nh, D, T]`` attention output (the ``tp_out=True`` layout).

    Example:
        >>> q = torch.randn(2, 256, 8)
        >>> k = torch.randn(2, 256, 8)
        >>> v = torch.randn(2, 8, 256)
        >>> causal_prefill_attention(q, k, v, 0.1).shape
        torch.Size([2, 256, 8])
    """
    if not can_use_wide_head_kernel(v):
        return NF.flash_attention(q, k, v, scale=scale, tp_q=False, tp_out=True)
    return wrap_nki(_jitted_attention_cte)[get_logical_nc_config()](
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
