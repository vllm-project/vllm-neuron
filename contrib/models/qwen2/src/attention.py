# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Single-step causal prefill attention with the softmax scale on the FP32 scores.

``NF.flash_attention`` (``vllm_neuron/functional/attention/attention_cte.py``)
multiplies Q by the softmax scale in Q's dtype (BF16), then runs the
``attention_cte`` kernel with ``scale=1.0``. Qwen2's scale ``1 / sqrt(128)`` is
not a power of two, so that multiply rounds every Q element once more than the
HF model does: HF's SDPA multiplies the FP32 ``Q @ K^T`` scores by the scale.
Qwen2's Q and K projections have large biases, which make the scores large,
so the extra rounding of Q is a visible part of the attention error.

``causal_flash_attention`` gives the scale to the kernel instead. For causal
attention with no sliding window, no prior KV and no context parallelism, the
kernel multiplies the FP32 ``Q @ K^T`` result by a scale that is not a power
of two when it reads the scores out of PSUM. The kernel call is the one of
``NF.flash_attention``, adapted to pass ``q`` unscaled and the scale itself.
When the kernel cannot run (CPU mode, or a shape outside the kernel limits),
``NF.flash_attention`` runs its torch fallback.

The segmented-prefill kernel (``NF.segmented_attention``) and the decode
kernel (``NF.attention_decode``) apply the scale inside the kernel, and this
folder does not change them.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_cte import (
    _can_use_flash_attention_kernel,
    jitted_attention_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config

_attention_cte = wrap_nki(jitted_attention_cte)


def causal_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    tp_q: bool,
    tp_out: bool,
) -> torch.Tensor:
    """Causal self-attention of one prefill step, without prior KV.

    Takes the arguments and layouts of ``NF.flash_attention`` (``q`` in the
    layout that ``tp_q`` selects, ``k`` as ``[heads, d_head, T]``
    (``tp_k=False``), ``v`` as ``[heads, T, d_head]``) and returns the same
    output. The kernel applies ``scale`` to the FP32 scores, so Q is not
    rounded again after the scaling.
    """
    if not _can_use_flash_attention_kernel(v=v):
        return NF.flash_attention(q, k, v, scale=scale, tp_q=tp_q, tp_out=tp_out)
    return _attention_cte[get_logical_nc_config()](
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
