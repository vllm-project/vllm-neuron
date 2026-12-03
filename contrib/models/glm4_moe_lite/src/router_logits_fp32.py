# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP32 router logits for a learned MoE router.

This helper is part of this contrib model; vLLM Neuron 0.32.0.1.3.0 does not
ship it. ``NF.router`` adds its bias to the logits. The ``noaux_tc`` router
of this model adds its correction bias only to the selection scores, so it
calls this function for ``FP32(x) @ FP32(w)`` and does the selection on the
``[T, E]`` result. On Neuron the function runs the ``router_logits_fp32`` NKI
kernel in ``kernels/`` with FP32 PSUM accumulation. Without the kernel it runs
the PyTorch reference, in this file.
"""

import torch
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.router_logits_fp32 import MAX_EXPERTS, P_MAX
from .kernels.router_logits_fp32 import (
    router_logits_fp32 as _router_logits_fp32_kernel,
)

__all__ = [
    "router_logits_fp32",
    "router_logits_fp32_kernel_eligibility",
    "router_logits_fp32_torch_ref",
]


def router_logits_fp32_kernel_eligibility(
    hidden_states: Tensor, router_weight: Tensor
) -> tuple[bool, str]:
    """Return whether the NKI kernel accepts the inputs, and the reason.

    Args:
        hidden_states: ``[T, H]`` hidden states.
        router_weight: ``[H, E]`` router weight.

    Returns:
        A tuple ``(eligible, reason)``. The reason is ``"eligible"`` or the
        first constraint that the inputs do not meet.

    Example:
        >>> import torch
        >>> ok, reason = router_logits_fp32_kernel_eligibility(
        ...     torch.zeros(4, 2048, dtype=torch.bfloat16),
        ...     torch.zeros(2048, 64))
        >>> ok  # False on CPU without the NKI simulator
        False
    """
    if not can_run_kernel(hidden_states):
        return False, "nki_kernels_unavailable"
    if hidden_states.dim() != 2 or router_weight.dim() != 2:
        return False, f"rank={hidden_states.dim()},{router_weight.dim()}"
    hidden = hidden_states.shape[1]
    weight_hidden, experts = router_weight.shape
    if hidden != weight_hidden:
        return False, f"hidden={hidden}!={weight_hidden}"
    if hidden % P_MAX != 0:
        return False, f"hidden={hidden}%{P_MAX}!=0"
    if experts > MAX_EXPERTS:
        return False, f"experts={experts}>{MAX_EXPERTS}"
    if router_weight.dtype != torch.float32:
        return False, f"weight_dtype={router_weight.dtype}"
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        return False, f"hidden_dtype={hidden_states.dtype}"
    return True, "eligible"


def router_logits_fp32(
    hidden_states: Tensor, router_weight: Tensor, use_kernel: bool
) -> Tensor:
    """Compute the FP32 router logits ``FP32(hidden_states) @ router_weight``.

    Args:
        hidden_states: ``[T, H]`` hidden states in BF16 or FP32.
        router_weight: ``[H, E]`` FP32 router weight.
        use_kernel: Run the NKI kernel. Get the value from
            :func:`router_logits_fp32_kernel_eligibility`. False runs the
            Torch reference of the kernel.

    Returns:
        ``[T, E]`` FP32 router logits.

    Example:
        >>> import torch
        >>> torch.manual_seed(42)
        >>> x = torch.randn(4, 128, dtype=torch.bfloat16)
        >>> w = torch.randn(128, 8)
        >>> tuple(router_logits_fp32(x, w, False).shape)
        (4, 8)
    """
    if use_kernel:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        wrapped = wrap_nki(_router_logits_fp32_kernel)
        return wrapped[get_logical_nc_config()](
            hidden_states.contiguous(), router_weight.contiguous()
        )
    return router_logits_fp32_torch_ref(hidden_states, router_weight)["out"]


def router_logits_fp32_torch_ref(
    x: torch.Tensor, w: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Compute the Torch reference for :func:`router_logits_fp32`.

    Args:
        x: ``[T, H]`` hidden states in BF16 or FP32.
        w: ``[H, E]`` FP32 router weight.

    Returns:
        A dictionary with the ``[T, E]`` FP32 logits in ``"out"``.

    Example:
        >>> x = torch.ones((2, 128), dtype=torch.bfloat16)
        >>> w = torch.ones((128, 4), dtype=torch.float32)
        >>> tuple(router_logits_fp32_torch_ref(x, w)["out"].shape)
        (2, 4)
    """
    return {"out": torch.matmul(x.to(torch.float32), w.to(torch.float32))}
