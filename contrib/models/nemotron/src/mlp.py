# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Squared-ReLU MLP of Nemotron, ``down(relu(up(x)) ** 2)``, on top of ``NF.mlp``.

``NF.mlp`` (``vllm_neuron.functional.mlp``) in vLLM Neuron 0.32.0.1.3.0 has
no squared ReLU: the nkilib MLP kernel has none on its projection path, and
the torch fallback of ``NF.mlp`` raises ``ValueError`` for ``ActFnType.ReLU``
and ``ActFnType.SquaredReLU``. This module adds the squared ReLU for this
model only, without a change to the plugin:

- Kernel path. ``relu(u) ** 2 == relu(u) * u`` exactly. ``squared_relu_mlp``
  gives the up projection to the gate input of ``NF.mlp`` and selects the
  gated ReLU form ``relu(gate) * up`` of the kernel. The cost is a second read
  of the up weight.
- Torch path. When the kernel cannot run (CPU mode, or a shape that the
  kernel refuses), ``torch_squared_relu_mlp`` computes the same function. It
  never reaches the torch fallback of ``NF.mlp``, which would raise.

The torch path keeps the up projection, the activation and the product in
FP32 and casts once before the down projection. The kernel does the same: it
keeps these values in FP32 PSUM and SBUF tiles. A BF16 rounding of the up
projection before a squared activation doubles the relative error of the
product.
"""

import torch
from nkilib.core.utils.common_types import ActFnType

import vllm_neuron.functional as NF
from vllm_neuron.functional.mlp import _can_use_kernel


def torch_squared_relu_mlp(
    hidden: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor
) -> torch.Tensor:
    """Compute ``down(relu(hidden @ up_w) ** 2)`` with torch operations.

    Args:
        hidden: Input with the shape [T, H].
        up_w: Up projection weight with the shape [H, I].
        down_w: Down projection weight with the shape [I, H].

    Returns:
        The output with the shape [T, H] in the dtype of ``down_w``.

    Example:
        >>> x = torch.tensor([[1.0, -2.0]])
        >>> up = torch.eye(2)
        >>> down = torch.ones(2, 1)
        >>> torch_squared_relu_mlp(x, up, down)
        tensor([[1.]])
    """
    proj_dtype = torch.float32 if hidden.is_floating_point() else hidden.dtype
    up = hidden.to(proj_dtype) @ up_w.to(proj_dtype)
    activated = (torch.relu(up) * up).to(down_w.dtype)
    return activated @ down_w


def squared_relu_mlp(
    hidden: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor
) -> torch.Tensor:
    """Compute ``down(relu(hidden @ up_w) ** 2)`` for one tensor-parallel rank.

    The function calls ``NF.mlp`` only when the NKI kernel accepts the shape.
    It checks the kernel with the arguments that ``NF.mlp`` checks for this
    call (no bias, no quantization, ``ComputationMode.AUTO``), so ``NF.mlp``
    takes its kernel branch. Otherwise it calls ``torch_squared_relu_mlp``.

    Args:
        hidden: Input with the shape [T, H].
        up_w: Up projection weight of this rank with the shape [H, I].
        down_w: Down projection weight of this rank with the shape [I, H].

    Returns:
        The partial output of this rank with the shape [T, H].

    Example:
        >>> x = torch.randn(4, 256, dtype=torch.bfloat16)
        >>> up = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> down = torch.randn(512, 256, dtype=torch.bfloat16)
        >>> squared_relu_mlp(x, up, down).shape
        torch.Size([4, 256])
    """
    if _can_use_kernel(hidden, up_w):
        # gate=up with the gated ReLU form gives relu(up) * up.
        return NF.mlp(
            hidden,
            up_w,
            up_w,
            down_w,
            skip_gate=False,
            act_fn=ActFnType.ReLU,
        )
    return torch_squared_relu_mlp(hidden, up_w, down_w)
