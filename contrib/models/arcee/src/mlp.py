# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The MLP call of Arcee: ``down(relu(up(x)) ** 2)`` through the gated MLP.

The nkilib MLP kernel has no squared ReLU, but it has the gated form
``act(x @ gate) * (x @ up)``. With ``gate = up`` and ``act = ReLU`` it computes
``relu(u) * u``, which is equal to ``relu(u) ** 2``. The model calls
:func:`mlp` with the up weight in both places.

In vLLM Neuron 0.32.0.1.3.0, ``vllm_neuron.functional.mlp`` passes ReLU to the
kernel, which accepts it. Its torch fallback does not: ``_get_activation_fn``
knows SiLU, Swish, GELU and GELU_Tanh_Approx and raises ``ValueError`` on
ReLU. The fallback runs in CPU mode. So :func:`mlp` sends the call to the
plugin's ``mlp`` function when an NKI kernel can run (on Neuron, or in the NKI
simulator), and to :func:`_torch_mlp` otherwise. The model splits the
intermediate dimension into chunks that the kernel accepts (see ``ArceeMLP``
in ``model.py``), so on Neuron the plugin function runs the kernel.

Only the arguments that Arcee uses are supported: no normalization, no
biases, no quantization.
"""

import torch
from nkilib.core.utils.common_types import ActFnType
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.utils.neuron_utils import can_run_kernel


def mlp(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    act_fn: ActFnType = ActFnType.ReLU,
) -> Tensor:
    """Return ``act(hidden @ gate_w) * (hidden @ up_w) @ down_w``.

    Args:
        hidden: Input hidden states with shape [T, H].
        gate_w: Gate projection weights with shape [H, I].
        up_w: Up projection weights with shape [H, I].
        down_w: Down projection weights with shape [I, H].
        act_fn: Activation function type. The nkilib kernel does not accept
            ``SquaredReLU``, so a ``SquaredReLU`` call always runs the torch
            implementation.

    Returns:
        Tensor with shape [T, H].

    Example:
        >>> import torch
        >>> from nkilib.core.utils.common_types import ActFnType
        >>> hidden = torch.randn(4, 256)
        >>> up_w = torch.randn(256, 512)
        >>> down_w = torch.randn(512, 256)
        >>> mlp(hidden, up_w, up_w, down_w, act_fn=ActFnType.ReLU).shape
        torch.Size([4, 256])
    """
    if act_fn != ActFnType.SquaredReLU and can_run_kernel(hidden):
        return NF.mlp(hidden, gate_w, up_w, down_w, act_fn=act_fn)
    return _torch_mlp(hidden, gate_w, up_w, down_w, act_fn)


def _get_activation_fn(act_fn: ActFnType):
    """Return the torch activation function of ``act_fn``.

    Adapted from ``_get_activation_fn`` in ``vllm_neuron/functional/mlp.py``,
    with the ``ReLU`` and ``SquaredReLU`` arms added.

    Raises:
        ValueError: If the activation function type is unsupported.

    Example:
        >>> fn = _get_activation_fn(ActFnType.ReLU)
        >>> fn(torch.tensor([-1.0, 2.0]))
        tensor([0., 2.])
    """
    if act_fn == ActFnType.SiLU or act_fn == ActFnType.Swish:
        return torch.nn.functional.silu
    elif act_fn == ActFnType.GELU:
        return torch.nn.functional.gelu
    elif act_fn == ActFnType.GELU_Tanh_Approx:
        return lambda x: torch.nn.functional.gelu(x, approximate="tanh")
    elif act_fn == ActFnType.ReLU:
        return torch.nn.functional.relu
    elif act_fn == ActFnType.SquaredReLU:
        return lambda x: torch.nn.functional.relu(x).square()
    else:
        raise ValueError(f"Unsupported activation function: {act_fn}")


def _torch_mlp(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    act_fn: ActFnType,
) -> Tensor:
    """Return ``act(x @ gate) * (x @ up) @ down`` in PyTorch.

    The same steps as ``_torch_mlp_impl`` in ``vllm_neuron/functional/mlp.py``
    with no normalization, no biases and the gate projection on.
    """
    gate = hidden @ gate_w
    up = hidden @ up_w
    activated = _get_activation_fn(act_fn)(gate) * up
    return activated @ down_w
