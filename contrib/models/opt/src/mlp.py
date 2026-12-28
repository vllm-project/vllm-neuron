# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Non-gated ReLU MLP: the plugin's MLP kernel, with a PyTorch path for ReLU.

OPT computes ``fc2(relu(fc1(x)))``. The nkilib MLP kernel behind
``vllm_neuron.functional.mlp`` supports ``ActFnType.ReLU``, but the PyTorch
fallback of that function does not: in vLLM Neuron 0.32.0.1.3.0 its
``_get_activation_fn`` raises ``ValueError`` for ReLU. The fallback runs in
CPU mode and for any shape the kernel cannot tile.

``mlp`` below makes the same eligibility check as
``vllm_neuron.functional.mlp`` (``_can_use_kernel``). When the kernel can run,
it calls ``vllm_neuron.functional.mlp``, so the kernel path is the plugin's own.
When it cannot, it computes the PyTorch fallback here, with a ReLU branch.
Only the arguments that this model passes are supported: no pre-MLP
normalization, no fused residual add and no quantization.
"""

import torch
from nkilib.core.utils.common_types import ActFnType
from torch import Tensor

import vllm_neuron.functional as NF
from vllm_neuron.functional.mlp import _can_use_kernel


def _get_activation_fn(act_fn: ActFnType):
    """Get the corresponding torch activation function.

    Adapted from ``vllm_neuron/functional/mlp.py`` (``_get_activation_fn``) of
    vLLM Neuron 0.32.0.1.3.0, with an ``ActFnType.ReLU`` branch added.

    Args:
        act_fn: Activation function type from nkilib's ActFnType enum.

    Returns:
        A callable torch activation function.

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
        # Match nkilib: the kernel maps ActFnType.ReLU to nl.relu.
        return torch.nn.functional.relu
    else:
        raise ValueError(f"Unsupported activation function: {act_fn}")


def _torch_mlp(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    skip_gate: bool,
    act_fn: ActFnType,
    gate_b: Tensor | None,
    up_b: Tensor | None,
    down_b: Tensor | None,
) -> Tensor:
    """PyTorch MLP: the no-norm, no-fused-add case of the plugin's fallback.

    Computes ``act(x @ up_w + up_b) @ down_w + down_b`` when ``skip_gate`` is
    set, otherwise ``(act(x @ gate_w + gate_b) * (x @ up_w + up_b)) @ down_w +
    down_b``.

    Example:
        >>> x = torch.randn(4, 8)
        >>> w1, w2 = torch.randn(8, 16), torch.randn(16, 8)
        >>> out = _torch_mlp(x, w1, w1, w2, True, ActFnType.ReLU, None, None, None)
        >>> torch.allclose(out, torch.relu(x @ w1) @ w2)
        True
    """
    activation_fn = _get_activation_fn(act_fn)

    up = hidden @ up_w
    if up_b is not None:
        up = up + up_b

    if skip_gate:
        activated = activation_fn(up)
    else:
        gate = hidden @ gate_w
        if gate_b is not None:
            gate = gate + gate_b
        activated = activation_fn(gate) * up

    output = activated @ down_w
    if down_b is not None:
        output = output + down_b
    return output


def mlp(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    *,
    skip_gate: bool = False,
    act_fn: ActFnType = ActFnType.SiLU,
    gate_b: Tensor | None = None,
    up_b: Tensor | None = None,
    down_b: Tensor | None = None,
) -> Tensor:
    """Run the MLP on the nkilib kernel when it can, else in PyTorch.

    The arguments have the meaning and the shapes of the same arguments of
    ``vllm_neuron.functional.mlp``: ``hidden`` [T, H], ``gate_w`` and ``up_w``
    [H, I], ``down_w`` [I, H] and the biases [1, I] or [1, H].

    Returns:
        Tensor with shape [T, H].

    Example:
        >>> x = torch.randn(4, 128, dtype=torch.bfloat16)
        >>> w1 = torch.randn(128, 256, dtype=torch.bfloat16)
        >>> w2 = torch.randn(256, 128, dtype=torch.bfloat16)
        >>> mlp(x, w1, w1, w2, skip_gate=True, act_fn=ActFnType.ReLU).shape
        torch.Size([4, 128])
    """
    # The same check, with the same arguments, as vllm_neuron.functional.mlp
    # makes for a call with no norm and no quantization. A True result means
    # that the plugin function takes its kernel path for this call.
    if _can_use_kernel(hidden, gate_w, gate_b, up_b, down_b):
        return NF.mlp(
            hidden,
            gate_w,
            up_w,
            down_w,
            skip_gate=skip_gate,
            act_fn=act_fn,
            gate_b=gate_b,
            up_b=up_b,
            down_b=down_b,
        )
    return _torch_mlp(
        hidden, gate_w, up_w, down_w, skip_gate, act_fn, gate_b, up_b, down_b
    )
