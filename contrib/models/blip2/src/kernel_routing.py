# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Kernel-or-torch routing of the OPT decode attention and MLP, adapted from
``vllm_neuron/functional/attention/attention_decode.py`` and
``vllm_neuron/functional/mlp.py`` (vLLM Neuron 0.32.0.1.3.0).

The shared routers of those modules send two OPT-2.7B shapes to an NKI kernel
that does not accept them:

- ``NF.attention_decode`` admits any even head dimension, but the RoPE stage of
  the ``attention_block_tkg`` kernel accepts 64 and 128 only ("RoPE_sbuf: d_head
  must be 64 or 128"). OPT-2.7B has a head dimension of 80.
- ``NF.mlp`` sends a short call (T <= ``TKG_BS_SEQLEN_THRESHOLD``) to the TKG MLP
  kernel, which does not accept ``skip_gate`` together with a bias. The OPT MLP
  has no gate and has an fc1 bias.

The model asks these functions first, and runs its own torch path when a
function returns False. The shared modules are not changed.
"""

from __future__ import annotations

import torch
from nkilib.core.mlp.mlp_parameters import TKG_BS_SEQLEN_THRESHOLD

from vllm_neuron.functional.mlp import _can_use_kernel as _can_use_mlp_kernel
from vllm_neuron.utils.neuron_utils import can_run_kernel

#: Head dimensions that the ``attention_block_tkg`` decode kernel accepts.
ATTENTION_DECODE_KERNEL_D_HEADS = (64, 128)


def use_attention_decode_kernel(hidden_states: torch.Tensor, head_dim: int) -> bool:
    """Return True when the decode attention can run the NKI kernel.

    Args:
        hidden_states: The decode input, on the device that runs the step.
        head_dim: The attention head dimension.

    Example:
        >>> use_attention_decode_kernel(torch.zeros(1, 1, 2560), 80)
        False
    """
    return can_run_kernel(hidden_states) and head_dim in ATTENTION_DECODE_KERNEL_D_HEADS


def use_mlp_kernel(
    hidden_states: torch.Tensor, fc1_weight: torch.Tensor, fc1_bias: torch.Tensor
) -> bool:
    """Return True when the gate-free biased MLP can run the NKI MLP kernel.

    The shared check of ``vllm_neuron.functional.mlp`` must pass, and the call
    must be long enough that nkilib selects the CTE kernel: the TKG kernel
    fails to trace ``skip_gate`` with a bias.

    Args:
        hidden_states: ``[T, H]`` MLP input.
        fc1_weight: ``[H, I]`` fc1 weight shard (the up projection).
        fc1_bias: ``[1, I]`` fc1 bias shard.

    Example:
        >>> use_mlp_kernel(torch.zeros(4, 256), torch.zeros(256, 512), torch.zeros(1, 512))
        False
    """
    if hidden_states.shape[0] <= TKG_BS_SEQLEN_THRESHOLD:
        return False
    return _can_use_mlp_kernel(hidden_states, fc1_weight, None, fc1_bias, None)
