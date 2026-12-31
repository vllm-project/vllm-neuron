# SPDX-License-Identifier: Apache-2.0
"""Prefill (context-encoding) MoE experts through the vendored GELU-tanh ``moe_cte`` shard_on_block kernel.

nkilib 2.34 ``moe_cte`` has no GELU / GELU-tanh gate activation: the intermediate tile is never written and the output is
NaN, with no error. ``nkilib_moe_gelu/`` holds a patched copy of the shard_on_block kernel (provenance in
``kernels/README.md``). The plugin's ``NF.moe_cte`` binds the installed kernel, so it cannot reach the copy (and the
installed library must not be monkeypatched); this module has its own ``@nki.jit`` entry point with plain arguments,
like ``NF.moe_cte``'s torch-compatible entry point, for the subset Gemma 4 uses.

Kernel contract (checked by the caller, ``moe.Gemma4MoE._cte_kernel_ok``): LNC 2 (the kernel strides blocks over two
cores and reduces the two shards), bf16 weights ``[E, H_p, 2, I_p]`` / ``[E, I_p, H_p]`` with ``H_p % 512 == 0`` (the
kernel reads whole 512-column tiles; at H 2816 it reads past the end) and ``I_p >= 128``, ``I_p % 16 == 0``, block size a
multiple of 128.
"""

import nki
import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte_utils import SkipMode
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

from .nkilib_moe_gelu import bwmm_shard_on_block


@nki.jit
def moe_cte_gelu_kernel(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    token_position_to_id,
    block_to_expert,
    block_size: int,
    skip_token: bool = True,
    fp32_accumulation: bool = True,
):
    """Plain-argument entry point: GELU-tanh gate, POST_SCALE affinities, accumulating output ``[T, 2, H_p]``.

    ``fp32_accumulation``: the running sum over a token's experts and the output are float32 (one bf16 rounding per
    routed expert otherwise)."""
    return bwmm_shard_on_block(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        block_size=block_size,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        activation_function=ActFnType.GELU_Tanh_Approx,
        skip_dma=SkipMode(skip_token, False),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        output_dtype=nl.float32 if fp32_accumulation else None,
    )


def moe_cte_gelu(
    hidden_states: torch.Tensor,
    expert_affinities_masked: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    block_size: int,
    lnc: int,
    fp32_accumulation: bool = True,
) -> torch.Tensor:
    """Run the kernel; returns ``[T, H_p]`` (shard 0 of the accumulating buffer holds the reduced sum), float32 with
    ``fp32_accumulation``, else the dtype of ``hidden_states``."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    out = wrap_nki(moe_cte_gelu_kernel)[lnc](
        hidden_states,
        expert_affinities_masked,
        gate_up_proj_weight,
        down_proj_weight,
        token_position_to_id.to(torch.int32),
        block_to_expert.to(torch.int32).reshape(-1, 1),
        block_size=block_size,
        fp32_accumulation=fp32_accumulation,
    )
    # The kernel allocates [T, 2, H_p + E] (fused affinity columns in shared HBM); keep [T, H_p] of shard 0.
    return out[: hidden_states.shape[0], 0, : hidden_states.shape[-1]]
