# SPDX-License-Identifier: Apache-2.0
"""Trn3 NKI kernel of the Kimi-K3 routed experts.

The SiTU fork of the blockwise MXFP4 MoE kernel (nkilib
``experimental.kimi_k3.situ_moe_kernel``, ``bwmm_shard_on_block_mx``, the kernel
GPT-OSS prefill uses), launched on every core of the logical NeuronCore (LNC2:
blocks ping-pong over the two cores). It quantizes the activations to MXFP8 on the
fly, so its numerics differ from the BF16 dense path of ``moe.py``.

Imported only when the kernel path is active, so the CPU tests need no ``nki``.
"""

import nki
import nki.language as nl
import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_cte.bwmm_shard_on_block_mx import (
    bwmm_shard_on_block_mx,
)
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_cte.moe_cte_utils import SkipMode
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
)

from vllm_neuron.functional.moe.moe_blockwise import build_blockwise_mapping
from vllm_neuron.utils.hardware_config import get_logical_nc_config

BLOCK = 128  # tokens per expert block (the kernel's minimum)


def mapping_safe_tokens(t: int) -> int:
    """Token count to pad ``t`` to: whole blocks for which the device ``build_blockwise_mapping`` is exact.

    Its NKI flow uses ``f_len = min(128, T // 16)`` and row offsets ``block_size // f_len``
    (``vllm_neuron/functional/moe/moe_blockwise.py``). When ``f_len`` does not divide the
    block size (T = 384, 768, 1536, ...) tokens land in wrong slots, and no check falls
    back to the torch flow. A power of two up to 2048, then a multiple of 2048, is exact.
    """
    if t <= 16 * BLOCK:
        return max(BLOCK, 1 << (t - 1).bit_length())
    return -(-t // (16 * BLOCK)) * 16 * BLOCK


@nki.jit
def _situ_moe(hidden, affinities, w13, w2, s13, s2, token_position_to_id, block_to_expert, conditions,
              block_size: int, top_k: int, ep_degree: int, beta: float, linear_beta: float):
    return bwmm_shard_on_block_mx(
        hidden_states=hidden,
        expert_affinities_masked=affinities,
        gate_up_proj_weight=w13,
        down_proj_weight=w2,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        conditions=conditions,
        gate_up_proj_scale=s13,
        down_proj_scale=s2,
        block_size=block_size,
        top_k=top_k,
        ep_degree=ep_degree,
        activation_function=ActFnType.SiTU,
        skip_dma=SkipMode(True, True),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        situ_beta=beta,
        situ_linear_beta=linear_beta,
    )


def latent_moe_situ(h, aff, w13, s13, w2, s2, top_k: int, ep_degree: int, moe_group, tp_degree: int,
                    beta: float, linear_beta: float) -> torch.Tensor:
    """Affinity-weighted sum of the local experts ``[T, D]`` (BF16) of ``h`` ``[T, D]``, ``aff`` ``[T, E_l]``.

    Prefill and decode alike: T is padded with zero-affinity rows to ``mapping_safe_tokens(T)``
    (whole blocks the device block mapping handles exactly), and the
    latent gets one more zero row: the kernel loses the output of its last input row
    (seen under the NKI simulator), as in its ``[T + 1, H]`` padding-row convention.
    """
    t, d = h.shape
    pad = mapping_safe_tokens(t) - t
    h = torch.nn.functional.pad(h, (0, 0, 0, pad + 1))
    aff = torch.nn.functional.pad(aff, (0, 0, 0, pad))
    aff = aff.to(h.dtype)  # the kernel takes one floating dtype for all its inputs
    # The kernel reads row element (q, a, p) of [T, 4, D/512, 128] as the x4 slot q of
    # partition p, tile a: column 512 a + 4 p + q of the serving layout (w13_mx_serving).
    hk = h.reshape(-1, d // 512, 128, 4).permute(0, 3, 1, 2).reshape(-1, d)
    masked, tok_pos, blk_expert, cond = build_blockwise_mapping(
        expert_affinities=aff,
        num_local_experts=aff.shape[1],
        num_experts_per_token=top_k,
        block_size=BLOCK,
        moe_group=moe_group,
        tp_degree=tp_degree,
    )
    cond = torch.cat([cond, torch.zeros(2, device=cond.device)])  # as GPT-OSS: 2 trailing pads
    out = wrap_nki(_situ_moe)[get_logical_nc_config()](
        hidden=hk,
        affinities=masked,
        w13=w13,
        w2=w2,
        s13=s13,
        s2=s2,
        token_position_to_id=tok_pos,
        block_to_expert=blk_expert,
        conditions=cond,
        block_size=BLOCK,
        top_k=top_k,
        ep_degree=ep_degree,
        beta=float(beta),
        linear_beta=float(linear_beta),
    )
    return out[0, :t]  # [2, T, D] accumulator, reduced into shard 0
