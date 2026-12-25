# SPDX-License-Identifier: Apache-2.0
"""Prefill MoE (FP8 row path of moe_cte_dyn ``bwmm_shard_on_block``) through the scheduling copy of the kernel
(``kernels/moe_cte_dyn/bwmm_shard_on_block_sched.py``, see its header).

On by default; ``QWEN4_EXP_MOE_PREFILL=0`` turns it off (read at import). ``install()`` rebinds ONE module attribute,
``kernels.moe_cte_dynamic.moe_cte_dynamic`` -> :func:`moe_cte_dynamic_sched`, which the callers (layers._routed_fp8 /
_routed_kernels and gdn_ckpt.routed_kernels_local, only when is_decode is False) import at call time. Nothing that the
decode / MTP verify / MTP draft decode graphs trace is touched. The kernel is called with hwdge_weights=True,
row_scale_mode=1 (per-call gate/up scale table) and sched = Z | B (:func:`sched_bits`) on the FP8 path; without scales
(BF16 experts) all three are off, i.e. the BF16 kernel is the original. Every choice is bit-equal to the original
kernel (scheduling / placement only). No Python state is written in traced code.
"""

from __future__ import annotations

import os

from nkilib.core.moe.moe_cte.moe_cte_utils import BlockShardStrategy, SkipMode
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

from .kernels import moe_cte_dynamic as _M
from .kernels.moe_cte_dyn.bwmm_shard_on_block_sched import bwmm_shard_on_block as bwmm_shard_on_block_sched

ENABLED = os.environ.get("QWEN4_EXP_MOE_PREFILL", "1") != "0"

SCHED_Z = 32  # output zero-init from one zero tile
SCHED_B = 64  # the last static block goes to the dynamic loop (needs 0 <= n_static_blocks < N and 2 shards)
ROW_SCALE_MODE = 1  # gate/up row scales of all experts in one DMA per call

_ORIG: dict = {}


def num_static_blocks(n_static_blocks: int, n_blocks: int, num_shards: int) -> int:
    """The kernel's NUM_STATIC_BLOCKS before bit B (bwmm_shard_on_block: static / dynamic split)."""
    if n_static_blocks < 0 or n_static_blocks >= n_blocks:
        return n_blocks
    k = n_static_blocks - (n_blocks - n_static_blocks) % num_shards
    return k + num_shards if k < 0 else k


def sched_bits(n_static_blocks: int, n_blocks: int, num_shards: int) -> int:
    """Trace-time ``sched`` of one call: Z always; B only where the kernel supports it (0 <= n_static_blocks < N,
    at least one static block, 2 shards), else the call keeps the original static / dynamic split."""
    bits = SCHED_Z
    if (num_shards == 2 and 0 <= n_static_blocks < n_blocks
            and num_static_blocks(n_static_blocks, n_blocks, num_shards) >= 1):
        bits |= SCHED_B
    return bits


def _moe_cte_sched_kernel(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                          token_position_to_id, block_to_expert, conditions, block_size: int,
                          n_static_blocks: int, skip_token: bool = True, skip_weight: bool = False,
                          gate_up_proj_scale=None, down_proj_scale=None, sched: int = 0):
    """moe_cte_dynamic._moe_cte_dyn_kernel with the scheduling kernel copy (FP8: hwdge weights, row_scale_mode 1 and
    ``sched``; BF16: all off)."""
    fp8 = gate_up_proj_scale is not None
    return bwmm_shard_on_block_sched(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        block_size=block_size,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        activation_function=ActFnType.SiLU,
        skip_dma=SkipMode(skip_token, skip_weight),
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        block_sharding_strategy=BlockShardStrategy.PING_PONG,
        conditions=conditions,
        n_static_blocks=n_static_blocks,
        gate_up_proj_scale=gate_up_proj_scale,
        down_proj_scale=down_proj_scale,
        hwdge_weights=True,
        row_scale_mode=ROW_SCALE_MODE if fp8 else 0,
        sched=sched if fp8 else 0,
    )


def moe_cte_dynamic_sched(x, masked, gate_up, down, token_position_to_id, block_to_expert, conditions,
                          block_size: int, n_static_blocks: int, skip_token: bool = True,
                          skip_weight: bool = False, gate_up_proj_scale=None, down_proj_scale=None):
    """Drop-in for moe_cte_dynamic.moe_cte_dynamic (same signature, same [T, H] result)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    fp8 = gate_up_proj_scale is not None
    lnc = get_logical_nc_config()
    out = wrap_nki(_moe_cte_sched_kernel)[lnc](
        hidden_states=x,
        expert_affinities_masked=masked,
        gate_up_proj_weight=gate_up,
        down_proj_weight=down,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        conditions=conditions,
        block_size=block_size,
        n_static_blocks=int(n_static_blocks),
        skip_token=bool(skip_token),
        skip_weight=bool(skip_weight),
        sched=sched_bits(int(n_static_blocks), int(block_to_expert.shape[0]), int(lnc)) if fp8 else 0,
        **({} if not fp8 else dict(gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale)),
    )
    return out[:, 0, : x.shape[-1]]


def install() -> bool:
    """Rebind ``kernels.moe_cte_dynamic.moe_cte_dynamic`` when the switch is on (idempotent). Refuses to stack on
    another patch of the attribute."""
    if not ENABLED:
        return False
    cur = _M.moe_cte_dynamic
    if "moe_cte_dynamic" not in _ORIG:
        if getattr(cur, "__module__", None) != _M.__name__ or getattr(cur, "__name__", None) != "moe_cte_dynamic":
            raise RuntimeError(f"moe_prefill: {_M.__name__}.moe_cte_dynamic is already patched ({cur!r})")
        _ORIG["moe_cte_dynamic"] = cur
    _M.moe_cte_dynamic = moe_cte_dynamic_sched
    return True
