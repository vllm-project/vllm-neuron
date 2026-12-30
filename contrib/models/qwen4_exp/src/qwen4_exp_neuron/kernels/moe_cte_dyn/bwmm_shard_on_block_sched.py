# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from this package's kernels/moe_cte_dyn/bwmm_shard_on_block.py (itself a copy of nkilib's
# nkilib/core/moe/moe_cte/bwmm_shard_on_block.py). Changes, FP8 row path only; every other path is byte-identical:
#   (a) gate/up accumulation groups one at a time (same K order, so the same fp32 sums);
#   (b) kwarg hwdge_weights=True: hardware DGE for the per-block FP8 weight / scale DMAs;
#   (c) kwarg row_scale_mode (0 = (a) + (b) only): bit 1 = gate/up row scales of all experts in one DMA per call + a
#       per-block on-chip copy; bit 2 = down-scale row in 4 small DMAs + one nc_stream_shuffle instead of the 1.31 MB
#       broadcast DMA. Pure fp32 data movement (no arithmetic changed), so the output is bit-equal;
#   (d) kwarg sched (0 = (c) alone), static loop only (the dynamic loop body is unchanged except for bit 64). Bits
#       (scheduling / placement only; every arithmetic instruction keeps its operands, dtypes, engine and order, so the
#       output is bit-equal to (c)):
#   1 (Q): the per-call gate/up scale table DMA and the output zero-init DMAs are issued on the Activation-engine
#          HWDGE queue instead of the GpSimd SWDGE queue, where they sat in front of the first hidden-row gathers
#          (DMAs of one queue run in order).
#   2 (P): persistent double-buffered weight tiles (gate/up, down, down-scale broadcast) for the static blocks; the
#          loads of static block j+1 are issued before block j is computed (slot (j+1) % 2), so they overlap block
#          j's compute instead of waiting for it (the allocator reused the same SBUF for consecutive blocks: WAR).
#   4 (T): the last static block of each shard runs under a runtime if (conditions[block] != 0); an empty block
#          (all tokens -1: every token DMA skipped, nothing stored) is not computed and its weights are not loaded.
#          Needs P (its weights are loaded inside the guard).
#   8 (M): drop memsets of tiles that are fully overwritten before they are read (hidden_T tiles of the static
#          loop; t8 / w8 halves that are written by the quantise / weight DMA); the zero halves stay zero.
#  16 (D): with P and row_scale_mode bit 2: the prefetched down-scale broadcast uses the 4 row DMAs of bit 2 (issued
#          first in the slot's loads) + the in-place nc_stream_shuffle, done where the block uses it.
#  32 (Z): output zero-init from ONE zero tile (one memset, then all T/128 zero DMAs read it) instead of one memset
#          per tile into a re-allocated tile (the per-tile memset waited for the previous tile's DMA: WAR, and held the
#          in-order DVE queue in front of block 0's quantisation). Same zeros, same destinations.
#  64 (B): the last static block (block NUM_STATIC_BLOCKS - 1) moves to the existing runtime fori_loop dynamic path
#          (same shard, same order); an empty last static block is then not computed. The trip count stays the
#          common ceil(n_active / 2) on both shards: a per-shard trip count hung on device as soon as the two
#          shards' counts differed (as bit T's per-shard if). N_DYN is then odd, so the shard whose last possible
#          block index is N (all N blocks active) gets: token-row DMA with oob_mode=skip into a tile memset to -1 (an
#          out-of-range block is an empty block) and the expert index clamped to N-1. No nl.if_else. Not with T.
#          Needs 0 <= n_static_blocks < N and 2 shards (LNC 2); the caller (moe_prefill.py) drops it otherwise.
# This package calls it with hwdge_weights=True, row_scale_mode=1 and sched = Z | B (moe_prefill.py).
"""This file implements blockwise matrix multiplication for MoE layers with block-level sharding strategies. The kernel processes tokens through expert-specific projections using static and dynamic loop structures for optimal performance.

vllm-neuron copy (moe_cte_dyn) of nkilib 2.33 ``nkilib/core/moe/moe_cte/bwmm_shard_on_block.py``
(nki 0.7.0, sha256 f2a730dd...). Change: ``n_static_blocks`` + ``conditions``. With
0 <= n_static_blocks < N the first n_static_blocks blocks run in the original static unrolled
loop and the remaining blocks run in ONE ``nl.fori_loop`` whose trip count is computed on device
from ``conditions`` (blocks with at least one token). build_blockwise_mapping places the
non-empty blocks first (per expert, ascending), so the loop stops after the last non-empty block
and the trailing empty blocks are not computed. ``n_static_blocks=-1`` (default) is the original
fully static kernel. The per-block bodies were moved verbatim into two closures so the static
loop emits the original instruction sequence.

FP8 prototype: when gate_up_proj_scale AND down_proj_scale are given,
the weights are FP8 (trn2 e4m3, |q| <= 240) with per-output-channel ("row") scales --
gate_up_proj_scale [E, 1, 2*I_TP] fp32 (gate scales then up scales, per I column), down_proj_scale
[E, 1, H] fp32 (per H column) -- and both matmuls run FP8 x FP8 with perf_mode double_row (K=256 per
instruction). Activations are quantized in the kernel with a per-token dynamic scale (amax/240):
the gathered hidden rows before the gate/up matmul, the SiLU(g)*u intermediate before the down
matmul. Dequant: gate/up PSUM * w_scale[i] * a_t, down PSUM * w_scale[h] * a2_t * affinity_t.
Supported here: B == 128, H % 512 == 0, I_TP <= 1024 (non-chunked), no bias / clamps, POST_SCALE,
skip_weight False. Without scales the kernel is unchanged (BF16).
"""

from dataclasses import dataclass
from typing import Any, Optional

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.moe.moe_cte.moe_cte_utils import (
    DVE_CHANNELS_PER_BANK,
    N_PSUM_BANKS,
    PSUM_SIZE,
    TILE_SIZE,
    TOTAL_PSUM_SIZE,
    BlockShardStrategy,
    Configs,
    InputTensors,
    SkipMode,
    calculate_expert_affinities,
    compute_intermediate_states,
    div_ceil,
    load_block_expert,
    stream_shuffle_broadcast,
)
from nkilib.core.utils import common_types
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_program_sharding_info

BLOCK_PARALLEL_FACTOR = 3
GUP_LOAD_COALESCE_FACTOR = 2
GUP_PROJ_DIM = 2
_CHUNKED_I_TP_THRESHOLD = 1024  # I_TP sizes above this use chunked tiling to reduce SBUF pressure
_I_TP_CHUNK_SIZE = 512  # Maximum chunk size for I_TP tiling in the chunked path


@dataclass
class DimensionSizes(nl.NKIObject):
    B: int  # Block size (tokens per block)
    H: int  # Hidden dimension size
    T: int  # Total number of input tokens
    E: int  # Number of experts
    N: int  # Total number of blocks
    I_TP: int  # Intermediate size divided by tensor parallelism degree

    def __post_init__(self):
        self.h_tile_count = div_ceil(self.H, PSUM_SIZE)
        self.h_subtile_count = PSUM_SIZE // TILE_SIZE
        self.h_subtile_count_gup = PSUM_SIZE // TILE_SIZE // GUP_LOAD_COALESCE_FACTOR
        self.gup_tile_count = div_ceil(self.I_TP, TILE_SIZE)
        self.n_psum_tile_count = div_ceil(self.B, PSUM_SIZE)


@nki.jit
def bwmm_shard_on_block(
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    block_size: int,
    token_position_to_id: nl.NkiTensor,
    block_to_expert: nl.NkiTensor,
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    gate_up_proj_scale: Optional[nl.NkiTensor] = None,
    down_proj_scale: Optional[nl.NkiTensor] = None,
    down_activations: Optional[nl.NkiTensor] = None,
    activation_function: common_types.ActFnType = common_types.ActFnType.SiLU,
    skip_dma: SkipMode = SkipMode(False, False),
    compute_dtype: Any = nl.bfloat16,
    is_tensor_update_accumulating: bool = True,
    expert_affinities_scaling_mode: common_types.ExpertAffinityScaleMode = common_types.ExpertAffinityScaleMode.POST_SCALE,
    n_block_per_iter: int = 1,
    gate_clamp_upper_limit: Optional[float] = None,
    gate_clamp_lower_limit: Optional[float] = None,
    up_clamp_upper_limit: Optional[float] = None,
    up_clamp_lower_limit: Optional[float] = None,
    block_sharding_strategy: BlockShardStrategy = BlockShardStrategy.PING_PONG,
    conditions: Optional[nl.NkiTensor] = None,
    n_static_blocks: int = -1,
    hwdge_weights: bool = False,
    row_scale_mode: int = 0,
    sched: int = 0,
):
    """
    Blockwise matrix multiplication kernel for context-encoding MoE layers.

    This kernel implements blockwise matrix multiplication for mixture-of-experts (MoE) layers, processing tokens
    through expert-specific gate, up, and down projections. The computation combines static optimization benefits
    with dynamic early-exit capabilities by using a hybrid loop structure. Optimized for block-level sharding
    with PING_PONG strategy and supports FP8 quantization, multiple expert affinity scaling modes, and TopK > 1
    accumulation patterns. Optimized for block sizes 128-512 tokens, 8-64 experts, and sequence lengths up to 32K
    tokens. Best performance when I_TP >= 512 and batch size * sequence length <= 4096.

    Dimensions:
        T: Total number of input tokens
        H: Hidden dimension size
        B: Block size (tokens per block)
        E: Number of experts
        N: Total number of blocks (T / B)
        I_TP: Intermediate size divided by tensor parallelism degree

    Args:
        hidden_states (nl.NkiTensor): [T, H], Input token embeddings in HBM
        expert_affinities_masked (nl.NkiTensor): [(T+1)*E, 1], Expert routing weights for token assignments in HBM
        gate_up_proj_weight (nl.NkiTensor): [E, H, 2, I_TP], Combined gate and up projection weights in HBM
        down_proj_weight (nl.NkiTensor): [E, I_TP, H], Down projection weights in HBM
        block_size (int): Number of tokens processed per block
        token_position_to_id (nl.NkiTensor): [N*B], Mapping from block positions to token IDs in HBM
        block_to_expert (nl.NkiTensor): [N, 1], Expert assignment for each block in HBM
        gate_and_up_proj_bias (nl.NkiTensor, optional): [E, 2, I_TP], Bias terms for gate/up projections in HBM
        down_proj_bias (nl.NkiTensor, optional): [E, 1, H], Bias terms for down projection in HBM
        gate_up_proj_scale (nl.NkiTensor, optional): [E, 1, 2*I_TP], Dequantization scales for gate/up weights in HBM
        down_proj_scale (nl.NkiTensor, optional): [E, 1, H], Dequantization scales for down weights in HBM
        down_activations (nl.NkiTensor, optional): [N, B, H], Storage for intermediate activations in HBM
        activation_function (ActFnType): Activation function type (SiLU, GELU, etc.)
        skip_dma (SkipMode): DMA skip configuration for memory optimization
        compute_dtype (nki.dtype): Data type for internal computations (default: bfloat16)
        is_tensor_update_accumulating (bool): Enable accumulation for TopK > 1 scenarios
        expert_affinities_scaling_mode (ExpertAffinityScaleMode): Expert affinity application mode
        n_block_per_iter (int): Number of blocks processed per iteration
        gate_clamp_upper_limit (float, optional): Upper clamp limit for gate projections
        gate_clamp_lower_limit (float, optional): Lower clamp limit for gate projections
        up_clamp_upper_limit (float, optional): Upper clamp limit for up projections
        up_clamp_lower_limit (float, optional): Lower clamp limit for up projections
        block_sharding_strategy (BlockShardStrategy): Block distribution strategy across cores
        conditions (nl.NkiTensor, optional): [>= N] int32, 1 if block n has a token (moe_cte_dyn).
            Non-empty blocks must form a prefix (as build_blockwise_mapping produces).
        n_static_blocks (int): moe_cte_dyn. -1 (default) or >= N: all N blocks static (original).
            0 <= n_static_blocks < N: that many static blocks (lowered so that N - n_static_blocks
            is a multiple of the shard count), then a dynamic loop over the non-empty rest.

    Returns:
        output (nl.NkiTensor): Expert-processed token representations in HBM. Shape depends on accumulation mode:
            - Single expert (is_tensor_update_accumulating=False): [T, H]
            - Multiple experts (is_tensor_update_accumulating=True): [T, 2, H] for cross-core accumulation

    Notes:
        - Currently only supports PING_PONG block sharding strategy
        - Static loop processes N-E blocks with compile-time optimizations
        - Dynamic loop handles remaining blocks with early-exit capability
        - Supports FP8 quantization with dequantization scales
        - Expert affinity scaling modes: PRE_SCALE, POST_SCALE, PRE_SCALE_DELAYED
        - Multi-shard execution requires num_shards == 2 for accumulation

    Pseudocode:
        # Initialize output tensor
        output = zeros(T, H)

        # Process blocks in parallel across shards
        for block_idx in shard_blocks:
            # Load expert weights for current block
            expert_id = block_to_expert[block_idx]
            gup_weights = load_weights(gate_up_proj_weight[expert_id])
            down_weights = load_weights(down_proj_weight[expert_id])

            # Load block tokens
            token_ids = token_position_to_id[block_idx * B : (block_idx + 1) * B]
            hidden = hidden_states[token_ids]  # [B, H]

            # Gate and Up projections
            gate_proj = hidden @ gup_weights[:, 0, :]  # [B, I_TP]
            up_proj = hidden @ gup_weights[:, 1, :]    # [B, I_TP]

            # Apply activation and element-wise multiply
            intermediate = activation_fn(gate_proj) * up_proj  # [B, I_TP]

            # Down projection
            block_output = intermediate @ down_weights  # [B, H]

            # Scale by expert affinity and accumulate
            affinities = expert_affinities_masked[token_ids, expert_id]
            output[token_ids] += block_output * affinities

        return output
    """
    kernel_assert(
        block_sharding_strategy == BlockShardStrategy.PING_PONG, "Currently only support PING-PONG sharding strategy"
    )
    kernel_assert(
        block_sharding_strategy == BlockShardStrategy.PING_PONG, "Currently only support PING-PONG sharding strategy"
    )
    kernel_assert(
        expert_affinities_scaling_mode != common_types.ExpertAffinityScaleMode.PRE_SCALE_DELAYED,
        "Currently ExpertAffinityScaleMode PRE_SCALE_DELAYED is not support ",
    )
    # Infer configurations from the input shapes
    T, H = hidden_states.shape
    B = block_size
    E, I_TP, _ = down_proj_weight.shape
    N = token_position_to_id.shape[0] // B
    NUM_TILES = B // TILE_SIZE
    shard_strat = block_sharding_strategy

    weights_dtype = compute_dtype
    _, num_shards, shard_id = get_program_sharding_info()
    # FP8 prototype: row scales + double_row FP8 matmuls (see module docstring).
    FP8_ROW = gate_up_proj_scale is not None and down_proj_scale is not None
    if FP8_ROW:
        weights_dtype = gate_up_proj_weight.dtype
        kernel_assert(down_proj_weight.dtype == weights_dtype, "fp8 row: gate_up and down weights must share the FP8 dtype")
        kernel_assert(B == TILE_SIZE, "fp8 row: block_size must be 128")
        kernel_assert(H % PSUM_SIZE == 0, "fp8 row: H must be a multiple of 512")
        kernel_assert(I_TP <= _CHUNKED_I_TP_THRESHOLD, "fp8 row: chunked I_TP path not supported")
        kernel_assert(not skip_dma.skip_weight, "fp8 row: skip_weight not supported")
        kernel_assert(
            gate_and_up_proj_bias is None and down_proj_bias is None, "fp8 row: linear bias not supported"
        )
        kernel_assert(
            expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.POST_SCALE,
            "fp8 row: only POST_SCALE",
        )
        kernel_assert(
            gate_clamp_upper_limit is None and gate_clamp_lower_limit is None and up_clamp_upper_limit is None
            and up_clamp_lower_limit is None,
            "fp8 row: clamps not supported",
        )
        gup_scale_2d = gate_up_proj_scale.reshape((E, GUP_PROJ_DIM * I_TP))
        down_scale_2d = down_proj_scale.reshape((E, H))
    WEIGHT_DGE = nisa.dge_mode.hwdge if hwdge_weights else nisa.dge_mode.unknown
    # row_scale_mode: row_scale_mode bit 1 = gate/up row scales of all experts loaded once per call (gs_all, one DMA) and sliced per
    # block on chip; bit 2 = down-scale broadcast by 4 small DMAs + one nc_stream_shuffle. Same fp32 bits -> bit-equal.
    kernel_assert(row_scale_mode in (0, 1, 2, 3), "row_scale_mode must be 0..3")
    kernel_assert(row_scale_mode == 0 or FP8_ROW, "row_scale_mode needs the FP8 row path (gate_up_proj_scale / down_proj_scale)")
    # sched (see the header): bits 1 Q / 2 P / 4 T / 8 M. 0 = row_scale_mode alone.
    kernel_assert(sched in range(128), "sched must be 0..127")
    kernel_assert(sched == 0 or FP8_ROW, "sched needs the FP8 row path")
    kernel_assert(not (sched & 4) or (sched & 2), "sched bit 4 (T) needs bit 2 (P)")
    kernel_assert(not (sched & 2) or not skip_dma.skip_weight, "sched bit 2 (P): skip_weight not supported")
    kernel_assert(not (sched & 16) or ((sched & 2) and (row_scale_mode & 2)), "sched bit 16 (D) needs bit 2 and row_scale_mode 2")
    kernel_assert(not (sched & 2) or (sched & 16) or not (row_scale_mode & 2), "sched bit 2 with row_scale_mode 2 needs bit 16")
    SCHED_Q, SCHED_P, SCHED_T, SCHED_M = bool(sched & 1), bool(sched & 2), bool(sched & 4), bool(sched & 8)
    SCHED_D = bool(sched & 16)
    SCHED_Z, SCHED_B = bool(sched & 32), bool(sched & 64)
    kernel_assert(not (SCHED_B and SCHED_T), "sched bit 64 (B) and bit 4 (T) are exclusive")
    ROW_SCALES = None
    if FP8_ROW and row_scale_mode:
        gs_all_tab = None
        if row_scale_mode & 1:
            kernel_assert(I_TP % TILE_SIZE == 0, "row_scale_mode bit 1: I_TP must be a multiple of 128")
            NK_GS = GUP_PROJ_DIM * (I_TP // TILE_SIZE)
            # gs_all[p, e, k] = gate_up_proj_scale[e, k * 128 + p], k = proj * G + i_tile (the per-block gs layout);
            # slot E is zero-filled so that an expert index E (the per-shard sentinel) never reads past the tile.
            gs_all_tab = nl.ndarray((TILE_SIZE, E + 1, NK_GS), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=gs_all_tab[0:TILE_SIZE, E:E + 1, 0:NK_GS], value=0.0)
            if SCHED_Q:  # sched Q: same transfer on the Activation HWDGE queue (not in front of the gathers)
                nisa.dma_copy(
                    dst=gs_all_tab[0:TILE_SIZE, 0:E, 0:NK_GS],
                    src=gup_scale_2d.ap(pattern=[[1, TILE_SIZE], [GUP_PROJ_DIM * I_TP, E], [TILE_SIZE, NK_GS]],
                                        offset=0),
                    oob_mode=nisa.oob_mode.error, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar,
                )
            else:
                nisa.dma_copy(
                    dst=gs_all_tab[0:TILE_SIZE, 0:E, 0:NK_GS],
                    src=gup_scale_2d.ap(pattern=[[1, TILE_SIZE], [GUP_PROJ_DIM * I_TP, E], [TILE_SIZE, NK_GS]], offset=0),
                    oob_mode=nisa.oob_mode.error,
                )
        ROW_SCALES = dict(gs_all=gs_all_tab, ds_shuffle=bool(row_scale_mode & 2))
    dims = DimensionSizes(T=T, H=H, B=B, E=E, N=N, I_TP=I_TP)

    cfg = Configs(
        skip_dma=skip_dma,
        compute_dtype=compute_dtype,
        scaling_mode=expert_affinities_scaling_mode,
        weight_dtype=gate_up_proj_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=is_tensor_update_accumulating,
        use_dynamic_while=False,
        linear_bias=(gate_and_up_proj_bias is not None and down_proj_bias is not None),
        activation_function=activation_function,
        is_quant=gate_up_proj_scale is not None and down_proj_scale is not None,
        fuse_gate_and_up_load=True,
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=gate_clamp_lower_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
        up_clamp_upper_limit=up_clamp_upper_limit,
    )

    inps = InputTensors(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
        down_proj_weight=down_proj_weight,
        gate_up_proj_scale=gate_up_proj_scale,
        down_proj_scale=down_proj_scale,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
    )

    # moe_cte_dyn: static/dynamic split. The dynamic region [NUM_STATIC_BLOCKS, N) is consumed in
    # groups of num_shards blocks (one per shard per iteration, same trip count on every shard), so
    # its length must be a multiple of num_shards: then the extra block a shard may take when the
    # active count is not a multiple of num_shards is still < N (and empty).
    if n_static_blocks < 0 or n_static_blocks >= N:
        NUM_STATIC_BLOCKS = N
    else:
        NUM_STATIC_BLOCKS = n_static_blocks - (N - n_static_blocks) % num_shards
        if NUM_STATIC_BLOCKS < 0:
            NUM_STATIC_BLOCKS = NUM_STATIC_BLOCKS + num_shards
    if SCHED_B:
        # sched B: one static block fewer (the last one goes to the dynamic loop); N_DYN becomes odd: the
        # out-of-range last iteration of one shard is handled in the dynamic body (dyn_oob).
        kernel_assert(0 <= n_static_blocks < N and NUM_STATIC_BLOCKS >= 1, "sched bit 64 (B) needs 0 < n_static_blocks < N")
        kernel_assert(num_shards == 2, "sched bit 64 (B): 2 shards")
        NUM_STATIC_BLOCKS = NUM_STATIC_BLOCKS - 1
    N_DYN = N - NUM_STATIC_BLOCKS
    if N_DYN > 0:
        kernel_assert(conditions != None, "moe_cte_dyn: n_static_blocks < N requires conditions")
        kernel_assert(conditions.shape[0] >= N, f"conditions must have >= N={N} entries")
        kernel_assert(
            expert_affinities_scaling_mode != common_types.ExpertAffinityScaleMode.PRE_SCALE,
            "moe_cte_dyn: the dynamic loop does not support PRE_SCALE",
        )
        kernel_assert(down_activations == None, "moe_cte_dyn: the dynamic loop does not support down_activations")
    if is_tensor_update_accumulating:
        output = nl.ndarray((dims.T, 2, dims.H), dtype=hidden_states.dtype, buffer=nl.shared_hbm)
        bwmm_output_initialization(output, shard_id=shard_id, sched_q=SCHED_Q, sched_z=SCHED_Z)
    else:
        output = nl.ndarray((dims.T, dims.H), dtype=hidden_states.dtype, buffer=nl.shared_hbm)

    # Placeholder for FP8
    gup_scale = None
    down_scale = None
    # Per-shard expert arrays cover all N blocks (static and dynamic); the static loop covers
    # NUM_STATIC_BLOCKS (== N in the original kernel).
    n_blocks_per_shard = div_ceil(N, num_shards)
    # Actual number of valid blocks for this shard under interleaved distribution
    n_blocks_this_shard = div_ceil(max(N - shard_id, 0), num_shards)
    n_shard_tile_count = div_ceil(div_ceil(NUM_STATIC_BLOCKS, num_shards), BLOCK_PARALLEL_FACTOR)
    all_block_expert_broadcasted_per_shard = nl.ndarray((1, n_blocks_per_shard), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=all_block_expert_broadcasted_per_shard, value=E)
    nisa.dma_copy(
        dst=all_block_expert_broadcasted_per_shard[0:1, 0:n_blocks_this_shard],
        src=block_to_expert.reshape((block_to_expert.shape[0], 1)).ap(
            pattern=[[1, 1], [2, n_blocks_this_shard]], offset=shard_id
        ),
    )
    all_block_expert_real = nl.ndarray((1, n_blocks_per_shard), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=all_block_expert_real, src=all_block_expert_broadcasted_per_shard)

    if skip_dma.skip_weight:
        # Convert multi-dimensional ndarray to list of ndarrays
        gup_weights_load_dst_lst = []
        for h_tile_idx in range(dims.h_tile_count):
            inner_lst = []
            for h_subtile_idx in range(dims.h_subtile_count_gup):
                tmp = nl.ndarray(
                    (TILE_SIZE, GUP_LOAD_COALESCE_FACTOR, GUP_PROJ_DIM, I_TP), dtype=weights_dtype, buffer=nl.sbuf
                )
                nisa.memset(dst=tmp, value=0)
                inner_lst.append(tmp)
            gup_weights_load_dst_lst.append(inner_lst)

        down_weights_load_dst_lst = []
        for n_i in range(dims.gup_tile_count):
            down_weights_load_dst_lst.append(nl.ndarray((TILE_SIZE, H), dtype=weights_dtype, buffer=nl.sbuf))

        is_weight_same_as_prev_hbm = compute_same_weights_block_parallel_hbm(
            N, block_to_expert=block_to_expert, num_shards=num_shards, shard_id=shard_id, shard_strat=shard_strat
        )

        on_false = nl.ndarray((1, n_blocks_per_shard), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=on_false, value=E)
        need_skip = nl.ndarray((1, n_blocks_per_shard), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=need_skip,
            src=is_weight_same_as_prev_hbm.reshape((1, n_blocks_per_shard)).ap(
                pattern=[[1, 1], [1, n_blocks_per_shard]]
            ),
        )
        nisa.tensor_copy_predicated(
            dst=all_block_expert_broadcasted_per_shard,
            src=on_false,
            predicate=need_skip,
        )
    else:
        gup_weights_load_dst_lst = None
        down_weights_load_dst_lst = None

    block_hidden_states_lst = []
    for _ in range(BLOCK_PARALLEL_FACTOR):
        inner_lst = []
        for _ in range(NUM_TILES):
            tmp = nl.ndarray((TILE_SIZE, H), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.memset(dst=tmp, value=0.0)
            inner_lst.append(tmp)
        block_hidden_states_lst.append(inner_lst)

    token_indices_lst = []
    for _ in range(BLOCK_PARALLEL_FACTOR):
        token_indices_lst.append(nl.ndarray((TILE_SIZE, NUM_TILES), dtype=nl.int32, buffer=nl.sbuf))

    # sched P: two persistent weight slots for the static blocks (gate/up, down pairs, down-scale broadcast).
    SCHED_SLOTS = None
    if SCHED_P:
        slot_g = dims.gup_tile_count
        slot_pairs = div_ceil(slot_g, 2)
        SCHED_SLOTS = []
        for _ in range(2):
            gw = []
            for _ in range(dims.h_tile_count):
                gw.append([nl.ndarray((TILE_SIZE, GUP_LOAD_COALESCE_FACTOR, GUP_PROJ_DIM, I_TP), dtype=weights_dtype,
                                      buffer=nl.sbuf) for _ in range(dims.h_subtile_count_gup)])
            dw = []
            for pair in range(slot_pairs):
                w8 = nl.ndarray((TILE_SIZE, 2, H), dtype=weights_dtype, buffer=nl.sbuf)
                # rows of w8 that no DMA writes (the missing second I tile of an odd G, or a partial I tile) must be 0;
                # they are never written later, so zero them once here (row_scale_mode alone zeroed the whole w8 per block)
                if 2 * pair + 1 >= slot_g or I_TP < TILE_SIZE * (2 * pair + 2):
                    nisa.memset(dst=w8, value=0)
                dw.append(w8)
            wsd_s = nl.ndarray((TILE_SIZE, H), dtype=nl.float32, buffer=nl.sbuf)
            SCHED_SLOTS.append((gw, dw, wsd_s))

    def _slot_load(block_expert, slot):
        """sched P: issue the weight / down-scale loads of one static block into slot `slot` (the same DMAs, same APs
        and the same DGE mode as _fp8_row_block issues for its own block)."""
        gw, dw, wsd_s = SCHED_SLOTS[slot]
        if SCHED_D:  # row_scale_mode bit 2 rows first (the shuffle that completes the broadcast runs in _fp8_row_block)
            for q in range(TILE_SIZE // 32):
                nisa.dma_copy(
                    dst=wsd_s[32 * q:32 * q + 1, 0:H],
                    src=down_scale_2d.ap(pattern=[[0, 1], [1, H]], offset=0, scalar_offset=block_expert,
                                         indirect_dim=0),
                    oob_mode=nisa.oob_mode.error, dge_mode=WEIGHT_DGE,
                )
        load_gate_up_proj_weights(gate_up_proj_weight, block_expert, weights_dtype, skip_dma, load_dst=gw,
                                  dge_mode=WEIGHT_DGE)
        for pair in range(len(dw)):
            for j in range(2):
                i_tile = 2 * pair + j
                if i_tile < dims.gup_tile_count:
                    nk = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile)
                    nisa.dma_copy(
                        dst=dw[pair][0:nk, j, 0:H],
                        src=down_proj_weight.ap(pattern=[[H, nk], [1, H]], offset=i_tile * TILE_SIZE * H,
                                                scalar_offset=block_expert),
                        oob_mode=nisa.oob_mode.error, dge_mode=WEIGHT_DGE,
                    )
        if not SCHED_D:
            nisa.dma_copy(
                dst=wsd_s[0:TILE_SIZE, 0:H],
                src=down_scale_2d.ap(pattern=[[0, TILE_SIZE], [1, H]], offset=0, scalar_offset=block_expert,
                                     indirect_dim=0),
                oob_mode=nisa.oob_mode.error, dge_mode=WEIGHT_DGE,
            )
        return SCHED_SLOTS[slot]

    # sched T: this shard's last static block (linear index) and its condition (1 = has a token), read once.
    SCHED_LAST = None
    last_cond = None
    if SCHED_T:
        kernel_assert(num_shards == 2, "sched bit 4 (T): 2 shards (the static loop's block index is 2 * linear + shard)")
        n_static_this_shard = div_ceil(max(NUM_STATIC_BLOCKS - shard_id, 0), num_shards)
        if n_static_this_shard > 0:
            SCHED_LAST = n_static_this_shard - 1
            kernel_assert(conditions != None, "sched bit 4 (T) needs conditions")
            last_cond = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=last_cond,
                src=conditions.reshape((conditions.shape[0], 1)).ap(
                    pattern=[[1, 1], [1, 1]], offset=num_shards * SCHED_LAST + shard_id
                ),
            )

    # Per-block bodies shared by the static loop and the dynamic loop (moe_cte_dyn). The static
    # loop calls them in the original order, so it emits the same instructions as nkilib.
    def _gather_transpose_block(tok_idx, bhs, bhs_T, expert_affinity_f32_lst=None, a_row=None):
        """Gather the block's hidden rows (tok_idx) into bhs and transpose them into bhs_T.
        FP8 row mode: the rows are scaled by 240/amax_t before the transposes (bhs_T is FP8) and
        a_row[p, t] = amax_t/240 (the dequant scale, broadcast over partitions) is written."""
        block_psum_tiles = div_ceil(B, PSUM_SIZE)
        free_size = min(PSUM_SIZE, B)
        for token_tile_idx in range(NUM_TILES):
            block_token_mapping = tok_idx.ap(
                pattern=[[NUM_TILES, TILE_SIZE], [1, 1]],
                offset=token_tile_idx,
            )
            nisa.dma_copy(
                dst=bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)],
                src=hidden_states.ap(
                    pattern=[[H, TILE_SIZE], [1, H]],
                    offset=0,
                    vector_offset=block_token_mapping,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
            )

            if expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.PRE_SCALE:
                nisa.tensor_scalar(
                    dst=bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)],
                    data=bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)],
                    op0=nl.multiply,
                    operand0=expert_affinity_f32_lst[token_tile_idx][0:TILE_SIZE, 0],
                    engine=nisa.vector_engine,
                )

            if FP8_ROW:
                inv_col = _fp8_row_quant_scales(bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)], a_row)
                nisa.tensor_scalar(
                    dst=bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)],
                    data=bhs[token_tile_idx][0:TILE_SIZE, nl.ds(0, H)],
                    op0=nl.multiply,
                    operand0=inv_col[0:TILE_SIZE, 0:1],
                )

        block_free_tiles = min(PSUM_SIZE // TILE_SIZE, B // TILE_SIZE)

        for token_tile_idx in range(block_psum_tiles):
            # ═══════════════════════════════════════════════════════════════════════
            # DEFINE 8 PSUM BANK BUFFERS: 2 sets × (N_PSUM_BANKS // 2) h_subtiles
            # ═══════════════════════════════════════════════════════════════════════
            num_subtiles_per_set = N_PSUM_BANKS // 2
            tmp_psum_set_0 = []
            tmp_psum_set_1 = []
            for _ in range(num_subtiles_per_set):
                tmp_psum_set_0.append(nl.ndarray((TILE_SIZE, free_size), dtype=compute_dtype, buffer=nl.psum))
                tmp_psum_set_1.append(nl.ndarray((TILE_SIZE, free_size), dtype=compute_dtype, buffer=nl.psum))

            # ═══════════════════════════════════════════════════════════════════════
            # PROCESS H_TILES IN PAIRS (fill 8 banks, then copy 8 banks)
            # ═══════════════════════════════════════════════════════════════════════
            num_pairs = (dims.h_tile_count + 1) // 2

            for h_tile_pair in range(num_pairs):
                h_tile_0 = h_tile_pair * 2  # Even h_tile → Set 0
                h_tile_1 = h_tile_pair * 2 + 1  # Odd h_tile → Set 1

                # ───────────────────────────────────────────────────────────────────
                # PHASE 1: FILL ALL 8 PSUM BANKS (all transposes first)
                # ───────────────────────────────────────────────────────────────────

                # Fill Set 0 with h_tile_0
                if h_tile_0 < dims.h_tile_count:
                    for batch_tile_idx in range(block_free_tiles):
                        input_tile_idx = block_free_tiles * token_tile_idx + batch_tile_idx
                        for h_subtile_idx in range(num_subtiles_per_set):
                            nisa.nc_transpose(
                                dst=tmp_psum_set_0[h_subtile_idx][
                                    0:TILE_SIZE, batch_tile_idx * TILE_SIZE : (batch_tile_idx + 1) * TILE_SIZE
                                ],
                                data=bhs[input_tile_idx][
                                    0:TILE_SIZE,
                                    nl.ds(TILE_SIZE * h_subtile_idx + PSUM_SIZE * h_tile_0, TILE_SIZE),
                                ],
                            )

                # Fill Set 1 with h_tile_1
                if h_tile_1 < dims.h_tile_count:
                    for batch_tile_idx in range(block_free_tiles):
                        input_tile_idx = block_free_tiles * token_tile_idx + batch_tile_idx
                        for h_subtile_idx in range(num_subtiles_per_set):
                            nisa.nc_transpose(
                                dst=tmp_psum_set_1[h_subtile_idx][
                                    0:TILE_SIZE, batch_tile_idx * TILE_SIZE : (batch_tile_idx + 1) * TILE_SIZE
                                ],
                                data=bhs[input_tile_idx][
                                    0:TILE_SIZE,
                                    nl.ds(TILE_SIZE * h_subtile_idx + PSUM_SIZE * h_tile_1, TILE_SIZE),
                                ],
                            )

                # ───────────────────────────────────────────────────────────────────
                # PHASE 2: COPY ALL 8 PSUM BANKS (close results copied together!)
                # ───────────────────────────────────────────────────────────────────

                # Copy Set 0 (h_tile_0, all h_subtiles together)
                if h_tile_0 < dims.h_tile_count:
                    for h_subtile_idx in range(num_subtiles_per_set):
                        if FP8_ROW:
                            nisa.tensor_copy(
                                dst=bhs_T[h_tile_0][h_subtile_idx // 2][0:TILE_SIZE, h_subtile_idx % 2, nl.ds(0, free_size)],
                                src=tmp_psum_set_0[h_subtile_idx],
                                engine=nisa.scalar_engine,
                            )
                        else:
                            nisa.tensor_copy(
                                dst=bhs_T[h_tile_0][h_subtile_idx][
                                    0:TILE_SIZE, token_tile_idx, nl.ds(0, free_size)
                                ],
                                src=tmp_psum_set_0[h_subtile_idx],
                                engine=nisa.scalar_engine,
                            )

                # Copy Set 1 (h_tile_1, all h_subtiles together)
                if h_tile_1 < dims.h_tile_count:
                    for h_subtile_idx in range(num_subtiles_per_set):
                        if FP8_ROW:
                            nisa.tensor_copy(
                                dst=bhs_T[h_tile_1][h_subtile_idx // 2][0:TILE_SIZE, h_subtile_idx % 2, nl.ds(0, free_size)],
                                src=tmp_psum_set_1[h_subtile_idx],
                                engine=nisa.scalar_engine,
                            )
                        else:
                            nisa.tensor_copy(
                                dst=bhs_T[h_tile_1][h_subtile_idx][
                                    0:TILE_SIZE, token_tile_idx, nl.ds(0, free_size)
                                ],
                                src=tmp_psum_set_1[h_subtile_idx],
                                engine=nisa.scalar_engine,
                            )

    def _compute_block(tok_idx, bhs_T, block_expert, real_expert, is_first_block, local_block_idx, a_row=None,
                       pre=None, static_block=False):
        """Gate/up + act + down + affinity for one block; read-modify-write of this shard's output.
        sched: pre = this block's weights already loaded (bit P); static_block = a static-loop block (bit M applies)."""
        # load bias
        if cfg.linear_bias:
            gate_up_bias_T = load_and_transpose_gup_bias(inps, dims, cfg, real_expert, skip_dma)

        if not is_first_block:
            block_old = (
                bwmm_load_old_block(
                    output,
                    tok_idx,
                    NUM_TILES,
                    compute_dtype,
                    skip_dma,
                    shard_id=shard_id,
                )
                if is_tensor_update_accumulating
                else None
            )
        else:
            block_old = []
            for alloc_idx in range(NUM_TILES):
                tmp = nl.ndarray((TILE_SIZE, H), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.memset(tmp, value=0.0)
                block_old.append(tmp)

        free_size = bhs_T[0][0].shape[-1]

        # Use original tiling for small I_TP, chunked for large I_TP
        USE_CHUNKED_I_TP = I_TP > _CHUNKED_I_TP_THRESHOLD

        if FP8_ROW:
            block_new_lst = _fp8_row_block(
                bhs_T, a_row, block_expert, real_expert, tok_idx, block_old, free_size,
                gate_up_proj_weight, down_proj_weight, gup_scale_2d, down_scale_2d, expert_affinities_masked,
                dims, E, H, I_TP, B, NUM_TILES, compute_dtype, output.dtype, activation_function, skip_dma, WEIGHT_DGE,
                ROW_SCALES, pre=pre, drop_memsets=SCHED_M and static_block,
            )
        elif not USE_CHUNKED_I_TP:
            gup_weights = load_gate_up_proj_weights(
                gate_up_proj_weight, block_expert, weights_dtype, skip_dma, load_dst=gup_weights_load_dst_lst
            )

            dp_weights = load_down_proj_weight(
                down_proj_weight, block_expert, weights_dtype, skip_dma, load_dst=down_weights_load_dst_lst
            )

            gate_and_up_proj_states_lst_psum = []
            gate_and_up_proj_states_lst_sbuf = []
            for _ in range(GUP_PROJ_DIM):
                n_psum_lst = []
                n_sbuf_lst = []
                for _ in range(dims.n_psum_tile_count):
                    gup_psum_lst = []
                    gup_sbuf_lst = []
                    for _ in range(dims.gup_tile_count):
                        gup_psum_lst.append(
                            nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum)
                        )
                        gup_sbuf_lst.append(
                            nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
                        )
                    n_psum_lst.append(gup_psum_lst)
                    n_sbuf_lst.append(gup_sbuf_lst)
                gate_and_up_proj_states_lst_psum.append(n_psum_lst)
                gate_and_up_proj_states_lst_sbuf.append(n_sbuf_lst)

            for h_tile_idx in range(dims.h_tile_count):
                for h_subtile_idx in range(dims.h_subtile_count_gup):
                    for op_idx in range(GUP_LOAD_COALESCE_FACTOR):
                        is_last_accumulation = (
                            h_tile_idx == dims.h_tile_count - 1
                            and h_subtile_idx == dims.h_subtile_count_gup - 1
                            and op_idx == 1
                        )

                        if not is_last_accumulation:
                            for i_tile_idx in range(dims.gup_tile_count):
                                num_valid_k = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile_idx)
                                for projection_idx in range(GUP_PROJ_DIM):
                                    for batch_tile_idx in range(dims.n_psum_tile_count):
                                        nisa.nc_matmul(
                                            dst=gate_and_up_proj_states_lst_psum[projection_idx][
                                                batch_tile_idx
                                            ][i_tile_idx][0:num_valid_k, nl.ds(0, free_size)],
                                            stationary=gup_weights[h_tile_idx][h_subtile_idx][
                                                nl.ds(0, TILE_SIZE),
                                                op_idx,
                                                projection_idx,
                                                nl.ds(TILE_SIZE * i_tile_idx, num_valid_k),
                                            ],
                                            moving=bhs_T[h_tile_idx][
                                                h_subtile_idx * GUP_LOAD_COALESCE_FACTOR + op_idx
                                            ][0:TILE_SIZE, batch_tile_idx, nl.ds(0, free_size)],
                                        )
                        else:
                            for i_tile_idx in range(dims.gup_tile_count + 1):
                                if i_tile_idx > 0:
                                    prev_tile = i_tile_idx - 1
                                    num_valid_k = min(TILE_SIZE, I_TP - TILE_SIZE * prev_tile)
                                    for projection_idx in range(GUP_PROJ_DIM):
                                        for batch_tile_idx in range(dims.n_psum_tile_count):
                                            nisa.tensor_copy(
                                                dst=gate_and_up_proj_states_lst_sbuf[projection_idx][
                                                    batch_tile_idx
                                                ][prev_tile][0:num_valid_k, nl.ds(0, free_size)],
                                                src=gate_and_up_proj_states_lst_psum[projection_idx][
                                                    batch_tile_idx
                                                ][prev_tile][0:num_valid_k, nl.ds(0, free_size)],
                                                engine=nisa.scalar_engine,
                                            )
                                            if cfg.linear_bias:
                                                nisa.tensor_tensor(
                                                    dst=gate_and_up_proj_states_lst_sbuf[projection_idx][
                                                        batch_tile_idx
                                                    ][prev_tile][0:TILE_SIZE, nl.ds(0, free_size)],
                                                    data1=gate_and_up_proj_states_lst_sbuf[projection_idx][
                                                        batch_tile_idx
                                                    ][prev_tile][0:TILE_SIZE, nl.ds(0, free_size)],
                                                    data2=gate_up_bias_T.ap(
                                                        pattern=[
                                                            [2 * dims.gup_tile_count, TILE_SIZE],
                                                            [0, free_size],
                                                        ],
                                                        offset=prev_tile * 2 + projection_idx,
                                                    ),
                                                    op=nl.add,
                                                )

                                if i_tile_idx < dims.gup_tile_count:
                                    num_valid_k = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile_idx)
                                    for projection_idx in range(GUP_PROJ_DIM):
                                        for batch_tile_idx in range(dims.n_psum_tile_count):
                                            nisa.nc_matmul(
                                                dst=gate_and_up_proj_states_lst_psum[projection_idx][
                                                    batch_tile_idx
                                                ][i_tile_idx][0:num_valid_k, nl.ds(0, free_size)],
                                                stationary=gup_weights[h_tile_idx][h_subtile_idx][
                                                    nl.ds(0, TILE_SIZE),
                                                    op_idx,
                                                    projection_idx,
                                                    nl.ds(TILE_SIZE * i_tile_idx, num_valid_k),
                                                ],
                                                moving=bhs_T[h_tile_idx][
                                                    h_subtile_idx * 2 + op_idx
                                                ][0:TILE_SIZE, batch_tile_idx, nl.ds(0, free_size)],
                                            )

            _clip_gate_up_projections(gate_and_up_proj_states_lst_sbuf, dims, cfg, free_size)

            # TODO: PRE_SCALE_DELAYED support is still under development
            expert_affinity_T_broadcasted = None

            intermediate_states = compute_intermediate_states(
                gate_and_up_proj_states_lst_sbuf,
                B,
                I_TP,
                compute_dtype,
                activation_function=activation_function,
                expert_affinity_T_broadcasted=expert_affinity_T_broadcasted,
                gup_scale=gup_scale,
            )

            expert_affinity_f32 = (
                calculate_expert_affinities(
                    expert_affinities_masked,
                    tok_idx,
                    real_expert,
                    E,
                    NUM_TILES,
                    compute_dtype,
                    skip_dma,
                )
                if expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.POST_SCALE
                else None
            )
            down_activations = None

            if cfg.linear_bias:
                down_bias_broadcasted = load_and_broadcast_down_bias(inps, dims, cfg, real_expert, skip_dma)
            else:
                down_bias_broadcasted = None

            block_new_lst = compute_block_output(
                intermediate_states,
                dp_weights,
                expert_affinity_f32,
                block_old,
                down_activations,
                local_block_idx,
                H,
                I_TP,
                NUM_TILES,
                output_dtype=output.dtype,
                down_bias_broadcasted=down_bias_broadcasted,
                is_tensor_update_accumulating=is_tensor_update_accumulating,
                down_scale=down_scale,
            )

        else:
            # ═══════════════════════════════════════════════════════════
            # CHUNKED PATH: load weights per I_TP chunk, fused down_proj
            # ═══════════════════════════════════════════════════════════
            I_TP_CHUNK = min(_I_TP_CHUNK_SIZE, I_TP)
            I_TP_CHUNK_TILES = div_ceil(I_TP_CHUNK, TILE_SIZE)
            N_I_CHUNKS = div_ceil(I_TP, I_TP_CHUNK)

            gate_and_up_proj_states_lst_sbuf = []
            for _ in range(GUP_PROJ_DIM):
                n_sbuf_lst = []
                for _ in range(dims.n_psum_tile_count):
                    gup_sbuf_lst = []
                    for _ in range(dims.gup_tile_count):
                        gup_sbuf_lst.append(
                            nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
                        )
                    n_sbuf_lst.append(gup_sbuf_lst)
                gate_and_up_proj_states_lst_sbuf.append(n_sbuf_lst)

            for projection_idx in range(GUP_PROJ_DIM):
                for i_chunk_idx in range(N_I_CHUNKS):
                    i_chunk_start = i_chunk_idx * I_TP_CHUNK
                    i_chunk_end = min(i_chunk_start + I_TP_CHUNK, I_TP)
                    chunk_i_tp = i_chunk_end - i_chunk_start
                    chunk_n_tiles = div_ceil(chunk_i_tp, TILE_SIZE)

                    # Load weights for this I_TP chunk: [h_outer][h_inner] each (TILE_SIZE, chunk_i_tp)
                    chunk_weights = []
                    for h_tile_idx in range(dims.h_tile_count):
                        h_inner_lst = []
                        for h_subtile_idx in range(dims.h_subtile_count_gup):
                            for op_idx in range(GUP_LOAD_COALESCE_FACTOR):
                                h_inner_lst.append(
                                    nl.ndarray(
                                        (TILE_SIZE, chunk_i_tp),
                                        dtype=gate_up_proj_weight.dtype,
                                        buffer=nl.sbuf,
                                    )
                                )
                        chunk_weights.append(h_inner_lst)

                    _, H_w, _, I_TP_w = gate_up_proj_weight.shape
                    for h_tile_idx in range(dims.h_tile_count):
                        for h_subtile_idx in range(dims.h_subtile_count_gup):
                            for op_idx in range(GUP_LOAD_COALESCE_FACTOR):
                                h_offset = (
                                    PSUM_SIZE * h_tile_idx
                                    + GUP_LOAD_COALESCE_FACTOR * TILE_SIZE * h_subtile_idx
                                    + TILE_SIZE * op_idx
                                )
                                num_h = min(TILE_SIZE, H - h_offset)
                                w_idx = h_subtile_idx * GUP_LOAD_COALESCE_FACTOR + op_idx

                                if num_h < TILE_SIZE:
                                    nisa.memset(dst=chunk_weights[h_tile_idx][w_idx], value=0.0)

                                # gate_up_proj_weight: [E, H, 2, I_TP]
                                # Access: [expert, h_offset:h_offset+num_h, projection_idx, i_chunk_start:i_chunk_end]
                                offset = h_offset * (2 * I_TP_w) + projection_idx * I_TP_w + i_chunk_start

                                nisa.dma_copy(
                                    dst=chunk_weights[h_tile_idx][w_idx][0:num_h, 0:chunk_i_tp],
                                    src=gate_up_proj_weight.ap(
                                        pattern=[
                                            [2 * I_TP_w, num_h],
                                            [1, chunk_i_tp],
                                        ],
                                        offset=offset,
                                        scalar_offset=block_expert,
                                    ),
                                    oob_mode=nisa.oob_mode.skip
                                    if skip_dma.skip_weight
                                    else nisa.oob_mode.error,
                                )

                    # Allocate psum for this chunk's i_tiles
                    chunk_psum = []
                    for _ in range(dims.n_psum_tile_count):
                        tile_lst = []
                        for _ in range(chunk_n_tiles):
                            tile_lst.append(
                                nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum)
                            )
                        chunk_psum.append(tile_lst)

                    # i_tile outer, H inner — psum accumulates across H
                    for local_i_idx in range(chunk_n_tiles):
                        i_start = TILE_SIZE * local_i_idx
                        num_i = min(TILE_SIZE, chunk_i_tp - i_start)

                        for h_tile_idx in range(dims.h_tile_count):
                            for h_subtile_idx in range(dims.h_subtile_count_gup):
                                for op_idx in range(GUP_LOAD_COALESCE_FACTOR):
                                    w_idx = h_subtile_idx * GUP_LOAD_COALESCE_FACTOR + op_idx
                                    for batch_tile_idx in range(dims.n_psum_tile_count):
                                        nisa.nc_matmul(
                                            dst=chunk_psum[batch_tile_idx][local_i_idx][
                                                0:num_i, nl.ds(0, free_size)
                                            ],
                                            stationary=chunk_weights[h_tile_idx][w_idx][
                                                nl.ds(0, TILE_SIZE),
                                                nl.ds(i_start, num_i),
                                            ],
                                            moving=bhs_T[h_tile_idx][
                                                h_subtile_idx * GUP_LOAD_COALESCE_FACTOR + op_idx
                                            ][0:TILE_SIZE, batch_tile_idx, nl.ds(0, free_size)],
                                        )

                    # Copy psum → sbuf (+ optional bias)
                    for local_i_idx in range(chunk_n_tiles):
                        global_i_idx = i_chunk_idx * I_TP_CHUNK_TILES + local_i_idx
                        num_i = min(TILE_SIZE, chunk_i_tp - TILE_SIZE * local_i_idx)
                        for batch_tile_idx in range(dims.n_psum_tile_count):
                            if cfg.linear_bias:
                                nisa.tensor_tensor(
                                    dst=gate_and_up_proj_states_lst_sbuf[projection_idx][batch_tile_idx][
                                        global_i_idx
                                    ][0:num_i, nl.ds(0, free_size)],
                                    data1=chunk_psum[batch_tile_idx][local_i_idx][0:num_i, nl.ds(0, free_size)],
                                    data2=gate_up_bias_T.ap(
                                        pattern=[
                                            [2 * dims.gup_tile_count, num_i],
                                            [0, free_size],
                                        ],
                                        offset=global_i_idx * 2 + projection_idx,
                                    ),
                                    op=nl.add,
                                )
                            else:
                                nisa.tensor_copy(
                                    dst=gate_and_up_proj_states_lst_sbuf[projection_idx][batch_tile_idx][
                                        global_i_idx
                                    ][0:num_i, nl.ds(0, free_size)],
                                    src=chunk_psum[batch_tile_idx][local_i_idx][0:num_i, nl.ds(0, free_size)],
                                )

            _clip_gate_up_projections(gate_and_up_proj_states_lst_sbuf, dims, cfg, free_size)

            # TODO: PRE_SCALE_DELAYED support is still under development
            expert_affinity_T_broadcasted = None

            # ───────────────────────────────────────────────────────────────
            # Fused per-chunk: activation + down_proj
            # ───────────────────────────────────────────────────────────────
            expert_affinity_f32 = (
                calculate_expert_affinities(
                    expert_affinities_masked,
                    tok_idx,
                    real_expert,
                    E,
                    NUM_TILES,
                    compute_dtype,
                    skip_dma,
                )
                if expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.POST_SCALE
                else None
            )
            down_activations = None

            if cfg.linear_bias:
                down_bias_broadcasted = load_and_broadcast_down_bias(inps, dims, cfg, real_expert, skip_dma)
            else:
                down_bias_broadcasted = None

            _, I_TP_w_dp, H_dp = down_proj_weight.shape

            # Save original block_old; start chunk accumulation from zeros
            original_block_old = block_old
            block_old_zero = []
            for alloc_idx in range(NUM_TILES):
                tmp = nl.ndarray((TILE_SIZE, H), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.memset(tmp, value=0.0)
                block_old_zero.append(tmp)
            block_old = block_old_zero

            for i_chunk_idx in range(N_I_CHUNKS):
                i_chunk_start = i_chunk_idx * I_TP_CHUNK
                i_chunk_end = min(i_chunk_start + I_TP_CHUNK, I_TP)
                chunk_i_tp = i_chunk_end - i_chunk_start
                chunk_n_tiles = div_ceil(chunk_i_tp, TILE_SIZE)

                # Build chunk-sized gate_and_up_proj view
                chunk_gup_sbuf = []
                for proj_idx in range(GUP_PROJ_DIM):
                    n_lst = []
                    for batch_tile_idx in range(dims.n_psum_tile_count):
                        i_lst = []
                        for local_i in range(chunk_n_tiles):
                            global_i = i_chunk_idx * I_TP_CHUNK_TILES + local_i
                            i_lst.append(gate_and_up_proj_states_lst_sbuf[proj_idx][batch_tile_idx][global_i])
                        n_lst.append(i_lst)
                    chunk_gup_sbuf.append(n_lst)

                chunk_intermediate = compute_intermediate_states(
                    chunk_gup_sbuf,
                    B,
                    chunk_i_tp,
                    compute_dtype,
                    activation_function=activation_function,
                    expert_affinity_T_broadcasted=expert_affinity_T_broadcasted,
                    gup_scale=gup_scale,
                )

                # Load down_proj weights for this chunk
                chunk_dp_weights = []
                for local_i in range(chunk_n_tiles):
                    chunk_dp_weights.append(
                        nl.ndarray((TILE_SIZE, H), dtype=down_proj_weight.dtype, buffer=nl.sbuf)
                    )
                for local_i in range(chunk_n_tiles):
                    global_i_start = i_chunk_start + TILE_SIZE * local_i
                    num_i = min(TILE_SIZE, I_TP - global_i_start)
                    if num_i < TILE_SIZE:
                        nisa.memset(dst=chunk_dp_weights[local_i], value=0.0)
                    offset_dp = global_i_start * H_dp
                    nisa.dma_copy(
                        dst=chunk_dp_weights[local_i][0:num_i, 0:H],
                        src=down_proj_weight.ap(
                            pattern=[[H_dp, num_i], [1, H_dp]],
                            offset=offset_dp,
                            scalar_offset=block_expert,
                        ),
                        oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
                    )

                # Down projection for this chunk — plain accumulation (no affinity/bias yet)
                block_new_lst = compute_block_output(
                    chunk_intermediate,
                    chunk_dp_weights,
                    None,
                    block_old,
                    down_activations,
                    local_block_idx,
                    H,
                    chunk_i_tp,
                    NUM_TILES,
                    output_dtype=output.dtype,
                    down_bias_broadcasted=None,
                    is_tensor_update_accumulating=True,
                    down_scale=down_scale,
                )
                # Use accumulated result as block_old for next chunk
                block_old = block_new_lst

            # After all chunks: block_new_lst = sum(chunk_down_proj)
            # Apply bias, then affinity scaling, then add original block_old
            if down_bias_broadcasted is not None:
                for token_tile_idx in range(NUM_TILES):
                    nisa.tensor_tensor(
                        dst=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                        data1=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                        data2=down_bias_broadcasted[0:TILE_SIZE, 0:H],
                        op=nl.add,
                    )

            if expert_affinity_f32 is not None:
                if is_tensor_update_accumulating and original_block_old is not None:
                    # final = down_result * affinity + original_block_old
                    for token_tile_idx in range(NUM_TILES):
                        nisa.scalar_tensor_tensor(
                            dst=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            data=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            op0=nl.multiply,
                            operand0=expert_affinity_f32[token_tile_idx][0:TILE_SIZE, 0],
                            op1=nl.add,
                            operand1=original_block_old[token_tile_idx][0:TILE_SIZE, 0:H],
                        )
                else:
                    for token_tile_idx in range(NUM_TILES):
                        nisa.tensor_scalar(
                            dst=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            data=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            op0=nl.multiply,
                            operand0=expert_affinity_f32[token_tile_idx][0:TILE_SIZE, 0],
                        )
            else:
                # No affinity: just add original block_old if accumulating
                if is_tensor_update_accumulating and original_block_old is not None:
                    for token_tile_idx in range(NUM_TILES):
                        nisa.tensor_tensor(
                            dst=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            data1=block_new_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                            data2=original_block_old[token_tile_idx][0:TILE_SIZE, 0:H],
                            op=nl.add,
                        )

        # Placeholder for TopK > 1 case, need to add full implementation
        if is_tensor_update_accumulating:
            for token_tile_idx in range(NUM_TILES):
                token_idx = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=token_idx,
                    src=tok_idx[0:TILE_SIZE, token_tile_idx : token_tile_idx + 1],
                    engine=nisa.scalar_engine,
                )

                nisa.dma_copy(
                    dst=output.ap(
                        pattern=[[2 * H, TILE_SIZE], [1, H]],
                        offset=shard_id * H,
                        vector_offset=token_idx,
                        indirect_dim=0,
                    ),
                    src=block_new_lst[token_tile_idx].ap(pattern=[[H, TILE_SIZE], [1, H]], offset=0),
                    oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
                )
        else:
            for token_tile_idx in range(NUM_TILES):
                token_idx = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=token_idx,
                    src=tok_idx[0:TILE_SIZE, token_tile_idx : token_tile_idx + 1],
                )

                nisa.dma_copy(
                    dst=output.ap(
                        pattern=[[H, TILE_SIZE], [1, H]], offset=0, vector_offset=token_idx, indirect_dim=0
                    ),
                    src=block_new_lst[token_tile_idx].ap(pattern=[[H, TILE_SIZE], [1, H]], offset=0),
                    oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
                )

    # STATIC LOOP
    for outer_block_iter in range(n_shard_tile_count):
        block_psum_tiles = div_ceil(B, PSUM_SIZE)
        free_size = min(PSUM_SIZE, B)
        block_hidden_states_T_lst = []
        a_row_lst = []
        for k_ in range(BLOCK_PARALLEL_FACTOR):
            if FP8_ROW:
                block_hidden_states_T_lst.append(_fp8_alloc_hidden_T(dims, free_size, weights_dtype, memset=not SCHED_M))
                a_row_lst.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf))
                continue
            a_row_lst.append(None)
            outer_lst = []
            for h_tile_idx in range(dims.h_tile_count):
                inner_lst = []
                for h_subtile_idx in range(dims.h_subtile_count):
                    tmp = nl.ndarray((TILE_SIZE, block_psum_tiles, free_size), dtype=compute_dtype, buffer=nl.sbuf)
                    nisa.memset(value=0, dst=tmp)
                    inner_lst.append(tmp)

                outer_lst.append(inner_lst)
            block_hidden_states_T_lst.append(outer_lst)
        # parallel load and transpose input
        for inner_block_iter in range(BLOCK_PARALLEL_FACTOR):
            linear_idx = outer_block_iter * BLOCK_PARALLEL_FACTOR + inner_block_iter
            block_idx = 2 * linear_idx + shard_id

            if block_idx < NUM_STATIC_BLOCKS:
                shared_block_idx = shard_strat2blk_idx(shard_strat, outer_block_iter, inner_block_iter)
                local_block_idx = shared_block_idx + shard_strat2new_blk_idx_offset(
                    shard_id, shard_strat, n_blocks_per_shard
                )

                offset = local_block_idx * B
                nisa.dma_copy(
                    dst=token_indices_lst[inner_block_iter].ap(pattern=[[NUM_TILES, TILE_SIZE], [1, NUM_TILES]]),
                    src=token_position_to_id.reshape((token_position_to_id.shape[0], 1)).ap(
                        pattern=[[1, TILE_SIZE], [TILE_SIZE, NUM_TILES]], offset=offset
                    ),
                )

                if expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.PRE_SCALE:
                    v_expert = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                    block_expert = load_block_expert(block_to_expert, local_block_idx)
                    shuffle_mask = [0] * DVE_CHANNELS_PER_BANK
                    for channel_idx in range(4):
                        nisa.nc_stream_shuffle(
                            dst=v_expert[
                                DVE_CHANNELS_PER_BANK * channel_idx : DVE_CHANNELS_PER_BANK * (channel_idx + 1), 0:1
                            ],
                            src=block_expert.ap(pattern=[[1, 1], [1, 1]], offset=0),
                            shuffle_mask=shuffle_mask,
                        )

                    expert_affinity_f32_lst = []
                    for _ in range(NUM_TILES):
                        expert_affinity_f32_lst.append(nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf))

                    for token_tile_idx in range(NUM_TILES):
                        addr = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_scalar(
                            dst=addr,
                            data=token_indices_lst[inner_block_iter][0:TILE_SIZE, token_tile_idx],
                            op0=nl.multiply,
                            operand0=E,
                        )
                        addr_fin = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=addr_fin, data1=addr, data2=v_expert, op=nl.add)

                        if skip_dma.skip_token:
                            nisa.tensor_scalar(dst=addr_fin, data=addr_fin, op0=nl.minimum, operand0=-1)

                        expert_affinity_dtype = nl.ndarray((TILE_SIZE, 1), dtype=compute_dtype, buffer=nl.sbuf)
                        if skip_dma.skip_token:
                            nisa.memset(value=0, dst=expert_affinity_dtype)

                        # nl.load with indirect indexing -> nisa.dma_copy with .ap()
                        num_cols = expert_affinities_masked.shape[1]
                        addr_fin_reshaped = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=addr_fin_reshaped, src=addr_fin[0:TILE_SIZE, 0:1])

                        nisa.dma_copy(
                            dst=expert_affinity_dtype[0:TILE_SIZE, 0:1],
                            src=expert_affinities_masked.ap(
                                pattern=[[num_cols, TILE_SIZE], [1, 1]],
                                offset=0,
                                vector_offset=addr_fin_reshaped,
                                indirect_dim=0,
                            ),
                            oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
                        )

                        # Cast to float32
                        nisa.tensor_copy(
                            dst=expert_affinity_f32_lst[token_tile_idx][0:TILE_SIZE, 0:1],
                            src=expert_affinity_dtype[0:TILE_SIZE, 0:1],
                        )

                _gather_transpose_block(
                    token_indices_lst[inner_block_iter],
                    block_hidden_states_lst[inner_block_iter],
                    block_hidden_states_T_lst[inner_block_iter],
                    expert_affinity_f32_lst if expert_affinities_scaling_mode == common_types.ExpertAffinityScaleMode.PRE_SCALE else None,
                    a_row_lst[inner_block_iter],
                )

        # sequential load weights and compute
        for inner_block_iter in range(BLOCK_PARALLEL_FACTOR):
            linear_idx = outer_block_iter * BLOCK_PARALLEL_FACTOR + inner_block_iter
            block_idx = 2 * linear_idx + shard_id
            if block_idx < NUM_STATIC_BLOCKS:
                shared_block_idx = shard_strat2blk_idx(shard_strat, outer_block_iter, inner_block_iter)
                local_block_idx = shared_block_idx + shard_strat2new_blk_idx_offset(
                    shard_id, shard_strat, n_blocks_per_shard
                )
                block_expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=block_expert, src=all_block_expert_broadcasted_per_shard[0:1, linear_idx : linear_idx + 1]
                )
                real_expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=real_expert, src=all_block_expert_real[0:1, linear_idx : linear_idx + 1])

                if not SCHED_P:
                    _compute_block(
                        token_indices_lst[inner_block_iter],
                        block_hidden_states_T_lst[inner_block_iter],
                        block_expert,
                        real_expert,
                        block_idx == shard_id,
                        local_block_idx,
                        a_row_lst[inner_block_iter],
                        static_block=True,
                    )
                else:
                    # sched P: this block's weights are in slot linear_idx % 2 (loaded one block ahead); first issue the
                    # loads of the next static block of this shard (unless it is the T-guarded last block), then compute.
                    guarded = SCHED_T and linear_idx == SCHED_LAST
                    if linear_idx == 0 and not guarded:
                        _slot_load(block_expert, 0)
                    nxt = linear_idx + 1
                    if 2 * nxt + shard_id < NUM_STATIC_BLOCKS and not (SCHED_T and nxt == SCHED_LAST):
                        nxt_expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=nxt_expert, src=all_block_expert_broadcasted_per_shard[0:1, nxt:nxt + 1])
                        _slot_load(nxt_expert, nxt % 2)
                    if not guarded:
                        _compute_block(
                            token_indices_lst[inner_block_iter],
                            block_hidden_states_T_lst[inner_block_iter],
                            block_expert,
                            real_expert,
                            block_idx == shard_id,
                            local_block_idx,
                            a_row_lst[inner_block_iter],
                            pre=SCHED_SLOTS[linear_idx % 2],
                            static_block=True,
                        )
                    else:
                        # sched T: an empty last block (conditions == 0) is skipped: no weight loads, no compute, no store
                        last_c = nisa.scalar_load(last_cond)

                        def _guarded_block(_tok=token_indices_lst[inner_block_iter],
                                         _bhsT=block_hidden_states_T_lst[inner_block_iter], _be=block_expert,
                                         _re=real_expert, _first=(block_idx == shard_id), _lbi=local_block_idx,
                                         _arow=a_row_lst[inner_block_iter], _slot=linear_idx % 2):
                            _pre = _slot_load(_be, _slot)
                            _compute_block(_tok, _bhsT, _be, _re, _first, _lbi, _arow, pre=_pre, static_block=True)

                        nl.if_else(last_c != 0, _guarded_block)
    # END OF STATIC LOOP

    # DYNAMIC LOOP (moe_cte_dyn): blocks [NUM_STATIC_BLOCKS, N), stopping after the last non-empty one.
    if N_DYN > 0:
        """
        n_active = sum(conditions[S:N]) (non-empty blocks are a prefix, so they are S .. S+n_active-1).
        Iteration i covers blocks S + i*num_shards + j, j < num_shards; shard s takes the j with the
        PING_PONG parity of s (j = (s - S) % num_shards), so it continues its static block sequence
        (and the skip_weight mask stays valid). Trip count ceil(n_active / num_shards) is the same
        on every shard; the at most num_shards-1 extra blocks are empty and < N (N_DYN % num_shards
        == 0), so their token DMAs are skipped (skip_token) and nothing is written for them.
        """
        dyn_conds = nl.ndarray((1, N_DYN), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=dyn_conds,
            src=conditions.reshape((conditions.shape[0], 1)).ap(
                pattern=[[1, 1], [1, N_DYN]], offset=NUM_STATIC_BLOCKS
            ),
        )
        dyn_n_active = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dyn_n_active, data=dyn_conds, op=nl.add, axis=1)
        dyn_trip = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        if num_shards == 1:
            nisa.tensor_copy(dst=dyn_trip, src=dyn_n_active)
        else:
            kernel_assert(num_shards == 2, "moe_cte_dyn: dynamic loop supports 1 or 2 shards")
            nisa.tensor_scalar(dst=dyn_trip, data=dyn_n_active, op0=nl.add, operand0=1)
            nisa.tensor_scalar(dst=dyn_trip, data=dyn_trip, op0=nl.right_shift, operand0=1)
        dyn_trip_reg = nisa.register_alloc()
        nisa.register_load(dyn_trip_reg, dyn_trip)

        dyn_first_block = NUM_STATIC_BLOCKS + (shard_id - NUM_STATIC_BLOCKS) % num_shards
        # Block index (for HBM reads) and this shard's linear index (for the per-shard SBUF arrays).
        dyn_block_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=dyn_block_idx, value=dyn_first_block)
        dyn_linear_idx = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.memset(dst=dyn_linear_idx, value=(dyn_first_block - shard_id) // num_shards)

        # Buffers live across iterations (allocated outside the loop body).
        dyn_token_indices = nl.ndarray((TILE_SIZE, NUM_TILES), dtype=nl.int32, buffer=nl.sbuf)
        dyn_hidden = []
        for _ in range(NUM_TILES):
            tmp = nl.ndarray((TILE_SIZE, H), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.memset(dst=tmp, value=0.0)
            dyn_hidden.append(tmp)
        dyn_psum_tiles = div_ceil(B, PSUM_SIZE)
        dyn_free_size = min(PSUM_SIZE, B)
        dyn_hidden_T = []
        dyn_a_row = None
        if FP8_ROW:
            dyn_hidden_T = _fp8_alloc_hidden_T(dims, dyn_free_size, weights_dtype)
            dyn_a_row = nl.ndarray((TILE_SIZE, dyn_free_size), dtype=nl.float32, buffer=nl.sbuf)
        else:
            for h_tile_idx in range(dims.h_tile_count):
                inner_lst = []
                for h_subtile_idx in range(dims.h_subtile_count):
                    tmp = nl.ndarray((TILE_SIZE, dyn_psum_tiles, dyn_free_size), dtype=compute_dtype, buffer=nl.sbuf)
                    nisa.memset(value=0, dst=tmp)
                    inner_lst.append(tmp)
                dyn_hidden_T.append(inner_lst)
        dyn_block_expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        tp2id_by_block = token_position_to_id.reshape((N, B))
        # sched B: can this shard's last iteration reach block index N (only when N_DYN is odd and all blocks active)?
        dyn_oob = SCHED_B and dyn_first_block + 2 * (div_ceil(N_DYN, num_shards) - 1) >= N
        if dyn_oob:
            dyn_rd_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

        def _dynamic_block_body(_iter):
            if dyn_oob:
                nisa.memset(dst=dyn_token_indices, value=-1)
                nisa.dma_copy(
                    dst=dyn_token_indices.ap(pattern=[[NUM_TILES, TILE_SIZE], [1, NUM_TILES]]),
                    src=tp2id_by_block.ap(
                        pattern=[[1, TILE_SIZE], [TILE_SIZE, NUM_TILES]],
                        offset=0,
                        scalar_offset=dyn_block_idx,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )
            else:
                nisa.dma_copy(
                    dst=dyn_token_indices.ap(pattern=[[NUM_TILES, TILE_SIZE], [1, NUM_TILES]]),
                    src=tp2id_by_block.ap(
                        pattern=[[1, TILE_SIZE], [TILE_SIZE, NUM_TILES]],
                        offset=0,
                        scalar_offset=dyn_block_idx,
                        indirect_dim=0,
                    ),
                )
            _gather_transpose_block(dyn_token_indices, dyn_hidden, dyn_hidden_T, None, dyn_a_row)
            if dyn_oob:
                nisa.tensor_scalar(dst=dyn_rd_idx, data=dyn_block_idx, op0=nl.minimum, operand0=N - 1)
                real_expert = load_block_expert(block_to_expert.reshape((N, 1)), dyn_rd_idx)
            else:
                real_expert = load_block_expert(block_to_expert.reshape((N, 1)), dyn_block_idx)
            if skip_dma.skip_weight:
                # Weight expert from the per-shard mask (E = same expert as this shard's previous
                # block, so the oob-skipped load keeps the weights already in SBUF).
                nisa.tensor_copy(
                    dst=dyn_block_expert,
                    src=all_block_expert_broadcasted_per_shard.ap(
                        pattern=[[n_blocks_per_shard, 1], [1, 1]],
                        offset=0,
                        scalar_offset=dyn_linear_idx,
                        indirect_dim=1,
                    ),
                )
                block_expert = dyn_block_expert
            else:
                block_expert = real_expert
            _compute_block(dyn_token_indices, dyn_hidden_T, block_expert, real_expert, False, 0, dyn_a_row)
            nisa.tensor_scalar(dst=dyn_block_idx, data=dyn_block_idx, op0=nl.add, operand0=num_shards)
            nisa.tensor_scalar(dst=dyn_linear_idx, data=dyn_linear_idx, op0=nl.add, operand0=1)

        nl.fori_loop(0, dyn_trip_reg, _dynamic_block_body)

    # final accumulation
    if is_tensor_update_accumulating and num_shards > 1:
        kernel_assert(num_shards == 2, "only support reducing data from 2 shards")
        reduce_tile_size = 128
        if skip_dma.skip_token:
            reduce_tiles = div_ceil(T, 128)
        else:
            reduce_tiles = div_ceil(T - 1, 128)

        nc0_tiles = reduce_tiles // num_shards
        nc1_tiles = reduce_tiles - nc0_tiles
        zeros_dummy = nl.ndarray((reduce_tile_size, 1, H), dtype=output.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zeros_dummy, value=0.0)
        if num_shards == 1:
            nisa.core_barrier(output, (0))
        elif num_shards == 2:
            nisa.core_barrier(output, (0, 1))

        if shard_id == 0:
            reduce_outputs(output, zeros_dummy, nc0_tiles, reduce_tile_size, 0, H)

        if shard_id == 1:
            reduce_outputs(output, zeros_dummy, nc1_tiles, reduce_tile_size, nc0_tiles, H)

    return output



# ---------------------------------------------------------------------------------------------
# FP8 prototype helpers (row scales, double_row). See the module docstring.
# ---------------------------------------------------------------------------------------------
FP8_MAX = 240.0  # trn2 FP8 e4m3 (IEEE-style) largest finite
FP8_AMAX_FLOOR = 1e-20  # all-zero (empty / skipped) token rows: keep the scales finite


def _fp8_alloc_hidden_T(dims, free_size, fp8_dtype, memset=True):
    """Transposed hidden states in the double_row moving layout: [h_tile][h_pair] of [128, 2, free]
    where H = 512*h_tile + 256*h_pair + 128*r + partition (the gate/up weight tile pairing).
    memset=False (sched M): no zero fill; every element is written by _gather_transpose_block before it is read."""
    out = []
    for _ in range(dims.h_tile_count):
        inner = []
        for _ in range(dims.h_subtile_count_gup):
            tmp = nl.ndarray((TILE_SIZE, GUP_LOAD_COALESCE_FACTOR, free_size), dtype=fp8_dtype, buffer=nl.sbuf)
            if memset:
                nisa.memset(value=0, dst=tmp)
            inner.append(tmp)
        out.append(inner)
    return out


def _fp8_col_to_row(col, row_dst):
    """row_dst[p, t] = col[t] for a [128, 1] fp32 column (token on partitions): broadcast the column
    over a [128, 128] tile, then transpose it on the Tensor engine."""
    sq = nl.ndarray((TILE_SIZE, TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=sq, value=1.0)
    nisa.tensor_scalar(dst=sq, data=sq, op0=nl.multiply, operand0=col[0:TILE_SIZE, 0:1])
    ps = nl.ndarray((TILE_SIZE, TILE_SIZE), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=sq)
    nisa.tensor_copy(dst=row_dst[0:TILE_SIZE, 0:TILE_SIZE], src=ps)


def _fp8_scales_from_amax(amax, a_row):
    """amax [128, 1] fp32 (per token) -> returns inv [128, 1] = 240/amax; writes a_row (amax/240 as a row)."""
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=FP8_AMAX_FLOOR)
    inv = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=amax)
    nisa.tensor_scalar(dst=inv, data=inv, op0=nl.multiply, operand0=FP8_MAX)
    if a_row is not None:
        deq = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=deq, data=amax, op0=nl.multiply, operand0=1.0 / FP8_MAX)
        _fp8_col_to_row(deq, a_row)
    return inv


def _fp8_row_quant_scales(rows, a_row):
    """rows [128 tok, F]: per-token amax over F -> (inv column, a_row)."""
    # abs_max is NeuronCore-v4 only: |x| (tensor_scalar unary abs, v3+) fused with a max reduction
    amax = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    absrows = nl.ndarray(rows.shape, dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=absrows, data=rows, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=amax)
    return _fp8_scales_from_amax(amax, a_row)


def _fp8_row_block(bhs_T, a_row, block_expert, real_expert, tok_idx, block_old, free_size,
                   gate_up_proj_weight, down_proj_weight, gup_scale_2d, down_scale_2d, expert_affinities_masked,
                   dims, E, H, I_TP, B, NUM_TILES, compute_dtype, output_dtype, activation_function, skip_dma,
                   dge=nisa.dge_mode.unknown, row_scales=None, pre=None, drop_memsets=False):
    """One block, FP8 x FP8 double_row: gate/up -> SiLU(g)*u -> per-token quant -> down -> scales,
    affinity, + block_old. Returns block_new_lst [NUM_TILES][128, H] (output dtype).
    sched: pre = (gate/up tiles, down w8 tiles, wsd) already loaded for this block (bit P; no weight / down-scale
    DMA here); drop_memsets (bit M) = zero only the t8 / w8 rows that nothing writes."""
    fp8 = gate_up_proj_weight.dtype
    G = dims.gup_tile_count  # I tiles of 128
    n_h_chunks = H // PSUM_SIZE

    # weights (FP8, no conversion) and row scales of this block's expert
    if pre is not None:
        gup_weights = pre[0]
    else:
        gup_weights = load_gate_up_proj_weights(gate_up_proj_weight, block_expert, fp8, skip_dma, load_dst=None,
                                                dge_mode=dge)
    gs = nl.ndarray((TILE_SIZE, GUP_PROJ_DIM * G), dtype=nl.float32, buffer=nl.sbuf)
    if row_scales is not None and row_scales["gs_all"] is not None:
        # row_scale_mode bit 1: this block's expert slice of the per-call table (same-dtype copy: the same fp32 bits)
        nk44 = GUP_PROJ_DIM * G
        nisa.tensor_copy(
            dst=gs[0:TILE_SIZE, 0:nk44],
            src=row_scales["gs_all"].ap(pattern=[[(E + 1) * nk44, TILE_SIZE], [1, nk44]], offset=0,
                                 scalar_offset=block_expert, indirect_dim=1),
            engine=nisa.vector_engine,
        )
    else:
        nisa.memset(dst=gs, value=0.0)
        for k in range(GUP_PROJ_DIM * G):  # column k = (proj, i_tile); partitions = I within the tile
            proj, i_tile = k // G, k % G
            nk = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile)
            nisa.dma_copy(
                dst=gs[0:nk, k:k + 1],
                src=gup_scale_2d.ap(
                    pattern=[[1, nk], [1, 1]], offset=proj * I_TP + i_tile * TILE_SIZE,
                    scalar_offset=block_expert, indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error, dge_mode=dge,
            )

    # gate/up: 2 * G accumulators [I 128, tok], K = 256 per double_row matmul
    gup_psum = []
    gup_sbuf = []
    for _ in range(GUP_PROJ_DIM):
        ps_lst = []
        sb_n = []
        sb_lst = []
        for _ in range(G):
            ps_lst.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum))
            sb_lst.append(nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf))
        sb_n.append(sb_lst)
        gup_psum.append(ps_lst)
        gup_sbuf.append(sb_n)
    # FP8 change (a): one accumulation group (proj, i_tile) at a time, K in the original order (h_tile, h_pair).
    for proj in range(GUP_PROJ_DIM):
        for i_tile in range(G):
            nk = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile)
            k = proj * G + i_tile
            for h_tile_idx in range(dims.h_tile_count):
                for h_pair in range(dims.h_subtile_count_gup):
                    nisa.nc_matmul(
                        dst=gup_psum[proj][i_tile][0:nk, nl.ds(0, free_size)],
                        stationary=gup_weights[h_tile_idx][h_pair][
                            0:TILE_SIZE, 0:GUP_LOAD_COALESCE_FACTOR, proj, nl.ds(TILE_SIZE * i_tile, nk)
                        ],
                        moving=bhs_T[h_tile_idx][h_pair][0:TILE_SIZE, 0:GUP_LOAD_COALESCE_FACTOR, nl.ds(0, free_size)],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                    )
            nisa.scalar_tensor_tensor(
                dst=gup_sbuf[proj][0][i_tile][0:nk, nl.ds(0, free_size)],
                data=gup_psum[proj][i_tile][0:nk, nl.ds(0, free_size)],
                op0=nl.multiply,
                operand0=gs[0:nk, k:k + 1],
                op1=nl.multiply,
                operand1=a_row[0:nk, nl.ds(0, free_size)],
            )

    inter = compute_intermediate_states(
        gup_sbuf, B, I_TP, compute_dtype, activation_function=activation_function,
        expert_affinity_T_broadcasted=None, gup_scale=None,
    )  # [G][I 128, tok] bf16

    # per-token amax of the intermediate over I (partition dim of inter): fold the G tiles, transpose, reduce
    m = nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=m, value=0.0)
    for i_tile in range(G):
        nk = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile)
        ab = nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ab[0:nk, 0:free_size], data=inter[i_tile][0:nk, 0:free_size], op0=nl.abs, operand0=0.0)
        nisa.tensor_tensor(dst=m[0:nk, 0:free_size], data1=m[0:nk, 0:free_size],
                           data2=ab[0:nk, 0:free_size], op=nl.maximum)
    mt = nl.ndarray((TILE_SIZE, TILE_SIZE), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=mt[0:free_size, 0:TILE_SIZE], data=m[0:TILE_SIZE, 0:free_size])
    amax2 = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=amax2, op=nl.maximum, data=mt[0:TILE_SIZE, 0:TILE_SIZE], axis=1)
    inv2_col = _fp8_scales_from_amax(amax2, None)  # amax2 now floored
    inv2_row = nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
    _fp8_col_to_row(inv2_col, inv2_row)

    n_pairs = div_ceil(G, 2)
    h8 = []
    dp8 = []
    for pair in range(n_pairs):
        t8 = nl.ndarray((TILE_SIZE, 2, free_size), dtype=fp8, buffer=nl.sbuf)
        if drop_memsets:  # only the rows no tensor_tensor below writes (same zeros where the matmul reads them)
            for j in range(2):
                i_tile = 2 * pair + j
                if i_tile >= G:
                    nisa.memset(dst=t8[0:TILE_SIZE, j, 0:free_size], value=0)
                elif I_TP - TILE_SIZE * i_tile < TILE_SIZE:
                    nisa.memset(dst=t8[I_TP - TILE_SIZE * i_tile:TILE_SIZE, j, 0:free_size], value=0)
        else:
            nisa.memset(dst=t8, value=0)
        if pre is not None:
            w8 = pre[1][pair]  # loaded (and its unwritten rows zeroed once) by _slot_load
        else:
            w8 = nl.ndarray((TILE_SIZE, 2, H), dtype=fp8, buffer=nl.sbuf)
            if 2 * pair + 1 >= G or I_TP < TILE_SIZE * (2 * pair + 2):
                if drop_memsets:
                    for j in range(2):
                        i_tile = 2 * pair + j
                        if i_tile >= G:
                            nisa.memset(dst=w8[0:TILE_SIZE, j, 0:H], value=0)
                        elif I_TP - TILE_SIZE * i_tile < TILE_SIZE:
                            nisa.memset(dst=w8[I_TP - TILE_SIZE * i_tile:TILE_SIZE, j, 0:H], value=0)
                else:
                    nisa.memset(dst=w8, value=0)
        for j in range(2):
            i_tile = 2 * pair + j
            if i_tile < G:
                nk = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile)
                nisa.tensor_tensor(dst=t8[0:nk, j, 0:free_size], data1=inter[i_tile][0:nk, 0:free_size],
                                   data2=inv2_row[0:nk, 0:free_size], op=nl.multiply)
                if pre is None:
                    nisa.dma_copy(
                        dst=w8[0:nk, j, 0:H],
                        src=down_proj_weight.ap(pattern=[[H, nk], [1, H]], offset=i_tile * TILE_SIZE * H,
                                                scalar_offset=block_expert),
                        oob_mode=nisa.oob_mode.error, dge_mode=dge,
                    )
        h8.append(t8)
        dp8.append(w8)

    # down scale [H] broadcast over the 128 token partitions
    if pre is not None:
        wsd = pre[2]  # loaded by _slot_load (the same broadcast DMA)
    else:
        wsd = nl.ndarray((TILE_SIZE, H), dtype=nl.float32, buffer=nl.sbuf)
    if pre is not None:
        if row_scales is not None and row_scales["ds_shuffle"]:  # sched D: the rows were DMA'd by _slot_load; same in-place shuffle
            nisa.nc_stream_shuffle(dst=wsd[0:TILE_SIZE, 0:H], src=wsd[0:TILE_SIZE, 0:H], shuffle_mask=[0] * 32)
    elif row_scales is not None and row_scales["ds_shuffle"]:
        # row_scale_mode bit 2: the row into the first partition of each 32-partition quadrant (4 x H fp32), then one in-place
        # stream shuffle copies it to the other 31 partitions of its quadrant (data movement: the same fp32 bits).
        for q in range(TILE_SIZE // 32):
            nisa.dma_copy(
                dst=wsd[32 * q:32 * q + 1, 0:H],
                src=down_scale_2d.ap(pattern=[[0, 1], [1, H]], offset=0, scalar_offset=block_expert, indirect_dim=0),
                oob_mode=nisa.oob_mode.error, dge_mode=dge,
            )
        nisa.nc_stream_shuffle(dst=wsd[0:TILE_SIZE, 0:H], src=wsd[0:TILE_SIZE, 0:H], shuffle_mask=[0] * 32)
    else:
        nisa.dma_copy(
            dst=wsd[0:TILE_SIZE, 0:H],
            src=down_scale_2d.ap(pattern=[[0, TILE_SIZE], [1, H]], offset=0, scalar_offset=block_expert,
                                 indirect_dim=0),
            oob_mode=nisa.oob_mode.error, dge_mode=dge,
        )
    aff = calculate_expert_affinities(expert_affinities_masked, tok_idx, real_expert, E, NUM_TILES, compute_dtype, skip_dma)
    coef = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=coef, data=amax2, op0=nl.multiply, operand0=1.0 / FP8_MAX)
    nisa.tensor_tensor(dst=coef, data1=coef, data2=aff[0][0:TILE_SIZE, 0:1], op=nl.multiply)

    block_new = nl.ndarray((TILE_SIZE, H), dtype=output_dtype, buffer=nl.sbuf)
    for c in range(n_h_chunks):
        h0 = c * PSUM_SIZE
        ps = nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum)
        for pair in range(n_pairs):
            nisa.nc_matmul(
                dst=ps[0:free_size, 0:PSUM_SIZE],
                stationary=h8[pair][0:TILE_SIZE, 0:2, 0:free_size],
                moving=dp8[pair][0:TILE_SIZE, 0:2, nl.ds(h0, PSUM_SIZE)],
                perf_mode=nisa.matmul_perf_mode.double_row,
            )
        tmp = nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp, data1=ps, data2=wsd[0:TILE_SIZE, nl.ds(h0, PSUM_SIZE)], op=nl.multiply)
        nisa.scalar_tensor_tensor(
            dst=block_new[0:TILE_SIZE, nl.ds(h0, PSUM_SIZE)],
            data=tmp,
            op0=nl.multiply,
            operand0=coef[0:TILE_SIZE, 0:1],
            op1=nl.add,
            operand1=block_old[0][0:TILE_SIZE, nl.ds(h0, PSUM_SIZE)],
        )
    return [block_new]

def compute_same_weights_block_parallel_hbm(
    N: int,
    block_to_expert: nl.NkiTensor,
    num_shards: int,
    shard_id: int,
    shard_strat: BlockShardStrategy,
) -> nl.NkiTensor:
    """
    Compute weight reuse mask for block-parallel execution.

    Determines which blocks can reuse previously loaded weights by comparing
    expert indices between consecutive blocks in the sharding pattern.

    Args:
        N (int): Total number of blocks
        block_to_expert (nl.NkiTensor): Expert assignment for each block
        num_shards (int): Number of shards for parallel execution
        shard_id (int): Current shard identifier
        shard_strat (BlockShardStrategy): Block distribution strategy

    Returns:
        nl.NkiTensor: Boolean mask indicating weight reuse opportunities
    """
    kernel_assert(shard_strat == BlockShardStrategy.PING_PONG, "only support PING_PONG for right now")
    n_blocks_per_shard = div_ceil(N, num_shards)
    n_tile_minus_1 = div_ceil(n_blocks_per_shard - 1, TILE_SIZE)
    tile_size = min(TILE_SIZE, n_blocks_per_shard - 1)

    off_one_offset = 2

    # max_linear_index is the number of valid comparisons:
    #   compare block j with block j+1, where j = 0 .. max_linear_index-1
    #   Input bound: shard_id + 2*(j+1) < N  =>  j < (N - shard_id - 2) / 2
    #   Output bound: j+1 < n_blocks_per_shard  =>  j < n_blocks_per_shard - 1
    # moe_cte_dyn fix: the count is ceil((N - shard_id - 2) / 2). nkilib floors it, so when
    # N - shard_id is odd the shard's LAST comparison is never stored and its mask entry is read
    # from uninitialised private HBM: the last block may reuse the previous block's weights
    # (wrong output when that block carries tokens; worst-case routing in the NKI simulator).
    max_linear_index = (N - shard_id - off_one_offset + 1) // 2
    # Cap to ensure HBM store index j+1 stays within [0, n_blocks_per_shard)
    max_linear_index = min(max_linear_index, n_blocks_per_shard - 1)
    num_full_rows = min(tile_size, max(0, max_linear_index // n_tile_minus_1))
    num_acc_p_1 = num_full_rows
    num_acc_f_1 = n_tile_minus_1 if num_full_rows > 0 else 0

    if num_full_rows < tile_size and max_linear_index > 0:
        num_partial_f = max_linear_index % n_tile_minus_1
        num_acc_p_2 = 1 if num_partial_f > 0 else 0
        num_acc_f_2 = num_partial_f
    else:
        num_acc_p_2 = 0
        num_acc_f_2 = 0

    # ----------------------------------------------------------------
    # Allocate SBUF tensors
    # ----------------------------------------------------------------
    # Full-row tensors (partition dim always starts at 0)
    all_expert_indices = nl.ndarray(
        block_to_expert.ap(
            pattern=[[2 * n_tile_minus_1, tile_size], [2, n_tile_minus_1]],
            offset=shard_id,
        ).shape,
        dtype=nl.int32,
        buffer=nl.sbuf,
    )
    all_expert_indices_off_one = nl.ndarray((tile_size, n_tile_minus_1), dtype=nl.int32, buffer=nl.sbuf)
    is_weight_same_as_prev = nl.ndarray((tile_size, n_tile_minus_1), dtype=nl.uint8, buffer=nl.sbuf)

    # Separate 1-row tensors for partial rows so partition dim always starts at 0
    partial_expert_indices = nl.ndarray((1, n_tile_minus_1), dtype=nl.int32, buffer=nl.sbuf)
    partial_expert_indices_off_one = nl.ndarray((1, n_tile_minus_1), dtype=nl.int32, buffer=nl.sbuf)
    partial_is_weight_same = nl.ndarray((1, n_tile_minus_1), dtype=nl.uint8, buffer=nl.sbuf)

    # ----------------------------------------------------------------
    # Load expert indices for current blocks
    # ----------------------------------------------------------------
    # Pattern 1 - Full rows:
    #   Loads block_to_expert[shard_id + 2*n_tile_minus_1*p + 2*f]
    #   for p in [0, num_acc_p_1), f in [0, num_acc_f_1)
    if num_acc_p_1 > 0:
        nisa.dma_copy(
            dst=all_expert_indices[0:num_acc_p_1, 0:num_acc_f_1],
            src=block_to_expert.ap(
                pattern=[
                    [2 * n_tile_minus_1, num_acc_p_1],
                    [2, num_acc_f_1],
                ],
                offset=shard_id,
            ),
        )

    # Pattern 2 - Partial row into separate 1-row tensor:
    #   Loads block_to_expert[shard_id + 2*n_tile_minus_1*num_full_rows + 2*f]
    #   for f in [0, num_acc_f_2)
    if num_acc_p_2 > 0:
        partial_row_offset = shard_id + 2 * n_tile_minus_1 * num_full_rows
        nisa.dma_copy(
            dst=partial_expert_indices[0:1, 0:num_acc_f_2],
            src=block_to_expert.ap(
                pattern=[
                    [2 * n_tile_minus_1, 1],
                    [2, num_acc_f_2],
                ],
                offset=partial_row_offset,
            ),
        )

    # ----------------------------------------------------------------
    # Load expert indices for next blocks (offset by off_one_offset=2)
    # ----------------------------------------------------------------
    # Pattern 1 - Full rows:
    #   Loads block_to_expert[shard_id + 2 + 2*n_tile_minus_1*p + 2*f]
    #   for p in [0, num_acc_p_1), f in [0, num_acc_f_1)
    if num_acc_p_1 > 0:
        nisa.dma_copy(
            dst=all_expert_indices_off_one[0:num_acc_p_1, 0:num_acc_f_1],
            src=block_to_expert.ap(
                pattern=[
                    [2 * n_tile_minus_1, num_acc_p_1],
                    [2, num_acc_f_1],
                ],
                offset=shard_id + off_one_offset,
            ),
        )

    # Pattern 2 - Partial row into separate 1-row tensor:
    #   Loads block_to_expert[shard_id + 2 + 2*n_tile_minus_1*num_full_rows + 2*f]
    #   for f in [0, num_acc_f_2)
    if num_acc_p_2 > 0:
        partial_row_offset_off_one = shard_id + off_one_offset + 2 * n_tile_minus_1 * num_full_rows
        nisa.dma_copy(
            dst=partial_expert_indices_off_one[0:1, 0:num_acc_f_2],
            src=block_to_expert.ap(
                pattern=[
                    [2 * n_tile_minus_1, 1],
                    [2, num_acc_f_2],
                ],
                offset=partial_row_offset_off_one,
            ),
        )

    # ----------------------------------------------------------------
    # Compare: is expert[block j] == expert[block j+1]?
    # ----------------------------------------------------------------
    # Full rows
    if num_acc_p_1 > 0:
        nisa.tensor_tensor(
            data1=all_expert_indices[0:num_acc_p_1, 0:num_acc_f_1],
            data2=all_expert_indices_off_one[0:num_acc_p_1, 0:num_acc_f_1],
            op=nl.equal,
            dst=is_weight_same_as_prev[0:num_acc_p_1, 0:num_acc_f_1],
        )

    # Partial row — operates on separate 1-row tensors (partition dim = 0)
    if num_acc_p_2 > 0:
        nisa.tensor_tensor(
            data1=partial_expert_indices[0:1, 0:num_acc_f_2],
            data2=partial_expert_indices_off_one[0:1, 0:num_acc_f_2],
            op=nl.equal,
            dst=partial_is_weight_same[0:1, 0:num_acc_f_2],
        )

    # Workaround alignment issue for the equal op
    free_size = 4 - n_tile_minus_1 % 4
    zero_index = nl.ndarray((1, free_size), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(dst=zero_index, value=0)

    # ----------------------------------------------------------------
    # Store to HBM
    # ----------------------------------------------------------------
    # HBM layout: is_weight_same_as_prev_hbm[b] for b in [0, n_blocks_per_shard)
    #   b=0: always 0 (first block cannot reuse)
    #   b=j+1: result of comparing block j with block j+1
    #
    # SBUF 2D layout: linear index j = n_tile_minus_1 * p + f
    #   => HBM index = j + 1 = n_tile_minus_1 * p + f + 1
    #
    # We reuse the SAME counts from the compute phase so we only
    # store exactly what was computed — no separate HBM row counting.
    # ----------------------------------------------------------------
    is_weight_same_as_prev_hbm = nl.ndarray((n_blocks_per_shard,), dtype=nl.uint8, buffer=nl.private_hbm)

    # Store index 0 = 0 (first block can never reuse weights)
    nisa.dma_copy(dst=is_weight_same_as_prev_hbm[0:1], src=zero_index[0:1, 0:1])

    # Store full rows:
    #   HBM[n_tile_minus_1 * p + f + 1] = is_weight_same_as_prev[p, f]
    #   for p in [0, num_acc_p_1), f in [0, num_acc_f_1)
    if num_acc_p_1 > 0:
        nisa.dma_copy(
            dst=is_weight_same_as_prev_hbm.ap(
                pattern=[
                    [n_tile_minus_1, num_acc_p_1],
                    [1, num_acc_f_1],
                ],
                offset=1,
            ),
            src=is_weight_same_as_prev[0:num_acc_p_1, 0:num_acc_f_1],
        )

    # Store partial row:
    #   HBM[n_tile_minus_1 * num_full_rows + f + 1] = partial_is_weight_same[0, f]
    #   for f in [0, num_acc_f_2)
    if num_acc_p_2 > 0:
        partial_row_offset_hbm = 1 + n_tile_minus_1 * num_full_rows
        nisa.dma_copy(
            dst=is_weight_same_as_prev_hbm.ap(
                pattern=[
                    [n_tile_minus_1, 1],
                    [1, num_acc_f_2],
                ],
                offset=partial_row_offset_hbm,
            ),
            src=partial_is_weight_same[0:1, 0:num_acc_f_2],
        )

    return is_weight_same_as_prev_hbm


def load_down_proj_weight(
    down_proj_weight: nl.NkiTensor,
    block_expert: nl.NkiTensor,
    compute_dtype,
    skip_dma: SkipMode = SkipMode(),
    load_dst: Optional[list] = None,
) -> list:
    """
    Load down projection weights.

    Args:
        down_proj_weight: Weight tensor with shape [E, I_TP, H]
        block_expert: Expert index tensor with shape (1, 1) in SBUF
        compute_dtype: Compute data type
        skip_dma: DMA skip configuration
        load_dst: Optional pre-allocated destination list

    Returns:
        List of weight tensors [gup_n_tile] each with shape (TILE_SIZE, H)

    Notes:
        - Assumes I_TP is divisible by 16 for vector operations
        - Partial tiles are zero-padded
        - Uses scalar_offset for dynamic expert indexing
    """
    kernel_assert(len(down_proj_weight.shape) == 3, "Unsupported down_proj_weight layout, should be [E, I_TP, H]")
    _, I_TP, H = down_proj_weight.shape
    kernel_assert(
        I_TP % 16 == 0, "Vector DGE expects the partition dimension to be either 1 or a multiple of 16. Please pad it."
    )

    gup_n_tile = div_ceil(I_TP, TILE_SIZE)

    if load_dst is None:
        load_dst = []
        for alloc_idx in range(gup_n_tile):
            load_dst.append(nl.ndarray((TILE_SIZE, H), dtype=down_proj_weight.dtype, buffer=nl.sbuf))

    if down_proj_weight.dtype != compute_dtype:
        dp_weights = []
        for alloc_idx in range(gup_n_tile):
            dp_weights.append(nl.ndarray((TILE_SIZE, H), dtype=compute_dtype, buffer=nl.sbuf))

    for i_tile_idx in range(gup_n_tile):
        i_start = TILE_SIZE * i_tile_idx
        num_i = min(TILE_SIZE, I_TP - i_start)

        # Initialize with zeros for masked-out elements
        if num_i < TILE_SIZE:
            if not skip_dma.skip_weight:
                nisa.memset(dst=load_dst[i_tile_idx], value=0.0)

        # Use .ap() with scalar_offset for dynamic expert indexing
        # down_proj_weight shape: [E, I_TP, H]
        # Strides: [I_TP*H, H, 1]
        # Access: [block_expert[0,0], i_start:i_start+num_i, 0:H]
        # Pattern: [[H, num_i], [1, H]] for (I_TP, H) dimensions
        # Static offset: i_start * H
        # scalar_offset: block_expert (compiler multiplies by I_TP*H)

        offset = i_start * H

        nisa.dma_copy(
            dst=load_dst[i_tile_idx][0:num_i, 0:H],
            src=down_proj_weight.ap(pattern=[[H, num_i], [1, H]], offset=offset, scalar_offset=block_expert),
            oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
        )

        # Type conversion if needed
        if down_proj_weight.dtype != compute_dtype:
            # Initialize with zeros for masked-out elements
            if num_i < TILE_SIZE:
                nisa.memset(dst=dp_weights[i_tile_idx], value=0.0)

            nisa.tensor_copy(dst=dp_weights[i_tile_idx][0:num_i, 0:H], src=load_dst[i_tile_idx][0:num_i, 0:H])

    return load_dst if down_proj_weight.dtype == compute_dtype else dp_weights


def load_gate_up_proj_weights(
    gate_up_proj_weight: nl.NkiTensor,
    block_expert: nl.NkiTensor,
    compute_dtype,
    skip_dma: SkipMode = SkipMode(),
    load_dst: Optional[list] = None,
    dge_mode=nisa.dge_mode.unknown,
) -> list:
    """
    Load gate and up projection weights.

    Args:
        gate_up_proj_weight: Weight tensor with shape [E, H, 2, I_TP]
        block_expert: Expert index tensor with shape (1, 1) in SBUF
        compute_dtype: Compute data type
        skip_dma: DMA skip configuration
        load_dst: Optional pre-allocated destination list

    Returns:
        Nested list [h_outer][h_inner] of weight tensors each with shape (TILE_SIZE, 2, I_TP)

    Notes:
        - Gate and up projections are interleaved in dimension 2
        - Partial tiles are zero-padded
        - Uses scalar_offset for dynamic expert indexing
    """
    kernel_assert(
        len(gate_up_proj_weight.shape) == 4, "Unsupported gate_up_proj_weight layout, should be [E, H, 2, I_TP]"
    )

    _, H, _, I_TP = gate_up_proj_weight.shape
    h_tile_count = div_ceil(H, PSUM_SIZE)
    h_subtile_count_gup = PSUM_SIZE // TILE_SIZE // GUP_LOAD_COALESCE_FACTOR

    if load_dst is None:
        load_dst = []
        for h_tile_idx in range(h_tile_count):
            h_j_lst = []
            for h_subtile_idx in range(h_subtile_count_gup):
                h_j_lst.append(
                    nl.ndarray(
                        (TILE_SIZE, GUP_LOAD_COALESCE_FACTOR, GUP_PROJ_DIM, I_TP),
                        dtype=gate_up_proj_weight.dtype,
                        buffer=nl.sbuf,
                    )
                )
            load_dst.append(h_j_lst)

    if gate_up_proj_weight.dtype != compute_dtype:
        gup_weights = []
        for h_tile_idx in range(h_tile_count):
            h_j_lst = []
            for h_subtile_idx in range(h_subtile_count_gup):
                h_j_lst.append(
                    nl.ndarray(
                        (TILE_SIZE, GUP_LOAD_COALESCE_FACTOR, GUP_PROJ_DIM, I_TP), dtype=compute_dtype, buffer=nl.sbuf
                    )
                )
            gup_weights.append(h_j_lst)

    for h_tile_idx in range(h_tile_count):
        for h_subtile_idx in range(h_subtile_count_gup):
            h_offset = PSUM_SIZE * h_tile_idx + GUP_LOAD_COALESCE_FACTOR * TILE_SIZE * h_subtile_idx
            h_remaining = H - h_offset
            num_h = min(TILE_SIZE, div_ceil(h_remaining, GUP_LOAD_COALESCE_FACTOR))

            # Initialize with zeros for partial tiles
            if num_h < TILE_SIZE:
                if not skip_dma.skip_weight:
                    nisa.memset(dst=load_dst[h_tile_idx][h_subtile_idx], value=0.0)

            # Use .ap() with scalar_offset for dynamic expert indexing
            # gate_up_proj_weight shape: [E, H, 2, I_TP]
            # Linearized strides: [H*2*I_TP, 2*I_TP, I_TP, 1]
            # Access: [block_expert[0,0], h_offset+p, g, i] for p∈[0,num_h), g∈[0,2), i∈[0,I_TP)
            # Pattern: [[2*I_TP, num_h], [I_TP, 2], [1, I_TP]]
            # Static offset: h_offset * 2 * I_TP
            # scalar_offset: block_expert (compiler multiplies by H*2*I_TP)

            offset = h_offset * (GUP_PROJ_DIM * I_TP)

            nisa.dma_copy(
                dst=load_dst[h_tile_idx][h_subtile_idx][0:num_h, 0:GUP_LOAD_COALESCE_FACTOR, 0:GUP_PROJ_DIM, 0:I_TP],
                src=gate_up_proj_weight.ap(
                    pattern=[
                        [GUP_PROJ_DIM * I_TP, num_h],
                        [TILE_SIZE * GUP_PROJ_DIM * I_TP, GUP_LOAD_COALESCE_FACTOR],
                        [I_TP, GUP_PROJ_DIM],
                        [1, I_TP],
                    ],
                    offset=offset,
                    scalar_offset=block_expert,
                ),
                oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
                dge_mode=dge_mode,
            )

            # Type conversion if needed
            if gate_up_proj_weight.dtype != compute_dtype:
                # Initialize with zeros for partial tiles
                if num_h < TILE_SIZE:
                    if not skip_dma.skip_weight:
                        nisa.memset(dst=gup_weights[h_tile_idx][h_subtile_idx], value=0.0)

                nisa.tensor_copy(
                    dst=gup_weights[h_tile_idx][h_subtile_idx][
                        0:num_h, 0:GUP_LOAD_COALESCE_FACTOR, 0:GUP_PROJ_DIM, 0:I_TP
                    ],
                    src=load_dst[h_tile_idx][h_subtile_idx][
                        0:num_h, 0:GUP_LOAD_COALESCE_FACTOR, 0:GUP_PROJ_DIM, 0:I_TP
                    ],
                )

    return load_dst if gate_up_proj_weight.dtype == compute_dtype else gup_weights


def compute_block_output(
    intermediate_states,
    dp_weights,
    expert_affinity,
    block_old,
    down_activations,
    block_idx,
    H,
    I_TP,
    NUM_TILES,
    output_dtype,
    is_tensor_update_accumulating,
    down_bias_broadcasted=None,
    down_scale=None,
):
    """
    Compute block output with down projection and expert affinity scaling.

    Performs down projection (intermediate @ down_weights) and applies expert
    affinity scaling with optional bias addition and accumulation.

    Args:
        intermediate_states (list): Intermediate activation states [gup_tile_count][TILE_SIZE, B]
        dp_weights (list): Down projection weights [gup_tile_count][TILE_SIZE, H]
        expert_affinity (list, optional): Expert affinities [NUM_TILES][TILE_SIZE, 1]
        block_old (list, optional): Previous block outputs for accumulation [NUM_TILES][TILE_SIZE, H]
        down_activations (nl.NkiTensor, optional): Storage for intermediate activations
        block_idx (int): Current block index
        H (int): Hidden dimension size
        I_TP (int): Intermediate dimension size
        NUM_TILES (int): Number of tiles per block
        output_dtype (nki.dtype): Output data type
        compute_dtype (nki.dtype): Computation data type
        is_tensor_update_accumulating (bool): Enable accumulation mode
        down_bias_broadcasted (nl.NkiTensor, optional): Broadcasted bias [TILE_SIZE, H]
        allocate (bool): Unused parameter
        down_scale (nl.NkiTensor, optional): Dequantization scales

    Returns:
        list: Block output tensors [NUM_TILES][TILE_SIZE, H]

    Notes:
        - Supports FP8 dequantization with down_scale
        - Accumulation mode for TopK > 1 scenarios
        - Optional bias addition before affinity scaling
    """
    block_new_lst = []
    for _ in range(NUM_TILES):
        tmp = nl.ndarray((TILE_SIZE, H), dtype=output_dtype, buffer=nl.sbuf)
        nisa.memset(tmp, value=0.0)
        block_new_lst.append(tmp)
    gup_n_tile = div_ceil(I_TP, TILE_SIZE)
    h_i_upper = div_ceil(H, TOTAL_PSUM_SIZE)
    H_NUM_PSUM_TILES = div_ceil(H, PSUM_SIZE)
    if down_bias_broadcasted is not None:
        kernel_assert(
            len(down_bias_broadcasted.shape) == 2,
            f"Expected down_bias_broadcasted to have shape [{TILE_SIZE}, {H}], got {down_bias_broadcasted.shape}",
        )
        kernel_assert(
            down_bias_broadcasted.shape[0] == TILE_SIZE,
            f"Expected down_bias_broadcasted to have shape [{TILE_SIZE}, {H}], got {down_bias_broadcasted.shape}",
        )
        kernel_assert(
            down_bias_broadcasted.shape[1] == H,
            f"Expected down_bias_broadcasted to have shape [{TILE_SIZE}, {H}], got {down_bias_broadcasted.shape}",
        )
    for token_tile_idx in range(NUM_TILES):
        for h_tile_idx in range(h_i_upper):
            buffer_type = nl.psum
            down_proj_psum_lst = []
            for _ in range(N_PSUM_BANKS):
                tmp = nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=buffer_type)
                down_proj_psum_lst.append(tmp)
            for h_subtile_idx in range(N_PSUM_BANKS):
                for i_tile_idx in range(gup_n_tile):
                    # Mask 1: H dimension - compute actual psum size
                    psum_start = TOTAL_PSUM_SIZE * h_tile_idx + PSUM_SIZE * h_subtile_idx
                    actual_psum_size = min(PSUM_SIZE, H - psum_start)

                    # Mask 2: K dimension (rows) - compute valid rows
                    # Condition: -row - TILE_SIZE*i_tile_idx + I_TP - 1 >= 0  =>  row < I_TP - TILE_SIZE*i_tile_idx
                    num_valid_k = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile_idx)
                    if actual_psum_size > 0:
                        nisa.nc_matmul(
                            stationary=intermediate_states[i_tile_idx][
                                0:num_valid_k, nl.ds(TILE_SIZE * token_tile_idx, TILE_SIZE)
                            ],
                            moving=dp_weights[i_tile_idx][nl.ds(0, num_valid_k), nl.ds(psum_start, actual_psum_size)],
                            dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                        )

                if expert_affinity is not None:
                    if is_tensor_update_accumulating:
                        if down_scale is not None:
                            idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                            if idx < H_NUM_PSUM_TILES:
                                nisa.tensor_tensor(
                                    dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data2=down_scale[0:TILE_SIZE, idx, 0:PSUM_SIZE],
                                    op=nl.multiply,
                                )
                        # down bias
                        if actual_psum_size > 0:
                            if down_bias_broadcasted is not None:
                                bias_idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                                nisa.tensor_tensor(
                                    dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                    data2=down_bias_broadcasted[
                                        0:TILE_SIZE, nl.ds(bias_idx * PSUM_SIZE, actual_psum_size)
                                    ],
                                    op=nl.add,
                                )

                            nisa.scalar_tensor_tensor(
                                dst=block_new_lst[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                                data=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                op0=nl.multiply,
                                operand0=expert_affinity[token_tile_idx][0:TILE_SIZE, 0],
                                op1=nl.add,
                                operand1=block_old[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                            )
                    else:
                        if down_scale is not None:
                            idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                            if idx < H_NUM_PSUM_TILES:
                                nisa.tensor_tensor(
                                    dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data2=down_scale[0:TILE_SIZE, idx, 0:PSUM_SIZE],
                                    op=nl.multiply,
                                )
                        # down bias
                        if actual_psum_size > 0:
                            if down_bias_broadcasted is not None:
                                bias_idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                                nisa.tensor_tensor(
                                    dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                    data2=down_bias_broadcasted[
                                        0:TILE_SIZE, nl.ds(bias_idx * PSUM_SIZE, actual_psum_size)
                                    ],
                                    op=nl.add,
                                )
                            nisa.tensor_scalar(
                                dst=block_new_lst[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                                data=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                operand0=expert_affinity[token_tile_idx][0:TILE_SIZE, 0],
                                op0=nl.multiply,
                            )
                else:
                    if is_tensor_update_accumulating:
                        if down_scale is not None:
                            idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                            if idx < H_NUM_PSUM_TILES:
                                nisa.tensor_tensor(
                                    dst=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data2=down_scale[0:TILE_SIZE, idx, 0:PSUM_SIZE],
                                    op=nl.multiply,
                                )
                        if actual_psum_size > 0:
                            nisa.tensor_tensor(
                                dst=block_new_lst[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                                data1=block_old[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                                data2=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                op=nl.add,
                            )
                    else:
                        if down_scale is not None:
                            idx = (N_PSUM_BANKS * h_tile_idx) + h_subtile_idx
                            if idx < H_NUM_PSUM_TILES:
                                nisa.tensor_tensor(
                                    dst=block_new_lst[token_tile_idx][
                                        0:TILE_SIZE,
                                        nl.ds(TOTAL_PSUM_SIZE * h_tile_idx + PSUM_SIZE * h_subtile_idx, PSUM_SIZE),
                                    ],
                                    data1=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, 0:PSUM_SIZE],
                                    data2=down_scale[0:TILE_SIZE, idx, 0:PSUM_SIZE],
                                    op=nl.multiply,
                                )
                        else:
                            if actual_psum_size > 0:
                                nisa.tensor_copy(
                                    dst=block_new_lst[token_tile_idx][0:TILE_SIZE, nl.ds(psum_start, actual_psum_size)],
                                    src=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                                )

                # checkpoint activations
                if down_activations is not None:
                    if actual_psum_size > 0:
                        output_block_start = token_tile_idx * TILE_SIZE
                        output_hidden_start = (N_PSUM_BANKS * h_tile_idx + h_subtile_idx) * PSUM_SIZE

                        nisa.dma_copy(
                            dst=down_activations[
                                block_idx,
                                nl.ds(output_block_start, TILE_SIZE),
                                nl.ds(output_hidden_start, actual_psum_size),
                            ],
                            src=down_proj_psum_lst[h_subtile_idx][0:TILE_SIZE, nl.ds(0, actual_psum_size)],
                        )

    return block_new_lst


def reduce_outputs(
    output: nl.NkiTensor, zeros: nl.NkiTensor, num_tiles: int, reduce_tile_size: int, offset: int, dim_hidden: int
):
    """Synchronize across axis=0 in output by performing FMA reduce and store.

    Args:
        output (nl.NkiTensor): Output tensor, size [T, 2, H]
        zeros (nl.NkiTensor): Zero tensor, size [reduce_tile_size, 1, H]
        num_tiles (int): Number of tiles (iterations)
        reduce_tile_size (int): Size of tile size on partition dimension
        offset (int): Output read/write offset on row
        dim_hidden (int): Hidden dimension
    """
    for tile_idx in range(num_tiles):
        tile_start = (tile_idx + offset) * reduce_tile_size
        input_reduce_tile = nl.ndarray(
            (reduce_tile_size, 1, dim_hidden),
            dtype=output.dtype,
            buffer=nl.sbuf,
        )
        nisa.dma_compute(
            srcs=[
                output[nl.ds(tile_start, reduce_tile_size), 0:1, nl.ds(0, dim_hidden)],
                output[nl.ds(tile_start, reduce_tile_size), 1:2, nl.ds(0, dim_hidden)],
            ],
            dst=input_reduce_tile,
            scales=[1.0, 1.0],
            reduce_op=nl.add,
        )
        nisa.dma_copy(dst=output[nl.ds(tile_start, reduce_tile_size), 0:1, nl.ds(0, dim_hidden)], src=input_reduce_tile)
        nisa.dma_copy(
            dst=output[nl.ds(tile_start, reduce_tile_size), 1:2, nl.ds(0, dim_hidden)],
            src=zeros,
        )


def load_and_transpose_gup_bias(inps: InputTensors, dims: DimensionSizes, cfg: Configs, block_expert, skip_dma):
    """
    Load and transpose gate/up projection bias for current expert.

    Loads bias from HBM with shape [2, I_TP] and transposes to [TILE_SIZE, 2*gup_tile_count]
    for efficient broadcasting during projection computation.

    Args:
        inps (InputTensors): Input tensor container
        dims (DimensionSizes): Dimension configuration
        cfg (Configs): Kernel configuration
        block_expert (nl.NkiTensor): Expert index for current block [1, 1]

    Returns:
        nl.NkiTensor: Transposed bias tensor [TILE_SIZE, 2*gup_tile_count] in SBUF
    """
    gate_up_bias = nl.ndarray((2, dims.I_TP), dtype=cfg.compute_dtype)
    gate_up_bias_T = nl.ndarray((TILE_SIZE, 2 * dims.gup_tile_count), dtype=cfg.compute_dtype)

    nisa.dma_copy(
        dst=gate_up_bias[nl.ds(0, 2), nl.ds(0, dims.I_TP)],
        src=inps.gate_and_up_proj_bias.ap(
            pattern=[[dims.I_TP, 2], [1, dims.I_TP]], offset=0, scalar_offset=block_expert, indirect_dim=0
        ),
        oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
    )

    # transpose
    tmp_psum = nl.ndarray((TILE_SIZE, 2 * dims.gup_tile_count), dtype=gate_up_bias.dtype, buffer=nl.psum)

    for i_tile_idx in range(dims.gup_tile_count):
        actual_f_size = min(TILE_SIZE, dims.I_TP - i_tile_idx * TILE_SIZE)
        nisa.nc_transpose(
            dst=tmp_psum[nl.ds(0, actual_f_size), nl.ds(i_tile_idx * 2, 2)],
            data=gate_up_bias[0:2, nl.ds(i_tile_idx * TILE_SIZE, actual_f_size)],
        )

    nisa.tensor_copy(
        dst=gate_up_bias_T[0:TILE_SIZE, nl.ds(0, 2 * dims.gup_tile_count)],
        src=tmp_psum[0:TILE_SIZE, nl.ds(0, 2 * dims.gup_tile_count)],
    )

    return gate_up_bias_T


def shard_strat2blk_idx(
    shard_strat: BlockShardStrategy,
    outer_block_iter: int,
    inner_block_iter: int,
) -> int:
    """
    Convert shard strategy indices to global block index.

    Args:
        shard_strat (BlockShardStrategy): Sharding strategy (HI_LO or PING_PONG)
        outer_block_iter (int): Outer block iteration index
        inner_block_iter (int): Inner block iteration index (0 to BLOCK_PARALLEL_FACTOR-1)

    Returns:
        int: Global block index
    """
    if shard_strat == BlockShardStrategy.HI_LO:
        return outer_block_iter * BLOCK_PARALLEL_FACTOR + inner_block_iter
    elif shard_strat == BlockShardStrategy.PING_PONG:
        return 2 * (outer_block_iter * BLOCK_PARALLEL_FACTOR + inner_block_iter)


def shard_strat2new_blk_idx_offset(
    shard_id: int,
    shard_strat: BlockShardStrategy,
    n_blocks_per_shard: int,
) -> int:
    """
    Calculate block index offset based on shard ID and strategy.

    Args:
        shard_id (int): Current shard identifier (0 or 1)
        shard_strat (BlockShardStrategy): Sharding strategy
        n_blocks_per_shard (int): Number of blocks per shard

    Returns:
        int: Block index offset for the current shard
    """
    if shard_strat == BlockShardStrategy.HI_LO:
        return shard_id * n_blocks_per_shard
    elif shard_strat == BlockShardStrategy.PING_PONG:
        return shard_id


def load_and_broadcast_down_bias(inps: InputTensors, dims: DimensionSizes, cfg: Configs, block_expert, skip_dma):
    """
    Load and broadcast down projection bias for the current block.

    Loads bias from HBM and broadcasts it from [1, H] to [128, H] for element-wise operations.

    Args:
        inps (InputTensors): Input tensor container
        dims (DimensionSizes): Dimension configuration
        cfg (Configs): Kernel configuration
        block_expert (nl.NkiTensor): Expert index for current block

    Returns:
        nl.NkiTensor: Broadcasted bias tensor with shape [128, H]
    """
    down_bias = nl.ndarray((1, dims.H), dtype=cfg.compute_dtype, buffer=nl.sbuf)
    nisa.memset(down_bias, value=0.0)

    nisa.dma_copy(
        dst=down_bias[0:1, nl.ds(0, dims.H)],
        src=inps.down_proj_bias.ap(
            pattern=[[dims.H, 1], [1, dims.H]], offset=0, scalar_offset=block_expert, indirect_dim=0
        ),
        oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
    )

    down_bias_broadcasted = nl.ndarray((TILE_SIZE, dims.H), dtype=cfg.compute_dtype, buffer=nl.sbuf)
    stream_shuffle_broadcast(down_bias, down_bias_broadcasted)
    return down_bias_broadcasted


def bwmm_output_initialization(output, shard_id=None, sched_q=False, sched_z=False):
    """Zero initialize buffer at `output`. Required for accumulation (top K > 1)

    Args:
        output (_type_): External memory
        shard_id (_type_, optional): Optionally provide shard ID. Defaults to None.
        sched_q: sched Q: the same zero DMAs on the Activation HWDGE queue (sharded path only).
        sched_z: sched Z: one zero tile, memset once, read by every zero DMA (sharded path only).
    """
    if sched_z and shard_id != None:
        T, _, H = output.shape
        zeros = nl.ndarray((TILE_SIZE, H), dtype=output.dtype, buffer=nl.sbuf)
        nisa.memset(zeros, value=0.0)
        for tile_idx in range(div_ceil(T, TILE_SIZE)):
            num_elements = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
            if num_elements != 1:
                if sched_q:
                    nisa.dma_copy(
                        src=zeros[0:num_elements, 0:H], dst=output[nl.ds(tile_idx * TILE_SIZE, num_elements), shard_id, 0:H],
                        dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar,
                    )
                else:
                    nisa.dma_copy(
                        src=zeros[0:num_elements, 0:H], dst=output[nl.ds(tile_idx * TILE_SIZE, num_elements), shard_id, 0:H]
                    )
        return
    if sched_q and shard_id != None:
        T, _, H = output.shape
        for tile_idx in range(div_ceil(T, TILE_SIZE)):
            zeros = nl.ndarray((TILE_SIZE, H), dtype=output.dtype, buffer=nl.sbuf)
            nisa.memset(zeros, value=0.0)
            num_elements = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
            if num_elements != 1:
                nisa.dma_copy(
                    src=zeros[0:num_elements, 0:H], dst=output[nl.ds(tile_idx * TILE_SIZE, num_elements), shard_id, 0:H],
                    dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar,
                )
        return
    if shard_id == None:
        T, H = output.shape
    else:
        T, _, H = output.shape
    for tile_idx in range(div_ceil(T, TILE_SIZE)):
        zeros = nl.ndarray((TILE_SIZE, H), dtype=output.dtype, buffer=nl.sbuf)
        nisa.memset(zeros, value=0.0)

        if shard_id != None:
            num_elements = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
            if num_elements != 1:
                nisa.dma_copy(
                    src=zeros[0:num_elements, 0:H], dst=output[nl.ds(tile_idx * TILE_SIZE, num_elements), shard_id, 0:H]
                )
        else:
            num_elements = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
            nisa.dma_copy(src=zeros[0:num_elements, 0:H], dst=output[nl.ds(tile_idx * TILE_SIZE, num_elements), 0:H])


def bwmm_load_old_block(
    output, token_indices, NUM_TILES, dtype, skip_dma: SkipMode = SkipMode(), shard_id=None, token_indices_offset=0
):
    """Loads the partially computed output hidden states for the current block's token indices."""
    H = output.shape[-1]

    block_old_lst = []
    for alloc_idx in range(NUM_TILES):
        block_old_lst.append(nl.ndarray((TILE_SIZE, H), dtype=dtype, buffer=nl.sbuf))

    for token_tile_idx in range(NUM_TILES):
        if skip_dma.skip_token:
            nisa.memset(value=0.0, dst=block_old_lst[token_tile_idx][0:TILE_SIZE, 0:H])

        block_token_mapping = nl.ndarray((TILE_SIZE, 1), dtype=token_indices.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=block_token_mapping,
            src=token_indices[
                0:TILE_SIZE, token_indices_offset + token_tile_idx : token_indices_offset + token_tile_idx + 1
            ],
        )

        if shard_id != None:
            # output shape: (num_shards, num_tokens, H)
            num_tokens = output.shape[0]

            # Pattern: [[H, TILE_SIZE], [1, H]]
            # - First dimension (indirect): TILE_SIZE iterations with stride H (row stride)
            # - Second dimension: H iterations with stride 1 (within row)
            # Offset: shard_id * num_tokens * H (to access the correct shard)
            # vector_offset: block_token_mapping (shape TILE_SIZE, 1)
            # indirect_dim: 0 (we're indirecting on the first dimension of the pattern)

            nisa.dma_copy(
                dst=block_old_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                src=output.ap(
                    pattern=[[2 * H, TILE_SIZE], [1, H]],
                    offset=shard_id * H,
                    vector_offset=block_token_mapping,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
            )
        else:
            # output shape: (num_tokens, H)
            # Pattern: [[H, TILE_SIZE], [1, H]]
            # Offset: 0
            # vector_offset: block_token_mapping
            # indirect_dim: 0

            nisa.dma_copy(
                dst=block_old_lst[token_tile_idx][0:TILE_SIZE, 0:H],
                src=output.ap(
                    pattern=[[H, TILE_SIZE], [1, H]], offset=0, vector_offset=block_token_mapping, indirect_dim=0
                ),
                oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
            )

    return block_old_lst


def _clip_gate_up_projections(gate_and_up_proj_states_lst_sbuf, dims, cfg, free_size):
    """Apply optional clamping to gate and up projection states in-place.

    Args:
        gate_and_up_proj_states_lst_sbuf (list): [GUP_PROJ_DIM][n_psum_tile_count][gup_tile_count] SBUF tensors
        dims (DimensionSizes): Dimension configuration
        cfg (Configs): Kernel configuration with clamp limits
        free_size (int): Free dimension size of each tile
    """
    if not (
        cfg.gate_clamp_upper_limit is not None
        or cfg.gate_clamp_lower_limit is not None
        or cfg.up_clamp_lower_limit is not None
        or cfg.up_clamp_upper_limit is not None
    ):
        return

    for token_tile_idx in range(dims.n_psum_tile_count):
        for i_tile_idx in range(dims.gup_tile_count):
            # Clip gate projection (index 0)
            if cfg.gate_clamp_lower_limit is not None and cfg.gate_clamp_upper_limit is not None:
                nisa.tensor_scalar(
                    dst=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                        0:TILE_SIZE, nl.ds(0, free_size)
                    ],
                    data=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                        0:TILE_SIZE, nl.ds(0, free_size)
                    ],
                    op0=nl.minimum,
                    operand0=cfg.gate_clamp_upper_limit,
                    op1=nl.maximum,
                    operand1=cfg.gate_clamp_lower_limit,
                )
            else:
                if cfg.gate_clamp_upper_limit is not None:
                    nisa.tensor_scalar(
                        dst=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        data=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        op0=nl.minimum,
                        operand0=cfg.gate_clamp_upper_limit,
                    )
                if cfg.gate_clamp_lower_limit is not None:
                    nisa.tensor_scalar(
                        dst=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        data=gate_and_up_proj_states_lst_sbuf[0][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        op0=nl.maximum,
                        operand0=cfg.gate_clamp_lower_limit,
                    )

            # Clip up projection (index 1)
            if cfg.up_clamp_upper_limit is not None and cfg.up_clamp_lower_limit is not None:
                nisa.tensor_scalar(
                    dst=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                        0:TILE_SIZE, nl.ds(0, free_size)
                    ],
                    data=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                        0:TILE_SIZE, nl.ds(0, free_size)
                    ],
                    op0=nl.minimum,
                    operand0=cfg.up_clamp_upper_limit,
                    op1=nl.maximum,
                    operand1=cfg.up_clamp_lower_limit,
                )
            else:
                if cfg.up_clamp_upper_limit is not None:
                    nisa.tensor_scalar(
                        dst=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        data=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        op0=nl.minimum,
                        operand0=cfg.up_clamp_upper_limit,
                    )
                if cfg.up_clamp_lower_limit is not None:
                    nisa.tensor_scalar(
                        dst=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        data=gate_and_up_proj_states_lst_sbuf[1][token_tile_idx][i_tile_idx][
                            0:TILE_SIZE, nl.ds(0, free_size)
                        ],
                        op0=nl.maximum,
                        operand0=cfg.up_clamp_lower_limit,
                    )
