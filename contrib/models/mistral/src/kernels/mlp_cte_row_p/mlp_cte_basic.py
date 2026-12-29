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

"""MLP CTE basic (non-MX) kernel implementation for NONE, ROW, and STATIC quantization types."""

import nki.language as nl

from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.common_types import GateUpDim
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import (
    NUM_HW_PSUM_BANKS,
    get_ceil_quotient,
    get_program_sharding_info,
    is_launched_as_spmd,
)
from nkilib.core.utils.logging import get_logger
from nkilib.core.mlp.mlp_parameters import (
    MLPParameters,
    _mlpp_has_lora,
    mlpp_has_dma_xpose,
    mlpp_has_down_projection_bias,
    mlpp_has_gate_projection_bias,
    mlpp_has_normalization,
    mlpp_has_normalization_bias,
    mlpp_has_normalization_weights,
    mlpp_has_up_projection_bias,
)
from nkilib.core.mlp.mlp_cte.mlp_cte_constants import (
    MAX_AVAILABLE_SBUF_SIZE,
    MlpBxsIndices,
    MLPCTEConstants,
    build_mlp_cte_constants,
    cleanup_mlp_cte_constants,
)
from nkilib.core.mlp.mlp_cte.mlp_cte_multi_lora import (
    _compute_cte_gate_up_lora_inter,
    _perform_down_lora_contribution,
    _prepare_cte_gate_up_lora,
)
from nkilib.core.mlp.mlp_cte.mlp_cte_sharding import (
    DimShard,
    ShardedDim,
    calculate_sharding,
    is_launch_grid_valid_for_mlp,
)
from .mlp_cte_basic_allocation import (
    allocate_down_projection_weights,
    allocate_hidden_tensor_tile,
    allocate_intermediate_tensor_tile,
    allocate_output_tensor_tile,
    allocate_src_projection_weights,
)
from nkilib.core.mlp.mlp_cte.basic.mlp_cte_basic_norm import (
    apply_normalization_if_necessary,
    cleanup_heap_for_normalization,
)
from .mlp_cte_basic_projection import (
    _perform_gate_up_projection,
    down_hidden_dma_tiles,
    load_down_row_scales,
    perform_down_projection,
    sync_down_proj_results_across_int_dim,
)
from .mlp_cte_basic_quantization import (
    begin_intermediate_row_quantization,
    end_intermediate_row_quantization,
    intermediate_row_quantize_subtile,
    perform_intermediate_quantization,
)
from .mlp_cte_basic_tensor_io import (
    begin_norm_quant,
    end_norm_quant,
    norm_quant_subtile,
    load_norm_gamma_broadcast,
    load_norm_quant_hidden_tensor_tile,
    norm_quant_fused_active,
    load_bias_vector,
    load_hidden_tensor_tile_opt_fused_add,
    load_source_projection_row_scales,
    load_vector_across_partitions,
    prepare_static_scales,
    store_half_hidden_tensor_tile,
    store_hidden_tensor_tile,
)
from .mlp_cte_basic_tile_info import (
    MLPCTEBasicTileInfo,
    get_down_proj_weights_alloc_ring_buffer_count,
    build_mlp_cte_basic_tile_info,
)
from .mlp_cte_basic_transpose import (
    transpose_intermediate_tensor_tile,
    transpose_source_tensor_tile,
)

# Gate I DMA tiles computed per BxS subtile right after that subtile's fused norm (F1).
GATE_FIRST_INT_DMA_TILES = 1

# Token counts (B x S) at which the overlapped I-shard tail (R6) is used.
R6_OVERLAP_TAIL_TOKENS = (384, 512, 768)


def mlp_cte_basic(
    mlp_params: MLPParameters,
    output_tensor_hbm: nl.NkiTensor,
    output_stored_add_tensor_hbm: nl.NkiTensor,
):
    """
    MLP CTE kernel for non-MX quantization types (NONE, ROW, STATIC).
    """
    kernel_assert(
        is_launch_grid_valid_for_mlp(),
        "Launch grid is not valid. MLP CTE only supports sharding on 1 dimension.",
    )

    top_level_interleave_degree = 1  # if mlp_params.hidden_size >= 8192 else 2
    sbm = SbufManager(
        sb_lower_bound=0,
        sb_upper_bound=MAX_AVAILABLE_SBUF_SIZE,
        logger=get_logger("mlp_cte"),
    )
    sbm.open_scope(interleave_degree=top_level_interleave_degree, name='mlp_cte_basic')

    if is_launched_as_spmd():
        _, total_programs, program_id = get_program_sharding_info()

        sharding_info = calculate_sharding(mlp_params)
        for shard_idx in range(len(sharding_info.shards)):
            shard = sharding_info.shards[shard_idx]
            _execute_on_shard(
                shard.shard_mlp_params,
                sharding_info.sharded_dim,
                shard,
                total_programs,
                program_id,
                shard_idx,
                sbm,
                output_tensor_hbm,
                output_stored_add_tensor_hbm,
            )

    else:  # No SPMD
        dim_shard = DimShard(
            dim_offset=0,
            dim_size=mlp_params.batch_size * mlp_params.sequence_len,
            shard_mlp_params=mlp_params,
        )
        _execute_on_shard(
            mlp_params,
            ShardedDim.BATCH_X_SEQUENCE_LENGTH,
            dim_shard,
            1,
            0,
            0,
            sbm,
            output_tensor_hbm,
            output_stored_add_tensor_hbm,
        )

    sbm.close_scope()  # mlp_cte_basic


def _norm_quant_gate_first(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    hidden_tile_sbuf_list: list,
    hidden_tile_scales_sbuf_list: list,
    gamma_sbuf: nl.NkiTensor,
    gate_proj_row_weight_scales_sbuf: nl.NkiTensor,
    src_proj_res_sbuf_list: list,
    sbm: SbufManager,
    src_proj_weights_sbuf_list: list,
):
    """Vendored (F1): fused norm + ROW quant in subtile-outer order with the first gate I DMA tile.

    Per BxS subtile: norm + quant, hidden transpose (into the PSUM banks that subtile's gate matmuls use later),
    then that subtile's gate matmuls + evictions of the first gate I DMA tile. The gate weight ring is allocated
    before the norm; when it holds every H tile of that I DMA tile, the weights are loaded once (with subtile 0),
    else they are reloaded per subtile. Matmul accumulation order and the eviction ops are unchanged, so the
    output is bitwise identical. Returns the schedule of the remaining gate projection (False if not applied).
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    H_DR_TILES = get_ceil_quotient(mlp_params.hidden_size, 2 * tile_info.src_proj_hidden_dim_tile.tile_size)
    FIRST = min(GATE_FIRST_INT_DMA_TILES, tile_info.src_proj_weights_int_dma_tile.tile_count)
    INT_TILES_PER_DMA = tile_info.src_proj_weights_int_dma_tile.subtile_dim_info.tile_count
    INT_DMA_TILES = tile_info.src_proj_weights_int_dma_tile.tile_count

    state = begin_norm_quant(mlp_params, tile_info, constants, indices, sbm)
    allocate_src_projection_weights(
        mlp_params,
        tile_info,
        constants,
        indices,
        src_proj_weights_sbuf_list,
        sbm.alloc_stack,
        sbm,
        ring_count=FIRST * H_DR_TILES,
    )
    resident = len(src_proj_weights_sbuf_list) >= FIRST * H_DR_TILES
    for i in range(COUNT):
        norm_quant_subtile(
            mlp_params, tile_info, constants, indices, state, i, hidden_tile_sbuf_list, hidden_tile_scales_sbuf_list,
            gamma_sbuf,
        )
        transpose_source_tensor_tile(
            mlp_params,
            tile_info,
            constants,
            indices,
            hidden_tile_sbuf_list,
            None,
            None,
            hidden_tile_sbuf_list,
            sbm,
            bxs_subtile_indices=[i],
            name_suffix=f"__sub{i}",
            # Banks of this subtile's gate matmuls and of the later subtiles: free of earlier subtiles' gate work.
            psum_banks=[b for b in range(i * INT_TILES_PER_DMA, NUM_HW_PSUM_BANKS)],
        )
        _perform_gate_up_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            GateUpDim.GATE,
            hidden_tile_sbuf_list,
            src_proj_weights_sbuf_list,
            None,
            None,
            gate_proj_row_weight_scales_sbuf,
            hidden_tile_scales_sbuf_list,
            src_proj_res_sbuf_list,
            sbm,
            schedule={
                "int_dma_tiles": [t for t in range(FIRST)],
                "bxs_subtiles": [i],
                "ring_offset": 0 if resident else i * FIRST * H_DR_TILES,
                "name_suffix": f"__first{i}",
                "load": (i == 0) or not resident,
                "matmul": True,
                "evict": True,
            },
        )
    end_norm_quant(state, sbm)
    return {
        "int_dma_tiles": [t for t in range(FIRST, INT_DMA_TILES)],
        "bxs_subtiles": None,
        "ring_offset": 0 if resident else (COUNT - 1) * FIRST * H_DR_TILES,
        "name_suffix": "",
        "load": True,
        "matmul": True,
        "evict": True,
    }


def _quant_down_first(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    program_id: int,
    src_proj_res_sbuf_list: list,
    output_tile_sbuf_list: list,
    output_tensor_hbm: nl.NkiTensor,
    sbm: SbufManager,
    down_proj_weights_sbuf_list: list,
):
    """Vendored (F4): ROW act-quant + intermediate transpose + first down hidden DMA tile per BxS subtile.

    Allocates (heap, in this order, as the stock flow) the dequant scales, the fp8 intermediate, the R6 receive
    buffers and the down weight ring, sized to hold every I tile of one hidden DMA tile so its weights are
    loaded once. Per subtile: ROW quant (same ops), intermediate transpose (PSUM banks other than the previous
    subtile's down banks), the down matmuls + eviction of the first hidden DMA tile. Then the rest of the down
    projection as stock. Closes the 'intermediate_alive' scope. Same accumulation order and ops: bitwise.
    Returns the R6 tail dict (None when the tail is not overlapped).
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    SUB = bxs_dim_tile.subtile_dim_info.tile_size
    HIDDEN_TILES_PER_DMA = tile_info.down_proj_weights_hidden_dma_tile.subtile_dim_info.tile_count
    INT_DR_TILES = get_ceil_quotient(mlp_params.intermediate_size, 2 * tile_info.down_proj_intermediate_dim_tile.tile_size)

    intermediate_dequant_scales_sbuf_list = []
    for bxs_subtile_idx in range(COUNT):
        intermediate_dequant_scales_sbuf_list.append(
            sbm.alloc_heap(
                (SUB, 1),
                dtype=nl.float32,
                name=indices.get_tensor_name('intermediate_scale_tensor', f'subbxs{bxs_subtile_idx}'),
            )
        )
    intermediate_tensor_sbuf_list = []
    allocate_intermediate_tensor_tile(
        mlp_params,
        tile_info,
        constants,
        indices,
        'intermediate_tensor',
        constants.down_proj_quant_data_type,
        intermediate_tensor_sbuf_list,
        sbm.alloc_heap,
    )
    tail = None
    if (
        constants.sharded_dim == ShardedDim.INTERMEDIATE
        and mlp_params.batch_size * mlp_params.sequence_len in R6_OVERLAP_TAIL_TOKENS
    ):
        recv_sbuf_list = []
        for bxs_subtile_idx in range(COUNT):
            recv_sbuf_list.append(
                sbm.alloc_heap(
                    (SUB, mlp_params.hidden_size // 2),
                    dtype=constants.compute_data_type,
                    buffer=nl.sbuf,
                    name=indices.get_tensor_name("other_core_result_tensor_sbuf", f"subbxs{bxs_subtile_idx}"),
                )
            )
        tail = {"recv_sbuf_list": recv_sbuf_list, "output_tensor_hbm": output_tensor_hbm}
    allocate_down_projection_weights(
        mlp_params,
        tile_info,
        constants,
        indices,
        down_proj_weights_sbuf_list,
        sbm.alloc_heap,
        sbm,
        ring_count=max(INT_DR_TILES, get_down_proj_weights_alloc_ring_buffer_count(
            constants, tile_info.down_proj_weights_hidden_dma_tile
        )),
    )
    resident = len(down_proj_weights_sbuf_list) >= INT_DR_TILES
    row_scales = load_down_row_scales(mlp_params, tile_info, constants, indices, tail, sbm)
    n_hidden_dma = len(down_hidden_dma_tiles(mlp_params, tile_info, constants, indices, tail))
    down_bias = None

    def down(hidden_dma_tiles, bxs_subtiles, load, matmul, evict, tail_step, name_suffix):
        perform_down_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            intermediate_tensor_sbuf_list,
            mlp_params.down_proj_weights_tensor,
            down_proj_weights_sbuf_list,
            down_bias,
            None,
            intermediate_dequant_scales_sbuf_list,
            output_tile_sbuf_list,
            sbm,
            tail,
            schedule={
                "hidden_dma_tiles": hidden_dma_tiles,
                "int_tiles": None,
                "bxs_subtiles": bxs_subtiles,
                "load": load,
                "matmul": matmul,
                "evict": evict,
                "tail_step": tail_step,
                "row_scales": row_scales,
                "psum": None,
                "name_suffix": name_suffix,
            },
        )

    rq_state = begin_intermediate_row_quantization(mlp_params, tile_info, constants, indices, sbm)
    for i in range(COUNT):
        intermediate_row_quantize_subtile(
            mlp_params,
            tile_info,
            constants,
            indices.bxs_tile_idx,
            i,
            rq_state,
            src_proj_res_sbuf_list,
            intermediate_tensor_sbuf_list,
            intermediate_dequant_scales_sbuf_list,
        )
        transpose_intermediate_tensor_tile(
            mlp_params,
            tile_info,
            constants,
            indices,
            intermediate_tensor_sbuf_list,
            intermediate_tensor_sbuf_list,
            sbm,
            bxs_subtile_indices=[i],
            name_suffix=f"__sub{i}",
            psum_banks=[b for b in range(NUM_HW_PSUM_BANKS) if b // HIDDEN_TILES_PER_DMA != i - 1],
        )
        down([0], [i], (i == 0) or not resident, True, True, False, f"__dfirst{i}")
    end_intermediate_row_quantization(sbm)
    sbm.close_scope()  # intermediate_alive (free src_proj_res_sbuf)

    if tail != None:
        down([0], None, False, False, False, True, "__dtail0")
    if n_hidden_dma > 1:
        down([t for t in range(1, n_hidden_dma)], None, True, True, True, True, "")
    for _ in range(len(row_scales)):
        sbm.pop_heap()  # down_weight_scale
    return tail


def _execute_on_shard(
    shard_mlp_params: MLPParameters,
    sharded_dim: ShardedDim,
    dim_shard: DimShard,
    total_programs: int,
    program_id: int,
    shard_idx: int,
    sbm: SbufManager,
    output_tensor_hbm: nl.NkiTensor,
    output_stored_add_tensor_hbm: nl.NkiTensor,
):
    constants = build_mlp_cte_constants(
        shard_mlp_params,
        sharded_dim,
        total_programs,
        sbm,
        shard_idx,
        program_id,
        dim_shard,
    )
    tile_info = build_mlp_cte_basic_tile_info(shard_mlp_params, constants, sbm.get_free_space(), sharded_dim, dim_shard)
    _mlp_cte_single_shard(
        program_id,
        shard_idx,
        shard_mlp_params,
        tile_info,
        constants,
        output_tensor_hbm,
        output_stored_add_tensor_hbm,
        sbm,
    )
    cleanup_mlp_cte_constants(shard_mlp_params, sbm)


def _mlp_cte_single_shard(
    program_id: int,
    shard_idx: int,
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    output_tensor_hbm: nl.NkiTensor,
    output_stored_add_tensor_hbm: nl.NkiTensor,
    sbm: SbufManager,
):
    # LoRA is non-quantized only: on a quantized MLP the gate/up LoRA bias would be added to the raw
    # PSUM before dequant (wrong scale), so fail loud rather than silently mis-compute.
    lora = mlp_params.lora_params
    if lora.enabled and mlp_params.quant_params.is_quant():
        raise NotImplementedError("LoRA is not supported on the quantized MLP CTE path")

    # Gate/up LoRA: select the adapters and load their B once. For each BxS tile, x @ A is computed
    # below from the normalized hidden, and the gate/up projection accumulates (x @ A) @ B into its PSUM.
    lora_state = None
    if _mlpp_has_lora(mlp_params):
        lora_state = _prepare_cte_gate_up_lora(mlp_params)

    if constants.sharded_dim == ShardedDim.BATCH_X_SEQUENCE_LENGTH:
        batch_range = 1
    else:
        batch_range = mlp_params.batch_size

    gate_proj_bias_tensor_sbuf = (
        load_bias_vector(
            mlp_params.bias_params.gate_proj_bias_tensor,
            constants.compute_data_type,
            sbm.alloc_heap,
            offset=constants.get_intermediate_offset(),
            size=mlp_params.intermediate_size,
        )
        if mlpp_has_gate_projection_bias(mlp_params)
        else None
    )
    up_proj_bias_tensor_sbuf = (
        load_bias_vector(
            mlp_params.bias_params.up_proj_bias_tensor,
            constants.compute_data_type,
            sbm.alloc_heap,
            offset=constants.get_intermediate_offset(),
            size=mlp_params.intermediate_size,
        )
        if mlpp_has_up_projection_bias(mlp_params)
        else None
    )
    down_proj_bias_tensor_sbuf = (
        load_bias_vector(
            mlp_params.bias_params.down_proj_bias_tensor,
            constants.compute_data_type,
            sbm.alloc_heap,
        )
        if mlpp_has_down_projection_bias(mlp_params)
        else None
    )

    gate_proj_row_weight_scales_sbuf = (
        load_source_projection_row_scales(
            mlp_params,
            tile_info,
            constants,
            mlp_params.quant_params.gate_w_scale,
            sbm,
            tensor_name=f"gate_proj_row_scales__shard{shard_idx}__prog{program_id}",
        )
        if mlp_params.quant_params.is_logical_quant_row() and not mlp_params.skip_gate_proj
        else None
    )
    up_proj_row_weight_scales_sbuf = (
        load_source_projection_row_scales(
            mlp_params,
            tile_info,
            constants,
            mlp_params.quant_params.up_w_scale,
            sbm,
            tensor_name=f"up_proj_row_scales__shard{shard_idx}__prog{program_id}",
        )
        if mlp_params.quant_params.is_logical_quant_row()
        else None
    )
    gate_up_proj_static_input_scales_sbuf = None
    down_proj_static_input_scales_sbuf = None
    gate_proj_static_weight_scales_sbuf = None
    up_proj_static_weight_scales_sbuf = None
    down_proj_static_weight_scales_sbuf = None
    if mlp_params.quant_params.is_logical_quant_static():
        gate_up_proj_static_input_scales_sbuf = sbm.alloc_heap(
            (nl.tile_size.pmax, 1),
            dtype=nl.float32,
            name=f'gate_up_proj_static_input_scales__shard{shard_idx}__prog{program_id}',
        )
        down_proj_static_input_scales_sbuf = sbm.alloc_heap(
            (nl.tile_size.pmax, 1),
            dtype=nl.float32,
            name=f'down_proj_static_input_scales__shard{shard_idx}__prog{program_id}',
        )
        if not mlp_params.skip_gate_proj:
            gate_proj_static_weight_scales_sbuf = sbm.alloc_heap(
                (nl.tile_size.pmax, 1),
                dtype=nl.float32,
                name=f'gate_proj_static_weight_scales__shard{shard_idx}__prog{program_id}',
            )
        up_proj_static_weight_scales_sbuf = sbm.alloc_heap(
            (nl.tile_size.pmax, 1),
            dtype=nl.float32,
            name=f'up_proj_static_weight_scales__shard{shard_idx}__prog{program_id}',
        )
        down_proj_static_weight_scales_sbuf = sbm.alloc_heap(
            (nl.tile_size.pmax, 1),
            dtype=nl.float32,
            name=f'down_proj_static_weight_scales__shard{shard_idx}__prog{program_id}',
        )
        prepare_static_scales(
            mlp_params,
            constants,
            gate_up_proj_static_input_scales_sbuf,
            down_proj_static_input_scales_sbuf,
            gate_proj_static_weight_scales_sbuf,
            up_proj_static_weight_scales_sbuf,
            down_proj_static_weight_scales_sbuf,
        )

    # Vendored (F4): with the fused norm + ROW quant, gamma is applied before quantization (broadcast tile), not
    # in the hidden transpose.
    nq_fused = norm_quant_fused_active(mlp_params)
    nq_gamma_sbuf = (
        load_norm_gamma_broadcast(
            mlp_params, constants, sbm, f"nq_gamma__shard{shard_idx}__prog{program_id}", tile_info
        )
        if nq_fused
        else None
    )
    norm_weights_tensor_sbuf = None if nq_fused else (
        load_vector_across_partitions(
            mlp_params.norm_params.normalization_weights_tensor,
            constants.norm_weights_bias_data_type,
            sbm.alloc_heap,
            tensor_name=f"norm_weights_tensor__shard{shard_idx}__prog{program_id}",
        )
        if mlpp_has_normalization_weights(mlp_params)
        else None
    )
    norm_bias_tensor_sbuf = (
        load_vector_across_partitions(
            mlp_params.norm_params.normalization_bias_tensor,
            constants.norm_weights_bias_data_type,
            sbm.alloc_heap,
            tensor_name=f"norm_bias_tensor__shard{shard_idx}__prog{program_id}",
        )
        if mlpp_has_normalization_bias(mlp_params)
        else None
    )

    for batch_idx in range(batch_range):
        for bxs_tile_idx in range(tile_info.bxs_dim_tile.tile_count):
            indices = MlpBxsIndices(program_id, shard_idx, batch_idx, bxs_tile_idx)

            # This is the alive range of the src_proj_res_sbuf tensor. In the quantized flow, it
            # can be deallocated after intermediate quantization. In the non-quantized flow, it
            # needs to stay alive until after down projection.
            sbm.open_scope(name='intermediate_alive')

            src_proj_res_sbuf_list = []
            allocate_intermediate_tensor_tile(
                mlp_params,
                tile_info,
                constants,
                indices,
                "src_proj_res_sbuf",
                constants.compute_data_type,
                src_proj_res_sbuf_list,
                sbm.alloc_stack,
            )

            sbm.open_scope(name='gate_up_projection')

            hidden_tile_sbuf_list = []
            hidden_tile_scales_sbuf_list = []
            src_proj_weights_sbuf_list = []
            gate_first_done = False
            gate_first = nq_fused and tile_info.bxs_dim_tile.subtile_dim_info.tile_count > 1
            if nq_fused:
                for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                    hidden_tile_sbuf_list.append(
                        sbm.alloc_stack(
                            (tile_info.bxs_dim_tile.subtile_dim_info.tile_size, mlp_params.hidden_size),
                            dtype=constants.src_proj_quant_data_type,
                            buffer=nl.sbuf,
                            name=indices.get_tensor_name("hidden_tensor", f"subbxs{bxs_subtile_idx}"),
                        )
                    )
                    hidden_tile_scales_sbuf_list.append(
                        sbm.alloc_stack(
                            (tile_info.bxs_dim_tile.subtile_dim_info.tile_size, 1),
                            dtype=nl.float32,
                            buffer=nl.sbuf,
                            name=indices.get_tensor_name("hidden_scale_tensor", f"subbxs{bxs_subtile_idx}"),
                        )
                    )
                if gate_first:
                    gate_first_done = _norm_quant_gate_first(
                        mlp_params,
                        tile_info,
                        constants,
                        indices,
                        hidden_tile_sbuf_list,
                        hidden_tile_scales_sbuf_list,
                        nq_gamma_sbuf,
                        gate_proj_row_weight_scales_sbuf,
                        src_proj_res_sbuf_list,
                        sbm,
                        src_proj_weights_sbuf_list,
                    )
                else:
                    load_norm_quant_hidden_tensor_tile(
                        mlp_params,
                        tile_info,
                        constants,
                        indices,
                        hidden_tile_sbuf_list,
                        hidden_tile_scales_sbuf_list,
                        nq_gamma_sbuf,
                        sbm,
                    )
            else:
                allocate_hidden_tensor_tile(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    hidden_tile_sbuf_list,
                    hidden_tile_scales_sbuf_list,
                    sbm.alloc_stack,
                    sbm.alloc_stack,
                )

                load_hidden_tensor_tile_opt_fused_add(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    hidden_tile_sbuf_list,
                    hidden_tile_scales_sbuf_list,
                    output_stored_add_tensor_hbm,
                )

                apply_normalization_if_necessary(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    hidden_tile_sbuf_list,
                    hidden_tile_sbuf_list,
                    sbm.alloc_heap,
                )

                if mlpp_has_normalization(mlp_params):
                    cleanup_heap_for_normalization(mlp_params, tile_info, sbm)

            if not gate_first:
                allocate_src_projection_weights(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    src_proj_weights_sbuf_list,
                    sbm.alloc_stack,
                    sbm,
                )
            gate_proj_weights_sbuf_list = src_proj_weights_sbuf_list
            up_proj_weights_sbuf_list = src_proj_weights_sbuf_list

            if not mlpp_has_dma_xpose(mlp_params) and not gate_first:
                transpose_source_tensor_tile(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    hidden_tile_sbuf_list,
                    norm_weights_tensor_sbuf,
                    norm_bias_tensor_sbuf,
                    hidden_tile_sbuf_list,
                    sbm,
                )

            lora_gate_delta, lora_up_delta = None, None
            if lora_state != None:
                lora_inter = _compute_cte_gate_up_lora_inter(
                    lora_state, hidden_tile_sbuf_list, mlp_params, tile_info, constants, indices
                )
                lora_gate_delta = {"inter": lora_inter["gate"], "B": lora_state["gate_B"], "rank": lora_state["rank"]}
                lora_up_delta = {"inter": lora_inter["up"], "B": lora_state["up_B"], "rank": lora_state["rank"]}

            if not mlp_params.skip_gate_proj:
                _perform_gate_up_projection(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    GateUpDim.GATE,
                    hidden_tile_sbuf_list,
                    gate_proj_weights_sbuf_list,
                    gate_proj_bias_tensor_sbuf,
                    gate_proj_static_weight_scales_sbuf,
                    gate_proj_row_weight_scales_sbuf,
                    hidden_tile_scales_sbuf_list,
                    src_proj_res_sbuf_list,
                    sbm,
                    lora_delta=lora_gate_delta,
                    schedule=gate_first_done if gate_first_done else None,
                )

            _perform_gate_up_projection(
                mlp_params,
                tile_info,
                constants,
                indices,
                GateUpDim.UP,
                hidden_tile_sbuf_list,
                up_proj_weights_sbuf_list,
                up_proj_bias_tensor_sbuf,
                up_proj_static_weight_scales_sbuf,
                up_proj_row_weight_scales_sbuf,
                hidden_tile_scales_sbuf_list,
                src_proj_res_sbuf_list,
                sbm,
                lora_delta=lora_up_delta,
            )

            sbm.close_scope()  # gate_up_projection (free hidden_tile_scales_sbuf)

            # This has to be allocated so early so that the quantized intermediate tensor and its
            # dequantization scale can be freed before this tensor gets freed.
            output_tile_sbuf_list = []
            allocate_output_tensor_tile(
                mlp_params,
                tile_info,
                constants,
                indices,
                output_tile_sbuf_list,
                sbm.alloc_heap,
            )

            # Vendored (F4): ROW quant, intermediate transpose and the first hidden DMA tile of the down projection
            # per BxS subtile, so the down matmuls start after subtile 0's act-quant instead of after all of them.
            down_proj_weights_sbuf_list = []
            down_first = (
                mlp_params.quant_params.is_quant_row()
                and tile_info.bxs_dim_tile.subtile_dim_info.tile_count > 1
                and not lora.has("down")
            )
            if down_first:
                tail = _quant_down_first(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    program_id,
                    src_proj_res_sbuf_list,
                    output_tile_sbuf_list,
                    output_tensor_hbm,
                    sbm,
                    down_proj_weights_sbuf_list,
                )
                overlap_tail = tail != None
            else:
                if mlp_params.quant_params.is_quant():
                    intermediate_dequant_scales_sbuf_list = []
                    for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                        if mlp_params.quant_params.is_quant_row():
                            intermediate_dequant_scales_sbuf = sbm.alloc_heap(
                                (tile_info.bxs_dim_tile.subtile_dim_info.tile_size, 1),
                                dtype=nl.float32,
                                name=indices.get_tensor_name('intermediate_scale_tensor', f'subbxs{bxs_subtile_idx}'),
                            )
                            intermediate_dequant_scales_sbuf_list.append(intermediate_dequant_scales_sbuf)
                    intermediate_tensor_sbuf_list = []
                    allocate_intermediate_tensor_tile(
                        mlp_params,
                        tile_info,
                        constants,
                        indices,
                        'intermediate_tensor',
                        constants.down_proj_quant_data_type,
                        intermediate_tensor_sbuf_list,
                        sbm.alloc_heap,
                    )
                    perform_intermediate_quantization(
                        mlp_params,
                        tile_info,
                        constants,
                        indices,
                        bxs_tile_idx,
                        src_proj_res_sbuf_list,
                        intermediate_tensor_sbuf_list,
                        intermediate_dequant_scales_sbuf_list,
                        down_proj_static_input_scales_sbuf,
                        sbm,
                    )
                    sbm.close_scope()  # intermediate_alive (free src_proj_res_sbuf)
                else:
                    intermediate_dequant_scales_sbuf_list = None
                    intermediate_tensor_sbuf_list = src_proj_res_sbuf_list

                # Vendored (R6): the peer's partial sums arrive during the down projection, so the receive
                # buffers (stock: allocated after it, same size) are allocated before the down weight ring.
                # Measured on trn2 (bitwise either way): faster at these token counts only; slower at 128 and >= 1024.
                overlap_tail = (
                    constants.sharded_dim == ShardedDim.INTERMEDIATE
                    and mlp_params.quant_params.is_quant()
                    and mlp_params.batch_size * mlp_params.sequence_len in R6_OVERLAP_TAIL_TOKENS
                )
                tail = None
                if overlap_tail:
                    recv_sbuf_list = []
                    for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                        recv_sbuf_list.append(
                            sbm.alloc_heap(
                                (tile_info.bxs_dim_tile.subtile_dim_info.tile_size, mlp_params.hidden_size // 2),
                                dtype=constants.compute_data_type,
                                buffer=nl.sbuf,
                                name=indices.get_tensor_name("other_core_result_tensor_sbuf", f"subbxs{bxs_subtile_idx}"),
                            )
                        )
                    tail = {"recv_sbuf_list": recv_sbuf_list, "output_tensor_hbm": output_tensor_hbm}

                down_proj_weights_sbuf_list = []
                allocate_down_projection_weights(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    down_proj_weights_sbuf_list,
                    sbm.alloc_heap,
                    sbm,
                )

                transpose_intermediate_tensor_tile(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    intermediate_tensor_sbuf_list,
                    intermediate_tensor_sbuf_list,
                    sbm,
                )

                perform_down_projection(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    intermediate_tensor_sbuf_list,
                    mlp_params.down_proj_weights_tensor,
                    down_proj_weights_sbuf_list,
                    # Sharded on I, the cores' partial sums are added together, so only program 0 adds the bias.
                    None
                    if constants.sharded_dim == ShardedDim.INTERMEDIATE and program_id != 0
                    else down_proj_bias_tensor_sbuf,
                    down_proj_static_weight_scales_sbuf,
                    intermediate_dequant_scales_sbuf_list,
                    output_tile_sbuf_list,
                    sbm,
                    tail,
                )

            # LoRA down delta (intermediate @ down_A) @ down_B, added before the cross-shard sync so
            # INTERMEDIATE-sharded partials are summed correctly.
            if lora.has("down"):
                _perform_down_lora_contribution(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    intermediate_tensor_sbuf_list,
                    output_tile_sbuf_list,
                )

            for weight_buffer_idx in range(len(down_proj_weights_sbuf_list)):
                sbm.pop_heap()
            if overlap_tail:
                for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                    sbm.pop_heap()  # other_core_result_tensor_sbuf
            if mlp_params.quant_params.is_quant():
                for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                    sbm.pop_heap()  # intermediate_tensor_sbuf
            if mlp_params.quant_params.is_quant_row():
                for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                    sbm.pop_heap()  # intermediate_dequant_scales_sbuf

            if not mlp_params.quant_params.is_quant():
                sbm.close_scope()  # intermediate_alive (free src_proj_res_sbuf)

            if overlap_tail:
                pass  # exchanged, added and stored per hidden DMA tile inside perform_down_projection
            elif constants.sharded_dim == ShardedDim.INTERMEDIATE:
                sync_down_proj_results_across_int_dim(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    output_tile_sbuf_list,
                    sbm,
                )
                store_half_hidden_tensor_tile(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    output_tile_sbuf_list,
                    output_tensor_hbm,
                )
            else:
                store_hidden_tensor_tile(
                    mlp_params,
                    tile_info,
                    constants,
                    indices,
                    output_tile_sbuf_list,
                    output_tensor_hbm,
                )

            for bxs_subtile_idx in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
                sbm.pop_heap()  # output_tile_sbuf

            sbm.increment_section()  # mlp_cte_basic

    if mlpp_has_normalization_bias(mlp_params):
        sbm.pop_heap()  # norm_bias_tensor_sbuf
    if mlpp_has_normalization_weights(mlp_params):
        sbm.pop_heap()  # norm_weights_tensor_sbuf (F4: nq_gamma_sbuf)
    if mlp_params.quant_params.is_logical_quant_row():
        sbm.pop_heap()  # gate_proj_row_weight_scales_sbuf
        sbm.pop_heap()  # up_proj_row_weight_scales_sbuf
    elif mlp_params.quant_params.is_logical_quant_static():
        sbm.pop_heap()  # gate_up_proj_static_input_scales_sbuf
        sbm.pop_heap()  # down_proj_static_input_scales_sbuf
        sbm.pop_heap()  # gate_proj_static_weight_scales_sbuf
        sbm.pop_heap()  # up_proj_static_weight_scales_sbuf
        sbm.pop_heap()  # down_proj_static_weight_scales_sbuf
    if mlpp_has_down_projection_bias(mlp_params):
        sbm.pop_heap()  # down_proj_bias_tensor_sbuf
    if mlpp_has_up_projection_bias(mlp_params):
        sbm.pop_heap()  # up_proj_bias_tensor_sbuf
    if mlpp_has_gate_projection_bias(mlp_params):
        sbm.pop_heap()  # gate_proj_bias_tensor_sbuf
