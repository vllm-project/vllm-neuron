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

"""MLP CTE basic projection operations for non-MX quantization types."""

import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.common_types import GateUpDim
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import NUM_HW_PSUM_BANKS, PSUM_BANK_SIZE, get_nl_act_fn_from_type
from nkilib.core.utils.tiled_range import TiledRange, TiledRangeIterator
from nkilib.core.mlp.mlp_parameters import MLPParameters
from nkilib.core.mlp.mlp_cte.mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from nkilib.core.mlp.mlp_cte.mlp_cte_multi_lora import _accumulate_cte_gate_up_lora
from .mlp_cte_basic_allocation import allocate_intermediate_tensor_tile
from .mlp_cte_basic_tile_info import (
    MLPCTEBasicTileInfo,
    get_down_proj_weights_row_scales_ring_buffer_count,
    get_down_weights_row_scales_tensor_info,
)


def perform_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    source_dequant_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    tail: dict | None = None,
    schedule: dict | None = None,
):
    """
    Perform down projection [BxS, I] -> [BxS, H] with optional dequantization.

    ``schedule`` (ROW only, vendored F4): ``{"hidden_dma_tiles": [...] | None, "int_tiles": [...] | None,
    "bxs_subtiles": [...] | None, "load", "matmul", "evict", "tail_step": bool, "row_scales": list,
    "psum": list | None, "name_suffix": str}`` runs only those hidden DMA tiles (processing positions) x
    double-row I tiles x BxS subtiles and the selected parts. ``row_scales`` are the down weight row scales
    loaded by load_down_row_scales; ``psum`` is the PSUM list of an accumulation group split over calls.

    Routes to standard or quantized implementation based on quantization type.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch x sequence indices for tensor naming.
        source_tile_sbuf_list (list[nl.NkiTensor]): Transposed intermediate tensors in SBUF.
        weights_tensor_hbm (nl.NkiTensor): Down projection weight matrix on HBM.
        weights_sbuf_list (list[nl.NkiTensor]): Weight buffers in SBUF.
        bias_tensor_sbuf (Optional[nl.NkiTensor]): Optional bias tensor in SBUF.
        static_scales_sbuf (Optional[nl.NkiTensor]): Optional static dequant scales in SBUF.
        source_dequant_scales_sbuf_list (Optional[list[nl.NkiTensor]]): Optional per-row dequant scales.
        output_tile_sbuf_list (list[nl.NkiTensor]): Output buffers in SBUF.
        sbm (SbufManager): SBUF memory manager.
    """
    if mlp_params.quant_params.is_quant_row() or mlp_params.quant_params.is_quant_static():
        _perform_doublerow_down_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            source_tile_sbuf_list,
            weights_tensor_hbm,
            weights_sbuf_list,
            bias_tensor_sbuf,
            static_scales_sbuf,
            source_dequant_scales_sbuf_list,
            output_tile_sbuf_list,
            sbm,
            tail,
            schedule,
        )
    else:
        kernel_assert(tail == None, "the overlapped I-shard tail is ROW/STATIC only")
        kernel_assert(schedule == None, "a split down schedule is ROW/STATIC only")
        _perform_standard_down_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            source_tile_sbuf_list,
            weights_tensor_hbm,
            weights_sbuf_list,
            bias_tensor_sbuf,
            output_tile_sbuf_list,
            sbm,
        )


def _perform_standard_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform non-quantized down projection matmul: intermediate[BxS, I] @ weights[I, H] + bias -> output[BxS, H].

    Iterates over H DMA tiles (outer) and I tiles (inner), accumulating partial products in PSUM.
    Evicts final result with optional bias addition after all I tiles are processed. Each weight DMA
    covers several H tiles, one per PSUM bank the BxS subtiles leave free.
    """
    apply_bias = bias_tensor_sbuf != None
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dma_dim_tile = tile_info.down_proj_weights_hidden_dma_tile
    int_dim_tile = tile_info.down_proj_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_SIZE = hidden_dma_dim_tile.subtile_dim_info.tile_size
    HIDDEN_TILES_PER_DMA = hidden_dma_dim_tile.subtile_dim_info.tile_count
    I_SHARD_OFFSET = constants.get_intermediate_offset()

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_dma_tiles = TiledRange(mlp_params.hidden_size, hidden_dma_dim_tile.tile_size)
    int_tiles = TiledRange(mlp_params.intermediate_size, int_dim_tile.tile_size)

    for hidden_dma_tile in hidden_dma_tiles:
        proj_results_psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_tensor = nl.ndarray(
                (nl.tile_size.pmax, nl.tile_size.psum_fmax),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                name=indices.get_tensor_name("down_psum_tensor", f"hiddendma{hidden_dma_tile.index}__bank{psum_idx}"),
            )
            proj_results_psum_list.append(psum_tensor)

        for int_tile in int_tiles:
            weights_buffer_idx = (hidden_dma_tile.index * len(int_tiles) + int_tile.index) % len(weights_sbuf_list)

            nisa.dma_copy(
                src=weights_tensor_hbm[
                    nl.ds(I_SHARD_OFFSET + int_tile.start_offset, int_tile.size),
                    nl.ds(hidden_dma_tile.start_offset, hidden_dma_tile.size),
                ],
                dst=weights_sbuf_list[weights_buffer_idx][: int_tile.size, : hidden_dma_tile.size],
                dge_mode=nisa.dge_mode.hwdge,
            )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
                source_tile_sbuf_view = source_tile_sbuf_list[bxs_subtile.index]

                for hidden_tile in TiledRange(hidden_dma_tile, H_TILE_SIZE):
                    psum_bank = bxs_subtile.index * HIDDEN_TILES_PER_DMA + hidden_tile.index

                    nisa.nc_matmul(
                        dst=proj_results_psum_list[psum_bank][0 : bxs_subtile.size, 0 : hidden_tile.size],
                        stationary=source_tile_sbuf_view.ap(
                            [
                                [source_tile_sbuf_view.shape[1], int_tile.size],
                                [1, bxs_subtile.size],
                            ],
                            offset=int_tile.start_offset,
                        ),
                        moving=weights_sbuf_list[weights_buffer_idx][
                            0 : int_tile.size,
                            nl.ds(hidden_tile.index * H_TILE_SIZE, hidden_tile.size),
                        ],
                    )

                    if int_tile.index == (int_dim_tile.tile_count - 1):
                        if apply_bias:
                            d2_tile = bias_tensor_sbuf[
                                : bxs_subtile.size,
                                nl.ds(hidden_tile.start_offset, hidden_tile.size),
                            ]

                            nisa.tensor_tensor(
                                dst=output_tile_sbuf_list[bxs_subtile.index][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.start_offset, hidden_tile.size),
                                ],
                                data1=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                data2=d2_tile,
                                op=nl.add,
                            )
                        else:
                            nisa.tensor_copy(
                                output_tile_sbuf_list[bxs_subtile.index][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.start_offset, hidden_tile.size),
                                ],
                                src=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                engine=nisa.vector_engine,
                            )


def _perform_doublerow_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    source_row_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    tail: dict | None = None,
    schedule: dict | None = None,
):
    """
    Perform quantized (ROW/STATIC) down projection with double-row matmul optimization.

    Vendored (R6): with ``tail`` (I-sharded, 2 programs), the stock hidden DMA tiles run in mirrored
    order on the two cores (each computes the other's half first). After each tile's eviction its peer
    part is exchanged (sendrecv) and its own part is added to the received partial and stored, so only
    the last tile's exchange + add + store follows the last matmul.

    Uses fp8 inputs with double-row perf mode where possible, applying dequantization
    scales (weight row scales and/or static scales) after accumulation.
    """
    kernel_assert(bias_tensor_sbuf == None, "Down projection bias is not supported with quantization")
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dma_dim_tile = tile_info.down_proj_weights_hidden_dma_tile
    int_dim_tile = tile_info.down_proj_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_DMA_TILE_SIZE = hidden_dma_dim_tile.tile_size
    H_TILE_SIZE = hidden_dma_dim_tile.subtile_dim_info.tile_size
    HIDDEN_TILES_PER_DMA = hidden_dma_dim_tile.subtile_dim_info.tile_count
    I_TILE_SIZE = int_dim_tile.tile_size
    I_SHARD_OFFSET = constants.get_intermediate_offset()
    src_proj_int_dim_tile = tile_info.src_proj_intermediate_dim_tile
    ROUNDED_INT_DIM = src_proj_int_dim_tile.tile_count * src_proj_int_dim_tile.tile_size

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    if tail == None:
        hidden_dma_tiles = TiledRange(mlp_params.hidden_size, H_DMA_TILE_SIZE)
    else:
        hidden_dma_tiles = _tail_ordered_hidden_dma_tiles(mlp_params, constants, indices, H_DMA_TILE_SIZE)
        tail["dma_tile_size"] = H_DMA_TILE_SIZE
        TILES_PER_HALF = 0  # unused by the mirrored tail
        HALF_H = mlp_params.hidden_size // 2

    int_doublerow_tiles = TiledRange(mlp_params.intermediate_size, 2 * I_TILE_SIZE)
    sel_hidden_dma_tiles = None if schedule == None else schedule["hidden_dma_tiles"]
    sel_bxs_subtiles = None if schedule == None else schedule["bxs_subtiles"]
    do_load = True if schedule == None else schedule["load"]
    do_matmul = True if schedule == None else schedule["matmul"]
    do_evict = True if schedule == None else schedule["evict"]
    do_tail_step = True if schedule == None else schedule["tail_step"]
    name_suffix = "" if schedule == None else schedule["name_suffix"]
    sel_int_tiles = None if schedule == None else schedule["int_tiles"]
    ext_psum = None if schedule == None else schedule["psum"]

    if schedule != None and schedule["row_scales"] != None and mlp_params.quant_params.is_quant_row():
        weight_row_scales_sbuf_list = schedule["row_scales"]
    elif mlp_params.quant_params.is_quant_row():
        scales_shape, scales_dtype = get_down_weights_row_scales_tensor_info(hidden_dma_dim_tile)
        # Vendored (R5/R6): one buffer per hidden DMA tile (6 with the H/2 split of the overlapped tail).
        scales_buffer_count = len(hidden_dma_tiles)
        weight_row_scales_sbuf_list = []
        for scales_buffer_idx in range(scales_buffer_count):
            weight_row_scales_sbuf = sbm.alloc_stack(
                scales_shape,
                dtype=scales_dtype,
                name=indices.get_tensor_name('down_weight_scale', f'buffer{scales_buffer_idx}'),
            )
            weight_row_scales_sbuf_list.append(weight_row_scales_sbuf)

        # Vendored (R5): one scale buffer per hidden DMA tile, all loaded before the first down weight DMA.
        for hidden_dma_tile in hidden_dma_tiles:
            nisa.dma_copy(
                src=mlp_params.quant_params.down_w_scale[
                    nl.ds(0, nl.tile_size.pmax), nl.ds(hidden_dma_tile.start_offset, hidden_dma_tile.size)
                ],
                dst=weight_row_scales_sbuf_list[hidden_dma_tile.index][: nl.tile_size.pmax, : hidden_dma_tile.size],
                dge_mode=nisa.dge_mode.hwdge,
            )

    for hidden_dma_tile in hidden_dma_tiles:
        if sel_hidden_dma_tiles != None and hidden_dma_tile.index not in sel_hidden_dma_tiles:
            continue
        if ext_psum != None:
            # One accumulation group split over several calls: the same PSUM tensors throughout.
            proj_results_psum_list = ext_psum
        else:
            proj_results_psum_list = make_down_psum_list(indices, hidden_dma_tile.index, name_suffix)

        if mlp_params.quant_params.is_quant_row():
            scale_buffer_idx = hidden_dma_tile.index

        for int_doublerow_tile in int_doublerow_tiles:
            if sel_int_tiles != None and int_doublerow_tile.index not in sel_int_tiles:
                continue
            # The intermediate transpose lays each tile out as two equally sized column blocks,
            # except a trailing tile of at most I_TILE_SIZE rows which stays a single block. As
            # double_row needs two equally sized row groups, it applies exactly when the tile spans
            # two blocks.
            perform_doublerow_matmul = int_doublerow_tile.size > I_TILE_SIZE
            int_group_count = 2 if perform_doublerow_matmul else 1
            int_group_size = int_doublerow_tile.size // int_group_count

            weights_buffer_idx = (hidden_dma_tile.index * len(int_doublerow_tiles) + int_doublerow_tile.index) % len(
                weights_sbuf_list
            )

            weights_sbuf_view = weights_sbuf_list[weights_buffer_idx].reshape(
                (int_dim_tile.tile_size, 2, H_DMA_TILE_SIZE)
            )

            in_load_pattern = [
                [mlp_params.hidden_size, int_group_size],
                [int_group_size * mlp_params.hidden_size, int_group_count],
                [1, hidden_dma_tile.size],
            ]
            in_load_offset = (
                int_doublerow_tile.start_offset + I_SHARD_OFFSET
            ) * mlp_params.hidden_size + hidden_dma_tile.start_offset

            out_load_pattern = [
                [2 * H_DMA_TILE_SIZE, int_group_size],
                [H_DMA_TILE_SIZE, int_group_count],
                [1, hidden_dma_tile.size],
            ]

            if do_load:
                nisa.dma_copy(
                    src=weights_tensor_hbm.ap(
                        pattern=in_load_pattern, offset=in_load_offset, dtype=constants.down_proj_quant_data_type
                    ),
                    dst=weights_sbuf_view.ap(
                        pattern=out_load_pattern, offset=0, dtype=constants.down_proj_quant_data_type
                    ),
                    # Vendored (R3): hardware DGE like the gate/up and scale loads; stock leaves the mode unset and
                    # the compiler generates these descriptors in software on GpSimd.
                    dge_mode=nisa.dge_mode.hwdge,
                )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
                if sel_bxs_subtiles != None and bxs_subtile.index not in sel_bxs_subtiles:
                    continue
                source_tile_sbuf_view = source_tile_sbuf_list[bxs_subtile.index].reshape(
                    (
                        BXS_SUBTILE_SIZE,
                        ROUNDED_INT_DIM,
                    )
                )

                st_pattern = (
                    [[ROUNDED_INT_DIM, int_group_size], [BXS_SUBTILE_SIZE, int_group_count], [1, bxs_subtile.size]]
                    if perform_doublerow_matmul
                    else [[ROUNDED_INT_DIM, int_group_size], [1, bxs_subtile.size]]
                )
                st_offset = int_doublerow_tile.index * 2 * BXS_SUBTILE_SIZE
                intermediate_mm_in = source_tile_sbuf_view.ap(pattern=st_pattern, offset=st_offset)

                for hidden_tile in TiledRange(hidden_dma_tile, H_TILE_SIZE):
                    psum_bank = bxs_subtile.index * HIDDEN_TILES_PER_DMA + hidden_tile.index

                    dst_tile = proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size]

                    mv_pattern = (
                        [
                            [2 * H_DMA_TILE_SIZE, int_group_size],
                            [H_DMA_TILE_SIZE, int_group_count],
                            [1, hidden_tile.size],
                        ]
                        if perform_doublerow_matmul
                        else [[2 * H_DMA_TILE_SIZE, int_group_size], [1, hidden_tile.size]]
                    )
                    weights_mm_in = weights_sbuf_view.ap(pattern=mv_pattern, offset=hidden_tile.index * H_TILE_SIZE)

                    if do_matmul:
                        nisa.nc_matmul(
                            dst=dst_tile,
                            stationary=intermediate_mm_in,
                            moving=weights_mm_in,
                            perf_mode=('double_row' if perform_doublerow_matmul else 'none'),
                        )

                    if do_evict and int_doublerow_tile.index == len(int_doublerow_tiles) - 1:
                        output_tile = output_tile_sbuf_list[bxs_subtile.index][
                            : bxs_subtile.size,
                            nl.ds(hidden_tile.start_offset, hidden_tile.size),
                        ]
                        if mlp_params.quant_params.is_quant_row():
                            nisa.tensor_tensor(
                                dst=output_tile,
                                data1=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                data2=weight_row_scales_sbuf_list[scale_buffer_idx][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.index * H_TILE_SIZE, hidden_tile.size),
                                ],
                                op=nl.multiply,
                            )
                            nisa.activation(
                                dst=output_tile,
                                op=nl.copy,
                                data=output_tile,
                                scale=source_row_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
                                bias=constants.bxs_dim_subtile_zero_bias_vector_sbuf[: bxs_subtile.size, 0:1],
                            )
                        elif (
                            mlp_params.quant_params.is_quant_static()
                        ):  # pragma: no branch - exhaustive down-proj dequant dispatch, else-assert arc dead
                            nisa.tensor_scalar(
                                dst=output_tile,
                                data=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                op0=nl.multiply,
                                operand0=static_scales_sbuf[: bxs_subtile.size, 0:1],
                                engine=nisa.vector_engine if bxs_subtile.index % 2 == 0 else nisa.scalar_engine,
                            )
                        else:
                            kernel_assert(False, "Unrecognized quantization type")

        if tail != None and do_tail_step:
            _tail_step(
                mlp_params, constants, indices, current_bxs_tile, BXS_SUBTILE_SIZE, hidden_dma_tile,
                hidden_dma_tile.index < TILES_PER_HALF, HALF_H, output_tile_sbuf_list, tail,
            )


def make_down_psum_list(indices: MlpBxsIndices, hidden_dma_tile_idx: int, name_suffix: str = "") -> list:
    """The PSUM banks of one hidden DMA tile of the quantized down projection."""
    proj_results_psum_list = []
    for psum_idx in range(NUM_HW_PSUM_BANKS):
        proj_results_psum_list.append(
            nl.ndarray(
                (nl.tile_size.pmax, nl.tile_size.psum_fmax),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, psum_idx * PSUM_BANK_SIZE),
                name=indices.get_tensor_name(
                    'down_psum_tensor', f'hiddendma{hidden_dma_tile_idx}__bank{psum_idx}{name_suffix}'
                ),
            )
        )
    return proj_results_psum_list


def down_hidden_dma_tiles(
    mlp_params: MLPParameters, tile_info: MLPCTEBasicTileInfo, constants: MLPCTEConstants, indices: MlpBxsIndices,
    tail: dict | None,
) -> list:
    """Processing order of the down projection's hidden DMA tiles (see _perform_doublerow_down_projection)."""
    H_DMA_TILE_SIZE = tile_info.down_proj_weights_hidden_dma_tile.tile_size
    if tail == None:
        return TiledRange(mlp_params.hidden_size, H_DMA_TILE_SIZE)
    return _tail_ordered_hidden_dma_tiles(mlp_params, constants, indices, H_DMA_TILE_SIZE)


def load_down_row_scales(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    tail: dict | None,
    sbm: SbufManager,
) -> list:
    """Vendored (F4): the down weight row scales (one heap buffer per hidden DMA tile), loaded up front."""
    hidden_dma_tiles = down_hidden_dma_tiles(mlp_params, tile_info, constants, indices, tail)
    scales_shape, scales_dtype = get_down_weights_row_scales_tensor_info(tile_info.down_proj_weights_hidden_dma_tile)
    scales_list = []
    for hidden_dma_tile in hidden_dma_tiles:
        scales_list.append(
            sbm.alloc_heap(
                scales_shape,
                dtype=scales_dtype,
                name=indices.get_tensor_name('down_weight_scale', f'buffer{hidden_dma_tile.index}'),
            )
        )
    for hidden_dma_tile in hidden_dma_tiles:
        nisa.dma_copy(
            src=mlp_params.quant_params.down_w_scale[
                nl.ds(0, nl.tile_size.pmax), nl.ds(hidden_dma_tile.start_offset, hidden_dma_tile.size)
            ],
            dst=scales_list[hidden_dma_tile.index][: nl.tile_size.pmax, : hidden_dma_tile.size],
            dge_mode=nisa.dge_mode.hwdge,
        )
    return scales_list


def _tail_ordered_hidden_dma_tiles(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    dma_tile_size: int,
    program_id: int | None = None,
) -> list:
    """Stock hidden DMA tiles in mirrored order on the two cores (vendored R6).

    Program 0 keeps H[0, H/2) and runs the tiles high to low; program 1 keeps H[H/2, H) and runs them low
    to high, so each core computes the other core's half first (when the stock tiling is not
    mirror-symmetric, each half is tiled alike and the other core's half runs first). ``index`` is the processing position (it
    keys the weight ring, the scale buffers and the PSUM names).
    """
    kernel_assert(constants.total_programs == 2, "the overlapped I-shard tail needs 2 programs")
    kernel_assert(mlp_params.hidden_size % 2 == 0, "H must be even")
    pid = indices.program_id if program_id == None else program_id
    half = mlp_params.hidden_size // 2
    stock = TiledRange(mlp_params.hidden_size, dma_tile_size)
    n = len(stock)
    # Equal-size stock tiles are mirror-symmetric; a smaller trailing tile is not (n > 1).
    mirror_symmetric = (mlp_params.hidden_size % dma_tile_size == 0) or n == 1
    tiles = []
    if mirror_symmetric:
        for j in range(n):
            t = stock[n - 1 - j] if pid == 0 else stock[j]
            tiles.append(TiledRangeIterator(t.size, j, t.start_offset, t.end_offset))
    else:
        # Stock tiles not mirror-symmetric (e.g. 2048/2048/1024 at one BxS subtile): tile each half the
        # same way and run the other core's half first.
        for base in ((1 - pid) * half, pid * half):
            for t in TiledRange(half, dma_tile_size):
                tiles.append(TiledRangeIterator(t.size, len(tiles), base + t.start_offset, base + t.end_offset))
    return tiles


def _tail_step(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    current_bxs_tile: TiledRangeIterator,
    bxs_subtile_size: int,
    hidden_dma_tile: TiledRangeIterator,
    is_peer_tile: bool,
    half_h: int,
    output_tile_sbuf_list: list[nl.NkiTensor],
    tail: dict,
):
    """After tile j's eviction: exchange peer parts, then add + store this core's part (vendored R6).

    At position j this core sends (its tile j) & (peer half) and receives (the other core's tile j) & (own
    half); by the mirrored order both have the same size, so both cores issue the same sendrecv sequence.
    The own part of tile j was sent by the other core at the same or an earlier position.
    """
    PIPE_ID_INT_SHARD_COLLECT_RESULTS = 1
    pid = indices.program_id
    other = 1 - pid
    recv_sbuf_list = tail["recv_sbuf_list"]
    output_tensor_hbm = tail["output_tensor_hbm"]
    H = mlp_params.hidden_size
    S = output_tensor_hbm.shape[1]
    own_lo, own_hi = pid * half_h, (pid + 1) * half_h
    peer_lo, peer_hi = other * half_h, (other + 1) * half_h
    other_tile = _tail_ordered_hidden_dma_tiles(
        mlp_params, constants, indices, tail["dma_tile_size"], program_id=other
    )[hidden_dma_tile.index]
    s_lo, s_hi = max(hidden_dma_tile.start_offset, peer_lo), min(hidden_dma_tile.end_offset, peer_hi)
    r_lo, r_hi = max(other_tile.start_offset, own_lo), min(other_tile.end_offset, own_hi)
    s_hi, r_hi = max(s_hi, s_lo), max(r_hi, r_lo)  # empty overlap -> zero width
    kernel_assert(s_hi - s_lo == r_hi - r_lo, "mirrored exchange must be symmetric")
    o_lo, o_hi = max(hidden_dma_tile.start_offset, own_lo), min(hidden_dma_tile.end_offset, own_hi)
    for bxs_subtile in TiledRange(current_bxs_tile, bxs_subtile_size):
        out = output_tile_sbuf_list[bxs_subtile.index]
        recv = recv_sbuf_list[bxs_subtile.index]
        if s_hi > s_lo:
            nisa.sendrecv(
                send_to_rank=other,
                recv_from_rank=other,
                src=out[: bxs_subtile.size, nl.ds(s_lo, s_hi - s_lo)],
                dst=recv[: bxs_subtile.size, nl.ds(r_lo - own_lo, r_hi - r_lo)],
                pipe_id=PIPE_ID_INT_SHARD_COLLECT_RESULTS,
            )
        if o_hi > o_lo:
            own = out[: bxs_subtile.size, nl.ds(o_lo, o_hi - o_lo)]
            nisa.tensor_tensor(
                dst=own,
                data1=own,
                data2=recv[: bxs_subtile.size, nl.ds(o_lo - own_lo, o_hi - o_lo)],
                op=nl.add,
            )
            output_offset = indices.batch_idx * H * S + bxs_subtile.start_offset * H + o_lo
            nisa.dma_copy(
                dst=output_tensor_hbm.ap([[H, bxs_subtile.size], [1, o_hi - o_lo]], offset=output_offset),
                src=own,
            )


def sync_down_proj_results_across_int_dim(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Synchronize partial down projection results across cores when sharding on the intermediate dimension.

    Each core computes a partial sum over its I-shard. This function uses send/receive to
    exchange and accumulate partial results between cores to produce the final output.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    PIPE_ID_INT_SHARD_COLLECT_RESULTS = 1
    hidden_size_per_core = mlp_params.hidden_size // constants.total_programs
    other_core_program_id = 1 - indices.program_id

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    other_core_result_tensor_sbuf_list = []
    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        tensor = sbm.alloc_heap(
            (bxs_dim_tile.subtile_dim_info.tile_size, hidden_size_per_core),
            dtype=constants.compute_data_type,
            buffer=nl.sbuf,
            name=indices.get_tensor_name("other_core_result_tensor_sbuf", f"subbxs{bxs_subtile_idx}"),
        )
        other_core_result_tensor_sbuf_list.append(tensor)

    for bxs_subtile in TiledRange(current_bxs_tile, bxs_dim_tile.subtile_dim_info.tile_size):
        nisa.sendrecv(
            send_to_rank=other_core_program_id,
            recv_from_rank=other_core_program_id,
            src=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(
                    hidden_size_per_core * other_core_program_id,
                    hidden_size_per_core,
                ),
            ],
            dst=other_core_result_tensor_sbuf_list[bxs_subtile.index][: bxs_subtile.size, :hidden_size_per_core],
            pipe_id=PIPE_ID_INT_SHARD_COLLECT_RESULTS,
        )
        nisa.tensor_tensor(
            dst=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(
                    (hidden_size_per_core * indices.program_id),
                    hidden_size_per_core,
                ),
            ],
            data1=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(hidden_size_per_core * indices.program_id, hidden_size_per_core),
            ],
            data2=other_core_result_tensor_sbuf_list[bxs_subtile.index][: bxs_subtile.size, :hidden_size_per_core],
            op=nl.add,
        )

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        sbm.pop_heap()


def _get_src_proj_weights_tensor_hbm(mlp_params: MLPParameters, gate_or_up: GateUpDim) -> nl.NkiTensor:
    return mlp_params.gate_proj_weights_tensor if gate_or_up == GateUpDim.GATE else mlp_params.up_proj_weights_tensor


def _get_src_proj_weights_buffer_idx(
    int_dma_tile: TiledRangeIterator,
    hidden_tile: TiledRangeIterator,
    hidden_tile_count: int,
    weights_buffer_count: int,
) -> int:
    return (int_dma_tile.index * hidden_tile_count + hidden_tile.index) % weights_buffer_count


def _load_standard_src_proj_weights_tile(
    constants: MLPCTEConstants,
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    hidden_tile: TiledRangeIterator,
    int_dma_tile: TiledRangeIterator,
):
    """Load one (H tile, I DMA tile) block of a non-quantized source projection weight matrix into SBUF.

    The weights are contiguous along I, so the I DMA tile spans several of the I tiles the matmuls
    consume to keep the contiguous run each descriptor covers as long as PSUM allows.
    """
    nisa.dma_copy(
        dst=weights_sbuf[: hidden_tile.size, : int_dma_tile.size],
        src=weights_tensor_hbm[
            nl.ds(hidden_tile.start_offset, hidden_tile.size),
            nl.ds(constants.get_intermediate_offset() + int_dma_tile.start_offset, int_dma_tile.size),
        ],
        dge_mode=nisa.dge_mode.hwdge,
    )


def _load_doublerow_src_proj_weights_tile(
    constants: MLPCTEConstants,
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    hidden_doublerow_tile: TiledRangeIterator,
    int_dma_tile: TiledRangeIterator,
    hidden_tile_size: int,
    int_dma_tile_size: int,
):
    """Load one (H double-row tile, I DMA tile) block of a quantized source projection weight matrix.

    Loads 2 H tiles x I_DMA_TILE_SIZE into a buffer of shape (H_TILE_SIZE, 2 * I_DMA_TILE_SIZE), laid
    out as [h_inner, row_idx * I_DMA_TILE_SIZE + i] for row_idx in {0, 1}.
    """
    I = weights_tensor_hbm.shape[-1]
    perform_doublerow_matmul = hidden_doublerow_tile.size == 2 * hidden_tile_size

    in_load_pattern = (
        [[I, hidden_tile_size], [I * hidden_tile_size, 2], [1, int_dma_tile.size]]
        if perform_doublerow_matmul
        else [[I, hidden_tile_size], [1, int_dma_tile.size]]
    )
    in_load_offset = (
        hidden_doublerow_tile.start_offset * I + constants.get_intermediate_offset() + int_dma_tile.start_offset
    )

    out_load_pattern = (
        [[2 * int_dma_tile_size, hidden_tile_size], [int_dma_tile_size, 2], [1, int_dma_tile.size]]
        if perform_doublerow_matmul
        else [[2 * int_dma_tile_size, hidden_tile_size], [1, int_dma_tile.size]]
    )

    nisa.dma_copy(
        src=weights_tensor_hbm.ap(
            pattern=in_load_pattern,
            offset=in_load_offset,
            dtype=constants.src_proj_quant_data_type,
        ),
        dst=weights_sbuf.ap(
            pattern=out_load_pattern,
            offset=0,
            dtype=constants.src_proj_quant_data_type,
        ),
        dge_mode=nisa.dge_mode.hwdge,
    )


def _perform_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    lora_delta: dict | None = None,
    schedule: dict | None = None,
):
    """
    Perform a single gate or up source projection [BxS, H] -> [BxS, I] with activation and elementwise multiply.

    ``schedule`` (quantized path only, vendored): ``{"int_dma_tiles": [...] | None, "bxs_subtiles": [...] | None,
    "ring_offset": int, "name_suffix": str, "load": bool, "matmul": bool, "evict": bool}`` runs only those I DMA
    tiles x BxS subtiles, with the weight ring position shifted by ``ring_offset``, and only the selected parts
    (weight loads, matmuls, PSUM evictions), so one projection can be issued in several pieces.

    Routes to standard (non-quantized) or double-row (quantized fp8) implementation. For the gate
    pass, applies activation and stores in proj_results_sbuf_list. For the up pass, multiplies
    with the previously stored gate result to produce the gated intermediate.

    ``lora_delta`` is the optional LoRA delta of this projection (non-quantized path only):
    ``{"inter": inter[selection][subtile][rank_tile], "B": B[selection][rank_tile], "rank": rank}``, one
    entry per adapter selection. Every selection is accumulated into the projection PSUM before the
    activation (gate) or the elementwise multiply (up).
    """
    if mlp_params.quant_params.is_quant():
        _perform_doublerow_gate_up_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            gate_or_up,
            source_tile_sbuf_list,
            weights_sbuf_list,
            bias_sbuf,
            static_scales_sbuf,
            weight_row_scales_sbuf,
            hidden_scales_sbuf_list,
            proj_results_sbuf_list,
            sbm,
            schedule,
        )
    else:
        kernel_assert(schedule == None, "a split gate/up schedule is only supported on the quantized path")
        _perform_standard_gate_up_projection(
            mlp_params,
            tile_info,
            constants,
            indices,
            gate_or_up,
            source_tile_sbuf_list,
            weights_sbuf_list,
            bias_sbuf,
            proj_results_sbuf_list,
            sbm,
            lora_delta=lora_delta,
        )


def _perform_standard_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    lora_delta: dict | None = None,
):
    """
    Perform non-quantized gate or up projection: hidden[BxS, H] @ weights[H, I] -> result[BxS, I].

    Iterates over I DMA tiles (outer) and H tiles (inner), accumulating partial products in PSUM.
    After the last H tile, evicts the result with activation (gate) or elementwise multiply (up).
    Each weight DMA covers several I tiles, one per PSUM bank the BxS subtiles leave free.
    With ``lora_delta``, the LoRA delta is accumulated into each PSUM tile after its last base matmul.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    int_dma_dim_tile = tile_info.src_proj_weights_int_dma_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    I_DMA_TILE_SIZE = int_dma_dim_tile.tile_size
    I_TILE_SIZE = int_dma_dim_tile.subtile_dim_info.tile_size
    INT_TILES_PER_DMA = int_dma_dim_tile.subtile_dim_info.tile_count

    weights_tensor_hbm = _get_src_proj_weights_tensor_hbm(mlp_params, gate_or_up)

    requires_bias_output_buffer = bias_sbuf is not None and gate_or_up == GateUpDim.UP and not mlp_params.skip_gate_proj
    if requires_bias_output_buffer:
        sbm.open_scope('up_projection')
        bias_output_buffer_sbuf_list = []
        allocate_intermediate_tensor_tile(
            mlp_params,
            tile_info,
            constants,
            indices,
            'up_proj_bias_output',
            constants.compute_data_type,
            bias_output_buffer_sbuf_list,
            sbm.alloc_stack,
        )
    else:
        bias_output_buffer_sbuf_list = None

    # Create TiledRange for dimensions
    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_tiles = TiledRange(mlp_params.hidden_size, hidden_dim_tile.tile_size)
    for int_dma_tile in TiledRange(mlp_params.intermediate_size, I_DMA_TILE_SIZE):  # up to 4 x 512 in I
        psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_name_prefix = f"{'gate' if gate_or_up == GateUpDim.GATE else 'up'}_proj_psum"
            psum_list.append(
                nl.ndarray(
                    (nl.tile_size.pmax, constants.psum_fmax),
                    dtype=constants.psum_accumulation_data_type,
                    buffer=nl.psum,
                    address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                    name=indices.get_tensor_name(psum_name_prefix, f"intdma{int_dma_tile.index}__bank{psum_idx}"),
                )
            )

        for hidden_tile in hidden_tiles:  # 128 in H
            weights_buffer_idx = _get_src_proj_weights_buffer_idx(
                int_dma_tile, hidden_tile, len(hidden_tiles), len(weights_sbuf_list)
            )
            _load_standard_src_proj_weights_tile(
                constants,
                weights_tensor_hbm,
                weights_sbuf_list[weights_buffer_idx],
                hidden_tile,
                int_dma_tile,
            )
            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):  # 128 in BxS
                for int_tile in TiledRange(int_dma_tile, I_TILE_SIZE):  # 512 in I
                    psum_bank_idx = bxs_subtile.index * INT_TILES_PER_DMA + int_tile.index
                    nisa.nc_matmul(
                        dst=psum_list[psum_bank_idx][: bxs_subtile.size, : int_tile.size],
                        stationary=source_tile_sbuf_list[bxs_subtile.index][
                            : hidden_tile.size,
                            nl.ds(hidden_tile.start_offset, bxs_subtile.size),
                        ],
                        moving=weights_sbuf_list[weights_buffer_idx][
                            : hidden_tile.size,
                            nl.ds(int_tile.index * I_TILE_SIZE, int_tile.size),
                        ],
                    )

                    if hidden_tile.index == len(hidden_tiles) - 1:
                        # Accumulate the LoRA delta into the PSUM tile, at the global I column
                        # (accounts for INTERMEDIATE sharding), before the eviction reads it.
                        if lora_delta != None:
                            for sel_inter, sel_b in zip(lora_delta["inter"], lora_delta["B"]):
                                _accumulate_cte_gate_up_lora(
                                    psum_list[psum_bank_idx],
                                    sel_inter[bxs_subtile.index],
                                    sel_b,
                                    lora_delta["rank"],
                                    bxs_subtile.size,
                                    constants.get_intermediate_offset() + int_tile.start_offset,
                                    int_tile.size,
                                )
                        if gate_or_up == GateUpDim.GATE or (gate_or_up == GateUpDim.UP and mlp_params.skip_gate_proj):
                            _evict_gate_res_tile(
                                mlp_params,
                                constants,
                                psum_list[psum_bank_idx],
                                proj_results_sbuf_list,
                                bxs_subtile,
                                int_tile,
                                bias_sbuf,
                                None,  # static_scales_sbuf
                                None,  # weight_row_scales_sbuf
                                None,  # hidden_scales_sbuf_list
                            )
                        else:
                            _evict_up_res_tile(
                                mlp_params,
                                constants,
                                psum_list[psum_bank_idx],
                                proj_results_sbuf_list,
                                bxs_subtile,
                                int_tile,
                                bias_sbuf,
                                bias_output_buffer_sbuf_list,
                                None,  # static_scales_sbuf
                                None,  # weight_row_scales_sbuf
                                None,  # hidden_scales_sbuf_list
                            )
    if requires_bias_output_buffer:
        sbm.close_scope()  # up_projection


def _perform_doublerow_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    schedule: dict | None = None,
):
    """
    Perform quantized (ROW/STATIC) gate or up projection with double-row matmul optimization.

    Uses fp8 hidden and weight inputs with double-row perf mode (2 H tiles per matmul).
    Iterates over I DMA tiles (outer) and H double-row tiles (inner), accumulating in PSUM.
    Applies dequantization scales and activation/multiply during eviction.
    Each weight DMA covers several I tiles, one per PSUM bank the BxS subtiles leave free.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    int_dma_dim_tile = tile_info.src_proj_weights_int_dma_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_SIZE = hidden_dim_tile.tile_size
    I_DMA_TILE_SIZE = int_dma_dim_tile.tile_size
    I_TILE_SIZE = int_dma_dim_tile.subtile_dim_info.tile_size
    INT_TILES_PER_DMA = int_dma_dim_tile.subtile_dim_info.tile_count

    weights_tensor_hbm = _get_src_proj_weights_tensor_hbm(mlp_params, gate_or_up)

    requires_bias_output_buffer = bias_sbuf is not None and gate_or_up == GateUpDim.UP and not mlp_params.skip_gate_proj
    if requires_bias_output_buffer:
        sbm.open_scope('up_projection')
        bias_output_buffer_sbuf_list = []
        allocate_intermediate_tensor_tile(
            mlp_params,
            tile_info,
            constants,
            indices,
            'up_proj_bias_output',
            constants.compute_data_type,
            bias_output_buffer_sbuf_list,
            sbm.alloc_stack,
        )
    else:
        bias_output_buffer_sbuf_list = None

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_doublerow_tiles = TiledRange(mlp_params.hidden_size, 2 * H_TILE_SIZE)
    sel_int_dma_tiles = None if schedule == None else schedule["int_dma_tiles"]
    sel_bxs_subtiles = None if schedule == None else schedule["bxs_subtiles"]
    ring_offset = 0 if schedule == None else schedule["ring_offset"]
    name_suffix = "" if schedule == None else schedule["name_suffix"]
    do_load = True if schedule == None else schedule["load"]
    do_matmul = True if schedule == None else schedule["matmul"]
    do_evict = True if schedule == None else schedule["evict"]

    for int_dma_tile in TiledRange(mlp_params.intermediate_size, I_DMA_TILE_SIZE):  # up to 4 x 512 in I
        if sel_int_dma_tiles != None and int_dma_tile.index not in sel_int_dma_tiles:
            continue
        psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_name_prefix = f"{'gate' if gate_or_up == GateUpDim.GATE else 'up'}_proj_psum"
            psum_list.append(
                nl.ndarray(
                    (nl.tile_size.pmax, constants.psum_fmax),
                    dtype=constants.psum_accumulation_data_type,
                    buffer=nl.psum,
                    address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                    name=indices.get_tensor_name(
                        psum_name_prefix, f"intdma{int_dma_tile.index}__bank{psum_idx}{name_suffix}"
                    ),
                )
            )

        for hidden_doublerow_tile in hidden_doublerow_tiles:  # 256 in H (double-row)
            perform_doublerow_matmul = hidden_doublerow_tile.size == 2 * H_TILE_SIZE
            weights_buffer_idx = (
                ring_offset + int_dma_tile.index * len(hidden_doublerow_tiles) + hidden_doublerow_tile.index
            ) % len(weights_sbuf_list)

            if do_load:
                _load_doublerow_src_proj_weights_tile(
                    constants,
                    weights_tensor_hbm,
                    weights_sbuf_list[weights_buffer_idx],
                    hidden_doublerow_tile,
                    int_dma_tile,
                    H_TILE_SIZE,
                    I_DMA_TILE_SIZE,
                )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):  # 128 in BxS
                if sel_bxs_subtiles != None and bxs_subtile.index not in sel_bxs_subtiles:
                    continue
                st_pattern = (
                    [[mlp_params.hidden_size, H_TILE_SIZE], [BXS_SUBTILE_SIZE, 2], [1, bxs_subtile.size]]
                    if perform_doublerow_matmul
                    else [[mlp_params.hidden_size, H_TILE_SIZE], [1, bxs_subtile.size]]
                )
                st_offset = hidden_doublerow_tile.index * 2 * BXS_SUBTILE_SIZE
                hidden_mm_in = source_tile_sbuf_list[bxs_subtile.index].ap(pattern=st_pattern, offset=st_offset)

                for int_tile in TiledRange(int_dma_tile, I_TILE_SIZE):  # 512 in I
                    psum_bank_idx = bxs_subtile.index * INT_TILES_PER_DMA + int_tile.index

                    mv_pattern = (
                        [[2 * I_DMA_TILE_SIZE, H_TILE_SIZE], [I_DMA_TILE_SIZE, 2], [1, int_tile.size]]
                        if perform_doublerow_matmul
                        else [[2 * I_DMA_TILE_SIZE, H_TILE_SIZE], [1, int_tile.size]]
                    )
                    weights_mm_in = weights_sbuf_list[weights_buffer_idx].ap(
                        pattern=mv_pattern, offset=int_tile.index * I_TILE_SIZE
                    )

                    if do_matmul:
                        nisa.nc_matmul(
                            dst=psum_list[psum_bank_idx][: bxs_subtile.size, : int_tile.size],
                            stationary=hidden_mm_in,
                            moving=weights_mm_in,
                            perf_mode=('double_row' if perform_doublerow_matmul else 'none'),
                        )

                    if do_evict and hidden_doublerow_tile.index == len(hidden_doublerow_tiles) - 1:
                        if gate_or_up == GateUpDim.GATE or (gate_or_up == GateUpDim.UP and mlp_params.skip_gate_proj):
                            _evict_gate_res_tile(
                                mlp_params,
                                constants,
                                psum_list[psum_bank_idx],
                                proj_results_sbuf_list,
                                bxs_subtile,
                                int_tile,
                                bias_sbuf,
                                static_scales_sbuf,
                                weight_row_scales_sbuf,
                                hidden_scales_sbuf_list,
                            )
                        else:
                            _evict_up_res_tile(
                                mlp_params,
                                constants,
                                psum_list[psum_bank_idx],
                                proj_results_sbuf_list,
                                bxs_subtile,
                                int_tile,
                                bias_sbuf,
                                bias_output_buffer_sbuf_list,
                                static_scales_sbuf,
                                weight_row_scales_sbuf,
                                hidden_scales_sbuf_list,
                            )
    if requires_bias_output_buffer:
        sbm.close_scope()  # up_projection


def _evict_gate_res_tile(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    psum_bank: nl.NkiTensor,
    proj_results_sbuf_list: list[nl.NkiTensor],
    bxs_subtile: TiledRangeIterator,
    int_tile: TiledRangeIterator,
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
):
    """
    Evict gate projection PSUM result to SBUF with dequantization and activation.

    Applies: dst = activation(dequant(psum) + bias). For non-quantized: activation(psum + bias).
    For STATIC quant: activation(psum * static_scale). For ROW quant: activation(psum * row_scale * hidden_scale).
    """
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    dst_tile = proj_results_sbuf_list[bxs_subtile.index][
        : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
    ]

    # Apply bias if necessary and evict to SBUF
    # Signal to downstream operations whether to read the projection result from SBUF or PSUM
    if bias_sbuf is not None:
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.add,
            data1=psum_bank[: bxs_subtile.size, : int_tile.size],
            data2=bias_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        proj_res = dst_tile
    else:
        proj_res = psum_bank[: bxs_subtile.size, : int_tile.size]

    if mlp_params.quant_params.is_quant_static():
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=proj_res,
            scale=static_scales_sbuf[: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    elif mlp_params.quant_params.is_quant_row():
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.multiply,
            data1=proj_res,
            data2=weight_row_scales_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=dst_tile,
            scale=hidden_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    else:  # no quant
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=proj_res,
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )


def _evict_up_res_tile(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    psum_bank: nl.NkiTensor,
    proj_results_sbuf_list: list[nl.NkiTensor],
    bxs_subtile: TiledRangeIterator,
    int_tile: TiledRangeIterator,
    bias_sbuf: nl.NkiTensor | None,
    bias_output_buffer_sbuf_list: list[nl.NkiTensor] | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
):
    """
    Evict up projection PSUM result to SBUF with dequantization and elementwise multiply.

    When skip_gate_proj is True, applies activation directly (same as gate evict).
    Otherwise, multiplies the gate result (already in proj_results_sbuf_list) by the dequantized
    up PSUM: dst = gate_activated * dequant(up_psum).
    """
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    dst_tile = proj_results_sbuf_list[bxs_subtile.index][
        : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
    ]

    # Apply bias if necessary and evict to SBUF
    # Signal to downstream operations whether to read the projection result from SBUF or PSUM
    if bias_sbuf is not None:
        bias_buffer_tile = bias_output_buffer_sbuf_list[bxs_subtile.index][
            : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
        ]
        nisa.tensor_tensor(
            dst=bias_buffer_tile,
            op=nl.add,
            data1=psum_bank[: bxs_subtile.size, : int_tile.size],
            data2=bias_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        proj_res = bias_buffer_tile
    else:
        proj_res = psum_bank[: bxs_subtile.size, : int_tile.size]

    # elementwise multiply gate result
    nisa.tensor_tensor(
        dst=dst_tile,
        data1=dst_tile,
        data2=proj_res,
        op=nl.multiply,
    )

    # dequantize
    if mlp_params.quant_params.is_quant_static():
        nisa.activation(
            dst=dst_tile,
            op=nl.copy,
            data=dst_tile,
            scale=static_scales_sbuf[: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    elif mlp_params.quant_params.is_quant_row():
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.multiply,
            data1=dst_tile,
            data2=weight_row_scales_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        nisa.activation(
            dst=dst_tile,
            op=nl.copy,
            data=dst_tile,
            scale=hidden_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )


def perform_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform a single gate or up source projection [BxS, H] -> [BxS, I] with activation and elementwise multiply.

    Public entry point of ``_perform_gate_up_projection``.
    """
    return _perform_gate_up_projection(
        mlp_params=mlp_params,
        tile_info=tile_info,
        constants=constants,
        indices=indices,
        gate_or_up=gate_or_up,
        source_tile_sbuf_list=source_tile_sbuf_list,
        weights_sbuf_list=weights_sbuf_list,
        bias_sbuf=bias_sbuf,
        static_scales_sbuf=static_scales_sbuf,
        weight_row_scales_sbuf=weight_row_scales_sbuf,
        hidden_scales_sbuf_list=hidden_scales_sbuf_list,
        proj_results_sbuf_list=proj_results_sbuf_list,
        sbm=sbm,
    )
