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

"""MLP CTE basic tensor I/O operations for non-MX quantization types."""

from typing import Callable

import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_ceil_quotient
from nkilib.core.utils.tiled_range import TiledRange
from nkilib.core.utils.kernel_helpers import get_max_positive_value_for_dtype
from nkilib.core.mlp.mlp_parameters import (
    MLPParameters,
    mlpp_has_quantized_input,
    mlpp_has_rms_normalization,
    mlpp_has_dma_xpose,
    mlpp_has_fused_add,
    mlpp_input_has_packed_scale,
    mlpp_store_fused_add,
)
from nkilib.core.mlp.mlp_cte.mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from nkilib.core.mlp.mlp_cte.mlp_cte_sharding import ShardedDim
from .mlp_cte_basic_tile_info import MLPCTEBasicTileInfo

# rmsnorm_quant's min_dequant_scale_value (nki 0.8.0)
_NQ_MIN_DEQUANT_SCALE = 1e-6


def _calc_vec_crossload_free_dim_len(vector_tensor_hbm: nl.NkiTensor) -> tuple[int, int]:
    kernel_assert(
        (len(vector_tensor_hbm.shape) == 2) and (vector_tensor_hbm.shape[0] == 1 or vector_tensor_hbm.shape[1] == 1),
        f"Unexpected HBM tensor shape of {vector_tensor_hbm.shape}. Expected a vector with shape [1, X] or [X, 1].",
    )
    vec_len = max(vector_tensor_hbm.shape[0], vector_tensor_hbm.shape[1])
    return (vec_len, get_ceil_quotient(vec_len, nl.tile_size.pmax))


def _reshape_io_tensor(constants: MLPCTEConstants, tensor: nl.NkiTensor) -> nl.NkiTensor:
    if constants.sharded_dim != ShardedDim.BATCH_X_SEQUENCE_LENGTH:
        return tensor
    shape_list = [1, tensor.shape[0] * tensor.shape[1]]
    for i in range(2, len(tensor.shape)):
        shape_list.append(tensor.shape[i])
    new_shape = tuple(shape_list)
    return tensor.reshape(new_shape)


def load_and_transpose_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_COUNT = hidden_dim_tile.tile_count
    H_TILE_SIZE = hidden_dim_tile.tile_size

    bxs_tiles = TiledRange(constants.get_bxs_size(mlp_params), bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]
    tensor_bxs_offset = constants.get_bxs_offset()

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)
    new_shape = tuple([hidden_tensor_hbm_view.shape[0], hidden_tensor_hbm_view.shape[1], H_TILE_COUNT, H_TILE_SIZE])
    hidden_tensor_hbm_view = hidden_tensor_hbm_view.reshape(new_shape)

    for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
        output_tile_sbuf_view = output_tile_sbuf_list[bxs_subtile.index].reshape(
            (BXS_SUBTILE_SIZE, H_TILE_COUNT, H_TILE_SIZE)
        )
        nisa.dma_transpose(
            dst=output_tile_sbuf_view[:H_TILE_SIZE, :H_TILE_COUNT, : bxs_subtile.size],
            src=hidden_tensor_hbm_view[
                0, nl.ds(tensor_bxs_offset + bxs_subtile.start_offset, bxs_subtile.size), :H_TILE_COUNT, :H_TILE_SIZE
            ],
        )


def load_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    bxs_dim_tile = tile_info.bxs_dim_tile

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)

    tensor_bxs_offset = constants.get_bxs_offset()
    tensor_bxs_size = constants.get_bxs_size(mlp_params)

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
            hidden_tensor_offset = (
                indices.batch_idx * hidden_tensor_hbm_view.shape[1] * hidden_tensor_hbm_view.shape[2]
                + (bxs_offset) * hidden_tensor_hbm_view.shape[2]
            )
            nisa.dma_copy(
                dst=output_tile_sbuf_list[bxs_subtile_idx][0:p_bxs_size, 0 : mlp_params.hidden_size],
                src=hidden_tensor_hbm_view.ap(
                    [[hidden_tensor_hbm_view.shape[2], p_bxs_size], [1, mlp_params.hidden_size]],
                    offset=hidden_tensor_offset,
                ),
            )


def load_fused_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    bxs_dim_tile = tile_info.bxs_dim_tile

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)
    fused_add_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.fused_add_params.fused_add_tensor)

    tensor_bxs_offset = constants.get_bxs_offset()
    H = mlp_params.hidden_size

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
        if p_bxs_size > 0:
            nisa.dma_compute(
                output_tile_sbuf_list[bxs_subtile_idx][0:p_bxs_size, 0:H],
                [
                    hidden_tensor_hbm_view.ap([[H, p_bxs_size], [1, H]], offset=bxs_offset * H),
                    fused_add_tensor_hbm_view.ap([[H, p_bxs_size], [1, H]], offset=bxs_offset * H),
                ],
                scales=[1.0, 1.0],
                reduce_op=nl.add,
            )


def store_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    hidden_tile_sbuf: list[nl.NkiTensor],
    output_tensor_hbm: nl.NkiTensor,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size

    output_tensor_hbm_view = _reshape_io_tensor(constants, output_tensor_hbm)
    tensor_bxs_offset = constants.get_bxs_offset()
    tensor_bxs_size = constants.get_bxs_size(mlp_params)

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        bxs_subtile_start = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_subtile_rest = tensor_bxs_size - bxs_subtile_start
        if bxs_subtile_rest > 0:
            p_bxs_size = min(bxs_subtile_rest, BXS_SUBTILE_SIZE)
            f_h_size = mlp_params.hidden_size
            bxs_offset = bxs_subtile_start + tensor_bxs_offset
            output_offset = indices.batch_idx * output_tensor_hbm.shape[2] * output_tensor_hbm.shape[1] + (
                (bxs_offset) * output_tensor_hbm.shape[2]
            )
            hidden_tile_sbuf_view = hidden_tile_sbuf[bxs_subtile_idx].reshape(
                (BXS_SUBTILE_SIZE, mlp_params.hidden_size)
            )
            nisa.dma_copy(
                dst=output_tensor_hbm_view.ap([[f_h_size, p_bxs_size], [1, f_h_size]], offset=output_offset),
                src=hidden_tile_sbuf_view[0:p_bxs_size, 0:f_h_size],
            )


def store_half_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    hidden_tile_sbuf: list[nl.NkiTensor],
    output_tensor_hbm: nl.NkiTensor,
):
    bxs_dim_tile = tile_info.bxs_dim_tile

    output_tensor_hbm_view = _reshape_io_tensor(constants, output_tensor_hbm)
    half_hidden_size = mlp_params.hidden_size // 2
    hidden_offset = indices.program_id * half_hidden_size
    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    H = output_tensor_hbm_view.shape[2]

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
            output_offset = indices.batch_idx * H * output_tensor_hbm_view.shape[1] + bxs_offset * H + hidden_offset
            nisa.dma_copy(
                dst=output_tensor_hbm_view.ap([[H, p_bxs_size], [1, half_hidden_size]], offset=output_offset),
                src=hidden_tile_sbuf[bxs_subtile_idx][0:p_bxs_size, hidden_offset : hidden_offset + half_hidden_size],
            )


def load_hidden_tensor_tile_opt_fused_add(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
    output_tile_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_stored_add_tensor_hbm: nl.NkiTensor | None,
):
    if mlpp_has_fused_add(mlp_params):
        load_fused_hidden_tensor_tile(mlp_params, tile_info, constants, indices, output_tile_sbuf_list)
        if mlpp_store_fused_add(mlp_params):
            store_hidden_tensor_tile(
                mlp_params,
                tile_info,
                constants,
                indices,
                output_tile_sbuf_list,
                output_stored_add_tensor_hbm,
            )
    else:
        if mlpp_has_dma_xpose(mlp_params):
            load_and_transpose_hidden_tensor_tile(mlp_params, tile_info, constants, indices, output_tile_sbuf_list)
        else:
            load_hidden_tensor_tile(mlp_params, tile_info, constants, indices, output_tile_sbuf_list)
        if mlpp_input_has_packed_scale(mlp_params):
            load_packed_hidden_scales(mlp_params, tile_info, constants, indices, output_tile_scales_sbuf_list)


def load_bias_vector(
    bias_tensor_hbm: nl.NkiTensor,
    data_type: nl.DType,
    allocator: Callable,
    offset: int = 0,
    size: int | None = None,
) -> nl.NkiTensor:
    shuffle_group_size = 32
    num_broadcasts = nl.tile_size.pmax // shuffle_group_size
    bias_vector_len = bias_tensor_hbm.shape[1] - offset if size is None else size
    bias_tensor_sbuf = allocator((nl.tile_size.pmax, bias_vector_len), dtype=data_type)

    kernel_assert(
        bias_tensor_hbm.shape[0] == 1,
        f"Internal error: Bias vector first dimension should be of length 1 ({bias_tensor_hbm.shape[0]=})",
    )

    shuffle_mask = [0] * shuffle_group_size
    nisa.dma_copy(
        dst=bias_tensor_sbuf[0:1, 0:bias_vector_len],
        src=bias_tensor_hbm[0:1, offset : offset + bias_vector_len],
    )
    for b in range(num_broadcasts):
        nisa.nc_stream_shuffle(
            src=bias_tensor_sbuf[0:1, 0:bias_vector_len],
            dst=bias_tensor_sbuf[b * shuffle_group_size : (b + 1) * shuffle_group_size, 0:bias_vector_len],
            shuffle_mask=shuffle_mask,
        )

    return bias_tensor_sbuf


def load_packed_hidden_scales(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_scales_sbuf_list: list[nl.NkiTensor],
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    DTYPE_SIZE_RATIO = 4

    tensor_bxs_offset = constants.get_bxs_offset()

    hidden_size_fp32 = (mlp_params.hidden_size // DTYPE_SIZE_RATIO) + 1
    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
            nisa.dma_copy(
                dst=output_tile_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, :1],
                src=hidden_tensor_hbm_view.ap(
                    dtype=nl.float32,
                    pattern=[[hidden_size_fp32, p_bxs_size], [1, 1]],
                    offset=(indices.batch_idx * hidden_tensor_hbm_view.shape[1] * hidden_size_fp32)
                    + (bxs_offset * hidden_size_fp32)
                    + (hidden_size_fp32 - 1),
                ),
            )


def load_source_projection_row_scales(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    src_proj_scales_hbm: nl.NkiTensor,
    sbm: SbufManager,
    tensor_name: str,
) -> nl.NkiTensor:
    alloc_heap = sbm.alloc_heap if sbm else nl.NkiTensor

    src_proj_scales_sbuf = alloc_heap(
        (nl.tile_size.pmax, mlp_params.intermediate_size),
        dtype=nl.float32,
        buffer=nl.sbuf,
        name=tensor_name,
    )
    nisa.dma_copy(
        dst=src_proj_scales_sbuf[nl.ds(0, nl.tile_size.pmax), nl.ds(0, mlp_params.intermediate_size)],
        src=src_proj_scales_hbm[
            nl.ds(0, nl.tile_size.pmax), nl.ds(constants.get_intermediate_offset(), mlp_params.intermediate_size)
        ],
        dge_mode=_nq_setup_dge_mode(mlp_params, tile_info),
    )
    return src_proj_scales_sbuf


def load_vector_across_partitions(
    vector_tensor_hbm: nl.NkiTensor,
    data_type: nl.DType,
    allocator: Callable,
    tensor_name: str,
) -> nl.NkiTensor:
    vec_len, elements_per_partition = _calc_vec_crossload_free_dim_len(vector_tensor_hbm)
    vector_tensor_hbm_view = vector_tensor_hbm.reshape((vec_len, 1))
    output_tensor_sbuf = allocator(
        (nl.tile_size.pmax, elements_per_partition),
        dtype=data_type,
        name=tensor_name,
    )

    p_size = nl.tile_size.pmax
    for p_element_idx in range(elements_per_partition):
        safe_p_size = min(p_size, vec_len - p_element_idx * p_size)
        nisa.dma_copy(
            src=vector_tensor_hbm_view[nl.ds(p_element_idx * p_size, safe_p_size), 0:1],
            dst=output_tensor_sbuf[0:safe_p_size, p_element_idx],
        )
    return output_tensor_sbuf


def prepare_static_scales(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    gate_up_proj_static_input_scales_sbuf: nl.NkiTensor,
    down_proj_static_input_scales_sbuf: nl.NkiTensor,
    gate_proj_static_weight_scales_sbuf: nl.NkiTensor,
    up_proj_static_weight_scales_sbuf: nl.NkiTensor,
    down_proj_static_weight_scales_sbuf: nl.NkiTensor,
):
    nisa.dma_copy(
        dst=gate_up_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=mlp_params.quant_params.gate_up_in_scale[0 : nl.tile_size.pmax, 0:1],
    )
    nisa.dma_copy(
        dst=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=mlp_params.quant_params.down_in_scale[0 : nl.tile_size.pmax, 0:1],
    )
    if not mlp_params.skip_gate_proj:
        _load_and_multiply_static_weight_scales(
            constants,
            mlp_params.quant_params.gate_w_scale,
            gate_up_proj_static_input_scales_sbuf,
            gate_proj_static_weight_scales_sbuf,
        )
    _load_and_multiply_static_weight_scales(
        constants,
        mlp_params.quant_params.up_w_scale,
        gate_up_proj_static_input_scales_sbuf,
        up_proj_static_weight_scales_sbuf,
    )
    _load_and_multiply_static_weight_scales(
        constants,
        mlp_params.quant_params.down_w_scale,
        down_proj_static_input_scales_sbuf,
        down_proj_static_weight_scales_sbuf,
    )
    nisa.reciprocal(
        dst=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        data=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
    )


def _load_and_multiply_static_weight_scales(
    constants: MLPCTEConstants,
    static_weight_scale_hbm: nl.NkiTensor,
    static_input_scale_sbuf: nl.NkiTensor,
    static_weight_scale_sbuf: nl.NkiTensor,
) -> nl.NkiTensor:
    nisa.dma_copy(
        dst=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=static_weight_scale_hbm[0 : nl.tile_size.pmax, 0:1],
    )
    nisa.activation(
        dst=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        op=nl.copy,
        data=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        bias=constants.bxs_dim_subtile_zero_bias_vector_sbuf[0 : nl.tile_size.pmax, 0:1],
        scale=static_input_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
    )


def _nq_setup_dge_mode(mlp_params: MLPParameters, tile_info: MLPCTEBasicTileInfo):
    """Vendored (F3): with the fused norm, the gamma and gate/up ROW scale loads use hardware DGE above one BxS
    subtile (measured faster there, slower at one subtile); else the compiler picks (stock)."""
    if norm_quant_fused_active(mlp_params) and tile_info.bxs_dim_tile.subtile_dim_info.tile_count > 1:
        return nisa.dge_mode.hwdge
    return nisa.dge_mode.unknown


def norm_quant_fused_active(mlp_params: MLPParameters) -> bool:
    """Vendored (F4): bf16 residual in, RMS norm + ROW quantization in the kernel (rmsnorm_quant's math)."""
    return (
        mlpp_has_rms_normalization(mlp_params)
        and mlp_params.quant_params.is_quant_row()
        and not mlpp_has_quantized_input(mlp_params)
        and not mlpp_has_fused_add(mlp_params)
    )


def load_norm_gamma_broadcast(
    mlp_params: MLPParameters, constants: MLPCTEConstants, sbm: SbufManager, name: str, tile_info: MLPCTEBasicTileInfo
):
    """Vendored (F4): ln_w [1, H] broadcast to all partitions in SBUF (exact bf16 values), loaded once."""
    H = mlp_params.hidden_size
    gamma_hbm = mlp_params.norm_params.normalization_weights_tensor
    gamma_sbuf = sbm.alloc_heap((nl.tile_size.pmax, H), dtype=gamma_hbm.dtype, buffer=nl.sbuf, name=name)
    nisa.dma_copy(
        dst=gamma_sbuf[0 : nl.tile_size.pmax, 0:H],
        src=gamma_hbm.ap([[0, nl.tile_size.pmax], [1, H]], offset=0),
        dge_mode=_nq_setup_dge_mode(mlp_params, tile_info),
    )
    return gamma_sbuf


def load_norm_quant_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    quant_tile_sbuf_list: list[nl.NkiTensor],
    dequant_scales_sbuf_list: list[nl.NkiTensor],
    gamma_sbuf: nl.NkiTensor,
    sbm: SbufManager,
):
    """Vendored (F4): load the bf16 residual rows of each BxS subtile, RMS-normalize and ROW-quantize them in SBUF.

    The instruction sequence is the one of nkilib rmsnorm_quant (ROW) so the fp8 tile and the fp32 dequant scale equal
    what the deployed rmsnorm_quant -> CTE path loads: sum of squares (ACT activation_reduce), rsqrt(. / H + eps), x *
    inv_rms * gamma (rounded to bf16), |x| max, / FP8 max, max(., 1e-6), reciprocal, multiply (DVE) to fp8.
    The norm scratch is on the heap (disjoint from the weight rings on the stack) and freed before returning.
    Each subtile has its own input buffer, so subtile k+1's load and norm do not wait for subtile k's quantization
    (the sum-of-squares and abs-max elementwise outputs share one scratch; only their reductions are used).
    """
    state = begin_norm_quant(mlp_params, tile_info, constants, indices, sbm)
    for i in range(tile_info.bxs_dim_tile.subtile_dim_info.tile_count):
        norm_quant_subtile(
            mlp_params, tile_info, constants, indices, state, i, quant_tile_sbuf_list, dequant_scales_sbuf_list, gamma_sbuf
        )
    end_norm_quant(state, sbm)


def begin_norm_quant(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    sbm: SbufManager,
) -> dict:
    """Allocate the fused norm's heap scratch (one input buffer per BxS subtile); see load_norm_quant_hidden_tensor_tile."""
    bxs_dim_tile = tile_info.bxs_dim_tile
    SUB = bxs_dim_tile.subtile_dim_info.tile_size
    COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    H = mlp_params.hidden_size
    abs_scratch = sbm.alloc_heap(
        (SUB, H), dtype=constants.compute_data_type, buffer=nl.sbuf, name=indices.get_tensor_name("nq_abs", "all")
    )
    in_list = []
    inv_list = []
    qs_list = []
    for b in range(COUNT):
        in_list.append(
            sbm.alloc_heap(
                (SUB, H), dtype=constants.compute_data_type, buffer=nl.sbuf, name=indices.get_tensor_name("nq_in", f"buf{b}")
            )
        )
        inv_list.append(
            sbm.alloc_heap((SUB, 1), dtype=nl.float32, buffer=nl.sbuf, name=indices.get_tensor_name("nq_inv", f"buf{b}"))
        )
        qs_list.append(
            sbm.alloc_heap((SUB, 1), dtype=nl.float32, buffer=nl.sbuf, name=indices.get_tensor_name("nq_qs", f"buf{b}"))
        )
    return {"abs": abs_scratch, "in": in_list, "inv": inv_list, "qs": qs_list, "count": COUNT}


def end_norm_quant(state: dict, sbm: SbufManager):
    """Free the scratch of begin_norm_quant."""
    for _ in range(3 * state["count"] + 1):
        sbm.pop_heap()


def norm_quant_subtile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    state: dict,
    i: int,
    quant_tile_sbuf_list: list[nl.NkiTensor],
    dequant_scales_sbuf_list: list[nl.NkiTensor],
    gamma_sbuf: nl.NkiTensor,
):
    """RMS norm + ROW quantization of BxS subtile ``i`` into its fp8 tile and fp32 dequant scale."""
    bxs_dim_tile = tile_info.bxs_dim_tile
    H = mlp_params.hidden_size
    zero = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    eps = constants.epsilon_bias_vector_sbuf
    qmax = get_max_positive_value_for_dtype(constants.src_proj_quant_data_type)
    CHUNK = nl.tile_size.gemm_moving_fmax
    hidden_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)
    S = hidden_hbm_view.shape[1]
    tensor_bxs_offset = constants.get_bxs_offset()
    # Only the reductions of the sum of squares and the abs-max are used; both elementwise outputs go to one scratch.
    abs_scratch = state["abs"]

    p = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, i)
    if p > 0:
        x = state["in"][i]
        inv = state["inv"][i]
        qs = state["qs"][i]
        dq = dequant_scales_sbuf_list[i]
        start = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, i) + tensor_bxs_offset
        nisa.dma_copy(
            dst=x[0:p, 0:H],
            src=hidden_hbm_view.ap([[H, p], [1, H]], offset=indices.batch_idx * S * H + start * H),
            dge_mode=nisa.dge_mode.hwdge,
        )
        nisa.activation_reduce(
            dst=abs_scratch[0:p, 0:H],
            op=nl.square,
            data=x[0:p, 0:H],
            reduce_op=nl.add,
            reduce_res=inv[0:p, 0:1],
            bias=zero[0:p, 0:1],
            scale=1.0,
        )
        nisa.activation(dst=inv[0:p, 0:1], op=nl.rsqrt, data=inv[0:p, 0:1], bias=eps[0:p, 0:1], scale=1 / H)
        for c in TiledRange(H, CHUNK):
            nisa.scalar_tensor_tensor(
                dst=x[0:p, nl.ds(c.start_offset, c.size)],
                data=x[0:p, nl.ds(c.start_offset, c.size)],
                op0=nl.multiply,
                operand0=inv[0:p, 0:1],
                op1=nl.multiply,
                operand1=gamma_sbuf[0:p, nl.ds(c.start_offset, c.size)],
            )
        nisa.tensor_scalar_reduce(
            dst=abs_scratch[0:p, 0:H],
            data=x[0:p, 0:H],
            op0=nl.abs,
            operand0=0.0,
            reduce_op=nl.maximum,
            reduce_res=dq[0:p, 0:1],
        )
        nisa.activation(dst=dq[0:p, 0:1], op=nl.copy, data=dq[0:p, 0:1], scale=1 / qmax, bias=zero[0:p, 0:1])
        nisa.tensor_scalar(dst=dq[0:p, 0:1], data=dq[0:p, 0:1], op0=nl.maximum, operand0=_NQ_MIN_DEQUANT_SCALE)
        nisa.reciprocal(dst=qs[0:p, 0:1], data=dq[0:p, 0:1])
        # On ACT (rmsnorm_quant uses DVE): the norm is DVE-bound, ACT has slack.
        nisa.activation(
            dst=quant_tile_sbuf_list[i][0:p, 0:H],
            op=nl.copy,
            data=x[0:p, 0:H],
            scale=qs[0:p, 0:1],
            bias=zero[0:p, 0:1],
        )
