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

"""Gate/Up projection for the vendored FP8 ROW decode MLP (column tiling), I-on-partition epilogue.

Vendored from nkilib ``mlp_tkg_gate_up_projection`` (nki 0.8.0) and changed (F1):

- The matmuls are the stock column-tiling form: stationary hidden [128, 32] (T zero-padded to
  the 32-column tile), moving fp8 weight [128, 512], fp32 PSUM accumulation over H.
- Each PSUM bank [4 column tiles x 32 rows, 512 I] is copied to SBUF in fp32 once, PE-transposed
  (bit-exact on NeuronCore-v3+) to [128 I, 4 x 32], and the 4 column-tile partial sums are reduced
  on VectorE into an I-on-partition fp32 accumulator [I0=128, I/128, T].
- Dequant (one ROW scale per partition and I/128 column), the LNC sendrecv + add, SiLU and gate*up
  run on that layout with 128 lanes, and the product is written as bf16 straight into the
  down-projection input [I0, I/128, T]: the stock final PE transpose is gone.
- The fp32 epilogue buffers shrink from 2 x [T, 2I] fp32 (128 KB per partition at I=8192) to
  2 x [128, 2, I/128, T] fp32 (8 KB per partition at T=8).
"""

import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.allocator import SbufManager, sizeinbytes
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil, get_nl_act_fn_from_type, resolve_fp8_e4m3_dtype
from nkilib.core.utils.tiled_range import TiledRange
from nkilib.core.mlp.mlp_parameters import (
    MLPParameters,
    mlpp_has_gate_projection_bias,
    mlpp_has_up_projection_bias,
)
from nkilib.core.mlp.mlp_tkg.mlp_tkg_utils import _load_transposed_tile
from .mlp_tkg_constants import (
    MLPTKGConstantsDimensionSizes,
    MLPTKGConstantsGateUpTileCounts,
)

_DGE_MODE_NONE = 3  # Use STATIC DMA mode

# Gate/up weight ring (F3). Stock nkilib picks HTile 512 / I shard 2048 / 4 slots here (8 KB per
# partition). Measured on trn2 at T=8 with 16..32 down prefetch tiles: 4 slots @ 2048 260.1-260.6 us,
# 6 @ 2048/HTile 1024 253.4, 4 @ 4096/HTile 1024 240.2-240.4, 6 @ 4096 239.6, 8 @ 4096 237.8-238.1
# (best), 10 @ 4096 241.6. 8 slots x [128, 4, 4096] fp8 = 128 KB per partition.
ROW_T8_GATE_UP_HTILE = 512
ROW_T8_GATE_UP_I_SHARD = 4096
ROW_T8_GATE_UP_NUM_W_TILES = 8
# F2 prefetch issue point: 0 = after the epilogue sendrecv; 1 = before the last up I shard's matmuls.
ROW_T8_DOWN_PREFETCH_EARLY = 0


def row_t8_gate_up_tiles(dims: MLPTKGConstantsDimensionSizes, sbm: SbufManager, w_dtype) -> MLPTKGConstantsGateUpTileCounts:
    """Fixed gate/up tiling for this config, with stock's ring bookkeeping (last_accessed_addr)."""
    HTile = min(dims.H_per_shard, ROW_T8_GATE_UP_HTILE)
    I_shard = min(dims.I, ROW_T8_GATE_UP_I_SHARD)
    w_tile_sz = I_shard * (HTile // dims._pmax) * sizeinbytes(w_dtype)
    num_required_w_tile = div_ceil(dims.H_per_shard, HTile)
    num_allocated_w_tile = ROW_T8_GATE_UP_NUM_W_TILES
    w_mod = num_required_w_tile % num_allocated_w_tile
    last_gate_idx = num_allocated_w_tile if w_mod == 0 else w_mod
    return MLPTKGConstantsGateUpTileCounts(
        HTile=HTile,
        num_allocated_w_tile=num_allocated_w_tile,
        last_accessed_addr=sbm.get_stack_curr_addr() + w_tile_sz * last_gate_idx,
        up_psum_base_bank=div_ceil(I_shard, dims._psum_fmax),
        I_shard_size=I_shard,
    )


def row_t8_gate_up_scope_bytes(dims: MLPTKGConstantsDimensionSizes, hidden_dtype, w_dtype) -> int:
    """Upper bound of the per-partition SBUF the gate/up scope allocates (mirrors run_gate_up_projection_ipart)."""
    I1 = dims.I // dims.I0
    T = dims.T
    acc_recv = 2 * (2 * I1 * T * 4 + 4)
    scales = 2 * (I1 * 4 + 32)
    hidden_pad = dims.H1_shard * dims.column_tiling_dim * sizeinbytes(hidden_dtype) + 4
    stage = 2 * (dims._psum_fmax * 4 + 4)
    HTile = min(dims.H_per_shard, ROW_T8_GATE_UP_HTILE)
    ring = ROW_T8_GATE_UP_NUM_W_TILES * (HTile // dims._pmax) * min(dims.I, ROW_T8_GATE_UP_I_SHARD) * sizeinbytes(w_dtype)
    return acc_recv + scales + hidden_pad + stage + ring + 256


def gate_up_projection_ipart(
    hidden_pad: nl.NkiTensor,
    weight: nl.NkiTensor,
    acc: nl.NkiTensor,
    weight_tiles: list[nl.NkiTensor],
    stage_tiles: list[nl.NkiTensor],
    dims: MLPTKGConstantsDimensionSizes,
    tiles: MLPTKGConstantsGateUpTileCounts,
    op_name: str,
    sbm: SbufManager,
    copy_index: int,
    unit_base: int,
):
    """One gate or up projection over one I shard, accumulated as [I0, I_shard/I0, T] fp32 (no dequant).

    Args:
        hidden_pad: [H0, H1_shard, CT] bf16, T zero-padded to CT = column_tiling_dim.
        weight: [H_per_shard, I_shard] fp8 HBM view (this core's H half).
        acc: [I0, I_shard/I0, T] fp32 SBUF destination.
        stage_tiles: fp32 SBUF [128, 512] PSUM-drain buffers, used round-robin.
        copy_index: running counter that alternates the PSUM drain between Scalar and Vector.
        unit_base: running weight-tile counter across projections and I shards. The ring slot is
            (unit_base + h) % ring size, so each slot is reused by the tile one ring length later and the
            DMAs become ready in consumption order across the gate/up and I-shard boundaries.

    Returns:
        (copy_index, unit_base) advanced past this projection.
    """
    H0 = dims.H0
    T = dims.T
    CT = dims.column_tiling_dim
    CF = dims.column_tiling_factor
    H = dims.H_per_shard
    I = weight.shape[1]
    H1_shard = H // H0
    num_allocated_w_tile = tiles.num_allocated_w_tile
    is_up_proj = "up" in op_name
    kernel_assert(I <= dims.max_I_shard_size, f"{op_name}: I shard {I} > {dims.max_I_shard_size}")
    kernel_assert(I % dims._psum_fmax == 0, f"{op_name}: I shard {I} must be a multiple of {dims._psum_fmax}")
    kernel_assert(CT * CF == dims._pmax, "column tiling must cover the 128 PSUM partitions")
    kernel_assert(
        (tiles.HTile // H0) % CF == 0 and (H % tiles.HTile) // H0 % CF == 0,
        "every H tile must use all column-tile positions (each PSUM row block must be written)",
    )

    result_psums = []
    for i_tile in TiledRange(I, dims._psum_fmax):
        psum_idx = (i_tile.index + tiles.up_psum_base_bank) % dims._psum_bmax if is_up_proj else i_tile.index
        result_psums.append(
            nl.ndarray(
                shape=(dims._pmax, dims._psum_fmax),
                dtype=nl.float32,
                name=f"{op_name}_{sbm.get_name_prefix()}_psum_{psum_idx}",
                buffer=nl.psum,
                address=None if sbm.is_auto_alloc() else (0, psum_idx * dims._psum_fmax * 4),
            )
        )

    # ---------- Matmul: stock column tiling, full 32-row column tiles ----------
    for hidden_tiles in TiledRange(H, tiles.HTile):
        h_offset = hidden_tiles.index * (tiles.HTile // H0)
        h1_tiles = hidden_tiles.size // H0
        weight_idx = (unit_base + hidden_tiles.index) % num_allocated_w_tile
        weight_view = weight.reshape_dim(dim=0, shape=(H0, H1_shard)).slice(
            dim=1, start=h_offset, end=h_offset + h1_tiles
        )
        weight_sb_tile_slice = weight_tiles[weight_idx].slice(dim=1, start=0, end=h1_tiles).slice(dim=2, start=0, end=I)
        nisa.dma_copy(dst=weight_sb_tile_slice, src=weight_view, dge_mode=_DGE_MODE_NONE)

        for i_tile in TiledRange(I, dims._psum_fmax):
            for column_tile in TiledRange(h1_tiles, CF):
                for column_idx in range(column_tile.size):
                    column_tile_offset = CF * column_tile.index + column_idx
                    nisa.nc_matmul(
                        dst=result_psums[i_tile.index][nl.ds(CT * column_idx, CT), 0 : i_tile.size],
                        stationary=hidden_pad.select(dim=1, index=h_offset + column_tile_offset),
                        moving=weight_sb_tile_slice.select(dim=1, index=column_tile_offset).slice(
                            dim=1, start=i_tile.start_offset, end=i_tile.end_offset
                        ),
                        tile_position=(0, CT * column_idx),
                        tile_size=(H0, CT),
                    )

    # ---------- Drain: PSUM -> SBUF fp32, PE transpose to I-on-partition, reduce column tiles ----------
    n_sub = dims._psum_fmax // dims.I0  # 128-wide I chunks per PSUM bank (4)
    for i_tile in TiledRange(I, dims._psum_fmax):
        stage = stage_tiles[(copy_index + i_tile.index) % len(stage_tiles)]
        src = result_psums[i_tile.index]
        if (copy_index + i_tile.index) % 2 == 0:
            nisa.activation(dst=stage, data=src, op=nl.copy)
        else:
            nisa.tensor_copy(dst=stage, src=src, engine=nisa.vector_engine)
        # The transpose reuses the PSUM bank just drained (a separate tensor at the same address, so the
        # compiler does not treat it as an accumulation onto the matmul result).
        psum_idx = (i_tile.index + tiles.up_psum_base_bank) % dims._psum_bmax if is_up_proj else i_tile.index
        tp_psum = nl.ndarray(
            shape=(dims._pmax, dims._psum_fmax),
            dtype=nl.float32,
            name=f"{op_name}_{sbm.get_name_prefix()}_tp_psum_{psum_idx}",
            buffer=nl.psum,
            address=None if sbm.is_auto_alloc() else (0, psum_idx * dims._psum_fmax * 4),
        )
        for j in range(n_sub):
            nisa.nc_transpose(
                dst=tp_psum[:, j * dims.I0 : (j + 1) * dims.I0],
                data=stage[:, j * dims.I0 : (j + 1) * dims.I0],
            )
        # tp_psum[p, j*128 + c*CT + t] = partial_c[t, j*128 + p]  ->  sum over c
        i1 = i_tile.start_offset // dims.I0
        nisa.tensor_reduce(
            dst=acc.slice(dim=1, start=i1, end=i1 + n_sub),
            op=nl.add,
            data=tp_psum.reshape((dims._pmax, n_sub, CF, CT)).slice(dim=3, start=0, end=T).permute((0, 1, 3, 2)),
            axis=3,
        )
    return copy_index + div_ceil(I, dims._psum_fmax), unit_base + div_ceil(H, tiles.HTile)


def _issue_down_prefetch(down_prefetch, I0):
    """F2: DMA the first down-weight tiles. down_prefetch = (tiles, hbm_view); tiles[k] [I0, H_per_shard]
    gets rows k*I0.. of this core's down weight. The tiles live below the gate/up scope, so they alias
    no gate/up or epilogue buffer."""
    if down_prefetch is None:
        return
    pre_tiles, down_w_view = down_prefetch
    for k in range(len(pre_tiles)):
        nisa.dma_copy(
            dst=pre_tiles[k],
            src=down_w_view.slice(dim=0, start=k * I0, end=(k + 1) * I0),
            dge_mode=_DGE_MODE_NONE,
        )


def run_gate_up_projection_ipart(
    hidden: nl.NkiTensor,
    output: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
    down_prefetch=None,
):
    """Gate/up projection + epilogue with I on partitions. Writes SiLU(gate)*up as bf16 into output [I0, I/I0, T]."""
    kernel_assert(not params.skip_gate_proj, "row_t8: gate projection required")
    kernel_assert(dims.num_shards == 2, "row_t8: LNC2 H-sharded path only")
    kernel_assert(params.quant_params.is_quant_row(), "row_t8: ROW quantization only")
    kernel_assert(
        not (mlpp_has_gate_projection_bias(params) or mlpp_has_up_projection_bias(params)),
        "row_t8: no gate/up bias",
    )
    kernel_assert(dims.I % dims.I0 == 0, "row_t8: I must be a multiple of 128")
    H0, T, I0 = dims.H0, dims.T, dims.I0
    I1 = dims.I // I0
    CT = dims.column_tiling_dim

    gate_w, up_w = params.gate_proj_weights_tensor, params.up_proj_weights_tensor
    gate_w_scale, up_w_scale = params.quant_params.gate_w_scale, params.quant_params.up_w_scale

    # ---------------- SBUF ----------------
    acc = sbm.alloc_stack((I0, 2, I1, T), dtype=nl.float32, name="gate_up_acc_ipart_fp32", buffer=nl.sbuf, align=4)
    recv = sbm.alloc_stack((I0, 2, I1, T), dtype=nl.float32, name="gate_up_recv_ipart_fp32", buffer=nl.sbuf, align=4)
    gate_scale = sbm.alloc_stack((I0, I1), dtype=nl.float32, name="gate_w_scale_ipart", align=32)
    up_scale = sbm.alloc_stack((I0, I1), dtype=nl.float32, name="up_w_scale_ipart", align=32)
    hidden_pad = sbm.alloc_stack((H0, dims.H1_shard, CT), dtype=hidden.dtype, name="gate_up_hidden_pad", align=4)
    stage_tiles = [
        sbm.alloc_stack((dims._pmax, dims._psum_fmax), dtype=nl.float32, name=f"gate_up_stage_{k}", align=4)
        for k in range(2)
    ]

    # ROW scales: scale[i] for i = i1*128 + p goes to [p, i1].
    _load_transposed_tile(gate_w_scale.select(dim=0, index=0), gate_scale, dims.I, I0, "gate_dq", sbm)
    _load_transposed_tile(up_w_scale.select(dim=0, index=0), up_scale, dims.I, I0, "up_dq", sbm)

    # Hidden, T zero-padded to the column tile width: [H0, H1_shard, CT].
    nisa.memset(dst=hidden_pad, value=0.0)
    h1_dim = dims.hidden_layout.get_h1_dim()
    hidden_h1_t = hidden if h1_dim == 1 else hidden.permute((0, 2, 1))
    nisa.tensor_copy(dst=hidden_pad.slice(dim=2, start=0, end=T), src=hidden_h1_t)

    # ---------------- Weight ring ----------------
    _fp8 = resolve_fp8_e4m3_dtype(params.dtype_mode)
    w_tile_dtype = _fp8 if str(up_w.dtype) == "float8e4" else up_w.dtype
    tiles = row_t8_gate_up_tiles(dims, sbm, w_tile_dtype)
    weight_tiles = [
        sbm.alloc_stack(
            (H0, div_ceil(tiles.HTile, H0), tiles.I_shard_size), name=f"gate_up_w_tile_{k}", dtype=w_tile_dtype
        )
        for k in range(tiles.num_allocated_w_tile)
    ]
    # The ring must not overlap the heap scratch the fused RMSNorm used and freed: a ring slot over
    # that range has a WAR dependency on the norm, so its DMA cannot be issued before the norm runs.
    norm_heap_low_water = sbm.upper_bound - sbm.max_heap_usage
    kernel_assert(
        sbm.get_stack_curr_addr() <= norm_heap_low_water,
        f"row_t8: gate/up ring top {sbm.get_stack_curr_addr()} overlaps the norm scratch (>= {norm_heap_low_water})",
    )
    sbm.logger.info(
        f"[row_t8] gate/up scope stack top={sbm.get_stack_curr_addr()} B/partition "
        f"(HTile={tiles.HTile}, I_shard={tiles.I_shard_size}, ring={tiles.num_allocated_w_tile}), "
        f"norm heap low-water={norm_heap_low_water} B"
    )

    h_offset = dims.H1_offset * H0
    up_w_h = up_w.slice(dim=0, start=h_offset, end=h_offset + dims.H_per_shard)
    gate_w_h = gate_w.slice(dim=0, start=h_offset, end=h_offset + dims.H_per_shard)
    gate_acc = acc.select(dim=1, index=0)
    up_acc = acc.select(dim=1, index=1)

    copy_index = 0
    unit = 0
    for i_tile in TiledRange(dims.I, tiles.I_shard_size):
        i1s, i1e = i_tile.start_offset // I0, i_tile.end_offset // I0
        copy_index, unit = gate_up_projection_ipart(
            hidden_pad=hidden_pad,
            weight=gate_w_h.slice(dim=1, start=i_tile.start_offset, end=i_tile.end_offset),
            acc=gate_acc.slice(dim=1, start=i1s, end=i1e),
            weight_tiles=weight_tiles,
            stage_tiles=stage_tiles,
            dims=dims,
            tiles=tiles,
            op_name=f"gate_i{i_tile.index}",
            sbm=sbm,
            copy_index=copy_index,
            unit_base=unit,
        )
        if ROW_T8_DOWN_PREFETCH_EARLY and i_tile.end_offset == dims.I:
            _issue_down_prefetch(down_prefetch, I0)
        copy_index, unit = gate_up_projection_ipart(
            hidden_pad=hidden_pad,
            weight=up_w_h.slice(dim=1, start=i_tile.start_offset, end=i_tile.end_offset),
            acc=up_acc.slice(dim=1, start=i1s, end=i1e),
            weight_tiles=weight_tiles,
            stage_tiles=stage_tiles,
            dims=dims,
            tiles=tiles,
            op_name=f"up_i{i_tile.index}",
            sbm=sbm,
            copy_index=copy_index,
            unit_base=unit,
        )

    # ---------------- Epilogue on [I0, ..., T] ----------------
    # Dequant per core before the cross-core add, as stock does.
    nisa.tensor_tensor(
        dst=gate_acc, data1=gate_acc, data2=gate_scale.expand_dim(dim=2).broadcast(dim=2, size=T), op=nl.multiply
    )
    nisa.tensor_tensor(
        dst=up_acc, data1=up_acc, data2=up_scale.expand_dim(dim=2).broadcast(dim=2, size=T), op=nl.multiply
    )
    nisa.sendrecv(
        src=acc,
        dst=recv,
        send_to_rank=(1 - dims.shard_id),
        recv_from_rank=(1 - dims.shard_id),
        pipe_id=0,
    )
    if not ROW_T8_DOWN_PREFETCH_EARLY:
        _issue_down_prefetch(down_prefetch, I0)

    nisa.tensor_tensor(dst=acc, data1=acc, data2=recv, op=nl.add)
    nisa.activation(dst=gate_acc, op=get_nl_act_fn_from_type(params.activation_fn), data=gate_acc, scale=1.0)
    nisa.tensor_tensor(
        dst=output.slice(dim=0, start=0, end=I0).slice(dim=2, start=0, end=T),
        data1=gate_acc,
        data2=up_acc,
        op=nl.multiply,
    )
    return tiles


def process_gate_up_projection(
    hidden: nl.NkiTensor,
    output: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
    T_offset: int = 0,
    share_memory_scope: bool = False,
    lora_gate_bias_hbm: nl.NkiTensor | None = None,
    lora_up_bias_hbm: nl.NkiTensor | None = None,
    down_prefetch=None,
):
    """Gate/Up projection for the vendored config: column tiling, I-on-partition epilogue.

    Writes SiLU(gate) * up as bf16 [I0, I/I0, T] into ``output``; returns the gate/up tile info.
    """
    kernel_assert(params.use_tkg_gate_up_proj_column_tiling, "row_t8: column tiling required")
    kernel_assert(not share_memory_scope and T_offset == 0, "row_t8: no shared scope / T offset")
    kernel_assert(lora_gate_bias_hbm is None and lora_up_bias_hbm is None, "row_t8: no LoRA")
    kernel_assert(params.gate_clamp_lower_limit is None and params.gate_clamp_upper_limit is None, "row_t8: no clamp")
    kernel_assert(params.up_clamp_lower_limit is None and params.up_clamp_upper_limit is None, "row_t8: no clamp")
    return run_gate_up_projection_ipart(
        hidden=hidden, output=output, params=params, dims=dims, sbm=sbm, down_prefetch=down_prefetch
    )
