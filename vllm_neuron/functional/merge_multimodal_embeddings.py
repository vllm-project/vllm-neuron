# SPDX-License-Identifier: Apache-2.0
"""Write encoder embeddings from the on-device cache into hidden_states.

The prefill graph of every encoder model (Qwen3-VL image and video, Qwen3-ASR
audio) calls ``merge_multimodal_embeddings``. It scatters the main embedding
into the token embeddings of this sequence-parallel (SP) rank and builds the
deepstack embeddings. A model with no deepstack levels (N_ds == 0) gets the
main scatter only.

The input is ``encoder_slot_mapping`` -- one entry per batch position, as with
the KV cache ``slot_mapping``. Entry ``t`` is the flat slot of the cache buffer
(``block_id * block_size + offset``) that fills position ``t``, or a value at or
above ``num_slots`` for a text position. Each SP rank reads only its own
``local_len`` positions, so the work per rank does not depend on the cache
block size.

Two implementations share one entry point, ``merge_multimodal_embeddings``.
Both take the local ``(local_encoder_slots, local_encoder_embedding_positions)``
pair that ``get_local_encoder_slots_and_positions`` derives from the slot
mapping:

* ``_merge_multimodal_embeddings_torch`` -- portable torch reference. Gathers the
  rows with a single ``index_select`` and scatters with ``index_put_``. Runs on
  CPU, so the unit tests exercise it.
* ``_merge_multimodal_embeddings_nki`` -- a NKI kernel that fuses the gather and
  the scatter in tiles of ``pmax`` positions, so the compiler never materializes
  the ``[local_len, fat_dim]`` intermediate. Selected on device via
  ``can_run_kernel`` (see the dispatch in ``merge_multimodal_embeddings``).

The NKI kernel is validated against the torch reference by
``test_merge_multimodal_embeddings_nki.py`` -- parity is exact (pure data
movement) across one and many position tiles, a partial last tile, text
positions, an all-text step, SP ranks, multiple deepstack levels, and the
no-deepstack case. The CPU unit tests additionally cover the
torch reference path.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.hardware_config import get_logical_nc_config

# NKI is always available in the Neuron build/test environment (same top-level
# import convention as vllm_neuron/functional/**). Kept module-level so the
# kernel is traced once.
import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa import oob_mode

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.utils.kernel_helpers import div_ceil


def scatter_with_dummy_row(
    target: torch.Tensor,
    positions: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Scatter values into target at positions using a dummy row for sentinels.

    Positions equal to target.shape[0] write to an appended dummy row
    that is discarded after the scatter. This avoids branching on
    sentinel values inside torch.compile-traced graphs.

    Example:
        >>> import torch
        >>> out = scatter_with_dummy_row(
        ...     torch.zeros(3, 2), torch.tensor([0, 3]), torch.ones(2, 2))
        >>> out[0]  # row 0 written; the position-3 write hits the discarded dummy row
        tensor([1., 1.])
    """
    dummy = torch.zeros(1, target.shape[-1], dtype=target.dtype, device=target.device)
    with_dummy = torch.cat([target, dummy], dim=0)
    with_dummy.index_put_((positions,), values.to(target.dtype))
    return with_dummy[: target.shape[0]]


def get_local_encoder_slots_and_positions(
    encoder_slot_mapping: torch.Tensor,
    local_len: int,
    num_slots: int,
    rank: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive this SP rank's gather slots and local positions from the slot mapping.

    The merge uses the two outputs as a pair. Entry ``i`` of each output is for
    local position ``i``:

    * ``local_encoder_slots[i]`` is the read side. It is the slot (the row of
      the flattened cache buffer) that the gather reads the embedding from.
    * ``local_encoder_embedding_positions[i]`` is the write side. It is the row
      of this rank's ``hidden_states`` shard (``[local_len, hidden_dim]``) that
      the scatter writes the embedding to. Each deepstack level uses the same
      row. The value is local to this rank, so the merge needs no rank offset.

    A text position has no embedding to write. It reads slot ``num_slots - 1``,
    the last row of the scratch block, which no item owns. It gets the position
    ``local_len``. That position is out of range, so the scatter drops it, and
    the text embedding does not change.

    Args:
        encoder_slot_mapping: [num_tokens] int32 cache slot per batch position,
            or a value >= ``num_slots`` for a text position.
        local_len: Positions that this rank holds (``num_tokens // world``).
        num_slots: Rows of the flattened cache buffer. The last block is the
            scratch block (``EncoderCacheBlocks.scratch_block_id``).
        rank: SP rank. A runtime tensor keeps one graph for all ranks.

    Returns:
        ``(local_encoder_slots, local_encoder_embedding_positions)``, each
        [local_len] int32.

    Example:
        Rank 1 holds global positions 2 and 3. Position 2 reads slot 2 and
        writes local row 0. Position 3 is text, so its write (row 2) is dropped.

        >>> import torch
        >>> slots = torch.tensor([9, 5, 2, 9], dtype=torch.int32)  # 9 = text
        >>> get_local_encoder_slots_and_positions(
        ...     slots, local_len=2, num_slots=8, rank=1)
        (tensor([2, 7], dtype=torch.int32), tensor([0, 2], dtype=torch.int32))
    """
    device = encoder_slot_mapping.device
    offsets = torch.arange(local_len, dtype=torch.int32, device=device)
    local_slots = encoder_slot_mapping.index_select(0, offsets + rank * local_len)
    is_encoder = local_slots < num_slots
    local_encoder_slots = torch.where(
        is_encoder, local_slots, torch.full_like(local_slots, num_slots - 1)
    )
    local_encoder_embedding_positions = torch.where(
        is_encoder, offsets, torch.full_like(offsets, local_len)
    )
    return local_encoder_slots, local_encoder_embedding_positions


def merge_multimodal_embeddings(
    hidden_states: torch.Tensor,
    encoder_embedding_buffer: torch.Tensor,
    encoder_slot_mapping: torch.Tensor,
    rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Write encoder embeddings from the cache into hidden_states.

    Dispatches to the NKI kernel on device (when ``can_run_kernel`` is True and
    the shapes are supported) and to the torch reference otherwise -- including
    on CPU, so the unit tests exercise the reference path. Both paths are
    numerically equivalent; see the module docstring for the rationale.

    Args:
        hidden_states: [local_len, hidden_dim] from embed_tokens (SP-sharded).
        encoder_embedding_buffer: [num_blocks, block_size, fat_dim] cache buffer.
        encoder_slot_mapping: [num_tokens] int32 flat cache slot
            (``block_id * block_size + offset``) per batch position, or a value
            >= ``num_blocks * block_size`` for a text position.
        rank: SP rank. Selects this rank's ``local_len`` positions.

    Returns:
        (hidden_states, deepstack_embeds) where:
        - hidden_states: [local_len, hidden_dim] with main embeds scattered in
        - deepstack_embeds: [N_ds, local_len, hidden_dim] or None

    Example:
        >>> import torch
        >>> hidden = torch.zeros(8, 4)                    # [local_len, hidden_dim]
        >>> buffer = torch.arange(16.0).reshape(1, 4, 4)  # one block, no deepstack
        >>> slots = torch.tensor([4, 4, 0, 1, 2, 3, 4, 4], dtype=torch.int32)
        >>> out, deepstack = merge_multimodal_embeddings(hidden, buffer, slots, rank=0)
        >>> deepstack is None
        True
    """
    num_blocks, block_size, _ = encoder_embedding_buffer.shape
    local_encoder_slots, local_encoder_embedding_positions = (
        get_local_encoder_slots_and_positions(
            encoder_slot_mapping, hidden_states.shape[0], num_blocks * block_size, rank
        )
    )
    if _can_use_kernel(hidden_states, encoder_embedding_buffer):
        return _merge_multimodal_embeddings_nki_wrapper(
            hidden_states,
            encoder_embedding_buffer,
            local_encoder_slots,
            local_encoder_embedding_positions,
        )
    return _merge_multimodal_embeddings_torch(
        hidden_states,
        encoder_embedding_buffer,
        local_encoder_slots,
        local_encoder_embedding_positions,
    )


def _num_deepstack_levels(fat_dim: int, hidden_dim: int) -> int:
    return (fat_dim - hidden_dim) // hidden_dim


def _can_use_kernel(
    hidden_states: torch.Tensor, encoder_embedding_buffer: torch.Tensor
) -> bool:
    """Gate the NKI path on device availability and supported shapes.

    Unsupported shapes fall back to the (equivalent) torch reference rather
    than crashing on device, so enabling the kernel can never regress
    correctness for a config it does not handle.
    """
    if not can_run_kernel(hidden_states):
        return False

    # Rows are tiled over the partition dim in pmax (=128) chunks, so any row
    # count and any cache block_size are supported. N_ds == 0 (no deepstack) is
    # also supported: the kernel still gathers/scatters the main embedding and
    # returns None for deepstack.
    if hidden_states.dtype != torch.bfloat16:
        return False

    # The kernel slices deepstack as hidden_dim-wide columns, so fat_dim must be
    # an exact (1 + N_ds) multiple of hidden_dim. The torch reference enforces
    # this implicitly via reshape(-1, N_ds, hidden_dim); guard here so any odd
    # config falls back to the reference (which raises) rather than silently
    # dropping a trailing partial deepstack in the kernel.
    hidden_dim = hidden_states.shape[-1]
    fat_dim = encoder_embedding_buffer.shape[-1]
    if (fat_dim - hidden_dim) % hidden_dim != 0:
        return False
    return True


def _merge_multimodal_embeddings_torch(
    hidden_states: torch.Tensor,
    encoder_embedding_buffer: torch.Tensor,
    local_encoder_slots: torch.Tensor,
    local_encoder_embedding_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Portable reference: single index_select gather + index_put_ scatter.

    ``local_encoder_embedding_positions`` are local to this rank. The value
    ``local_len`` marks a text position, and the scatter drops it.
    """
    fat_dim = encoder_embedding_buffer.shape[-1]
    flat_buffer = encoder_embedding_buffer.reshape(-1, fat_dim)
    flat_embeds = flat_buffer.index_select(0, local_encoder_slots)

    hidden_dim = hidden_states.shape[-1]
    local_len = hidden_states.shape[0]

    # Scatter main encoder embeddings
    main_embeds = flat_embeds[:, :hidden_dim]
    hidden_states = scatter_with_dummy_row(
        hidden_states, local_encoder_embedding_positions, main_embeds
    )

    # Build deepstack in local coordinates
    deepstack_embeds = None
    fat_dim = flat_embeds.shape[-1]
    if fat_dim > hidden_dim:
        N_ds = (fat_dim - hidden_dim) // hidden_dim
        ds_embeds = flat_embeds[:, hidden_dim:].reshape(-1, N_ds, hidden_dim)
        deepstack_embeds = torch.zeros(
            N_ds,
            local_len,
            hidden_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        for n in range(N_ds):
            deepstack_embeds[n] = scatter_with_dummy_row(
                deepstack_embeds[n],
                local_encoder_embedding_positions,
                ds_embeds[:, n, :],
            )

    return hidden_states, deepstack_embeds


def _merge_multimodal_embeddings_nki_wrapper(
    hidden_states: torch.Tensor,
    encoder_embedding_buffer: torch.Tensor,
    local_encoder_slots: torch.Tensor,
    local_encoder_embedding_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Host-side glue: invoke the traced kernel on this rank's local slots.

    ``get_local_encoder_slots_and_positions`` already applied the rank, so the
    kernel gets local positions and needs no rank input.
    """
    hidden_dim = hidden_states.shape[-1]
    fat_dim = encoder_embedding_buffer.shape[-1]
    n_ds = _num_deepstack_levels(fat_dim, hidden_dim)

    # local_encoder_slots / local_encoder_embedding_positions are int32 (the DMA
    # address pattern needs int32). get_local_encoder_slots_and_positions keeps
    # the int32 of the slot mapping, so the graph has no on-device dtype
    # conversion.
    wrapped = wrap_nki(_merge_multimodal_embeddings_nki)
    # The kernel returns (hidden, deepstack) when n_ds > 0, else just hidden --
    # a compile-time branch on the static n_ds (see the kernel). Unpack to match.
    if n_ds > 0:
        out_hidden, out_ds = wrapped[get_logical_nc_config()](
            hidden_states,
            encoder_embedding_buffer,
            local_encoder_slots,
            local_encoder_embedding_positions,
        )
        return out_hidden, out_ds
    out_hidden = wrapped[get_logical_nc_config()](
        hidden_states,
        encoder_embedding_buffer,
        local_encoder_slots,
        local_encoder_embedding_positions,
    )
    return out_hidden, None


@nki.jit
def _merge_multimodal_embeddings_nki(
    hidden_states,
    buffer,
    local_encoder_slots,
    local_encoder_embedding_positions,
):
    """Fused gather + scatter merge (validated on sim + device; see module docstring).

    For each tile of ``pmax`` rows:
      1. load the tile's slots ``local_encoder_slots[tile]`` and gather
         ``buffer_flat[local_encoder_slots[tile]]`` -> SBUF ``[rows, fat_dim]``
         with one indirect DMA,
      2. load the tile's local destination rows
         ``local_encoder_embedding_positions[tile]``,
      3. scatter the main slice into ``out_hidden`` and each deepstack slice
         into ``out_ds[n]`` with ``oob_mode.skip`` dropping text positions
         (``local_len``).

    The loop runs ``ceil(R / pmax)`` times whatever the cache block size, and
    each DMA moves up to ``pmax`` rows. No ``[R, fat_dim]`` intermediate is
    built.
    """
    num_blocks, block_size, fat_dim = buffer.shape
    local_len, hidden_dim = hidden_states.shape
    R = local_encoder_slots.shape[0]
    N_ds = (fat_dim - hidden_dim) // hidden_dim
    pmax = nl.tile_size.pmax
    n_tiles = div_ceil(R, pmax)

    # Outputs live in HBM. out_hidden is seeded with the token embeddings (all
    # rows valid); out_ds (only when there are deepstack levels) starts zeroed
    # because the scatter only writes the rows that carry an encoder token.
    out_hidden = nl.ndarray(
        hidden_states.shape, hidden_states.dtype, buffer=nl.shared_hbm
    )
    nisa.dma_copy(out_hidden, hidden_states)  # HBM->HBM (validated on sim + device)

    # Each deepstack level is its OWN standalone HBM tensor so oob_mode.skip
    # bounds dropped/sentinel rows to [0, local_len) per level. A shared
    # [N_ds, local_len, hidden_dim] tensor sliced as out_ds[n] does NOT re-bound
    # the skip check, so an OOB row (index == local_len) would leak into the
    # next level's row 0. Assembled into the [N_ds, ...] output at the end.
    ds_levels = []
    for n in range(N_ds):  # compile-time (N_ds derived from static shapes)
        lvl = nl.ndarray(
            (local_len, hidden_dim), hidden_states.dtype, buffer=nl.shared_hbm
        )
        _zero_hbm(lvl, hidden_dim)
        ds_levels.append(lvl)

    # Flat view of the cache: buffer[b, t, :] == buffer_flat[b*block_size + t, :].
    buffer_flat = buffer.reshape((num_blocks * block_size, fat_dim))

    for pt in range(n_tiles):  # R is a compile-time constant
        row0 = pt * pmax
        rows = min(pmax, R - row0)  # compile-time (R static)

        # This tile's slots, one per partition (transpose-on-load).
        src_rows = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src_rows,
            local_encoder_slots[row0 : row0 + rows].reshape((1, rows)).permute((1, 0)),
        )

        # Gather this tile's rows: [rows, fat_dim].
        blk_sb = nl.ndarray((rows, fat_dim), dtype=buffer.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            src=buffer_flat.ap(
                pattern=[[fat_dim, rows], [1, fat_dim]],
                offset=0,
                vector_offset=src_rows,
                indirect_dim=0,
            ),
            dst=blk_sb,
            name=f"merge_multimodal_gather_t{pt}",
        )

        # Local destination rows. A text position (local_len) is outside
        # [0, local_len), and the scatter drops it.
        pos = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            pos,
            local_encoder_embedding_positions[row0 : row0 + rows]
            .reshape((1, rows))
            .permute((1, 0)),
        )  # transpose-on-load into the partition dim

        # Scatter main embedding (first hidden_dim columns).
        nisa.dma_copy(
            src=blk_sb[:, 0:hidden_dim],
            dst=out_hidden.ap(
                pattern=[[hidden_dim, rows], [1, hidden_dim]],
                offset=0,
                vector_offset=pos,
                indirect_dim=0,
            ),
            oob_mode=oob_mode.skip,
            name=f"merge_multimodal_scatter_main_t{pt}",
        )

        # Scatter each deepstack level (cols hidden_dim*(1+n):hidden_dim*(2+n)).
        for n in range(N_ds):
            lo = hidden_dim * (1 + n)
            nisa.dma_copy(
                src=blk_sb[:, lo : lo + hidden_dim],
                dst=ds_levels[n].ap(
                    pattern=[[hidden_dim, rows], [1, hidden_dim]],
                    offset=0,
                    vector_offset=pos,
                    indirect_dim=0,
                ),
                oob_mode=oob_mode.skip,
                name=f"merge_multimodal_scatter_ds{n}_t{pt}",
            )

    # Match the arity the wrapper unpacks: (hidden, deepstack) with deepstack,
    # else just hidden. Compile-time branch on the static N_ds.
    if N_ds > 0:
        # Assemble the standalone levels into [N_ds, local_len, hidden_dim].
        out_ds = nl.ndarray(
            (N_ds, local_len, hidden_dim), hidden_states.dtype, buffer=nl.shared_hbm
        )
        for n in range(N_ds):
            nisa.dma_copy(out_ds[n], ds_levels[n])
        return out_hidden, out_ds
    return out_hidden


def _zero_hbm(hbm_2d, cols):
    """Zero an HBM ``[rows, cols]`` tensor in pmax-row tiles.

    Runs during kernel setup (before the block loop), so its ``zero_sb`` SBUF
    tile is not co-resident with the block loop's ``blk_sb``. ``memset`` runs
    once before the tile loop; the loop only reads ``zero_sb`` as a DMA source
    and never writes it, so the single memset stays valid for every tile.
    """
    rows = hbm_2d.shape[0]
    pmax = nl.tile_size.pmax
    zero_sb = nl.ndarray((pmax, cols), dtype=hbm_2d.dtype, buffer=nl.sbuf)
    nisa.memset(zero_sb, 0)
    num_tiles = div_ceil(rows, pmax)
    for tile in range(num_tiles):
        tile_rows = min(pmax, rows - tile * pmax)
        nisa.dma_copy(
            hbm_2d[nl.ds(tile * pmax, tile_rows), :],
            zero_sb[0:tile_rows, :],
        )
