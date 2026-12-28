# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Block packing of the vision encoder inputs (CPU side).

Adapted from ``vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py`` of
vLLM Neuron 0.32.0.1.3.0, without the video helpers and the unpack indices that
this model does not use.

The vision encoder runs a fixed number of attention blocks of a fixed size, so
that its compiled graph keeps static shapes. The functions here pack the
patches of each image into those blocks, build the block-local attention
bounds, and map each merged output row to its slot in the on-device encoder
cache.

  1. ffd_pack_for_bucket -- FFD packing (``vllm_neuron.utils.ffd_packing``)
     and the bucket that holds it
  2. pack_into_blocks -- copy the packing sources into a block buffer
     BlockPackBuffer -- one block buffer that encoder calls reuse
  3. compute_block_bounds -- block-local attention bounds
  4. compute_cache_scatter_indices -- encoder cache slot of each merged row
  5. select_vision_block_size -- attention block size of one encoder run
  6. select_vision_bucket -- bucket of one encoder run
  7. pack_vision_run -- block size, packing and bucket of one encoder run
  8. split_items_for_bucket -- split the items of one step into encoder runs
"""

from __future__ import annotations

import torch

from vllm_neuron.model.neuron_config import compiled_block_count
from vllm_neuron.utils.ffd_packing import (  # noqa: F401  (re-exported)
    BlockAssignment,
    ffd_pack_images,
)


def ffd_pack_for_bucket(
    tokens_per_image: list[int],
    block_size: int,
    buckets: list[int],
    dp_size: int = 1,
) -> tuple[int, BlockAssignment]:
    """Pack the items with FFD, then select a bucket that holds the packing.

    FFD keeps each item whole inside one block. Items that do not tile the
    block leave unused space, so the packing can need more blocks than
    ``ceil(sum(tokens_per_image) / block_size)``. Pack with one block per item
    first, then select the smallest bucket whose compiled graph has at least
    the blocks that the packing uses. First fit fills the blocks in order, so
    the used blocks come first. Pad the assignment with empty blocks to the
    bucket.

    Args:
        tokens_per_image: Raw token count of each item (image or video frame).
            Each count must be at most ``block_size``.
        block_size: Vision attention block size.
        buckets: Configured vision buckets, in raw tokens.
        dp_size: Vision DP degree. The block count is a multiple of it.

    Returns:
        ``(bucket, assignment)``. ``assignment.num_blocks`` is the block count
        of the bucket.

    Raises:
        ValueError: If an item exceeds ``block_size``, or no bucket holds the
            packed blocks.

    Example:
        >>> bucket, a = ffd_pack_for_bucket([600, 600, 600], 1024, [2048, 3072])
        >>> bucket, a.num_blocks, [len(b) for b in a.bins]
        (3072, 3, [1, 1, 1])
    """
    packed = ffd_pack_images(tokens_per_image, block_size, len(tokens_per_image))
    used_blocks = sum(1 for items in packed.bins if items)
    bucket, num_blocks = select_vision_bucket(
        sum(tokens_per_image),
        buckets,
        block_size,
        dp_size=dp_size,
        min_blocks=used_blocks,
    )
    bins = packed.bins[:used_blocks] + [[] for _ in range(num_blocks - used_blocks)]
    return bucket, BlockAssignment(
        bins=bins, num_blocks=num_blocks, block_size=block_size
    )


def pack_into_blocks(
    sources: list[torch.Tensor],
    assignment: BlockAssignment,
    out: torch.Tensor,
) -> torch.Tensor:
    """Copy packing sources into ``out`` and zero only the padding.

    Each block holds its sources in index order, then zeros. Old data in ``out``
    does not change the result.

    Raises:
        ValueError: If ``out`` does not agree with the assignment or the sources.
    """
    if tuple(out.shape[:2]) != (assignment.num_blocks, assignment.block_size):
        raise ValueError(
            f"Block buffer shape {tuple(out.shape)} does not agree with the "
            f"assignment ({assignment.num_blocks} blocks of {assignment.block_size} "
            "tokens). Get the buffer for this assignment."
        )
    for i, src in enumerate(sources):
        if src.dtype != out.dtype or tuple(src.shape[1:]) != tuple(out.shape[2:]):
            raise ValueError(
                f"Source {i} has dtype {src.dtype} and shape {tuple(src.shape)}, but "
                f"the block buffer has dtype {out.dtype} and trailing shape "
                f"{tuple(out.shape[2:])}. Get a buffer that agrees with the sources."
            )

    for b, block_images in enumerate(assignment.bins):
        block_offset = 0
        for img_idx in sorted(block_images):
            src = sources[img_idx]
            n = src.shape[0]
            out[b, block_offset : block_offset + n] = src
            block_offset += n
        # Zero only the padding.
        if block_offset < assignment.block_size:
            out[b, block_offset:].zero_()

    return out


class BlockPackBuffer:
    """A CPU block buffer that encoder calls reuse.

    The first ``get`` allocates ``reserve_blocks`` blocks. Each ``get`` returns a
    view of the leading blocks. A view shares storage with the buffer, holds old
    data, and is valid until the next ``get``.
    """

    def __init__(self, reserve_blocks: int) -> None:
        self._reserve_blocks = reserve_blocks
        self._buffer: torch.Tensor | None = None

    def get(
        self,
        num_blocks: int,
        block_size: int,
        trailing_shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return a ``[num_blocks, block_size, *trailing_shape]`` view.

        Raises:
            ValueError: If the call needs more blocks than the reserve.
        """
        if num_blocks > self._reserve_blocks:
            raise ValueError(
                f"The call needs {num_blocks} blocks, but the vision pixel buffer "
                f"reserves {self._reserve_blocks}. Reserve the block count of the "
                "largest encoder bucket."
            )
        if self._buffer is None:
            self._buffer = torch.empty(
                (self._reserve_blocks, block_size, *trailing_shape), dtype=dtype
            )
        return self._buffer[:num_blocks]


def compute_block_bounds(
    tokens_per_image: list[int],
    assignment: BlockAssignment,
    grid_thw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token attention bounds in block-local coordinates.

    Each image's tokens attend only within that image. When an image has
    multiple frames (T > 1), each frame is a separate attention group.
    Bounds are relative to the start of the block.

    Args:
        tokens_per_image: Token count per image.
        assignment: Image-to-block mapping.
        grid_thw: [num_images, 3] — (T, H, W) per image.

    Returns:
        (bound_min, bound_max) each [num_blocks, block_size, 1] int32.
    """
    bound_min = torch.zeros(
        assignment.num_blocks, assignment.block_size, 1, dtype=torch.int32
    )
    bound_max = torch.zeros(
        assignment.num_blocks, assignment.block_size, 1, dtype=torch.int32
    )

    for b, block_images in enumerate(assignment.bins):
        block_offset = 0
        for img_idx in sorted(block_images):
            t = int(grid_thw[img_idx, 0].item())
            h = int(grid_thw[img_idx, 1].item())
            w = int(grid_thw[img_idx, 2].item())
            tokens_per_frame = h * w

            for frame in range(t):
                frame_start = block_offset + frame * tokens_per_frame
                frame_end = frame_start + tokens_per_frame
                bound_min[b, frame_start:frame_end, 0] = frame_start
                bound_max[b, frame_start:frame_end, 0] = frame_end

            block_offset += tokens_per_image[img_idx]

    return bound_min, bound_max


def compute_cache_scatter_indices(
    tokens_per_image: list[int],
    assignment: BlockAssignment,
    per_item_encoder_cache_blocks: list[list[int]],
    spatial_merge_size: int,
    encoder_cache_block_size: int,
    encoder_cache_scratch_block_id: int,
) -> torch.Tensor:
    """Map each merged VE output row to its slot in the ENCODER cache buffer.

    "Cache" here always means the on-device *encoder* cache
    (``EncoderCacheBlocks``), never the KV cache. The vision encoder emits
    ``[num_ve_blocks, merged_bs, fat_dim]`` (merged_bs = block_size //
    merge_factor). The encoder cache buffer is
    ``[num_encoder_cache_blocks, encoder_cache_block_size, fat_dim]``. This
    builds the flat scatter index the graph uses to write the former into the
    latter: the graph splits each flat slot into ``(block, offset)`` and does
    ``buffer.index_put_((write_indices // bs, write_indices % bs), ve_flat)``.

    ``write_indices[p]`` is the destination flat slot
    (``encoder_cache_block * encoder_cache_block_size + slot``) for packed source
    row ``p = b * merged_bs + within_block_offset``. Real rows map to their
    frame's encoder cache blocks (contiguous); every other (padding / unused)
    source row maps to the encoder cache scratch block, whose duplicate writes
    are harmless.

    An item fills its encoder cache blocks densely. When its merged-token
    count is not a multiple of ``encoder_cache_block_size``, the tail of its
    last block stays unused (``EncoderCacheBlocks`` records the real token
    count of each block, and the readers skip the tail).

    Args:
        tokens_per_image: Raw (pre-merger) token count per packed item/frame,
            indexed the same as ``assignment.bins``.
        assignment: Image-to-block mapping from ``ffd_pack_images``.
        per_item_encoder_cache_blocks: For each item/frame (same index space as
            ``tokens_per_image``), the ordered encoder cache block ids it owns.
        spatial_merge_size: Merger spatial merge factor (merge_factor = size**2).
        encoder_cache_block_size: Post-merger tokens per encoder cache block.
        encoder_cache_scratch_block_id: Encoder cache block absorbing padding
            writes.

    Returns:
        ``write_indices``: ``[num_ve_blocks * merged_bs]`` int64.

    Example:
        >>> # one 8-token item (merge 4 -> 2 merged), encoder_cache_block_size 1
        >>> a = ffd_pack_images([8], block_size=8, num_blocks=1)
        >>> idx = compute_cache_scatter_indices([8], a, [[0, 1]], 2, 1, 3)
        >>> idx.tolist()
        [0, 1]
    """
    merge_factor = spatial_merge_size**2
    merged_bs = assignment.block_size // merge_factor
    total_src = assignment.num_blocks * merged_bs
    scratch_slot = encoder_cache_scratch_block_id * encoder_cache_block_size

    write_indices = torch.full((total_src,), scratch_slot, dtype=torch.int64)

    for b, block_images in enumerate(assignment.bins):
        block_merged_offset = 0
        for img_idx in sorted(block_images):
            num_merged = tokens_per_image[img_idx] // merge_factor
            packed_start = b * merged_bs + block_merged_offset
            # One vector write per item. A Python loop of scalar writes costs
            # one tensor operation per merged token.
            blocks = torch.as_tensor(
                per_item_encoder_cache_blocks[img_idx], dtype=torch.int64
            )
            k = torch.arange(num_merged, dtype=torch.int64)
            write_indices[packed_start : packed_start + num_merged] = (
                blocks[k // encoder_cache_block_size] * encoder_cache_block_size
                + k % encoder_cache_block_size
            )
            block_merged_offset += num_merged

    return write_indices


def select_vision_block_size(
    tokens_per_item: list[int],
    block_sizes: list[int],
) -> int:
    """Select the smallest attention block size that holds the largest item.

    An item is one image or one video temporal patch group. An item must fit
    in one block, so that its attention is complete. Attention cost grows with the square of the
    block size. Thus the smallest size that holds the largest item costs least.

    Args:
        tokens_per_item: Raw (pre-merger) token count for each image or
            temporal patch group.
        block_sizes: The compiled attention block sizes, from the smallest to
            the largest.

    Returns:
        The attention block size for the run.

    Raises:
        ValueError: If the largest item is larger than the largest block size.

    Example:
        >>> select_vision_block_size([1024, 1024], [1024, 8192])
        1024
    """
    largest_item = max(tokens_per_item)
    for block_size in block_sizes:
        if largest_item <= block_size:
            return block_size
    raise ValueError(
        f"A vision item has {largest_item} tokens, more than the largest encoder "
        f"attention block size ({max(block_sizes)}). An image or a video frame "
        "must fit in one block so that its attention is complete. Add a graph "
        "with a larger block to encoder_graph_shapes, or reduce max_pixels."
    )


def select_vision_bucket(
    total_tokens: int,
    buckets: list[int],
    block_size: int,
    dp_size: int = 1,
    min_blocks: int = 0,
) -> tuple[int, int]:
    """Select smallest bucket >= total_tokens and derive num_blocks.

    Args:
        total_tokens: Total vision tokens across all images.
        buckets: Configured bucket sizes (sorted ascending, must not be empty).
        block_size: Vision attention block size.
        dp_size: Vision DP degree. num_blocks is padded to be divisible by dp_size.
        min_blocks: The bucket's graph must have at least this many blocks.

    Returns:
        (bucket, num_blocks) tuple.

    Raises:
        ValueError: If buckets is empty, or no bucket holds total_tokens in at
            least min_blocks blocks.
    """
    if not buckets:
        raise ValueError(
            "The vision encoder must be configured with at least one graph. "
            "Set encoder_graph_shapes in encoder_neuron_config."
        )

    sorted_buckets = sorted(buckets)
    for bucket in sorted_buckets:
        if bucket >= total_tokens:
            # Pad num_blocks to a multiple of dp_size for an even scatter.
            num_blocks = compiled_block_count(bucket, block_size, dp_size)
            if num_blocks >= min_blocks:
                return bucket, num_blocks

    if total_tokens <= sorted_buckets[-1]:
        graph_blocks = compiled_block_count(sorted_buckets[-1], block_size, dp_size)
        raise ValueError(
            f"The vision items need {min_blocks} encoder attention blocks of "
            f"{block_size} tokens, more than the {graph_blocks} blocks of the "
            f"largest configured bucket ({sorted_buckets[-1]}). Add a graph with "
            f"more blocks to encoder_graph_shapes, or reduce input image size."
        )
    raise ValueError(
        f"Total vision tokens ({total_tokens}) exceeds largest configured "
        f"bucket ({sorted_buckets[-1]}). Add a larger graph to "
        f"encoder_graph_shapes, or reduce input image size."
    )


def pack_vision_run(
    tokens_per_item: list[int],
    block_sizes: list[int],
    buckets: list[int],
    dp_size: int = 1,
    buckets_by_size: dict[int, list[int]] | None = None,
) -> tuple[int, BlockAssignment]:
    """Pack one encoder run into blocks of the smallest block size that fits it.

    Start at the smallest block size that holds the largest item. If no bucket
    holds the FFD packing at that size, try the next larger size. A larger block
    can hold items that need a block each at the smaller size. With one block
    size, this is ``ffd_pack_for_bucket``.

    Args:
        tokens_per_item: Raw (pre-merger) token count for each image or frame.
        block_sizes: The compiled attention block sizes, from the smallest to
            the largest.
        buckets: Configured vision buckets, in raw tokens.
        dp_size: Vision DP degree. The block count is a multiple of it.
        buckets_by_size: Optional buckets for each block size
            (``EncoderNeuronConfig.get_buckets_by_block_size``). With an explicit
            graph list, each block size has only the buckets of its own graphs.
            None: every block size uses ``buckets``.

    Returns:
        ``(bucket, assignment)`` for the selected block size.

    Raises:
        ValueError: If an item is larger than the largest block size, or no
            bucket holds the packing at the largest block size.
    """
    first = select_vision_block_size(tokens_per_item, block_sizes)
    sizes = [block_size for block_size in block_sizes if block_size >= first]

    def size_buckets(block_size: int) -> list[int]:
        if buckets_by_size is None:
            return buckets
        return buckets_by_size[block_size]

    for block_size in sizes[:-1]:
        try:
            return ffd_pack_for_bucket(
                tokens_per_item, block_size, size_buckets(block_size), dp_size=dp_size
            )
        except ValueError:
            continue
    return ffd_pack_for_bucket(
        tokens_per_item, sizes[-1], size_buckets(sizes[-1]), dp_size=dp_size
    )


def split_items_for_bucket(
    frame_tokens_per_item: list[list[int]],
    block_sizes: list[int],
    buckets: list[int],
    dp_size: int = 1,
    buckets_by_size: dict[int, list[int]] | None = None,
) -> list[list[int]]:
    """Split the items of one encoder step into runs that each fit one bucket.

    The scheduler limits the embed tokens of one step to the largest bucket.
    FFD keeps each frame whole inside one attention block, so the frames of
    one step can need more blocks than one bucket holds. An example is a full
    video shard and the short last shard of the same video. Split the items
    into runs of consecutive items, so that each run fits one bucket. The
    encoder then runs one time for each run. An item never splits across runs.

    Args:
        frame_tokens_per_item: The raw token count of each frame, for each
            item. An image has one frame.
        block_sizes: The compiled attention block sizes, from the smallest to
            the largest.
        buckets: Configured vision buckets, in raw tokens.
        dp_size: Vision DP degree.
        buckets_by_size: Optional buckets for each block size, as for
            ``pack_vision_run``.

    Returns:
        Runs of item indices, in item order. One run means that all items fit
        one bucket. A run of one item can still be too large for every bucket.
        The encoder run of that item then raises.

    Example:
        >>> split_items_for_bucket([[600], [600], [600]], [1024], [2048])
        [[0, 1], [2]]
        >>> split_items_for_bucket([[256, 256], [256]], [1024], [2048])
        [[0, 1]]
    """
    all_frames = [tokens for frames in frame_tokens_per_item for tokens in frames]
    if _fits_one_bucket(all_frames, block_sizes, buckets, dp_size, buckets_by_size):
        return [list(range(len(frame_tokens_per_item)))]
    runs: list[list[int]] = []
    run: list[int] = []
    run_frames: list[int] = []
    for idx, frames in enumerate(frame_tokens_per_item):
        candidate = run_frames + list(frames)
        if run and not _fits_one_bucket(
            candidate, block_sizes, buckets, dp_size, buckets_by_size
        ):
            runs.append(run)
            run, candidate = [], list(frames)
        run.append(idx)
        run_frames = candidate
    runs.append(run)
    return runs


def _fits_one_bucket(
    frame_tokens: list[int],
    block_sizes: list[int],
    buckets: list[int],
    dp_size: int,
    buckets_by_size: dict[int, list[int]] | None = None,
) -> bool:
    """Return True if one encoder run packs the frames into one bucket."""
    try:
        pack_vision_run(
            frame_tokens,
            block_sizes,
            buckets,
            dp_size=dp_size,
            buckets_by_size=buckets_by_size,
        )
    except ValueError:
        return False
    return True
