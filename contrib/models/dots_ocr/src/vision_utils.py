# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Vision packing, 2D RoPE and fused-QKV loader helpers for the dots.ocr encoder.

Adapted from ``vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py``,
``vllm_neuron/model/qwen3_vl/utils/vision_preprocessing.py`` and
``vllm_neuron/model/qwen3_vl/weight_loaders.py`` at v0.32.0.1.3.0, so that this
folder does not import another model's package. The dots.ocr encoder keeps one
image in each attention block (``one_image_per_block``), because each encoder
output block is written to one encoder-cache block.

Every function runs on the CPU before the compiled vision graph, except the
weight loader, which runs at load time.
"""

from __future__ import annotations

import torch

from vllm_neuron.model.neuron_config import compiled_block_count
from vllm_neuron.utils.ffd_packing import BlockAssignment
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def one_image_per_block(
    tokens_per_image: list[int], block_size: int, num_blocks: int
) -> BlockAssignment:
    """Put image ``i`` alone in block ``i``. The remaining blocks stay empty.

    Args:
        tokens_per_image: Raw (pre-merge) patch count of each image.
        block_size: Vision attention block size, in raw patches.
        num_blocks: Block count of the compiled encoder graph.

    Returns:
        The image-to-block assignment.

    Raises:
        ValueError: If an image is larger than one block, or there are more
            images than blocks.

    Example:
        >>> one_image_per_block([4, 2], block_size=4, num_blocks=3).bins
        [[0], [1], []]
    """
    for i, tokens in enumerate(tokens_per_image):
        if tokens > block_size:
            raise ValueError(
                f"Image {i} has {tokens} patches, more than the encoder attention "
                f"block size ({block_size}). Decrease max_pixels, or increase "
                "encoder_attention_block_size."
            )
    if len(tokens_per_image) > num_blocks:
        raise ValueError(
            f"{len(tokens_per_image)} images need {len(tokens_per_image)} encoder "
            f"blocks, but the encoder graph has {num_blocks}."
        )
    bins = [[i] for i in range(len(tokens_per_image))]
    bins += [[] for _ in range(num_blocks - len(tokens_per_image))]
    return BlockAssignment(bins=bins, num_blocks=num_blocks, block_size=block_size)


def select_vision_bucket(
    total_tokens: int,
    buckets: list[int],
    block_size: int,
    dp_size: int = 1,
    min_blocks: int = 0,
) -> tuple[int, int]:
    """Select the smallest bucket that holds the tokens in ``min_blocks`` blocks.

    Args:
        total_tokens: Raw (pre-merge) patches of all the images of one run.
        buckets: Configured buckets, in raw patches.
        block_size: Vision attention block size.
        dp_size: Vision DP degree. The block count is a multiple of it.
        min_blocks: The bucket's graph must have at least this many blocks.

    Returns:
        ``(bucket, num_blocks)``.

    Raises:
        ValueError: If ``buckets`` is empty, or no bucket holds the run.

    Example:
        >>> select_vision_bucket(1024, [2048, 4096], 2048, min_blocks=2)
        (4096, 2)
    """
    if not buckets:
        raise ValueError(
            "The vision encoder needs at least one bucket. Set "
            "num_encoder_input_buckets in encoder_neuron_config."
        )
    for bucket in sorted(buckets):
        if bucket >= total_tokens:
            num_blocks = compiled_block_count(bucket, block_size, dp_size)
            if num_blocks >= min_blocks:
                return bucket, num_blocks
    raise ValueError(
        f"No vision bucket of {sorted(buckets)} holds {total_tokens} patches in "
        f"{min_blocks} attention blocks of {block_size}. Add a larger bucket to "
        "num_encoder_input_buckets, or reduce the input image size."
    )


def split_into_runs(
    tokens_per_image: list[int],
    buckets: list[int],
    block_size: int,
    dp_size: int = 1,
) -> list[list[int]]:
    """Split the images of one encoder step into runs that each fit one bucket.

    Each image takes its own attention block, so a run of ``n`` images needs a
    bucket whose graph has ``n`` blocks. The scheduler gives one step at most
    the merged tokens of the largest bucket, but two images of one step can
    still need more blocks than that bucket's graph has. An image never splits
    across runs.

    Returns:
        Runs of image indices, in image order.

    Example:
        >>> split_into_runs([1024, 1024], [2048], 2048)
        [[0], [1]]
        >>> split_into_runs([1024, 1024], [4096], 2048)
        [[0, 1]]
    """

    def fits(run: list[int]) -> bool:
        try:
            select_vision_bucket(
                sum(tokens_per_image[i] for i in run),
                buckets,
                block_size,
                dp_size=dp_size,
                min_blocks=len(run),
            )
        except ValueError:
            return False
        return True

    runs: list[list[int]] = []
    run: list[int] = []
    for i in range(len(tokens_per_image)):
        if run and not fits(run + [i]):
            runs.append(run)
            run = []
        run.append(i)
    if run:
        runs.append(run)
    return runs


def scatter_to_blocks(
    flat_tensor: torch.Tensor,
    tokens_per_image: list[int],
    assignment: BlockAssignment,
) -> torch.Tensor:
    """Scatter a flat per-patch tensor into a new zero-padded block layout.

    Args:
        flat_tensor: ``[total_tokens, ...]``, the images concatenated in order.
        tokens_per_image: Patch count of each image (sum = total_tokens).
        assignment: The image-to-block mapping.

    Returns:
        ``[num_blocks, block_size, ...]``. Each block holds its images in index
        order, then zeros.

    Example:
        >>> a = one_image_per_block([2, 1], block_size=4, num_blocks=2)
        >>> scatter_to_blocks(torch.ones(3, 1), [2, 1], a)[:, :, 0].tolist()
        [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    """
    out = flat_tensor.new_zeros(
        (assignment.num_blocks, assignment.block_size, *flat_tensor.shape[1:])
    )
    sources = list(flat_tensor.split(tokens_per_image))
    for b, block_images in enumerate(assignment.bins):
        offset = 0
        for i in sorted(block_images):
            n = sources[i].shape[0]
            out[b, offset : offset + n] = sources[i]
            offset += n
    return out


def compute_block_bounds(
    tokens_per_image: list[int],
    assignment: BlockAssignment,
    grid_thw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the per-patch attention bounds in block-local coordinates.

    The patches of one frame attend only to each other. The rows of an empty
    block, and the rows after the last image of a block, get ``[0, 0)`` and
    attend to nothing.

    Args:
        tokens_per_image: Patch count of each image.
        assignment: The image-to-block mapping.
        grid_thw: ``[num_images, 3]``, the (T, H, W) of each image.

    Returns:
        ``(bound_min, bound_max)``, each ``[num_blocks, block_size, 1]`` int32.
    """
    bound_min = torch.zeros(
        assignment.num_blocks, assignment.block_size, 1, dtype=torch.int32
    )
    bound_max = torch.zeros(
        assignment.num_blocks, assignment.block_size, 1, dtype=torch.int32
    )
    for b, block_images in enumerate(assignment.bins):
        block_offset = 0
        for i in sorted(block_images):
            t, h, w = (int(v) for v in grid_thw[i].tolist())
            for frame in range(t):
                start = block_offset + frame * h * w
                bound_min[b, start : start + h * w, 0] = start
                bound_max[b, start : start + h * w, 0] = start + h * w
            block_offset += tokens_per_image[i]
    return bound_min, bound_max


def compute_rotary_pos_emb(
    grid_thw: torch.Tensor,
    head_dim: int,
    spatial_merge_size: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the 2D rotary position embedding of each patch.

    Each patch gets a (row, col) position in its image, in the order of the
    spatial merge (``merge_size x merge_size`` windows, row-major). The row
    and the column each take half of the rotary dimension, as in the HF
    dots.ocr ``VisionRotaryEmbedding`` (theta 1e4 on ``head_dim // 2``).

    Args:
        grid_thw: ``[num_images, 3]``, the (T, H, W) of each image.
        head_dim: Attention head dimension.
        spatial_merge_size: Spatial merge factor.
        theta: RoPE base frequency.

    Returns:
        ``(cos, sin)``, each ``[total_tokens, head_dim]`` FP32.
    """
    half_dim = head_dim // 2
    max_hw = int(grid_thw[:, 1:].max().item())
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
    )
    freq_table = torch.outer(torch.arange(max_hw, dtype=torch.float32), inv_freq)

    total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long)
    offset = 0
    for num_frames, height, width in grid_thw.tolist():
        merged_h = height // spatial_merge_size
        merged_w = width // spatial_merge_size
        intra = torch.arange(spatial_merge_size)
        row_idx = (
            torch.arange(merged_h)[:, None, None, None] * spatial_merge_size
            + intra[None, None, :, None]
        )
        col_idx = (
            torch.arange(merged_w)[None, :, None, None] * spatial_merge_size
            + intra[None, None, None, :]
        )
        shape = (merged_h, merged_w, spatial_merge_size, spatial_merge_size)
        coords = torch.stack(
            (row_idx.expand(shape).reshape(-1), col_idx.expand(shape).reshape(-1)),
            dim=-1,
        )
        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)
        pos_ids[offset : offset + coords.shape[0]] = coords
        offset += coords.shape[0]

    rotary = freq_table[pos_ids].flatten(1)  # [total_tokens, half_dim]
    emb = torch.cat((rotary, rotary), dim=-1)  # [total_tokens, head_dim]
    return emb.cos(), emb.sin()


def vis_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Shard the fused ``[3 * H, H]`` vision QKV weight by heads.

    Rank ``r`` takes rows ``[r * hd, (r + 1) * hd)`` of each of Q, K and V,
    where ``hd = num_heads_per_rank * head_dim``. The result is transposed to
    ``[H, 3 * hd]``, the layout that ``NF.qkv_proj`` takes.

    Args:
        num_heads_per_rank: Attention heads of one TP rank.
        head_dim: Dimension of one head.
        vis_hidden_size: Vision hidden size ``H``.

    Returns:
        The weight loader.
    """
    hd = num_heads_per_rank * head_dim
    hidden = vis_hidden_size

    def transform(slices, rank):
        w = slices[0][:]  # [3 * H, H]
        q = w[rank * hd : (rank + 1) * hd]
        k = w[hidden + rank * hd : hidden + (rank + 1) * hd]
        v = w[2 * hidden + rank * hd : 2 * hidden + (rank + 1) * hd]
        return torch.cat([q, k, v], dim=0).T.contiguous()  # [H, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)
