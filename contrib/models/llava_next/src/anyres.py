# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU planning for the LLaVA-NeXT anyres image layout.

LLaVA-NeXT encodes one image as one base crop (the resized full image) and a
grid of high-resolution crops. Each crop gives 24 x 24 = 576 features after the
class token is dropped. The merge step does these operations:

1. Put the 576 base-crop features first.
2. Arrange the grid crops as one ``(nph * 24) x (npw * 24)`` feature map.
3. Remove the rows or the columns that the processor padding added
   (``unpad_image``).
4. Add one ``image_newline`` vector at the end of each remaining row.
5. Flatten the map row by row.

An image with only the base crop gets the 576 features and one newline.

The functions here compute this layout as integer indices on the CPU. The
encoder graph then writes each feature row and each newline straight to its
encoder cache row with ``index_put_``. The graph has static shapes and no
data-dependent slices.

The arithmetic follows ``transformers`` ``select_best_resolution``,
``get_anyres_image_grid_shape`` and ``unpad_image``, and vLLM
``LlavaNextProcessingInfo.get_num_image_tokens``. The unit tests compare the
two implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def select_best_resolution(
    original_size: tuple[int, int], possible_resolutions: list
) -> tuple[int, int]:
    """Return the ``(height, width)`` pinpoint that fits the image best.

    Example:
        >>> select_best_resolution((480, 640), [[336, 672], [672, 672]])
        (672, 672)
    """
    original_height, original_width = original_size
    best_fit = None
    max_effective = 0
    min_wasted = float("inf")
    for height, width in possible_resolutions:
        scale = min(width / original_width, height / original_height)
        down_w = int(original_width * scale)
        down_h = int(original_height * scale)
        effective = min(down_w * down_h, original_width * original_height)
        wasted = width * height - effective
        if effective > max_effective or (
            effective == max_effective and wasted < min_wasted
        ):
            max_effective = effective
            min_wasted = wasted
            best_fit = (height, width)
    return best_fit


def anyres_grid_shape(
    image_size: tuple[int, int], grid_pinpoints: list, crop_size: int
) -> tuple[int, int]:
    """Return the crop grid ``(num_patch_height, num_patch_width)``.

    Example:
        >>> anyres_grid_shape((480, 640), [[336, 672], [672, 672]], 336)
        (2, 2)
    """
    height, width = select_best_resolution(image_size, grid_pinpoints)
    return height // crop_size, width // crop_size


@dataclass(frozen=True)
class UnpadExtent:
    """The part of the grid feature map that the unpad step keeps.

    Attributes:
        row_start: First kept row of the full grid map.
        num_rows: Number of kept rows.
        col_start: First kept column of the full grid map.
        num_cols: Number of kept columns.
    """

    row_start: int
    num_rows: int
    col_start: int
    num_cols: int


def unpad_extent(
    image_size: tuple[int, int],
    num_patch_height: int,
    num_patch_width: int,
    patches_per_side: int,
) -> UnpadExtent:
    """Return the kept region of the ``(nph * p) x (npw * p)`` grid map.

    Example:
        >>> unpad_extent((480, 640), 2, 2, 24)
        UnpadExtent(row_start=6, num_rows=36, col_start=0, num_cols=48)
    """
    original_height, original_width = image_size
    current_height = patches_per_side * num_patch_height
    current_width = patches_per_side * num_patch_width
    if original_width / original_height > current_width / current_height:
        new_height = int(round(original_height * (current_width / original_width), 7))
        padding = (current_height - new_height) // 2
        return UnpadExtent(padding, current_height - 2 * padding, 0, current_width)
    new_width = int(round(original_width * (current_height / original_height), 7))
    padding = (current_width - new_width) // 2
    return UnpadExtent(0, current_height, padding, current_width - 2 * padding)


@dataclass(frozen=True)
class ImageLayout:
    """The anyres layout of one image.

    Attributes:
        image_size: Original ``(height, width)``.
        num_crops: Crops that the encoder runs, ``1 + nph * npw``.
        sources: One entry for each image token, in token order. A value
            ``>= 0`` is the image-local feature row ``crop * 576 + patch``.
            The value ``-1`` is an ``image_newline`` token.
    """

    image_size: tuple[int, int]
    num_crops: int
    sources: tuple[int, ...]

    @property
    def num_tokens(self) -> int:
        return len(self.sources)


def plan_image_layout(
    image_size: tuple[int, int],
    grid_pinpoints: list,
    crop_size: int = 336,
    patches_per_side: int = 24,
) -> ImageLayout:
    """Compute the token order of one image after the anyres merge.

    Args:
        image_size: Original ``(height, width)`` of the image.
        grid_pinpoints: ``image_grid_pinpoints`` from the HF config.
        crop_size: Pixel size of one crop (``vision_config.image_size``).
        patches_per_side: Patches along one crop side
            (``image_size // patch_size``).

    Returns:
        The image layout.

    Example:
        >>> layout = plan_image_layout((336, 336), [[336, 672], [672, 336]])
        >>> layout.num_crops, layout.num_tokens
        (3, 1176)
    """
    height, width = int(image_size[0]), int(image_size[1])
    patches_per_crop = patches_per_side * patches_per_side
    nph, npw = anyres_grid_shape((height, width), grid_pinpoints, crop_size)
    num_grid_crops = nph * npw
    sources = list(range(patches_per_crop))
    if num_grid_crops == 0:
        sources.append(-1)
        return ImageLayout((height, width), 1, tuple(sources))

    extent = unpad_extent((height, width), nph, npw, patches_per_side)
    for y in range(extent.row_start, extent.row_start + extent.num_rows):
        crop_row, patch_row = divmod(y, patches_per_side)
        for x in range(extent.col_start, extent.col_start + extent.num_cols):
            crop_col, patch_col = divmod(x, patches_per_side)
            crop = 1 + crop_row * npw + crop_col
            sources.append(
                crop * patches_per_crop + patch_row * patches_per_side + patch_col
            )
        sources.append(-1)
    return ImageLayout((height, width), 1 + num_grid_crops, tuple(sources))


def num_image_tokens(
    image_size: tuple[int, int],
    grid_pinpoints: list,
    crop_size: int = 336,
    patches_per_side: int = 24,
) -> int:
    """Return the number of image tokens for one image.

    Example:
        >>> num_image_tokens((672, 672), [[672, 672]])
        2928
    """
    return plan_image_layout(
        image_size, grid_pinpoints, crop_size, patches_per_side
    ).num_tokens


def max_crops_per_image(grid_pinpoints: list, crop_size: int = 336) -> int:
    """Return the largest crop count of any pinpoint, base crop included.

    Example:
        >>> max_crops_per_image([[336, 672], [672, 672]])
        5
    """
    return 1 + max((h // crop_size) * (w // crop_size) for h, w in grid_pinpoints)


def max_image_tokens(
    grid_pinpoints: list, crop_size: int = 336, patches_per_side: int = 24
) -> int:
    """Return the largest image token count over the pinpoints.

    vLLM uses the same search in ``get_image_size_with_most_features``.

    Example:
        >>> max_image_tokens([[336, 672], [672, 336], [672, 672]])
        2928
    """
    return max(
        num_image_tokens((h, w), grid_pinpoints, crop_size, patches_per_side)
        for h, w in grid_pinpoints
    )


def crops_for_bucket(bucket: int, block_size: int, dp_size: int) -> int:
    """Return the crop count of one encoder call for a token bucket.

    One crop fills one attention block. The count is rounded up to a multiple
    of ``dp_size``, the same rule as
    ``EncoderNeuronConfig.num_total_encoder_attention_blocks``.

    Example:
        >>> crops_for_bucket(10240, 640, 16)
        16
    """
    blocks = -(-bucket // block_size)
    return -(-blocks // dp_size) * dp_size


def group_images_into_calls(
    crop_counts: list[int], max_crops_per_call: int
) -> list[list[int]]:
    """Split the images into encoder calls in order.

    Each call holds whole images and at most ``max_crops_per_call`` crops.

    Example:
        >>> group_images_into_calls([5, 5, 3, 1], 8)
        [[0], [1, 2], [3]]
    """
    calls: list[list[int]] = []
    current: list[int] = []
    used = 0
    for index, count in enumerate(crop_counts):
        if count > max_crops_per_call:
            raise ValueError(
                f"Image {index} has {count} crops. The largest encoder bucket "
                f"holds {max_crops_per_call} crops. Add a larger "
                "num_encoder_input_buckets entry."
            )
        if current and used + count > max_crops_per_call:
            calls.append(current)
            current, used = [], 0
        current.append(index)
        used += count
    if current:
        calls.append(current)
    return calls


def pick_bucket_crops(num_crops: int, bucket_crops: list[int]) -> int:
    """Return the smallest bucket crop count that holds ``num_crops``.

    Example:
        >>> pick_bucket_crops(6, [4, 8, 16])
        8
    """
    for crops in sorted(bucket_crops):
        if crops >= num_crops:
            return crops
    raise ValueError(
        f"{num_crops} crops do not fit in any encoder bucket "
        f"({sorted(bucket_crops)} crops). Add a larger num_encoder_input_buckets "
        "entry."
    )


def compute_write_indices(
    layouts: list[ImageLayout],
    cache_rows: list[list[int]],
    num_call_crops: int,
    patches_per_crop: int,
    newlines_per_crop: int,
    scratch_row: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each encoder output row and each newline to a cache row.

    Args:
        layouts: Layout of each image in the call, in crop order.
        cache_rows: For each image, the flat cache row of each image token.
        num_call_crops: Crop count of the compiled bucket.
        patches_per_crop: Feature rows of one crop (576).
        newlines_per_crop: Newline slots of one crop. The total
            ``num_call_crops * newlines_per_crop`` must hold every newline.
        scratch_row: Cache row that takes the unused writes.

    Returns:
        ``write_indices`` ``[num_call_crops * patches_per_crop]`` int64 and
        ``newline_indices`` ``[num_call_crops * newlines_per_crop]`` int64.

    Example:
        >>> layout = plan_image_layout((336, 336), [[336, 336]])
        >>> rows = [list(range(layout.num_tokens))]
        >>> w, n = compute_write_indices([layout], rows, 2, 576, 24, 9999)
        >>> int(w[576]), int(n[0]), int(n[24])
        (576, 600, 9999)
    """
    # Check the crop count first. A crop that is out of range gives an index
    # that is out of range in the write loop below.
    total_crops = sum(layout.num_crops for layout in layouts)
    if total_crops > num_call_crops:
        raise ValueError(
            f"The call has {total_crops} crops but the bucket holds "
            f"{num_call_crops}. Pick a larger bucket."
        )
    write = torch.full(
        (num_call_crops * patches_per_crop,), scratch_row, dtype=torch.int64
    )
    newline = torch.full(
        (num_call_crops * newlines_per_crop,), scratch_row, dtype=torch.int64
    )
    crop_offset = 0
    num_newlines = 0
    for layout, rows in zip(layouts, cache_rows):
        if len(rows) != layout.num_tokens:
            raise ValueError(
                f"The image has {layout.num_tokens} tokens but {len(rows)} cache "
                "rows. Allocate one cache row for each image token."
            )
        base = crop_offset * patches_per_crop
        for source, row in zip(layout.sources, rows):
            if source >= 0:
                write[base + source] = row
            else:
                if num_newlines >= newline.numel():
                    raise ValueError(
                        "The newline slots are full. Increase newlines_per_crop."
                    )
                newline[num_newlines] = row
                num_newlines += 1
        crop_offset += layout.num_crops
    return write, newline


def split_pixel_values(
    pixel_values: torch.Tensor | list[torch.Tensor], num_images: int
) -> list[torch.Tensor]:
    """Return one ``[num_crops, 3, H, W]`` tensor for each image.

    vLLM gives a 5D tensor ``[B, n, 3, H, W]`` when all images have the same
    crop count, and a list of 4D tensors otherwise.

    Example:
        >>> parts = split_pixel_values(torch.zeros(2, 5, 3, 4, 4), 2)
        >>> [tuple(p.shape) for p in parts]
        [(5, 3, 4, 4), (5, 3, 4, 4)]
    """
    if isinstance(pixel_values, torch.Tensor):
        if pixel_values.dim() == 5:
            parts = list(pixel_values.unbind(0))
        elif pixel_values.dim() == 4 and num_images == 1:
            parts = [pixel_values]
        else:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)}. Give a 5D "
                "tensor [B, n, 3, H, W] or a list of 4D tensors."
            )
    else:
        parts = []
        for item in pixel_values:
            if isinstance(item, (list, tuple)):
                parts.extend(item)
            else:
                parts.append(item)
        parts = [p if p.dim() == 4 else p.reshape(-1, *p.shape[-3:]) for p in parts]
    if len(parts) != num_images:
        raise ValueError(
            f"pixel_values holds {len(parts)} images but image_sizes holds "
            f"{num_images}. Give one image size for each image."
        )
    return parts
