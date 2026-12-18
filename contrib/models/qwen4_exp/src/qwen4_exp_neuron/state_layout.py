# SPDX-License-Identifier: Apache-2.0
"""Copies of private helpers of ``vllm_neuron.functional.recurrent_state`` (vllm-neuron 0.32.0.1.3.0).

The state read / write kernels of this model (v2.py) need the layout of each state page in its cache carrier and the
launch grid of the row kernels. vllm-neuron computes them in private helpers (``_validate_layout``,
``_state_layout_in_base``, ``_contiguous_payload``, ``_row_kernel_grid``). These are copies, so that the package
does not import private names. Keep them equal to the vllm-neuron helpers: the model's kernels must use the same
layout as the state reads and writes of vllm-neuron.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def validate_layout(bases: Sequence[Tensor], layout) -> int:
    """The page count of a ``MambaStateViewLayout`` over ``bases``; raises ValueError for an invalid layout."""
    if not bases or not layout:
        raise ValueError(
            "The recurrent state cache or its layout is empty. "
            "Provide a cache base and a state layout."
        )
    num_pages = int(layout[0][2][0])
    if num_pages <= 0:
        raise ValueError(
            "The recurrent state cache has no null page. "
            "Allocate at least one cache page."
        )
    for base_index, dtype, shape, stride, offset in layout:
        if base_index < 0 or base_index >= len(bases):
            raise ValueError(
                f"The base index {base_index} is outside the cache base list. "
                "Use an index for an existing cache base."
            )
        if not shape or int(shape[0]) != num_pages:
            raise ValueError(
                "The recurrent states have different page counts. "
                "Use the same page count for each state."
            )
        state_layout_in_base(bases[base_index], dtype, shape, stride, offset)
    return num_pages


def state_layout_in_base(
    base: Tensor,
    dtype: torch.dtype,
    shape: Sequence[int],
    stride: Sequence[int],
    storage_offset: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Express one typed state page in elements of its carrier base."""
    payload = _contiguous_payload(shape, stride)
    state_itemsize = dtype.itemsize
    base_itemsize = base.element_size()
    if state_itemsize < base_itemsize or state_itemsize % base_itemsize:
        raise ValueError(
            f"The state data type {dtype} cannot use the carrier type "
            f"{base.dtype}. Use a compatible carrier data type."
        )
    scale = state_itemsize // base_itemsize
    base_shape = (int(shape[0]), payload * scale)
    base_stride = (int(stride[0]) * scale, 1)
    base_offset = int(storage_offset) * scale
    end = base_offset + (base_shape[0] - 1) * base_stride[0] + base_shape[1]
    if end > base.numel():
        raise ValueError(
            "The recurrent state layout exceeds its carrier base. "
            "Use a larger carrier base or a smaller layout."
        )
    return base_shape, base_stride, base_offset


def _contiguous_payload(shape: Sequence[int], stride: Sequence[int]) -> int:
    if len(shape) != len(stride) or len(shape) < 2:
        raise ValueError(
            "The recurrent state has an invalid shape or stride. "
            "Provide a page dimension and a payload dimension."
        )
    expected = 1
    for size, step in zip(reversed(shape[1:]), reversed(stride[1:]), strict=True):
        if int(step) != expected:
            raise ValueError(
                "The state page payload is not contiguous. "
                "Use a contiguous page payload."
            )
        expected *= int(size)
    return expected


def row_kernel_grid(tile_count: int | None = None) -> int | tuple[int, int]:
    """Return the row kernel grid for this process."""
    from vllm_neuron import envs
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    if envs.VLLM_NEURON_CPU_MODE:
        return 1
    lnc = get_logical_nc_config()
    if tile_count is None:
        return lnc
    return lnc, tile_count
