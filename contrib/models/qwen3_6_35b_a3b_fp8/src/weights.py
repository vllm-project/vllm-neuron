# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the FP8 block-scale checkpoint.

The checkpoint stores most linear weights as FP8 e4m3 with one fp32 scale
for each [128, 128] block (``weight_scale_inv``). The loaders read only the
rows and columns of the rank shard and the matching scale blocks. Then they
dequantize the shard to bf16 at load time. The rest of the model runs in
bf16, as the HF reference does after its own dequantization.

The same loaders read a BF16 checkpoint of the architecture: a weight with
no scale tensor is read as it is.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

BLOCK = 128
SCALE_SUFFIX = ".weight_scale_inv"


def has_block_fp8_weights(tensor_names, prefix: str) -> bool:
    """Return True when a tensor under ``prefix`` has a block scale.

    Example:
        >>> has_block_fp8_weights({"m.q.weight", "m.q.weight_scale_inv"}, "m.")
        True
    """
    return any(
        name.startswith(prefix) and name.endswith(SCALE_SUFFIX) for name in tensor_names
    )


def _blocks(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK


def dequant_block_fp8(
    weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize an FP8 tensor [R, C] with a block scale [R/128, C/128].

    The shard must start on a block edge. A last partial block is valid.

    Example:
        >>> w = torch.ones(128, 128).to(torch.float8_e4m3fn)
        >>> dequant_block_fp8(w, torch.full((1, 1), 0.5), torch.bfloat16)[0, 0]
        tensor(0.5000, dtype=torch.bfloat16)
    """
    rows, cols = weight.shape
    s = scale.float().repeat_interleave(BLOCK, 0)[:rows]
    s = s.repeat_interleave(BLOCK, 1)[:, :cols]
    return (weight.float() * s).to(dtype)


def read_fp8_shard(
    weight_slice,
    scale_slice,
    rows: tuple[int, int],
    cols: tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Read rows [r0, r1) and cols [c0, c1) of an FP8 weight as ``dtype``.

    The read starts on the block edge before the shard. Then the function
    removes the extra rows and columns after the dequantization.
    """
    shape = list(weight_slice.get_shape())
    expected = [_blocks(shape[0]), _blocks(shape[1])]
    if list(scale_slice.get_shape()) != expected:
        raise ValueError(
            f"The scale has shape {list(scale_slice.get_shape())} for a weight "
            f"of shape {shape}. Expected {expected}: one scale for each "
            f"{BLOCK} x {BLOCK} block."
        )
    (r0, r1), (c0, c1) = rows, cols
    rb0, cb0 = r0 // BLOCK, c0 // BLOCK
    rb1, cb1 = _blocks(r1), _blocks(c1)
    row_end = min(rb1 * BLOCK, shape[0])
    col_end = min(cb1 * BLOCK, shape[1])
    w = weight_slice[rb0 * BLOCK : row_end, cb0 * BLOCK : col_end]
    s = scale_slice[rb0:rb1, cb0:cb1]
    out = dequant_block_fp8(w, s, dtype)
    ro, co = r0 - rb0 * BLOCK, c0 - cb0 * BLOCK
    return out[ro : ro + (r1 - r0), co : co + (c1 - c0)]


def read_maybe_fp8(slices: list, rows, cols, dtype) -> torch.Tensor:
    """Read a weight shard. Dequantize it if a scale slice is present."""
    if len(slices) == 2:
        return read_fp8_shard(slices[0], slices[1], rows, cols, dtype)
    (r0, r1), (c0, c1) = rows, cols
    return slices[0][r0:r1, c0:c1].to(dtype)


def _full(slc, dim: int) -> int:
    return slc.get_shape()[dim]


def row_ranges_loader(
    ranges_fn, dtype: torch.dtype, transpose: bool = True
) -> SafetensorsWeightLoader:
    """Make a loader that concatenates row ranges of one weight.

    Args:
        ranges_fn: Function (rank) -> list of (row_start, row_end).
        dtype: The parameter dtype.
        transpose: Store the result as [in, out] when True.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        cols = (0, _full(slices[0], 1))
        parts = [read_maybe_fp8(slices, r, cols, dtype) for r in ranges_fn(rank)]
        out = torch.cat(parts, dim=0)
        return out.t().contiguous() if transpose else out

    return SafetensorsWeightLoader(transform=transform)


def col_range_loader(
    range_fn, dtype: torch.dtype, transpose: bool = True
) -> SafetensorsWeightLoader:
    """Make a loader that reads one column range (a row-parallel weight)."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        rows = (0, _full(slices[0], 0))
        out = read_maybe_fp8(slices, rows, range_fn(rank), dtype)
        return out.t().contiguous() if transpose else out

    return SafetensorsWeightLoader(transform=transform)


def fused_rows_loader(
    parts_fn, num_mats: int, dtype: torch.dtype, transpose: bool = True
) -> SafetensorsWeightLoader:
    """Make a loader that concatenates row ranges of more than one weight.

    The slices hold ``num_mats`` tensors for each checkpoint weight, in the
    order of the mapping. ``parts_fn(rank)`` returns a list of
    ``(weight_index, (row_start, row_end))``. The loader reads each part and
    concatenates the parts on dim 0, in the order of the list.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        parts = []
        for index, rows in parts_fn(rank):
            group = slices[index * num_mats : (index + 1) * num_mats]
            cols = (0, _full(group[0], 1))
            parts.append(read_maybe_fp8(group, rows, cols, dtype))
        out = torch.cat(parts, dim=0)
        return out.t().contiguous() if transpose else out

    return SafetensorsWeightLoader(transform=transform)


def padded_rows(rows: int, multiple: int = BLOCK) -> int:
    """Return ``rows`` rounded up to a multiple of ``multiple``.

    Example:
        >>> padded_rows(772)
        896
    """
    return (rows + multiple - 1) // multiple * multiple


def grouped_rows_loader(
    parts_fn,
    group_sizes: list[int],
    dtype: torch.dtype,
    pad_to: int = BLOCK,
    transpose: bool = True,
) -> SafetensorsWeightLoader:
    """Make a loader that fuses row ranges of FP8 and plain weights.

    ``group_sizes[i]`` is the slice count of checkpoint weight ``i`` in the
    mapping: 2 for an FP8 weight and its scale, 1 for a plain weight.
    ``parts_fn(rank)`` returns a list of ``(weight_index, (row_start,
    row_end))``. The loader reads each part with the same dequantization as
    ``read_maybe_fp8``. Then it concatenates the parts on dim 0 and adds
    zero rows up to a multiple of ``pad_to``.

    Example:
        >>> loader = grouped_rows_loader(parts, [2, 2, 1, 1], torch.bfloat16)
    """
    starts = [sum(group_sizes[:i]) for i in range(len(group_sizes))]

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != sum(group_sizes):
            raise ValueError(
                f"The grouped loader got {len(slices)} slices. Expected "
                f"{sum(group_sizes)}. Fix the mapping."
            )
        parts = []
        for index, rows in parts_fn(rank):
            group = slices[starts[index] : starts[index] + group_sizes[index]]
            cols = (0, _full(group[0], 1))
            parts.append(read_maybe_fp8(group, rows, cols, dtype))
        out = torch.cat(parts, dim=0)
        pad = padded_rows(out.shape[0], pad_to) - out.shape[0]
        if pad:
            out = torch.cat((out, out.new_zeros(pad, out.shape[1])), dim=0)
        return out.t().contiguous() if transpose else out

    return SafetensorsWeightLoader(transform=transform)


def vector_ranges_loader(ranges_fn, dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Make a loader that concatenates ranges of a 1D or 2D tensor on dim 0."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        parts = [slices[0][a:b] for a, b in ranges_fn(rank)]
        return torch.cat(parts, dim=0).to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def experts_loader(
    expert_ids_fn, num_mats: int, dtype: torch.dtype, transpose: bool = True
) -> SafetensorsWeightLoader:
    """Make a loader that stacks the local experts of one projection.

    The slices hold ``num_mats`` tensors for each local expert. Each tensor
    is a weight and its scale, so ``num_mats`` is 2 for an FP8 checkpoint.
    The result is [E_local, in, out] when ``transpose`` is True.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        ids = expert_ids_fn(rank)
        if len(slices) != len(ids) * num_mats:
            raise ValueError(
                f"The expert loader got {len(slices)} slices for {len(ids)} "
                f"experts. Expected {len(ids) * num_mats}. Fix the mapping."
            )
        mats = []
        for i in range(len(ids)):
            group = slices[i * num_mats : (i + 1) * num_mats]
            shape = group[0].get_shape()
            w = read_maybe_fp8(group, (0, shape[0]), (0, shape[1]), dtype)
            mats.append(w.t() if transpose else w)
        return torch.stack(mats, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def experts_gate_up_loader(
    expert_ids_fn, num_mats: int, dtype: torch.dtype
) -> SafetensorsWeightLoader:
    """Make a loader for the fused expert gate and up weight.

    The slices hold the gate weight and then the up weight of each local
    expert, with ``num_mats`` tensors for each weight. The result is
    [E_local, in, 2, out], the layout of the NKI MoE kernels. Index 0 of
    dim 2 is the gate and index 1 is the up projection.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        ids = expert_ids_fn(rank)
        if len(slices) != len(ids) * 2 * num_mats:
            raise ValueError(
                f"The gate-up loader got {len(slices)} slices for {len(ids)} "
                f"experts. Expected {len(ids) * 2 * num_mats}. Fix the mapping."
            )
        mats = []
        for i in range(len(ids)):
            pair = []
            for j in range(2):
                start = (2 * i + j) * num_mats
                group = slices[start : start + num_mats]
                shape = group[0].get_shape()
                w = read_maybe_fp8(group, (0, shape[0]), (0, shape[1]), dtype)
                pair.append(w.t())
            mats.append(torch.stack(pair, dim=1))
        return torch.stack(mats, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fp8_keys(name: str, quantized: bool) -> list[str]:
    """Return the checkpoint keys for one linear weight.

    Example:
        >>> fp8_keys("m.q_proj", True)
        ['m.q_proj.weight', 'm.q_proj.weight_scale_inv']
    """
    if quantized:
        return [f"{name}.weight", f"{name}{SCALE_SUFFIX}"]
    return [f"{name}.weight"]
