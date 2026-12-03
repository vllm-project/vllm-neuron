# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
DeepSeek-V4 checkpoint dequantization
=====================================

<-- MODEL-SPECIFIC: The DeepSeek-V4 checkpoint stores weights in three formats:

- FP8 e4m3 with one scale for each [128, 128] block (attention projections,
  shared experts). ``w[o, k] = fp8[o, k] * scale[o // 128, k // 128]``.
- FP4 e2m1 packed two values to one int8 byte, with one scale for each
  [1, 32] block (routed experts). The low nibble holds element ``2k`` and the
  high nibble holds element ``2k + 1``.
- BF16 or FP32 with no scale (embedding, head, norms, compressor, indexer
  projections, hyper-connections, router).

A scale is ``float8_e8m0fnu``, a raw ``uint8`` exponent (``2 ** (x - 127)``),
or FP32. The loaders in this module dequantize once at load time into the
parameter dtype. The forward pass never dequantizes.

A loader reads only the blocks that cover the requested slice. Thus a rank
that needs an unaligned row range of an FP8 weight reads the covering blocks,
dequantizes them, and then cuts the exact range.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

FP8_BLOCK = 128
FP4_BLOCK = 32
FP4_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_FP8_DTYPES = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2")
    if hasattr(torch, name)
)
_FP4_PACKED_DTYPES = tuple(
    [torch.int8, torch.uint8]
    + ([torch.float4_e2m1fn_x2] if hasattr(torch, "float4_e2m1fn_x2") else [])
)


def scale_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Convert a checkpoint scale tensor to float32.

    Args:
        scale: A ``float8_e8m0fnu``, ``uint8``, ``int8`` or floating-point scale.

    Returns:
        The float32 scale values.

    Example:
        >>> scale_to_float(torch.tensor([127, 128], dtype=torch.uint8))
        tensor([1., 2.])
    """
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None and scale.dtype == e8m0:
        return scale.to(torch.float32)
    if scale.dtype in (torch.uint8, torch.int8):
        exponent = scale.contiguous().view(torch.uint8).to(torch.float32)
        return torch.exp2(exponent - 127.0)
    return scale.to(torch.float32)


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack FP4 e2m1 values (two values in each byte) to float32.

    Args:
        packed: A tensor with shape ``[..., K // 2]`` of one-byte elements.

    Returns:
        A float32 tensor with shape ``[..., K]``.

    Example:
        >>> unpack_fp4(torch.tensor([[0x21]], dtype=torch.uint8))
        tensor([[0.5000, 1.0000]])
    """
    table = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)
    raw = packed.contiguous().view(torch.uint8)
    low = (raw & 0x0F).long()
    high = (raw >> 4).long()
    values = torch.stack([table[low], table[high]], dim=-1)
    return values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _bounds(span: tuple[int, int] | None, size: int) -> tuple[int, int]:
    if span is None:
        return 0, size
    start, stop = span
    if not (0 <= start <= stop <= size):
        raise ValueError(
            f"Slice [{start}, {stop}) is outside the dimension of size {size}. "
            "Check the shard arithmetic of the parameter."
        )
    return start, stop


def read_dequantized(
    weight_slice,
    scale_slice=None,
    rows: tuple[int, int] | None = None,
    cols: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Read a 2-D checkpoint weight range and dequantize it to float32.

    The function selects the format from the stored dtype. ``rows`` and
    ``cols`` are in the units of the dequantized weight.

    Args:
        weight_slice: A safetensors slice (or a tensor) of the stored weight.
        scale_slice: The slice of the companion scale. ``None`` for an
            unquantized weight.
        rows: The ``[start, stop)`` output-row range. ``None`` reads all rows.
        cols: The ``[start, stop)`` input-column range. ``None`` reads all
            columns.

    Returns:
        A float32 tensor with shape ``[rows, cols]``.

    Example:
        >>> w = read_dequantized(slices[0], slices[1], rows=(0, 512))
    """
    shape = list(_shape(weight_slice))
    if len(shape) != 2:
        raise ValueError(
            f"Weight has shape {shape}. The dequantizer supports 2-D weights only."
        )
    dtype = _dtype(weight_slice)

    if scale_slice is None:
        if dtype in _FP8_DTYPES or dtype in _FP4_PACKED_DTYPES:
            raise ValueError(
                f"Weight dtype {dtype} needs a scale, but the mapping gives no "
                "scale key. Add the scale key to the parameter mapping."
            )
        r0, r1 = _bounds(rows, shape[0])
        c0, c1 = _bounds(cols, shape[1])
        return weight_slice[r0:r1, c0:c1].to(torch.float32)

    scale_shape = list(_shape(scale_slice))
    if dtype in _FP8_DTYPES:
        r0, r1 = _bounds(rows, shape[0])
        c0, c1 = _bounds(cols, shape[1])
        block_r = -(-shape[0] // scale_shape[0])
        block_c = -(-shape[1] // scale_shape[1])
        br0, br1 = r0 // block_r, -(-r1 // block_r)
        bc0, bc1 = c0 // block_c, -(-c1 // block_c)
        wr0, wr1 = br0 * block_r, min(br1 * block_r, shape[0])
        wc0, wc1 = bc0 * block_c, min(bc1 * block_c, shape[1])
        w = weight_slice[wr0:wr1, wc0:wc1].to(torch.float32)
        s = scale_to_float(scale_slice[br0:br1, bc0:bc1])
        s = s.repeat_interleave(block_r, dim=0)[: wr1 - wr0]
        s = s.repeat_interleave(block_c, dim=1)[:, : wc1 - wc0]
        return (w * s)[r0 - wr0 : r1 - wr0, c0 - wc0 : c1 - wc0]

    if dtype in _FP4_PACKED_DTYPES:
        full_cols = shape[1] * 2
        r0, r1 = _bounds(rows, shape[0])
        c0, c1 = _bounds(cols, full_cols)
        if c0 % 2 or c1 % 2:
            raise ValueError(
                f"FP4 column range [{c0}, {c1}) is not even. Use an even "
                "column range for a packed FP4 weight."
            )
        block_c = full_cols // scale_shape[1]
        block_r = shape[0] // scale_shape[0]
        w = unpack_fp4(weight_slice[r0:r1, c0 // 2 : c1 // 2])
        bc0, bc1 = c0 // block_c, -(-c1 // block_c)
        br0, br1 = r0 // block_r, -(-r1 // block_r)
        s = scale_to_float(scale_slice[br0:br1, bc0:bc1])
        s = s.repeat_interleave(block_r, dim=0)[r0 - br0 * block_r :][: r1 - r0]
        s = s.repeat_interleave(block_c, dim=1)[:, c0 - bc0 * block_c :][:, : c1 - c0]
        return w * s

    raise ValueError(
        f"Weight dtype {dtype} has a scale, but it is not FP8 or packed FP4. "
        "Check the quantization format of the checkpoint."
    )


def _shape(t) -> list[int]:
    return list(t.shape) if isinstance(t, torch.Tensor) else list(t.get_shape())


def _dtype(t) -> torch.dtype:
    if isinstance(t, torch.Tensor):
        return t.dtype
    # Read one element to get the torch dtype of a safetensors slice.
    return t[tuple(slice(0, 1) for _ in t.get_shape())].dtype


def dequant_loader(
    dtype: torch.dtype,
    rows_fn=None,
    cols_fn=None,
) -> SafetensorsWeightLoader:
    """Create a loader for a (possibly quantized) 2-D weight.

    The checkpoint keys of the parameter are ``[weight]`` or
    ``[weight, scale]``. ``rows_fn`` and ``cols_fn`` take the rank and give the
    ``[start, stop)`` range of the parameter.

    Args:
        dtype: The parameter dtype.
        rows_fn: The function ``rank -> (start, stop)`` for the rows, or ``None``.
        cols_fn: The function ``rank -> (start, stop)`` for the columns, or ``None``.

    Returns:
        A ``SafetensorsWeightLoader``.

    Example:
        >>> set_weight_loader(p, dequant_loader(torch.bfloat16))
    """

    def transform(slices, rank):
        scale = slices[1] if len(slices) > 1 else None
        rows = rows_fn(rank) if rows_fn is not None else None
        cols = cols_fn(rank) if cols_fn is not None else None
        return read_dequantized(slices[0], scale, rows=rows, cols=cols).to(dtype)

    return SafetensorsWeightLoader(transform)


def stacked_dequant_loader(
    dtype: torch.dtype,
    rows_fn=None,
    cols_fn=None,
    with_scale: bool = True,
) -> SafetensorsWeightLoader:
    """Create a loader that stacks several weights on a new dim 0.

    With ``with_scale`` the checkpoint keys are ``[w_0, s_0, w_1, s_1, ...]``.
    Without it the keys are ``[w_0, w_1, ...]`` (an unquantized checkpoint).
    The loader uses this form for the local routed experts of one rank.

    Args:
        dtype: The parameter dtype.
        rows_fn: The function ``rank -> (start, stop)`` for the rows, or ``None``.
        cols_fn: The function ``rank -> (start, stop)`` for the columns, or ``None``.
        with_scale: True when each weight key has a companion scale key.

    Returns:
        A ``SafetensorsWeightLoader`` that gives ``[num_pairs, rows, cols]``.

    Example:
        >>> set_weight_loader(p, stacked_dequant_loader(torch.bfloat16))
    """

    def transform(slices, rank):
        if with_scale and len(slices) % 2:
            raise ValueError(
                f"Stacked loader got {len(slices)} checkpoint keys. Supply "
                "weight and scale keys in pairs."
            )
        rows = rows_fn(rank) if rows_fn is not None else None
        cols = cols_fn(rank) if cols_fn is not None else None
        step = 2 if with_scale else 1
        out = [
            read_dequantized(
                slices[i], slices[i + 1] if with_scale else None, rows=rows, cols=cols
            ).to(dtype)
            for i in range(0, len(slices), step)
        ]
        return torch.stack(out, dim=0)

    return SafetensorsWeightLoader(transform)


def plain_loader(dtype: torch.dtype, index_fn=None) -> SafetensorsWeightLoader:
    """Create a loader for an unquantized tensor with an optional selection.

    Args:
        dtype: The parameter dtype.
        index_fn: The function ``rank -> index`` that selects a part of the
            checkpoint tensor, or ``None`` for the full tensor.

    Returns:
        A ``SafetensorsWeightLoader``.

    Example:
        >>> set_weight_loader(p, plain_loader(torch.float32))
    """

    def transform(slices, rank):
        if index_fn is None:
            t = slices[0][:]
        else:
            t = slices[0][index_fn(rank)]
        return t.to(dtype)

    return SafetensorsWeightLoader(transform)
