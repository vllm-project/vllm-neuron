# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Block FP8 weight loader: dequantizes each block FP8 weight to BF16 when it loads.

vLLM Neuron 0.32.0.1.3.0 has no loader for a block FP8 checkpoint, so this
file adds one on top of ``vllm_neuron.utils.weight_loader``. A block FP8
checkpoint stores a weight ``W`` of shape ``[N, K]`` in FP8 (E4M3) and a
float32 ``weight_scale_inv`` tensor ``S`` of shape
``[ceil(N / bn), ceil(K / bk)]``. The real value is
``W[i, j] * S[i // bn, j // bk]``. The loader computes this product in
float32 and casts it to the parameter dtype one time, at load. The forward
pass never dequantizes.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def _slice_shape(obj) -> tuple[int, ...]:
    if hasattr(obj, "get_shape"):
        return tuple(obj.get_shape())
    return tuple(obj.shape)


class BlockFP8DequantView:
    """A lazy 2-D view that dequantizes a block FP8 weight when you index it.

    The view reads only the weight rows and columns that the index selects,
    and the scale blocks that cover them. Thus a sharding loader reads one
    shard and not the full tensor.

    The view supports an index of step-1 slices, integers, and ``Ellipsis``.
    It raises ``ValueError`` for another index type.

    Args:
        weight: The FP8 weight slice (``PySafeSlice``, tensor, or view).
        scale_inv: The ``weight_scale_inv`` slice for the same weight.
        block_size: The ``(bn, bk)`` block shape of the scale grid.
        dtype: The dtype of the dequantized result.

    Example::
        view = BlockFP8DequantView(w_slice, s_slice, (128, 128))
        shard = view[0:512, :]  # bf16 [512, K]
    """

    def __init__(
        self,
        weight,
        scale_inv,
        block_size: tuple[int, int] = (128, 128),
        dtype: torch.dtype = torch.bfloat16,
    ):
        self._weight = weight
        self._scale_inv = scale_inv
        self._block = (int(block_size[0]), int(block_size[1]))
        self._dtype = dtype
        shape = self.get_shape()
        if len(shape) != 2:
            raise ValueError(
                f"BlockFP8DequantView supports 2-D weights only, got shape {shape}. "
                "Write a custom loader for this weight."
            )
        scale_shape = tuple(_slice_shape(scale_inv))
        expected = tuple((dim + blk - 1) // blk for dim, blk in zip(shape, self._block))
        if scale_shape != expected:
            raise ValueError(
                f"The block scale shape {scale_shape} does not agree with the weight "
                f"shape {shape} and block size {self._block}. Expected {expected}. "
                "Check weight_block_size in the quantization config."
            )

    def get_shape(self) -> tuple[int, ...]:
        """Return the shape of the full weight."""
        return tuple(_slice_shape(self._weight))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.get_shape()

    def _normalize_key(self, key) -> tuple[slice, slice, list[int]]:
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key):
            idx = next(i for i, k in enumerate(key) if k is Ellipsis)
            fill = (slice(None),) * (2 - (len(key) - 1))
            key = key[:idx] + fill + key[idx + 1 :]
        key = key + (slice(None),) * (2 - len(key))
        if len(key) != 2:
            raise ValueError(f"BlockFP8DequantView got too many indices: {key}.")
        out = []
        int_dims = []
        for dim, (k, n) in enumerate(zip(key, self.get_shape())):
            if isinstance(k, int):
                k = k + n if k < 0 else k
                out.append(slice(k, k + 1))
                int_dims.append(dim)
            elif isinstance(k, slice):
                start, stop, step = k.indices(n)
                if step != 1:
                    raise ValueError(
                        f"BlockFP8DequantView supports step 1 only, got {k}. "
                        "Index the dequantized tensor for other steps."
                    )
                out.append(slice(start, max(start, stop)))
            else:
                raise ValueError(
                    f"BlockFP8DequantView does not support index {k!r}. "
                    "Use slices or integers."
                )
        return out[0], out[1], int_dims

    def __getitem__(self, key) -> torch.Tensor:
        rows, cols, int_dims = self._normalize_key(key)
        bn, bk = self._block
        w = self._weight[rows, cols].to(torch.float32)
        s_rows = slice(rows.start // bn, (rows.stop + bn - 1) // bn)
        s_cols = slice(cols.start // bk, (cols.stop + bk - 1) // bk)
        s = self._scale_inv[s_rows, s_cols].to(torch.float32)
        s = s.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
        r0 = rows.start - s_rows.start * bn
        c0 = cols.start - s_cols.start * bk
        s = s[r0 : r0 + w.shape[0], c0 : c0 + w.shape[1]]
        result = (w * s).to(self._dtype)
        # Remove the dimensions that an integer index selected.
        for dim in reversed(int_dims):
            result = result.squeeze(dim)
        return result


def block_fp8_dequant_loader(
    inner_loader: SafetensorsWeightLoader | None = None,
    block_size: tuple[int, int] = (128, 128),
    dtype: torch.dtype = torch.bfloat16,
) -> SafetensorsWeightLoader:
    """Wrap a loader so that it reads block FP8 weights as dequantized tensors.

    The mapping for the parameter must list the checkpoint keys in pairs:
    ``[w0, w0_scale_inv, w1, w1_scale_inv, ...]``. The wrapper makes one
    ``BlockFP8DequantView`` for each pair. Then it gives the views to the inner
    loader, which slices them as usual.

    Args:
        inner_loader: The loader that shards or fuses the dequantized weights.
            If None, the wrapper returns the first full weight.
        block_size: The ``(bn, bk)`` block shape of the scale grid.
        dtype: The dtype of the dequantized weights.

    Returns:
        A SafetensorsWeightLoader that dequantizes and then applies the inner loader.

    Example::
        loader = block_fp8_dequant_loader(
            sharding_weight_loader(shard_dim=0, shard_size=512, num_shards=8),
        )
        set_weight_loader(param, loader)
        # mappings[name] = ["x.weight", "x.weight_scale_inv"]
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) % 2:
            raise ValueError(
                f"block_fp8_dequant_loader got {len(slices)} slices, which is an odd "
                "number. List each weight key with its weight_scale_inv key."
            )
        views = [
            BlockFP8DequantView(slices[i], slices[i + 1], block_size, dtype)
            for i in range(0, len(slices), 2)
        ]
        if inner_loader is None or inner_loader.transform is None:
            if len(views) != 1:
                raise ValueError(
                    f"block_fp8_dequant_loader without an inner loader takes one "
                    f"weight, got {len(views)}. Give an inner loader that fuses them."
                )
            return views[0][:]
        return inner_loader.transform(views, rank)

    return SafetensorsWeightLoader(transform=transform)
