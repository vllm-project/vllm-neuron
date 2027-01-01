# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint read and FP8 block dequantization for MiMo-V2-Flash.

The checkpoint stores most linear weights in FP8 e4m3 with one fp32 scale for
each 128 x 128 block (``<name>.weight_scale_inv``). The q/k/v_proj scales use
a grid for each KV-head chunk (see ``scale_row_index``). The model computes in
bf16. The reader dequantizes each weight at load time as
``fp8.float() * scale`` and rounds the result to bf16 one time. It reads only
the rows and the columns that one tensor-parallel rank holds.

The reader needs a local directory. ``local_checkpoint_dir`` gives one for a
Hugging Face Hub id, the form of ``vllm serve XiaomiMiMo/MiMo-V2-Flash``.
"""

import json
import os

import torch
from safetensors import safe_open

SCALE_SUFFIX = "_scale_inv"

# The checkpoint files that the reader opens: model.safetensors.index.json and
# the safetensors shards. The tokenizer and config files are also JSON.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors"]


def local_checkpoint_dir(
    model: str, revision: str | None = None, cache_dir: str | None = None
) -> str:
    """Return a local directory that holds the checkpoint ``model``.

    vLLM passes the ``model`` argument of the engine to ``load_weights``: a
    local directory, or a Hugging Face Hub id. A local directory is returned
    unchanged. For a Hub id, the function returns the snapshot of
    ``revision`` (the ``--revision`` of the engine; the default branch when
    it is None) in the Hugging Face cache, ``cache_dir`` or the default cache.
    It downloads the files of ``CHECKPOINT_PATTERNS`` that are not in the
    cache yet. With a 40-hex revision and a complete cached snapshot, it
    makes no network request.

    Example:
        >>> local_checkpoint_dir("/path/to/MiMo-V2-Flash")
        '/path/to/MiMo-V2-Flash'
    """
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=CHECKPOINT_PATTERNS,
    )


def dequantize_fp8_block(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block: tuple[int, int] = (128, 128),
    row_offset: int = 0,
    col_offset: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a FP8 block-scaled weight, or a slice of it.

    ``weight`` is a slice of the full weight that starts at
    ``(row_offset, col_offset)``. ``scale_inv`` holds the scale blocks that
    cover the slice. The first scale block starts at the block boundary at or
    before the slice start.

    Args:
        weight: FP8 weight slice ``[rows, cols]``.
        scale_inv: fp32 scales ``[row_blocks, col_blocks]`` for the slice.
        block: The block shape ``(block_rows, block_cols)``.
        row_offset: The first row of the slice in the full weight.
        col_offset: The first column of the slice in the full weight.
        dtype: The output dtype.

    Returns:
        The dequantized slice in ``dtype``.

    Example:
        >>> w = torch.randn(256, 256).to(torch.float8_e4m3fn)
        >>> s = torch.ones(2, 2)
        >>> dequantize_fp8_block(w, s).shape
        torch.Size([256, 256])
    """
    br, bc = block
    rows, cols = weight.shape
    r0 = row_offset % br
    c0 = col_offset % bc
    scale = scale_inv.float().repeat_interleave(br, dim=0)
    scale = scale.repeat_interleave(bc, dim=1)
    if scale.shape[0] < r0 + rows or scale.shape[1] < c0 + cols:
        raise ValueError(
            f"Scale shape {tuple(scale_inv.shape)} does not cover the weight "
            f"slice {tuple(weight.shape)} at offset ({row_offset}, {col_offset})."
        )
    scale = scale[r0 : r0 + rows, c0 : c0 + cols]
    return (weight.float() * scale).to(dtype)


def scale_row_index(
    rows: torch.Tensor,
    full_rows: int,
    scale_rows: int,
    block_rows: int = 128,
    chunks: int = 1,
) -> torch.Tensor:
    """Return the scale row of each weight row in ``rows``.

    The checkpoint uses one of two scale grids for the row dimension:

    - A continuous grid: ``ceil(full_rows / block_rows)`` scale rows. Row
      ``r`` uses scale row ``r // block_rows``.
    - A grid for each chunk: the weight has ``chunks`` equal row chunks, and
      each chunk has ``ceil(chunk_rows / block_rows)`` scale rows of its own.
      The checkpoint quantizes each KV-head chunk of ``q_proj``, ``k_proj``
      and ``v_proj`` separately. For example, the ``k_proj`` of a full
      attention layer has 4 heads of 192 rows and 8 scale rows (128 + 64 rows
      for each head).

    Args:
        rows: The weight row numbers.
        full_rows: The row count of the full weight.
        scale_rows: The row count of the full scale tensor.
        block_rows: The row count of one block.
        chunks: The chunk count of the grid for each chunk.

    Returns:
        A long tensor with the scale row of each weight row.

    Example:
        >>> scale_row_index(torch.tensor([0, 127, 128, 191, 192]), 768, 8, 128, 4)
        tensor([0, 0, 1, 1, 2])
    """
    if scale_rows == -(-full_rows // block_rows):
        return rows // block_rows
    if chunks > 1 and full_rows % chunks == 0:
        chunk_rows = full_rows // chunks
        per_chunk = -(-chunk_rows // block_rows)
        if scale_rows == chunks * per_chunk:
            return (rows // chunk_rows) * per_chunk + (rows % chunk_rows) // block_rows
    raise ValueError(
        f"The scale has {scale_rows} rows for a weight of {full_rows} rows. "
        f"This is not a continuous grid of {block_rows}-row blocks, and not a "
        f"grid for each of {chunks} chunks. Make sure that the checkpoint is "
        "a MiMo-V2-Flash FP8 checkpoint."
    )


class CheckpointReader:
    """Read full tensors or row/column slices from a sharded safetensors dir.

    Example:
        >>> reader = CheckpointReader("/path/to/MiMo-V2-Flash")
        >>> w = reader.linear("model.layers.0.mlp.gate_proj", rows=(0, 256))
    """

    def __init__(
        self,
        checkpoint_dir: str,
        block: tuple[int, int] = (128, 128),
        dtype: torch.dtype = torch.bfloat16,
        scale_chunks: int = 1,
    ):
        self.checkpoint_dir = checkpoint_dir
        self.block = block
        self.dtype = dtype
        self.scale_chunks = scale_chunks
        index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            single = os.path.join(checkpoint_dir, "model.safetensors")
            with safe_open(single, framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles = {}

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def keys(self) -> list[str]:
        """Return every tensor name in the checkpoint.

        Example:
            >>> len(reader.keys()) > 0
            True
        """
        return list(self.weight_map)

    def _handle(self, name: str):
        if name not in self.weight_map:
            raise KeyError(
                f"Tensor {name} is not in the checkpoint {self.checkpoint_dir}. "
                "Make sure that the checkpoint is complete."
            )
        fname = self.weight_map[name]
        if fname not in self._handles:
            path = os.path.join(self.checkpoint_dir, fname)
            self._handles[fname] = safe_open(path, framework="pt")
        return self._handles[fname]

    def shape(self, name: str) -> list[int]:
        """Return the stored shape of a tensor.

        Example:
            >>> reader.shape("model.norm.weight")
            [4096]
        """
        return list(self._handle(name).get_slice(name).get_shape())

    def get(
        self,
        name: str,
        rows: tuple[int, int] | None = None,
        cols: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Read a tensor, or a row and column slice of a 2D tensor.

        Example:
            >>> reader.get("lm_head.weight", rows=(0, 2384)).shape
            torch.Size([2384, 4096])
        """
        sl = self._handle(name).get_slice(name)
        if rows is None and cols is None:
            return sl[:]
        r = slice(*rows) if rows is not None else slice(None)
        c = slice(*cols) if cols is not None else slice(None)
        return sl[r, c]

    def linear(
        self,
        prefix: str,
        rows: tuple[int, int] | None = None,
        cols: tuple[int, int] | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Read ``<prefix>.weight`` and dequantize it if it has a FP8 scale.

        A weight without ``weight_scale_inv`` is converted to ``dtype`` only.
        The default ``dtype`` is the reader dtype.

        Example:
            >>> reader.linear("model.layers.1.self_attn.q_proj", (0, 192)).dtype
            torch.bfloat16
        """
        wname = f"{prefix}.weight"
        sname = wname + SCALE_SUFFIX
        dtype = dtype or self.dtype
        if sname not in self.weight_map:
            return self.get(wname, rows, cols).to(dtype)
        full_rows, full_cols = self.shape(wname)
        rows = rows or (0, full_rows)
        cols = cols or (0, full_cols)
        br, bc = self.block
        index = scale_row_index(
            torch.arange(*rows),
            full_rows,
            self.shape(sname)[0],
            br,
            self.scale_chunks,
        )
        sr = (int(index.min()), int(index.max()) + 1)
        sc = (cols[0] // bc, -(-cols[1] // bc))
        weight = self.get(wname, rows, cols)
        scale = self.get(sname, sr, sc)[index - sr[0]]
        # Give each weight row its own scale row. Then only the column blocks
        # remain, so a block of one row applies the scales.
        return dequantize_fp8_block(weight, scale, (1, bc), 0, cols[0], dtype=dtype)
