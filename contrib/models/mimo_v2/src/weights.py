# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint read and dequantization for MiMo-V2.

The checkpoint stores three weight formats:

- FP8 e4m3 with one fp32 scale for each 128 x 128 block
  (``<name>.weight_scale_inv``): the fused ``qkv_proj`` and the dense MLP, and
  the experts of checkpoints whose ``quantization_config.store_dtype`` is
  ``fp8``. The fused ``qkv_proj`` has a scale grid for each KV-head chunk
  (see ``scale_row_index`` and ``fused_qkv_rows``).
- MXFP4 (``<name>.weight_scale``): the experts of checkpoints whose
  ``store_dtype`` is ``mxfp4``. Each uint8 of the weight holds two FP4 (e2m1)
  values, the even column in the low nibble. Each group of 32 values along
  a row has one uint8 E8M0 scale, the power of two ``2 ** (scale - 127)``.
- bf16: ``o_proj``, the embedding, the LM head, the norms, the sinks and the
  router weight. The router correction bias is fp32.

The model computes in bf16. The reader dequantizes each weight at load time
and rounds the result to bf16 one time. It reads only the rows and the columns
that one tensor-parallel rank holds.

The reader needs a local directory. ``local_checkpoint_dir`` gives one for a
Hugging Face Hub id, the form of ``vllm serve XiaomiMiMo/MiMo-V2.6-Flash-RL``.
"""

import json
import os

import torch
from safetensors import safe_open

FP8_SCALE_SUFFIX = "_scale_inv"
MXFP4_SCALE_SUFFIX = "_scale"
MXFP4_GROUP = 32

# The checkpoint tensors that the text decoder reads. The checkpoint also
# holds the vision tower, the audio encoder and the multi-token-prediction
# modules, which the model does not load.
TEXT_DECODER_PREFIXES = (
    "model.embed_tokens.",
    "model.layers.",
    "model.norm.",
    "lm_head.",
)

# The E2M1 value of each 4-bit code (sign in bit 3).
FP4_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def is_text_decoder_key(name: str) -> bool:
    """Return True if the text decoder reads the checkpoint tensor ``name``.

    Example:
        >>> is_text_decoder_key("model.mtp.layers.0.enorm.weight")
        False
    """
    return name.startswith(TEXT_DECODER_PREFIXES)


def local_checkpoint_dir(
    model: str, revision: str | None = None, cache_dir: str | None = None
) -> str:
    """Return a local directory that holds the checkpoint ``model``.

    vLLM passes the ``model`` argument of the engine to ``load_weights``: a
    local directory, or a Hugging Face Hub id. A local directory is returned
    unchanged. For a Hub id, the function returns the snapshot of
    ``revision`` (the ``--revision`` of the engine; the default branch when
    it is None) in the Hugging Face cache, ``cache_dir`` or the default cache.
    It downloads the JSON files and the safetensors shards that hold text
    decoder tensors, if they are not in the cache yet. With a 40-hex revision
    and a complete cached snapshot, it makes no network request.

    Example:
        >>> local_checkpoint_dir("/path/to/MiMo-V2.6-Flash-RL")
        '/path/to/MiMo-V2.6-Flash-RL'
    """
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    kwargs = dict(revision=revision, cache_dir=cache_dir)
    root = snapshot_download(model, allow_patterns=["*.json"], **kwargs)
    with open(os.path.join(root, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    shards = sorted({f for k, f in weight_map.items() if is_text_decoder_key(k)})
    return snapshot_download(model, allow_patterns=["*.json", *shards], **kwargs)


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


def dequantize_mxfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an MXFP4 weight: ``value * 2 ** (scale - 127)``.

    Adapted from ``_dequantize_mxfp4_to_bf16`` in
    ``vllm_neuron/model/gpt_oss/weight_loaders_bf16.py``, for the
    ``[rows, cols / 2]`` weight and ``[rows, cols / 32]`` scale layout of this
    checkpoint. The products are exact in bf16: an E2M1 value has at most two
    significant bits, and the scale is a power of two.

    Args:
        packed: uint8 weight ``[rows, cols / 2]``; the low nibble holds the
            even column.
        scales: uint8 E8M0 scales ``[rows, cols / 32]``.
        dtype: The output dtype.

    Returns:
        The weight ``[rows, cols]`` in ``dtype``.

    Example:
        >>> w = torch.tensor([[0x21] * 16], dtype=torch.uint8)
        >>> dequantize_mxfp4(w, torch.tensor([[128]], dtype=torch.uint8))[0, :2]
        tensor([1., 2.], dtype=torch.bfloat16)
    """
    rows, half = packed.shape
    groups = scales.shape[-1]
    if scales.shape[0] != rows or half * 2 != groups * MXFP4_GROUP:
        raise ValueError(
            f"The MXFP4 weight {tuple(packed.shape)} and scale "
            f"{tuple(scales.shape)} do not match: a scale covers "
            f"{MXFP4_GROUP} values, and a byte holds two."
        )
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32)
    packed = packed.to(torch.uint8)
    out = torch.empty(rows, half * 2, dtype=torch.float32)
    out[:, 0::2] = lut[(packed & 0x0F).long()]
    out[:, 1::2] = lut[(packed >> 4).long()]
    exp = scales.to(torch.int32) - 127
    out = torch.ldexp(out.view(rows, groups, MXFP4_GROUP), exp.unsqueeze(-1))
    return out.view(rows, half * 2).to(dtype)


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
      The fused ``qkv_proj`` of a full attention layer of
      ``XiaomiMiMo/MiMo-V2.6-Flash-RL`` has 4 chunks of 3,392 rows and
      4 x 27 = 108 scale rows. When the chunk rows are a whole number of
      blocks (the 3,712-row chunks of a sliding layer), the two grids are the
      same.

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
        "a MiMo-V2 FP8 checkpoint."
    )


def fused_qkv_rows(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    chunks: int,
    q_heads: range,
    kv_heads: range,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the rows of the fused ``qkv_proj`` that hold some heads.

    The checkpoint stores the fused projection of a layer in ``chunks`` row
    chunks (``chunks`` is the ``num_key_value_heads`` of the config, also in
    the sliding layers, which have more KV heads). Chunk ``c`` is
    ``[Q_c | K_c | V_c]``: ``num_heads / chunks`` query heads, then
    ``num_kv_heads / chunks`` key heads, then as many value heads, each head
    ``head_dim`` (``v_head_dim`` for V) consecutive rows.

    Args:
        num_heads: The query head count of the layer.
        num_kv_heads: The KV head count of the layer.
        head_dim: The query and key head size.
        v_head_dim: The value head size.
        chunks: The chunk count of the checkpoint layout.
        q_heads: The query heads to read.
        kv_heads: The KV heads to read.

    Returns:
        The row numbers of the Q, the K and the V heads, in head order.

    Example:
        >>> q, k, v = fused_qkv_rows(4, 2, 2, 1, 2, range(2, 3), range(1, 2))
        >>> q.tolist(), k.tolist(), v.tolist()
        ([7, 8], [11, 12], [13])
    """
    if num_heads % chunks or num_kv_heads % chunks:
        raise ValueError(
            f"The fused qkv_proj has {chunks} chunks, which do not divide "
            f"{num_heads} query heads and {num_kv_heads} KV heads."
        )
    q_per_chunk = num_heads // chunks
    kv_per_chunk = num_kv_heads // chunks
    q_rows = q_per_chunk * head_dim
    k_rows = kv_per_chunk * head_dim
    chunk_rows = q_rows + k_rows + kv_per_chunk * v_head_dim

    def rows(heads, offset, size, per_chunk):
        parts = [
            (h // per_chunk) * chunk_rows
            + offset
            + (h % per_chunk) * size
            + torch.arange(size)
            for h in heads
        ]
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)

    return (
        rows(q_heads, 0, head_dim, q_per_chunk),
        rows(kv_heads, q_rows, head_dim, kv_per_chunk),
        rows(kv_heads, q_rows + k_rows, v_head_dim, kv_per_chunk),
    )


def _runs(index: torch.Tensor) -> list[tuple[int, int]]:
    """Split a 1-D index into ``(start, stop)`` runs of consecutive values."""
    values = index.tolist()
    if not values:
        return []
    runs = []
    start = prev = values[0]
    for v in values[1:]:
        if v != prev + 1:
            runs.append((start, prev + 1))
            start = v
        prev = v
    runs.append((start, prev + 1))
    return runs


class CheckpointReader:
    """Read full tensors or row/column slices from a sharded safetensors dir.

    Example:
        >>> reader = CheckpointReader("/path/to/MiMo-V2.6-Flash-RL")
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
        """Read ``<prefix>.weight`` and dequantize it.

        A weight with ``weight_scale_inv`` is FP8 block-scaled, and a weight
        with ``weight_scale`` is MXFP4. Other weights are converted to
        ``dtype`` only. The default ``dtype`` is the reader dtype. An MXFP4
        column slice must start and end on a 32-column group.

        Example:
            >>> reader.linear("model.layers.0.self_attn.qkv_proj", (0, 192)).dtype
            torch.bfloat16
        """
        wname = f"{prefix}.weight"
        dtype = dtype or self.dtype
        if wname + FP8_SCALE_SUFFIX in self.weight_map:
            return self._fp8_linear(wname, rows, cols, dtype)
        if wname + MXFP4_SCALE_SUFFIX in self.weight_map:
            return self._mxfp4_linear(wname, rows, cols, dtype)
        return self.get(wname, rows, cols).to(dtype)

    def _fp8_linear(self, wname, rows, cols, dtype) -> torch.Tensor:
        sname = wname + FP8_SCALE_SUFFIX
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

    def _mxfp4_linear(self, wname, rows, cols, dtype) -> torch.Tensor:
        sname = wname + MXFP4_SCALE_SUFFIX
        full_rows, half_cols = self.shape(wname)
        rows = rows or (0, full_rows)
        cols = cols or (0, half_cols * 2)
        if cols[0] % MXFP4_GROUP or cols[1] % MXFP4_GROUP:
            raise ValueError(
                f"The column slice {cols} of the MXFP4 weight {wname} does not "
                f"start and end on a {MXFP4_GROUP}-column group."
            )
        packed = self.get(wname, rows, (cols[0] // 2, cols[1] // 2))
        scales = self.get(sname, rows, (cols[0] // MXFP4_GROUP, cols[1] // MXFP4_GROUP))
        return dequantize_mxfp4(packed, scales, dtype)

    def linear_rows(
        self, prefix: str, row_index: torch.Tensor, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Read and dequantize the rows ``row_index`` of ``<prefix>.weight``.

        The rows are read as runs of consecutive rows, in the given order.

        Example:
            >>> reader.linear_rows("model.layers.0.self_attn.qkv_proj",
            ...                    torch.arange(192)).shape
            torch.Size([192, 4096])
        """
        parts = [self.linear(prefix, rows=run, dtype=dtype) for run in _runs(row_index)]
        return torch.cat(parts, dim=0)
