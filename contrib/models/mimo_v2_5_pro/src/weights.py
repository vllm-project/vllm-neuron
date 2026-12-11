# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 weight loaders
======================

<-- MODEL-SPECIFIC: The checkpoint stores most linear weights as FP8 e4m3
with one ``weight_scale_inv`` value for each 128 x 128 block. The loaders
dequantize each rank shard in fp32 at load time (``w * scale_inv``) and cast
the result once to bf16. A weight without a scale key (for example
``o_proj``) loads as stored. The loaders write the layouts that the NKI
kernels read:

- qkv: each head is padded to ``HEAD_PAD`` (256) columns. The Q/K columns
  are permuted, so that the rotate-half RoPE of the kernels rotates the
  partial-RoPE dims. ``attention_value_scale`` is folded into the V columns.
- experts: gate and up are fused as ``[E_local, H, 2, I]``. Down is
  ``[E_local, I, H]``.
- router: the fp32 weight is transposed to ``[H, E]``.

>>> PARALLELISM: Each loader reads only the rows or columns of its rank. <<<
"""

from dataclasses import dataclass

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

FP8_BLOCK = 128

# Padded width of one Q, K or V head in the fused qkv weight and in the KV
# cache. The NKI RoPE needs ``d_head`` in (64, 128, 256, 512), and the partial
# RoPE pairs must sit at (i, i + HEAD_PAD / 2).
HEAD_PAD = 256


def dequant_region(
    w_slice,
    s_slice,
    rows: tuple[int, int],
    cols: tuple[int, int],
    dtype: torch.dtype = torch.bfloat16,
    block: int = FP8_BLOCK,
    scale_origin: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """Read a [rows, cols] region and dequantize it with block scales.

    ``s_slice`` is None for a weight that has no scale. The region can start
    and end inside a scale block. ``scale_origin`` is (first weight row, first
    scale row) of a scale grid that starts inside the weight. A fused qkv
    weight with one scale grid for each chunk uses it.

    Example:
        >>> w = dequant_region(ws, ss, (0, 192), (0, 4096))
    """
    r0, r1 = rows
    c0, c1 = cols
    w = w_slice[r0:r1, c0:c1]
    if s_slice is None:
        return w.to(dtype)
    row_base, scale_base = scale_origin
    l0, l1 = r0 - row_base, r1 - row_base
    br0, br1 = l0 // block, -(-l1 // block)
    bc0, bc1 = c0 // block, -(-c1 // block)
    s = s_slice[scale_base + br0 : scale_base + br1, bc0:bc1].float()
    s = s.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    s = s[l0 - br0 * block : l1 - br0 * block, c0 - bc0 * block : c1 - bc0 * block]
    return (w.float() * s).to(dtype)


def _shape(slice_obj) -> tuple[int, ...]:
    return tuple(slice_obj.get_shape())


def _split(slices: list, has_scale: bool, count: int) -> list[tuple]:
    """Pair each weight slice with its scale slice (or None)."""
    step = 2 if has_scale else 1
    if len(slices) != step * count:
        raise ValueError(
            f"Weight loader got {len(slices)} slices. It expects {step * count}."
        )
    return [
        (slices[i * step], slices[i * step + 1] if has_scale else None)
        for i in range(count)
    ]


@dataclass(frozen=True)
class QKVLayout:
    """Describe the fused qkv weight of the checkpoint.

    The checkpoint stores the weight in ``chunks`` row chunks, one for each
    rank of the tensor-parallel degree that saved it (``metadata.tp_size`` of
    the weight index). Chunk c holds [Q_c | K_c | V_c]. The FP8 scales have
    either one grid for each chunk or one grid for the full weight.

    Example:
        >>> layout = QKVLayout(64, 4, 192, 128, chunks=4)
    """

    num_heads: int
    num_kv: int
    head_dim: int
    v_dim: int
    chunks: int

    @property
    def q_chunk(self) -> int:
        return self.num_heads // self.chunks * self.head_dim

    @property
    def k_chunk(self) -> int:
        return self.num_kv // self.chunks * self.head_dim

    @property
    def chunk_rows(self) -> int:
        return self.q_chunk + self.k_chunk + self.num_kv // self.chunks * self.v_dim

    def head_rows(self, kind: str, head: int) -> tuple[int, int, int]:
        """Return (chunk, first row, end row) of one head in the weight.

        Example:
            >>> QKVLayout(64, 4, 192, 128, 4).head_rows("k", 1)
            (1, 6464, 6656)
        """
        per = self.num_heads if kind == "q" else self.num_kv
        per //= self.chunks
        chunk, local = divmod(head, per)
        size = self.v_dim if kind == "v" else self.head_dim
        offset = {"q": 0, "k": self.q_chunk, "v": self.q_chunk + self.k_chunk}
        start = chunk * self.chunk_rows + offset[kind] + local * size
        return chunk, start, start + size

    def scale_origin(self, chunk: int, scale_rows: int) -> tuple[int, int]:
        """Return the scale grid origin of a chunk for ``dequant_region``.

        Example:
            >>> QKVLayout(64, 4, 192, 128, 4).scale_origin(1, 108)
            (3392, 27)
        """
        per_chunk = -(-self.chunk_rows // FP8_BLOCK)
        if scale_rows == self.chunks * per_chunk:
            return chunk * self.chunk_rows, chunk * per_chunk
        if scale_rows == -(-self.chunks * self.chunk_rows // FP8_BLOCK):
            return 0, 0
        raise ValueError(
            f"Fused qkv scale has {scale_rows} rows. It expects "
            f"{self.chunks * per_chunk} rows for {self.chunks} chunks. "
            "Check the chunk count of the checkpoint."
        )

    def check(self, rows: int) -> None:
        """Check the row count of the fused weight. Raise if it differs."""
        if self.num_kv % self.chunks or self.chunks * self.chunk_rows != rows:
            raise ValueError(
                f"Fused qkv weight has {rows} rows. That is not {self.chunks} "
                f"chunks of [Q | K | V]. Check the chunk count of the checkpoint."
            )


def rank_heads(rank: int, tp: int, num_heads: int, num_kv: int) -> dict:
    """Return the q heads and the KV heads that a rank owns.

    When tp is larger than num_kv, rank r uses KV head r // (tp // num_kv).

    Example:
        >>> rank_heads(17, 64, 64, 4)
        {'q': [17], 'k': [1], 'v': [1]}
    """
    hpr = num_heads // tp
    if tp >= num_kv:
        kv = [rank // (tp // num_kv)]
    else:
        kv = list(range(rank * (num_kv // tp), (rank + 1) * (num_kv // tp)))
    return {"q": list(range(rank * hpr, (rank + 1) * hpr)), "k": kv, "v": kv}


def qkv_rows(rank: int, tp: int, layout: QKVLayout) -> list[tuple[int, ...]]:
    """Return the (chunk, start, end) row ranges of a rank as [q | k | v].

    Adjacent ranges in the same chunk merge into one range.

    Example:
        >>> qkv_rows(1, 64, QKVLayout(64, 4, 192, 128, 4))
        [(0, 192, 384), (0, 3072, 3392)]
    """
    out: list[tuple[int, ...]] = []
    for kind, heads in rank_heads(rank, tp, layout.num_heads, layout.num_kv).items():
        for head in heads:
            chunk, r0, r1 = layout.head_rows(kind, head)
            if out and out[-1][0] == chunk and out[-1][2] == r0:
                out[-1] = (chunk, out[-1][1], r1)
            else:
                out.append((chunk, r0, r1))
    return out


def qk_pad_columns(head_dim: int, rope_dim: int, pad: int = HEAD_PAD) -> list[int]:
    """Return the source dim of each padded Q/K column, or -1 for a zero column.

    The kernels apply a rotate-half RoPE over ``pad`` columns. It rotates the
    column pairs (i, i + pad / 2). The checkpoint rotates the dim pairs
    (i, i + rope_dim / 2) of the first ``rope_dim`` dims. This map puts dim i
    at column i and dim i + rope_dim / 2 at column i + pad / 2. The pass-through
    dims fill the other columns in order. The remaining columns are zero.
    Q and K use the same map, so the dot product q . k does not change.

    Example:
        >>> cols = qk_pad_columns(192, 64)
        >>> cols[0], cols[31], cols[32], cols[128], cols[160], cols[255]
        (0, 31, 64, 32, 160, -1)
    """
    half, rope_half = pad // 2, rope_dim // 2
    if head_dim > pad or rope_half > half or rope_dim % 2:
        raise ValueError(
            f"Head dim {head_dim} with RoPE dim {rope_dim} does not fit in "
            f"{pad} padded columns. Increase the pad width."
        )
    cols = [-1] * pad
    for i in range(rope_half):
        cols[i] = i
        cols[half + i] = rope_half + i
    free = [c for c in range(pad) if cols[c] < 0]
    for c, dim in zip(free, range(rope_dim, head_dim)):
        cols[c] = dim
    return cols


def pad_head_rows(
    rows: torch.Tensor, columns: list[int] | None, pad: int = HEAD_PAD
) -> torch.Tensor:
    """Place the [D, H] rows of one head into a zero [pad, H] tensor.

    ``columns`` comes from :func:`qk_pad_columns`. When it is None, the rows
    go to the first D rows of the result (the V layout).

    Example:
        >>> out = pad_head_rows(torch.ones(128, 8), None)
        >>> out.shape, float(out[128:].abs().sum())
        (torch.Size([256, 8]), 0.0)
    """
    out = rows.new_zeros(pad, rows.shape[1])
    if columns is None:
        out[: rows.shape[0]] = rows
        return out
    src = torch.tensor([c for c in columns if c >= 0], dtype=torch.long)
    dst = torch.tensor([i for i, c in enumerate(columns) if c >= 0], dtype=torch.long)
    out[dst] = rows[src]
    return out


def padded_qkv_loader(
    tp: int,
    layout: QKVLayout,
    has_scale: bool,
    rope_dim: int,
    v_scale: float | None,
    dtype: torch.dtype = torch.bfloat16,
    pad: int = HEAD_PAD,
) -> SafetensorsWeightLoader:
    """Load the rank heads of the fused qkv weight as padded [H, (q + 2 kv) * pad].

    The column order is [Q heads | K heads | V heads], with ``pad`` columns
    for each head. The Q/K columns use :func:`qk_pad_columns`. The V columns
    hold the V dims followed by zeros. ``v_scale`` multiplies the V columns.
    The loader dequantizes in fp32 and casts once to ``dtype``.

    Example:
        >>> loader = padded_qkv_loader(
        ...     64, QKVLayout(64, 4, 192, 128, 4), True, 64, 0.707
        ... )
    """
    qk_cols = qk_pad_columns(layout.head_dim, rope_dim, pad)

    def transform(slices: list, rank: int) -> torch.Tensor:
        ((w, s),) = _split(slices, has_scale, 1)
        rows, width = _shape(w)
        layout.check(rows)
        heads = rank_heads(rank, tp, layout.num_heads, layout.num_kv)
        parts = []
        for kind in ("q", "k", "v"):
            for head in heads[kind]:
                chunk, r0, r1 = layout.head_rows(kind, head)
                origin = (0, 0)
                if s is not None:
                    origin = layout.scale_origin(chunk, _shape(s)[0])
                part = dequant_region(
                    w, s, (r0, r1), (0, width), torch.float32, scale_origin=origin
                )
                if kind == "v" and v_scale is not None:
                    part = part * v_scale
                parts.append(pad_head_rows(part, None if kind == "v" else qk_cols, pad))
        return torch.cat(parts, dim=0).t().contiguous().to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def row_shard_loader(
    shard: int, has_scale: bool, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Load rows [r * shard, (r + 1) * shard) and transpose to [in, shard].

    Example:
        >>> loader = row_shard_loader(128, True)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        ((w, s),) = _split(slices, has_scale, 1)
        rows = (rank * shard, (rank + 1) * shard)
        return dequant_region(w, s, rows, (0, _shape(w)[1]), dtype).t()

    return SafetensorsWeightLoader(transform=transform)


def col_shard_loader(
    shard: int, has_scale: bool, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Load columns [r * shard, (r + 1) * shard) and transpose to [shard, out].

    Example:
        >>> loader = col_shard_loader(128, False)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        ((w, s),) = _split(slices, has_scale, 1)
        cols = (rank * shard, (rank + 1) * shard)
        return dequant_region(w, s, (0, _shape(w)[0]), cols, dtype).t()

    return SafetensorsWeightLoader(transform=transform)


def _dequant_full(w, s) -> torch.Tensor:
    """Dequantize a full [out, in] weight in fp32."""
    rows, cols = _shape(w)
    return dequant_region(w, s, (0, rows), (0, cols), torch.float32)


def experts_gate_up_loader(
    num_local: int, has_scale: bool, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Load the fused gate and up weights of the local experts as [E_local, H, 2, I].

    The mapping gives, for each local expert in order, the gate keys and then
    the up keys. Each weight key is followed by its scale key when
    ``has_scale`` is True. This is the layout that ``moe_cte`` and
    ``moe_tkg`` read.

    Example:
        >>> loader = experts_gate_up_loader(3, True)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        pairs = _split(slices, has_scale, 2 * num_local)
        experts = []
        for e in range(num_local):
            gate = _dequant_full(*pairs[2 * e]).t()
            up = _dequant_full(*pairs[2 * e + 1]).t()
            experts.append(torch.stack([gate, up], dim=1).to(dtype))
        return torch.stack(experts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def experts_down_loader(
    num_local: int, has_scale: bool, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Load the down weights of the local experts as [E_local, I, H].

    The mapping gives the keys of the local experts in order. Each weight key
    is followed by its scale key when ``has_scale`` is True.

    Example:
        >>> loader = experts_down_loader(3, True)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        pairs = _split(slices, has_scale, num_local)
        return torch.stack([_dequant_full(w, s).t().to(dtype) for w, s in pairs])

    return SafetensorsWeightLoader(transform=transform)


def vector_shard_loader(shard: int, dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Load the elements [r * shard, (r + 1) * shard) of a 1-D tensor.

    Example:
        >>> loader = vector_shard_loader(1, torch.bfloat16)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return slices[0][rank * shard : (rank + 1) * shard].to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def fp32_loader() -> SafetensorsWeightLoader:
    """Load a full tensor in fp32.

    The checkpoint stores the router weight and the correction bias in F32.
    Keep this precision, because a small change can change the expert choice.

    Example:
        >>> loader = fp32_loader()
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return slices[0][:].float()

    return SafetensorsWeightLoader(transform=transform)


def router_t_loader() -> SafetensorsWeightLoader:
    """Load the F32 router weight [E, H] as the fp32 transpose [H, E].

    ``router_noaux_tc`` reads this layout. Keep fp32, because a small change
    can change the expert choice.

    Example:
        >>> loader = router_t_loader()
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return slices[0][:].float().t().contiguous()

    return SafetensorsWeightLoader(transform=transform)


def weight_keys(name: str, names: set[str]) -> tuple[list[str], bool]:
    """Return the checkpoint keys of a linear weight and the scale flag.

    Example:
        >>> weight_keys("layers.0.mlp.up_proj", {"layers.0.mlp.up_proj.weight"})
        (['layers.0.mlp.up_proj.weight'], False)
    """
    scale = f"{name}.weight_scale_inv"
    if scale in names:
        return [f"{name}.weight", scale], True
    return [f"{name}.weight"], False
