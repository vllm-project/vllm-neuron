# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load-time dequantization and rank layout of DeepSeek-V4-Flash weights.

The checkpoint stores three weight formats:

- FP8 e4m3 with one e8m0 scale for each 128 x 128 block (``.scale`` key).
  The attention projections and the shared experts use this format.
- FP4 e2m1 with one e8m0 scale for each 1 x 32 block. Two FP4 values share
  one int8 byte: the low nibble is the even column and the high nibble is the
  odd column. The routed experts use this format.
- BF16 or FP32 with no scale. All other tensors use this format.

The loaders convert FP8 and FP4 to BF16 at load time. The conversion is
exact, because each FP8 or FP4 value multiplied by a power of two fits in
BF16. The loaders read only the checkpoint slice that a rank needs.
"""

from dataclasses import dataclass

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

FP8_BLOCK = 128
FP4_BLOCK = 32
FP4_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip


def dequant_fp8_block(
    q: torch.Tensor, scale: torch.Tensor, row0: int = 0, col0: int = 0
) -> torch.Tensor:
    """Dequantize an FP8 tile that starts at ``(row0, col0)`` of the full weight.

    ``scale`` holds the block scales that cover the tile. Its first block row
    and first block column contain ``row0`` and ``col0``.

    Example:
        >>> w = dequant_fp8_block(q[0:512], s[0:4])
    """
    rows, cols = q.shape
    r_off, c_off = row0 % FP8_BLOCK, col0 % FP8_BLOCK
    s = scale.float().repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
    s = s[r_off : r_off + rows, c_off : c_off + cols]
    return (q.float() * s).to(torch.bfloat16)


def dequant_fp4(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize packed FP4 weights of shape ``[out, in / 2]`` to BF16.

    Example:
        >>> w = dequant_fp4(packed, scale)  # [out, in]
    """
    table = torch.tensor(FP4_TABLE, dtype=torch.float32)
    b = q.view(torch.uint8).long()
    vals = torch.stack([table[b & 0x0F], table[b >> 4]], dim=-1).flatten(-2)
    s = scale.float().repeat_interleave(FP4_BLOCK, 1)[:, : vals.shape[1]]
    return (vals * s).to(torch.bfloat16)


def _fp8_tile(w, s, r0: int, r1: int, c0: int, c1: int) -> torch.Tensor:
    sr0, sr1 = r0 // FP8_BLOCK, -(-r1 // FP8_BLOCK)
    sc0, sc1 = c0 // FP8_BLOCK, -(-c1 // FP8_BLOCK)
    return dequant_fp8_block(w[r0:r1, c0:c1], s[sr0:sr1, sc0:sc1], r0, c0)


def kernel_layout(w: torch.Tensor) -> torch.Tensor:
    """Return the checkpoint weight ``[out, in]`` in the kernel layout ``[in, out]``.

    Example:
        >>> kernel_layout(torch.zeros(2, 3)).shape
        torch.Size([3, 2])
    """
    return w.t().contiguous()


def grouped_kernel_layout(n_groups: int):
    """Return a transform from ``[G * rows, cols]`` to the layout ``[G, cols, rows]``.

    Each group ``g`` of the result is the kernel layout ``[in, out]`` of the
    rows of group ``g``.

    Example:
        >>> grouped_kernel_layout(2)(torch.zeros(6, 4)).shape
        torch.Size([2, 4, 3])
    """

    def post(w: torch.Tensor) -> torch.Tensor:
        return w.view(n_groups, w.shape[0] // n_groups, -1).transpose(1, 2).contiguous()

    return post


def pad_to_tile(size: int) -> int:
    """Return ``size`` rounded up to a multiple of ``FP8_BLOCK`` (128).

    Example:
        >>> pad_to_tile(16)
        128
    """
    return -(-size // FP8_BLOCK) * FP8_BLOCK


def padded_kernel_layout(dim: int, size: int):
    """Return a transform to the kernel layout with zeros up to ``size`` on ``dim``.

    Use it for the intermediate dimension of an MLP. A zero gate and up column
    gives ``silu(0) * 0 = 0``, and a zero down row adds nothing. The result is
    therefore exact.

    Example:
        >>> padded_kernel_layout(1, 128)(torch.ones(16, 4)).shape
        torch.Size([4, 128])
    """

    def post(w: torch.Tensor) -> torch.Tensor:
        w = w.t()
        shape = list(w.shape)
        shape[dim] = size - shape[dim]
        return torch.cat([w, w.new_zeros(shape)], dim=dim).contiguous()

    return post


def fp8_loader(tiles, post=None) -> SafetensorsWeightLoader:
    """Return a loader that dequantizes FP8 tiles and joins them.

    ``tiles(rank)`` returns ``(dim, [(r0, r1, c0, c1), ...])``. The loader
    reads slices ``[weight, scale]`` and concatenates the tiles on ``dim``.
    A ``None`` end index selects the full extent of that dimension.
    ``post`` changes the joined ``[out, in]`` tile, for example to the
    kernel layout.

    Example:
        >>> loader = fp8_loader(lambda r: (0, [(0, None, 0, None)]), kernel_layout)
    """

    def transform(slices, rank):
        w, s = slices
        rows, cols = w.get_shape()
        dim, boxes = tiles(rank)
        parts = []
        for r0, r1, c0, c1 in boxes:
            r1 = rows if r1 is None else r1
            c1 = cols if c1 is None else c1
            parts.append(_fp8_tile(w, s, r0, r1, c0, c1))
        out = torch.cat(parts, dim=dim) if len(parts) > 1 else parts[0]
        return out if post is None else post(out)

    return SafetensorsWeightLoader(transform=transform)


def fp8_full_loader(post=None) -> SafetensorsWeightLoader:
    """Return a loader that dequantizes a full FP8 weight.

    Example:
        >>> set_weight_loader(param, fp8_full_loader(kernel_layout))
    """
    return fp8_loader(lambda rank: (0, [(0, None, 0, None)]), post)


def _fp4_stack(slices) -> torch.Tensor:
    pairs = zip(slices[0::2], slices[1::2])
    return torch.stack([dequant_fp4(w[:], s[:]) for w, s in pairs])


def fp4_gate_up_loader() -> SafetensorsWeightLoader:
    """Return a loader that packs the FP4 ``w1`` and ``w3`` experts for the kernels.

    The slices are the ``weight, scale`` pairs of ``w1`` for each local
    expert, then the pairs of ``w3``. The result is ``[E_L, H, 2, I]``, the
    gate-up layout of ``moe_cte`` and ``moe_tkg``. Index 0 of dimension 2 is
    ``w1`` (gate), and index 1 is ``w3`` (up).

    Example:
        >>> set_weight_loader(param, fp4_gate_up_loader())
    """

    def transform(slices, rank):
        half = len(slices) // 2
        gate = _fp4_stack(slices[:half]).transpose(1, 2)
        up = _fp4_stack(slices[half:]).transpose(1, 2)
        return torch.stack([gate, up], dim=2).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fp4_down_loader() -> SafetensorsWeightLoader:
    """Return a loader that packs the FP4 ``w2`` experts as ``[E_L, I, H]``.

    Example:
        >>> set_weight_loader(param, fp4_down_loader())
    """

    def transform(slices, rank):
        return _fp4_stack(slices).transpose(1, 2).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def cast_loader(dtype: torch.dtype, post=None) -> SafetensorsWeightLoader:
    """Return a loader that reads a full tensor and casts it to ``dtype``.

    ``post`` changes the cast tensor, for example to the kernel layout.

    Example:
        >>> set_weight_loader(param, cast_loader(torch.float32))
    """

    def transform(slices, rank):
        out = slices[0][:].to(dtype)
        return out if post is None else post(out)

    return SafetensorsWeightLoader(transform=transform)


@dataclass(frozen=True)
class AttnLayout:
    """Rank layout of the attention heads and the grouped output projection.

    The tensor parallel size divides the 64 heads, so each rank holds
    ``heads_per_rank`` complete heads. The grouped ``wo_a`` projection mixes
    the heads of one of the 8 groups. A rank holds the ``wo_a`` columns of its
    heads in each group that it touches, and the ``wo_b`` columns of those
    groups. Each rank output is an exact partial sum, and the sum over all
    ranks gives the full projection.

    Example:
        >>> lay = AttnLayout.make(rank=9, world_size=64, num_heads=64, o_groups=8)
        >>> lay.heads, lay.groups, lay.head_in_group0
        ([9], [1], 1)
    """

    heads: list[int]
    groups: list[int]
    heads_in_group: int
    head_in_group0: int

    @classmethod
    def make(
        cls, rank: int, world_size: int, num_heads: int, o_groups: int
    ) -> "AttnLayout":
        check_attn_layout(world_size, num_heads, o_groups)
        per_group = num_heads // o_groups
        hpr = num_heads // world_size
        h0 = rank * hpr
        heads = list(range(h0, h0 + hpr))
        return cls(
            heads=heads,
            groups=sorted({h // per_group for h in heads}),
            heads_in_group=min(hpr, per_group),
            head_in_group0=h0 % per_group,
        )


def check_attn_layout(world_size: int, num_heads: int, o_groups: int) -> None:
    """Raise ``ValueError`` if the attention heads cannot split exactly.

    Example:
        >>> check_attn_layout(64, 64, 8)
    """
    per_group = num_heads // o_groups
    ok = world_size > 0 and num_heads % world_size == 0
    if ok:
        hpr = num_heads // world_size
        ok = per_group % hpr == 0 or hpr % per_group == 0
    if not ok:
        raise ValueError(
            f"Tensor parallel size {world_size} cannot split {num_heads} attention "
            f"heads exactly. Use a size that divides {num_heads}."
        )


def wq_b_tiles(lay: AttnLayout, head_dim: int):
    """Return the ``q_b`` row tiles of the local heads."""
    r0 = lay.heads[0] * head_dim
    return 0, [(r0, r0 + len(lay.heads) * head_dim, 0, None)]


def wo_a_tiles(lay: AttnLayout, head_dim: int, o_lora_rank: int):
    """Return the ``o_a`` tiles: all rows of each local group, local head columns."""
    c0 = lay.head_in_group0 * head_dim
    c1 = c0 + lay.heads_in_group * head_dim
    boxes = [(g * o_lora_rank, (g + 1) * o_lora_rank, c0, c1) for g in lay.groups]
    return 0, boxes


def wo_b_tiles(lay: AttnLayout, o_lora_rank: int):
    """Return the ``o_b`` column tiles that match the local ``o_a`` rows."""
    boxes = [(0, None, g * o_lora_rank, (g + 1) * o_lora_rank) for g in lay.groups]
    return 1, boxes


def local_experts(rank: int, world_size: int, n_experts: int) -> list[int]:
    """Return the routed expert IDs that ``rank`` holds.

    Example:
        >>> local_experts(3, 64, 256)
        [12, 13, 14, 15]
    """
    if n_experts % world_size != 0:
        raise ValueError(
            f"Expert count {n_experts} is not divisible by tensor parallel size "
            f"{world_size}. Use a size that divides {n_experts}."
        )
    per = n_experts // world_size
    return list(range(rank * per, (rank + 1) * per))
