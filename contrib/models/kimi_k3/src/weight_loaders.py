# SPDX-License-Identifier: Apache-2.0
"""Checkpoint transforms of Kimi-K3: MXFP4 experts and expert EP/TP slicing.

The routed experts of the Hugging Face checkpoint are compressed-tensors
``mxfp4-pack-quantized``: per expert ``w1`` (gate), ``w3`` (up), ``w2`` (down)
each as ``weight_packed`` uint8 ``[out, in / 2]`` (two E2M1 codes per byte, the
low nibble first) and ``weight_scale`` uint8 ``[out, in / 32]`` (E8M0,
``2^(s - 127)``). The experts stay packed on the device (1/4 of the BF16 bytes)
and the MoE forward dequantizes them in the graph (``e2m1_planes``) to
the exact BF16 values. A BF16 checkpoint (``wN.weight``) loads through the same
mapping into BF16 parameters.
"""

import torch

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
)

MX_GROUP = 32

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16):
    """Host reference: ``[N, K/2]`` uint8 codes and ``[N, K/32]`` uint8 E8M0 scales -> ``[N, K]``.

    Every value is exact in BF16 (an E2M1 value times a power of two).
    """
    n, half = packed.shape
    k = 2 * half
    if scale.shape != (n, k // MX_GROUP):
        raise ValueError(f"MXFP4 scale shape {tuple(scale.shape)} != {(n, k // MX_GROUP)}")
    lut = torch.tensor(_E2M1, dtype=torch.float32)
    codes = packed.to(torch.int64)
    values = torch.empty(n, k, dtype=torch.float32)
    values[:, 0::2] = lut[codes & 0x0F]
    values[:, 1::2] = lut[codes >> 4]
    exp = scale.to(torch.int32) - 127
    values = torch.ldexp(values.view(n, -1, MX_GROUP), exp[..., None].to(torch.float32))
    return values.view(n, k).to(dtype)


def e2m1_planes(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16):
    """In-graph MXFP4 dequant without re-interleaving: ``(even, odd)`` ``[..., K/2]``.

    ``even[..., j]`` is column ``2j`` and ``odd[..., j]`` column ``2j + 1`` of the
    dequantized ``[..., K]`` weight (low / high nibble of byte ``j``). A matmul over K
    then splits into ``x[..., 0::2] @ even + x[..., 1::2] @ odd`` with no weight copy.
    Values decode directly in ``dtype`` (E2M1 x 2^k is exact in BF16).
    """
    c = packed.to(torch.int32)
    s = torch.exp2(scale.to(torch.float32) - 127.0).to(dtype)  # [..., K/32]

    def decode(code):
        e = ((code >> 1) & 3).to(dtype)
        m = (code & 1).to(dtype)
        mag = torch.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * torch.exp2(e - 1.0))
        val = torch.where((code >> 3) == 1, -mag, mag)
        # byte j belongs to scale group j // 16
        return (val.unflatten(-1, (-1, MX_GROUP // 2)) * s.unsqueeze(-1)).flatten(-2)

    return decode(c & 15), decode(c >> 4)


MX_TILE = 512  # contraction tile of the Trn3 MX kernels: 128 partitions x 4 codes


def w13_mx_serving(t: torch.Tensor, kind: str) -> torch.Tensor:
    """Fused gate/up ``[E, 2 I, D / d]`` -> the MX serving layout of the Trn3 MoE kernels.

    ``packed``: ``[E, 128, 2, D/512, I]`` uint16, partition ``p`` holds columns
    ``512 a + 4 p .. 4 p + 3`` (low nibble first). ``scale``: ``[E, 16, 2, D/512, I]``.
    The I axis is permuted: position ``512 b + 128 q + j`` holds row ``512 b + 4 j + q``.
    """
    e, two_i, cols = t.shape
    i = two_i // 2
    if kind == "packed":
        nd = 2 * cols // MX_TILE
        t = t.reshape(e, 2, i // MX_TILE, 128, 4, nd, 128, 2).contiguous().view(torch.uint16)[..., 0]
    else:
        nd = MX_GROUP * cols // MX_TILE
        t = t.reshape(e, 2, i // MX_TILE, 128, 4, nd, 16)
    # [E, 2, I/512, j, q, D/512, p] -> [E, p, 2, D/512, I/512, q, j]
    return t.permute(0, 6, 1, 5, 2, 4, 3).reshape(e, t.shape[-1], 2, nd, i).contiguous()


def w2_mx_serving(t: torch.Tensor, kind: str) -> torch.Tensor:
    """Down ``[E, D, I / d]`` -> ``packed`` ``[E, 128, I/512, D]`` uint16 or ``scale`` ``[E, 16, I/512, D]``."""
    e, d, _ = t.shape
    if kind == "packed":
        t = t.reshape(e, d, -1, 128, 2).contiguous().view(torch.uint16)[..., 0]
    else:
        t = t.reshape(e, d, -1, 16)
    return t.permute(0, 3, 2, 1).contiguous()


def mx_serving_loader(loader: SafetensorsWeightLoader, proj: str, kind: str) -> SafetensorsWeightLoader:
    """``loader`` followed by the MX serving layout of ``proj`` (``w13`` or ``w2``)."""
    to_serving = w13_mx_serving if proj == "w13" else w2_mx_serving
    return SafetensorsWeightLoader(transform=lambda slices, rank: to_serving(loader.transform(slices, rank), kind))


def _divisor(kind: str) -> int:
    """Columns of the stored tensor per logical column: weight 1, packed 1/2, scale 1/32."""
    return {"weight": 1, "packed": 2, "scale": MX_GROUP}[kind]


def expert_w13_loader(
    local_experts: list[int],
    num_experts: int,
    inter_shard: int,
    tp_rank: int,
    hidden: int,
    kind: str,
) -> SafetensorsWeightLoader:
    """Fused gate/up of the local experts ``[E_local, 2 * I_local, hidden / d]``.

    ``kind``: ``weight`` (BF16), ``packed`` or ``scale`` (MXFP4 parts, kept as stored).
    Rows: this rank's intermediate shard of ``w1``, then of ``w3``. The mapping lists
    ``[w1_0..w1_{E-1}, w3_0..w3_{E-1}]`` of that kind.
    """
    n_local = len(local_experts)
    rows = slice(tp_rank * inter_shard, (tp_rank + 1) * inter_shard)

    def transform(slices, _rank):
        gate, up = slices[:n_local], slices[n_local:]
        return torch.stack([torch.cat([gate[e][rows], up[e][rows]], dim=0) for e in range(n_local)])

    return expert_parallel_grouped_loader(
        local_experts, SafetensorsWeightLoader(transform=transform), num_experts
    )


def expert_w2_loader(
    local_experts: list[int],
    num_experts: int,
    inter_shard: int,
    tp_rank: int,
    hidden: int,
    kind: str,
) -> SafetensorsWeightLoader:
    """Down projection of the local experts ``[E_local, hidden, I_local / d]`` (TP on columns)."""
    d = _divisor(kind)
    if (inter_shard % d) or ((tp_rank * inter_shard) % d):
        raise ValueError(f"Expert TP shard {inter_shard} does not align to the {kind} groups ({d}).")
    cols = slice(tp_rank * inter_shard // d, (tp_rank + 1) * inter_shard // d)

    def transform(slices, _rank):
        return torch.stack([s[:, cols] for s in slices])

    return expert_parallel_grouped_loader(
        local_experts, SafetensorsWeightLoader(transform=transform), num_experts
    )


def expert_keys(prefix: str, proj: str, num_experts: int, kind: str) -> list[str]:
    """Checkpoint keys of one expert projection over all experts, in loader order."""
    suffix = {"weight": "weight", "packed": "weight_packed", "scale": "weight_scale"}[kind]
    return [f"{prefix}.experts.{e}.{proj}.{suffix}" for e in range(num_experts)]
