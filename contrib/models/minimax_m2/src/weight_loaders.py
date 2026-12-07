# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M2 FP8 block weight loaders
===================================

The checkpoint stores each linear weight in FP8 e4m3 with one float32
``weight_scale_inv`` value for each [128, 128] block. The gate, the score
correction bias and the LM head are not quantized.

Load-time conversion: each loader computes
``weight.float() * scale_inv`` for each block in float32. Then the loader
casts the result to the model dtype (bfloat16). This is the same
conversion that the HF ``Fp8Dequantize`` operation does when transformers
loads the checkpoint with ``dequantize=True``.

Each loader reads only the rows or columns that the rank needs. The loaders
also apply the padded Q head layout from :mod:`.config`.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

from .config import MiniMaxM2Config, rank_head_map, rank_kv_head

#: Edge length of one FP8 scale block.
FP8_BLOCK = 128


def dequant_fp8_block(
    weight_slice,
    scale_slice,
    rows: tuple[int, int] | None = None,
    cols: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Dequantize a block-scaled FP8 weight region to float32.

    ``rows`` and ``cols`` are ``(start, stop)`` pairs. Each start must be a
    multiple of 128. The function reads only that region of the weight.

    Example::

        >>> w = torch.ones(256, 256).to(torch.float8_e4m3fn)
        >>> s = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> dequant_fp8_block(w, s, rows=(128, 256))[0, 200].item()
        4.0
    """
    shape = _shape(weight_slice)
    r0, r1 = rows if rows is not None else (0, shape[0])
    c0, c1 = cols if cols is not None else (0, shape[1])
    if r0 % FP8_BLOCK or c0 % FP8_BLOCK:
        raise ValueError(
            f"Region start ({r0}, {c0}) is not aligned to the FP8 block size "
            f"{FP8_BLOCK}. Use a region that starts on a block boundary."
        )
    w = weight_slice[r0:r1, c0:c1].to(torch.float32)
    sr0, sr1 = r0 // FP8_BLOCK, -(-r1 // FP8_BLOCK)
    sc0, sc1 = c0 // FP8_BLOCK, -(-c1 // FP8_BLOCK)
    s = scale_slice[sr0:sr1, sc0:sc1].to(torch.float32)
    s = s.repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
    return w * s[: r1 - r0, : c1 - c0]


def _shape(tensor_slice) -> tuple[int, ...]:
    """Return the shape of a safetensors slice or a tensor."""
    if hasattr(tensor_slice, "get_shape"):
        return tuple(tensor_slice.get_shape())
    return tuple(tensor_slice.shape)


def q_proj_loader(config: MiniMaxM2Config, tp_size: int) -> SafetensorsWeightLoader:
    """Return a loader for the padded Q projection of one rank.

    The result has the shape [hidden, padded_heads_per_rank * head_dim].

    Example::

        >>> loader = q_proj_loader(MiniMaxM2Config(), 64)
    """
    hd = config.head_dim

    def transform(slices, rank):
        w, s = slices
        parts = []
        for head in rank_head_map(config, tp_size, rank):
            if head is None:
                parts.append(torch.zeros(hd, config.hidden_size))
            else:
                rows = (head * hd, (head + 1) * hd)
                parts.append(dequant_fp8_block(w, s, rows=rows))
        return torch.cat(parts, dim=0).t().to(config.torch_dtype)

    return SafetensorsWeightLoader(transform=transform)


def o_proj_loader(config: MiniMaxM2Config, tp_size: int) -> SafetensorsWeightLoader:
    """Return a loader for the padded O projection rows of one rank.

    The result has the shape [padded_heads_per_rank * head_dim, hidden].
    A zero head gives zero rows.

    Example::

        >>> loader = o_proj_loader(MiniMaxM2Config(), 64)
    """
    hd = config.head_dim

    def transform(slices, rank):
        w, s = slices
        parts = []
        for head in rank_head_map(config, tp_size, rank):
            if head is None:
                parts.append(torch.zeros(config.hidden_size, hd))
            else:
                cols = (head * hd, (head + 1) * hd)
                parts.append(dequant_fp8_block(w, s, cols=cols))
        return torch.cat(parts, dim=1).t().to(config.torch_dtype)

    return SafetensorsWeightLoader(transform=transform)


def kv_head_loader(config: MiniMaxM2Config, tp_size: int) -> SafetensorsWeightLoader:
    """Return a loader for the V projection of the KV head of one rank.

    The result has the shape [hidden, head_dim].

    Example::

        >>> loader = kv_head_loader(MiniMaxM2Config(), 64)
    """
    hd = config.head_dim

    def transform(slices, rank):
        w, s = slices
        kv = rank_kv_head(config, tp_size, rank)
        rows = (kv * hd, (kv + 1) * hd)
        return dequant_fp8_block(w, s, rows=rows).t().to(config.torch_dtype)

    return SafetensorsWeightLoader(transform=transform)


def qkv_proj_loader(config: MiniMaxM2Config, tp_size: int) -> SafetensorsWeightLoader:
    """Return a loader for the fused QKV projection of one rank.

    The mapping gives the slices as ``[wq, sq, wk, sk, wv, sv]``. The result
    has the shape [hidden, q_out + k_out + head_dim]. The columns hold the
    padded Q heads of the rank, then the full K (all KV heads), then the V
    of the KV head of the rank. The NKI QKV kernel uses this weight.

    Example::

        >>> loader = qkv_proj_loader(MiniMaxM2Config(), 64)
    """
    q = q_proj_loader(config, tp_size).transform
    k = full_fp8_loader(config.torch_dtype).transform
    v = kv_head_loader(config, tp_size).transform

    def transform(slices, rank):
        if len(slices) != 6:
            raise ValueError(
                f"QKV loader received {len(slices)} slices. Give the weight and "
                f"the scale of q_proj, k_proj and v_proj, in that order."
            )
        parts = (
            q(slices[0:2], rank),
            k(slices[2:4], rank),
            v(slices[4:6], rank),
        )
        return torch.cat(parts, dim=1)

    return SafetensorsWeightLoader(transform=transform)


def full_fp8_loader(dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Return a loader for a full (replicated) FP8 weight, stored as [in, out].

    The fused QKV loader uses it for the K projection, because the K norm
    needs all KV heads.

    Example::

        >>> loader = full_fp8_loader(torch.bfloat16)
    """

    def transform(slices, rank):
        w, s = slices
        return dequant_fp8_block(w, s).t().to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def q_norm_loader(config: MiniMaxM2Config, tp_size: int) -> SafetensorsWeightLoader:
    """Return a loader for the padded Q norm weight of one rank.

    A zero head gets a zero weight, so its normalized Q is zero.

    Example::

        >>> loader = q_norm_loader(MiniMaxM2Config(), 64)
    """
    hd = config.head_dim

    def transform(slices, rank):
        parts = []
        for head in rank_head_map(config, tp_size, rank):
            if head is None:
                parts.append(torch.zeros(hd))
            else:
                parts.append(slices[0][head * hd : (head + 1) * hd].float())
        return torch.cat(parts, dim=0).to(config.torch_dtype)

    return SafetensorsWeightLoader(transform=transform)


def experts_loader(
    dtype: torch.dtype, transpose: bool = True
) -> SafetensorsWeightLoader:
    """Return a loader that stacks the local experts of one rank.

    The mapping gives the slices as ``[w_0, s_0, w_1, s_1, ...]`` for the
    local experts of the rank. The result has the shape [E_local, in, out].

    Example::

        >>> loader = experts_loader(torch.bfloat16)
    """

    def transform(slices, rank):
        if len(slices) % 2 != 0:
            raise ValueError(
                f"Expert loader received {len(slices)} slices. Give one weight "
                f"and one scale for each local expert."
            )
        mats = []
        for i in range(0, len(slices), 2):
            mat = dequant_fp8_block(slices[i], slices[i + 1])
            mat = mat.t() if transpose else mat
            mats.append(mat.to(dtype))
        return torch.stack(mats, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def gate_up_experts_loader(dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Return a loader that fuses w1 (gate) and w3 (up) of the local experts.

    The mapping gives the slices as ``[w1_0, s1_0, w3_0, s3_0, w1_1, ...]``.
    The result has the shape [E_local, H, 2, I]. Index 0 of dimension 2 is
    the gate and index 1 is the up projection. The NKI MoE kernels use this
    layout.

    Example::

        >>> loader = gate_up_experts_loader(torch.bfloat16)
    """

    def transform(slices, rank):
        if len(slices) % 4 != 0:
            raise ValueError(
                f"Gate-up expert loader received {len(slices)} slices. Give the "
                f"w1 weight, the w1 scale, the w3 weight and the w3 scale for "
                f"each local expert."
            )
        mats = []
        for i in range(0, len(slices), 4):
            gate = dequant_fp8_block(slices[i], slices[i + 1]).t()
            up = dequant_fp8_block(slices[i + 2], slices[i + 3]).t()
            mats.append(torch.stack((gate, up), dim=1).to(dtype))
        return torch.stack(mats, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def gate_up_expert_keys(prefix: str, experts: list[int]) -> list[str]:
    """Return the w1 and w3 weight and scale keys, interleaved per expert.

    Example::

        >>> gate_up_expert_keys("model.layers.0.block_sparse_moe", [4])[2]
        'model.layers.0.block_sparse_moe.experts.4.w3.weight'
    """
    keys = []
    for e in experts:
        keys.extend(expert_keys(prefix, "w1", [e]))
        keys.extend(expert_keys(prefix, "w3", [e]))
    return keys


def expert_keys(prefix: str, proj: str, experts: list[int]) -> list[str]:
    """Return the interleaved weight and scale keys of the given experts.

    Example::

        >>> expert_keys("model.layers.0.block_sparse_moe", "w1", [4])[1]
        'model.layers.0.block_sparse_moe.experts.4.w1.weight_scale_inv'
    """
    keys = []
    for e in experts:
        base = f"{prefix}.experts.{e}.{proj}"
        keys.extend([f"{base}.weight", f"{base}.weight_scale_inv"])
    return keys
