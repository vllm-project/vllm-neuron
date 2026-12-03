# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the Idefics3 vision encoder.

The checkpoint keeps q_proj, k_proj and v_proj as separate tensors. The vision
attention uses one fused QKV parameter, so these loaders fuse the 3 slices and
shard the heads across the encoder TP ranks.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def vis_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the separate q/k/v weights into the sharded QKV parameter.

    Each checkpoint tensor has the shape ``[H, H]`` (out x in). Rank ``r`` gets
    the rows ``[r*hd:(r+1)*hd]`` of Q, K and V, where
    ``hd = num_heads_per_rank * head_dim``. The result is transposed to
    ``[H, 3*hd]`` for NF.qkv_proj.

    Args:
        num_heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one attention head.

    Returns:
        A SafetensorsWeightLoader that fuses and shards the QKV weight.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        parts = [s[:][rank * hd : (rank + 1) * hd] for s in slices]
        return torch.cat(parts, dim=0).T.contiguous()  # [H, 3*hd]

    return SafetensorsWeightLoader(transform=transform)


def vis_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the separate q/k/v biases into the sharded QKV bias ``[3*hd]``.

    Args:
        num_heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one attention head.

    Returns:
        A SafetensorsWeightLoader that fuses and shards the QKV bias.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        parts = [s[:][rank * hd : (rank + 1) * hd] for s in slices]
        return torch.cat(parts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def patch_embed_weight_loader(padded_patch_dim: int) -> SafetensorsWeightLoader:
    """Convert the Conv2d patch weight into a GEMM weight.

    The checkpoint weight has the shape ``[D, C, P, P]``. The result has the
    shape ``[padded_patch_dim, D]``. The rows follow the ``(c, kh, kw)`` order
    of ``unfold_patches``. The rows after ``C*P*P`` are zero.

    Args:
        padded_patch_dim: Row count of the result. It must be at least C*P*P.

    Returns:
        A SafetensorsWeightLoader for the replicated patch weight.
    """

    def transform(slices, rank):
        w = slices[0][:]
        d = w.shape[0]
        flat = w.reshape(d, -1).T  # [C*P*P, D]
        if flat.shape[0] > padded_patch_dim:
            raise ValueError(
                f"Patch dimension {flat.shape[0]} is larger than the padded "
                f"patch dimension {padded_patch_dim}. Increase the padded size."
            )
        out = torch.zeros(padded_patch_dim, d, dtype=flat.dtype)
        out[: flat.shape[0]] = flat
        return out

    return SafetensorsWeightLoader(transform=transform)


def transpose_weight_loader() -> SafetensorsWeightLoader:
    """Transpose a replicated ``[out, in]`` Linear weight to ``[in, out]``.

    Returns:
        A SafetensorsWeightLoader that gives the transposed weight.
    """

    def transform(slices, rank):
        return slices[0][:].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
