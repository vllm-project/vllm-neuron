# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the LLaVA-NeXT CLIP vision tower.

The checkpoint stores q_proj, k_proj and v_proj separately. The loaders fuse
them into one ``[hidden, 3 * heads_per_rank * head_dim]`` parameter with
per-rank head sharding. The patch embedding loader packs the convolution
weight for one matrix multiplication.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def patch_embedding_weight_loader() -> SafetensorsWeightLoader:
    """Pack the ``[D, C, P, P]`` patch convolution weight as ``[C * P * P, D]``.

    The row order is ``(channel, kernel_row, kernel_col)``. The encoder builds
    the patches in the same order.
    """

    def transform(slices, rank):
        del rank
        weight = slices[0][:]
        out_channels = weight.shape[0]
        return weight.reshape(out_channels, -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def vision_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the q/k/v weights into the sharded ``[hidden, 3 * hd]`` parameter.

    Args:
        num_heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one attention head.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        q, k, v = slices[0][:], slices[1][:], slices[2][:]
        fused = torch.cat(
            [
                q[rank * hd : (rank + 1) * hd],
                k[rank * hd : (rank + 1) * hd],
                v[rank * hd : (rank + 1) * hd],
            ],
            dim=0,
        )  # [3 * hd, hidden]
        return fused.T.contiguous()  # [hidden, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def vision_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the q/k/v biases into the sharded ``[3 * hd]`` parameter.

    Args:
        num_heads_per_rank: Attention heads on each encoder TP rank.
        head_dim: Dimension of one attention head.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        bq, bk, bv = slices[0][:], slices[1][:], slices[2][:]
        return torch.cat(
            [
                bq[rank * hd : (rank + 1) * hd],
                bk[rank * hd : (rank + 1) * hd],
                bv[rank * hd : (rank + 1) * hd],
            ],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)
