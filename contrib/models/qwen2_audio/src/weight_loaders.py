# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for Qwen2-Audio.

The checkpoint stores q_proj, k_proj and v_proj as separate tensors. The model
keeps one fused QKV parameter for each rank, in the order [Q_rank | K_rank |
V_rank]. These loaders take the head slice of each rank from each tensor.

The Whisper-style encoder has no k_proj bias. The fused encoder bias puts zeros
in the K slot. A zero K bias gives the same result as no K bias.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def text_qkv_bias_loader(q_size: int, kv_size: int) -> SafetensorsWeightLoader:
    """Fuse the per-rank q/k/v biases of the text attention.

    Args:
        q_size: Q width on one rank (heads_per_rank * head_dim).
        kv_size: K and V width on one rank (kv_heads_per_rank * head_dim).
    """

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"The text QKV bias loader got {len(slices)} tensors. Map the "
                "parameter to the q_proj, k_proj and v_proj biases."
            )
        bq, bk, bv = slices[0][:], slices[1][:], slices[2][:]
        return torch.cat(
            [
                bq[rank * q_size : (rank + 1) * q_size],
                bk[rank * kv_size : (rank + 1) * kv_size],
                bv[rank * kv_size : (rank + 1) * kv_size],
            ],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)


def audio_conv_weight_loader() -> SafetensorsWeightLoader:
    """Pack a Conv1d weight ``[out, in, k]`` for an im2col matrix product.

    The result has the shape ``[k * in, out]``. Row ``j * in + c`` holds the
    weight of input channel ``c`` at kernel tap ``j``. This matches the patch
    layout that ``Qwen2AudioEncoder._conv_im2col`` builds.
    """

    def transform(slices, rank):
        del rank
        weight = slices[0][:]
        out_channels, in_channels, kernel_size = weight.shape
        return (
            weight.permute(2, 1, 0)
            .reshape(kernel_size * in_channels, out_channels)
            .contiguous()
        )

    return SafetensorsWeightLoader(transform=transform)


def audio_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the per-rank q/k/v weights of the encoder attention.

    Args:
        num_heads_per_rank: Encoder attention heads on one encoder TP rank.
        head_dim: Encoder head dimension.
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
        )  # [3 * hd, d_model]
        return fused.T.contiguous()  # [d_model, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def audio_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the per-rank q/v biases of the encoder attention with a zero K bias.

    Map the parameter to ``[q_proj.bias, v_proj.bias]``. The checkpoint has no
    ``k_proj.bias``.

    Args:
        num_heads_per_rank: Encoder attention heads on one encoder TP rank.
        head_dim: Encoder head dimension.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        if len(slices) != 2:
            raise ValueError(
                f"The encoder QKV bias loader got {len(slices)} tensors. Map the "
                "parameter to the q_proj and v_proj biases only."
            )
        bq, bv = slices[0][:], slices[1][:]
        bq_r = bq[rank * hd : (rank + 1) * hd]
        return torch.cat(
            [bq_r, torch.zeros_like(bq_r), bv[rank * hd : (rank + 1) * hd]]
        )

    return SafetensorsWeightLoader(transform=transform)
