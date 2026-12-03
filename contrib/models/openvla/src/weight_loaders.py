# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the OpenVLA vision backbone and projector.

``vis_qkv_weight_loader`` and ``vis_qkv_bias_loader`` are adapted from
``vllm_neuron/model/qwen3_vl/weight_loaders.py`` (vLLM Neuron 0.32.0.1.3.0):
the timm ViT towers store the fused QKV projection in the same
``[Q_all | K_all | V_all]`` layout as the Qwen3-VL vision encoder.
``patch_embed_loader`` and ``transpose_loader`` are specific to this model.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def vis_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Load the fused QKV weight of a vision attention with head sharding.

    The checkpoint weight ``[3 * H, H]`` holds all Q heads, then all K heads,
    then all V heads. Rank ``r`` takes rows ``[r * hd, (r + 1) * hd)`` of each
    of the three parts (``hd = num_heads_per_rank * head_dim``). The result is
    transposed to ``[H, 3 * hd]``, the ``[in, out]`` layout of the parameter.

    Args:
        num_heads_per_rank: The attention heads of one TP rank.
        head_dim: The width of one head.
        vis_hidden_size: The tower width ``H``.

    Example:
        >>> loader = vis_qkv_weight_loader(1, 1, 2)
        >>> w = torch.arange(12.0).reshape(6, 2)
        >>> loader.transform([w], 1).tolist()  # rows 1, 3 and 5
        [[2.0, 6.0, 10.0], [3.0, 7.0, 11.0]]
    """
    hd = num_heads_per_rank * head_dim
    H = vis_hidden_size

    def transform(slices, rank):
        w = slices[0][:]  # [3 * H, H]
        q = w[rank * hd : (rank + 1) * hd]
        k = w[H + rank * hd : H + (rank + 1) * hd]
        v = w[2 * H + rank * hd : 2 * H + (rank + 1) * hd]
        return torch.cat([q, k, v], dim=0).T.contiguous()  # [H, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)


def vis_qkv_bias_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Load the fused QKV bias ``[3 * H]`` of a vision attention.

    The same head sharding as :func:`vis_qkv_weight_loader`.

    Example:
        >>> loader = vis_qkv_bias_loader(1, 1, 2)
        >>> loader.transform([torch.arange(6.0)], 0).tolist()
        [0.0, 2.0, 4.0]
    """
    hd = num_heads_per_rank * head_dim
    H = vis_hidden_size

    def transform(slices, rank):
        b = slices[0][:]  # [3 * H]
        bq = b[rank * hd : (rank + 1) * hd]
        bk = b[H + rank * hd : H + (rank + 1) * hd]
        bv = b[2 * H + rank * hd : 2 * H + (rank + 1) * hd]
        return torch.cat([bq, bk, bv], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def transpose_loader() -> SafetensorsWeightLoader:
    """Load a replicated linear weight ``[out, in]`` as ``[in, out]``.

    Example:
        >>> transpose_loader().transform([torch.zeros(3, 2)], 0).shape
        torch.Size([2, 3])
    """
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].T.contiguous()
    )


def patch_embed_loader() -> SafetensorsWeightLoader:
    """Load a ``Conv2d`` patch embedding ``[D, 3, p, p]`` as a matmul ``[3*p*p, D]``.

    The flattened order of each patch is (channel, row, column), the order of
    ``patchify_pixel_values`` in ``vision_encoder.py``.

    Example:
        >>> patch_embed_loader().transform([torch.zeros(8, 3, 2, 2)], 0).shape
        torch.Size([12, 8])
    """

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
