# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders for the PaddleOCR-VL vision encoder.

The checkpoint keeps separate q, k and v projections with bias, and a Conv2d
patch embedding. The vision encoder uses one fused QKV parameter and a matmul
patch embedding, so these loaders fuse and reshape the checkpoint tensors.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def vis_qkv_bias_loader(
    num_heads_per_rank: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse the separate q, k and v bias vectors of one TP rank.

    Args:
        num_heads_per_rank: The vision heads on each TP rank.
        head_dim: The dimension of one vision head.

    Returns:
        A loader that takes the 3 checkpoint tensors ``[q_bias, k_bias,
        v_bias]`` and gives ``[3 * num_heads_per_rank * head_dim]``.

    Example:
        >>> loader = vis_qkv_bias_loader(num_heads_per_rank=2, head_dim=72)
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        if len(slices) != 3:
            raise ValueError(
                f"vis_qkv_bias_loader got {len(slices)} tensors. Map the "
                "q_proj, k_proj and v_proj biases, in this order."
            )
        return torch.cat([s[rank * hd : (rank + 1) * hd] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def patch_embed_weight_loader() -> SafetensorsWeightLoader:
    """Change the Conv2d patch weight to a matmul weight.

    The checkpoint weight is ``[hidden, C, p, p]``. A Conv2d with
    ``stride == kernel_size`` on one patch is a dot product over ``(C, p, p)``,
    so the parameter is ``[C * p * p, hidden]``.

    Returns:
        A loader that gives ``[C * p * p, hidden]``.

    Example:
        >>> loader = patch_embed_weight_loader()
    """

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
