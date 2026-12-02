# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of NVLM-D that the shared ``vllm_neuron.utils.weight_loader`` lacks.

* ``fused_qkv_bias_loader``: the fused Q, K and V bias of the Qwen2 text
  decoder, adapted from ``vllm_neuron/model/gpt_oss/weight_loaders_bf16.py``
  of vLLM Neuron 0.32.0.1.3.0 (the tensor-parallel case only).
* ``vis_qkv_weight_loader``: the fused QKV weight of the InternViT attention,
  adapted from ``vllm_neuron/model/qwen3_vl/weight_loaders.py`` of vLLM Neuron
  0.32.0.1.3.0.

A contrib model does not import another model's package, so the two loaders
live here.
"""

from __future__ import annotations

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    head_dim: int,
    num_kv_heads: int,
    num_kv_heads_per_rank: int,
    num_kv_replicas: int,
) -> SafetensorsWeightLoader:
    """Load the ``[q | k | v]`` bias of one TP rank from the three checkpoint biases.

    The layout matches ``fused_qkv_weight_loader`` of
    ``vllm_neuron.utils.weight_loader``: rank ``r`` holds the Q heads
    ``[r * q_size, (r + 1) * q_size)``. When the TP degree is at least the KV
    head count, rank ``r`` holds KV head ``r // num_kv_replicas``; otherwise it
    holds ``num_kv_heads_per_rank`` consecutive KV heads.

    Args:
        q_size: Q bias rows of one rank (Q heads per rank x head_dim).
        head_dim: The head size.
        num_kv_heads: KV heads of the model.
        num_kv_heads_per_rank: KV heads of one rank.
        num_kv_replicas: Ranks that hold the same KV head (1 without
            replication).

    Returns:
        A loader for the three checkpoint keys ``q_proj.bias``, ``k_proj.bias``
        and ``v_proj.bias``.

    Example:
        >>> loader = fused_qkv_bias_loader(128, 128, 8, 1, 8)  # TP 64
    """
    kv_size = num_kv_heads_per_rank * head_dim

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 3:
            raise ValueError(
                f"fused_qkv_bias_loader needs the Q, K and V biases, got "
                f"{len(slices)} tensors. Map the parameter to the three keys."
            )
        q_slice, k_slice, v_slice = slices
        q = q_slice[rank * q_size : (rank + 1) * q_size]
        # The same KV rank as fused_qkv_weight_loader.
        kv_rank = rank // num_kv_replicas
        start = kv_rank * kv_size
        if start + kv_size > num_kv_heads * head_dim:
            raise ValueError(
                f"Rank {rank} maps to KV rows [{start}, {start + kv_size}), but "
                f"the model has {num_kv_heads} KV heads of {head_dim}. Check the "
                "TP degree."
            )
        k = k_slice[start : start + kv_size]
        v = v_slice[start : start + kv_size]
        return torch.cat([q, k, v], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def vis_qkv_weight_loader(
    num_heads_per_rank: int,
    head_dim: int,
    vis_hidden_size: int,
) -> SafetensorsWeightLoader:
    """Load the fused QKV weight of the vision attention for one encoder TP rank.

    The checkpoint tensor is ``[3 * H, hidden]`` with the layout
    ``[q | k | v]``, where ``H`` is the padded head dim
    (``num_heads * head_dim``). Rank ``r`` takes rows
    ``[r * hd, (r + 1) * hd)`` of Q, K and V each, where
    ``hd = num_heads_per_rank * head_dim``. The result is transposed to
    ``[hidden, 3 * hd]``, the parameter layout that ``NF.qkv_proj`` reads.

    Args:
        num_heads_per_rank: Attention heads of one encoder TP rank.
        head_dim: The head size.
        vis_hidden_size: ``H``, the padded Q (or K or V) width of all heads.

    Example:
        >>> loader = vis_qkv_weight_loader(4, 128, 4096)  # encoder TP 8
    """
    hd = num_heads_per_rank * head_dim
    H = vis_hidden_size

    def transform(slices, rank):
        w = slices[0][:]  # [3 * H, hidden]
        q = w[rank * hd : (rank + 1) * hd]
        k = w[H + rank * hd : H + (rank + 1) * hd]
        v = w[2 * H + rank * hd : 2 * H + (rank + 1) * hd]
        return torch.cat([q, k, v], dim=0).T.contiguous()  # [hidden, 3 * hd]

    return SafetensorsWeightLoader(transform=transform)
