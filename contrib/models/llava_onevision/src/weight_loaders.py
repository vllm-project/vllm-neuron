# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders of the LLaVA-OneVision language model.

The checkpoint stores FP16 weights. Each loader returns the checkpoint values in
the checkpoint dtype, and the model casts them to BF16 after the load.

The MLP needs a chunked parameter. The NKI MLP prefill kernel keeps the
intermediate tiles of one call in the PSUM banks, so one call takes at most
8 tiles of 512 columns. The loaders split the intermediate dimension of a rank
into equal chunks under this limit, each a multiple of 128 columns, and fill
the pad columns with zeros. A zero pad column of the gate and up projections
gives ``silu(0) * 0 = 0``, and its down projection row is zero, so the pad does
not change the result.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

#: One NKI MLP prefill call takes at most this many intermediate columns:
#: ``_NUM_HW_PSUM_BANKS * _SRC_PROJ_INT_DIM_TILE_SIZE`` (8 * 512) in
#: ``vllm_neuron/functional/mlp.py``.
MAX_MLP_CHUNK = 4096
_CHUNK_ALIGN = 128


def mlp_chunk_layout(intermediate_per_rank: int) -> tuple[int, int]:
    """Return ``(num_chunks, chunk_size)`` of the MLP of one rank.

    Example:
        >>> mlp_chunk_layout(4736)  # the 7B model at TP 4
        (2, 2432)
        >>> mlp_chunk_layout(2048)
        (1, 2048)
    """
    num_chunks = math.ceil(intermediate_per_rank / MAX_MLP_CHUNK)
    chunk = math.ceil(intermediate_per_rank / num_chunks)
    chunk = math.ceil(chunk / _CHUNK_ALIGN) * _CHUNK_ALIGN
    return num_chunks, chunk


def _pad_dim(t: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Zero-pad ``t`` along ``dim`` to ``size``."""
    pad = size - t.shape[dim]
    if pad == 0:
        return t
    widths = [0, 0] * t.dim()
    # F.pad orders the widths from the last dimension to the first.
    widths[2 * (t.dim() - 1 - dim) + 1] = pad
    return F.pad(t, widths)


def chunked_in_proj_loader(
    intermediate_per_rank: int, num_chunks: int, chunk: int
) -> SafetensorsWeightLoader:
    """Load an HF ``[I, H]`` gate or up projection as ``[num_chunks, H, chunk]``.

    Rank ``r`` takes the rows ``[r * I_r, (r + 1) * I_r)`` and zero-pads them to
    ``num_chunks * chunk`` rows.
    """

    def transform(slices, rank):
        w = slices[0][rank * intermediate_per_rank : (rank + 1) * intermediate_per_rank]
        w = _pad_dim(w, 0, num_chunks * chunk)  # [C * chunk, H]
        return w.view(num_chunks, chunk, -1).transpose(1, 2)  # [C, H, chunk]

    return SafetensorsWeightLoader(transform=transform)


def chunked_out_proj_loader(
    intermediate_per_rank: int, num_chunks: int, chunk: int
) -> SafetensorsWeightLoader:
    """Load an HF ``[H, I]`` down projection as ``[num_chunks, chunk, H]``.

    Rank ``r`` takes the columns ``[r * I_r, (r + 1) * I_r)`` and zero-pads them
    to ``num_chunks * chunk`` columns.
    """

    def transform(slices, rank):
        w = slices[0][
            :, rank * intermediate_per_rank : (rank + 1) * intermediate_per_rank
        ]
        w = _pad_dim(w, 1, num_chunks * chunk)  # [H, C * chunk]
        return w.T.contiguous().view(num_chunks, chunk, -1)  # [C, chunk, H]

    return SafetensorsWeightLoader(transform=transform)


def qkv_bias_loader(
    q_size: int, kv_size: int, num_kv_replicas: int
) -> SafetensorsWeightLoader:
    """Load the separate Q, K and V biases of a rank as one ``[q + 2 * kv]`` bias.

    The order and the KV-head selection match ``fused_qkv_weight_loader``: rank
    ``r`` takes the Q rows of rank ``r`` and the KV head group
    ``r // num_kv_replicas``.
    """

    def transform(slices, rank):
        kv_rank = rank // num_kv_replicas
        bq = slices[0][rank * q_size : (rank + 1) * q_size]
        bk = slices[1][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        bv = slices[2][kv_rank * kv_size : (kv_rank + 1) * kv_size]
        return torch.cat([bq, bk, bv], dim=0)

    return SafetensorsWeightLoader(transform=transform)
