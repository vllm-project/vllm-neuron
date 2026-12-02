# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Flash attention with a dense position-bias input, adapted from ``vllm_neuron/functional/attention/attention_cte.py``.

Step1 adds a square-root ALiBi bias to the attention scores. The plugin's
``NF.flash_attention`` has no bias argument, but the NKI ``attention_cte``
kernel that it calls has one (``position_bias``). This file adds only the bias
path that Step1 needs, on top of the plugin module:

- ``flash_attention_with_bias``: ``softmax(scale * Q @ K^T + bias) @ V`` with no
  causal mask. The bias holds the ALiBi term and the mask.
- the kernel eligibility rules of the bias path, and a PyTorch fallback for
  the inputs that the kernel path does not take (and for CPU mode).
- the query group packing of the kernel path (``_pack_bias_q_groups``).

The jitted kernel and the kernel limits (``MAX_BS``, ``MAX_SEQLEN`` and
``MAX_HEAD_DIM``) come from the plugin module, so they stay the same as the
plugin's attention path.
"""

import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from torch import Tensor

from vllm_neuron.functional.attention.attention_cte import (
    MAX_BS,
    MAX_HEAD_DIM,
    MAX_SEQLEN,
    jitted_attention_cte,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

# The kernel needs a query length that is a multiple of this value when it
# receives a position bias.
BIAS_Q_TILE = 128


def _can_use_bias_kernel(
    q: Tensor, v: Tensor, position_bias: Tensor, tp_q: bool
) -> bool:
    """Return True if the NKI kernel can take this biased attention call.

    The plugin's rules apply (``can_run_kernel`` and the kernel limits). The
    bias path also needs a 3D bias whose batch, query and key dimensions match
    Q and V, and a query length that is a multiple of ``BIAS_Q_TILE``. The
    query group packing (see ``_pack_bias_q_groups``) multiplies the kernel
    batch by ``seqlen_q / BIAS_Q_TILE``, which must stay within ``MAX_BS``.

    Args:
        q: [B, S_q, D] when tp_q=True, [B, D, S_q] when tp_q=False.
        v: [B_kv, S_k, D].
        position_bias: [B, S_q, S_k].
        tp_q: The query layout flag.

    Returns:
        True when the kernel path applies, False for the PyTorch fallback.

    Example:
        >>> q = torch.empty(6, 64, 256)
        >>> v = torch.empty(6, 256, 64)
        >>> # False in CPU mode, where can_run_kernel is False.
        >>> _can_use_bias_kernel(q, v, torch.empty(6, 256, 256), tp_q=False)
        False
    """
    if not can_run_kernel(v):
        return False

    B, S, D = v.shape
    if B > MAX_BS or S > MAX_SEQLEN or D > MAX_HEAD_DIM:
        return False

    if position_bias.dim() != 3:
        return False
    seqlen_q = q.shape[1] if tp_q else q.shape[2]
    if seqlen_q % BIAS_Q_TILE != 0:
        return False
    if position_bias.shape[0] != q.shape[0]:
        return False
    if position_bias.shape[1] != seqlen_q or position_bias.shape[2] != S:
        return False
    if q.shape[0] * (seqlen_q // BIAS_Q_TILE) > MAX_BS:
        return False
    return True


def _pack_bias_q_groups(
    q: Tensor, position_bias: Tensor, tp_q: bool
) -> tuple[Tensor, Tensor]:
    """Move each 128-row query group to rows 128-255 of a new batch item.

    Each new batch item holds a zero pad group in rows 0-127 (its first query
    tile) and one real query group in rows 128-255. So no real query row is
    in the first query tile of a kernel batch item. The pad rows have a zero Q
    and a zero bias, so their softmax stays finite. ``_unpack_bias_output``
    removes them. This layout doubles the kernel work of the bias path; it is
    the layout that the integration test runs on device, and the kernel with
    real query rows in the first tile is not tested.

    Batch item ``b * G + g`` holds group ``g`` of batch ``b``. The kernel maps
    a Q batch to the KV batch ``b_q // (B_q // B_kv)``, so K and V do not change.

    Args:
        q: [B, S, D] when tp_q=True, [B, D, S] when tp_q=False.
        position_bias: [B, S, S_k].
        tp_q: The query layout flag.

    Returns:
        The packed Q ([B*G, 2*128, D] or [B*G, D, 2*128]) and the packed bias
        ([B*G, 2*128, S_k]), with G = S // 128.

    Example:
        >>> q = torch.randn(3, 64, 256)
        >>> bias = torch.zeros(3, 256, 256)
        >>> q_p, bias_p = _pack_bias_q_groups(q, bias, tp_q=False)
        >>> q_p.shape, bias_p.shape
        (torch.Size([6, 64, 256]), torch.Size([6, 256, 256]))
    """
    bs = q.shape[0]
    tile = BIAS_Q_TILE
    if tp_q:
        seqlen_q, d = q.shape[1], q.shape[2]
        groups = seqlen_q // tile
        q_g = q.reshape(bs, groups, tile, d)
        q_packed = torch.cat([torch.zeros_like(q_g), q_g], dim=2)
        q_packed = q_packed.reshape(bs * groups, 2 * tile, d)
    else:
        d, seqlen_q = q.shape[1], q.shape[2]
        groups = seqlen_q // tile
        q_g = q.reshape(bs, d, groups, tile).permute(0, 2, 1, 3)
        q_packed = torch.cat([torch.zeros_like(q_g), q_g], dim=3)
        q_packed = q_packed.reshape(bs * groups, d, 2 * tile)

    seqlen_k = position_bias.shape[2]
    bias_g = position_bias.reshape(bs, groups, tile, seqlen_k)
    bias_packed = torch.cat([torch.zeros_like(bias_g), bias_g], dim=2)
    bias_packed = bias_packed.reshape(bs * groups, 2 * tile, seqlen_k)
    return q_packed, bias_packed


def _unpack_bias_output(out: Tensor, bs: int, tp_out: bool) -> Tensor:
    """Remove the pad rows that ``_pack_bias_q_groups`` adds.

    Args:
        out: [B*G, D, 2*128] when tp_out=True, [B*G, 2*128, D] when tp_out=False.
        bs: The batch size B of the original Q.
        tp_out: The output layout flag.

    Returns:
        [B, D, G*128] when tp_out=True, [B, G*128, D] when tp_out=False.

    Example:
        >>> out = torch.randn(6, 64, 256)
        >>> _unpack_bias_output(out, bs=3, tp_out=True).shape
        torch.Size([3, 64, 256])
    """
    tile = BIAS_Q_TILE
    groups = out.shape[0] // bs
    if tp_out:
        d = out.shape[1]
        real = out[:, :, tile:].reshape(bs, groups, d, tile)
        return real.permute(0, 2, 1, 3).reshape(bs, d, groups * tile)
    d = out.shape[2]
    real = out[:, tile:, :].reshape(bs, groups, tile, d)
    return real.reshape(bs, groups * tile, d)


def _torch_biased_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
    position_bias: Tensor,
    tp_q: bool,
    tp_out: bool,
) -> Tensor:
    """PyTorch implementation of the bias path of the kernel.

    Computation: ``softmax(scale * Q @ K^T + position_bias) @ V``, with no
    causal mask. The code adds ``position_bias`` ([B, >= S_q, >= S_k]) without
    a scale. The scores, the bias add and the softmax are in FP32, as the
    kernel keeps them (FP32 matmul accumulation and ``softmax_dtype=float32``).
    The attention weights then go back to the input dtype for the product with
    V, as in the plugin's fallback.

    Args:
        q: [B, S_q, D] when tp_q=True, [B, D, S_q] when tp_q=False.
        k: [B_kv, D, S_k].
        v: [B_kv, S_k, D].
        scale: The score scale.
        position_bias: [B, >= S_q, >= S_k].
        tp_q: The query layout flag.
        tp_out: The output layout flag.

    Returns:
        [B, D, S_q] when tp_out=True, [B, S_q, D] when tp_out=False.
    """
    bs = q.shape[0]
    q_for_matmul = q if tp_q else q.transpose(-2, -1)  # [B, S_q, D]
    seqlen_q = q_for_matmul.shape[1]
    seqlen_k = k.shape[2]

    # Handle GQA by expanding K/V
    if k.shape[0] < bs:
        repeat_factor = bs // k.shape[0]
        k = k.repeat_interleave(repeat_factor, dim=0)
        v = v.repeat_interleave(repeat_factor, dim=0)

    scores = torch.matmul(q_for_matmul.float(), k.float()) * scale
    scores = scores + position_bias[:, :seqlen_q, :seqlen_k].float()
    attn_weights = torch.softmax(scores, dim=-1).type_as(q)
    # A row with no visible key has no NaN, because the mask value is finite.
    # Keep the guard of the plugin's fallback anyway.
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
    output = torch.matmul(attn_weights, v)  # [B, S_q, D]
    if tp_out:
        output = output.transpose(-2, -1)  # [B, D, S_q]
    return output


def flash_attention_with_bias(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    position_bias: Tensor,
    scale: float | None = None,
    tp_q: bool = False,
    tp_out: bool = True,
) -> Tensor:
    """Attention with a dense position bias and no causal mask.

    Computes ``softmax(scale * Q @ K^T + position_bias) @ V``. The bias is not
    scaled. A masked score needs a large negative finite bias value: the
    kernel needs finite inputs.

    The kernel path needs a query length that is a multiple of 128 and a bias
    whose shape matches Q and V (see ``_can_use_bias_kernel``). It sends each
    128-row query group after a pad group (see ``_pack_bias_q_groups``), so it
    uses ``batch * seqlen_q / 128`` kernel batch items, and it sends the bias
    in BF16. Other inputs, and CPU mode, use the PyTorch fallback.

    Args:
        q: [B, S_q, D] when tp_q=True, [B, D, S_q] when tp_q=False.
        k: [B_kv, D, S_k]. B must be a multiple of B_kv.
        v: [B_kv, S_k, D].
        position_bias: [B, S_q, S_k].
        scale: The score scale. Default: 1/sqrt(D).
        tp_q: The query layout flag. Default: False.
        tp_out: True gives [B, D, S_q], False gives [B, S_q, D]. Default: True.

    Returns:
        The attention output in the layout of ``tp_out``.

    Example:
        >>> q = torch.randn(8, 64, 128)
        >>> k = torch.randn(8, 64, 128)
        >>> v = torch.randn(8, 128, 64)
        >>> bias = torch.zeros(8, 128, 128)
        >>> flash_attention_with_bias(q, k, v, bias).shape
        torch.Size([8, 64, 128])
    """
    if scale is None:
        scale = 1.0 / (v.shape[2] ** 0.5)

    if not _can_use_bias_kernel(q, v, position_bias, tp_q):
        return _torch_biased_attention(
            q=q,
            k=k,
            v=v,
            scale=scale,
            position_bias=position_bias,
            tp_q=tp_q,
            tp_out=tp_out,
        )

    # Fold the scale into Q and call the kernel with scale=1.0. The kernel
    # computes mask(scale * (Q @ K^T + position_bias)), so with the scale in Q
    # the bias stays unscaled.
    bs = q.shape[0]
    q = q * scale
    # Keep every real query group out of the first query tile of a kernel
    # batch item (see _pack_bias_q_groups).
    q, packed_bias = _pack_bias_q_groups(q, position_bias, tp_q)

    wrapped_attention_cte = wrap_nki(jitted_attention_cte)
    # The same arguments as the plugin's flash_attention call, with no mask,
    # no prefix, no sink, no sliding window, no context parallelism, and the
    # bias.
    out = wrapped_attention_cte[get_logical_nc_config()](
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=False,
        k_prior=None,
        v_prior=None,
        prior_used_len=None,
        sink=None,
        sliding_window=0,
        tp_q=tp_q,
        tp_k=False,
        tp_out=tp_out,
        cache_softmax=False,
        softmax_dtype=torch.float32,
        cp_offset=None,
        global_cp_deg=None,
        cp_strided_q_slicing=False,
        bound_min=None,
        bound_max=None,
        allow_vector_exp=True,
        position_bias=packed_bias.to(torch.bfloat16),
    )
    return _unpack_bias_output(out, bs, tp_out)
