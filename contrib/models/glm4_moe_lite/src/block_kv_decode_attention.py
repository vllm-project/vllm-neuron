# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decode attention on a block KV cache with precomputed Q, K and V.

This helper is part of this contrib model; vLLM Neuron 0.32.0.1.3.0 does not
ship it. ``NF.attention_decode`` fuses the QKV projection into the decode
megakernel. Multi-latent attention with an expanded K/V cache computes Q, K
and V in a different way, so the model uses this function instead. On Neuron
it runs the ``block_kv_decode_attention`` NKI kernel in ``kernels/``, which
calls the nkilib core ``attention_tkg`` kernel (head dim up to 512). Without
the kernel it runs the PyTorch reference of the kernel, in this file.
"""

import torch
from torch import Tensor

from vllm_neuron.model.kv_cache import build_per_head_block_table
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .kernels.block_kv_decode_attention import (
    MAX_D_HEAD,
    P_MAX,
)
from .kernels.block_kv_decode_attention import (
    block_kv_decode_attention as _block_kv_decode_attention_kernel,
)

__all__ = [
    "block_kv_decode_attention",
    "block_kv_decode_attention_kernel_eligibility",
    "block_kv_decode_attention_torch_ref",
]

# attention_tkg is tuned for few active tokens. See its INTENDED USAGE note.
MAX_S_ACTIVE = 7


def block_kv_decode_attention_kernel_eligibility(
    q: Tensor, k_cache: Tensor, block_table: Tensor, s_active: int
) -> tuple[bool, str]:
    """Return whether the NKI kernel accepts the inputs, and the reason.

    Args:
        q: ``[T, H, d]`` query.
        k_cache: ``[NB, H, BL, d]`` paged key cache.
        block_table: ``[B, M]`` block table.
        s_active: Active tokens for each sequence.

    Returns:
        A tuple ``(eligible, reason)``. The reason is ``"eligible"`` or the
        first constraint that the inputs do not meet.

    Example:
        >>> import torch
        >>> ok, reason = block_kv_decode_attention_kernel_eligibility(
        ...     torch.zeros(1, 2, 256), torch.zeros(4, 2, 32, 256),
        ...     torch.zeros(1, 8, dtype=torch.int32), 1)
        >>> ok  # False on CPU without the NKI simulator
        False
    """
    if not can_run_kernel(q):
        return False, "nki_kernels_unavailable"
    tokens, _, d_head = q.shape
    _, _, block_len, _ = k_cache.shape
    if tokens > P_MAX:
        return False, f"tokens={tokens}>{P_MAX}"
    if s_active > MAX_S_ACTIVE:
        return False, f"s_active={s_active}>{MAX_S_ACTIVE}"
    if d_head > P_MAX and (d_head % P_MAX != 0 or d_head > MAX_D_HEAD):
        return False, f"d_head={d_head}"
    if k_cache.dtype != torch.bfloat16:
        return False, f"kv_dtype={k_cache.dtype}"
    if block_table.dtype != torch.int32:
        return False, f"block_table_dtype={block_table.dtype}"
    s_prior = block_table.shape[1] * block_len
    prior_multiple = P_MAX * get_logical_nc_config()
    if s_prior % prior_multiple != 0:
        return False, f"s_prior={s_prior}%{prior_multiple}!=0"
    return True, "eligible"


def block_kv_decode_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    scale: float,
    use_kernel: bool,
) -> Tensor:
    """Run decode attention over the paged cache and the active tokens.

    Each query head has its own K/V head. Prior cache slot ``j`` of a sequence
    is visible when ``j`` is less than the position of the first active token.
    The active tokens attend to each other with a causal mask. The function
    does not write the cache.

    Args:
        q: ``[T, H, d]`` query after RoPE. ``T = B * S`` in ``(b, s)`` order.
        k: ``[T, H, d]`` active key after RoPE.
        v: ``[T, H, d]`` active value.
        k_cache: ``[NB, H, BL, d]`` paged key cache.
        v_cache: ``[NB, H, BL, d]`` paged value cache.
        block_table: ``[B, M]`` int32 block table. -1 marks an inactive block.
        positions: ``[T]`` position of each active token.
        scale: Softmax scale.
        use_kernel: Run the NKI kernel. Get the value from
            :func:`block_kv_decode_attention_kernel_eligibility`. False runs
            the Torch reference of the kernel.

    Returns:
        ``[T, H * d]`` attention output in the dtype of ``q``.

    Example:
        >>> import torch
        >>> torch.manual_seed(42)
        >>> q = torch.randn(1, 2, 8)
        >>> kc = torch.zeros(4, 2, 4, 8)
        >>> bt = torch.tensor([[0, 1]], dtype=torch.int32)
        >>> out = block_kv_decode_attention(
        ...     q, q, q, kc, kc.clone(), bt, torch.tensor([3]), 8**-0.5, False)
        >>> tuple(out.shape)
        (1, 16)
    """
    tokens, n_heads, d_head = q.shape
    batch = block_table.shape[0]
    s_active = tokens // batch
    folded = batch * n_heads

    q_rows = (q * scale).to(q.dtype).reshape(tokens, n_heads * d_head)
    k_rows = k.to(q.dtype).reshape(tokens, n_heads * d_head)
    # [B * S, H, d] -> [B * H, 1, S, d]
    v_folded = (
        v.to(q.dtype)
        .reshape(batch, s_active, n_heads, d_head)
        .permute(0, 2, 1, 3)
        .reshape(folded, 1, s_active, d_head)
        .contiguous()
    )
    table = (
        build_per_head_block_table(block_table.to(torch.int32), n_heads)
        .reshape(folded, block_table.shape[1])
        .contiguous()
    )
    # Prior-token count: the position of the first active token of each sequence.
    first_pos = positions.reshape(batch, s_active)[:, :1].to(torch.float32)
    pos_ids = (
        first_pos.unsqueeze(1)
        .expand(batch, n_heads, s_active)
        .reshape(folded, s_active)
        .contiguous()
    )
    triu = torch.triu(
        torch.ones(s_active, s_active, dtype=torch.float32, device=q.device)
    )
    active_mask = triu[:, None, None, :].expand(s_active, folded, 1, s_active)
    active_mask = active_mask.contiguous()

    if use_kernel:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        wrapped = wrap_nki(_block_kv_decode_attention_kernel)
        out = wrapped[get_logical_nc_config()](
            q_rows,
            k_rows,
            v_folded,
            k_cache,
            v_cache,
            table,
            pos_ids,
            active_mask,
        )
    else:
        out = block_kv_decode_attention_torch_ref(
            q_rows,
            k_rows,
            v_folded,
            k_cache,
            v_cache,
            table,
            pos_ids,
            active_mask,
        )["out"]

    # [B * H, 1, d, S] -> [B, S, H, d] -> [T, H * d]
    return (
        out.reshape(batch, n_heads, d_head, s_active)
        .permute(0, 3, 1, 2)
        .reshape(tokens, n_heads * d_head)
    )


def block_kv_decode_attention_torch_ref(
    q: torch.Tensor,
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    active_blocks_table: torch.Tensor,
    pos_ids: torch.Tensor,
    active_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute the Torch reference for :func:`block_kv_decode_attention`.

    The reference follows the ``attention_tkg`` semantics. It gathers the prior
    from the block table, puts the active K/V in the last S slots, and masks
    prior slot ``j`` when ``j >= pos``. The active mask controls the last S
    slots. Q holds the softmax scale already. The caller keeps
    ``pos + S <= M * BL``, so the active slots never hide a visible prior slot.

    Args:
        q: ``[B * S, H * d]`` scaled query.
        k_active: ``[B * S, H * d]`` active key.
        v_active: ``[B * H, 1, S, d]`` active value.
        k_cache: ``[NB, H, BL, d]`` paged key cache.
        v_cache: ``[NB, H, BL, d]`` paged value cache.
        active_blocks_table: ``[B * H, M]`` int32 pool indices (``block * H + h``).
            A value of -1 marks an inactive block.
        pos_ids: ``[B * H, S]`` count of prior tokens of each query.
        active_mask: ``[S, B * H, 1, S]`` active causal mask (1 is visible).

    Returns:
        A dictionary with the ``"out"`` tensor of shape ``[B * H, 1, d, S]``.

    Example:
        >>> torch.manual_seed(42)
        >>> B, S, H, d, NB, BL, M = 1, 1, 2, 8, 4, 4, 2
        >>> q = torch.randn(B * S, H * d)
        >>> k = torch.randn(B * S, H * d)
        >>> v = torch.randn(B * H, 1, S, d)
        >>> kc = torch.randn(NB, H, BL, d)
        >>> vc = torch.randn(NB, H, BL, d)
        >>> abt = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
        >>> pos = torch.full((B * H, S), 3.0)
        >>> mask = torch.ones(S, B * H, 1, S)
        >>> out = block_kv_decode_attention_torch_ref(q, k, v, kc, vc, abt, pos, mask)
        >>> tuple(out["out"].shape)
        (2, 1, 8, 1)
    """
    tokens, _ = q.shape
    num_blocks, n_heads, block_len, d_head = k_cache.shape
    folded_batch, s_active = pos_ids.shape
    batch = tokens // s_active
    blocks_per_seq = active_blocks_table.shape[1]
    s_prior = blocks_per_seq * block_len
    dtype = q.dtype

    # [B * S, H * d] -> [B * H, S, d] in (b, h) order.
    def _fold(x: torch.Tensor) -> torch.Tensor:
        return (
            x.to(dtype)
            .view(batch, s_active, n_heads, d_head)
            .permute(0, 2, 1, 3)
            .reshape(folded_batch, s_active, d_head)
        )

    q_f = _fold(q)
    k_act = _fold(k_active)
    v_act = v_active.to(dtype).reshape(folded_batch, s_active, d_head)

    pool_k = k_cache.to(dtype).reshape(num_blocks * n_heads, block_len, d_head)
    pool_v = v_cache.to(dtype).reshape(num_blocks * n_heads, block_len, d_head)
    table = active_blocks_table.long()
    valid = (table >= 0).to(dtype)
    table = table.clamp(min=0)
    k_prior = pool_k[table] * valid[..., None, None]  # [B * H, M, BL, d]
    v_prior = pool_v[table] * valid[..., None, None]
    k_prior = k_prior.reshape(folded_batch, s_prior, d_head).clone()
    v_prior = v_prior.reshape(folded_batch, s_prior, d_head).clone()
    k_prior[:, s_prior - s_active :, :] = k_act
    v_prior[:, s_prior - s_active :, :] = v_act

    slot = torch.arange(s_prior, dtype=torch.float32, device=pos_ids.device)
    visible = slot[None, None, :] < pos_ids.float()[:, :, None]  # [B * H, S, S_prior]
    # [S_k, B * H, 1, S_q] -> [B * H, S_q, S_k]
    act = active_mask.float()[:, :, 0, :].permute(1, 2, 0) > 0
    visible[:, :, s_prior - s_active :] = act

    # The matmuls run in the dtype of q and the softmax in FP32, as in the
    # PyTorch fallback of NF.flash_attention.
    scores = torch.matmul(q_f, k_prior.transpose(1, 2))  # [B * H, S, S_prior]
    scores = scores.float().masked_fill(~visible, torch.finfo(torch.float32).min)
    probs = torch.softmax(scores, dim=-1).to(dtype)
    out = torch.matmul(probs, v_prior)  # [B * H, S, d]
    out = out.permute(0, 2, 1).unsqueeze(1)  # [B * H, 1, d, S]
    return {"out": out}
