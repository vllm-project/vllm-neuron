# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo-V2 attention for the Neuron native backend.

The attention has these properties:

- Q and K use head dimension 192. V uses head dimension 128.
- RoPE (rotate-half) applies to the first ``rotary_dim`` (64) channels of each
  Q and K head only.
- The values are multiplied by ``attention_value_scale`` (0.707).
- Full layers use 4 KV heads and no sink.
- Sliding layers use 8 KV heads, a 128-token window, and one learned sink
  logit for each query head.

The module uses these NF APIs:

- Prefill: ``NF.qkv_proj``, then RoPE in torch, then ``NF.flash_attention``
  (attention_cte kernel), then ``NF.o_proj``.
- Decode: ``NF.attention_decode`` (attention_block_tkg kernel) with RoPE,
  sinks and a sliding window, then ``NF.o_proj``.

Head layout
-----------
The decode kernel accepts a head dimension of 128 or less, or a multiple of
128. So the fused QKV weight and the KV cache give each Q, K and V head a slot
of ``padded_head_dim`` (256) channels. A channel that no weight row fills is
zero, and a zero channel adds nothing to Q.K or to P.V.

Within a Q or K slot, the weight rows of a head are placed so that one
rotate-half RoPE over the whole 256-channel slot computes the partial RoPE of
the checkpoint (see ``qk_slot_index``): the two rotary halves (head channels
0-31 and 32-63) go to slot channels 0-31 and 128-159, which rotate-half pairs
with each other, and the 128 other channels go to slot channels 32-127 and
160-191. The RoPE tables give the 32 rotary frequencies, then cos 1 and sin 0
for the slot channels that do not rotate (see ``rope_tables``), so those
channels pass through unchanged. Q and K use the same layout, so Q.K is the
same as in the checkpoint layout. The V slot keeps the 128 value channels
first, and the attention output keeps the first ``v_head_dim`` channels.

The module multiplies the attention output by ``attention_value_scale``. This
equals a multiplication of V, because the attention is linear in V.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices

from .config import MiMoV2Config

# The partition count of a NeuronCore. The decode kernel tiles a head
# dimension above this value into tiles of this size.
P_MAX = 128

# The decode context length must be a multiple of this value. The decode mask
# needs a multiple of 128 partitions, and at LNC 2 the kernel can split the
# context over 2 programs.
DECODE_CONTEXT_ALIGN = 2 * 128


def padded_head_dim(head_dim: int) -> int:
    """Return the head dimension that the decode kernel accepts.

    A head dimension of ``P_MAX`` or less is not changed. A larger head
    dimension is rounded up to a multiple of ``P_MAX``.

    Example:
        >>> padded_head_dim(192)
        256
        >>> padded_head_dim(64)
        64
    """
    if head_dim <= P_MAX:
        return head_dim
    return -(-head_dim // P_MAX) * P_MAX


def qk_slot_index(head_dim: int, rotary_dim: int, slot_dim: int) -> torch.Tensor:
    """Return the slot channel of each channel of a Q or K head.

    A rotate-half RoPE over ``slot_dim`` channels pairs slot channel ``c`` with
    ``c + slot_dim // 2``. The partial RoPE of the checkpoint pairs head
    channel ``i`` with ``i + rotary_dim // 2`` for ``i < rotary_dim // 2``.
    So head channel ``i`` goes to slot channel ``i``, and head channel
    ``i + rotary_dim // 2`` goes to slot channel ``i + slot_dim // 2``. The
    other head channels fill the free slot channels in order. The slot
    channels after them stay free (zero).

    Args:
        head_dim: The Q and K head dimension of the checkpoint (192).
        rotary_dim: The rotary channels at the start of each head (64).
        slot_dim: The slot width (``padded_head_dim(head_dim)``, 256).

    Returns:
        A long tensor ``[head_dim]`` with distinct values in ``[0, slot_dim)``.

    Example:
        >>> idx = qk_slot_index(192, 64, 256)
        >>> idx[:2].tolist(), idx[32:34].tolist(), idx[64:66].tolist()
        ([0, 1], [128, 129], [32, 33])
    """
    half = rotary_dim // 2
    slot_half = slot_dim // 2
    if rotary_dim % 2 or half > slot_half or head_dim > slot_dim:
        raise ValueError(
            f"A head of {head_dim} channels with {rotary_dim} rotary channels "
            f"does not fit a {slot_dim}-channel slot."
        )
    free = list(range(half, slot_half)) + list(range(slot_half + half, slot_dim))
    index = (
        list(range(half))
        + list(range(slot_half, slot_half + half))
        + free[: head_dim - rotary_dim]
    )
    return torch.tensor(index, dtype=torch.long)


def pad_decode_block_table(block_table: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pad a decode block table to a context length that the decode path accepts.

    The decode context length is the table width multiplied by the block size.
    The function pads it to a multiple of ``DECODE_CONTEXT_ALIGN`` (256). Each
    new entry is ``-1``, the inactive block. The new positions are after
    ``pos_ids``, so the mask removes them.

    Example:
        >>> t = torch.tensor([[0, 1]], dtype=torch.int32)
        >>> pad_decode_block_table(t, 16).shape
        torch.Size([1, 16])
    """
    tokens = DECODE_CONTEXT_ALIGN
    step = tokens // math.gcd(tokens, block_size)
    width = block_table.shape[-1]
    pad = -width % step
    if pad == 0:
        return block_table
    return F.pad(block_table, (0, pad), value=-1)


def _scatter_head_rows(
    w: torch.Tensor, heads: int, index: torch.Tensor, slot_dim: int
) -> torch.Tensor:
    """Place the rows of each head of ``w`` at ``index`` in a zero slot."""
    w = w.reshape(heads, index.numel(), w.shape[-1])
    out = w.new_zeros(heads, slot_dim, w.shape[-1])
    out[:, index] = w
    return out.reshape(heads * slot_dim, w.shape[-1])


def fuse_qkv_weight(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    rotary_dim: int,
) -> torch.Tensor:
    """Fuse the q/k/v_proj rows of one rank into one slotted QKV weight.

    The result has the shape ``[H, (num_q_heads + 2 * num_kv_heads) * dp]``
    where ``dp = padded_head_dim(head_dim)``. The order is the Q heads, the K
    heads, then the V heads, with one ``dp``-column slot for each head. The Q
    and K rows go to the slot channels of ``qk_slot_index``. The V rows fill
    the first ``v_head_dim`` channels of their slot. The other columns are
    zero.

    Args:
        q_weight: ``[num_q_heads * head_dim, H]``.
        k_weight: ``[num_kv_heads * head_dim, H]``.
        v_weight: ``[num_kv_heads * v_head_dim, H]``.
        rotary_dim: The rotary channels at the start of each Q and K head.

    Example:
        >>> w = fuse_qkv_weight(q, k, v, 1, 1, 192, 128, 64)
        >>> w.shape
        torch.Size([4096, 768])
    """
    dp = padded_head_dim(head_dim)
    qk_index = qk_slot_index(head_dim, rotary_dim, dp)
    v_index = torch.arange(v_head_dim)
    rows = (
        _scatter_head_rows(q_weight, num_q_heads, qk_index, dp),
        _scatter_head_rows(k_weight, num_kv_heads, qk_index, dp),
        _scatter_head_rows(v_weight, num_kv_heads, v_index, dp),
    )
    return torch.cat(rows, dim=0).t().contiguous()


def rope_tables(
    positions: torch.Tensor,
    rotary_dim: int,
    theta: float,
    slot_dim: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the half-width RoPE tables of a slotted Q or K head.

    The first ``rotary_dim // 2`` columns are the cos and sin of the default
    RoPE frequencies, computed in fp32 and rounded to ``dtype``, as in the
    remote code of the checkpoint. The other columns up to ``slot_dim // 2`` are cos 1
    and sin 0, so a rotate-half RoPE over the slot leaves their channels
    unchanged (see ``qk_slot_index``).

    Returns:
        ``(cos, sin)``, each ``[T, slot_dim // 2]`` in ``dtype``.

    Example:
        >>> cos, sin = rope_tables(torch.arange(4), 64, 1e4, 256, torch.bfloat16)
        >>> cos.shape
        torch.Size([4, 128])
    """
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=positions.device)
            / rotary_dim
        )
    )
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    pad = slot_dim // 2 - half
    cos = F.pad(freqs.cos(), (0, pad), value=1.0)
    sin = F.pad(freqs.sin(), (0, pad), value=0.0)
    return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply a rotate-half RoPE over the whole slot of each head.

    Args:
        x: ``[T, heads, slot_dim]``.
        cos: ``[T, slot_dim // 2]`` (``rope_tables``).
        sin: ``[T, slot_dim // 2]``.

    Example:
        >>> apply_rope(torch.zeros(4, 2, 256), cos, sin).shape
        torch.Size([4, 2, 256])
    """
    cos = torch.cat((cos, cos), dim=-1)[:, None, :]
    sin = torch.cat((sin, sin), dim=-1)[:, None, :]
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class MiMoV2Attention(nn.Module):
    """Tensor-parallel MiMo-V2 attention with a paged KV cache.

    Each rank holds ``num_attention_heads / tp_size`` query heads. If the KV
    head count is smaller than ``tp_size``, each rank holds a copy of the one
    KV head that its query heads use.

    Example:
        >>> attn = MiMoV2Attention(cfg, layer_idx=1, tp_size=64)
    """

    def __init__(
        self,
        config: MiMoV2Config,
        layer_idx: int,
        tp_size: int = 1,
        tp_group=None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.v_head_dim = config.v_head_dim
        self.padded_head_dim = padded_head_dim(config.head_dim)
        self.v_scale = config.attention_value_scale
        self.scaling = config.head_dim**-0.5
        self.is_sliding = config.is_sliding(layer_idx)
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.rope_theta = (
            config.swa_rope_theta if self.is_sliding else config.rope_theta
        )
        self.rotary_dim = config.rotary_dim

        n_heads = config.num_attention_heads
        n_kv = config.num_kv_heads(layer_idx)
        self.total_heads = n_heads
        self.total_kv_heads = n_kv
        self.heads_per_rank = n_heads // tp_size
        self.kv_per_rank = max(1, n_kv // tp_size)
        self.q_per_kv = n_heads // n_kv

        dp, dv = self.padded_head_dim, self.v_head_dim
        h, dt = self.hidden_size, self.dtype
        fused = (self.heads_per_rank + 2 * self.kv_per_rank) * dp
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(h, fused, dtype=dt), requires_grad=False
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.heads_per_rank * dv, h, dtype=dt), requires_grad=False
        )
        self.sinks = None
        if self.is_sliding:
            # The checkpoint stores the sinks in bf16. fp32 holds these
            # values exactly; the attention softmax runs in fp32.
            self.sinks = nn.Parameter(
                torch.empty(self.heads_per_rank, dtype=torch.float32),
                requires_grad=False,
            )
        self.k_cache = None
        self.v_cache = None

    def shard_ranges(self, rank: int) -> dict[str, tuple[int, int]]:
        """Return the checkpoint ranges that one rank holds.

        The keys are ``q`` (q_proj rows), ``kv_head`` (first KV head),
        ``heads`` (query heads) and ``o`` (o_proj columns).

        Example:
            >>> attn.shard_ranges(5)["q"]
            (960, 1152)
        """
        h0 = rank * self.heads_per_rank
        h1 = h0 + self.heads_per_rank
        kv0 = h0 // self.q_per_kv
        return {
            "q": (h0 * self.head_dim, h1 * self.head_dim),
            "heads": (h0, h1),
            "kv_head": (kv0, kv0 + self.kv_per_rank),
            "o": (h0 * self.v_head_dim, h1 * self.v_head_dim),
        }

    def _write_cache(self, k, v, slot_mapping, block_size):
        # k, v: [T, kv, dp]. The cache is [blocks, kv, block_size, dp].
        # paged_slot_indices sends a padding slot (-1) to the null block.
        num_blocks = self.k_cache.shape[0]
        blocks, offs = paged_slot_indices(slot_mapping, block_size, num_blocks)
        t = k.shape[0]
        heads = torch.arange(
            self.kv_per_rank, dtype=torch.long, device=k.device
        ).repeat_interleave(t)
        blocks = blocks.repeat(self.kv_per_rank)
        offs = offs.repeat(self.kv_per_rank)
        k_flat = k.transpose(0, 1).reshape(-1, self.padded_head_dim)
        v_flat = v.transpose(0, 1).reshape(-1, self.padded_head_dim)
        self.k_cache.index_put_((blocks, heads, offs), k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_((blocks, heads, offs), v_flat.to(self.v_cache.dtype))

    def _prior_kv(self, meta: dict, kv_segment_size: int) -> dict:
        """Read the cached context of one sequence for a segmented prefill.

        The result holds the ``k_prior``, ``v_prior`` and ``prior_used_len``
        arguments of ``NF.flash_attention``. The slots after the used length
        can hold any value, so the function sets them to zero.
        """
        block_size = meta["block_size"]
        table = meta["block_table_tensor"]
        nblk = min(kv_segment_size // block_size, table.shape[1])
        num_blocks = self.k_cache.shape[0]
        bt = table[0, :nblk].clamp(min=0, max=num_blocks - 1).to(torch.long)
        s_prior = nblk * block_size
        kv, dp = self.kv_per_rank, self.padded_head_dim
        k = self.k_cache[bt].permute(1, 0, 2, 3).reshape(kv, s_prior, dp)
        v = self.v_cache[bt].permute(1, 0, 2, 3).reshape(kv, s_prior, dp)
        used = meta["cached_seq_len"].reshape(1).to(torch.int32)
        valid = torch.arange(s_prior, device=k.device, dtype=torch.int32) < used
        k = torch.where(valid[None, :, None], k, 0)
        v = torch.where(valid[None, :, None], v[..., : self.v_head_dim], 0)
        return {
            "k_prior": k.transpose(1, 2).contiguous(),
            "v_prior": v.contiguous(),
            "prior_used_len": used,
        }

    def _o_proj(self, attn: torch.Tensor) -> torch.Tensor:
        # attn: [B, N, dv, S]. Returns the all-reduced [B * S, H].
        attn = attn * self.v_scale
        out = NF.o_proj(attn, self.o_proj_weight).reshape(-1, self.hidden_size)
        if self.tp_group is not None and self.tp_size > 1:
            out = self.tp_group.all_reduce(out)
        return out

    def _forward_prefill(self, x, rope, meta):
        t = x.shape[0]
        hp, kvp = self.heads_per_rank, self.kv_per_rank
        dp, dv = self.padded_head_dim, self.v_head_dim
        qkv = NF.qkv_proj(
            hidden=x.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            d_head=dp,
            num_q_heads=hp,
            num_kv_heads=kvp,
        ).squeeze(0)
        q, k, v = torch.split(qkv, [hp * dp, kvp * dp, kvp * dp], dim=-1)
        # The fused RoPE of the QKV kernel takes no RoPE tables of this
        # slot layout. RoPE is elementwise, so it runs in torch here.
        cos, sin = rope
        q = apply_rope(q.view(t, hp, dp), cos, sin)
        k = apply_rope(k.view(t, kvp, dp), cos, sin)
        v = v.view(t, kvp, dp)
        self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])

        prior = {}
        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            prior = self._prior_kv(meta, kv_segment_size)
        attn = NF.flash_attention(
            q.permute(1, 2, 0).contiguous(),  # [h, dp, T]
            k.permute(1, 2, 0).contiguous(),  # [kv, dp, T]
            v[..., :dv].transpose(0, 1).contiguous(),  # [kv, T, dv]
            scale=self.scaling,
            sliding_window=self.sliding_window,
            sink=self.sinks.unsqueeze(1) if self.sinks is not None else None,
            tp_q=False,
            tp_out=True,
            **prior,
        )  # [h, dv, T]
        return self._o_proj(attn.unsqueeze(0))

    def _decode_rows(self, x, cos, sin, pos, table, k_cache, v_cache):
        # x: [B, S, H]. cos, sin: [dp // 2, B, S]. pos: [B, S] fp32.
        swa_start = None
        if self.sliding_window is not None:
            swa_start = torch.clamp(pos - self.sliding_window + 1, min=0)
        return NF.attention_decode(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos,
            sin=sin,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=None,
            pos_ids=pos,
            swa_start_pos_ids=swa_start,
            softmax_scale=self.scaling,
            sink=self.sinks.unsqueeze(1) if self.sinks is not None else None,
            # The kernel cannot update a cache with a head dim above P_MAX.
            # The new K and V are written in torch after the call.
            update_cache=False,
            W_out=None,
            attention_dp=1,
        )

    def _forward_decode(self, x, positions, rope, meta):
        # The cache is [blocks, kv, block_size, dp].
        block_table = pad_decode_block_table(
            meta["block_table_tensor"].to(torch.int32), self.k_cache.shape[2]
        )
        b = block_table.shape[0]
        t = x.shape[0]
        s = t // b
        kvp, dp, dv = self.kv_per_rank, self.padded_head_dim, self.v_head_dim
        x = x.view(b, s, self.hidden_size)
        cos, sin = rope
        cos = cos.reshape(b, s, dp // 2).permute(2, 0, 1).contiguous()
        sin = sin.reshape(b, s, dp // 2).permute(2, 0, 1).contiguous()
        pos = positions.view(b, s).to(torch.float32)

        if kvp == 1:
            k_cache = self.k_cache.squeeze(1)
            v_cache = self.v_cache.squeeze(1)
        else:
            # attention_decode converts the shared table to the per-head
            # table of the kernel.
            k_cache, v_cache = self.k_cache, self.v_cache

        # The kernel tiles a head dim above P_MAX only for B * S <= P_MAX.
        # Split a larger batch into row groups that satisfy this limit.
        rows = b if dp <= P_MAX else max(1, P_MAX // s)
        outs, k_news, v_news = [], [], []
        for b0 in range(0, b, rows):
            b1 = min(b, b0 + rows)
            out, k_new, v_new = self._decode_rows(
                x[b0:b1],
                cos[:, b0:b1],
                sin[:, b0:b1],
                pos[b0:b1],
                block_table[b0:b1],
                k_cache,
                v_cache,
            )
            nb = b1 - b0
            outs.append(out[:, :, :dv, :])  # [nb, h, dv, S]
            # k_new: [dp, nb * kv, S]. v_new: [nb, kv, S, dp].
            k_news.append(k_new.permute(1, 2, 0).reshape(nb, kvp, s, dp))
            v_news.append(v_new)
        attn = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
        k_new = k_news[0] if len(k_news) == 1 else torch.cat(k_news, dim=0)
        v_new = v_news[0] if len(v_news) == 1 else torch.cat(v_news, dim=0)

        # [B, kv, S, dp] -> [B * S, kv, dp], in the token order of slot_mapping.
        k_new = k_new.permute(0, 2, 1, 3).reshape(t, kvp, dp)
        v_new = v_new.permute(0, 2, 1, 3).reshape(t, kvp, dp)
        self._write_cache(k_new, v_new, meta["slot_mapping"], meta["block_size"])
        return self._o_proj(attn.contiguous())

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Run attention for prefill or decode tokens.

        A prefill step holds the tokens of one sequence. A decode step holds
        the same number of tokens for each row of the block table. ``rope``
        is the ``rope_tables`` pair of this layer type. The result is the
        all-reduced output in the model dtype.

        Example:
            >>> out = attn(x, positions, rope, attn_metadata, True)
        """
        meta = attn_metadata[self.layer_name]
        if is_prefill:
            return self._forward_prefill(hidden_states, rope, meta)
        return self._forward_decode(hidden_states, positions, rope, meta)
