# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M3 Norm, RoPE and Attention
===================================

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep for another model.
  # <-- MODEL-SPECIFIC: ...    MiniMax-M3-specific. Change for another model.

The attention uses the plugin's attention ops:

- Prefill: ``NF.qkv_proj`` (fused QKV, pre-RoPE QK norm and RoPE), then
  ``NF.segmented_attention`` or ``NF.flash_attention``, then ``NF.o_proj``.
- Decode: ``NF.attention_decode`` (fused QKV, QK norm, RoPE, paged attention
  and output projection).

<-- MODEL-SPECIFIC: Partial RoPE. MiniMax-M3 rotates only the first
rotary_dim channels of each head. The attention ops rotate all head_dim
channels with the rotate-half layout. The loader thus permutes the Q and K
channels (see ``rope_channel_permutation``). The rotary pairs then sit at
(i, D/2 + i), and the pass-through channels get cos = 1 and sin = 0. QK
RMSNorm does not change under a channel permutation, and q . k does not change
when q and k have the same permutation. V and the output projection are not
permuted. The K cache holds the permuted K.

<-- MODEL-SPECIFIC: The QK norm is Gemma-style, with the scale (1 + weight).
The attention ops multiply by the gamma, so the loader stores (1 + weight).

The checkpoint has a sparse attention indexer. The indexer keeps the top 16
blocks of 128 tokens for each query. For a context of 2048 tokens or less, the
indexer keeps all blocks, and dense causal attention gives the same result.
The attention refuses a larger context.

>>> PARALLELISM: The TP collectives that add the partial outputs of the ranks
(the attention output projection here, the MLP and expert down projections in
moe.py) add them in FP32 and round the sum one time to BF16 (see
``tp_sum_fp32``). <<<
"""

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices, scatter_new_kv
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import MiniMaxM3Config


def tp_sum_fp32(
    tp_group, partial: torch.Tensor, scatter: bool, dtype: torch.dtype
) -> torch.Tensor:
    """Add the TP partial outputs of the ranks in FP32, then round one time.

    >>> PARALLELISM: TP 64 splits each output projection into 64 partial
    sums. HF rounds the full projection output one time. A BF16 collective
    rounds after each partial sum: for the projection shapes of MiniMax-M3 at
    TP 64 (128, 48 and 192 input channels per rank, 6,144 outputs), a CPU
    emulation gives 5.9 times the L2 error of one BF16 matmul. The FP32 sum
    gives 1.0 times for FP32 partials and 1.4 times for BF16 partials. <<<

    Args:
        tp_group: The TP group.
        partial: [T, H] partial output of this rank, BF16 or FP32.
        scatter: Reduce-scatter along dim 0 (the SP layout of a prefill)
            instead of an all-reduce.
        dtype: The dtype of the result.

    Returns:
        The sum over the ranks (all tokens, or the SP chunk of this rank) in
        ``dtype``.
    """
    summed = partial.to(torch.float32)
    if scatter:
        summed = tp_group.reduce_scatter(summed, dim=0)
    else:
        # Use the return value. The collective does not always write the sum
        # in place.
        summed = tp_group.all_reduce(summed)
    return summed.to(dtype)


class MiniMaxM3RMSNorm(nn.Module):
    """<-- MODEL-SPECIFIC: Gemma-style RMSNorm. The scale is (1 + weight)."""

    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        var = x_fp32.pow(2).mean(-1, keepdim=True)
        out = x_fp32 * torch.rsqrt(var + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.to(x.dtype)


def rope_channel_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the channel permutation P for the partial RoPE of one head.

    The permuted head is ``new[j] = orig[P[j]]``. The rotary pair
    (i, rotary_dim / 2 + i) of the original head goes to (i, head_dim / 2 + i).
    The pass-through channels fill the other slots in their original order.

    Example:
        >>> rope_channel_permutation(8, 4).tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    if rotary_dim % 2 != 0 or head_dim % 2 != 0 or rotary_dim > head_dim:
        raise ValueError(
            f"rotary_dim {rotary_dim} and head_dim {head_dim} are not a valid "
            "partial RoPE. Use even values with rotary_dim <= head_dim."
        )
    half, rot_half = head_dim // 2, rotary_dim // 2
    passes = list(range(rotary_dim, head_dim))
    pass_half = half - rot_half
    perm = (
        list(range(rot_half))
        + passes[:pass_half]
        + list(range(rot_half, rotary_dim))
        + passes[pass_half:]
    )
    # The loaders index the host checkpoint tensors with this permutation.
    # The runner builds the model under torch.device("meta"), and a meta
    # index on a host tensor gives uninitialized values without an error.
    # Thus keep the permutation on the host.
    return torch.tensor(perm, dtype=torch.long, device="cpu")


class MiniMaxM3RotaryEmbedding(nn.Module):
    """<-- MODEL-SPECIFIC: Partial RoPE in the permuted channel layout."""

    def __init__(self, config: MiniMaxM3Config):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.rotary_dim = config.rotary_dim
        self.head_dim = config.head_dim

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin with the shape [T, head_dim].

        Each half has rotary_dim / 2 frequencies, then cos = 1 and sin = 0
        for the pass-through channels.
        """
        steps = torch.arange(
            0, self.rotary_dim, 2, dtype=torch.float32, device=positions.device
        )
        inv_freq = 1.0 / (self.rope_theta ** (steps / self.rotary_dim))
        freqs = positions.float()[:, None] * inv_freq[None, :]
        pad = self.head_dim // 2 - freqs.shape[-1]
        ones = torch.ones(
            freqs.shape[0], pad, dtype=torch.float32, device=positions.device
        )
        cos_half = torch.cat((freqs.cos(), ones), dim=-1)
        sin_half = torch.cat((freqs.sin(), torch.zeros_like(ones)), dim=-1)
        cos = torch.cat((cos_half, cos_half), dim=-1)
        sin = torch.cat((sin_half, sin_half), dim=-1)
        return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE to x ([N, T, D]) in the permuted channel layout.

    This is the RoPE that the NF kernels apply. cos and sin have the shape
    [T, D] (see MiniMaxM3RotaryEmbedding).

    Example:
        >>> x = torch.randn(2, 3, 8)
        >>> cos, sin = torch.ones(3, 8), torch.zeros(3, 8)
        >>> torch.equal(apply_rope(x, cos, sin), x)
        True
    """
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.unsqueeze(0) + rotated * sin.unsqueeze(0)


def _qk_column_permutation(
    num_q_heads: int, num_kv_heads: int, head_dim: int, rotary_dim: int
) -> torch.Tensor:
    """Return the column permutation of one fused [q | k | v] QKV shard.

    The result is on the host for each default device (see
    ``rope_channel_permutation``).
    """
    perm = rope_channel_permutation(head_dim, rotary_dim)
    cols = []
    for h in range(num_q_heads + num_kv_heads):
        cols.append(perm + h * head_dim)
    v_start = (num_q_heads + num_kv_heads) * head_dim
    cols.append(torch.arange(v_start, v_start + num_kv_heads * head_dim, device="cpu"))
    return torch.cat(cols)


def _permuted_qkv_loader(
    base: SafetensorsWeightLoader,
    columns: torch.Tensor,
    real_q_size: int,
    pad_q_size: int,
) -> SafetensorsWeightLoader:
    """Permute the Q and K columns of the fused QKV shard of the base loader.

    If pad_q_size > 0, the loader adds pad_q_size zero Q columns after the
    real Q columns of the shard.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        qkv = base.load(slices, rank)
        if pad_q_size:
            zeros = qkv.new_zeros(qkv.shape[0], pad_q_size)
            qkv = torch.cat((qkv[:, :real_q_size], zeros, qkv[:, real_q_size:]), 1)
        return qkv[:, columns]

    return SafetensorsWeightLoader(transform=transform)


def _padded_o_proj_loader(
    base: SafetensorsWeightLoader, pad_rows: int
) -> SafetensorsWeightLoader:
    """Add pad_rows zero rows after the o_proj shard of the base loader."""

    def transform(slices: list, rank: int) -> torch.Tensor:
        out = base.load(slices, rank)
        if pad_rows:
            out = torch.cat((out, out.new_zeros(pad_rows, out.shape[1])), 0)
        return out

    return SafetensorsWeightLoader(transform=transform)


def _qk_gamma_loader(
    head_dim: int, rotary_dim: int, dtype: torch.dtype
) -> SafetensorsWeightLoader:
    """Load (1 + weight) of a Gemma-style QK norm in the permuted layout."""
    perm = rope_channel_permutation(head_dim, rotary_dim)

    def transform(slices: list, rank: int) -> torch.Tensor:
        gamma = 1.0 + slices[0][:].float()
        return gamma[perm].to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def attention_weight_loaders(
    num_real_heads: int,
    num_heads: int,
    num_kv_heads: int,
    num_kv_replicas: int,
    world_size: int,
    head_dim: int,
    rotary_dim: int,
) -> tuple[SafetensorsWeightLoader, SafetensorsWeightLoader]:
    """Return the fused QKV loader and the o_proj loader of one TP rank.

    Each rank holds num_real_heads checkpoint Q heads. The loaders add
    (num_heads - num_real_heads) zero Q heads after them: zero QKV columns
    and zero o_proj rows.

    Example:
        >>> qkv, o_proj = attention_weight_loaders(1, 2, 1, 16, 64, 128, 64)
    """
    real_q_size = num_real_heads * head_dim
    pad_size = (num_heads - num_real_heads) * head_dim
    base = fused_qkv_weight_loader(
        q_size=real_q_size,
        kv_size=num_kv_heads * head_dim,
        shard_dim=1,
        num_shards=world_size,
        is_storage_transposed=True,
        num_kv_replicas=num_kv_replicas,
    )
    columns = _qk_column_permutation(num_heads, num_kv_heads, head_dim, rotary_dim)
    o_base = sharding_weight_loader(
        shard_dim=0,
        shard_size=real_q_size,
        num_shards=world_size,
        is_storage_transposed=True,
    )
    return (
        _permuted_qkv_loader(base, columns, real_q_size, pad_size),
        _padded_o_proj_loader(o_base, pad_size),
    )


class MiniMaxM3Attention(nn.Module):
    """GQA attention with per-head Q/K norm, partial RoPE and a paged cache.

    >>> PARALLELISM: TP <<<
    - Q heads shard across TP. KV heads replicate when TP > num KV heads.
    - A rank with an odd Q head count adds 1 zero Q head (TP 64).
    - Prefill: all-gather the SP input, then reduce-scatter the output in FP32.
    - Decode: all-reduce the output in FP32.
    """

    def __init__(self, config: MiniMaxM3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps
        self.sparse_window = config.sparse_window

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"The TP size {self.world_size} does not divide the "
                f"{self.num_attention_heads} attention heads. Use a TP size "
                "that divides the head count."
            )
        self.num_real_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_kv_heads_per_rank = self.num_key_value_heads // self.world_size
            self.num_kv_replicas = 1

        # >>> PARALLELISM: Even Q head count on each rank <<<
        # The layer gives the attention kernels an even Q head count on each
        # rank. At TP 64, each rank has 1 Q head, so the layer adds 1 zero
        # head. The zero head has zero Q weights and zero o_proj rows. Its
        # query is 0 after the QK norm, and it adds 0 to the output. All
        # kernels see 2 Q heads.
        self.num_pad_heads = self.num_real_heads_per_rank % 2
        if self.num_pad_heads and self.num_kv_heads_per_rank != 1:
            raise ValueError(
                f"TP size {self.world_size} gives an odd Q head count with "
                f"{self.num_kv_heads_per_rank} KV heads on each rank. Use a TP "
                "size that gives an even Q head count, or 1 KV head on each rank."
            )
        self.num_heads_per_rank = self.num_real_heads_per_rank + self.num_pad_heads
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank

        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: (1 + weight) of the per-head Q/K RMSNorm, in the
        # permuted channel layout.
        self.q_norm_gamma = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_gamma = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_cache = None
        self.v_cache = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        qkv_loader, o_proj_loader = attention_weight_loaders(
            num_real_heads=self.num_real_heads_per_rank,
            num_heads=self.num_heads_per_rank,
            num_kv_heads=self.num_kv_heads_per_rank,
            num_kv_replicas=self.num_kv_replicas,
            world_size=self.world_size,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
        )
        set_weight_loader(self.qkv_proj_weight, qkv_loader)
        set_weight_loader(self.o_proj_weight, o_proj_loader)
        gamma = _qk_gamma_loader(self.head_dim, self.rotary_dim, self.dtype)
        set_weight_loader(self.q_norm_gamma, gamma)
        set_weight_loader(self.k_norm_gamma, gamma)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        context = meta["max_blocks_per_seq"] * meta["block_size"]
        if self.sparse_window and context > self.sparse_window:
            raise ValueError(
                f"The KV context {context} is larger than the sparse attention "
                f"window {self.sparse_window}. Set --max-model-len to "
                f"{self.sparse_window} or less."
            )
        if is_prefill:
            # >>> PARALLELISM: All-gather from SP before attention <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(hidden_states, position_embeddings, meta)
        return self.forward_decode(hidden_states, positions, position_embeddings, meta)

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        block_table = meta["block_table_tensor"]
        if block_table.shape[0] != 1:
            raise ValueError(
                f"The prefill batch has {block_table.shape[0]} sequences. "
                "MiniMax-M3 on Neuron prefills 1 sequence in each step, as "
                "the Neuron scheduler schedules it."
            )
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        cos, sin = position_embeddings
        hidden_3d = hidden_states.unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_3d,
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_heads_per_rank,
            num_kv_heads=self.num_kv_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_norm_gamma.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm_gamma.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_heads_per_rank, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads_per_rank, self.head_dim).transpose(0, 1)

        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        self._write_cache(k, v, slot_mapping, block_size)

        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
                # Use the Scalar Engine exp, as Llama3 does. This option has
                # an effect on trn3 only.
                allow_vector_exp=False,
            )
        else:
            k = k.repeat_interleave(self.num_kv_groups, dim=0)
            v = v.repeat_interleave(self.num_kv_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
                allow_vector_exp=False,
            )

        attn_output = attn_output.unsqueeze(0)
        out = NF.o_proj(attn_output, self.o_proj_weight, None).squeeze(0)

        # >>> PARALLELISM: FP32 reduce-scatter to the SP layout <<<
        if self.world_size > 1:
            out = tp_sum_fp32(self.tp_group, out, True, self.dtype)
        return out.contiguous()

    def _write_cache(self, k, v, slot_mapping, block_size) -> None:
        """Write k and v ([Nkv, T, D]) to the paged cache at slot_mapping."""
        # A pad token has the slot -1, and paged_slot_indices sends it to the
        # null block 0. The kernels read block 0 through each unused entry of
        # the block table, and a masked position multiplies V. Write zeros for
        # the pad tokens, so that block 0 holds finite values only.
        real = (slot_mapping >= 0).view(1, -1, 1)
        k = torch.where(real, k, torch.zeros_like(k))
        v = torch.where(real, v, torch.zeros_like(v))
        block_idx, pos_idx = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_kv_heads_per_rank
        head_idx = torch.arange(nkh, dtype=torch.long, device=k.device)
        head_idx = head_idx.repeat_interleave(slot_mapping.shape[0])
        index = (block_idx.repeat(nkh), head_idx, pos_idx.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused decode attention kernel with TP. <<<"""
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        bsz = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        s_decode = tokens // bsz
        if tokens != bsz * s_decode:
            raise ValueError(
                f"The decode token count {tokens} is not a multiple of the batch "
                f"size {bsz}. Check the decode batch of the scheduler."
            )
        s_ctx = meta["max_blocks_per_seq"] * block_size
        nkh = self.num_kv_heads_per_rank
        x = hidden_states.to(self.dtype).view(bsz, s_decode, hidden)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(bsz, s_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half_d].view(bsz, s_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, bsz * s_decode).to(torch.float32),
            bs=bsz,
            q_head=self.num_heads_per_rank,
            s_active=s_decode,
            s_prior=s_ctx,
            start_pos=None,
            block_len=block_size,
            # The mask of the decode kernel folds the KV heads of the cache.
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        table = block_table.to(torch.int32)
        if nkh > 1:
            # GQA keeps the 4D cache and vLLM's shared 2D block table.
            # attention_decode builds the per-head table of the kernel from it.
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            # One KV head: the kernel takes a 3D cache and a 2D block table.
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )

        # <-- MODEL-SPECIFIC: pre-RoPE QK norm with the (1 + weight) gammas.
        output, k_new, v_new = NF.attention_decode(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm_gamma.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm_gamma.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                k_new,
                v_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            k_flat = (
                k_new.permute(1, 2, 0)
                .reshape(bsz, nkh, s_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(nkh, bsz * s_decode, self.head_dim)
            )
            v_flat = v_new.transpose(0, 1).reshape(nkh, -1, self.head_dim)
            self._write_cache(k_flat, v_flat, slot_mapping, block_size)

        # >>> PARALLELISM: FP32 TP all-reduce <<<
        if self.world_size > 1:
            output = tp_sum_fp32(self.tp_group, output, False, self.dtype)
        return output.reshape(tokens, hidden)
