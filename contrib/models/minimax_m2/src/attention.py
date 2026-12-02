# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M2 attention
====================

>>> PARALLELISM: TP with padded Q heads <<<
- Each rank holds ``64 / tp_size`` padded Q head slots and one KV head
  (MiniMax-M2.5 has 64 slots for its 48 Q heads, see :mod:`.config`).
- The Q norm covers all 48 real Q heads. Each rank adds its local sum of
  squares, and an all-reduce gives the full sum.
- The K norm covers all 8 KV heads. Each rank computes the full K (the K
  projection is small and replicated), applies the norm, and keeps its head.
- The O projection gives a partial sum. An all-reduce adds the ranks.
- The hidden state stays replicated (no sequence parallelism).

<-- MODEL-SPECIFIC: full-width QK-norm before RoPE, partial RoPE on 64 of
128 channels, scale ``head_dim ** -0.5``, no biases, no sliding window.

The NKI QKV kernel (``NF.qkv_proj``) computes the fused Q, K and V
projection for prefill and decode. The torch code then applies the
full-width QK norm and the partial RoPE, because the kernel norm covers one
head only. Prefill uses the NKI flash attention (or the segmented attention
for a chunked prefill), then the NKI O projection. Decode uses the NKI
attention_block_tkg kernel (``NF.attention_decode``) for the attention and
the O projection. The torch decode attention runs only when
``_can_use_decode_kernel`` is false.
"""

import torch
import torch.nn.functional as F
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import MiniMaxM2Config, padded_heads_per_rank, rank_kv_head
from .layers import (
    MiniMaxM2RMSNorm,
    apply_partial_rope,
    rms_norm,
    sharded_rms_norm,
)
from .weight_loaders import o_proj_loader, q_norm_loader, qkv_proj_loader


class MiniMaxM2Attention(nn.Module):
    """Attention for one MiniMax-M2 decoder layer.

    Example::

        >>> attn = MiniMaxM2Attention(MiniMaxM2Config(), 0, 64, 0, None)
    """

    def __init__(
        self,
        config: MiniMaxM2Config,
        layer_idx: int,
        tp_size: int,
        rank: int,
        group=None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = group
        self.world_size = tp_size
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.eps = config.rms_norm_eps
        self.scaling = config.head_dim**-0.5
        self.q_width = config.num_attention_heads * config.head_dim
        self.kv_head = rank_kv_head(config, tp_size, rank)
        self.num_heads_per_rank = padded_heads_per_rank(config, tp_size)
        # Each rank holds one KV head. LayerSpec reads this value.
        self.num_key_value_heads_per_rank = 1

        h, hd, dt = config.hidden_size, config.head_dim, self.dtype
        q_out = self.num_heads_per_rank * hd
        k_out = config.num_key_value_heads * hd
        # The column splits of the fused QKV weight: [q | full k | v].
        self.qkv_split = (q_out, q_out + k_out)
        self.qkv_weight = nn.Parameter(torch.empty(h, q_out + k_out + hd, dtype=dt))
        self.o_weight = nn.Parameter(torch.empty(q_out, h, dtype=dt))
        self.q_norm = MiniMaxM2RMSNorm(q_out, self.eps, dt)
        self.k_norm = MiniMaxM2RMSNorm(k_out, self.eps, dt)

        set_weight_loader(self.qkv_weight, qkv_proj_loader(config, tp_size))
        set_weight_loader(self.o_weight, o_proj_loader(config, tp_size))
        set_weight_loader(self.q_norm.weight, q_norm_loader(config, tp_size))

        # KV caches are bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

    @property
    def layer_name(self) -> str:
        return f"layers.{self.layer_idx}.self_attn"

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_group is None or self.world_size == 1:
            return x
        return self.tp_group.all_reduce(x)

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Q [T, Nq, D], K [T, 1, D] and V [T, 1, D] after norm and RoPE.

        The NKI QKV kernel computes the fused projection in the model dtype,
        with no norm and no RoPE. The full-width QK norms and the partial RoPE
        then run in torch, in the same dtype as the HF reference.
        """
        tokens = hidden_states.shape[0]
        hd = self.head_dim
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_weight,
            bias=None,
            d_head=hd,
        ).squeeze(0)
        q, k_all, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
        # <-- MODEL-SPECIFIC: the Q norm covers all 48 real Q heads across the
        # ranks, and the K norm covers all 8 KV heads.
        q = sharded_rms_norm(
            q, self.q_norm.weight, self.eps, self.q_width, self._all_reduce
        )
        k_all = rms_norm(k_all, self.k_norm.weight, self.eps)
        k = k_all[:, self.kv_head * hd : (self.kv_head + 1) * hd]

        cos, sin = position_embeddings
        q = apply_partial_rope(q.view(tokens, self.num_heads_per_rank, hd), cos, sin)
        k = apply_partial_rope(k.reshape(tokens, 1, hd), cos, sin)
        return q, k, v.reshape(tokens, 1, hd)

    def write_kv(self, k: torch.Tensor, v: torch.Tensor, md: dict) -> None:
        """Write the new K and V rows into the paged cache of this rank."""
        block_idx, pos_idx = paged_slot_indices(
            md["slot_mapping"], md["block_size"], self.k_cache.shape[0]
        )
        head_idx = torch.zeros_like(block_idx)
        k_rows = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_rows = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        self.k_cache.index_put_((block_idx, head_idx, pos_idx), k_rows)
        self.v_cache.index_put_((block_idx, head_idx, pos_idx), v_rows)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        md = attn_metadata[self.layer_name]
        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self.project_qkv(hidden_states, position_embeddings)
        if md["max_query_len"] <= md["decode_token_threshold"]:
            out = self._decode(q, k, v, positions, md)
        else:
            self.write_kv(k, v, md)
            out = self._prefill(q, k, v, md)
        return self._all_reduce(out)

    def _prefill(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, md: dict
    ) -> torch.Tensor:
        q = q.transpose(0, 1)  # [Nq, T, D]
        kv_segment_size = md.get("kv_segment_size")
        if kv_segment_size:
            attn = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=md["block_size"],
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )
        else:
            # Native GQA: one KV head serves all Q heads of this rank.
            attn = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(0, 1).transpose(1, 2),
                v.transpose(0, 1),
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )
        out = NF.o_proj(attn.unsqueeze(0), self.o_weight, None)
        return out.squeeze(0)

    def _decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        md: dict,
    ) -> torch.Tensor:
        """Return the decode attention output before the all-reduce.

        The NKI attention_block_tkg kernel runs when ``_can_use_decode_kernel``
        is true. Else the torch attention over the paged cache runs.
        """
        batch = md["block_table_tensor"].shape[0]
        steps = q.shape[0] // batch
        s_ctx = md["max_blocks_per_seq"] * md["block_size"]
        if _can_use_decode_kernel(q, steps, s_ctx):
            out = self._decode_kernel(q, k, v, positions, md, batch, steps, s_ctx)
            self.write_kv(k, v, md)
            return out
        self.write_kv(k, v, md)
        return self._decode_torch(q, positions, md)

    def _decode_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        md: dict,
        batch: int,
        steps: int,
        s_ctx: int,
    ) -> torch.Tensor:
        """Run the attention and the O projection in the NKI decode kernel.

        <-- MODEL-SPECIFIC: the QK norm covers the full width of all heads.
        The kernel norm covers one head only, so the kernel cannot do the
        projection and the norm. The torch code does the projection, the
        norm and the partial RoPE. The kernel gets [q | k | v] as its input,
        with an identity QKV weight. The identity matmul is exact in bf16.

        The prior mask is ``key position < position``. The new K and V come
        from the kernel input, so the cache write can come after the kernel.
        """
        tokens = q.shape[0]
        x = torch.cat(
            (q.reshape(tokens, -1), k.reshape(tokens, -1), v.reshape(tokens, -1)),
            dim=-1,
        )
        # The QKV kernel splits the input width across the logical cores, so
        # pad the width with zeros to a multiple of _QKV_WIDTH_ALIGNMENT. The
        # extra rows of the identity weight are zero. The trace makes the
        # weight a graph constant.
        width = x.shape[-1]
        padded = -(-width // _QKV_WIDTH_ALIGNMENT) * _QKV_WIDTH_ALIGNMENT
        x = F.pad(x, (0, padded - width)).view(batch, steps, padded)
        identity = torch.eye(padded, width, dtype=x.dtype, device=x.device)
        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.reshape(1, batch * steps).to(torch.float32),
            bs=batch,
            q_head=self.num_heads_per_rank,
            s_active=steps,
            s_prior=s_ctx,
            start_pos=None,
            block_len=md["block_size"],
        )
        # The cache holds one KV head on each rank. The kernel needs the 3D
        # cache [num_blocks, block_len, d_head] and a 2D block table.
        out, _, _ = NF.attention_decode(
            X=x,
            rmsnorm_X_enabled=False,
            W_qkv=identity,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            K_cache_transposed=False,
            active_blocks_table=md["block_table_tensor"].to(torch.int32),
            K_cache=self.k_cache.squeeze(1),
            V_cache=self.v_cache.squeeze(1),
            attention_mask=mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            kv_needs_a2a=False,
        )
        return out.reshape(tokens, -1)

    def _decode_torch(self, q: torch.Tensor, positions: torch.Tensor, md: dict):
        """Torch attention over the paged cache. The cache holds the new rows."""
        block_table = md["block_table_tensor"]
        block_size = md["block_size"]
        batch = block_table.shape[0]
        tokens = q.shape[0]
        steps = tokens // batch
        hd = self.head_dim

        table = torch.clamp(block_table.to(torch.long), min=0)
        ctx = table.shape[1] * block_size
        keys = self.k_cache[table][:, :, 0].reshape(batch, ctx, hd)
        values = self.v_cache[table][:, :, 0].reshape(batch, ctx, hd)

        qb = q.view(batch, steps, self.num_heads_per_rank, hd).transpose(1, 2)
        scores = torch.einsum("bhsd,bkd->bhsk", qb.float(), keys.float())
        scores = scores * self.scaling
        key_pos = torch.arange(ctx, device=q.device, dtype=torch.int32)
        q_pos = positions.reshape(batch, steps).to(torch.int32)
        visible = key_pos[None, None, :] <= q_pos[:, :, None]
        min_value = torch.finfo(torch.float32).min
        scores = scores.masked_fill(~visible[:, None], min_value)
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhsk,bkd->bhsd", probs, values.float())
        attn = attn.to(self.dtype).transpose(1, 2).reshape(tokens, -1)
        return attn @ self.o_weight


#: The QKV kernel needs an input width that divides into 128-row tiles for
#: each logical core. 512 covers LNC 1, 2 and 4.
_QKV_WIDTH_ALIGNMENT = 512
#: The decode kernel handles a maximum of 8 new tokens for each sequence.
_MAX_DECODE_STEPS = 8
#: The decode kernels split the context across the logical cores. Each core
#: loads the cache blocks in groups of 128 tokens (p_max). The context length
#: must be a multiple of lnc * p_max. 256 covers LNC 1 and 2.
_CONTEXT_ALIGNMENT = 256


def _can_use_decode_kernel(q: torch.Tensor, steps: int, s_ctx: int) -> bool:
    """Return True if the NKI decode attention kernel can run.

    The torch decode attention runs if one of these conditions is false:

    - ``can_run_kernel(q)``: a Neuron device, or the NKI simulator.
    - ``steps <= 8``: the kernel supports a maximum of 8 new tokens.
    - ``s_ctx % 256 == 0``: at LNC 2, the mask kernel and the attention
      kernel split the context across 2 cores in groups of 128 tokens. A
      different context length fails the kernel validation.

    ``NF.attention_decode`` then checks the kernel shape (the input width
    and the head dimension).

    Example::

        >>> _can_use_decode_kernel(torch.zeros(1, 1, 128), 1, 2048)
        False
    """
    if not can_run_kernel(q):
        return False
    return steps <= _MAX_DECODE_STEPS and s_ctx % _CONTEXT_ALIGNMENT == 0
