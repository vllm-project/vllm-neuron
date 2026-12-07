# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.5-Flash attention with a head-wise sigmoid gate.

>>> PARALLELISM <<<
- Heads shard over the ``tp_sub`` ranks of an EP row. Each EP row holds a copy.
- Prefill: all-gather(world) -> local heads -> o_proj -> reduce-scatter(world).
- Decode: local heads -> o_proj -> all-reduce(world).
- o_proj is scaled by 1 / ep_degree at load, so the world sum is correct.

<-- MODEL-SPECIFIC
- Full layers: 64 query heads, partial RoPE (64 of 128 dims), llama3 scaling.
- Sliding layers: 96 query heads, full RoPE, window 512.
- Zero-centered QK norm per head before RoPE.
- Output gate: attn * sigmoid(g_proj(x)) per head, before o_proj.

Partial RoPE: the loader permutes the dims of each Q and K head (and of the
QK norm weights), so that the full-head rotate-half rule with cos 1 and sin 0
on the pass-through dims gives the HF partial RoPE. See
:func:`~layers.rope_head_permutation`. The K cache holds K in that order.

Prefill uses NF.flash_attention, or NF.segmented_attention with a prefix
cache. Decode uses NF.attention_decode without W_out. The attention_block_tkg
kernel then returns the attention output, and the model applies the gate and
o_proj in torch.
"""

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices, scatter_new_kv
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import Step3p5Config
from .layers import (
    ParallelLayout,
    Step3p5RotaryEmbedding,
    apply_rope,
    rope_head_permutation,
    zero_centered_rms_norm,
)
from .weights import (
    fused_qkv_loader,
    head_norm_loader,
    scaled_row_loader,
    sub_sharded_rows_loader,
)


def _fill_unused_blocks(block_table: torch.Tensor) -> torch.Tensor:
    """Replace each -1 entry with the first block of the same row.

    A row with no block uses the null block 0.

    Example:
        >>> _fill_unused_blocks(torch.tensor([[5, 7, -1], [-1, -1, -1]]))
        tensor([[5, 7, 5],
                [0, 0, 0]])
    """
    first = torch.clamp(block_table[:, :1], min=0)
    return torch.where(block_table < 0, first, block_table)


class Step3p5Attention(nn.Module):
    def __init__(self, config: Step3p5Config, layer_idx: int, layout: ParallelLayout):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.layout = layout
        self.tp_group = get_tp_group()
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.sliding_window = (
            config.sliding_window if config.is_sliding(layer_idx) else None
        )

        total_heads = config.num_heads(layer_idx)
        total_kv = config.num_key_value_heads
        tp_sub = layout.tp_sub
        if total_heads % tp_sub or total_kv % tp_sub:
            raise ValueError(
                f"Layer {layer_idx} has {total_heads} query heads and {total_kv} "
                f"KV heads. Both must be divisible by the TP sub-group size "
                f"{tp_sub} (tensor_parallel_size / ep_degree). Change ep_degree."
            )
        self.num_heads = total_heads // tp_sub
        self.num_kv_heads = total_kv // tp_sub
        self.num_groups = self.num_heads // self.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        rotary_dim = config.rotary_dim(layer_idx)
        self.rope_perm = (
            rope_head_permutation(self.head_dim, rotary_dim)
            if rotary_dim < self.head_dim
            else None
        )

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.g_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.num_heads, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        self.q_norm_weight = nn.Parameter(torch.zeros(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.zeros(self.head_dim, dtype=self.dtype))

        self.rotary_emb = Step3p5RotaryEmbedding(
            config.head_dim,
            config.rope_thetas[layer_idx],
            config.partial_rotary_factors[layer_idx],
            config.rope_scaling_for(layer_idx),
        )
        self.k_cache = None
        self.v_cache = None
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        tp_sub = self.layout.tp_sub
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_loader(
                self.num_heads, self.num_kv_heads, self.head_dim, tp_sub, self.rope_perm
            ),
        )
        set_weight_loader(
            self.g_proj_weight, sub_sharded_rows_loader(self.num_heads, tp_sub)
        )
        set_weight_loader(
            self.o_proj_weight, scaled_row_loader(self.q_size, self.layout)
        )
        set_weight_loader(self.q_norm_weight, head_norm_loader(self.rope_perm))
        set_weight_loader(self.k_norm_weight, head_norm_loader(self.rope_perm))

    # -- Shared steps ---------------------------------------------------------

    def _project(self, hidden: torch.Tensor, positions: torch.Tensor):
        """Return q [Nh, T, D] (scaled), k and v [Nkv, T, D], gate [T, Nh]."""
        tokens = hidden.shape[0]
        qkv = NF.qkv_proj(
            hidden=hidden.unsqueeze(0), qkv_weights=self.qkv_proj_weight, bias=None
        ).squeeze(0)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(tokens, self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(tokens, self.num_kv_heads, self.head_dim).transpose(0, 1)
        v = v.reshape(tokens, self.num_kv_heads, self.head_dim).transpose(0, 1)

        # <-- MODEL-SPECIFIC: QK norm before RoPE
        q = zero_centered_rms_norm(q, self.q_norm_weight, self.eps)
        k = zero_centered_rms_norm(k, self.k_norm_weight, self.eps)
        cos, sin = self.rotary_emb(positions, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # The flash kernel needs scale 1.0 with a sliding window, so scale q here.
        q = (q.float() * self.scaling).to(self.dtype)
        gate = torch.sigmoid((hidden @ self.g_proj_weight).float())
        return q, k, v, gate

    def _write_cache(self, k, v, slot_mapping, block_size) -> None:
        """Write k and v [Nkv, T, D] into the paged cache [N, Nkv, B, D]."""
        tokens = slot_mapping.shape[0]
        # A pad slot (-1) goes to the null block. A raw `//` gives block -1.
        block_idx, pos_idx = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        block_idx = block_idx.repeat(self.num_kv_heads)
        pos_idx = pos_idx.repeat(self.num_kv_heads)
        head_idx = torch.arange(
            self.num_kv_heads, dtype=torch.long, device=k.device
        ).repeat_interleave(tokens)
        self.k_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

    def _out_proj(self, attn_tnd: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply the head gate to attn [T, Nh, D], then o_proj. Return [T, H]."""
        gated = (attn_tnd.float() * gate.unsqueeze(-1)).to(self.dtype)
        return gated.reshape(gated.shape[0], self.q_size) @ self.o_proj_weight

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        if is_decode:
            out = self.forward_decode(hidden_states, positions, attn_metadata)
            return self.tp_group.all_reduce(out)
        # >>> PARALLELISM: all-gather the SP chunks before attention <<<
        if self.layout.world > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        out = self.forward_prefill(hidden_states, positions, attn_metadata)
        if self.layout.world > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def forward_prefill(self, hidden, positions, attn_metadata) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        hidden = hidden.to(self.dtype)
        q, k, v, gate = self._project(hidden, positions)
        self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])

        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            # The kernel skips the load of an out-of-range block (-1), so the
            # tile keeps stale SBUF data. P@V then gives 0 * NaN = NaN for a
            # masked position. The null block is also not safe, because each
            # pad token writes its K and V there. Map -1 to the first block
            # of the same row. This forward writes finite data to that block,
            # and the mask gives P = 0 there.
            block_tables = _fill_unused_blocks(meta["block_table_tensor"])
            attn = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_tables,
                prior_tokens=meta.get("cached_seq_len"),
                block_size=meta["block_size"],
                kv_segment_size=kv_segment_size,
                scale=1.0,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
            )  # [Nh, D, T]
        else:
            k = k.repeat_interleave(self.num_groups, dim=0)
            v = v.repeat_interleave(self.num_groups, dim=0)
            attn = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=1.0,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )  # [Nh, D, T]
        return self._out_proj(attn.permute(2, 0, 1), gate)

    def forward_decode(self, hidden, positions, attn_metadata) -> torch.Tensor:
        """Decode with one new token for each sequence. hidden is [B, H].

        NF.attention_decode runs the QKV projection, the QK norm, the RoPE and
        the paged attention in the attention_block_tkg kernel. The kernel
        returns the attention output before o_proj, because the head gate must
        apply between the attention and o_proj.
        """
        meta = attn_metadata[self.layer_name]
        hidden = hidden.to(self.dtype)
        batch = hidden.shape[0]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"][:batch]
        ctx_len = block_table.shape[-1] * block_size
        if ctx_len % 128:
            raise ValueError(
                f"Decode context length {ctx_len} is not a multiple of 128. "
                f"Use a max model length that gives a multiple of 128."
            )

        # The kernel takes the first half of the full-head table,
        # [head_dim / 2, B, 1]. See Step3p5RotaryEmbedding.
        cos, sin = self.rotary_emb(positions, self.dtype)
        half = self.head_dim // 2
        cos = cos[:, :half].view(batch, 1, half).permute(2, 0, 1).contiguous()
        sin = sin[:, :half].view(batch, 1, half).permute(2, 0, 1).contiguous()

        pos_ids = positions.view(1, batch).to(torch.float32)
        start_pos = None
        if self.sliding_window is not None:
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=batch,
            q_head=self.num_heads,
            s_active=1,
            s_prior=ctx_len,
            start_pos=start_pos,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # The kernel can read stale data through a -1 entry, and the mask does
        # not clear a NaN value in P@V. Map -1 to the first block of the row.
        # The mask gives P = 0 for each position after the sequence end. The
        # shared 2D table goes in as is: NF.attention_decode builds the
        # per-head table of the kernel from it.
        block_table = _fill_unused_blocks(block_table).to(torch.int32)
        # <-- MODEL-SPECIFIC: zero-centered QK norm. The kernel multiplies the
        # fp32 normalized value by the gamma, so give it (1 + w) in fp32.
        q_gamma = (1.0 + self.q_norm_weight.float()).view(1, -1)
        k_gamma = (1.0 + self.k_norm_weight.float()).view(1, -1)

        attn, k_new, v_new = NF.attention_decode(
            X=hidden.view(batch, 1, self.hidden_size),
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=q_gamma,
            rmsnorm_QK_pre_rope_W_K=k_gamma,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos,
            sin=sin,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
        )  # attn: [B, Nh, D, 1]

        # The kernel and the torch path give K_new as [D, B, Nkv, 1] or
        # [D, B * Nkv, 1]. Both have the same element order.
        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            k_new.reshape(self.head_dim, batch, self.num_kv_heads, 1),
            v_new.reshape(batch, self.num_kv_heads, 1, self.head_dim),
            meta["slot_mapping"],
            block_size,
            self.num_kv_heads,
            self.head_dim,
        )

        gate = torch.sigmoid((hidden @ self.g_proj_weight).float())
        attn = attn.reshape(batch, self.num_heads, self.head_dim)
        return self._out_proj(attn, gate)
