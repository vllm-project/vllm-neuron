# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash attention: GQA with per-head QK RMSNorm, partial RoPE, head gate.

<-- MODEL-SPECIFIC
- Full layers: 64 query heads, partial RoPE (64 of 128 dims), llama3 scaling.
- Sliding layers: 96 query heads, full RoPE, a 512-token window.
- Zero-centered QK RMSNorm per head before RoPE.
- Output gate: ``attn * sigmoid(g_proj(x))`` per head, before ``o_proj``.

Decode
------
Decode uses the fused ``NF.attention_decode`` kernel (QKV projection, QK
RMSNorm, RoPE and paged attention). The model passes ``1 + w`` in fp32 as the
QK norm gamma and the RoPE tables in the permuted layout (see "Partial RoPE
layout"). The head gate sits between attention and ``o_proj``, so the kernel
returns the attention output without ``W_out``, and the model applies the
gate, ``o_proj`` and the all-reduce. The torch decode path runs only when
``_can_use_attention_block_kernel`` is False (CPU mode).

Prefill
-------
Prefill does the QKV projection, the QK norm and the RoPE in one
``NF.qkv_proj`` call (the ``qkv_cte`` kernel). Then prefill calls
``NF.flash_attention``, or ``NF.segmented_attention`` when segmented prefill
is on. The torch path runs only when ``_can_use_qkv_kernel`` is False (CPU
mode). The kernel loads the QK norm gamma in the activation dtype, so prefill
passes ``1 + w`` in bf16. Decode keeps fp32.

Partial RoPE layout
-------------------
The QKV kernels rotate the dim pairs ``(i, i + d_head / 2)``. The checkpoint
rotates the pairs ``(i, i + rotary_dim / 2)`` of the first ``rotary_dim``
dims. The loader puts the Q and K dims of each head in the
``rope_head_permutation`` order, and ``kernel_rope_tables`` gives cos 1 and
sin 0 to the pass pairs. Q and K use the same order, so the attention scores
do not change. The K cache holds the permuted K. V is not permuted. Both
phases and the torch path use this layout.

Gate and output projection
--------------------------
Both phases compute the gate logits with the ``NF.qkv_proj`` kernel as a plain
projection. The gate weight is ``[H, G]``, where ``G`` is the head count padded
to 128 with zero columns. The model applies ``sigmoid`` to the first ``Nh``
columns and multiplies each head of the attention output by its gate.

The ``NF.o_proj`` kernel then projects the gated output. Its wrapper accepts a
maximum of 17 heads (``MAX_VALIDATED_N_SIZE``), and a sliding layer has 24
heads on each rank. Thus the model splits the heads into equal groups of 17 or
fewer heads, calls ``NF.o_proj`` for each group, and adds the fp32 partials.
The projection is linear, so the sum is equal to one projection of all heads.
"""

import math

import torch
from nkilib.core.utils.common_types import NormType, QKVOutputLayout
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.functional.attention.o_proj import MAX_VALIDATED_N_SIZE
from vllm_neuron.functional.attention.qkv import _can_use_qkv_kernel
from vllm_neuron.model.kv_cache import paged_slot_indices, scatter_new_kv
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

from .config import Step3p7Config
from .layers import (
    ParallelLayout,
    Step3p7RMSNorm,
    apply_partial_rope,
    kernel_rope_tables,
    permuted_fp32_loader,
    rope_head_permutation,
    row_loader,
    transposed_row_loader,
)

# The decode mask kernel needs a prior length that divides by 128 on each
# logical core.
_P_MAX = 128


def _gate_cols(heads: int) -> int:
    """Return the column count of the gate weight: ``heads`` padded to 128."""
    return -(-heads // _P_MAX) * _P_MAX


def _gate_loader(heads: int, sub_rank: int) -> SafetensorsWeightLoader:
    """Load the gate shard of ``sub_rank`` as [H, G] with zero pad columns.

    The checkpoint layout is [heads, H]. The pad columns give a gate logit of
    zero, and the model does not read them.
    """
    inner = row_loader(heads, sub_rank)

    def transform(slices, rank):
        shard = inner.transform(slices, rank)
        out = shard.new_zeros(shard.shape[1], _gate_cols(heads))
        out[:, :heads] = shard.t()
        return out

    return SafetensorsWeightLoader(transform=transform)


def _head_group_size(heads: int) -> int:
    """Return the largest divisor of ``heads`` that ``NF.o_proj`` accepts.

    Example:
        >>> _head_group_size(24)
        12
    """
    for size in range(min(heads, MAX_VALIDATED_N_SIZE), 0, -1):
        if heads % size == 0:
            return size
    return 1


def _qkv_loader(
    q_rows: int, kv_rows: int, sub_rank: int, order: list[int]
) -> SafetensorsWeightLoader:
    """Load the q, k and v shards of ``sub_rank`` as one [H, q + 2 * kv] weight.

    The kernel layout puts the hidden dim first. The rows of each Q and K head
    go in the dim ``order`` of ``rope_head_permutation``. V keeps its order.
    """
    head_dim = len(order)

    def by_head(rows: torch.Tensor) -> torch.Tensor:
        # Make the index at load time, on the device of the rows. The runner
        # builds the model in a meta device context. A meta index on a CPU
        # tensor gives no error, but it returns memory that is not initialized.
        index = torch.tensor(order, dtype=torch.long, device=rows.device)
        heads = rows.reshape(-1, head_dim, rows.shape[-1])
        return heads[:, index].reshape(rows.shape)

    def transform(slices, rank):
        q, k, v = slices
        parts = [
            by_head(q[sub_rank * q_rows : (sub_rank + 1) * q_rows, :]),
            by_head(k[sub_rank * kv_rows : (sub_rank + 1) * kv_rows, :]),
            v[sub_rank * kv_rows : (sub_rank + 1) * kv_rows, :],
        ]
        return torch.cat(parts, dim=0).t().contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _pad_block_table(block_table: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pad the block table so that the prior length divides by the kernel tile.

    The position mask hides the slots of the pad blocks.
    """
    tile = _P_MAX * get_logical_nc_config()
    unit = tile // math.gcd(tile, block_size)
    pad = (-block_table.shape[1]) % unit
    if pad == 0:
        return block_table
    fill = torch.full(
        (block_table.shape[0], pad),
        -1,
        dtype=block_table.dtype,
        device=block_table.device,
    )
    return torch.cat([block_table, fill], dim=1)


def _fill_unused_blocks(block_table: torch.Tensor) -> torch.Tensor:
    """Replace each -1 entry with the first block of the same row.

    The kernels can read stale data through a -1 entry, and the mask does not
    clear a NaN value in P @ V. The first block of a row holds finite values
    of the same sequence, and the mask gives P = 0 there. A row with no block
    uses the null block 0.

    Example:
        >>> _fill_unused_blocks(torch.tensor([[5, 7, -1], [-1, -1, -1]]))
        tensor([[5, 7, 5],
                [0, 0, 0]])
    """
    first = torch.clamp(block_table[:, :1], min=0)
    return torch.where(block_table < 0, first, block_table)


class Step3p7Attention(nn.Module):
    def __init__(self, config: Step3p7Config, layout: ParallelLayout, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_group = get_tp_group()
        self.world_size = layout.world
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        total_heads = config.num_heads_for_layer(layer_idx)
        total_kv = config.num_key_value_heads
        if total_heads % layout.tp_sub or total_kv % layout.tp_sub:
            raise ValueError(
                f"Layer {layer_idx}: {total_heads} heads or {total_kv} KV heads "
                f"do not divide by tp_sub {layout.tp_sub}. Use a smaller tp_sub."
            )
        self.num_heads = total_heads // layout.tp_sub
        self.num_kv_heads = total_kv // layout.tp_sub
        self.groups = self.num_heads // self.num_kv_heads
        self.scaling = float(config.query_pre_attn_scalar) ** -0.5
        self.sliding_window = (
            config.sliding_window if config.is_sliding(layer_idx) else None
        )
        hidden = config.hidden_size
        d = self.head_dim
        sub = layout.sub_rank
        dt = self.dtype
        q_rows, kv_rows = self.num_heads * d, self.num_kv_heads * d
        self.q_size, self.kv_size = q_rows, kv_rows
        # [H, q | k | v]: the layout of the fused decode kernel and of the
        # QKV kernel.
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(hidden, q_rows + 2 * kv_rows, dtype=dt)
        )
        # [H, G]: the layout of the QKV kernel, with zero pad columns.
        self.g_proj_weight = nn.Parameter(
            torch.empty(hidden, _gate_cols(self.num_heads), dtype=dt)
        )
        # [Nh * D, H]: the layout of the o_proj kernel.
        self.o_proj_weight = nn.Parameter(torch.empty(q_rows, hidden, dtype=dt))
        self.rotary_dim = config.rotary_dim(self.layer_type)
        self.rope_order = rope_head_permutation(d, self.rotary_dim)
        self.qkv_proj_weight.weight_loader = _qkv_loader(
            q_rows, kv_rows, sub, self.rope_order
        )
        self.g_proj_weight.weight_loader = _gate_loader(self.num_heads, sub)
        self.o_proj_weight.weight_loader = transposed_row_loader(
            self.num_heads * d, sub, 1.0 / layout.ep_degree, transpose_cols=True
        )
        self.head_group = _head_group_size(self.num_heads)
        self.q_norm = Step3p7RMSNorm(d, config.rms_norm_eps)
        self.k_norm = Step3p7RMSNorm(d, config.rms_norm_eps)
        # The norm weights follow the permuted Q and K dims.
        self.q_norm.weight.weight_loader = permuted_fp32_loader(self.rope_order)
        self.k_norm.weight.weight_loader = permuted_fp32_loader(self.rope_order)
        self.k_cache = None
        self.v_cache = None

    # -- Shared steps -------------------------------------------------------

    def _project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project x [T, H] with the NF.qkv_proj kernel. Return [T, I]."""
        return NF.qkv_proj(hidden=x.unsqueeze(0), qkv_weights=weight).squeeze(0)

    def _project_qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Return q [T, Nh, D], k and v [T, Nkv, D] after the norms and RoPE.

        ``cos`` and ``sin`` are the kernel tables [T, D] of
        ``kernel_rope_tables``. The fused ``qkv_cte`` kernel does the
        projection, the QK norm and the RoPE. The torch path runs only when
        ``_can_use_qkv_kernel`` is False.
        """
        t, d = x.shape[0], self.head_dim
        hidden = x.unsqueeze(0)
        weight = self.qkv_proj_weight
        fused = _can_use_qkv_kernel(
            hidden,
            weight,
            None,
            None,
            d,
            QKVOutputLayout.BSD,
            NormType.NO_NORM,
            None,
            fused_rope=True,
        )
        if fused:
            gamma_q = (1.0 + self.q_norm.weight.float()).to(self.dtype).view(1, -1)
            gamma_k = (1.0 + self.k_norm.weight.float()).to(self.dtype).view(1, -1)
            qkv = NF.qkv_proj(
                hidden=hidden,
                qkv_weights=weight,
                d_head=d,
                cos_cache=cos.unsqueeze(0),
                sin_cache=sin.unsqueeze(0),
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_eps=self.q_norm.eps,
                qk_norm_pre_rope_q_gamma=gamma_q,
                qk_norm_pre_rope_k_gamma=gamma_k,
            ).squeeze(0)
        else:
            qkv = NF.qkv_proj(hidden=hidden, qkv_weights=weight).squeeze(0)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(t, self.num_heads, d)
        k = k.reshape(t, self.num_kv_heads, d)
        v = v.reshape(t, self.num_kv_heads, d)
        if not fused:
            q = apply_partial_rope(self.q_norm(q), cos, sin)
            k = apply_partial_rope(self.k_norm(k), cos, sin)
        return q, k, v

    def _gate_and_project(self, x: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """Gate attn [B, Nh, D, S] per head, then do o_proj and the all-reduce.

        ``x`` is the attention input [B * S, H]. Return [B * S, H].
        """
        batch, heads, d, steps = attn.shape
        logits = self._project(x, self.g_proj_weight)
        gate = torch.sigmoid(logits[:, :heads])
        # [B * S, Nh] -> [B, Nh, 1, S]
        gate = gate.view(batch, steps, heads).permute(0, 2, 1).unsqueeze(2)
        attn = (attn * gate).to(self.dtype)

        size = self.head_group
        rows = size * d
        out = None
        for g in range(heads // size):
            active = attn[:, g * size : (g + 1) * size].contiguous()
            part = NF.o_proj(active, self.o_proj_weight[g * rows : (g + 1) * rows])
            out = part.float() if out is None else out + part.float()
        out = out.to(self.dtype).reshape(batch * steps, self.hidden_size)
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out

    def _write_cache(self, k, v, slot_mapping, block_size):
        """Scatter k and v [T, Nkv, D] into the paged cache [NB, Nkv, BS, D].

        ``paged_slot_indices`` sends a padding slot (-1) to the null block.
        """
        blocks, offsets = paged_slot_indices(
            slot_mapping.to(torch.long), block_size, self.k_cache.shape[0]
        )
        nkv = self.num_kv_heads
        blocks = blocks.repeat(nkv)
        offsets = offsets.repeat(nkv)
        heads = torch.arange(nkv, device=k.device).repeat_interleave(
            slot_mapping.shape[0]
        )
        index = (blocks, heads, offsets)
        k_flat = k.transpose(0, 1).reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.transpose(0, 1).reshape(-1, self.head_dim).to(self.v_cache.dtype)
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    # -- Prefill ------------------------------------------------------------

    def forward_prefill(self, x, rope, attn_metadata):
        meta = attn_metadata[self.layer_name]
        cos, sin = kernel_rope_tables(*rope, self.head_dim)
        q, k, v = self._project_qkv(x, cos, sin)
        self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
        if meta.get("kv_segment_size"):
            attn = NF.segmented_attention(
                q.transpose(0, 1),
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=_fill_unused_blocks(meta["block_table_tensor"]),
                prior_tokens=meta.get("cached_seq_len"),
                block_size=meta["block_size"],
                kv_segment_size=meta["kv_segment_size"],
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
            )
        else:
            k_rep = k.transpose(0, 1).repeat_interleave(self.groups, dim=0)
            v_rep = v.transpose(0, 1).repeat_interleave(self.groups, dim=0)
            attn = NF.flash_attention(
                q.permute(1, 2, 0),
                k_rep.transpose(1, 2),
                v_rep,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )
        # [Nh, D, T] -> [1, Nh, D, T], the BNdS layout of the o_proj kernel.
        attn = attn.unsqueeze(0).to(x.dtype)
        return self._gate_and_project(x, attn)

    # -- Decode -------------------------------------------------------------

    def _decode_positions(self, positions, meta, batch, steps):
        """Return the mask positions [B, S] and the window start (or None).

        A sliding layer with a trimmed block table counts the positions from
        the first block of the table (``swa_kv_pos_offset``).
        """
        pos = positions.view(batch, steps).to(torch.int32)
        if self.sliding_window is None:
            return pos, None
        offset = meta.get("swa_kv_pos_offset")
        if offset is not None:
            offset = offset.view(batch, 1).to(torch.int32)
            pos = torch.clamp(pos - offset, min=0)
        start = torch.clamp(pos - self.sliding_window + 1, min=0)
        return pos, start

    def forward_decode(self, x, positions, rope, attn_metadata):
        meta = attn_metadata[self.layer_name]
        rope = kernel_rope_tables(*rope, self.head_dim)
        block_table = meta["block_table_tensor"]
        batch = block_table.shape[0]
        steps = x.shape[0] // batch
        X = x.view(batch, steps, self.hidden_size)
        table = _pad_block_table(block_table.to(torch.int32), meta["block_size"])
        table = _fill_unused_blocks(table)
        if not _can_use_attention_block_kernel(X, self.v_cache, table):
            return self._forward_decode_torch(x, positions, rope, meta)
        return self._forward_decode_kernel(x, X, positions, rope, meta, table)

    def _forward_decode_kernel(self, x, X, positions, rope, meta, table):
        block_size = meta["block_size"]
        batch, steps = X.shape[0], X.shape[1]
        s_ctx = table.shape[1] * block_size
        cos, sin = rope
        half_rot = cos.shape[-1] // 2

        def kernel_rope(t):
            t = t[:, :half_rot].reshape(batch, steps, half_rot)
            return t.permute(2, 0, 1).contiguous().to(self.dtype)

        pos, start = self._decode_positions(positions, meta, batch, steps)
        # The mask layout follows the KV heads of the cache: the kernel folds
        # them into the batch.
        mask = NF.gen_attention_decode_mask(
            pos_ids=pos.reshape(1, batch * steps).to(torch.float32),
            bs=batch,
            q_head=self.num_heads,
            s_active=steps,
            s_prior=s_ctx,
            start_pos=(
                None
                if start is None
                else start.reshape(1, batch * steps).to(torch.float32)
            ),
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )
        # The kernel loads the gamma into an fp32 tile. Pass (1 + w) in fp32,
        # which is the scale of Step3p7RMSNorm.
        gamma_q = (1.0 + self.q_norm.weight.float()).view(1, -1)
        gamma_k = (1.0 + self.k_norm.weight.float()).view(1, -1)
        # The shared 2D table goes in as is: NF.attention_decode builds the
        # per-head table of the kernel from it.
        out, k_new, v_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.eps,
            rmsnorm_QK_pre_rope_W_Q=gamma_q,
            rmsnorm_QK_pre_rope_W_K=gamma_k,
            rmsnorm_QK_post_rope_enabled=False,
            cos=kernel_rope(cos),
            sin=kernel_rope(sin),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
        )
        d, nkh = self.head_dim, self.num_kv_heads
        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            k_new.reshape(d, batch, nkh, steps),
            v_new.reshape(batch, nkh, steps, d),
            meta["slot_mapping"],
            block_size,
            nkh,
            d,
        )
        # Without W_out the kernel gives [B, Nh, D, S], the BNdS layout of the
        # o_proj kernel.
        return self._gate_and_project(x, out.to(x.dtype))

    # -- Decode: torch path when the kernel cannot run ----------------------

    def _decode_mask(self, positions, meta, batch, steps, ctx_len):
        """Return a bool mask [B, S, L] of the cache slots that each query sees."""
        pos, _ = self._decode_positions(positions, meta, batch, steps)
        pos = pos.to(torch.long)
        j = torch.arange(ctx_len, device=positions.device).view(1, 1, ctx_len)
        mask = j <= pos.unsqueeze(-1)
        if self.sliding_window is not None:
            mask = mask & (j > pos.unsqueeze(-1) - self.sliding_window)
        return mask

    def _gather_cache(self, cache, block_table):
        """Gather the blocks of each sequence: [B, Nkv, L, D]."""
        blocks = cache[block_table.clamp(min=0).to(torch.long)]
        b, nb, nkv, bs, d = blocks.shape
        return blocks.permute(0, 2, 1, 3, 4).reshape(b, nkv, nb * bs, d)

    def _forward_decode_torch(self, x, positions, rope, meta):
        block_table = meta["block_table_tensor"]
        batch = block_table.shape[0]
        steps = x.shape[0] // batch
        cos, sin = rope
        q, k, v = self._project_qkv(x, cos, sin)
        self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
        keys = self._gather_cache(self.k_cache, block_table)
        values = self._gather_cache(self.v_cache, block_table)
        ctx_len = keys.shape[2]
        mask = self._decode_mask(positions, meta, batch, steps, ctx_len)
        # q: [B, Nkv, G*S, D] so that each KV head serves its query group.
        q = q.view(batch, steps, self.num_kv_heads, self.groups, self.head_dim)
        q = q.permute(0, 2, 3, 1, 4)
        q = q.reshape(batch, self.num_kv_heads, -1, self.head_dim)
        scores = torch.matmul(q.float(), keys.float().transpose(-1, -2)) * self.scaling
        mask = mask.unsqueeze(1).repeat(1, 1, self.groups, 1)
        mask = mask.view(batch, 1, self.groups * steps, ctx_len)
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(values.dtype)
        out = torch.matmul(probs, values)
        out = out.view(batch, self.num_kv_heads, self.groups, steps, self.head_dim)
        # [B, Nkv, G, S, D] -> [B, Nh, D, S]
        out = out.permute(0, 1, 2, 4, 3)
        out = out.reshape(batch, self.num_heads, self.head_dim, steps)
        return self._gate_and_project(x, out)
