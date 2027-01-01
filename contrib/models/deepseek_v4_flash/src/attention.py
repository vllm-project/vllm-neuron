# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V4-Flash attention on Neuron.

Each layer is one of three types:

- Sliding attention (ratio 0): one shared K=V head over the last 128 tokens.
- Compressed sparse attention, CSA (ratio 4): sliding attention plus one
  compressed entry for each 4 tokens. Each entry mixes two overlapped windows.
- Heavily compressed attention, HCA (ratio 128): sliding attention plus one
  compressed entry for each 128 tokens.

The CSA indexer selects the top 512 compressed entries. The factory accepts a
maximum model length of 2048 tokens, so a CSA layer has a maximum of 512
entries, and the indexer selects every visible entry. The attention therefore
uses every visible entry and does not run the indexer. This is exact up to
2048 tokens. The checkpoint's indexer weights are not loaded.

KV cache layout (one KV head, head size ``KV_HEAD_SIZE``):

- K row: ``[window kv (512) | compressor kv (1024 or 512) | zeros]``
- V row: ``[compressor gate (1024 or 512) | zeros]``

The window kv is normalized and rotated. The compressor kv and gate are raw
projections. Decode computes the compressed entries again from the cache.

Each projection (``wq_a``, ``wq_b``, ``wkv``, the compressor ``wkv`` and
``wgate``, each group of ``wo_a``, and ``wo_b``) runs in the ``NF.qkv_proj``
kernel through ``dense.project``. The weights use the kernel layout
``[in, out]``. ``NF.o_proj`` accepts a maximum head size of 128, so it cannot
serve the head size of 512.

The cache writes map each slot through ``paged_slot_indices``, so a padding
slot (-1) writes to the null block and not to a live block.
"""

import torch
from torch import nn

from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from . import dense
from .config import DeepseekV4FlashConfig
from .layers import RMSNorm, RotaryTables, apply_rope, unweighted_rms_norm
from .sink_attention import sink_attention
from .weights import (
    AttnLayout,
    cast_loader,
    fp8_full_loader,
    fp8_loader,
    grouped_kernel_layout,
    kernel_layout,
    wo_a_tiles,
    wo_b_tiles,
    wq_b_tiles,
)

KV_HEAD_SIZE = 1536


def _param(*shape: int, dtype: torch.dtype) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


class Compressor(nn.Module):
    """Compress windows of raw kv into normalized, rotated entries."""

    def __init__(self, cfg: DeepseekV4FlashConfig, ratio: int):
        super().__init__()
        self.ratio = ratio
        self.head_dim = cfg.head_dim
        self.width = 2 * cfg.head_dim if ratio == 4 else cfg.head_dim
        dt = cfg.torch_dtype
        # Kernel layout [hidden, width].
        self.wkv_weight = _param(cfg.hidden_size, self.width, dtype=dt)
        self.wgate_weight = _param(cfg.hidden_size, self.width, dtype=dt)
        self.ape = _param(ratio, self.width, dtype=torch.float32)
        self.norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dt)
        for p in (self.wkv_weight, self.wgate_weight):
            set_weight_loader(p, cast_loader(dt, kernel_layout))
        set_weight_loader(self.ape, cast_loader(torch.float32))
        set_weight_loader(self.norm.weight, cast_loader(torch.float32))

    def project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the raw compressor kv and gate ``[T, width]`` of ``x``."""
        return dense.project(x, self.wkv_weight), dense.project(x, self.wgate_weight)

    def forward(
        self, kv: torch.Tensor, gate: torch.Tensor, rope: RotaryTables
    ) -> torch.Tensor:
        """Return entries ``[..., N // ratio, head_dim]`` from ``[..., N, width]``."""
        r, d = self.ratio, self.head_dim
        nw = kv.shape[-2] // r
        kv = kv[..., : nw * r, :].unflatten(-2, (nw, r))
        g = gate[..., : nw * r, :].unflatten(-2, (nw, r)).float() + self.ape.float()
        if r == 4:
            kv, g = self._overlap(kv, g, d)
        w = torch.softmax(g, dim=-2).to(kv.dtype)
        entry = self.norm((kv * w).sum(dim=-2))
        pos = torch.arange(nw, device=kv.device) * r
        cos, sin = rope.cos_sin("compress", pos, kv.dtype)
        return apply_rope(entry, cos, sin)

    @staticmethod
    def _overlap(kv: torch.Tensor, g: torch.Tensor, d: int):
        # Slots [:r] of window w take the first half of window w - 1. Window 0
        # takes zero kv and a gate of -inf, so these slots get zero weight.
        lead = kv.shape[:-3]
        r = kv.shape[-2]
        zero_kv = kv.new_zeros(*lead, 1, r, d)
        ninf = g.new_full((*lead, 1, r, d), float("-inf"))
        prev_kv = torch.cat([zero_kv, kv[..., :-1, :, :d]], dim=-3)
        prev_g = torch.cat([ninf, g[..., :-1, :, :d]], dim=-3)
        new_kv = torch.cat([prev_kv, kv[..., d:]], dim=-2)
        new_g = torch.cat([prev_g, g[..., d:]], dim=-2)
        return new_kv, new_g


class DeepseekV4Attention(nn.Module):
    """Attention of one layer. The output is the rank-local fp32 partial sum.

    The caller sums the partial outputs of all ranks with an all-reduce.

    Example:
        >>> attn = DeepseekV4Attention(cfg, layer_idx=2, rank=0, world_size=64)
        >>> part = attn(x, positions, attn_metadata)  # [T, hidden] fp32
    """

    def __init__(
        self, cfg: DeepseekV4FlashConfig, layer_idx: int, rank: int, world_size: int
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.ratio = cfg.compress_ratios[layer_idx]
        self.head_dim = cfg.head_dim
        self.window = cfg.sliding_window
        self.eps = cfg.rms_norm_eps
        self.scale = cfg.head_dim**-0.5
        self.dtype = cfg.torch_dtype
        self.rope = RotaryTables(cfg)
        self.rope_kind = "main" if self.ratio == 0 else "compress"
        lay = AttnLayout.make(rank, world_size, cfg.num_attention_heads, cfg.o_groups)
        self.layout = lay
        self.n_heads = len(lay.heads)
        self._build_params(cfg, lay)
        self.compressor = Compressor(cfg, self.ratio) if self.ratio else None
        self.k_cache = None
        self.v_cache = None

    def _build_params(self, cfg: DeepseekV4FlashConfig, lay: AttnLayout) -> None:
        dt, d, h = self.dtype, cfg.head_dim, cfg.hidden_size
        n_lg = len(lay.groups)
        # Kernel layouts [in, out]. wo_a holds one [in, out] matrix for each
        # local group.
        self.wq_a_weight = _param(h, cfg.q_lora_rank, dtype=dt)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dt)
        self.wq_b_weight = _param(cfg.q_lora_rank, self.n_heads * d, dtype=dt)
        self.wkv_weight = _param(h, d, dtype=dt)
        self.kv_norm = RMSNorm(d, cfg.rms_norm_eps, dt)
        self.wo_a_weight = _param(
            n_lg, lay.heads_in_group * d, cfg.o_lora_rank, dtype=dt
        )
        self.wo_b_weight = _param(n_lg * cfg.o_lora_rank, h, dtype=dt)
        self.attn_sink = _param(self.n_heads, dtype=torch.float32)

        set_weight_loader(self.wq_a_weight, fp8_full_loader(kernel_layout))
        set_weight_loader(self.wkv_weight, fp8_full_loader(kernel_layout))
        set_weight_loader(
            self.wq_b_weight, fp8_loader(lambda r: wq_b_tiles(lay, d), kernel_layout)
        )
        o_lora = cfg.o_lora_rank
        set_weight_loader(
            self.wo_a_weight,
            fp8_loader(
                lambda r: wo_a_tiles(lay, d, o_lora), grouped_kernel_layout(n_lg)
            ),
        )
        set_weight_loader(
            self.wo_b_weight,
            fp8_loader(lambda r: wo_b_tiles(lay, o_lora), kernel_layout),
        )
        h0, h1 = lay.heads[0], lay.heads[-1] + 1
        set_weight_loader(
            self.attn_sink,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][h0:h1].to(torch.float32)
            ),
        )
        for norm in (self.q_norm, self.kv_norm):
            set_weight_loader(norm.weight, cast_loader(torch.float32))

    # -- Shared steps ---------------------------------------------------------

    def _project(self, x: torch.Tensor, positions: torch.Tensor):
        """Return rotated queries ``[T, H, D]``, window kv ``[T, D]`` and cos/sin."""
        q_res = self.q_norm(dense.project(x, self.wq_a_weight))
        q = dense.project(q_res, self.wq_b_weight)
        q = q.unflatten(-1, (self.n_heads, self.head_dim))
        q = unweighted_rms_norm(q, self.eps)
        cos, sin = self.rope.cos_sin(self.rope_kind, positions, self.dtype)
        q = apply_rope(q, cos.unsqueeze(-2), sin.unsqueeze(-2))
        kv = dense.project(x, self.wkv_weight)
        kv = apply_rope(self.kv_norm(kv), cos, sin)
        return q, kv, cos, sin

    def _cache_rows(self, kv, ckv, cgate) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the K row and the V row ``[T, KV_HEAD_SIZE]`` in the cache dtype."""
        k_row = [kv] if ckv is None else [kv, ckv]
        v_row = [] if cgate is None else [cgate]
        k_row = self._pad_row(torch.cat(k_row, dim=-1))
        v_row = self._pad_row(torch.cat(v_row, dim=-1) if v_row else kv[:, :0])
        return k_row.to(self.k_cache.dtype), v_row.to(self.v_cache.dtype)

    def _write_cache(self, k_row, v_row, attn_meta) -> None:
        slots = attn_meta["slot_mapping"]
        bs = attn_meta["block_size"]
        n = slots.shape[0]
        blocks, offs = paged_slot_indices(slots, bs, self.k_cache.shape[0])
        blocks, offs = blocks.long(), offs.long()
        head = torch.zeros(n, dtype=torch.long, device=k_row.device)
        self.k_cache.index_put_((blocks, head, offs), k_row)
        self.v_cache.index_put_((blocks, head, offs), v_row)

    @staticmethod
    def _pad_row(row: torch.Tensor) -> torch.Tensor:
        pad = KV_HEAD_SIZE - row.shape[-1]
        return torch.cat([row, row.new_zeros(row.shape[0], pad)], dim=-1)

    def _attend(self, q, keys, allowed, sink) -> torch.Tensor:
        """Attend with ``q [N, H, D]``, ``keys [K, D] or [N, K, D]``.

        ``allowed [N, K]`` holds the visible keys of each of the ``N`` queries.
        On a Neuron device the NKI sink attention kernel computes the result.
        """
        return sink_attention(q, keys, allowed, sink, self.scale)

    def _output(self, o: torch.Tensor, cos, sin) -> torch.Tensor:
        """Undo the rotation of the output and apply the grouped projection."""
        o = apply_rope(o, cos.unsqueeze(-2), -sin.unsqueeze(-2))
        n_lg = len(self.layout.groups)
        o = o.reshape(o.shape[0], n_lg, -1)
        # One kernel call for each local group. At TP 64 a rank holds one
        # head of one group, so the model makes one call.
        parts = [
            dense.project(o[:, g].contiguous(), self.wo_a_weight[g])
            for g in range(n_lg)
        ]
        ya = parts[0] if n_lg == 1 else torch.cat(parts, dim=-1)
        return dense.project(ya, self.wo_b_weight).float()

    # -- Forward --------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, attn_metadata: dict
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        if meta.get("kv_segment_size"):
            raise ValueError(
                "DeepSeek-V4-Flash does not support segmented prefill. Disable "
                "chunked prefill and prefix caching."
            )
        if meta["max_query_len"] > meta["decode_token_threshold"]:
            return self.forward_prefill(x, positions, meta)
        return self.forward_decode(x, positions, meta)

    def forward_prefill(self, x, positions, meta) -> torch.Tensor:
        """Prefill of one sequence that starts at position 0."""
        if meta["block_table_tensor"].shape[0] != 1:
            raise ValueError(
                "DeepSeek-V4-Flash prefill accepts one sequence for each step. "
                "Set --max-num-seqs 1, or disable chunked prefill."
            )
        q, kv, cos, sin = self._project(x, positions)
        T = x.shape[0]
        idx = torch.arange(T, device=x.device)
        diff = idx.view(-1, 1) - idx.view(1, -1)
        allowed = (diff >= 0) & (diff < self.window)
        keys = kv
        ckv = cgate = None
        if self.compressor is not None:
            ckv, cgate = self.compressor.project(x)
            entries = self.compressor(ckv, cgate, self.rope)
            nw = entries.shape[0]
            vis = torch.arange(nw, device=x.device).view(1, -1) < (
                (idx.view(-1, 1) + 1) // self.ratio
            )
            keys = torch.cat([kv, entries], dim=0)
            allowed = torch.cat([allowed, vis], dim=-1)
        self._write_cache(*self._cache_rows(kv, ckv, cgate), meta)
        o = self._attend(q, keys, allowed, self.attn_sink)
        return self._output(o, cos, sin)

    def forward_decode(self, x, positions, meta) -> torch.Tensor:
        """Decode of one token for each sequence of the batch."""
        q, kv, cos, sin = self._project(x, positions)
        ckv = cgate = None
        if self.compressor is not None:
            ckv, cgate = self.compressor.project(x)
        k_row, v_row = self._cache_rows(kv, ckv, cgate)

        # Read the cache before the write, and put the new rows into the
        # gathered copy. A read after the write would make the graph read the
        # scatter result of the full KV cache in each layer. The result is the
        # same.
        k_all, v_all, valid = self._gather(meta, positions, k_row, v_row)
        self._write_cache(k_row, v_row, meta)
        pos = positions.long().view(-1, 1)
        j = torch.arange(k_all.shape[1], device=x.device).view(1, -1)
        allowed = valid & (j > pos - self.window)
        keys = k_all[..., : self.head_dim]
        if self.compressor is not None:
            entries = self.compressor(k_all[..., self.head_dim :], v_all, self.rope)
            nw = entries.shape[1]
            w_idx = torch.arange(nw, device=x.device).view(1, -1)
            vis = w_idx < (pos + 1) // self.ratio
            keys = torch.cat([keys, entries], dim=1)
            allowed = torch.cat([allowed, vis], dim=-1)
        o = self._attend(q, keys, allowed, self.attn_sink)
        return self._output(o, cos, sin)

    def _gather(self, meta, positions, k_row, v_row):
        """Gather the cache rows of each sequence and zero rows after its position.

        The row at the position of each sequence is ``k_row`` and ``v_row``,
        the rows that this step writes to the cache.

        Gather only the columns that this layer reads. The K row gives the
        window kv and the compressor kv. The V row gives the compressor gate. A
        sliding layer reads no V row, so ``v_all`` is ``None``. The full rows
        would make the decode graph larger.
        """
        k_cols, v_cols = self.head_dim, 0
        if self.compressor is not None:
            k_cols += self.compressor.width
            v_cols = self.compressor.width
        table = meta["block_table_tensor"].long()
        onehot = self._block_onehot(table, self.k_cache)
        k_all = self._read_blocks(self.k_cache, onehot, k_cols)
        j = torch.arange(k_all.shape[1], device=k_all.device).view(1, -1)
        pos = positions.long().view(-1, 1)
        cur = (j == pos).unsqueeze(-1)
        valid = j <= pos
        zero = k_all.new_zeros(())
        k_all = torch.where(cur, k_row[:, :k_cols].unsqueeze(1), k_all)
        k_all = torch.where(valid.unsqueeze(-1), k_all, zero)
        v_all = None
        if v_cols:
            v_all = self._read_blocks(self.v_cache, onehot, v_cols)
            v_all = torch.where(cur, v_row[:, :v_cols].unsqueeze(1), v_all)
            v_all = torch.where(valid.unsqueeze(-1), v_all, zero)
        return k_all, v_all, valid

    @staticmethod
    def _block_onehot(table: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
        """Return ``[B, W, num_blocks]`` with 1 at the block of each table entry.

        A table entry outside ``[0, num_blocks)`` gives a row of zeros. Such an
        entry is a pad after the last block, and the caller sets its rows to
        zero.
        """
        blocks = torch.arange(cache.shape[0], device=table.device)
        return (table.unsqueeze(-1) == blocks).to(cache.dtype)

    @staticmethod
    def _read_blocks(
        cache: torch.Tensor, onehot: torch.Tensor, cols: int
    ) -> torch.Tensor:
        """Read the first ``cols`` columns of the table blocks as ``[B, W * bs, cols]``.

        Use a one-hot matmul, not an index gather, which keeps the decode graph
        of the 43 layers small. The result is exact: each output is one cache
        value plus a sum of zeros in fp32. The runner fills the cache with
        zeros at allocation, and each write is finite, so no product is NaN.
        The cost grows with the number of cache blocks, so the README sets
        ``--num-gpu-blocks-override``.
        """
        nb, bs = cache.shape[0], cache.shape[-2]
        flat = cache[..., :cols].reshape(nb, bs * cols)
        rows = torch.matmul(onehot, flat)
        return rows.reshape(onehot.shape[0], -1, cols)
