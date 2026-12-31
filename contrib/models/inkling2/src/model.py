# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini (text, BF16 experts dequantized at load) for vLLM Neuron: the looped decoder on one trn2.3xlarge.

The arithmetic is ``ops.py`` (checked against Hugging Face, ``test/unit``); this module holds one tensor-parallel
rank's weights (``weights.py``), the caches and the vLLM plumbing.

Caches. Every layer visit has its own cache layer: 24 layers plus the 12 loop-core layers twice more, 48 in all
(``Inkling2Config.cache_layers``), each one KV head of 128 a rank. All are declared as full-attention layers of one
cache group, so they share the block table. The 20 sliding-window layers read only the blocks that cover their window
(``ops.window_blocks``) and the attention mask drops the rest; their cache layers still hold the whole context. The
short convolutions' input windows (3 tokens per convolution, 4 convolutions per cache layer) are an extra KV layer,
``state.conv``, addressed by each request's first block and read and written as one block row a request: with the
prefix cache off (``factory.py``) no two live requests share a first block.

A prefill step is one request's chunk; a decode step is one token per row.
"""

from __future__ import annotations

import logging
import os

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, RecurrentLayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, pad_to_shape, set_weight_loader

from . import ops
from . import weights as W
from .config import Inkling2Config

logger = logging.getLogger(__name__)

DTYPE = torch.bfloat16
F32 = torch.float32



def _nki(kernel):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    return wrap_nki(kernel)[get_logical_nc_config()]


def merge_image_rows(h: torch.Tensor, encoder_buffer: torch.Tensor, encoder_slots: torch.Tensor) -> torch.Tensor:
    """Write the encoder-cache rows ``encoder_buffer [blocks, block, H]`` into ``h [T, H]`` at the positions whose
    ``encoder_slots [T]`` is a cache slot (rank 0: the tokens are not sequence-parallel scattered)."""
    import vllm_neuron.functional as NF

    merged, _ = NF.merge_multimodal_embeddings(h, encoder_buffer, encoder_slots, rank=0)
    return merged


def cache_name(c: int) -> str:
    return f"layers.{c}.self_attn"


class Layer(nn.Module):
    """One model layer's weights on this rank (names as ``ops.decoder_layer`` reads them)."""

    def __init__(self, cfg: Inkling2Config, L: int):
        super().__init__()
        H, d, hq, hkv = cfg.hidden_size, cfg.head_dim, cfg.q_heads_per_rank, cfg.kv_heads_per_rank
        E, I = cfg.num_experts, cfg.inter_per_rank
        P = lambda *shape, dtype=DTYPE: nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)  # noqa
        # every matrix [in, out] (ops.py)
        self.wq, self.q_scale = P(H, hq * d), P(hq, d)
        self.wk, self.wv = P(H, hkv * d), P(H, hkv * d)
        self.wo, self.wgate, self.wsink = P(hq * d, H), P(H, hq * d), P(H, hq)
        self.wr, self.r_scale, self.r_proj = P(H, hq * cfg.d_rel), P(hq, cfg.d_rel), P(cfg.d_rel, cfg.rel_extent)
        self.post_norm, self.mlp_query = P(H), P(1, H, dtype=F32)
        self.post_attn_conv, self.post_mlp_conv = P(H, ops.CONV_TAPS, dtype=F32), P(H, ops.CONV_TAPS, dtype=F32)
        self.router, self.router_bias = P(H, E, dtype=F32), P(E, dtype=F32)
        if cfg.fp8_experts:
            # e4m3 codes + per-(expert, output-channel) bf16 scale; dequantized to bf16 at MoE time
            self.gate_up, self.down = P(E, H, 2 * I, dtype=torch.float8_e4m3fn), P(E, I, H, dtype=torch.float8_e4m3fn)
            self.gate_up_scale, self.down_scale = P(E, 1, 2 * I), P(E, I, 1)
        else:
            self.gate_up, self.down = P(E, H, 2 * I), P(E, I, H)
        self.full = cfg.is_full(L)
        if L > 0:
            self.attn_query = P(3 if self.full else 1, H, dtype=F32)
        if self.full:
            self.k_static, self.v_static = P(ops.CONV_TAPS, hkv * d), P(ops.CONV_TAPS, hkv * d)
            self.k_wproj, self.v_wproj = P(H, hkv * ops.CONV_TAPS), P(H, hkv * ops.CONV_TAPS)
            self.q_norm, self.k_norm, self.v_norm = P(H), P(H), P(H)
        else:
            self.k_conv = P(hkv * d, ops.CONV_TAPS, dtype=F32)
            self.v_conv = P(hkv * d, ops.CONV_TAPS, dtype=F32)
            self.in_norm = P(H)
        self.loop = cfg.loop_start <= L < cfg.loop_end
        if self.loop:
            for g in ("q", "k", "v", "mlp"):
                setattr(self, f"gate_{g}_down", P(2 * H, cfg.gate_rank))
                setattr(self, f"gate_{g}_forget", P(cfg.gate_rank, H, dtype=F32))
                setattr(self, f"gate_{g}_gain", P(cfg.gate_rank, H, dtype=F32))

    def params(self) -> dict:
        p = {n: t for n, t in self.named_parameters()}
        p.update(getattr(self, "fused", {}))
        if self.loop:
            for g in ("q", "k", "v", "mlp"):
                p[f"gate_{g}"] = (p[f"gate_{g}_down"], p[f"gate_{g}_forget"], p[f"gate_{g}_gain"])
        return p


class StateLayout:
    """The conv windows of one request: per cache layer, keys ``[3, kv_ch]``, values ``[3, kv_ch]``, attention
    output ``[3, H]``, MoE output ``[3, H]`` (bf16, oldest first), cache layers in order.

    Two physical layouts, by ``cfg.state_mode``:
    - ``sliding``: the record is split over ``n_layers`` narrow sliding-window state layers with the attention layers'
      page geometry.
    - ``wide`` / ``hybrid``: the whole record is one block of a single wide state layer (half in its K plane, half in
      its V plane), sized by ``head_size``.
    The record sits in one block per request: the block of the request's last processed token (``sliding``,
    ``hybrid``) or its first block (``wide``)."""

    def __init__(self, cfg: Inkling2Config, block_size: int):
        kv_ch, H = cfg.kv_heads_per_rank * cfg.head_dim, cfg.hidden_size
        self.widths = (kv_ch, kv_ch, H, H)
        self.per_layer = ops.CONV_WINDOW * sum(self.widths)
        self.total = cfg.cache_layers * self.per_layer
        self.block_size = block_size
        self.mode = getattr(cfg, "state_mode", "sliding")
        self.window = 2 * block_size
        if self.mode == "swa_state":
            # the record as recurrent-state pages (RecurrentLayerSpec, one page per request each, read and written in
            # place by the plugin's row kernels) of the attention page's size, so vLLM keeps one page size and the
            # attention block (and the sliding-window block freeing) unchanged
            self.page = swa_state_page_elems(cfg, block_size)
            self.n_layers = -(-self.total // self.page)
            self.plane = self.page
            self.head_size = cfg.head_dim
            self.num_kv_heads = cfg.kv_heads_per_rank
        elif self.mode == "sliding":
            # narrow sliding-window layers sharing the attention page geometry; last-token-block addressed, so the
            # runner frees blocks outside the window and prefix caching stays viable
            self.plane = cfg.kv_heads_per_rank * block_size * cfg.head_dim   # one block, one plane
            self.page = 2 * self.plane
            n = -(-self.total // self.page)
            # a multiple of 8: vLLM groups each cache type in groups of the smallest type's count (8 global visits)
            self.n_layers = -(-n // 8) * 8
            self.head_size = cfg.head_dim
            self.num_kv_heads = cfg.kv_heads_per_rank
        else:
            # ONE wide full-attention layer: one block holds the whole record (half K plane, half V plane). Few
            # scatters -> fast decode. head_size chosen so block_size x head_size x kv_heads >= half the record.
            self.n_layers = 1
            self.num_kv_heads = 1
            self.half = -(-self.total // 2)
            self.head_size = -(-self.half // block_size)
            self.plane = block_size * self.head_size                        # elements of one block in one plane
            self.page = 2 * self.plane

    def offset(self, c: int, slot: int) -> int:
        return c * self.per_layer + ops.CONV_WINDOW * sum(self.widths[:slot])


def state_name(j: int) -> str:
    return f"state.{j}"


def swa_state_page_elems(cfg: Inkling2Config, block_size: int) -> int:
    """Elements of one ``swa_state`` recurrent page: the attention page (K and V of one block)."""
    return 2 * cfg.kv_heads_per_rank * block_size * cfg.head_dim


def swa_state_specs(cfg: Inkling2Config, block_size: int) -> list:
    """The ``swa_state`` conv record as ``RecurrentLayerSpec`` pages (one ``[page]`` bf16 state each)."""
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    page = swa_state_page_elems(cfg, block_size)
    kv_ch, H = cfg.kv_heads_per_rank * cfg.head_dim, cfg.hidden_size
    total = cfg.cache_layers * ops.CONV_WINDOW * (2 * kv_ch + 2 * H)
    return [RecurrentLayerSpec(name=state_name(j), state_shapes=((page,),), state_dtypes=(DTYPE,),
                               state_names=("conv",), state_backend_type=MambaAttentionBackendEnum.SHORT_CONV)
            for j in range(-(-total // page))]


class _Group:
    """One KV-cache group's view of this step: the (clamped) block table, the write slots, the key positions."""

    def __init__(self, md, B: int, S: int, positions, decode: bool):
        bt = md["block_table_tensor"][:B].to(torch.int64)
        # padding entries are -1 (the runner's DMA-skip sentinel for the null block): read the null block there
        self.table = bt.clamp(min=0)
        self.slots = md["slot_mapping"].reshape(-1)
        off = md.get("swa_kv_pos_offset") if decode else None
        self.offset = (off.to(torch.int64).reshape(-1)[:B] if off is not None
                       else torch.zeros(B, dtype=torch.int64, device=bt.device))
        self.trimmed = off is not None
        self.positions = positions


class PagedIO(ops.LayerIO):
    """``ops.LayerIO`` over vLLM's paged caches for one step: ``B`` rows of ``S`` tokens.

    Every cache layer reads its own group's metadata (``attn_metadata[name]``): the sliding-window, global and
    state layers are separate KV-cache groups with their own block tables and slot mappings. On decode the runner
    trims a sliding group's table to its window and passes the trimmed frame's first position
    (``swa_kv_pos_offset``)."""

    def __init__(self, model: "Inkling2ForCausalLM", attn_metadata, positions, valid, B: int, S: int):
        self.m, self.positions = model, positions
        self.B, self.S, self.valid = B, S, valid
        decode = S == 1
        self._groups: dict[str, _Group] = {}
        self._md = attn_metadata
        self._decode = decode
        full = self.group(cache_name(model.config.full_cache_layer))
        # decode rows the runner padded (slot -1 or 0, the null block): the NKI MoE skips their expert loads
        self.valid_rows = (full.slots.reshape(B, S)[:, 0] > 0) if decode else None
        self._read_state()
        self.new = {}
        self.kv_pending = {}

    def group(self, name) -> _Group:
        # memoized by layer name (a dict identity would become a dynamo guard); layers of one group share one
        # metadata dict, so the first layer of each group builds it
        g = self._groups.get(name)
        if g is None:
            g = self._groups[name] = _Group(self._md[name], self.B, self.S, self.positions, self._decode)
        return g

    # -- the conv-window record --

    def _state_blocks(self, j: int, pos: torch.Tensor) -> torch.Tensor:
        """Block id of state layer ``j`` holding absolute position ``pos [B]`` (clamped to 0, the null block).

        ``sliding``/``hybrid`` address by the request's current position (last-token block), so prefix caching is
        viable; ``wide`` addresses by the request's first block, which two live requests could share under prefix
        caching (the factory refuses prefix caching in ``wide`` mode)."""
        g = self.group(state_name(j))
        if self.m.state_layout.mode == "wide":
            return g.table[:, 0]
        bs = self.m.state_layout.block_size
        col = (pos.clamp(min=0) - g.offset).div(bs, rounding_mode="floor").clamp(0, g.table.shape[1] - 1)
        return g.table.gather(1, col.view(-1, 1)).view(-1)

    def _read_state(self):
        L = self.m.state_layout
        pos0 = self.positions[:, 0]
        if L.mode == "swa_state":
            self.rec = self._read_recurrent()[:, :L.total]
            return
        prev = pos0 - 1                                   # the request's last processed token
        parts = []
        for j in range(L.n_layers):
            kc, vc = self.m.state_cache[j]
            blk = self._state_blocks(j, prev)
            if L.mode == "sliding":
                parts.append(kc.reshape(kc.shape[0], -1).index_select(0, blk))
                parts.append(vc.reshape(vc.shape[0], -1).index_select(0, blk))
            else:
                # index the native shape on dim 0 then flatten (matches the wide-mode write)
                parts.append(kc[blk].reshape(self.B, -1))
                parts.append(vc[blk].reshape(self.B, -1))
        rec = torch.cat(parts, dim=1)[:, :L.total]
        # a request's first chunk starts from zero windows
        self.rec = rec * (pos0 > 0).to(rec.dtype).view(-1, 1)

    def _recurrent_meta(self, j: int):
        md = self._md[state_name(j)]
        return md["recurrent_state_read_page_ids"].to(torch.int32), md["recurrent_state_cold"].to(torch.bool)

    def _read_recurrent(self) -> torch.Tensor:
        """``swa_state``: every page of every request in one row-kernel read per physical state base (a cold
        request and a padding row read zeros)."""
        from vllm_neuron.functional.recurrent_state import read_mamba_state_pages_grouped

        m = self.m
        pages = [None] * m.state_layout.n_layers
        for bases, js in m.state_groups:
            reads = []
            for j in js:
                ids, cold = self._recurrent_meta(j)
                reads.append((m.state_layouts[j], ids, cold))
            for j, (state,) in zip(js, read_mamba_state_pages_grouped(bases, tuple(reads)), strict=True):
                pages[j] = state.reshape(self.B, -1)
        return torch.cat(pages, dim=1)

    def _write_recurrent(self, rec: torch.Tensor) -> None:
        """``swa_state``: the record's pages in one row-kernel write per physical state base (a padding row
        writes the null page, which the kernel drops)."""
        from vllm_neuron.functional.recurrent_state import write_mamba_state_pages_grouped

        m, L = self.m, self.m.state_layout
        for bases, js in m.state_groups:
            updates = []
            for j in js:
                ids = self._md[state_name(j)]["recurrent_state_write_page_ids"].to(torch.int32)
                chunk = rec[:, j * L.page:(j + 1) * L.page].to(DTYPE).contiguous()
                updates.append((m.state_layouts[j], ids, (chunk,)))
            write_mamba_state_pages_grouped(bases, tuple(updates))

    def window(self, c, slot):
        L = self.m.state_layout
        o, w = L.offset(c, slot), L.widths[slot]
        return self.rec[:, o:o + ops.CONV_WINDOW * w].view(self.B, ops.CONV_WINDOW, w)

    def put_window(self, c, slot, seq):
        self.new[(c, slot)] = ops.next_window(seq, self.valid).to(DTYPE)

    def publish(self):
        """Write every new window to the request's state block(s) (padding rows go to the null block).

        ``wide`` / ``hybrid``: one wide state layer, two scatters a step, written in its native 4-D shape.
        ``sliding``: one scatter per state layer and plane; the 2-D-view form measured faster there than the 4-D
        form (62 against 94 ms a token)."""
        L = self.m.state_layout
        parts = [self.new[(c, s)].reshape(self.B, -1) for c in range(self.m.config.cache_layers) for s in range(4)]
        rec = torch.cat(parts, dim=1)
        rec = torch.cat([rec, rec.new_zeros(self.B, L.n_layers * L.page - L.total)], dim=1)
        if L.mode == "swa_state":
            self._write_pending_kv()
            self._write_recurrent(rec)
            return
        last = self.positions[:, 0] + (self.valid - 1 if not isinstance(self.valid, int) else self.valid - 1)
        for j in range(L.n_layers):
            kc, vc = self.m.state_cache[j]
            _, hkv, block, d = kc.shape
            blk = self._state_blocks(j, last)
            chunk = rec[:, j * L.page:(j + 1) * L.page].to(kc.dtype)
            if L.mode == "sliding":
                kc.view(kc.shape[0], -1)[blk] = chunk[:, :L.plane]
                vc.view(vc.shape[0], -1)[blk] = chunk[:, L.plane:]
            else:
                kc[blk] = chunk[:, :L.plane].view(self.B, hkv, block, d)
                vc[blk] = chunk[:, L.plane:].view(self.B, hkv, block, d)

    # -- attention caches --

    def kv(self, c, k, v, window=None):
        g = self.group(cache_name(c))
        n, hkv, block, d = self.m.kv_dims[c]
        blk, pos = paged_slot_indices(g.slots, block, n)
        if self.m.kv_carrier[c] is not None:
            return self._kv_carrier(c, g, k, v, window, blk, pos)
        kc, vc = self.m.kv_cache[c]
        kc[blk, :, pos] = k.permute(0, 2, 1, 3).reshape(-1, hkv, d).to(kc.dtype)
        vc[blk, :, pos] = v.permute(0, 2, 1, 3).reshape(-1, hkv, d).to(vc.dtype)
        if window is None or g.trimmed or self.m.config.state_mode not in ("sliding", "swa_state"):
            # a global layer reads its whole table; a sliding layer's decode table is already trimmed to its window;
            # in wide/hybrid mode every attention layer is full-attention, so there is no window to apply
            blocks, first = g.table, g.offset
        else:
            # sliding prefill: only the blocks of the window (about S + window keys, not the whole context)
            blocks, first = ops.window_blocks(g.table, self.positions[:, 0], self.S, window, block)
        nr = blocks.shape[1]
        sel = blocks.reshape(-1)
        k_ctx = self.m.kv_cache[c][0].index_select(0, sel)
        v_ctx = self.m.kv_cache[c][1].index_select(0, sel)
        if hkv == 1:
            # 1 KV head per rank (TP = num_kv_heads): the head dim is size 1, so a plain reshape merges nr * block;
            # the general path's 5-D permute is a logical no-op here
            k_ctx = k_ctx.reshape(self.B, nr * block, d).unsqueeze(1).to(k.dtype)
            v_ctx = v_ctx.reshape(self.B, nr * block, d).unsqueeze(1).to(v.dtype)
        else:
            k_ctx = k_ctx.view(self.B, nr, hkv, block, d).permute(0, 2, 1, 3, 4).reshape(self.B, hkv, nr * block, d).to(k.dtype)
            v_ctx = v_ctx.view(self.B, nr, hkv, block, d).permute(0, 2, 1, 3, 4).reshape(self.B, hkv, nr * block, d).to(v.dtype)
        kv_pos = first.view(-1, 1) + torch.arange(nr * block, device=k.device).view(1, -1)
        return k_ctx, v_ctx, kv_pos

    def _kv_carrier(self, c, g, k, v, window, blk, pos):
        """``swa_state`` attention layer that shares its buffer with recurrent state pages: the new K and V rows go
        into the state carrier (the exact base object the state row kernels use) with the plugin's in-place row
        kernel, one ``head_dim``-element row per token, plane and KV head; the context is read with ``index_select``
        on a block-major view of the same carrier. No torch indexed write touches a view of the shared storage, so
        the graph sees one mutated input per buffer and no whole-buffer copy."""
        from vllm_neuron.functional.recurrent_state import write_cache_rows

        carrier, off = self.m.kv_carrier[c]
        n, hkv, block, d = self.m.kv_dims[c]
        page = hkv * block * d
        dev = k.device
        T = g.slots.shape[0]
        # int32 row arithmetic without division (a carrier has far fewer than 2^31 rows; int64 index math here
        # failed neuronx-cc's int64 legalization, NCC_ESFH001): row = off/d + blk*2*hkv*block + plane*hkv*block
        # + head*block + pos
        i32 = torch.int32
        ok = (g.slots >= 0) & (g.slots < n * block)                # padding tokens: skipped by the kernel
        first = blk.to(i32) * (2 * hkv * block) + pos.to(i32) + off // d                          # [T], K plane
        plane = (torch.arange(2, dtype=i32, device=dev) * (hkv * block)).view(1, 2, 1)
        head = (torch.arange(hkv, dtype=i32, device=dev) * block).view(1, 1, hkv)
        idx = first.view(T, 1, 1) + plane + head                                                  # [T, 2, hkv]
        idx = torch.where(ok.view(T, 1, 1), idx, torch.full_like(idx, -1))
        rows = torch.stack([k.permute(0, 2, 1, 3).reshape(T, hkv, d), v.permute(0, 2, 1, 3).reshape(T, hkv, d)],
                           dim=1).to(carrier.dtype)                                                 # [T, 2, hkv, d]
        defer = self.S == 1 and self.m.kv_defer
        if defer:
            # decode: every layer's rows of one physical base go in ONE row-kernel call in publish() (a kernel call
            # a cache layer costs ~0.5 ms at one row); this step's token is put into the context below instead
            idxs, rws = self.kv_pending.setdefault(id(carrier), (carrier, [], []))[1:]
            idxs.append(idx.reshape(-1))
            rws.append(rows.reshape(-1, d))
        else:
            write_cache_rows(carrier, idx.reshape(-1), rows.reshape(-1, d), width=d)
        if window is None or g.trimmed:
            blocks, first_pos = g.table, g.offset
        else:
            blocks, first_pos = ops.window_blocks(g.table, self.positions[:, 0], self.S, window, block)
        nr = blocks.shape[1]
        full = carrier.view(-1)[off:off + n * 2 * page].view(n, 2, hkv, block, d)
        kv_ctx = full.index_select(0, blocks.reshape(-1))
        k_ctx, v_ctx = kv_ctx[:, 0], kv_ctx[:, 1]
        if hkv == 1:
            k_ctx = k_ctx.reshape(self.B, nr * block, d).unsqueeze(1).to(k.dtype)
            v_ctx = v_ctx.reshape(self.B, nr * block, d).unsqueeze(1).to(v.dtype)
        else:
            k_ctx = k_ctx.view(self.B, nr, hkv, block, d).permute(0, 2, 1, 3, 4).reshape(self.B, hkv, nr * block, d).to(k.dtype)
            v_ctx = v_ctx.view(self.B, nr, hkv, block, d).permute(0, 2, 1, 3, 4).reshape(self.B, hkv, nr * block, d).to(v.dtype)
        kv_pos = first_pos.view(-1, 1) + torch.arange(nr * block, device=dev).view(1, -1)
        if defer:
            # the cache does not hold this step's token yet: take it from k, v (rounded to the cache dtype, as read)
            here = (kv_pos == self.positions[:, :1]).view(self.B, 1, nr * block, 1)
            k_ctx = torch.where(here, k.to(carrier.dtype).to(k.dtype), k_ctx)
            v_ctx = torch.where(here, v.to(carrier.dtype).to(v.dtype), v_ctx)
        return k_ctx, v_ctx, kv_pos

    def _write_pending_kv(self) -> None:
        """Decode: the deferred K/V rows of every attention layer, one row-kernel call per physical base."""
        from vllm_neuron.functional.recurrent_state import write_cache_rows

        for carrier, idxs, rws in self.kv_pending.values():
            write_cache_rows(carrier, torch.cat(idxs), torch.cat(rws), width=rws[0].shape[1])
        self.kv_pending = {}

    def moe_decode(self, x, idx, w, gate_up, down, gu_scale=None, dn_scale=None):
        """The decode MoE: the NKI kernel (kernels/moe_decode_hw.py) unless INKLING2_NKI_MOE=0, else torch. With
        fp8 experts the kernel reads the e4m3 codes (half the bytes) and applies the scales to its gate/up result and
        its activation.

        The kernel is unrolled over a call's rows x 8 experts, so one call covers at most 2 rows (an 8-row kernel in
        a 48-visit graph took the compiler past the host's memory). Larger buckets run the torch MoE, except with fp8
        experts (or ``INKLING2_NKI_MOE_CHUNK=1``), where they run the kernel in 2-row chunks: every chunk has the
        same shape, so it is one kernel compiled once (the torch MoE over gathered e4m3 codes measured 432 ms a
        token at 8 rows). With ``INKLING2_NKI_MOE_GROUPED=1`` buckets above 2 rows run kernels/moe_decode_grouped.py
        in one call instead: each of the call's active experts is read once, for all the rows routed to it
        (``INKLING2_NKI_MOE_GROUPED_MIN_ROWS``, default 8: at 4 rows two 2-row chunks measured 3.9 % faster)."""
        T = x.shape[0]
        if self.m.moe_kernel and gate_up.shape[-1] <= 512:
            from .kernels import moe_decode_hw as K2
            if self.m.moe_grouped and T >= self.m.moe_grouped_min_rows:
                # kernels/moe_decode_grouped.py: each active expert read once a call, all its rows in one matmul
                from .kernels import moe_decode_grouped as K6
                return K6.moe_decode_grouped(_nki, x, idx, w, gate_up, down, self.valid_rows, gu_scale, dn_scale)
            if T <= 2:
                return K2.moe_decode_hw(_nki, x, idx, w, gate_up, down, self.valid_rows, gu_scale, dn_scale)
            chunk = self.m.moe_kernel_chunk if self.m.moe_kernel_chunk is not None else gu_scale is not None
            if chunk and T % 2 == 0:
                vr = self.valid_rows
                return torch.cat([K2.moe_decode_hw(_nki, x[r:r + 2], idx[r:r + 2], w[r:r + 2], gate_up, down,
                                                   None if vr is None else vr[r:r + 2], gu_scale, dn_scale)
                                  for r in range(0, T, 2)], dim=0)
        return ops.moe_gather(x, idx, w, gate_up, down, self.m.config.gate_cap, self.m.config.up_cap,
                              gu_scale=gu_scale, dn_scale=dn_scale)

    @property
    def moe_prefill(self):
        """The grouped NKI prefill MoE (kernels/moe_prefill_grouped.py), opt-in with INKLING2_NKI_MOE_PREFILL=1."""
        if not self.m.moe_prefill_kernel:
            return None
        from .kernels import moe_prefill_grouped as K5
        def run(x, idx, w, gate_up, down, gu_scale=None, dn_scale=None):
            if gu_scale is not None:   # the grouped prefill kernel is bf16-only: widen this layer's experts
                gate_up = gate_up.to(x.dtype) * gu_scale.to(x.dtype)
                down = down.to(x.dtype) * dn_scale.to(x.dtype)
            return K5.moe_prefill(_nki, x, idx, w, gate_up, down)
        return run

    @property
    def attn_decode(self):
        """The NKI decode attention core (kernels/attn_decode.py), opt-in with INKLING2_NKI_ATTN=1."""
        if not self.m.attn_kernel:
            return None
        from .kernels import attn_decode as K4
        return lambda *a: K4.attn_decode(_nki, *a)

    @property
    def attn_decode_relfold(self):
        """The decode attention core with the relative-bias projection folded in (INKLING2_ATTN_RELFOLD, default
        on with the attention kernel): the layer's ``r_tab`` must have been built at load time."""
        if not (self.m.attn_kernel and self.m.attn_relfold):
            return None
        from .kernels import attn_decode as K4
        return lambda *a: K4.attn_decode_relfold(_nki, *a)

    def all_reduce(self, x):
        tp = self.m.tp_group
        return tp.all_reduce(x) if tp.world_size > 1 else x


class Inkling2ForCausalLM(nn.Module):
    """The text decoder, the LM head and the on-device sampler."""

    supports_async_reorder = True

    def __init__(self, config: Inkling2Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        config.tp_size = self.world_size
        problems = config.problems()
        if problems:
            raise ValueError("Inkling 2 cannot serve this config: " + "; ".join(problems))
        self.config = c = config
        self.embed_tokens = VocabDimShardedEmbedding(vocab_size=c.vocab_size, embed_dim=c.hidden_size, dtype=DTYPE,
                                                     tp_group=self.tp_group.device_group)
        P = lambda *shape, dtype=DTYPE: nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)  # noqa
        self.embed_norm, self.norm = P(c.hidden_size), P(c.hidden_size)
        self.final_query = P(1, c.hidden_size, dtype=F32)
        self.message_query = P(c.loop_layers, 4, c.hidden_size, dtype=F32)
        self.lm_head = P(c.hidden_size, c.lm_rows_per_rank)
        self.layers = nn.ModuleList([Layer(c, L) for L in range(c.num_layers)])
        nc = c.neuron_config if hasattr(c, "neuron_config") else None
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (nc.max_logprobs != 0 or nc.debug_logits_dir is not None)
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(self.on_device_sampling_config, process_group=self.tp_group.device_group)
        # padded LM-head rows (past the unpadded vocab) never win; filled in load_weights
        self.register_buffer("vocab_mask", torch.zeros(c.lm_rows_per_rank, dtype=F32), persistent=False)
        # NKI kernels, on by default: the decode MoE (kernels/moe_decode_hw.py; INKLING2_NKI_MOE=0 for the torch
        # one), the expert-grouped decode MoE from 8 rows (kernels/moe_decode_grouped.py; INKLING2_NKI_MOE_GROUPED=0
        # to turn off) and the decode attention core at one KV head a rank (kernels/attn_decode.py;
        # INKLING2_NKI_ATTN=0). Opt-in: the grouped prefill MoE (INKLING2_NKI_MOE_PREFILL=1; experimental)

        self.moe_kernel = os.environ.get("INKLING2_NKI_MOE", "1") != "0"
        # CPU mode without the NKI simulator runs no NKI kernel, so the new kernels default off there
        on_cpu = os.environ.get("VLLM_NEURON_CPU_MODE") == "1" and os.environ.get("NKI_SIMULATOR") != "1"
        self.attn_kernel = os.environ.get("INKLING2_NKI_ATTN", "0" if on_cpu else "1") != "0"
        # the decode attention kernel computes the relative bias itself from the clipped relative states and a
        # flipped, padded r_proj (kernels/attn_decode.py inkling2_attn_decode_relfold); =0 for the bias-table kernel
        self.attn_relfold = os.environ.get("INKLING2_ATTN_RELFOLD", "1") != "0"
        self.moe_prefill_kernel = os.environ.get("INKLING2_NKI_MOE_PREFILL") == "1"
        # decode buckets above 2 rows: the kernel in 2-row chunks. Default: on with fp8 experts, off with bf16.
        chunk = os.environ.get("INKLING2_NKI_MOE_CHUNK")
        self.moe_kernel_chunk = None if chunk is None else chunk == "1"
        # decode buckets of 8 rows and more: the expert-grouped kernel (kernels/moe_decode_grouped.py)
        self.moe_grouped = os.environ.get("INKLING2_NKI_MOE_GROUPED", "0" if on_cpu else "1") != "0"
        self.moe_grouped_min_rows = int(os.environ.get("INKLING2_NKI_MOE_GROUPED_MIN_ROWS", "8"))
        self.kv_cache = None
        self._expert_formats = {}
        self.state_layout = None
        self.state_cache = None
        self.kv_full = None
        self.kv_carrier = None
        # swa_state shared-buffer decode: the K/V rows of all layers in one row-kernel call per buffer at the end of
        # the step (INKLING2_KV_DEFER=0: one call a layer)
        self.kv_defer = os.environ.get("INKLING2_KV_DEFER", "1") != "0"
        self.block_size = None
        self._capture_block_size()

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(cls.text_config(hf_config, neuron_config))

    @staticmethod
    def text_config(hf_config: PretrainedConfig, neuron_config: NeuronConfig) -> Inkling2Config:
        """The decoder config, with the state-cache mode and the expert format resolved."""
        cfg = Inkling2Config.from_hf(hf_config)
        cfg.neuron_config = neuron_config
        # state-cache mode: env override > neuron_config > config default
        mode = os.environ.get("INKLING2_STATE_MODE")
        if mode is None:
            mode = getattr(neuron_config, "state_mode", None) or getattr(cfg, "state_mode", "sliding")
        if mode not in ("sliding", "wide", "hybrid", "swa_state"):
            raise ValueError(f"INKLING2_STATE_MODE must be sliding|wide|hybrid|swa_state, got {mode!r}")
        cfg.state_mode = mode
        fp8 = os.environ.get("INKLING2_FP8_EXPERTS")
        if fp8 is not None:
            cfg.fp8_experts = fp8 not in ("0", "", "false", "False")
        else:
            cfg.fp8_experts = bool(getattr(neuron_config, "fp8_experts", None) or getattr(cfg, "fp8_experts", False))
        return cfg

    def compiler_args_for(self, graph_type, example_inputs, base):
        """neuronx-cc arguments a graph (the runner calls this unless ``--optimization-level`` is given).

        The decode graph compiles at ``-O3``: the ``-O1`` modular flow wraps each collective
        (``PSEUDO_FUNCTION_RETURN`` / ``EVENT_SEMAPHORE``), and a decode step here has 96 all-reduces (two a layer
        visit). ``INKLING2_DECODE_O`` / ``INKLING2_PREFILL_O`` override the levels (prefill keeps the base level)."""

        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        level = os.environ.get("INKLING2_DECODE_O" if graph_type == "decode" else "INKLING2_PREFILL_O")
        if graph_type == "decode" and level is None:
            level = "3"
        return with_optimization_level(base, int(level)) if level else base

    # -- KV cache --

    def _capture_block_size(self) -> None:
        try:
            from vllm.config import get_current_vllm_config

            self.block_size = int(get_current_vllm_config().cache_config.block_size)
        except Exception:  # noqa: BLE001 (no engine config, e.g. host tests)
            pass

    def _relfold_pad(self) -> int:
        """Zero columns each side of the relfold kernel's ``r_tab``: at least the longest context a decode reads
        (the block table's width in keys, ``ceil(max_model_len / block) * block``) plus two blocks of margin. A
        longer context falls back to the bias-table kernel (``attn_decode_relfold``)."""
        try:
            from vllm.config import get_current_vllm_config

            n = int(get_current_vllm_config().model_config.max_model_len)
        except Exception:  # noqa: BLE001
            n = 4096
        block = self.block_size or 128
        return (-(-n // block) + 2) * block

    def get_kv_spec(self) -> KVSpec:
        """The attention KV layers and the conv-window state layer(s), by ``state_mode``:

        - ``sliding``: the 40 sliding-window visits are sliding-window KV layers (the runner frees their blocks outside
          the window), and the conv record is ``n_layers`` narrow sliding-window state layers.
        - ``wide`` / ``hybrid``: every attention visit is a full-attention layer and the conv record is one wide state
          layer (two scatters a step). A wide state page cannot share the KV cache with sliding-window layers (vLLM
          gives every cache group one page size, which would push the block size past what the plugin's
          sliding-window path supports), so these modes do not declare sliding-window layers."""
        c = self.config
        if self.block_size is None:
            raise RuntimeError("the Inkling 2 model was built outside a vLLM engine config")
        self.state_layout = L = StateLayout(c, self.block_size)
        akw = dict(num_kv_heads=c.kv_heads_per_rank, head_size=c.head_dim, dtype=DTYPE)
        sliding_attn = L.mode in ("sliding", "swa_state")
        layers = [LayerSpec(name=cache_name(i),
                            sliding_window_size=(None if (c.cache_is_full(i) or not sliding_attn) else c.window),
                            **akw)
                  for i in range(c.cache_layers)]
        if L.mode == "swa_state":
            layers += swa_state_specs(c, self.block_size)
        elif L.mode == "sliding":
            layers += [LayerSpec(name=state_name(j), sliding_window_size=L.window, **akw) for j in range(L.n_layers)]
        else:
            # one wide full-attention state layer (num_kv_heads 1, large head_size holds the whole record)
            layers.append(LayerSpec(name=state_name(0), num_kv_heads=L.num_kv_heads, head_size=L.head_size,
                                    dtype=DTYPE))
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict) -> None:
        if self.state_layout is None:
            self.get_kv_spec()
        self.kv_cache, self.kv_dims, self.kv_full = [], [], []
        for i in range(self.config.cache_layers):
            k, v = kv_caches[cache_name(i)]
            self.kv_cache.append((k, v))
            # a block-major K/V view (the plugin's layout for an attention layer that shares its buffer with
            # recurrent pages): K block b and V block b are adjacent, so (blocks, 2, ...) is a plain view of the base
            n_, hkv_, blk_, d_ = k.shape
            page = hkv_ * blk_ * d_
            full = None
            if (not k.is_contiguous() and k.stride(0) == 2 * page and v.stride(0) == 2 * page
                    and v.storage_offset() - k.storage_offset() == page and k[0].is_contiguous()):
                root = k
                while root._base is not None and root._base.dtype == k.dtype:
                    root = root._base
                if root.is_contiguous():
                    full = root.view(-1)[k.storage_offset() - root.storage_offset():][:n_ * 2 * page].view(
                        n_, 2, hkv_, blk_, d_)
            self.kv_full.append(full)
            self.kv_dims.append(tuple(int(x) for x in k.shape))     # (n_blocks, hkv, block, head_dim)
        self.kv_carrier = [None] * len(self.kv_full)
        if self.state_layout.mode == "swa_state":
            self._bind_recurrent_state(kv_caches)
            return
        # state layers keep their [N, 1, block, d] views (the conv record is written with index_copy_, off the
        # decode-attention critical path)
        self.state_cache = [(kv_caches[state_name(j)][0], kv_caches[state_name(j)][1])
                            for j in range(self.state_layout.n_layers)]
        k0 = self.state_cache[0][0]
        if k0[0].numel() != self.state_layout.plane:
            raise ValueError(f"state cache block {tuple(k0.shape[1:])}, expected {self.state_layout.plane} elements")

    def _bind_recurrent_state(self, kv_caches: dict) -> None:
        """``swa_state``: one row-kernel layout per state page; pages that share a physical base are read and written
        with one call (``state_groups``)."""
        from vllm_neuron.functional.recurrent_state import prepare_mamba_state_cache_access, prewarm_mamba_state_access

        L = self.state_layout
        self.state_layouts, groups, self.state_groups = [], {}, []
        for j in range(L.n_layers):
            views = kv_caches[state_name(j)]
            if len(views) != 1 or tuple(views[0].shape[1:]) != (L.page,) or views[0].dtype != DTYPE:
                raise ValueError(f"state page {j}: {[tuple(v.shape) for v in views]}, expected one [N, {L.page}] "
                                 f"{DTYPE} view")
            bases, layout = prepare_mamba_state_cache_access(views)
            self.state_layouts.append(layout)
            key = tuple((b.device, b.untyped_storage()._cdata) for b in bases)
            if key not in groups:
                groups[key] = len(self.state_groups)
                self.state_groups.append((tuple(bases), []))
            self.state_groups[groups[key]][1].append(j)
        # attention layers that share a state base (block-major K/V): read and write them through the carrier
        carriers = {(b.device, b.untyped_storage()._cdata): b for bases, _ in self.state_groups for b in bases}
        self.kv_carrier = []
        for full in self.kv_full:
            car = None if full is None else carriers.get((full.device, full.untyped_storage()._cdata))
            if car is not None and car.dtype == full.dtype and car.is_contiguous():
                # the base object itself (a view made here would be a second graph input on the same storage)
                car = (car, full.storage_offset() - car.storage_offset())
            else:
                car = None
            self.kv_carrier.append(car)
        # build the head_dim-wide row kernels (PagedIO._kv_carrier) before the graph is traced
        d = self.config.head_dim
        for car in {id(cv[0]): cv[0] for cv in self.kv_carrier if cv is not None}.values():
            prewarm_mamba_state_access([car], ((0, car.dtype, (car.numel() // d, d), (d, 1), 0),))
        logger.info("Inkling 2 swa_state: %d conv-state pages of %d elements in %d physical bases; %d attention "
                    "layers through a state carrier", L.n_layers, L.page, len(self.state_groups),
                    sum(c is not None for c in self.kv_carrier))

    # -- forward --

    @torch.no_grad()
    def forward(self, input_ids, positions, inputs_embeds=None, attn_metadata=None, sampling_positions=None,
                sampling_params=None, spec_decode_metadata=None, logit_mask=None, rank=None, **kwargs):
        # Keep this block identical in every model that declares supports_async_reorder (vllm-neuron's
        # test_async_reorder.py compares them).
        async_reorder_perm = kwargs.pop("async_reorder_perm", None)
        async_reorder_future = kwargs.pop("async_reorder_future", None)
        async_reorder_mask = kwargs.pop("async_reorder_mask", None)
        if async_reorder_perm is not None:
            input_ids = torch.where(
                async_reorder_mask,
                input_ids,
                torch.index_select(async_reorder_future, 0, async_reorder_perm),
            )
        # image embeddings (prefill steps of a multimodal engine): the on-device encoder cache and, per token, the
        # cache row it reads (text positions hold an out-of-range slot, which the merge skips)
        encoder_buffer = kwargs.pop("encoder_embedding_buffer", None)
        encoder_slots = kwargs.pop("encoder_slot_mapping", None)
        if kwargs:
            raise TypeError(f"unexpected forward arguments {sorted(kwargs)}")
        if inputs_embeds is not None:
            raise ValueError("inputs_embeds are not supported")
        if spec_decode_metadata is not None:
            raise ValueError("speculative decoding is not supported")
        c = self.config
        md0 = attn_metadata[cache_name(c.full_cache_layer)]
        is_prefill = md0["max_query_len"] > md0["decode_token_threshold"]
        positions = positions.to(torch.int64)
        T = input_ids.shape[-1] if input_ids.dim() == 1 else input_ids.numel()
        h = self.embed_tokens(input_ids.reshape(-1), scatter_tokens=False, rank=rank)
        h = ops.rms_norm(h, self.embed_norm, c.eps, DTYPE)
        if encoder_buffer is not None and encoder_slots is not None:
            # as Hugging Face: the image features replace the (normed) embeddings at the image-token positions
            h = merge_image_rows(h, encoder_buffer, encoder_slots)
        if is_prefill:
            B, S = 1, T
            # the chunk's real tokens: the runner pads a chunk with slot -1 or 0 (the null block)
            valid = (md0["slot_mapping"].reshape(-1) > 0).sum().to(torch.int64).view(1)
        else:
            B, S = T, 1
            valid = 1
        io = PagedIO(self, attn_metadata, positions.reshape(B, S), valid, B, S)
        params = {"layers": [l.params() for l in self.layers], "message_query": self.message_query,
                  "final_query": self.final_query, "norm": self.norm}
        h = ops.text_model(params, c, h.view(B, S, -1), io, dense=bool(is_prefill))
        io.publish()

        h = torch.index_select(h.reshape(B * S, -1), 0, sampling_positions)
        logits = ops.softcap((h @ self.lm_head).float(), c.final_cap) + self.vocab_mask
        if self.on_device_sampling_config is None:
            full = self.tp_group.all_gather(logits, dim=1) if self.world_size > 1 else logits
            return full[:, :c.unpadded_vocab_size]
        tokens = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered = None
        if self._gather_logits:
            gathered = self.tp_group.all_gather(logits, dim=1) if self.world_size > 1 else logits
        return tokens, gathered

    # -- weights --

    def _loaders_and_mappings(self, prefix: str = "model.llm.") -> dict:
        c, tp, r_ = self.config, self.world_size, None
        d, hq, hkv, I = c.head_dim, c.q_heads_per_rank, c.kv_heads_per_rank, c.inter_per_rank
        f32 = lambda t: t.float()  # noqa: E731
        T_ = lambda t: t.t().contiguous()  # noqa: E731 (checkpoint [out, in] -> ops.py's [in, out])
        m = {}

        def add(param, keys, fn):
            set_weight_loader(param, SafetensorsWeightLoader(transform=fn))
            m[param._inkling_name] = keys

        for name, p in self.named_parameters():
            p._inkling_name = name
        rows_e = self.embed_tokens.vocab_size_per_rank
        add(self.embed_tokens.weight, f"{prefix}embed.weight",
            lambda s, rank: pad_to_shape(s[0][rank * rows_e:(rank + 1) * rows_e], (rows_e, c.hidden_size)))
        add(self.embed_norm, f"{prefix}embed_norm.weight", lambda s, rank: s[0][:])
        add(self.norm, f"{prefix}norm.weight", lambda s, rank: s[0][:])
        add(self.final_query, f"{prefix}attn_res.output_query", lambda s, rank: f32(s[0][:]).view(1, -1))
        add(self.message_query, [f"{prefix}middle_cycle_cross_pass_queries", f"{prefix}middle_cycle_cross_pass_kv_queries"],
            lambda s, rank: W.message_queries(s[0], s[1]))
        add(self.lm_head, f"{prefix}unembed.weight",
            lambda s, rank: T_(W.lm_head(s[0], rank, c.lm_rows_per_rank, c.unpadded_vocab_size)))
        for L, lay in enumerate(self.layers):
            a = f"{prefix}layers.{L}.attn."
            g = f"{prefix}layers.{L}."
            add(lay.wq, a + "wq_du.weight", lambda s, rank: T_(W.rows(s[0], rank, hq * d)))
            add(lay.q_scale, a + "q_l2_clip.scale", lambda s, rank: W.rows(s[0], rank, hq))
            add(lay.wk, a + "wk_dv.weight", lambda s, rank: T_(W.rows(s[0], rank, hkv * d)))
            add(lay.wv, a + "wv_dv.weight", lambda s, rank: T_(W.rows(s[0], rank, hkv * d)))
            add(lay.wo, a + "wo_ud.weight", lambda s, rank: T_(W.cols(s[0], rank, hq * d)))
            add(lay.wgate, a + "gate_attn.weight", lambda s, rank: T_(W.rows(s[0], rank, hq * d)))
            add(lay.wsink, a + "attn_sink_proj.weight", lambda s, rank: T_(W.rows(s[0], rank, hq)))
            add(lay.wr, a + "wr_du.weight", lambda s, rank: T_(W.rows(s[0], rank, hq * c.d_rel)))
            add(lay.r_scale, a + "rel_l2_clip.scale", lambda s, rank: W.rows(s[0], rank, hq))
            add(lay.r_proj, a + "rel_logits_proj.proj", lambda s, rank: s[0][:])
            add(lay.post_norm, g + "mlp_norm.weight", lambda s, rank: s[0][:])
            add(lay.mlp_query, f"{prefix}attn_res.mlp_queries.{L}", lambda s, rank: f32(s[0][:]).view(1, -1))
            if L > 0:
                n = 3 if lay.full else 1
                add(lay.attn_query, f"{prefix}attn_res.attn_queries.{L - 1}",
                    lambda s, rank, n=n: f32(s[0][:]).view(n, -1))
            add(lay.post_attn_conv, g + "attn_sconv.weight", lambda s, rank: f32(s[0][:]).squeeze(1))
            add(lay.post_mlp_conv, g + "mlp_sconv.weight", lambda s, rank: f32(s[0][:]).squeeze(1))
            add(lay.router, g + "mlp.gate.weight", lambda s, rank: T_(f32(s[0][:])))
            add(lay.router_bias, g + "mlp.gate.bias", lambda s, rank: f32(s[0][:]))
            e = g + "mlp.experts."
            fmt = self._expert_formats.get(L, "nvfp4" if L < 20 else "mxfp8")
            # dequantize this rank's experts to bf16 [E, in, out] ([E,H,2I] gate_up, [E,I,H] down), the layout ops.py
            # reads. Then store either bf16 (default) or e4m3 codes + a per-output-channel bf16 scale (fp8_experts).
            if fmt == "bf16":
                gu_bf16 = lambda s, rank: W.gate_up_plain(s[0], rank, I).transpose(1, 2).contiguous()
                dn_bf16 = lambda s, rank: W.down_plain(s[0], rank, I).transpose(1, 2).contiguous()
                keys13, keys2 = [e + "w13_weight"], [e + "w2_weight"]
            else:
                nv = fmt == "nvfp4"  # NVFP4 layers carry amax and the outer denominator; MXFP8 ones do not
                keys13 = [e + "w13_weight", e + "w13_weight_scale"] + (
                    [e + "w13_weight_amax", e + "w13_weight_outer_scale_denominator"] if nv else [])
                keys2 = [e + "w2_weight", e + "w2_weight_scale"] + (
                    [e + "w2_weight_amax", e + "w2_weight_outer_scale_denominator"] if nv else [])
                gu_bf16 = lambda s, rank, nv=nv: W.gate_up(
                    s[0], s[1], s[2] if nv else None, s[3] if nv else None, rank, I).transpose(1, 2).contiguous()
                dn_bf16 = lambda s, rank, nv=nv: W.down(
                    s[0], s[1], s[2] if nv else None, s[3] if nv else None, rank, I).transpose(1, 2).contiguous()
            if c.fp8_experts:
                add(lay.gate_up, keys13, lambda s, rank, f=gu_bf16: W.to_fp8_e4m3(f(s, rank))[0])
                add(lay.gate_up_scale, keys13, lambda s, rank, f=gu_bf16: W.to_fp8_e4m3(f(s, rank))[1])
                add(lay.down, keys2, lambda s, rank, f=dn_bf16: W.to_fp8_e4m3(f(s, rank), "in")[0])
                add(lay.down_scale, keys2, lambda s, rank, f=dn_bf16: W.to_fp8_e4m3(f(s, rank), "in")[1])
            else:
                add(lay.gate_up, keys13, gu_bf16)
                add(lay.down, keys2, dn_bf16)
            if lay.full:
                for x in ("k", "v"):
                    add(getattr(lay, f"{x}_static"), a + f"{x}_sconv.static_w",
                        lambda s, rank: W.cols(s[0], rank, hkv * d))
                    add(getattr(lay, f"{x}_wproj"), a + f"{x}_sconv.weight_proj",
                        lambda s, rank: T_(W.rows(s[0], rank, hkv * ops.CONV_TAPS)))
                    add(getattr(lay, f"{x}_norm"), g + f"{x}_input_norm.weight", lambda s, rank: s[0][:])
                add(lay.q_norm, g + "q_input_norm.weight", lambda s, rank: s[0][:])
            else:
                for x in ("k", "v"):
                    add(getattr(lay, f"{x}_conv"), a + f"{x}_sconv.weight",
                        lambda s, rank: f32(W.rows(s[0], rank, hkv * d)).squeeze(1))
                add(lay.in_norm, g + "attn_norm.weight", lambda s, rank: s[0][:])
            if lay.loop:
                for ours, theirs in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                    cg = g + f"controllers.{theirs}."
                    add(getattr(lay, f"gate_{ours}_down"), cg + "down_weight", lambda s, rank: T_(s[0][:]))
                    add(getattr(lay, f"gate_{ours}_forget"), cg + "forget_weight", lambda s, rank: T_(f32(s[0][:])))
                    add(getattr(lay, f"gate_{ours}_gain"), cg + "gain_weight", lambda s, rank: T_(f32(s[0][:])))
        return m

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        """Read this rank's share of every text-decoder tensor (``weights.py``). The vision tower, its projector
        and the speculator's weights are never named, so they are never read."""
        self._capture_block_size()
        self._expert_formats = W.expert_formats(checkpoint_path, self.config.num_layers)
        mappings = self._loaders_and_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(self.rank, self.world_size, self, mappings, device)
        # normalize odd float dtypes to bf16, but keep e4m3 (the fp8_experts codes) and fp32 as-is
        keep = (DTYPE, F32, torch.float8_e4m3fn)
        state = {k: (v.to(DTYPE) if v.dtype.is_floating_point and v.dtype not in keep else v)
                 for k, v in result.state_dict.items()}
        missing = set(dict(self.named_parameters())) - set(state)
        if missing:
            raise ValueError(f"Inkling 2 weights not loaded: {sorted(missing)[:8]} ({len(missing)} in all)")
        self.load_state_dict(state, strict=False, assign=True)
        # stacked projections (ops.fuse_projections): fewer, larger matmuls a visit; built once on the device
        for lay in self.layers:
            f = ops.fuse_projections({n: t for n, t in lay.named_parameters()})
            lay.fused = {k: f[k] for k in ("w_qside", "qside_sizes", "w_kv", "gate_qkv", "kv_conv") if k in f}
        if self.attn_kernel and self.attn_relfold and self.config.kv_heads_per_rank == 1:
            # the relfold decode kernel's r_proj, flipped and zero-padded by the longest context a decode reads.
            # Built on the CPU: an eager F.pad on the neuron device gave a wrong table (max |diff| 4.5 against the CPU,
            # GSM8K 0.01; measured 2026-12-30), torch.flip alone matched
            from .kernels import attn_decode as K4
            pad = self._relfold_pad()
            for lay in self.layers:
                lay.fused["r_tab"] = K4.rel_table(lay.r_proj.detach().cpu(), pad).to(lay.r_proj.device)
            logger.info("Inkling 2: relative-bias projection in the decode attention kernel (r_tab pad %d)", pad)
        # built here: the runner constructs the module on the meta device
        c = self.config
        mask = torch.zeros(c.lm_rows_per_rank, dtype=F32)
        mask[max(0, c.unpadded_vocab_size - self.rank * c.lm_rows_per_rank):] = torch.finfo(F32).min
        self.vocab_mask = mask.to(device)
