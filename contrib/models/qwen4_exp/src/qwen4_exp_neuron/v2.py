# SPDX-License-Identifier: Apache-2.0
"""Model Runner V2 interface of Qwen4-Exp (vllm-neuron 0.32 / Neuron 2.34 and 2.34.1).

The V2 runner owns the per-request state: every recurrent tensor is a page of the mamba state cache, addressed
through ``attn_metadata`` (``recurrent_state_read_page_ids`` / ``_write_page_ids`` / ``_cold`` / ``_write_valid_mask``
/ ``_prefill_checkpoint_offsets``). This module maps the model's state dict onto those pages; the layers keep their
explicit-state interface (``Qwen4ExpTextModel.forward(..., state, num_valid)``).

Recurrent cache entries (per rank):

- ``layers.{i}.linear_attn`` for every gated-DeltaNet layer: ``rec`` [Hv, Dk, Dv] fp32, ``conv`` [conv_dim, kernel]
  (sharded over the attention group).
- ``layers.{i}.ple.{j}`` (j < ple_parts) for every PLE layer: ``ngram_ctx`` [_ngram_slots] fp32 (the first
  ngram_size - 1 slots hold the request's last processed token ids; exact in fp32 because vocab < 2**24; EOS when
  cold) and ``ple_conv`` [_ple_split, (kernel - 1) * ngram_size] (part j of the hc * hidden channels), replicated on
  every rank. Both are padded to 2 KB (see _STATE_ROW_BYTES).

Every state is stored as fp32, so every state of a page starts on its dtype's alignment.

Prefix caching uses the align mode: a prefill step with ``recurrent_state_prefill_checkpoint_offsets`` writes
[R, 2, ...] = (state after ``offset`` inputs, final state); layers.CKPT_OFFSETS / CKPT_OUT carry the checkpoint
states. The MTP verify step writes one column per token (:func:`_forward_v2_mtp`).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, ClassVar, Literal

import torch

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, RecurrentLayerSpec

logger = logging.getLogger(__name__)

STATE_ALIGNMENT = 128  # gdn_cte chunk: a prefill resumed on this grid runs the cold run's chunks

# Long context, with MTP only; on by default (QWEN4_EXP_MTP_IDX_IN_TARGET=0 turns it off): the target declares the
# MTP draft layer's QSA indexer cache ``layers.{N}.self_attn.indexer`` (N = the target layer count). Past
# dense_attention_exact_len the draft has two caches of two spec types, and one vLLM KV cache group holds one spec type,
# so the V2 runner cannot put every draft layer in one full-attention group. With the switch the draft names only its
# K/V layer (mtp.py) and addresses the indexer cache with its K/V group's block table and slot mapping.
_MTP_IDX_IN_TARGET = os.environ.get("QWEN4_EXP_MTP_IDX_IN_TARGET", "1") != "0"

# Decode batch sizes that read the states with kernels/state_pages.py (see _read_states). The other batch sizes use
# the V2 row read.
_HWDGE_READ_BATCHES = frozenset({1, 2, 4, 8, 16})
# Split the rows of each state_pages_write DMA (the shim's split_rows). Set by the TP degree at model construction
# (model_bf16._apply_tp_options): on at TP 32.
_WRITE_SPLIT_ROWS = False
# True for a prefill step, False for a decode / verify step. forward_v2 and _forward_v2_mtp set it at the start of
# every step; the state read / write functions read it.
_STEP_IS_PREFILL: list = [None]


def _gdn_name(i: int) -> str:
    return f"layers.{i}.linear_attn"


def _ple_name(i: int, j: int = 0) -> str:
    return f"layers.{i}.ple.{j}"


def ple_parts(layer_types, num_mtp_layers: int = 0) -> int:
    """How many cache entries carry one PLE layer's state: the full-attention layer count, served MTP layers included.

    vLLM groups the layers of each cache spec type into groups of the smallest type's layer count
    (``_get_kv_cache_groups_uniform_page_size``). With one PLE entry, that count is 1, and the dense attention pages
    take most of the KV budget. Thus the PLE state is split over as many identical entries as there are full-attention
    layers (channels split, the last part padded; the n-gram context copied into every part), which keeps the group
    size at that count. The MTP draft adds one full-attention layer; counting it keeps one attention group with MTP
    (13 parts for the 48-layer checkpoint, 12 when the server does not run the draft).
    """
    return max(1, sum(1 for t in layer_types if t != "linear_attention") + int(num_mtp_layers or 0))


def _ple_parts_of(config) -> int:
    return ple_parts(config.layer_types, getattr(config, "num_mtp_layers", 0))


# The state read / write kernels move rows of the largest power-of-2 size that divides every state size and offset of
# a pool (mamba_state_row_width, at most 8 KB). The GDN conv state gives 2 KB rows. The PLE parts must not make the
# rows smaller: an n-gram context of [ngram_size - 1] fp32 alone gives 4-byte rows, which do not compile and are slow.
_STATE_ROW_BYTES = 2048
# Every recurrent state is stored as fp32 (the conv / ple_conv values are rounded to the model dtype first, so the
# stored values do not change). The pool carrier takes the smallest state dtype; with a bf16 conv state, the fp32 rec
# state is bitcast at every read and write, and some decode graphs do not compile.
_STATE_DTYPE = torch.float32


def _ngram_slots(ngram: int) -> int:
    """fp32 slots of the stored n-gram context: the last ``ngram - 1`` token ids, padded to 2 KB."""
    return max(ngram - 1, _STATE_ROW_BYTES // 4)


def _ple_split(channels: int, parts: int, cols: int = 1, itemsize: int = 2) -> int:
    """Channels of one PLE part: ceil(channels / parts), rounded up so that a part is a multiple of 2 KB."""
    rows = -(-channels // parts)
    unit = _STATE_ROW_BYTES // math.gcd(cols * itemsize, _STATE_ROW_BYTES)
    return -(-rows // unit) * unit


def _backend():
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    return MambaAttentionBackendEnum.GDN_ATTN


def recurrent_specs(text: dict, tp: int, attn_tp: int) -> list[RecurrentLayerSpec]:
    """The recurrent entries from the model config fields (the instance and the vLLM class hook use the same fields).

    ``text`` holds the ``Qwen4ExpConfig`` fields, not the raw HF text config: the PLE layer indices are derived there.
    """
    layer_types = text["layer_types"]
    hk, hv = text["linear_num_key_heads"] // attn_tp, text["linear_num_value_heads"] // attn_tp
    dk, dv = text["linear_key_head_dim"], text["linear_value_head_dim"]
    conv_dim, kernel = 2 * hk * dk + hv * dv, text["linear_conv_kernel_dim"]
    ngram = text["ngram_size"]
    hc_hidden = text["hc_count"] * text["hidden_size"]
    ple_state_len = (text["ple_conv_kernel_size"] - 1) * ngram
    ple_layers = set(text.get("ple_layer_indices") or [])
    specs = []
    for i, kind in enumerate(layer_types):
        if kind == "linear_attention":
            specs.append(RecurrentLayerSpec(
                name=_gdn_name(i), state_shapes=((hv, dk, dv), (conv_dim, kernel)),
                state_dtypes=(torch.float32, _STATE_DTYPE), state_names=("rec", "conv"), state_backend_type=_backend(),
                state_num_prefill_checkpoint_blocks=1, state_prefill_checkpoint_alignment=STATE_ALIGNMENT))
        if i in ple_layers:
            parts = ple_parts(layer_types, text.get("num_mtp_layers", 0))
            for j in range(parts):
                specs.append(RecurrentLayerSpec(
                    name=_ple_name(i, j), state_shapes=((_ngram_slots(ngram),),
                                                         (_ple_split(hc_hidden, parts, ple_state_len, _STATE_DTYPE.itemsize),
                                                          ple_state_len)),
                    state_dtypes=(torch.float32, _STATE_DTYPE), state_names=("ngram_ctx", "ple_conv"),
                    state_backend_type=_backend(), state_tp_replicated=tp > 1,
                    state_num_prefill_checkpoint_blocks=1, state_prefill_checkpoint_alignment=STATE_ALIGNMENT))
    return specs


_SPEC_FIELDS = ("layer_types", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                "linear_value_head_dim", "linear_conv_kernel_dim", "ngram_size", "hc_count", "hidden_size",
                "ple_conv_kernel_size", "ple_layer_indices", "num_mtp_layers")


def _spec_fields(config) -> dict:
    return {k: getattr(config, k) for k in _SPEC_FIELDS}


def _text_dict(hf_config) -> dict:
    """The spec fields of ``Qwen4ExpConfig``, built without a Neuron config (no distributed state needed)."""
    from .config import Qwen4ExpConfig

    return _spec_fields(Qwen4ExpConfig.from_configs(hf_config, None))


def _degrees_from_vllm_config(vllm_config) -> tuple[int, int]:
    """(TP, attention-group TP) that the worker will build: the attention group = TP / ep_degree with expert parallel."""
    tp = int(vllm_config.parallel_config.tensor_parallel_size or 1)
    attn_tp = tp
    if getattr(vllm_config.parallel_config, "enable_expert_parallel", False):
        add = getattr(vllm_config, "additional_config", None) or {}
        ep = int((add.get("neuron_config") or {}).get("ep_degree", 1) or 1)
        attn_tp = tp // ep if ep > 1 else tp
    return tp, attn_tp


class _StateCarrier(torch.nn.Module):
    """Holds one recurrent entry's bound cache; the V2 forward adapter finds it by ``state_cache_bases``."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None
        self.state_cache_group: int | None = None


# ── vLLM class (frontend / engine side): what makes ModelConfig treat the architecture as a text hybrid ─────────


class Qwen4ExpHybridHooks:
    """Class attributes and hooks that vLLM reads from the registered class (``is_hybrid``, the mamba state specs)."""

    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True
    supports_mamba_prefix_caching: ClassVar[Literal[True]] = True
    is_text_generation_model: ClassVar[bool] = True

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config) -> list:
        from vllm.v1.kv_cache_interface import MambaSpec

        from .config import mtp_layers_served

        text = _text_dict(vllm_config.model_config.hf_config)
        text["num_mtp_layers"] = mtp_layers_served(vllm_config, text["num_mtp_layers"])
        tp, attn_tp = _degrees_from_vllm_config(vllm_config)
        return [
            MambaSpec(block_size=-1, shapes=s.state_shapes, dtypes=s.state_dtypes, mamba_type=s.state_backend_type,
                      num_prefill_checkpoint_blocks=s.state_num_prefill_checkpoint_blocks,
                      prefill_checkpoint_alignment=s.state_prefill_checkpoint_alignment,
                      num_heads=s.state_num_heads, tokens_per_state=s.state_tokens_per_state,
                      tp_replicated=s.state_tp_replicated)
            for s in recurrent_specs(text, tp, attn_tp)
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes


# ── Instance side (the methods of model_bf16.Qwen4ExpForCausalLM) ────────────────────────────────────────────────


def _layer_specs(self) -> list[RecurrentLayerSpec]:
    c = self.config
    specs = recurrent_specs(_spec_fields(c), c.tp_size, c.attn_tp_size)
    # The analytic shapes must be the modules' (the runner checks the class hook and the model for equality).
    for i, layer in enumerate(self.model.layers):
        s = layer.init_state(1, c.torch_dtype, "meta")
        for spec in specs:
            if spec.name == _gdn_name(i):
                assert (tuple(s["rec"].shape[1:]), tuple(s["conv"].shape[1:])) == tuple(spec.state_shapes), spec
            if spec.name == _ple_name(i):
                ch, n = s["ple_conv"].shape[1:]
                assert tuple(spec.state_shapes[1]) == (
                    _ple_split(ch, _ple_parts_of(self.config), n, _STATE_DTYPE.itemsize), n), spec
    return specs


def get_kv_spec(self) -> KVSpec:
    layers = []
    for i, attn in self._attention_layers():
        layers.append(LayerSpec(name=f"layers.{i}.self_attn", num_kv_heads=attn.num_kv_heads,
                                head_size=attn.head_dim, dtype=self.config.torch_dtype))
        if not attn.dense:  # QSA indexer: one raw key per token, replicated on every rank
            layers.append(LayerSpec(name=f"layers.{i}.self_attn.indexer", num_kv_heads=1,
                                    head_size=self.config.indexer_head_dim, dtype=self.config.torch_dtype,
                                    key_only=True))
    layers += _layer_specs(self)
    spec = KVSpec(layers=layers)
    if _MTP_IDX_IN_TARGET and self.config.num_mtp_layers:  # only when the server runs the MTP draft
        attn = [a for _, a in self._attention_layers()]
        if attn and not attn[0].dense:  # the draft layer is QSA exactly when the target's are (same max_model_len rule)
            spec.layers.append(LayerSpec(name=f"layers.{len(self.model.layers)}.self_attn.indexer", num_kv_heads=1,
                                         head_size=self.config.indexer_head_dim, dtype=self.config.torch_dtype,
                                         key_only=True))
    return spec


def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
    """Bind the KV and state caches, then build what the first trace must not build: the device n-gram constants and
    the trace shims of the state kernels."""
    from vllm_neuron.functional.recurrent_state import prepare_mamba_state_cache_access

    from .model_bf16 import _device_ngram_consts_build

    for i, attn in self._attention_layers():
        name = f"layers.{i}.self_attn"
        if name not in kv_caches:
            raise KeyError(f"KV cache for layer {name} is not initialized. Allocate it before bind_kv_cache.")
        attn.k_cache, attn.v_cache = kv_caches[name][0], kv_caches[name][1]
        if not attn.dense:
            c = kv_caches[name + ".indexer"][0]
            attn.idx_cache = c.squeeze(0) if c.dim() == 5 else c
    if not hasattr(self, "v2_state"):
        self.v2_state = torch.nn.ModuleDict()
    groups: dict[tuple, int] = {}
    self._v2_groups: list[tuple[tuple[torch.Tensor, ...], list[str]]] = []
    for spec in _layer_specs(self):
        views = kv_caches.get(spec.name)
        if views is None:
            raise KeyError(f"The state cache for {spec.name} is not initialized. Allocate it before bind_kv_cache.")
        for view, shape, dtype in zip(views, spec.state_shapes, spec.state_dtypes, strict=True):
            if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                raise ValueError(f"{spec.name}: state view {tuple(view.shape[1:])} {view.dtype}, want {shape} {dtype}")
        bases, layout = prepare_mamba_state_cache_access(views)
        key = spec.name.replace(".", "_")
        if key not in self.v2_state:
            self.v2_state[key] = _StateCarrier(spec.name)
        carrier = self.v2_state[key]
        carrier.state_cache_bases, carrier.state_cache_layout = tuple(bases), layout
        gkey = tuple((b.device, b.untyped_storage()._cdata) for b in bases)
        if gkey not in groups:
            groups[gkey] = len(self._v2_groups)
            self._v2_groups.append((tuple(bases), []))
        carrier.state_cache_group = groups[gkey]
        self._v2_groups[groups[gkey]][1].append(key)
    logger.info("[qwen4_exp] V2 state cache: %d recurrent entries in %d pools",
                len(self.v2_state), len(self._v2_groups))
    # Build the n-gram constants before the first trace: built in a traced graph, they make the guard of that graph
    # fail on the next call (a recompile under fail_on_recompile).
    device = next(iter(self.v2_state.values())).state_cache_bases[0].device
    _device_ngram_consts_build(self, device)
    _prewarm_conv_state_copy(self)
    _prewarm_page_reads(self)
    _prewarm_page_writes(self)


def _token_valid_mask(positions: torch.Tensor, row_active: torch.Tensor) -> torch.Tensor:
    """Real tokens of a runner-padded [rows, seq] batch: consecutive positions (padding repeats / restarts)."""
    seq = positions.shape[1]
    index = torch.arange(seq, dtype=positions.dtype, device=positions.device)
    return (positions == positions[:, :1] + index[None, :]) & row_active[:, None]


# ── State reads ────────────────────────────────────────────────────────────────────────────────────────────────────


def _read_states_grouped(self, attn_metadata, rows: int) -> dict[str, list[torch.Tensor]]:
    """The V2 row read: every state of a pool in one row read."""
    from vllm_neuron.functional.recurrent_state import read_mamba_state_pages_grouped

    out: dict[str, list[torch.Tensor]] = {}
    for bases, keys in self._v2_groups:
        reads = []
        for key in keys:
            md = attn_metadata[self.v2_state[key].name]
            page_ids = md["recurrent_state_read_page_ids"].to(torch.int32)
            if tuple(page_ids.shape) != (rows, 1):
                raise ValueError(f"{key}: read pages {tuple(page_ids.shape)}, want ({rows}, 1)")
            reads.append((self.v2_state[key].state_cache_layout, page_ids, md["recurrent_state_cold"].to(torch.bool)))
        for key, pages in zip(keys, read_mamba_state_pages_grouped(bases, tuple(reads)), strict=True):
            out[key] = pages
    return out


def _read_states(self, attn_metadata, rows: int) -> dict[str, list[torch.Tensor]]:
    """The states of one step.

    Decode steps of the batch sizes in _HWDGE_READ_BATCHES read with kernels/state_pages.py (one hardware-DGE DMA for
    each request and state, on the Sync queue) in place of the V2 row kernel (an indirect DMA with software
    descriptors on GpSimd, which keeps GpSimd busy for a large part of each decode step). Each GDN conv state of a
    decode step then goes through kernels/conv_state_copy (one HBM-to-HBM DMA: [B, C*K] fp32 -> [B, C, K] model dtype).
    A reshape of the conv state to [B, C, K] before the model makes the compiler split every hyper-connection matmul on
    its output columns; a kernel call is a boundary for that analysis. The PLE conv state goes through the kernel in
    _conv_state_in. Prefill steps keep the V2 read.
    """
    if _STEP_IS_PREFILL[0] is False and rows in _HWDGE_READ_BATCHES:
        out = _read_states_hwdge(self, attn_metadata, rows)
    else:
        out = _read_states_grouped(self, attn_metadata, rows)
    if _STEP_IS_PREFILL[0] is not False:
        return out
    dtype = self.config.torch_dtype
    ple_keys = {_ple_name(i, j).replace(".", "_") for i, layer in enumerate(self.model.layers) if layer.ple is not None
                for j in range(_ple_parts_of(self.config))}
    for bases, keys in self._v2_groups:
        for key in keys:
            layout = self.v2_state[key].state_cache_layout
            if key in ple_keys or len(layout) < 2 or len(layout[1][2]) != 3:
                continue  # PLE parts: the whole PLE conv state goes through the kernel in _conv_state_in
            pages = list(out[key])
            b, c, k = pages[1].shape
            pages[1] = _conv_state_copy_call(pages[1].reshape(b, c * k), c, k, dtype)
            out[key] = pages
    return out


def _read_ple_contexts(self, attn_metadata, rows: int) -> dict[int, torch.Tensor]:
    """Read only ``ngram_ctx`` (the first state) of part 0 of each PLE layer: {layer index: [rows, ngram_size - 1]}.

    The n-gram ids need only this context. With the host PLE table the forward breaks the graph after the ids, and a
    full state read before the break makes the first graph return every state, which can overflow SBUF. The other
    states are read after the break.
    """
    from vllm_neuron.functional.recurrent_state import read_mamba_state_pages_grouped

    by_group: dict[int, list[tuple[int, str]]] = {}
    for i, layer in enumerate(self.model.layers):
        if layer.ple is not None:
            key = _ple_name(i).replace(".", "_")
            by_group.setdefault(self.v2_state[key].state_cache_group, []).append((i, key))
    out: dict[int, torch.Tensor] = {}
    for g, items in by_group.items():
        bases = self._v2_groups[g][0]
        reads = []
        for _i, key in items:
            md = attn_metadata[self.v2_state[key].name]
            page_ids = md["recurrent_state_read_page_ids"].to(torch.int32)
            if tuple(page_ids.shape) != (rows, 1):
                raise ValueError(f"{key}: read pages {tuple(page_ids.shape)}, want ({rows}, 1)")
            reads.append((self.v2_state[key].state_cache_layout[:1], page_ids,
                          md["recurrent_state_cold"].to(torch.bool)))
        for (i, _key), pages in zip(items, read_mamba_state_pages_grouped(bases, tuple(reads)), strict=True):
            out[i] = pages[0]
    return out


# ── State writes ───────────────────────────────────────────────────────────────────────────────────────────────────


def _write_states_grouped(self, attn_metadata, states: dict[str, tuple[torch.Tensor, ...]]) -> None:
    from vllm_neuron.functional.recurrent_state import write_mamba_state_pages_grouped

    for bases, keys in self._v2_groups:
        updates = []
        for key in keys:
            md = attn_metadata[self.v2_state[key].name]
            updates.append((self.v2_state[key].state_cache_layout,
                            md["recurrent_state_write_page_ids"].to(torch.int32), states[key]))
        write_mamba_state_pages_grouped(bases, tuple(updates))


def _write_states(self, attn_metadata, states: dict[str, tuple[torch.Tensor, ...]]) -> None:
    """The new states of one step.

    Decode / verify steps write with kernels/state_pages.state_pages_write: one kernel call for each carrier base
    (every state of the group; several in-place calls on one base made the compiler copy the base), one hardware-DGE
    DMA on the Sync queue for each request and state, and no concatenate of the states. The V2 write uses an indirect
    DMA with software descriptors on GpSimd. An invalid (padding) request writes the null page 0; in decode only
    padding requests read page 0 (V2 sets cold only when no token is computed), and their results are not used.
    A verify step writes C columns (the state after token j in column j): each (request, column) pair is one page, so
    the write is the same kernel call with R * C rows. Prefill steps keep the V2 write.
    """
    if _STEP_IS_PREFILL[0] is not False:
        return _write_states_grouped(self, attn_metadata, states)
    from vllm_neuron.model.kv_cache import mamba_state_page_ids

    from .state_layout import state_layout_in_base, validate_layout

    for bases, keys in self._v2_groups:
        widths = _group_row_widths(bases, self, keys)
        per_base: dict[int, list] = {}
        for key in keys:
            st = self.v2_state[key]
            layout = st.state_cache_layout
            pages = attn_metadata[st.name]["recurrent_state_write_page_ids"].to(torch.int32)
            pid = mamba_state_page_ids(pages, validate_layout(bases, layout)).reshape(-1).to(torch.int64)
            n = pid.shape[0]  # R * C pages
            for (base_index, dtype, shape, stride, offset), value in zip(layout, states[key], strict=True):
                base = bases[base_index]
                bshape, bstride, boff = state_layout_in_base(base, dtype, shape, stride, offset)
                w = widths[base_index]
                packed = value.reshape(n, *shape[1:]).to(dtype).contiguous()
                if packed.dtype != base.dtype:
                    packed = packed.view(base.dtype)
                first = (boff + pid * int(bstride[0])).to(torch.int32)  # element offsets into the 1-D base
                per_base.setdefault(base_index, []).append((first, packed.reshape(n, -1), bshape[1] // w))
        for base_index, items in per_base.items():
            _page_write_call(bases[base_index], torch.cat([f for f, _, _ in items]).reshape(1, -1), [s for _, s, _ in items],
                             tuple(r for _, _, r in items), widths[base_index])
    return None


def _check_modes(md: dict) -> None:
    from vllm_neuron.model.kv_cache import RECURRENT_STATE_CHECKPOINT_EACH_TOKEN

    if md.get(RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, False):
        raise NotImplementedError("qwen4_exp V2: this forward has no per-token state checkpoints. Enable the MTP "
                                  "hidden states (enable_mtp_hidden_states) for a verify step.")
    columns = md["recurrent_state_write_page_ids"].shape[1]
    want = 2 if md.get("recurrent_state_prefill_checkpoint_offsets") is not None else 1
    if columns != want:
        raise ValueError(f"qwen4_exp V2: {columns} state write columns, the step needs {want}. "
                         "Use one column, or a checkpoint column and a final column.")


_OOB = [0]


@torch._dynamo.disable
def _host_ple_rows(model, ids: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Host-placed PLE table (TP < 32): the n-gram ids (computed in the graph) to the host, the rows gathered from
    the memory-mapped table, back to the device. Dynamo breaks the graph here (the model declares explicit compile
    regions and no full-graph compile when the table is on the host)."""
    from . import ple_host

    st = ple_host.state(model)
    out = {}
    for i, t in ids.items():
        lay = st.layers[i]
        if lay.table is None:
            raise RuntimeError(f"host PLE layer {i} has no table. Call load_weights first.")
        # Copy to the host first, then cast: the Neuron device-to-host copy needs the same dtype on both sides.
        ids_host = t.reshape(-1, t.shape[-1]).to("cpu").to(torch.int64)
        # The V2 parallel trace runs the forward without the device part, so the ids read back there are not valid;
        # the rows of that pass are never used. Keep them in the table and count it (a real step has valid ids: the
        # hash is taken modulo the table rows).
        bad = (ids_host < 0) | (ids_host >= lay.table.num_rows)
        if bool(bad.any()):
            _OOB[0] += 1
            if _OOB[0] <= 3:
                logger.warning("[qwen4_exp] host PLE: %d n-gram ids are outside the table (trace pass %d). The "
                               "rows are clamped; a trace pass does not use them.", int(bad.sum()), _OOB[0])
            ids_host = ids_host.clamp(0, lay.table.num_rows - 1)
        rows = lay.table.gather(ids_host)
        out[i] = rows.view(*t.shape[:-1], -1).to(t.device)  # same dtype on both sides (uint8 / model dtype)
    return out


def _conv_state_in(conv: torch.Tensor, dtype: torch.dtype, is_prefill: bool) -> torch.Tensor:
    """A conv state for the model, in the model dtype. The PLE conv state of a decode step (its fp32 parts,
    concatenated) goes through kernels/conv_state_copy (see _read_states)."""
    if not is_prefill and conv.dtype != dtype and conv.dim() == 3:
        b, c, k = conv.shape
        return _conv_state_copy_call(conv.reshape(b, c * k), c, k, dtype)
    return conv.to(dtype)


def _ple_ngram_inputs(self, attn_metadata, ids, valid, rows: int, seq: int):
    """The n-gram ids of each PLE layer and its context (``(ngram, ple_ctx)``)."""
    from .model_bf16 import _device_ngram_consts
    from .ngram_device import ngram_ids_from_windows, windows_from_context

    ctx_pages = _read_ple_contexts(self, attn_metadata, rows)
    eos = self.config.eos_token_id
    ngram, ple_ctx = {}, {}
    consts = _device_ngram_consts(self, ids.device)
    toks = ids.to(torch.int32).clamp(0, self.config.vocab_size - 1)  # padding / warmup tokens can be any value
    for i, layer in enumerate(self.model.layers):
        if layer.ple is not None:
            ctx_f = ctx_pages[i][:, : self.config.ngram_size - 1]  # every part holds the same context: read part 0
            cold = attn_metadata[_ple_name(i)]["recurrent_state_cold"].to(torch.bool)
            # A padding / warmup row reads the null page, whose device memory is not initialized: keep the values in
            # the token range (NaN -> EOS), so the n-gram ids stay inside the table. A real row holds token ids, which
            # the clamp keeps unchanged.
            ctx_f = torch.nan_to_num(ctx_f, nan=float(eos), posinf=float(eos), neginf=float(eos))
            ctx_f = ctx_f.clamp(0, self.config.vocab_size - 1)
            ctx = torch.where(cold.view(-1, 1), torch.full_like(ctx_f, float(eos)), ctx_f).to(torch.int32)
            c = consts[i]
            win = windows_from_context(c, ctx[:, ctx.shape[1] - c.context_len:], toks)
            win = torch.where(valid.reshape(-1, 1), win, torch.full_like(win, eos))
            ngram[i] = ngram_ids_from_windows(c, win).view(rows, seq, -1)
            ple_ctx[i] = ctx
    return ngram, ple_ctx, toks


def _layer_states(self, attn_metadata, pages, is_prefill: bool) -> list[dict]:
    from .layers import FULL_ATTENTION

    state = []
    for i, layer in enumerate(self.model.layers):
        s = {}
        if layer.layer_type == FULL_ATTENTION:
            s["paged"] = attn_metadata[f"layers.{i}.self_attn"]
            s["paged_idx"] = attn_metadata.get(f"layers.{i}.self_attn.indexer")
        else:
            rec, conv = pages[_gdn_name(i).replace(".", "_")]
            s["rec"], s["conv"] = rec, _conv_state_in(conv, self.config.torch_dtype, is_prefill)
        if layer.ple is not None:
            nparts = _ple_parts_of(self.config)
            ple_conv = torch.cat([pages[_ple_name(i, j).replace(".", "_")][1] for j in range(nparts)], dim=1)
            s["ple_conv"] = _conv_state_in(ple_conv[:, : layer.ple.conv1d.in_channels], self.config.torch_dtype, is_prefill)
        state.append(s)
    return state


def _ple_writes(self, writes, i, ple_conv, new_ctx):
    """Pad the n-gram context and the PLE conv state of layer i and split them over the PLE parts."""
    slots = _ngram_slots(self.config.ngram_size)
    if new_ctx.shape[-1] < slots:
        new_ctx = torch.nn.functional.pad(new_ctx, (0, slots - new_ctx.shape[-1]))
    nparts = _ple_parts_of(self.config)
    width = _ple_split(ple_conv.shape[-2], nparts, ple_conv.shape[-1], ple_conv.element_size())
    pad = width * nparts - ple_conv.shape[-2]
    if pad:
        ple_conv = torch.cat([ple_conv, ple_conv.new_zeros(*ple_conv.shape[:-2], pad, ple_conv.shape[-1])], dim=-2)
    for j in range(nparts):
        writes[_ple_name(i, j).replace(".", "_")] = (new_ctx, ple_conv[..., j * width:(j + 1) * width, :])


def forward_v2(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    attn_metadata: dict | None = None,
    sampling_positions: torch.Tensor | None = None,
    sampling_params: torch.Tensor | None = None,
    logit_mask: torch.Tensor | None = None,
    rank: torch.Tensor | None = None,
    spec_decode_metadata=None,
    inputs_embeds=None,
    **kwargs: Any,
):
    """One V2 step: flat ``[T]`` inputs (one row per request, rows equally padded); returns (sampled, logits)."""
    from . import layers as L
    from . import ple_host
    from .layers import FULL_ATTENTION
    from .model_bf16 import all_gather_last
    from .parallel import sharded_lookup

    if spec_decode_metadata is not None:
        raise NotImplementedError("qwen4_exp V2: this forward has no speculative decoding. Enable the MTP hidden "
                                  "states (enable_mtp_hidden_states).")
    first = self.v2_state[next(iter(self.v2_state))].name
    md0 = attn_metadata[first]
    _check_modes(md0)
    rows = md0["block_table_tensor"].shape[0]
    t = input_ids.shape[0]
    _STEP_IS_PREFILL[0] = bool(t // rows > 1)
    if t % rows:
        raise ValueError(f"{t} tokens do not divide by {rows} rows. Pad each row to the same length.")
    seq = t // rows
    is_prefill = seq > 1
    ids = input_ids.long().view(rows, seq)
    pos = positions.long().view(rows, seq)
    row_active = md0["recurrent_state_write_valid_mask"].to(torch.bool).any(dim=1)
    valid = _token_valid_mask(pos, row_active)
    num_valid = valid.to(torch.int32).sum(dim=1)

    offsets = md0.get("recurrent_state_prefill_checkpoint_offsets")
    ckpt = offsets.reshape(-1).to(torch.int64) if (offsets is not None and is_prefill) else None
    if offsets is not None and not is_prefill:
        raise ValueError("qwen4_exp V2: a prefill checkpoint offset came with a decode step. Send offsets only "
                         "with a prefill step.")
    ngram, ple_ctx, toks = _ple_ngram_inputs(self, attn_metadata, ids, valid, rows, seq)

    embeds = None
    if ple_host.is_host(self):
        # Look up the token rows before the host PLE graph break too: in a large decode graph the vocab-sharded lookup
        # does not compile (NCC_EBIR026); in the small first graph it compiles.
        embeds = sharded_lookup(self.model.embed_tokens.weight, ids, self.config.tp)
        ngram = _host_ple_rows(self, ngram)  # ids -> gathered rows (HostPLENGramEmbedding decodes them)
    # After the host PLE graph break: the full state reads go into the model graph.
    pages = _read_states(self, attn_metadata, rows)
    state = _layer_states(self, attn_metadata, pages, is_prefill)

    L.CKPT_OFFSETS[0], L.CKPT_OUT = ckpt, {}
    try:
        hidden, new_state = self.model(ids, pos, ngram, state, num_valid, is_decode=not is_prefill, embeds=embeds)
        ckpt_out = L.CKPT_OUT
    finally:
        L.CKPT_OFFSETS[0], L.CKPT_OUT = None, {}

    def stacked(at_ckpt, final):  # [R, 2, ...]: (state after `offset` inputs, final state)
        return final if ckpt is None else torch.stack((at_ckpt.to(final.dtype), final), dim=1)

    writes: dict[str, tuple[torch.Tensor, ...]] = {}
    for i, layer in enumerate(self.model.layers):
        s = new_state[i]
        if layer.layer_type != FULL_ATTENTION:
            rec, conv = s["rec"].float(), s["conv"].to(self.config.torch_dtype).to(_STATE_DTYPE)
            if ckpt is not None:
                rec_c, conv_c = ckpt_out[id(layer.linear_attn)]
                rec, conv = stacked(rec_c, rec), stacked(conv_c.to(self.config.torch_dtype), conv)
            writes[_gdn_name(i).replace(".", "_")] = (rec, conv)
        if layer.ple is not None:
            ctx = ple_ctx[i]
            w = ctx.shape[1]
            seq_all = torch.cat([ctx, toks], dim=1)
            ar = torch.arange(w, device=ids.device, dtype=torch.int64).view(1, w)

            def ctx_after(count, seq_all=seq_all, ar=ar):  # defaults, not closure cells (graph outputs)
                return torch.gather(seq_all, 1, count.clamp(min=0).to(torch.int64).view(-1, 1) + ar).to(torch.float32)

            new_ctx, ple_conv = ctx_after(num_valid), s["ple_conv"].to(self.config.torch_dtype).to(_STATE_DTYPE)
            if ckpt is not None:
                new_ctx = stacked(ctx_after(ckpt), new_ctx)
                ple_conv = stacked(ckpt_out[id(layer.ple)].to(self.config.torch_dtype), ple_conv)
            _ple_writes(self, writes, i, ple_conv, new_ctx)
    _write_states(self, attn_metadata, writes)

    hidden = hidden.reshape(t, -1)
    if is_prefill or hidden.shape[0] != sampling_positions.shape[0]:
        hidden = torch.index_select(hidden, 0, sampling_positions.to(torch.int64))
    logits = self.lm_head(hidden)
    if self._sampler is None or sampling_params is None:
        return all_gather_last(logits, self.config.tp)
    sampled = self._sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
    return sampled, (all_gather_last(logits, self.config.tp) if self._gather_logits else None)


# ── MTP speculative decoding on Model Runner V2 ────────────────────────────────────────────────────────────────────
# vllm-neuron 0.32 serves MTP for a hybrid target (NeuronMTPSpeculator, worker/v2/spec_decode/mtp). The contract:
# - The target declares ``supports_recurrent_state_checkpoints`` and ``enable_mtp_hidden_states()``.
# - A verify step has R rows of K + 1 tokens. Its recurrent metadata sets RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, and
#   the write pages have C columns (C <= K + 1): column j keeps the state after token j of the row. The runner commits
#   the page of the last accepted token (it switches page ids; the model copies nothing).
# - With the MTP hidden states on, forward returns (sampled tokens [T], hidden [T, width], gathered logits or None)
#   for prefill and verify. This model's draft reads the pre-final-mixer streams [T, hc * H] (mtp.py), so
#   width = hc * H.


def _check_modes_mtp(md: dict, seq: int) -> bool:
    """Check the recurrent write columns of one step. Return True for a verify step (one checkpoint per token)."""
    from vllm_neuron.model.kv_cache import RECURRENT_STATE_CHECKPOINT_EACH_TOKEN

    verify = md.get(RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, False)
    if not isinstance(verify, bool):
        raise TypeError("qwen4_exp V2: the per-token checkpoint flag is not a bool. Pass True or False.")
    columns = md["recurrent_state_write_page_ids"].shape[1]
    offsets = md.get("recurrent_state_prefill_checkpoint_offsets")
    if verify:
        if offsets is not None:
            raise ValueError("qwen4_exp V2: a verify step came with prefill checkpoint offsets. Use one checkpoint mode.")
        if not 1 <= columns <= seq:
            raise ValueError(f"qwen4_exp V2: a verify step of {seq} tokens per row has {columns} state write columns. "
                             f"Use 1 to {seq} columns.")
        return True
    want = 2 if offsets is not None else 1
    if columns != want:
        raise ValueError(f"qwen4_exp V2: {columns} state write columns, the step needs {want}. "
                         "Use one column, or a checkpoint column and a final column.")
    return False


def _forward_v2_mtp(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    attn_metadata: dict | None = None,
    sampling_positions: torch.Tensor | None = None,
    sampling_params: torch.Tensor | None = None,
    logit_mask: torch.Tensor | None = None,
    rank: torch.Tensor | None = None,
    spec_decode_metadata=None,
    inputs_embeds=None,
    **kwargs: Any,
):
    """:func:`forward_v2` for MTP: a verify step keeps the state after each token, and the result holds the streams.

    Returns ``(sampled [T or R], streams [T, hc * H], gathered logits or None)``. The runner applies the rejection
    itself (verify_adapter.greedy_accept), so ``spec_decode_metadata`` is not used.
    """
    from . import layers as L
    from . import ple_host
    from .layers import FULL_ATTENTION, verify_decoder_layer
    from .model_bf16 import all_gather_last
    from .parallel import sharded_lookup

    first = self.v2_state[next(iter(self.v2_state))].name
    md0 = attn_metadata[first]
    rows = md0["block_table_tensor"].shape[0]
    t = input_ids.shape[0]
    if t % rows:
        raise ValueError(f"{t} tokens do not divide by {rows} rows. Pad each row to the same length.")
    seq = t // rows
    verify = _check_modes_mtp(md0, seq)
    is_prefill = seq > 1 and not verify
    _STEP_IS_PREFILL[0] = bool(is_prefill)
    ids = input_ids.long().view(rows, seq)
    pos = positions.long().view(rows, seq)
    row_active = md0["recurrent_state_write_valid_mask"].to(torch.bool).any(dim=1)
    valid = _token_valid_mask(pos, row_active)
    num_valid = valid.to(torch.int32).sum(dim=1)
    columns = md0["recurrent_state_write_page_ids"].shape[1]

    offsets = md0.get("recurrent_state_prefill_checkpoint_offsets")
    ckpt = offsets.reshape(-1).to(torch.int64) if (offsets is not None and is_prefill) else None
    if offsets is not None and not is_prefill:
        raise ValueError("qwen4_exp V2: a prefill checkpoint offset came with a decode step. Send offsets only "
                         "with a prefill step.")
    ngram, ple_ctx, toks = _ple_ngram_inputs(self, attn_metadata, ids, valid, rows, seq)

    embeds = None
    if ple_host.is_host(self):
        embeds = sharded_lookup(self.model.embed_tokens.weight, ids, self.config.tp)
        ngram = _host_ple_rows(self, ngram)
    pages = _read_states(self, attn_metadata, rows)
    state = _layer_states(self, attn_metadata, pages, is_prefill)

    # The layers of Qwen4ExpTextModel.forward, without the final mixer: the draft reads the streams before it.
    text = self.model
    streams = sharded_lookup(text.embed_tokens.weight, ids, self.config.tp) if embeds is None else embeds
    streams = streams.repeat(1, 1, self.config.hc_count)
    new_state, cands = [], []
    L.CKPT_OFFSETS[0], L.CKPT_OUT = ckpt, {}
    try:
        for i, layer in enumerate(text.layers):
            if verify:
                streams, s, c = verify_decoder_layer(layer, streams, pos, ngram.get(i), state[i])
                cands.append(c)
            else:
                streams, s = layer(streams, pos, ngram.get(i), state[i], num_valid, not is_prefill)
            new_state.append(s)
        ckpt_out = L.CKPT_OUT
    finally:
        L.CKPT_OFFSETS[0], L.CKPT_OUT = None, {}
    hidden = text.hyper_connection_mixer(streams)

    def stacked(at_ckpt, final):  # [R, 2, ...]: (state after `offset` inputs, final state)
        return final if ckpt is None else torch.stack((at_ckpt.to(final.dtype), final), dim=1)

    writes: dict[str, tuple[torch.Tensor, ...]] = {}
    for i, layer in enumerate(text.layers):
        s = new_state[i]
        if layer.layer_type != FULL_ATTENTION:
            if verify:  # [R, C, ...]: the state after token j in column j
                rec = cands[i]["rec"][:, :columns].float()
                conv = cands[i]["conv"][:, :columns].to(self.config.torch_dtype).to(_STATE_DTYPE)
            else:
                rec, conv = s["rec"].float(), s["conv"].to(self.config.torch_dtype).to(_STATE_DTYPE)
                if ckpt is not None:
                    rec_c, conv_c = ckpt_out[id(layer.linear_attn)]
                    rec, conv = stacked(rec_c, rec), stacked(conv_c.to(self.config.torch_dtype), conv)
            writes[_gdn_name(i).replace(".", "_")] = (rec, conv)
        if layer.ple is not None:
            ctx = ple_ctx[i]
            w = ctx.shape[1]
            seq_all = torch.cat([ctx, toks], dim=1)
            ar = torch.arange(w, device=ids.device, dtype=torch.int64).view(1, w)

            def ctx_after(count, seq_all=seq_all, ar=ar):  # defaults, not closure cells (graph outputs)
                return torch.gather(seq_all, 1, count.clamp(min=0).to(torch.int64).view(-1, 1) + ar).to(torch.float32)

            if verify:
                new_ctx = torch.stack([ctx_after(torch.minimum(num_valid, torch.full_like(num_valid, j + 1)))
                                       for j in range(columns)], dim=1)  # [R, C, w]
                ple_conv = cands[i]["ple_conv"][:, :columns].to(self.config.torch_dtype).to(_STATE_DTYPE)
            else:
                new_ctx, ple_conv = ctx_after(num_valid), s["ple_conv"].to(self.config.torch_dtype).to(_STATE_DTYPE)
                if ckpt is not None:
                    new_ctx = stacked(ctx_after(ckpt), new_ctx)
                    ple_conv = stacked(ckpt_out[id(layer.ple)].to(self.config.torch_dtype), ple_conv)
            _ple_writes(self, writes, i, ple_conv, new_ctx)
    _write_states(self, attn_metadata, writes)

    hidden = hidden.reshape(t, -1)
    flat_streams = streams.reshape(t, -1)  # every token: the draft input (prefill and verify)
    if sampling_positions is not None and (is_prefill or hidden.shape[0] != sampling_positions.shape[0]):
        hidden = torch.index_select(hidden, 0, sampling_positions.to(torch.int64))
    logits = self.lm_head(hidden)
    if self._sampler is None or sampling_params is None:
        return all_gather_last(logits, self.config.tp), flat_streams
    sampled = self._sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
    return sampled, flat_streams, (all_gather_last(logits, self.config.tp) if self._gather_logits else None)


def enable_mtp_hidden_states(self) -> None:
    """Return the pre-final-mixer streams for the MTP draft (SupportsMTPHiddenStates)."""
    import types

    self.return_mtp_hidden_states = True
    # NOTE(core): the V2 runner sets one draft hidden state for MTP; platform_compat reads this count after the
    # draft load (the draft reads hc_count streams of hidden_size).
    self.mtp_hidden_state_count = int(self.config.hc_count)
    self.forward = types.MethodType(_forward_v2_mtp, self)
    logger.info("[qwen4_exp] MTP hidden states on: forward returns the streams [T, %d x %d]",
                self.mtp_hidden_state_count, self.config.hidden_size)


# ── Kernel shims of the state reads / writes ───────────────────────────────────────────────────────────────────────
# Each shim is built once for one shape, at bind_kv_cache time, so that the traced forward never builds one.
# The shims take the launch grid and the page layout from state_layout.py (copies of private helpers of
# vllm_neuron.functional.recurrent_state).
_CONV_COPY_SHIMS: dict = {}
_PAGE_READ_SHIMS: dict = {}
_PAGE_WRITE_SHIMS: dict = {}


def _build_conv_state_copy_shim(channels: int, taps: int, dtype: torch.dtype):
    """Build (once) the traced kernel for one conv-state shape."""
    import hashlib
    import inspect

    import nki
    import nki.language as nl

    from .kernels import conv_state_copy as kmod

    key = (channels, taps, str(dtype).split(".")[-1])  # plain values: Dynamo rebuilds the lookup as source
    if key in _CONV_COPY_SHIMS:
        return _CONV_COPY_SHIMS[key]
    nl_dtype = {torch.bfloat16: nl.bfloat16, torch.float32: nl.float32}[dtype]
    digest = hashlib.sha256(inspect.getsource(kmod).encode()).hexdigest()[:12]

    def trace(rows):
        return kmod.conv_state_copy(rows, channels=channels, taps=taps, out_dtype=nl_dtype)

    trace.__name__ = trace.__qualname__ = f"q38_conv_state_copy_c{channels}_k{taps}_{str(dtype).split('.')[-1]}_{digest}"
    _CONV_COPY_SHIMS[key] = nki.jit(mode="trace")(trace)
    return _CONV_COPY_SHIMS[key]


def _prewarm_conv_state_copy(model) -> None:
    """Build the conv_state_copy shims for every conv-state shape of the bound state layouts."""
    dtype = model.config.torch_dtype
    for st in getattr(model, "v2_state", {}).values():
        layout = st.state_cache_layout
        if layout is not None and len(layout) >= 2 and len(layout[1][2]) == 3:
            _build_conv_state_copy_shim(int(layout[1][2][1]), int(layout[1][2][2]), dtype)
    for layer in getattr(getattr(model, "model", None), "layers", []):
        if getattr(layer, "ple", None) is not None:  # the concatenated PLE conv state (_conv_state_in)
            _build_conv_state_copy_shim(int(layer.ple.conv1d.in_channels), int(layer.ple.state_len), dtype)
    logger.info("[qwen4_exp] conv_state_copy shims: %s", sorted(_CONV_COPY_SHIMS))


def _conv_state_copy_call(x2d: torch.Tensor, channels: int, taps: int, dtype: torch.dtype) -> torch.Tensor:
    from vllm_neuron import envs

    from .kernels import conv_state_copy as kmod

    if envs.VLLM_NEURON_CPU_MODE:
        return kmod.conv_state_copy_torch_ref(x2d, channels, taps, dtype)
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki
    from .state_layout import row_kernel_grid

    shim = _CONV_COPY_SHIMS.get((channels, taps, str(dtype).split(".")[-1]))
    if shim is None:
        raise RuntimeError(f"conv_state_copy has no shim for ({channels}, {taps}, {dtype}). "
                           "Build it before the trace (_prewarm_conv_state_copy in bind_kv_cache).")
    caller = wrap_nki(shim)[row_kernel_grid()]
    out = nki_kernel_wrapper(kernel_idx=caller.kernel_idx, grid=caller.grid, backend_config="", operand_output_aliases={},
                             args=(x2d.contiguous(),), arg_names=caller.kernel_arg_names, constant_args_key=-1)
    return out[0] if isinstance(out, (tuple, list)) else out


def _group_row_widths(bases, model, keys) -> dict[int, int]:
    """The row width of each base for one read of the group, as the V2 read computes it (it divides each base)."""
    from vllm_neuron.functional.recurrent_state import mamba_state_row_width

    from .state_layout import state_layout_in_base

    per_base: dict[int, list] = {}
    for key in keys:
        for base_index, dtype, shape, stride, offset in model.v2_state[key].state_cache_layout:
            per_base.setdefault(base_index, []).append(
                state_layout_in_base(bases[base_index], dtype, shape, stride, offset))
    return {i: mamba_state_row_width(lays, bases[i].element_size()) for i, lays in per_base.items()}


_PAGE_DMA_ROW_BYTES = 65536


def _page_chunk_rows(rows_per_page: int, width: int, dname: str) -> int:
    """Rows of the state page in one DMA descriptor row of the page kernels (up to 64 KB). With one 2 KB row per
    descriptor row, a 384 KB recurrent state page is 192 descriptor rows, and the read is descriptor-bound."""
    itemsize = {"float32": 4, "bfloat16": 2, "float16": 2, "int32": 4, "int8": 1, "uint8": 1}.get(dname, 4)
    k = 1
    while rows_per_page % (k * 2) == 0 and k * 2 * width * itemsize <= _PAGE_DMA_ROW_BYTES:
        k *= 2
    return k


def _page_read_plans(model):
    """(rows per page, row width, base dtype name) for each state of the bound layouts."""
    from .state_layout import state_layout_in_base

    plans = set()
    for bases, keys in getattr(model, "_v2_groups", ()):
        widths = _group_row_widths(bases, model, keys)
        for key in keys:
            for base_index, dtype, shape, stride, offset in model.v2_state[key].state_cache_layout:
                bshape, _bstride, _boff = state_layout_in_base(bases[base_index], dtype, shape, stride, offset)
                w = widths[base_index]
                plans.add((bshape[1] // w, w, str(bases[base_index].dtype).split(".")[-1]))
    return sorted(plans)


def _build_page_read_shim(rows_per_page: int, width: int, dname: str):
    """Build (once) the traced state_pages_read kernel for one page shape."""
    import hashlib
    import inspect

    import nki

    from .kernels import state_pages as kmod

    key = (rows_per_page, width, dname)  # plain values: Dynamo rebuilds the lookup as source
    if key in _PAGE_READ_SHIMS:
        return _PAGE_READ_SHIMS[key]
    digest = hashlib.sha256(inspect.getsource(kmod).encode()).hexdigest()[:12]

    def trace(base_rows, first):
        return kmod.state_pages_read(base_rows, first, rows_per_page=rows_per_page,
                                     chunk_rows=_page_chunk_rows(rows_per_page, width, dname))

    trace.__name__ = trace.__qualname__ = f"q38_state_pages_read_p{rows_per_page}_w{width}_{dname}_{digest}"
    _PAGE_READ_SHIMS[key] = nki.jit(mode="trace")(trace)
    return _PAGE_READ_SHIMS[key]


def _prewarm_page_reads(model) -> None:
    for rpp, w, dname in _page_read_plans(model):
        _build_page_read_shim(rpp, w, dname)
    logger.info("[qwen4_exp] state_pages_read shims: %s", sorted(_PAGE_READ_SHIMS))


def _page_read_call(base_rows: torch.Tensor, first: torch.Tensor, rows_per_page: int) -> torch.Tensor:
    from vllm_neuron import envs

    from .kernels import state_pages as kmod

    if envs.VLLM_NEURON_CPU_MODE:
        return kmod.state_pages_read_torch_ref(base_rows, first, rows_per_page)
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki
    from .state_layout import row_kernel_grid

    key = (rows_per_page, int(base_rows.shape[1]), str(base_rows.dtype).split(".")[-1])
    shim = _PAGE_READ_SHIMS.get(key)
    if shim is None:
        raise RuntimeError(f"state_pages_read has no shim for {key}. Build it before the trace (_prewarm_page_reads in "
                           "bind_kv_cache).")
    caller = wrap_nki(shim)[row_kernel_grid()]
    out = nki_kernel_wrapper(kernel_idx=caller.kernel_idx, grid=caller.grid, backend_config="", operand_output_aliases={},
                             args=(base_rows, first.contiguous()), arg_names=caller.kernel_arg_names, constant_args_key=-1)
    return out[0] if isinstance(out, (tuple, list)) else out


def _read_states_hwdge(self, attn_metadata, rows: int) -> dict[str, list[torch.Tensor]]:
    """The states of a decode step by state_pages_read. An invalid or cold request reads the null page 0, which V2
    never writes and which is zero at allocation, so the result is the V2 result."""
    from vllm_neuron.model.kv_cache import mamba_state_page_ids

    from .state_layout import state_layout_in_base, validate_layout

    out: dict[str, list[torch.Tensor]] = {}
    for bases, keys in self._v2_groups:
        widths = _group_row_widths(bases, self, keys)
        for key in keys:
            st = self.v2_state[key]
            md = attn_metadata[st.name]
            layout = st.state_cache_layout
            page_ids = md["recurrent_state_read_page_ids"].to(torch.int32)
            if tuple(page_ids.shape) != (rows, 1):
                raise ValueError(f"{key}: read pages {tuple(page_ids.shape)}, want ({rows}, 1)")
            pid = mamba_state_page_ids(page_ids, validate_layout(bases, layout)).reshape(-1)
            pid = torch.where(md["recurrent_state_cold"].to(torch.bool).reshape(-1), torch.zeros_like(pid), pid)
            values = []
            for base_index, dtype, shape, stride, offset in layout:
                base = bases[base_index]
                bshape, bstride, boff = state_layout_in_base(base, dtype, shape, stride, offset)
                w = widths[base_index]
                first = ((boff + pid.to(torch.int64) * int(bstride[0])) // w).to(torch.int32).reshape(-1, 1)
                v = _page_read_call(base.view(-1, w), first, bshape[1] // w)
                if v.dtype != dtype:
                    v = v.view(dtype)
                values.append(v.reshape(rows, *shape[1:]))
            out[key] = values
    return out


def _page_write_plans(model):
    """(row width, base dtype name, rows per page of each state) for each carrier base of the bound groups."""
    from .state_layout import state_layout_in_base

    plans = set()
    for bases, keys in getattr(model, "_v2_groups", ()):
        widths = _group_row_widths(bases, model, keys)
        per_base: dict[int, list[int]] = {}
        for key in keys:
            for base_index, dtype, shape, stride, offset in model.v2_state[key].state_cache_layout:
                bshape, _bstride, _boff = state_layout_in_base(bases[base_index], dtype, shape, stride, offset)
                per_base.setdefault(base_index, []).append(bshape[1] // widths[base_index])
        for base_index, rpps in per_base.items():
            plans.add((widths[base_index], str(bases[base_index].dtype).split(".")[-1], tuple(rpps)))
    return sorted(plans)


def _build_page_write_shim(width: int, dname: str, rpps: tuple):
    """Build (once) the traced state_pages_write kernel for one base signature."""
    import hashlib
    import inspect

    import nki

    from .kernels import state_pages as kmod

    key = (width, dname, rpps)  # plain values: Dynamo rebuilds the lookup as source
    if key in _PAGE_WRITE_SHIMS:
        return _PAGE_WRITE_SHIMS[key]
    split = bool(_WRITE_SPLIT_ROWS)
    digest = hashlib.sha256((inspect.getsource(kmod) + repr(split)).encode()).hexdigest()[:12]
    names = ", ".join(f"src{i}" for i in range(len(rpps)))
    ns = {"kmod": kmod, "rpps": rpps, "width": width, "chunks": tuple(_page_chunk_rows(r, width, dname) for r in rpps),
          "split": split}
    # One tensor argument for each state: the kernel takes no varargs.
    exec(f"def trace(base, firsts, {names}):\n"
         f"    return kmod.state_pages_write(base, firsts, ({names},), rows_per_page=rpps, width=width, chunk_rows=chunks, split_rows=split)\n", ns)
    trace = ns["trace"]
    tag = hashlib.sha256(repr(rpps).encode()).hexdigest()[:8]
    trace.__name__ = trace.__qualname__ = f"q38_state_pages_write_w{width}_{dname}_s{len(rpps)}_{tag}_{digest}"
    _PAGE_WRITE_SHIMS[key] = nki.jit(mode="trace")(trace)
    return _PAGE_WRITE_SHIMS[key]


def _prewarm_page_writes(model) -> None:
    for width, dname, rpps in _page_write_plans(model):
        _build_page_write_shim(width, dname, rpps)
    logger.info("[qwen4_exp] state_pages_write shims: %s", [(w, d, len(r)) for w, d, r in sorted(_PAGE_WRITE_SHIMS)])


def _page_write_call(base: torch.Tensor, firsts: torch.Tensor, srcs: list, rpps: tuple, width: int) -> None:
    from vllm_neuron import envs

    from .kernels import state_pages as kmod

    if base.dim() != 1 or base.numel() >= 2**31:
        raise ValueError(f"state_pages_write needs a 1-D base below 2**31 elements, got {tuple(base.shape)}. "
                         "Pass the V2 carrier base.")
    if envs.VLLM_NEURON_CPU_MODE:
        kmod.state_pages_write_torch_ref(base, firsts, srcs, rpps, width)
        return
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki
    from .state_layout import row_kernel_grid

    key = (width, str(base.dtype).split(".")[-1], rpps)
    shim = _PAGE_WRITE_SHIMS.get(key)
    if shim is None:
        raise RuntimeError(f"state_pages_write has no shim for {key[:2]} with {len(rpps)} states. Build it before the "
                           "trace (_prewarm_page_writes in bind_kv_cache).")
    caller = wrap_nki(shim)[row_kernel_grid()]
    nki_kernel_wrapper(kernel_idx=caller.kernel_idx, grid=caller.grid, backend_config="", operand_output_aliases={0: 0},
                       args=(base, firsts.contiguous(), *[s.contiguous() for s in srcs]),
                       arg_names=caller.kernel_arg_names, constant_args_key=-1)
