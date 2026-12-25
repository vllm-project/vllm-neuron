# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel residual streams in the target prefill.

On by default; ``QWEN4_EXP_PREFILL_SP=0`` turns it off (read at import).

In a prefill step of n tokens with n >= layers._HCS_MIN_T and n % (A * 128) == 0 (:func:`sp_rows`; A = attention
group size), rank r of an attention group keeps only its m = n / A rows [r*m, (r+1)*m) of the residual streams
[n, hc * H] between the decoder layers, from the last PLE layer (after its PLE) to the last layer:

  * hyper-connection reads on the m local rows (the split-read kernel on the local granules; the feature-split kernel
    of hc_feature_split where that lever is on and m fits it), then the model's all-gather of the mixed rows; the
    all-gather of the inject weights is gone;
  * attention / GDN on all n tokens as before; its output combine is a reduce-scatter over the attention group
    instead of the all-reduce (same summands, the collective's own order);
  * MoE on all n tokens as before, then a slice of the local rows;
  * inject (streams + out * w) on the m local rows only (1/A of its HBM traffic);
  * the last layer all-gathers the local streams once ([m, hc * H]) and returns the full [B, T, hc * H].

Any other step (decode, MTP verify / draft, a prefill whose n fails :func:`sp_rows`, e.g. n = 1536 at A = 8) runs the
original layer forward and the original all-reduce: the precondition is checked per step from static shapes.

``install()`` rebinds ``Qwen4ExpDecoderLayer.forward`` (untagged layers call the original), ``layers._hcs_tag`` (tags
the target model's layers at construction, outside traced code) and ``layers.all_reduce`` (a reduce-scatter only for
an attention / GDN module tagged with SPTP and a prefill-shaped [B, T, H] input that passes sp_rows). Nothing here
keeps Python state that changes between calls: every decision in traced code is a function of static shapes and of
the construction-time tags.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

from . import hc_feature_split as HF
from . import layers as L
from . import parallel as P

ENABLED = os.environ.get("QWEN4_EXP_PREFILL_SP", "1") != "0"

_ORIG: dict = {}

# Prefill steps of at least layers._HCS_MIN_T tokens whose token count is a multiple of A * _ROW_Q; then every rank
# holds m = n / A rows, a multiple of 128 (whole split-read granules over the LNC programs).
_ROW_Q = 128


@dataclass(frozen=True)
class SPTP(P.TPInfo):
    """The attention group of a sequence-parallel layer's attention / GDN module: same fields as TPInfo."""


@dataclass(frozen=True)
class SPTag:
    idx: int  # layer index in the target model
    first: bool  # the layer that receives the full streams (and runs its PLE on them)
    last: bool  # the layer that all-gathers the local streams at the end


def sp_rows(n: int, a: int) -> int:
    """Rows per rank of a sequence-parallel n-token step over a attention ranks; 0 = not sequence parallel."""
    if a <= 1 or n < L._HCS_MIN_T or n % (a * _ROW_Q):
        return 0
    return n // a


def local_rows(full2d: torch.Tensor, tp, m: int) -> torch.Tensor:
    """Rank r's rows [r*m, (r+1)*m) of ``full2d`` [A*m, C] (the rank is a graph input, as in _split_local)."""
    c = full2d.shape[-1]
    rank = L.rank_tensor(tp, full2d.device).long()
    return full2d.reshape(tp.size, m * c).index_select(0, rank).reshape(m, c)


def hc_read_local(hc: "L.Qwen4ExpGatedResidual", s_loc: torch.Tensor):
    """``(mixed [m, H], inject [m, hc])`` of the local rows ``s_loc`` [m, hc * H].

    Kernel path: the split-read kernel (:func:`hc_feature_split.sel_kernel`: the model's hc_cte_sel, or the
    feature-split kernel where that lever is installed and m fits it) on the local granules, gid = 0..K-1; it computes
    rows x[gid[i]] with hc_cte's instructions, so these are the rows that _split_local computes on this rank.
    Otherwise _forward_one (the torch forward on CPU), as _split_local does for the rows it index_selects."""
    m, d = s_loc.shape
    if hc._hcf_ready and s_loc.dtype == torch.bfloat16 and L._kernels_available(s_loc):
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        k = m // HF._SEL_G
        gid = torch.arange(k, dtype=torch.int32, device=s_loc.device).view(1, k)
        mixed, w = L._nki(HF.sel_kernel(m, get_logical_nc_config()))(
            x=s_loc.reshape(k, HF._SEL_G, d), gid=gid, wd_t=hc._hcf_wd_t, wup_t=hc._hcf_wup_t, w1=hc._hcf_w1_cte,
            inj=hc._hcf_inj_cte, eps=hc.hc_norm.eps, hc=hc.hc)
        return mixed, w
    out = hc._forward_one(s_loc)
    return out[0], out[2]


def _to_local(out: torch.Tensor, tp, m: int, n: int) -> torch.Tensor:
    """A block output as this rank's [m, H] rows: as it is after a reduce-scatter, else sliced from the full rows."""
    h = out.shape[-1]
    if out.dim() == 2 and tuple(out.shape) == (m, h):
        return out
    return local_rows(out.reshape(n, h), tp, m)


def forward_sp(self, streams, positions, ngram_ids, state: dict, num_valid=None, is_decode=False):
    """Qwen4ExpDecoderLayer.forward with sequence-parallel streams on tagged target layers in an eligible prefill step.

    Input: the full streams [B, T, hc*H] (first SP layer) or this rank's [m, hc*H] rows (the following layers).
    Output: [m, hc*H] rows, or the full [B, T, hc*H] from the last layer."""
    tag = getattr(self, "_sp_tag", None)
    hc_a = self.attn_hyper_connection
    tp = getattr(hc_a, "_hcs_tp", None)
    if tag is None or is_decode or tp is None or positions.dim() != 2:
        return _ORIG["forward"](self, streams, positions, ngram_ids, state, num_valid, is_decode)
    b, t = positions.shape
    n = b * t
    m = sp_rows(n, tp.size)
    if not m:
        return _ORIG["forward"](self, streams, positions, ngram_ids, state, num_valid, is_decode)
    state = dict(state)
    d = hc_a.hc * hc_a.hidden
    if streams.dim() == 3:  # full streams: the first SP layer (or a caller that runs a later layer alone)
        if self.ple is not None:
            ple_out, state["ple_conv"] = self.ple(streams, ngram_ids, state["ple_conv"], num_valid)
            streams = streams + ple_out
        s_loc = local_rows(streams.reshape(n, d), tp, m)
    else:
        if self.ple is not None or tuple(streams.shape) != (m, d):
            raise RuntimeError(f"prefill_sp layer {tag.idx}: local streams {tuple(streams.shape)} != {(m, d)} "
                               f"or a PLE layer after the first SP layer")
        s_loc = streams

    mixed, w = hc_read_local(hc_a, s_loc)
    x = L._hcs_gather(mixed, tp, n).reshape(b, t, hc_a.hidden)
    if self.layer_type == L.FULL_ATTENTION:
        x = self.self_attn.forward_paged(x, positions, state["paged"], num_valid, state.get("paged_idx"))
    else:
        x, state["conv"], state["rec"] = self.linear_attn(x, state["conv"], state["rec"], num_valid)
    s_loc = L.inject(s_loc, _to_local(x, tp, m, n), w)

    mixed, w = hc_read_local(self.mlp_hyper_connection, s_loc)
    x = L._hcs_gather(mixed, tp, n).reshape(b, t, hc_a.hidden)
    s_loc = L.inject(s_loc, _to_local(self.mlp(x, is_decode), tp, m, n), w)
    if tag.last:
        return L._hcs_gather(s_loc, tp, n).reshape(b, t, d), state
    return s_loc, state


def all_reduce_sp(x: torch.Tensor, tp) -> torch.Tensor:
    """The combine of a tagged attention / GDN module in an eligible prefill step is a reduce-scatter of the [n, H]
    rows over the attention group (rank r gets rows [r*m, (r+1)*m), the order of local_rows / _hcs_gather). Every
    other call is the model's all_reduce."""
    if isinstance(tp, SPTP) and x.dim() == 3:
        n = x.shape[0] * x.shape[1]
        if sp_rows(n, tp.size):
            return P.tp_group(tp).reduce_scatter(x.reshape(n, x.shape[-1]).contiguous(), dim=0)
    return _ORIG["all_reduce"](x, tp)


def tag_text_model(text, tp) -> list[int]:
    """Tag the target layers from the last PLE layer on (the PLE needs the full streams). Returns the tagged indices."""
    if tp is None or tp.size <= 1:
        return []
    layers = list(text.layers)
    nl = len(layers)
    ple = [i for i, lay in enumerate(layers) if lay.ple is not None]
    first = max(ple) if ple else 0
    out = []
    for i in range(first, nl):
        lay = layers[i]
        lay._sp_tag = SPTag(idx=i, first=(i == first), last=(i == nl - 1))
        mod = lay.self_attn if lay.layer_type == L.FULL_ATTENTION else lay.linear_attn
        old = mod.tp
        if not (old.attn and old.size == tp.size and old.rank == tp.rank):
            raise RuntimeError(f"prefill_sp: layer {i} attention tp {old} is not the HC split group {tp}")
        mod.tp = SPTP(old.size, old.rank, attn=True)
        out.append(i)
    return out


def hcs_tag_sp(model, tp) -> None:
    """layers._hcs_tag, then the sequence-parallel tags when ``model`` is the target causal LM (it holds a
    Qwen4ExpTextModel)."""
    _ORIG["hcs_tag"](model, tp)
    from .model_bf16 import Qwen4ExpTextModel

    text = getattr(model, "model", None)
    if isinstance(text, Qwen4ExpTextModel):
        tagged = tag_text_model(text, tp)
        logging.getLogger(__name__).warning("QWEN4_EXP_PREFILL_SP_TAGGED layers=%d first=%s last=%s", len(tagged),
                                            tagged[:1], tagged[-1:])


def install() -> bool:
    """Rebind the three attributes when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    if not _ORIG:
        _ORIG["forward"] = L.Qwen4ExpDecoderLayer.forward
        _ORIG["hcs_tag"] = L._hcs_tag
        _ORIG["all_reduce"] = L.all_reduce
    L.Qwen4ExpDecoderLayer.forward = forward_sp
    L._hcs_tag = hcs_tag_sp
    L.all_reduce = all_reduce_sp
    return True
