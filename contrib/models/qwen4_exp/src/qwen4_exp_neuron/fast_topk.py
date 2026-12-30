# SPDX-License-Identifier: Apache-2.0
"""A cheaper QSA decode block top-k with the same output as ``vllm_neuron.functional.topk._topk_dim``.

The QSA decode top-k (``qsa_decode_v2``, ``qsa_decode_tkg``) is vllm-neuron's vendored rotational NKI top-k, sorted.
Per QSA layer at B = 1 it is two serial phases on one partition group: the rotational stages (16 or 32 partitions)
and the sort, which runs ``k / 8 = 64`` max8 + match_replace8 + nc_n_gather passes over ONE partition of 512 values.
The sort is about half of the kernel (8K: 131 of 227 us per call).

This module keeps the rotational stages exactly as they are (same kernel, same config apart from ``sorted=False``, so
the same 512 candidates in the same fold order) and replaces the one-partition sort with a rank sort of the 512
candidates in torch (compare / sum / select, no matmul, exact for fp32 values and integer indices < 2**24). The rank
reproduces the kernel sort's order, ties included (i, j = fold-order positions 0 .. k-1 of the candidates):

    g[i]  = #{j : v[j] > v[i]},  c[i] = #{j : v[j] == v[i]},  t[i] = #{j < i : v[j] == v[i]}
    r0    = g + t                                   stable rank (ties: lowest fold position first)
    lo    = max(g, 8 * (r0 // 8)),  hi = min(g + c - 1, 8 * (r0 // 8) + 7)
    rank  = lo + hi - r0
    out[q] = the candidate with rank q

The kernel's sort takes 8 values per max8 pass; nc_match_replace8 gives a value that occurs m times in the 8 the m
lowest remaining positions, listed in DESCENDING position order inside that pass. Found in the NKI simulator and
checked against the kernel on CPU (simulator) and on the device, with tie-heavy inputs.

When the rotational kernel would sort for another reason (k not a multiple of n_stages * 8, single stage), or the
kernel cannot run (CPU, out of envelope), the original ``_topk_dim`` runs: same result, no change.

On by default; ``QWEN4_EXP_FAST_TOPK=0`` turns it off (read at import). :func:`install` rebinds the module attribute
``_topk_dim`` of ``qwen4_exp_neuron.qsa_decode_v2`` and ``qwen4_exp_neuron.qsa_decode_tkg``. So every graph that runs
a one-token QSA step through qsa_sparse_decode_v2 / qsa_sparse_decode_tkg changes: the target decode graphs, and the
MTP draft graphs (its layer is full attention = QSA, its one-token steps go through ``layers._paged_decode``). Nothing
else: vllm-neuron's own ``_topk_dim`` (sampling) is not touched, prefill and the multi-token steps (T > 1) are not
touched. Install after qsa_decode_v2 / qsa_decode_tkg (it only swaps the top-k function).
"""

import os
import sys

import torch

import nki.language as nl
from libtorch_neuronx_lite.nki.nki_dtype import torch_to_nki_dtype
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.functional import topk as VT
from vllm_neuron.functional.vendored_kernels.rotational_topk import (
    create_rotational_topk_config,
    create_topk_config,
    rotational_topk,
)

ENABLED = os.environ.get("QWEN4_EXP_FAST_TOPK", "1") != "0"
_ORIG_TOPK_DIM = VT._topk_dim  # the function the decode modules bind today
_KERNEL = wrap_nki(rotational_topk)
_PATCHED: dict = {}
_DECODE_MODULES = ("qwen4_exp_neuron.qsa_decode_v2", "qwen4_exp_neuron.qsa_decode_tkg")


def _build_unsorted(n_rows: int, width: int, k: int, nki_dtype, num_programs: int):
    tc = create_topk_config(inp_shape=(n_rows, width), inp_dtype=nki_dtype, k=k, sorted=False,
                            num_programs=num_programs)
    return create_rotational_topk_config(inp_shape=(n_rows, width), topk_config=tc)


@torch._dynamo.assume_constant_result
def _unsorted_config(n_rows: int, width: int, k: int, nki_dtype):
    """The kernel config of today's call (``VT._get_rotational_topk_config``) with ``sorted=False`` (folded to a
    constant at trace time, as vllm-neuron folds its own)."""
    return _build_unsorted(n_rows, width, k, nki_dtype, VT._get_topk_num_programs())


@torch._dynamo.assume_constant_result
def _unsorted_fits(n_rows: int, width: int, k: int, nki_dtype) -> bool:
    """True when the unsorted kernel returns exactly today's k candidates: multi-stage, ``padded_k == k`` (else the
    kernel forces its own sort), and the same stage constants as today's sorted config."""
    try:
        nprg = VT._get_topk_num_programs()
        u = _build_unsorted(n_rows, width, k, nki_dtype, nprg)
        tc = create_topk_config(inp_shape=(n_rows, width), inp_dtype=nki_dtype, k=k, num_programs=nprg)
        s = create_rotational_topk_config(inp_shape=(n_rows, width), topk_config=tc)  # today's (sorted) config
    except AssertionError:
        return False
    if u.sorted or u.n_stages <= 1 or u.padded_k != k or k == width:
        return False
    if (s.n_stages, s.local_top_k_per_stage, s.stage_free_size, s.tile_size, s.n_bxs_tiles,
                          s.n_prgs, s.per_lnc_BxS) != (u.n_stages, u.local_top_k_per_stage, u.stage_free_size,
                                                       u.tile_size, u.n_bxs_tiles, u.n_prgs, u.per_lnc_BxS):
        return False
    return True


def sort_candidates(vals: torch.Tensor, idx: torch.Tensor):
    """Sort ``[R, K]`` candidates (fold order) descending by value in the kernel sort's tie order (module doc).
    ``vals`` fp32/bf16, ``idx`` integer (< 2**24). Returns ``(sorted vals, sorted idx int64)``."""
    r, k = vals.shape
    v = vals.float()
    pos = torch.arange(k, device=vals.device)
    earlier = pos.view(1, k) < pos.view(k, 1)  # [i, j]: j comes before i
    vi = v.view(r, k, 1)
    vj = v.view(r, 1, k)
    eq = vj == vi  # [R, i, j]
    g = (vj > vi).to(torch.float32).sum(-1)  # [R, i], exact (<= K)
    r0 = g + (eq & earlier.view(1, k, k)).to(torch.float32).sum(-1)
    c = eq.to(torch.float32).sum(-1)
    blk = r0 - torch.remainder(r0, 8.0)
    rank = torch.maximum(g, blk) + torch.minimum(g + c - 1.0, blk + 7.0) - r0
    hit = rank.view(r, k, 1) == pos.to(torch.float32).view(1, 1, k)  # [R, i, q]
    idx_f = idx.to(torch.float32)
    out_idx = torch.where(hit, idx_f.view(r, k, 1), -1.0).amax(dim=1)  # [R, q]
    out_val = torch.where(hit, v.view(r, k, 1), float("-inf")).amax(dim=1)
    return out_val.to(vals.dtype), out_idx.to(torch.int64)


def _launch_unsorted(inp2d: torch.Tensor, config):
    """The rotational kernel on the LNC grid of this process (as ``VT._topk_nki`` launches it)."""
    return _KERNEL[VT._get_topk_num_programs()](inp2d, config)


def fits(tensor: torch.Tensor, k: int, dim: int) -> bool:
    if VT._select_topk_method(tensor, k, dim) is not VT.TopkMethod.ROTATIONAL:
        return False
    width = tensor.shape[-1]
    n_rows = tensor.numel() // width
    return _unsorted_fits(n_rows, width, k, getattr(nl, torch_to_nki_dtype(tensor.dtype)))


def fast_topk_dim(tensor: torch.Tensor, k: int, dim: int, sort: bool = True):
    """Drop-in for ``VT._topk_dim`` (same (values, int64 indices), sorted by score, same tie order)."""
    if not fits(tensor, k, dim):
        return _ORIG_TOPK_DIM(tensor, k, dim, sort)
    width = tensor.shape[-1]
    lead = tensor.shape[:-1]
    inp2d = tensor.reshape(-1, width)
    n_rows = inp2d.shape[0]
    config = _unsorted_config(n_rows, width, k, getattr(nl, torch_to_nki_dtype(inp2d.dtype)))
    vals, idx = _launch_unsorted(inp2d, config)
    vals, idx = sort_candidates(vals, idx)
    return vals.reshape(*lead, k), idx.reshape(*lead, k)


def install() -> bool:
    """Rebind ``_topk_dim`` in the loaded QSA decode modules when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    return _apply()


def _apply() -> bool:
    n = 0
    for name in _DECODE_MODULES:
        m = sys.modules.get(name)
        if m is None or not hasattr(m, "_topk_dim"):
            continue
        if m not in _PATCHED:
            _PATCHED[m] = m._topk_dim
        m._topk_dim = fast_topk_dim
        n += 1
    return n > 0


def uninstall() -> None:
    for m, fn in list(_PATCHED.items()):
        m._topk_dim = fn
    _PATCHED.clear()

