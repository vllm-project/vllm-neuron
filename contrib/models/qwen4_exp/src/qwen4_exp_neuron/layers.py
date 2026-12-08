# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp building blocks (single rank, PyTorch, with NKI kernel paths).

These modules define the math of the model and are the CPU path. Parameter names match the HF checkpoint below
``model.language_model``, so a checkpoint state dict loads without renaming. Per-request recurrent state goes in and
comes out explicitly (``[B, ...]`` tensors), so you can check each block against the HF reference on its own.

Attribution: the model math (and parts of its PyTorch expression) follows the Hugging Face Transformers 5.17
reference, ``transformers/models/qwen4_exp/modeling_qwen4_exp.py`` (Copyright 2026 The Qwen Team and The HuggingFace
Inc. team, Apache License 2.0).

Layouts: activations are ``[B, T, ...]``. A decode step has ``T = 1``.

Each kernel path has a PyTorch fallback. ``_kernels_available`` selects the kernel (device, or the NKI simulator on
CPU). The Gated DeltaNet fallbacks are the PyTorch references of the nkilib GDN kernels (``gdn_cte`` /
``gdn_conv1d_*``), so the interface here is the one that the device kernels take.
"""

import math
import types

import torch
import torch.nn.functional as F
from torch import nn

from . import parallel as _par
from .config import FULL_ATTENTION, Qwen4ExpConfig
from .parallel import all_reduce, kv_heads_per_rank, rank_tensor, sharded_lookup

# ── Kernel limits ─────────────────────────────────────────────────────────────────────────────────────────────────
# Sequence length granularity of the gdn_cte (Schur) prefill kernel.
GDN_CTE_CHUNK = 128
# Prefill tokens per block of the blockwise MoE kernel.
MOE_CTE_BLOCK_SIZE = 128
# Rows of the fused decode MoE kernels (moe_block_tkg / moe_block_tkg_pf: 1 <= T <= 32).
_MOE_BLOCK_FUSED_MAX_T = 32
# Rows of the fused decode attention projections (<= attn_tkg.MAX_N).
_ATTN_TKG_FUSED_MAX_N = 32
# Rows up to which a projection reads its [in, out] weight copy (decode, MTP verify, MTP draft).
_WEIGHTS_IN_OUT_MAX_T = 32
# Rows (B * T) of one gdn_tkg_multi call in the MTP verify step (see _gdn_verify_multi).
_GDN_VERIFY_MULTI_MAX_ROWS = 24
# (row, token, value head) columns of one gdn_tkg_multi call. Above this count the kernel gives wrong outputs and
# states on the device (192 columns, for example B = 8, T = 3, Hv = 8).
_GDN_VERIFY_MULTI_MAX_COLS = 144
# Rows per GDN decode step up to which _decode_kernel uses gdn_tkg_act; larger batches use gdn_tkg.
_GDN_ACT_MAX_B = 16
# Row chunk of the decode-shaped steps (see _drc_rows).
_DECODE_ROW_CHUNK = 32
# Tokens per row of the steps that _paged_prefill_verify_dense takes (MTP verify 1 + k, k <= 3).
_VKW_MAX_T = 4
# Largest KV block that kv_window_tkg reads as one unit.
_KV_WINDOW_MAX_BLOCK_BYTES = 16384
# The decode / verify KV window is cut to a multiple of this many tokens (see _kv_window).
_KV_WINDOW_ALIGN = 128
_KV_WINDOW_ALIGN_MIN_B = 2
# Query rows of one SDPA call in a dense prefill step (see _paged_prefill_dense_tiled).
_DENSE_PREFILL_QTILE = 1024
# Batch rows up to which the MTP verify PLE conv runs as kernels when ple_conv_verify cannot run. Set by the TP
# degree at model construction (model_bf16._apply_tp_options).
_PLE_VERIFY_KERNEL_MAX_B = 4
# One copy of the hyper-connection weight transposes. Set by the TP degree at model construction.
_HCA_ON = False

# Prefix-caching checkpoint (Model Runner V2 align mode). v2.forward_v2 sets CKPT_OFFSETS[0] to the [B] offsets of a
# prefill step. The GDN and PLE layers then also keep the state after `offset` inputs in CKPT_OUT[id(module)], beside
# the final state that they return.
CKPT_OFFSETS: list = [None]
CKPT_OUT: dict = {}


def window_after(x: torch.Tensor, num_valid: torch.Tensor | None, length: int) -> torch.Tensor:
    """The ``length`` columns of ``x`` ``[B, C, length + T]`` ending at the last valid input.

    ``x`` is ``cat(old_window, new_inputs)``. Inputs are right-padded, so with ``num_valid`` ``[B]`` valid inputs per
    row the new window starts at ``num_valid``. 0 keeps the old window. ``None`` means every input is valid.
    """
    if num_valid is None:
        return x[..., -length:]
    if x.shape[-1] == length + 1:
        # One-token step: a select of two slices. The gather form does not compile in a decode graph.
        keep_new = (num_valid.view(-1, 1, 1) > 0)
        return torch.where(keep_new, x[..., 1:], x[..., :length])
    idx = num_valid.long().view(-1, 1, 1) + torch.arange(length, device=x.device).view(1, 1, -1)
    return x.gather(-1, idx.expand(x.shape[0], x.shape[1], length))


def _kernels_available(x: torch.Tensor) -> bool:
    """NKI kernels run on device, or on CPU under the NKI simulator."""
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    return can_run_kernel(x)


def _nki(kernel):
    """``kernel`` wrapped for torch, launched on the LNC grid.

    The grid must equal the compiler's LNC (NCC_EVRF066), also for kernels that do not split work across the grid
    (gdn_conv1d_*): both cores then compute the same output.
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    return wrap_nki(kernel)[get_logical_nc_config()]


# ── Row chunks of decode-shaped steps ──────────────────────────────────────────────────────────────────────────────
# The row-wise parts of a step with n rows (B * T of a decode / MTP verify / MTP draft step) run in chunks of
# _DECODE_ROW_CHUNK rows when n is above the chunk and not a multiple of 128: the hyper-connection reads, the MoE, the
# attention q|k|v / o projections, the [in, out] weight-copy linears and the sampler's NKI top-k (platform_compat.py).
# On the device, these parts give wrong results at some row counts between 32 and 128 (for example the MTP verify steps
# of 48, 64 and 96 rows); row counts up to 32 and multiples of 128 give correct results. The rows of these parts are
# independent, so the result is the same up to the rounding of the matmul shapes. Prefill steps (multiples of 128
# tokens) are not chunked.
def _drc_rows(n: int) -> bool:
    return _DECODE_ROW_CHUNK < n and n % 128 != 0


def _drc_spans(n: int):
    return [(i, min(n, i + _DECODE_ROW_CHUNK)) for i in range(0, n, _DECODE_ROW_CHUNK)]


def _drc_linear(forward_fn):
    def forward(lin, inp: torch.Tensor) -> torch.Tensor:
        n = inp.numel() // inp.shape[-1]
        if not _drc_rows(n):
            return forward_fn(lin, inp)
        flat = inp.reshape(n, inp.shape[-1])
        out = torch.cat([forward_fn(lin, flat[a:b]) for a, b in _drc_spans(n)])
        return out.reshape(*inp.shape[:-1], out.shape[-1])

    return forward


# ── [in, out] weight copies ────────────────────────────────────────────────────────────────────────────────────────
# Decode / verify projections (at most _WEIGHTS_IN_OUT_MAX_T rows) read a copy of the weight stored [in, out]
# (x @ W_t). With the [out, in] layout, neuronx-cc transposes every 128 x 128 tile of the weight on the PE in every step.
# Prefill keeps F.linear on the original weight. The copies are non-persistent buffers that a load_state_dict post-hook
# fills, so they are not in state_dict / named_parameters, and .to() moves them.
def _wio_fill(lin: nn.Module, *_args) -> None:
    """load_state_dict post-hook: the [in, out] copy of the module weight."""
    w = lin.weight
    if w.is_meta or w.numel() == 0:
        return
    with torch.no_grad():
        wt = w.t().contiguous()
        if wt.data_ptr() == w.data_ptr():  # [1, in] (or [out, 1]): .t() is already contiguous, a view of w
            wt = wt.clone()
        lin._wio_t = wt
    lin._wio_ready = True


def _wio_forward_rows(lin: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
    rows = inp.numel() // inp.shape[-1]
    if lin._wio_ready and 0 < rows <= _WEIGHTS_IN_OUT_MAX_T:
        return torch.matmul(inp, lin._wio_t)
    return F.linear(inp, lin.weight, lin.bias)


_wio_forward = _drc_linear(_wio_forward_rows)


def _wio_buffer(mod: nn.Module) -> None:
    w = mod.weight
    mod._wio_ready = False
    mod.register_buffer("_wio_t", torch.empty(w.shape[1], w.shape[0], dtype=w.dtype, device=w.device),
                        persistent=False)
    mod.register_load_state_dict_post_hook(_wio_fill)


def wio_wrap(lin: nn.Linear) -> nn.Linear:
    """Give ``lin`` an [in, out] weight copy for decode / verify rows (bias-free Linears only)."""
    assert lin.bias is None
    _wio_buffer(lin)
    lin.forward = types.MethodType(_wio_forward, lin)
    return lin


# ─────────────────────────────────────────────────────────────────────────────
# Norms
# ─────────────────────────────────────────────────────────────────────────────


class Qwen4ExpRMSNorm(nn.Module):
    """RMSNorm with a ``(1 + weight)`` scale, optionally per ``group_size`` slice."""

    def __init__(self, dim: int, eps: float, group_size: int | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        if self.group_size is not None:
            h = h.unflatten(-1, (-1, self.group_size))
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            h = h.flatten(-2)
        return (h * (1.0 + self.weight.float())).type_as(x)


class Qwen4ExpRMSNormGated(nn.Module):
    """``weight * norm(x) * act(gate)``; the weight is used as is (not ``1 + w``)."""

    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.activation = activation
        self.act = torch.sigmoid if activation == "sigmoid" else F.silu

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        h = self.weight * h.to(dtype)
        return (h * self.act(gate.float())).to(dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Hyper-connections
# ─────────────────────────────────────────────────────────────────────────────
# Prefill read (more than hc_fused.TKG_MAX_N = 32 rows): the whole read (grouped hc_norm, low-rank read gate, mean over
# the streams, inject weights) runs as one NKI kernel, hc_cte (kernels/hc_fused.py), in place of the XLA ops on fp32
# [T, hc * H]. Decode / MTP verify (<= 32 rows), CPU and non-bf16 runs use the torch forward. The kernel reads
# Wd^T [D, R] / Wup^T [R, D] (and small norm / inject copies) that a load_state_dict post-hook builds.
_HC_KL_KEYS = ("wd_t", "wup_t", "w1_cte", "inj_cte")

# With _HCA_ON (below TP 32), _hcf_wd_t / _hcf_wup_t share the storage of the Linears' [in, out] copies (the same
# tensors): this saves one copy of these weights per hyper-connection. _apply keeps the shared storage when the
# module moves.
_HCA_PAIRS = (("_hcf_wd_t", "input_mix_weight_down"), ("_hcf_wup_t", "input_mix_weight_up"))

# Prefill read split by tokens over the attention group: the read is per token, so each of the A ranks computes m rows
# (m = T / A rounded up to a multiple of _HCS_Q) with hc_cte_sel, and the group all-gathers the rows. Only for steps
# of at least _HCS_MIN_T rows that are a multiple of 128 (prefill buckets), and for modules tagged with _hcs_tag.
_HCS_Q = 128
_HCS_MIN_T = 512


def _hc_fill(mod: "Qwen4ExpGatedResidual", *_args) -> None:
    """load_state_dict post-hook: the kernel-layout weights."""
    wd = mod.input_mix_weight_down.weight
    if wd.is_meta or wd.numel() == 0:  # not loaded (meta construction)
        return
    from .kernels.hc_fused import kernel_layout

    inj = mod.block_inject_weight.weight if mod.block_inject_weight is not None else None
    with torch.no_grad():
        kl = kernel_layout(mod.hc_norm.weight, wd, mod.input_mix_weight_up.weight, inj, mod.hc)
        for k in _HC_KL_KEYS:
            setattr(mod, "_hcf_" + k, kl[k].to(wd.dtype))
    mod._hcf_ready = True


def _hca_fill(mod: "Qwen4ExpGatedResidual", *_args) -> None:
    """load_state_dict post-hook (after _hc_fill): _hcf_wd_t / _hcf_wup_t become the Linears' _wio_t."""
    if not _HCA_ON or not mod._hcf_ready:
        return
    for name, lin_name in _HCA_PAIRS:
        lin = getattr(mod, lin_name)
        src, dup = lin._buffers.get("_wio_t"), mod._buffers.get(name)
        if src is None or dup is None or src is dup or not lin._wio_ready:
            continue
        same = (src.shape == dup.shape and src.dtype == dup.dtype and src.device == dup.device
                and src.stride() == dup.stride() and torch.equal(src, dup))
        if not same:
            raise RuntimeError(f"{lin_name}._wio_t != {name} ({tuple(src.shape)} {src.dtype} vs "
                               f"{tuple(dup.shape)} {dup.dtype}): the two layouts are different. Do not share them.")
        mod._buffers[name] = src


def _hcs_rows(n: int, a: int) -> int:
    """Rows per rank (a multiple of _HCS_Q) of an n-row step over a ranks; 0 = not split."""
    if a <= 1 or n < _HCS_MIN_T or n % _HCS_Q:
        return 0
    return -(-n // (a * _HCS_Q)) * _HCS_Q


def _hcs_gather(loc: torch.Tensor, tp, n: int) -> torch.Tensor:
    """[m, C] on every rank of ``tp`` -> [n, C]: rank r's rows at r * m (rank order), the rows past n dropped."""
    return _par.tp_group(tp).all_gather(loc.contiguous(), dim=0)[:n]


def _hcs_tag(model: nn.Module, tp) -> None:
    """Tag every Qwen4ExpGatedResidual of ``model`` with the attention group ``tp``."""
    for mod in model.modules():
        if isinstance(mod, Qwen4ExpGatedResidual):
            mod._hcs_tp = tp


class Qwen4ExpGatedResidual(nn.Module):
    """Read gate over the ``hc_count`` residual streams, plus per-branch write gates.

    ``forward`` returns ``(mixed, streams, inject)`` where ``mixed`` ``[..., H]`` is the block input, ``streams`` is
    the unchanged residual and ``inject`` ``[..., hc]`` scales the block output into each stream (see :func:`inject`).
    With ``use_combine=False`` (the final mixer) only ``mixed`` is returned.
    """

    def __init__(self, config: Qwen4ExpConfig, use_combine: bool = True):
        super().__init__()
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        hc_hidden = config.hc_hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(hc_hidden, config.rms_norm_eps, group_size=self.hidden)
        self.input_mix_weight_down = nn.Linear(hc_hidden, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden, self.hc, bias=False) if use_combine else None
        )
        # Kernel-layout buffers of hc_cte. They are non-persistent and in the weight dtype (w1 is the raw hc_norm
        # weight; the kernels add 1 in fp32), so a later model-wide .to(dtype) cannot round a value that the torch
        # path keeps in fp32.
        self._hcf_ready = False
        w = self.input_mix_weight_down.weight
        r, d = w.shape
        hc, s_cte = self.hc, self.hidden // 128
        shapes = dict(wd_t=(d, r), wup_t=(r, d), w1_cte=(128, hc, s_cte), inj_cte=(128, hc, s_cte, hc))
        for k, shape in shapes.items():
            self.register_buffer("_hcf_" + k, torch.empty(shape, dtype=w.dtype, device=w.device), persistent=False)
        self.register_load_state_dict_post_hook(_hc_fill)
        for lin in (self.input_mix_weight_down, self.input_mix_weight_up, self.block_inject_weight):
            if lin is not None:
                wio_wrap(lin)
        self.register_load_state_dict_post_hook(_hca_fill)

    def _forward_torch(self, streams: torch.Tensor):
        normed = self.hc_norm(streams)
        read = F.silu(self.input_mix_weight_down(normed) / self.hc)
        read = torch.sigmoid(self.input_mix_weight_up(read)).unflatten(-1, (self.hc, self.hidden))
        mixed = (read * normed.unflatten(-1, (self.hc, self.hidden))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc)
        return mixed, streams, inject

    def _forward_one(self, streams: torch.Tensor):
        """hc_cte for more than 32 bf16 rows (kernels available), else the torch forward."""
        shape = streams.shape
        d = shape[-1]
        n = streams.numel() // d
        from .kernels.hc_fused import TKG_MAX_N, hc_cte

        if not (self._hcf_ready and n > TKG_MAX_N and streams.dtype == torch.bfloat16 and _kernels_available(streams)):
            return self._forward_torch(streams)
        x2 = streams.reshape(n, d)
        mixed, w = _nki(hc_cte)(x=x2, wd_t=self._hcf_wd_t, wup_t=self._hcf_wup_t, w1=self._hcf_w1_cte,
                                inj=self._hcf_inj_cte, eps=self.hc_norm.eps, hc=self.hc)
        mixed = mixed.reshape(*shape[:-1], self.hidden)
        if self.block_inject_weight is None:
            return mixed
        return mixed, streams, w.reshape(*shape[:-1], self.hc)

    def _forward_rows(self, streams: torch.Tensor):
        """:meth:`_forward_one` over row chunks of a decode-shaped step (see _drc_rows)."""
        d = streams.shape[-1]
        n = streams.numel() // d
        if not _drc_rows(n):
            return self._forward_one(streams)
        flat = streams.reshape(n, d)
        parts = [self._forward_one(flat[a:b]) for a, b in _drc_spans(n)]
        if self.block_inject_weight is None:
            return torch.cat(parts).reshape(*streams.shape[:-1], -1)
        mixed = torch.cat([p[0] for p in parts]).reshape(*streams.shape[:-1], -1)
        w = torch.cat([p[2] for p in parts]).reshape(*streams.shape[:-1], -1)
        return mixed, streams, w

    def _split_local(self, x2: torch.Tensor, n: int, m: int, tp):
        """This rank's m rows of the read of ``x2`` [n, d]: ``(mixed [m, H], inject [m, hc] or None)``.

        On the kernel path, hc_cte_sel reads the rank's rows itself in 64-row granules (granule ids past the last are
        clamped to it). Otherwise (CPU, other dtypes) an index_select of the rows (rows past n clamped to row n - 1)
        feeds :meth:`_forward_one` (m % 128 == 0, so no row chunks).
        """
        d = x2.shape[-1]
        rank = rank_tensor(tp, x2.device)
        if self._hcf_ready and x2.dtype == torch.bfloat16 and _kernels_available(x2):
            from .kernels.hc_fused_sel import _SEL_G, hc_cte_sel

            k = m // _SEL_G
            gid = (rank * k + torch.arange(k, dtype=torch.int32, device=x2.device)).clamp(max=n // _SEL_G - 1)
            mixed, w = _nki(hc_cte_sel)(x=x2.reshape(n // _SEL_G, _SEL_G, d), gid=gid.view(1, k), wd_t=self._hcf_wd_t,
                                        wup_t=self._hcf_wup_t, w1=self._hcf_w1_cte, inj=self._hcf_inj_cte,
                                        eps=self.hc_norm.eps, hc=self.hc)
            return mixed, (w if self.block_inject_weight is not None else None)
        rank = rank.long()
        if tp.size * m == n:  # one contiguous [m, d] block per rank
            x_loc = x2.reshape(tp.size, m * d).index_select(0, rank).reshape(m, d)
        else:
            x_loc = x2.index_select(0, (rank * m + torch.arange(m, device=x2.device)).clamp(max=n - 1))
        out = self._forward_one(x_loc)
        return (out, None) if self.block_inject_weight is None else (out[0], out[2])

    def forward(self, streams: torch.Tensor):
        tp = getattr(self, "_hcs_tp", None)
        shape = streams.shape
        d = shape[-1]
        n = streams.numel() // d
        m = _hcs_rows(n, tp.size) if tp is not None else 0
        if not m:
            return self._forward_rows(streams)
        mixed, w = self._split_local(streams.reshape(n, d), n, m, tp)
        # Two gathers of whole tensors: one gather of a packed [mixed | inject] buffer is slower.
        if self.block_inject_weight is None:
            return _hcs_gather(mixed, tp, n).reshape(*shape[:-1], self.hidden)
        gm, gw = _hcs_gather(mixed, tp, n), _hcs_gather(w, tp, n)
        return gm.reshape(*shape[:-1], self.hidden), streams, gw.reshape(*shape[:-1], self.hc)

    def _apply(self, fn, recurse=True):
        # Module._apply makes a separate copy of each buffer. Keep a shared _hcf_* buffer out of the move and share
        # the moved Linear copy again after it.
        held = []
        if recurse:
            for name, lin_name in _HCA_PAIRS:
                lin, buf = self._modules.get(lin_name), self._buffers.get(name)
                if buf is not None and lin is not None and buf is lin._buffers.get("_wio_t"):
                    self._buffers[name] = None  # Module._apply skips None buffers
                    held.append((name, lin))
        try:
            return super()._apply(fn, recurse)
        finally:
            for name, lin in held:
                self._buffers[name] = lin._buffers["_wio_t"]


def inject(streams: torch.Tensor, block_out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``streams + block_out`` written into every stream with its own scale."""
    return streams + (block_out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


# ─────────────────────────────────────────────────────────────────────────────
# Per-layer n-gram embedding
# ─────────────────────────────────────────────────────────────────────────────


class Qwen4ExpNGramEmbedding(nn.Module):
    """The hashed n-gram table (rows sharded over TP).

    FP8 checkpoint: the table stays FP8 on the device, as the checkpoint's e4m3fn bytes in a uint8 parameter, with
    the per-tensor scale in the non-persistent buffer ``ngram_scale`` (model dtype; the loader sets it). The lookup
    gathers byte rows and decodes them after the gather (parallel.sharded_lookup_dequant), so the output is
    bit-identical to a lookup in the dequantized table. The table is not an FP8 dtype on purpose: the real table has
    codes 256..448, which a trn2 e4m3 read turns into inf, and an FP8 copy can rewrite some bytes.
    """

    def __init__(self, config: Qwen4ExpConfig, padded_vocab_size: int):
        super().__init__()
        self.tp = config.tp
        self.ngram_embedding = nn.Embedding(
            padded_vocab_size // self.tp.size, config.ple_embed_dim // config.ngram_heads
        )
        if config.fp8_block_size is None:  # BF16 checkpoint: BF16 table
            return
        w = self.ngram_embedding.weight
        self.ngram_embedding.weight = nn.Parameter(  # e4m3fn bytes
            torch.empty(w.shape, dtype=torch.uint8, device=w.device), requires_grad=False)
        # NaN until the loader sets it, so a table loaded without its scale cannot pass silently.
        self.register_buffer("ngram_scale", torch.full((), float("nan"), dtype=config.torch_dtype, device=w.device),
                             persistent=False)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """``[..., num_heads]`` int ids -> ``[..., ple_embed_dim]``."""
        if "ngram_scale" not in self._buffers:
            return sharded_lookup(self.ngram_embedding.weight, ngram_ids, self.tp).flatten(-2)
        from .parallel import sharded_lookup_dequant

        # .to(dtype) / .float() of the module leave the uint8 table unchanged.
        return sharded_lookup_dequant(self.ngram_embedding.weight, self.ngram_scale, ngram_ids, self.tp).flatten(-2)


def _ple_conv1d(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """The PLE depthwise dilated conv as a sum of shifted slices with fp32 accumulation.

    nn.Conv1d compiled at LNC=2 gives wrong values: the second core can read the halo columns of the first half
    before the first core writes them. The slice form gives correct values.
    """
    w = conv.weight.squeeze(1).float()  # [C, K]
    k, d = w.shape[1], conv.dilation[0]
    t = x.shape[-1] - d * (k - 1)
    acc = w[:, 0].view(1, -1, 1) * x[..., 0:t].float()
    for j in range(1, k):
        acc = acc + w[:, j].view(1, -1, 1) * x[..., j * d: j * d + t].float()
    return acc.to(x.dtype)


class Qwen4ExpPLELayer(nn.Module):
    """Gate the n-gram value into every stream, then add a dilated short conv.

    State: ``conv_state`` ``[B, hc*H, (kernel-1)*ngram_size]`` holds the last normalized gated values (zeros at the
    start of a request).
    """

    def __init__(self, config: Qwen4ExpConfig, padded_vocab_size: int):
        super().__init__()
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        hc_hidden = config.hc_hidden_size
        e = config.ple_embed_dim
        eps = config.rms_norm_eps
        self.dilation = config.ngram_size
        self.state_len = (config.ple_conv_kernel_size - 1) * self.dilation
        self.ple_embedding = Qwen4ExpNGramEmbedding(config, padded_vocab_size)
        self.key_proj = nn.Linear(e, hc_hidden, bias=False)
        self.value_proj = nn.Linear(e, self.hidden, bias=False)
        self.norm_key = Qwen4ExpRMSNorm(hc_hidden, eps, group_size=self.hidden)
        self.norm_query = Qwen4ExpRMSNorm(hc_hidden, eps, group_size=self.hidden)
        self.norm_conv = Qwen4ExpRMSNorm(hc_hidden, eps, group_size=self.hidden)
        self.conv1d = nn.Conv1d(
            hc_hidden,
            hc_hidden,
            kernel_size=config.ple_conv_kernel_size,
            groups=hc_hidden,
            dilation=self.dilation,
            bias=False,
        )
        wio_wrap(self.key_proj)
        wio_wrap(self.value_proj)

    def init_state(self, batch: int, dtype: torch.dtype, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.conv1d.in_channels, self.state_len, dtype=dtype, device=device)

    def forward(
        self,
        streams: torch.Tensor,
        ngram_ids: torch.Tensor,
        conv_state: torch.Tensor,
        num_valid: torch.Tensor | None = None,
    ):
        emb = self.ple_embedding(ngram_ids).to(streams.dtype)
        key = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.hc, self.hidden))
        value = self.value_proj(emb)
        query = self.norm_query(streams).unflatten(-1, (self.hc, self.hidden))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_normed = self.norm_conv(gated)

        seq_len = gated.shape[1]
        x = torch.cat([conv_state.to(gated_normed.dtype), gated_normed.transpose(1, 2)], dim=-1)  # [B, C, state+T]
        new_state = window_after(x, num_valid, self.state_len)
        if CKPT_OFFSETS[0] is not None and seq_len > 1:
            CKPT_OUT[id(self)] = window_after(x, CKPT_OFFSETS[0], self.state_len)
        conv = F.silu(_ple_conv1d(self.conv1d, x)).transpose(1, 2)  # [B, T, C]
        assert conv.shape[1] == seq_len
        return gated + conv, new_state


# ─────────────────────────────────────────────────────────────────────────────
# Gated full attention
# ─────────────────────────────────────────────────────────────────────────────


def rope_cos_sin(config: Qwen4ExpConfig, positions: torch.Tensor, dtype: torch.dtype):
    """Partial RoPE tables ``[..., rotary_dim]`` for text positions.

    Interleaved M-RoPE with identical T/H/W positions (text-only input) is plain 1-D RoPE.
    """
    dim = config.rotary_dim
    inv_freq = 1.0 / (
        config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    freqs = positions.float()[..., None] * inv_freq.to(positions.device)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rotary_dim`` channels of ``x`` ``[B, T, heads, D]``."""
    r = cos.shape[-1]
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    x_rot, x_pass = x[..., :r], x[..., r:]
    return torch.cat([x_rot * cos + _rotate_half(x_rot) * sin, x_pass], dim=-1)


def apply_partial_rope_no_concat(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """:func:`apply_partial_rope` with the rotated / pass-through channels joined by pad + select instead of cat.

    The QSA attention (max_model_len above ``dense_attention_exact_len``) uses this form. The concatenate form does not
    compile in the long-context prefill graphs (NCC_IINAR001 on a transpose of the K RoPE concatenate). The rotated
    channels, zero-padded to full width and selected against x by channel index, give the same values bit for bit.
    """
    r, d = cos.shape[-1], x.shape[-1]
    if r >= d:
        return apply_partial_rope(x, cos, sin)
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    x_rot = x[..., :r]
    rot = x_rot * cos + _rotate_half(x_rot) * sin
    first = torch.arange(d, device=x.device) < r
    return torch.where(first, F.pad(rot, (0, d - r)), x)  # pass-through channels straight from x (no slice at offset r)


# Fused decode attention projections: for up to _ATTN_TKG_FUSED_MAX_N rows (B * T: decode and MTP verify), the
# full-attention projections run as two NKI kernels (kernels/attn_tkg.py): attn_qkv_tkg (q|k|v projection, q/k RMSNorm
# and partial rope) and attn_out_tkg (o_proj). They read [in, out] copies of the weights; the XLA lowering transposes
# every 128 x 128 weight tile on the PE in each step. They need one KV head per rank and head_dim 256.
def _atf_fill(mod: "Qwen4ExpAttention", *_args) -> None:
    """load_state_dict post-hook: [q; k; v]^T and o_proj^T."""
    w = mod.q_proj.weight
    if w.is_meta or w.numel() == 0:
        return
    from .kernels.attn_tkg import kernel_layout

    with torch.no_grad():
        kl = kernel_layout(mod.q_proj.weight, mod.k_proj.weight, mod.v_proj.weight, mod.o_proj.weight)
        mod._atf_wqkv_t = kl["wqkv_t"].to(w.dtype)
        mod._atf_wo_t = kl["wo_t"].to(w.dtype)
    mod._atf_ready = True


def _atf_ok(attn: "Qwen4ExpAttention", x2: torch.Tensor) -> bool:
    from .kernels.attn_tkg import MAX_N

    n = x2.shape[0]
    return bool(attn._atf_ready and 0 < n <= min(_ATTN_TKG_FUSED_MAX_N, MAX_N) and x2.dtype == torch.bfloat16
                and attn.num_kv_heads == 1 and attn.head_dim == 256 and _kernels_available(x2))


def _atf_o_proj_forward(attn: "Qwen4ExpAttention"):
    def forward(lin, inp: torch.Tensor) -> torch.Tensor:
        x2 = inp.reshape(-1, inp.shape[-1])
        if not _atf_ok(attn, x2):
            return F.linear(inp, lin.weight)
        from .kernels.attn_tkg import attn_out_tkg

        return _nki(attn_out_tkg)(a=x2, wo_t=attn._atf_wo_t).reshape(*inp.shape[:-1], attn._atf_wo_t.shape[1])

    return _drc_linear(forward)


class Qwen4ExpAttention(nn.Module):
    """Gated GQA attention with QK-norm and partial RoPE.

    Dense attention is exact w.r.t. QSA while the context is at most ``config.dense_attention_exact_len``; the
    indexer weights are then loaded but not used. Above it the paged forms run QSA.
    """

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        self.config = config
        self.tp = config.attn_tp
        self.num_heads = config.num_attention_heads // self.tp.size  # per rank
        self.num_kv_heads = kv_heads_per_rank(config, self.tp)
        self.head_dim = config.head_dim
        h = config.hidden_size
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)
        self.q_norm = Qwen4ExpRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen4ExpRMSNorm(self.head_dim, config.rms_norm_eps)
        if config.indexer_n_heads:
            self.indexer = Qwen4ExpQSAIndexerWeights(config)
        # Plain causal attention when there is no indexer, or when no request can be longer than the QSA budget
        # (then QSA selects every block: dense is exact, and the indexer and its cache are skipped).
        self.dense = not config.indexer_n_heads or (
            config.max_model_len is not None
            and config.max_model_len <= config.dense_attention_exact_len
        )
        # Kernel-layout copies of the fused decode projections (the originals stay for prefill).
        self._atf_ready = False
        w = self.q_proj.weight
        nq = self.num_heads * self.head_dim
        self.register_buffer("_atf_wqkv_t", torch.empty(h, 2 * nq + 2 * self.num_kv_heads * self.head_dim,
                                                        dtype=w.dtype, device=w.device), persistent=False)
        self.register_buffer("_atf_wo_t", torch.empty(nq, h, dtype=w.dtype, device=w.device), persistent=False)
        self.register_load_state_dict_post_hook(_atf_fill)
        self.o_proj.forward = types.MethodType(_atf_o_proj_forward(self), self.o_proj)

    def _qkv_torch(self, x: torch.Tensor, positions: torch.Tensor):
        b, t, _ = x.shape
        q, gate = self.q_proj(x).view(b, t, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        # Normalize q / k as contiguous [rows, head_dim]: on the strided [B, T, H, D] view neuronx-cc issues one
        # Scalar and one Vector instruction for each (token, head) row.
        d = self.head_dim
        q = self.q_norm(q.contiguous().view(-1, d)).view(b, t, self.num_heads, d)
        k = self.k_norm(self.k_proj(x).reshape(-1, d)).view(b, t, self.num_kv_heads, d)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        cos, sin = rope_cos_sin(self.config, positions, x.dtype)
        rope = apply_partial_rope if self.dense else apply_partial_rope_no_concat
        return rope(q, cos, sin), rope(k, cos, sin), v, gate.reshape(b, t, -1)

    def _qkv_one(self, x: torch.Tensor, positions: torch.Tensor):
        b, t, _ = x.shape
        x2 = x.reshape(b * t, x.shape[-1])
        if not _atf_ok(self, x2):
            return self._qkv_torch(x, positions)
        from .kernels.attn_tkg import attn_qkv_tkg

        d = self.head_dim
        cos, sin = rope_cos_sin(self.config, positions, x.dtype)
        r = cos.shape[-1]
        out = _nki(attn_qkv_tkg)(x=x2, w_t=self._atf_wqkv_t, cos=cos.reshape(b * t, r), sin=sin.reshape(b * t, r),
                                  q_w=self.q_norm.weight, k_w=self.k_norm.weight, eps=self.q_norm.eps, d=d)
        nq = self.num_heads * 2 * d
        qg = out[:, :nq].reshape(b, t, self.num_heads, 2 * d)
        k = out[:, nq : nq + d].reshape(b, t, 1, d)
        v = out[:, nq + d :].reshape(b, t, 1, d)
        return qg[..., :d], k, v, qg[..., d:].reshape(b, t, -1)

    def _qkv(self, x: torch.Tensor, positions: torch.Tensor):
        """``(q, k, v, gate)``; decode-shaped steps over batch chunks of at most _DECODE_ROW_CHUNK rows."""
        b, t = x.shape[0], x.shape[1]
        if not _drc_rows(b * t) or t > _DECODE_ROW_CHUNK:
            return self._qkv_one(x, positions)
        bc = max(1, _DECODE_ROW_CHUNK // t)
        parts = [self._qkv_one(x[i : i + bc], positions[i : i + bc]) for i in range(0, b, bc)]
        return tuple(torch.cat([p[j] for p in parts]) for j in range(len(parts[0])))

    def _qsa_mask_paged(self, x, positions, meta, rows, col):
        """QSA mask over the paged raw indexer keys (key-only cache, one key per token).

        Same read-after-write rule as the KV: the current tokens' keys are put into the gathered window directly
        (``rows`` / ``col`` as for K/V)."""
        b, t, _ = x.shape
        iq, ik = self.indexer.project(x, positions)
        cache = self.idx_cache  # [blocks, 1, block, D]
        bs = cache.shape[2]
        slots = meta["slot_mapping"].long()
        tok = ik.reshape(b * t, 1, -1).to(cache.dtype)
        kv_write(cache, kv_rows(slots, cache), tok)
        table = meta["block_table_tensor"][:b].long()
        win = cache[table].flatten(1, 3)[..., : ik.shape[-1]]  # [B, S, D]
        s_ctx = win.shape[1]
        win = torch.cat([win, win.new_zeros(b, 1, win.shape[-1])], dim=1)
        win[rows, col.clamp(max=s_ctx)] = tok.view(b, t, -1)
        return self.indexer.select(iq, win[:, :s_ctx].to(ik.dtype), positions)

    def forward_paged(self, x: torch.Tensor, positions: torch.Tensor, meta: dict,
                      num_valid: torch.Tensor | None = None, idx_meta: dict | None = None):
        """Attention over the runner's paged KV cache (``[blocks, kv_heads, block, D]``).

        Writes the new K/V at ``slot_mapping`` (padding goes to the null block) and attends over the blocks of each
        row's block table, masked to key positions ``<=`` the query position. Dense attention and QSA with an
        indexer cache take the forms of :func:`_paged_decode` / :func:`_paged_prefill`. The general form below puts
        the current tokens' K/V into the gathered window directly: on neuronx-cc, a cache write is not guaranteed
        visible to a gather in the same graph. Padding tokens (past ``num_valid``) go to a discarded extra column.
        """
        if self.dense or idx_meta is not None:
            return (_paged_decode if x.shape[1] == 1 else _paged_prefill)(self, x, positions, meta, num_valid, idx_meta)
        b, t, _ = x.shape
        q, k, v, gate = self._qkv(x, positions)
        bs = self.k_cache.shape[2]
        slots = meta["slot_mapping"].long()
        k_tok = k.reshape(b * t, self.num_kv_heads, self.head_dim).to(self.k_cache.dtype)
        v_tok = v.reshape(b * t, self.num_kv_heads, self.head_dim).to(self.v_cache.dtype)
        kv_rows_ = kv_rows(slots, self.k_cache)
        kv_write(self.k_cache, kv_rows_, k_tok)
        kv_write(self.v_cache, kv_rows_, v_tok)

        table = meta["block_table_tensor"][:b].long()  # [B, max_blocks]
        kc = self.k_cache[table].permute(0, 2, 1, 3, 4).flatten(2, 3)  # [B, KVH, S, D]
        vc = self.v_cache[table].permute(0, 2, 1, 3, 4).flatten(2, 3)
        s_ctx = kc.shape[2]
        col = positions.long()
        if num_valid is not None:
            pad = torch.arange(t, device=x.device).view(1, t) >= num_valid.view(b, 1)
            col = torch.where(pad, torch.full_like(col, s_ctx), col)
        rows = torch.arange(b, device=x.device).view(b, 1).expand(b, t)
        extra = kc.new_zeros(b, self.num_kv_heads, 1, self.head_dim)
        kc, vc = torch.cat([kc, extra], dim=2), torch.cat([vc, extra], dim=2)
        kc[rows, :, col] = k_tok.view(b, t, self.num_kv_heads, self.head_dim)
        vc[rows, :, col] = v_tok.view(b, t, self.num_kv_heads, self.head_dim)
        kc, vc = kc[:, :, :s_ctx], vc[:, :, :s_ctx]
        kv_pos = torch.arange(s_ctx, device=x.device)
        # Positions past a row's last query were never written (block-table padding, the rest of the open block):
        # device HBM there is not zeroed and can hold NaN, and a masked key still meets its value as 0 * NaN in the
        # softmax-weighted sum.
        written = kv_pos.view(1, 1, -1, 1) <= positions.amax(dim=1).view(b, 1, 1, 1)
        kc = torch.where(written, kc, torch.zeros_like(kc))
        vc = torch.where(written, vc, torch.zeros_like(vc))
        mask = kv_pos.view(1, 1, 1, -1) <= positions.view(b, 1, t, 1)
        if not self.dense:
            mask = mask & self._qsa_mask_paged(x, positions, idx_meta, rows, col)[:, None]
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype),
            attn_mask=mask, scale=self.head_dim**-0.5, enable_gqa=True,
        )
        out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
        return all_reduce(self.o_proj(out), self.tp)


# Above max_model_len 65,536 the QSA block top-k runs over more than 16,384 blocks. neuronx-cc fails on the top-k
# (ISGV902) when the operand also has more than 128 rows and k > 8. Each row's top-k is independent of the other rows,
# so the top-k over chunks of at most _QSA_TOPK_ROW_CHUNK rows, concatenated, gives the same indices.
_QSA_TOPK_ROW_CHUNK = 128
_QSA_TOPK_MAX_WIDTH = 16384  # widest top-k operand that compiles with more than 128 rows


def _topk_needs_row_chunks(rows: int, width: int) -> bool:
    return rows > _QSA_TOPK_ROW_CHUNK and width > _QSA_TOPK_MAX_WIDTH


def _topk_indices_row_chunked(scores: torch.Tensor, k: int) -> torch.Tensor:
    """``torch.topk(scores, k, dim=-1).indices`` computed over chunks of <= _QSA_TOPK_ROW_CHUNK rows."""
    lead, n = scores.shape[:-1], scores.shape[-1]
    x = scores.reshape(-1, n)
    c = _QSA_TOPK_ROW_CHUNK
    parts = [torch.topk(x[r:r + c], k, dim=-1).indices for r in range(0, x.shape[0], c)]
    return torch.cat(parts, dim=0).view(*lead, k)


def _block_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The top-k block indices of ``scores`` ``[..., nb]`` (row chunks where the shape needs them)."""
    if _topk_needs_row_chunks(scores[..., 0].numel(), scores.shape[-1]):
        return _topk_indices_row_chunked(scores, k)
    return torch.topk(scores, k, dim=-1).indices


class Qwen4ExpQSAIndexerWeights(nn.Module):
    """QSA indexer: scores 4-token key blocks per query and selects the top blocks.

    ``project`` gives the per-token indexer query ``[B, T, Hi, D]`` (normed, RoPE at the query position) and the raw
    key ``[B, T, D]`` that is cached (one per token). ``select`` turns a window of raw keys at absolute positions
    ``0..S-1`` into the boolean token mask ``[B, T, S]`` of QSA: the top ``budget / ratio`` complete blocks plus the
    open block's tokens up to the query (the reference semantics: a block is the mean of ``ratio`` raw keys, normed,
    RoPE at its first position; score = sum over heads of relu(q . k) / sqrt(D)). With at most ``budget / ratio``
    complete blocks every block is selected, i.e. dense causal attention.
    """

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        d = config.indexer_head_dim
        self.config = config
        self.n_heads = config.indexer_n_heads
        self.head_dim = d
        self.ratio = config.indexer_compress_ratio
        self.block_topk = config.indexer_budget // config.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(
            config.hidden_size, (config.indexer_n_heads + config.indexer_kv_heads) * d, bias=False
        )
        self.q_layernorm = Qwen4ExpRMSNorm(d, config.rms_norm_eps)
        self.k_layernorm = Qwen4ExpRMSNorm(d, config.rms_norm_eps)

    def project(self, x: torch.Tensor, positions: torch.Tensor):
        b, t, _ = x.shape
        q, k = self.index_qk_proj(x).split([self.n_heads * self.head_dim, self.head_dim], dim=-1)
        q = self.q_layernorm(q.view(b, t, self.n_heads, self.head_dim))
        cos, sin = rope_cos_sin(self.config, positions, x.dtype)
        return apply_partial_rope_no_concat(q, cos, sin), k

    def select(self, q: torch.Tensor, raw_k: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        b, t = positions.shape
        s = raw_k.shape[1]
        r = self.ratio
        nb = s // r
        pooled = raw_k[:, : nb * r].reshape(b, nb, r, self.head_dim).float().mean(dim=2).to(raw_k.dtype)
        pooled = self.k_layernorm(pooled)
        start = (torch.arange(nb, device=raw_k.device) * r).view(1, nb).expand(b, nb)
        cos, sin = rope_cos_sin(self.config, start, raw_k.dtype)
        pooled = apply_partial_rope_no_concat(pooled.unsqueeze(2), cos, sin).squeeze(2)  # [B, nb, D]
        scores = torch.einsum("bthd,bjd->btjh", q.float(), pooled.float()).relu().sum(-1)
        scores = scores / self.head_dim**0.5  # [B, T, nb]
        complete = (positions.long() + 1) // r  # complete blocks visible to each query
        valid = torch.arange(nb, device=raw_k.device).view(1, 1, nb) < complete.unsqueeze(-1)
        scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
        top = _block_topk(scores, min(self.block_topk, nb))
        chosen = torch.zeros_like(valid).scatter(-1, top, True) & valid
        tok = torch.arange(s, device=raw_k.device)
        in_block = chosen.gather(-1, (tok // r).clamp(max=nb - 1).view(1, 1, s).expand(b, t, s))
        tail_start = (complete * r).unsqueeze(-1)
        before_tail = tok.view(1, 1, s) < tail_start
        tail = (tok.view(1, 1, s) >= tail_start) & (tok.view(1, 1, s) <= positions.long().unsqueeze(-1))
        return (in_block & before_tail) | tail


# ─────────────────────────────────────────────────────────────────────────────
# Gated DeltaNet
# ─────────────────────────────────────────────────────────────────────────────


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _gdn_mask_pack_host() -> torch.Tensor:
    """The gdn_cte (Schur) mask pack, built on the host CPU (``from_numpy``, also under ``torch.device("meta")``)."""
    from nkilib.experimental.gdn import build_mask_pack

    return torch.from_numpy(build_mask_pack())


def _gdn_mask_fill(mod: "Qwen4ExpGatedDeltaNet", *_args) -> None:
    """load_state_dict post-hook (and real-device construction): the host-built mask pack into the buffer."""
    with torch.no_grad():
        mod._gdn_mask_pack_dev = _gdn_mask_pack_host().to(torch.float32).to(mod.A_log.device).clone()


def _zero_padding(num_valid, *xs):
    """Zero the right-padding tokens of ``[B, T, ...]`` tensors (``None``: no padding).

    beta = 0 / g = 0 on padding stops the GDN prefill state update only for finite inputs: ``k * (v - k^T S) * 0`` is
    NaN when the padding's q / k / v are, and padding hidden states on the device are not guaranteed finite.
    """
    if num_valid is None:
        return xs
    b, t = xs[0].shape[:2]
    pad = torch.arange(t, device=xs[0].device).view(1, t) >= num_valid.view(b, 1)
    return tuple(torch.where(pad.view(b, t, *([1] * (x.dim() - 2))), torch.zeros_like(x), x) for x in xs)


class Qwen4ExpGatedDeltaNet(nn.Module):
    """Gated DeltaNet linear attention.

    State: ``conv_state`` ``[B, conv_dim, kernel]`` (last raw q|k|v inputs) and ``recurrent_state``
    ``[B, Hv, Dk, Dv]`` fp32.
    """

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        self.tp = config.attn_tp
        self.num_k_heads = config.linear_num_key_heads // self.tp.size  # per rank
        self.num_v_heads = config.linear_num_value_heads // self.tp.size
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.kernel = config.linear_conv_kernel_dim
        h = config.hidden_size
        self.in_proj_qkv = nn.Linear(h, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(h, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(h, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(h, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, self.kernel, groups=self.conv_dim, bias=False
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim, config.rms_norm_eps, config.output_gate_type
        )
        self.out_proj = nn.Linear(self.value_dim, h, bias=False)
        for lin in (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a, self.out_proj):
            wio_wrap(lin)
        # The gdn_cte mask pack [10, 128, 128] fp32 is a device buffer of each GDN layer (a graph input, like a
        # weight). Built in the graph, it costs thousands of device instructions in every prefill. fp32, not int32
        # bits: an in-graph int32 -> fp32 bitcast of the graph input makes neuronx-cc abort (NCC_IDDT901). On the meta
        # device it stays meta until the post-hook fills it.
        host = _gdn_mask_pack_host()
        self.register_buffer("_gdn_mask_pack_dev", torch.empty(host.shape, dtype=torch.float32, device=self.A_log.device),
                             persistent=False)
        if not self.A_log.is_meta:
            _gdn_mask_fill(self)
        self.register_load_state_dict_post_hook(_gdn_mask_fill)

    def init_state(self, batch: int, dtype: torch.dtype, device=None):
        conv = torch.zeros(batch, self.conv_dim, self.kernel, dtype=dtype, device=device)
        rec = torch.zeros(
            batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
            dtype=torch.float32, device=device,
        )
        return conv, rec

    def _conv(self, mixed: torch.Tensor, conv_state: torch.Tensor, num_valid: torch.Tensor | None):
        """Causal depthwise conv + silu over ``[B, C, T]`` continuing from ``conv_state``."""
        weight = self.conv1d.weight.squeeze(1)
        if mixed.shape[-1] == 1 and _kernels_available(mixed) and mixed.shape[1] % 128 == 0:
            # One-token decode as one NKI kernel. A kernel call ends the compiler's layout propagation, so the layout
            # of the new window does not travel back to the in_proj_qkv output (in_proj_qkv weight transposes).
            from .kernels.gdn_conv_decode import gdn_conv_decode

            b = mixed.shape[0]
            if num_valid is None:
                keep = torch.ones(b, 1, dtype=torch.int32, device=mixed.device)
            else:
                keep = (num_valid.view(b, 1) > 0).to(torch.int32)
            out, win = _nki(gdn_conv_decode)(
                mixed=mixed[..., 0].contiguous(),
                conv_state=conv_state.to(mixed.dtype).contiguous(),
                weight=self.conv1d.weight.squeeze(1).float().contiguous(),
                keep=keep,
            )
            return out.unsqueeze(-1), win
        x = torch.cat([conv_state.to(mixed.dtype), mixed], dim=-1)  # [B, C, K + T] (fp32 state: v2._conv_state_in)
        if mixed.shape[-1] == 1:
            # One-token decode: the output is the window of the last K inputs dotted with the weights, and that
            # window is the new state. Elementwise, without the prefill kernel and the window gather.
            win = x[..., 1:]
            out = F.silu((win.float() * weight.float()).sum(-1, keepdim=True)).to(mixed.dtype)
            if num_valid is not None:  # a row with no valid input keeps its window
                win = torch.where(num_valid.view(-1, 1, 1) > 0, win, conv_state.to(win.dtype))
            return out, win
        # The prefill conv starts from zero padding. A continued request prepends the last K inputs and drops the
        # corresponding outputs. The new window is taken here (it must end at the last valid input), not from the
        # kernel.
        if _kernels_available(mixed):
            # The kernel gets the whole concatenate and K outputs are dropped. With the slice x[..., 1:], the
            # compiler splits the concatenate and the slice at different columns, and one core copies halo columns
            # that the other core writes, with no barrier.
            from nkilib.experimental.gdn import gdn_conv1d_prefill

            out, _ = _nki(gdn_conv1d_prefill)(mixed=x, conv_weight=weight.float())
            return out[..., self.kernel:], window_after(x, num_valid, self.kernel)
        from nkilib.experimental.gdn.gdn_conv1d_torch import gdn_conv1d_prefill_torch_ref

        out, _ = gdn_conv1d_prefill_torch_ref(x[..., 1:], weight)
        return out[..., self.kernel - 1 :], window_after(x, num_valid, self.kernel)

    def _decode_kernel(self, x, mixed, recurrent_state):
        """One-token step with the fused nkilib-derived ``gdn_tkg_act`` (l2norm, beta, g, recurrence and the gated
        RMSNorm in one kernel).

        ``gdn_tkg_act`` is ``gdn_tkg`` with the activation tables grouped: the gate activation on z runs once for all
        heads and the RMSNorm rsqrt once for each ``rsqrt_group`` = 8 heads, so the activation engine does not reload
        its table twice per head. It computes the out and state of ``gdn_tkg``. Above _GDN_ACT_MAX_B rows ``gdn_tkg``
        runs: on the device, ``gdn_tkg_act`` gives wrong outputs in the 32-row decode graph."""
        from .kernels.gdn_tkg import gdn_tkg
        from .kernels.gdn_tkg_act import gdn_tkg_act

        b = x.shape[0]
        rep = self.num_v_heads // self.num_k_heads
        q, k, v = mixed[..., 0].split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        # GQA-expand q/k to value heads (value head h reads key head h // rep).
        q = q.view(b, self.num_k_heads, self.head_k_dim).repeat_interleave(rep, dim=1)
        k = k.view(b, self.num_k_heads, self.head_k_dim).repeat_interleave(rep, dim=1)
        bh = b * self.num_v_heads
        out, state = _nki(gdn_tkg_act if b <= _GDN_ACT_MAX_B else gdn_tkg)(
            q=q.reshape(bh, -1).to(x.dtype),
            k=k.reshape(bh, -1).to(x.dtype),
            v=v.reshape(bh, -1).to(x.dtype),
            b=self.in_proj_b(x).float().reshape(bh),
            a=self.in_proj_a(x).float().reshape(bh),
            A_log=self.A_log.float(),
            dt_bias=self.dt_bias.float(),
            z=self.in_proj_z(x).reshape(bh, -1).to(x.dtype),
            norm_weight=self.norm.weight.float(),
            state_in=recurrent_state.reshape(bh, self.head_k_dim, self.head_v_dim).float(),
            gate_activation=self.norm.activation,
            **({"rsqrt_group": 8} if b <= _GDN_ACT_MAX_B else {}),
        )
        out = out.to(x.dtype).reshape(b, 1, self.value_dim)
        return all_reduce(self.out_proj(out), self.tp), state.reshape(recurrent_state.shape)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        num_valid: torch.Tensor | None = None,
    ):
        """``num_valid`` ``[B]``: inputs past it (right padding) leave the state unchanged."""
        # A prefill step with checkpoint offsets runs both delta-rule passes in one gdn_cte_nonalias call (see
        # _delta_rule). _ckpt_na3 holds the first pass's arguments until the second call.
        self._ckpt_na3 = ({"phase": 1} if CKPT_OFFSETS[0] is not None and x.dim() == 3 and x.shape[1] > 1
                          else None)
        try:
            return self._forward(x, conv_state, recurrent_state, num_valid)
        finally:
            self._ckpt_na3 = None

    def _forward(self, x, conv_state, recurrent_state, num_valid):
        b, t, _ = x.shape
        raw = self.in_proj_qkv(x).transpose(1, 2)
        ckpt = CKPT_OFFSETS[0] if t > 1 else None
        if ckpt is not None:
            conv_ckpt = window_after(torch.cat([conv_state, raw], dim=-1), ckpt, self.kernel)
        mixed, conv_state = self._conv(raw, conv_state, num_valid)
        if t == 1 and _kernels_available(x):
            # Decode rows are never padding within a row (padding rows use a dummy slot).
            out, recurrent_state = self._decode_kernel(x, mixed, recurrent_state)
            return out, conv_state, recurrent_state
        q, k, v = mixed.transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = _l2norm(q.reshape(b, t, self.num_k_heads, self.head_k_dim).float())
        k = _l2norm(k.reshape(b, t, self.num_k_heads, self.head_k_dim).float())
        v = v.reshape(b, t, self.num_v_heads, self.head_v_dim); q, k, v = _zero_padding(num_valid, q, k, v)

        beta = torch.sigmoid(self.in_proj_b(x).float()).transpose(1, 2)  # [B, Hv, T]
        g_log = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        if num_valid is not None:
            # decay 1 and no update on padding: the recurrent state passes through.
            pad = torch.arange(t, device=x.device).view(1, t) >= num_valid.view(b, 1)
            beta = beta.masked_fill(pad.view(b, 1, t), 0.0)
            g_log = g_log.masked_fill(pad.view(b, t, 1), 0.0)
        cte_args = dict(
            query=q.transpose(1, 2).to(x.dtype),
            key=k.transpose(1, 2).to(x.dtype),
            value=v.transpose(1, 2).to(x.dtype),
            g_log=g_log.transpose(1, 2).contiguous(),
            beta=beta.contiguous(),
            scale=self.head_k_dim**-0.5,
            mask_pack=self._gdn_mask_pack_dev.to(x.device),
            recurrent_state=recurrent_state.float(),
        )
        if ckpt is not None:
            # The state after `ckpt` inputs: zero gates past the offset keep it (the delta rule passes it through).
            keep = torch.arange(t, device=x.device).view(1, t) < ckpt.view(b, 1)
            _, rec_ckpt = self._delta_rule(dict(cte_args, beta=beta.masked_fill(~keep.view(b, 1, t), 0.0).contiguous(),
                                                g_log=g_log.masked_fill(~keep.view(b, t, 1), 0.0).transpose(1, 2).contiguous()),
                                           x, t, g_log.masked_fill(~keep.view(b, t, 1), 0.0),
                                           beta.masked_fill(~keep.view(b, 1, t), 0.0))
            CKPT_OUT[id(self)] = (rec_ckpt, conv_ckpt)
        out, recurrent_state = self._delta_rule(cte_args, x, t, g_log, beta)
        out = out.to(x.dtype).transpose(1, 2)  # [B, T, Hv, Dv]
        z = self.in_proj_z(x).reshape(b, t, self.num_v_heads, self.head_v_dim)
        out = self.norm(out, z).reshape(b, t, self.value_dim)
        return all_reduce(self.out_proj(out), self.tp), conv_state, recurrent_state

    def _delta_rule(self, cte_args, x, t, g_log, beta):
        """The prefill delta rule: ``out`` [B, Hv, T, Dv] and the final state ``[B, Hv, Dk, Dv]``.

        With prefix-cache checkpoint offsets on the kernel path, the checkpoint pass (gates masked past the offset)
        and the main pass become batch rows [0, B) and [B, 2B) of ONE gdn_cte_nonalias call. nkilib gdn_cte updates
        its state input in place, and two kernels that read the same page-read state are not ordered on the device.
        One call has no second kernel to reorder. The first call (the checkpoint pass) only keeps its arguments and
        returns ``(None, None)``; the second call writes the checkpoint state into CKPT_OUT.
        """
        st = getattr(self, "_ckpt_na3", None)
        if st is None or not (t % GDN_CTE_CHUNK == 0 and _kernels_available(x)):
            return self._delta_rule_one(cte_args, x, t, g_log, beta)
        if st["phase"] == 1:  # the checkpoint pass (forward calls it first): keep its arguments
            st.update(phase=2, args=cte_args)
            return None, None
        from .kernels.gdn_cte_nonalias import gdn_cte_nonalias

        st["phase"] = 3
        a1, a2 = st.pop("args"), cte_args
        b = x.shape[0]
        args = {k: (torch.cat([a1[k], a2[k]], dim=0).contiguous() if k in ("query", "key", "value", "g_log", "beta") else v)
                for k, v in a2.items() if k != "recurrent_state"}
        s0 = a2["recurrent_state"]
        out, state = _nki(gdn_cte_nonalias)(**args, initial_state=torch.cat([s0, s0], dim=0).contiguous())
        CKPT_OUT[id(self)] = (state[:b], CKPT_OUT[id(self)][1])
        return out[b:], state[b:]

    def _delta_rule_one(self, cte_args, x, t, g_log, beta):
        if t % GDN_CTE_CHUNK == 0 and _kernels_available(x):
            from nkilib.experimental.gdn import gdn_cte

            out, recurrent_state = _nki(gdn_cte)(**cte_args)
        elif torch.compiler.is_compiling():
            # Model Runner V2 compiles every graph, also in CPU mode. nkilib's torch reference validates its mask with
            # a data-dependent torch.equal, which dynamo cannot trace. Use the shared chunked delta rule here (the
            # same GQA head repeat, scale and l2 norm). It returns [B, T, Hv, Dv].
            from vllm_neuron.functional.gated_delta_net import chunked_gated_delta_rule

            rep = self.num_v_heads // self.num_k_heads
            qq, kk = cte_args["query"].transpose(1, 2), cte_args["key"].transpose(1, 2)
            if rep > 1:
                qq, kk = qq.repeat_interleave(rep, dim=2), kk.repeat_interleave(rep, dim=2)
            out, recurrent_state = chunked_gated_delta_rule(
                qq, kk, cte_args["value"].transpose(1, 2), g=g_log, beta=beta.transpose(1, 2),
                initial_state=cte_args["recurrent_state"])
            out = out.transpose(1, 2)
        else:
            from nkilib.experimental.gdn.gdn_cte_torch import gdn_cte_torch_ref

            out, recurrent_state = gdn_cte_torch_ref(**cte_args)
        return out, recurrent_state


# ─────────────────────────────────────────────────────────────────────────────
# MoE
# ─────────────────────────────────────────────────────────────────────────────


class Qwen4ExpRouter(nn.Module):
    """The router weight ``[E, H]``. Qwen4ExpSparseMoe routes (softmax top-k, renormalized)."""

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.num_experts, config.hidden_size))


# FP8 routed experts (FP8 checkpoint, Qwen4ExpConfig.expert_fp8): trn2 FP8 e4m3 (IEEE-style, max 240) stored as
# torch.float8_e4m3fn (Lite passes the bits through; codes |q| < 256 have the same value in both formats), one fp32
# scale per output channel. The loader requantizes them from the checkpoint's 128 x 128 block scales
# (model_bf16._load_per_expert). Prefill: moe_cte_dyn FP8 x FP8 double_row with per-token activation scales. Decode:
# nkilib's all-expert moe_tkg in its FP8 ROW format (kernels/moe_tkg_fp8.py). Without a kernel (CPU) the weights are
# dequantized (W = q * s, rounded to the activation dtype) and the BF16 fallbacks run.
FP8_E4M3_TRN2_MAX = 240.0


def fp8_row_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``w`` ``[out, in]`` (fp32) -> (``q`` float8_e4m3fn ``[out, in]`` with ``|q| <= 240``, fp32 scale ``[out]``)
    such that ``w ~= q * scale[:, None]``. All-zero rows get scale 1."""
    w = w.float()
    amax = w.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / FP8_E4M3_TRN2_MAX, torch.ones_like(amax))
    q = (w / scale[:, None]).clamp(-FP8_E4M3_TRN2_MAX, FP8_E4M3_TRN2_MAX).to(torch.float8_e4m3fn)
    return q, scale


def fp8_row_dequant(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``q`` (kernel layout, last dim = output channel; ``gate_up`` can be viewed ``[E, H, 2, I]``) times its row
    scale ``[E, 1, C]``, in ``dtype``."""
    s = scale.view(*scale.shape[:-1], *q.shape[scale.dim() - 1:]) if q.dim() > scale.dim() else scale
    return (q.to(torch.float32) * s).to(dtype)


class Qwen4ExpExperts(nn.Module):
    """Expert weights as 3-D tensors in the layout that the nkilib MoE kernels read.

    ``gate_up_proj`` ``[E, H, 2I]`` (gate columns first, viewed as ``[E, H, 2, I]``) and ``down_proj`` ``[E, I, H]``:
    the last two dims of the HF layout (``[E, 2I, H]``, ``[E, H, I]``) transposed once at load, so no step transposes
    the experts.

    ``E`` is this rank's ``num_experts / W`` experts with the full intermediate.

    ``fp8=True``: the weights are FP8 (``torch.float8_e4m3fn`` holding trn2 e4m3 values,
    ``|q| <= 240``) with per-output-channel fp32 scales ``gate_up_scale`` ``[E, 1, 2I]`` (gate columns then up
    columns) and ``down_scale`` ``[E, 1, H]``: ``W = q * scale`` (see :func:`fp8_row_quantize`).
    """

    def __init__(self, config: Qwen4ExpConfig, fp8: bool = False):
        super().__init__()
        e, h, i = config.num_experts // config.tp.size, config.hidden_size, config.moe_intermediate_size
        self.fp8 = fp8
        if fp8:
            f8 = torch.float8_e4m3fn
            self.gate_up_proj = nn.Parameter(torch.empty(e, h, 2 * i, dtype=f8), requires_grad=False)
            self.down_proj = nn.Parameter(torch.empty(e, i, h, dtype=f8), requires_grad=False)
            self.gate_up_scale = nn.Parameter(torch.empty(e, 1, 2 * i, dtype=torch.float32), requires_grad=False)
            self.down_scale = nn.Parameter(torch.empty(e, 1, h, dtype=torch.float32), requires_grad=False)
        else:
            self.gate_up_proj = nn.Parameter(torch.empty(e, h, 2 * i))
            self.down_proj = nn.Parameter(torch.empty(e, i, h))


class Qwen4ExpMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _moe_decode_gather(x, gate_up, down, weights, experts, base):
    """Static-shape decode MoE in PyTorch: gather each token's top-k expert weights.

    ``gate_up`` ``[E_L, H, 2, I]``, ``down`` ``[E_L, I, H]`` (kernel layout, this rank's experts
    ``[base, base + E_L)``); ``weights`` / ``experts`` ``[T, K]`` global. Experts of other ranks contribute zero here.
    Memory is ``T*K`` expert matrices (CPU runs).
    """
    local = experts.long() - base.long()
    mine = (local >= 0) & (local < gate_up.shape[0])
    local = torch.where(mine, local, torch.zeros_like(local))
    gu = gate_up[local]  # [T, K, H, 2, I]
    h = torch.einsum("th,tkhgi->tkgi", x, gu)
    act = F.silu(h[:, :, 0]) * h[:, :, 1]  # [T, K, I]
    y = torch.einsum("tki,tkih->tkh", act, down[local])
    w = torch.where(mine, weights, torch.zeros_like(weights))
    return (y * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)


# moe_block_tkg loads one expert's gate/up weights in gu_chunks DMAs; gu_chunks must divide the 128-row tiles of H per
# program (H / 128 / LNC). Its default 5 fits H = 2,560 (10 tiles per program). For another hidden size, pass the
# largest divisor that is at most 5 (H = 2,048: 8 tiles, 4 chunks).
_MOE_GU_CHUNKS_DEFAULT = 5


def _moe_gu_chunks(h: int) -> dict:
    """``gu_chunks`` keyword for moe_block_tkg: empty when the kernel default divides the tiles per program."""
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    tiles = h // 128 // max(1, get_logical_nc_config())
    if tiles <= 0 or tiles % _MOE_GU_CHUNKS_DEFAULT == 0:
        return {}
    return {"gu_chunks": max(c for c in range(1, _MOE_GU_CHUNKS_DEFAULT + 1) if tiles % c == 0)}


def _moe_block_fill(moe: "Qwen4ExpSparseMoe", *_args) -> None:
    """load_state_dict post-hook: the kernel-layout copies of the router and shared-expert weights."""
    w = moe.gate.weight
    if w.is_meta:  # not loaded (meta-device construction)
        return
    with torch.no_grad():
        moe._mbf_router_wt = w.t().contiguous()  # [H, E]
        se = moe.shared_expert
        moe._mbf_shared_gu = torch.cat(  # [H, 2 * I_s + 1]: gate | up | shared-expert gate
            [se.gate_proj.weight.t(), se.up_proj.weight.t(), moe.shared_expert_gate.weight.t()], dim=1).contiguous()
        moe._mbf_shared_down = se.down_proj.weight.t().contiguous()  # [I_s, H]


def _moe_block_fill_fp8(moe: "Qwen4ExpSparseMoe", *_args) -> None:
    """load_state_dict post-hook: gate/up row scales [E_L, 1, 2I] -> [E_L, 128, 2, I / 128] ([e, i0, g, i1])."""
    s = moe.experts.gate_up_scale
    if s.is_meta:
        return
    e, _, two_i = s.shape
    with torch.no_grad():
        moe._mbf_gu_scale_t = s.view(e, 2, two_i // 256, 128).permute(0, 3, 1, 2).contiguous()


class Qwen4ExpSparseMoe(nn.Module):
    """Softmax top-k MoE + sigmoid-gated shared expert.

    The MoE routes through ``vllm_neuron.functional``: router, then ``moe_cte`` for prefill and ``moe_tkg`` for decode
    -- static shapes, NKI kernels on device, PyTorch fallbacks on CPU.

    Fused decode MoE block: a decode step of up to _MOE_BLOCK_FUSED_MAX_T rows (TP > 1, kernels available) runs as
    ONE kernel per layer before the all-reduce: router + top-k + renorm + this rank's routed experts (a dynamic loop
    over the routed local experts only) + the sharded shared expert and its sigmoid gate (kernels/moe_block_tkg.py;
    FP8 experts: moe_block_tkg_fp8_pf in kernels/moe_block_tkg_pf.py). It replaces five launches per layer. It needs
    the router / shared-expert weights in the kernel layout: non-persistent buffers that a load_state_dict post-hook
    fills. An FP8 intermediate that is not a multiple of 128 does not use the fused kernel (128-row tiles).
    """

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        self.tp = config.tp
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.gate = Qwen4ExpRouter(config)
        self.experts = Qwen4ExpExperts(config, fp8=config.expert_fp8)
        self.shard_shared = config.shared_expert_tp
        self.shared_expert = Qwen4ExpMLP(
            config.hidden_size,
            config.shared_expert_intermediate_size // (config.tp_size if self.shard_shared else 1))
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)
        fp8 = config.expert_fp8
        self._fused = None if fp8 and config.moe_intermediate_size % 128 else ("fp8" if fp8 else "bf16")
        if self._fused is not None:
            w = self.gate.weight
            e, h = w.shape
            i_s = self.shared_expert.down_proj.weight.shape[1]
            # non-persistent: not in state_dict / named_parameters (the loaders' completeness checks), moved by .to()
            self.register_buffer("_mbf_router_wt", torch.empty(h, e, dtype=w.dtype, device=w.device), persistent=False)
            self.register_buffer("_mbf_shared_gu", torch.empty(h, 2 * i_s + 1, dtype=w.dtype, device=w.device),
                                 persistent=False)
            self.register_buffer("_mbf_shared_down", torch.empty(i_s, h, dtype=w.dtype, device=w.device),
                                 persistent=False)
            self.register_load_state_dict_post_hook(_moe_block_fill)
        if self._fused == "fp8":
            s = self.experts.gate_up_scale
            e, _, two_i = s.shape
            self.register_buffer("_mbf_gu_scale_t", torch.empty(e, 128, 2, two_i // 256, dtype=torch.float32,
                                                                device=s.device), persistent=False)
            self.register_load_state_dict_post_hook(_moe_block_fill_fp8)
        for lin in (self.shared_expert.gate_proj, self.shared_expert.up_proj, self.shared_expert.down_proj,
                    self.shared_expert_gate):
            wio_wrap(lin)
        _wio_buffer(self.gate)  # not a Linear: only its [H, E] copy, which _routed_kernels gives to the router

    def forward(self, x: torch.Tensor, is_decode: bool = False) -> torch.Tensor:
        """The MoE; a decode-shaped step over row chunks (see _drc_rows)."""
        n = x.numel() // x.shape[-1]
        if not (is_decode and _drc_rows(n)):
            return self._forward_one(x, is_decode)
        flat = x.reshape(n, x.shape[-1])
        return torch.cat([self._forward_one(flat[a:b], is_decode) for a, b in _drc_spans(n)]).reshape(x.shape)

    def _forward_one(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        shape = x.shape
        t = x.numel() // shape[-1]
        if (self._fused is not None and is_decode and 0 < t <= _MOE_BLOCK_FUSED_MAX_T and self.tp.size > 1
                and _kernels_available(x)):
            return self._forward_fused(x, t)
        x = x.reshape(-1, shape[-1])
        shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        # Expert parallel: each rank adds its local experts. A split shared expert (intermediate columns per rank) joins
        # the same reduction; a replicated one is added once after it.
        routed = self._routed_kernels(x, is_decode)
        if self.shard_shared:
            out = all_reduce(routed + shared, self.tp)
        else:
            out = all_reduce(routed, self.tp) + shared
        return out.reshape(shape)

    def _forward_fused(self, x: torch.Tensor, t: int) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(t, shape[-1])
        ex = self.experts
        e, h, two_i = ex.gate_up_proj.shape
        rank = rank_tensor(self.tp, x.device).reshape(1, 1)
        # The shared expert joins the kernel only when it is split over the TP group (its partial sums then belong
        # to the same all-reduce); a replicated one is added after it.
        if self._fused == "fp8":
            from .kernels.moe_block_tkg_pf import moe_block_tkg_fp8_pf

            out = _nki(moe_block_tkg_fp8_pf)(
                x=x2, router_wt=self._mbf_router_wt, gate_up=ex.gate_up_proj.view(e, h, 2, two_i // 2),
                down=ex.down_proj, gate_up_scale_t=self._mbf_gu_scale_t, down_scale=ex.down_scale.view(e, h),
                shared_gu=self._mbf_shared_gu, shared_down=self._mbf_shared_down, rank_id=rank, top_k=self.top_k,
                with_shared=bool(self.shard_shared))
        else:
            from .kernels.moe_block_tkg import moe_block_tkg

            out = _nki(moe_block_tkg)(
                x=x2, router_wt=self._mbf_router_wt, gate_up=ex.gate_up_proj.view(e, h, 2, two_i // 2),
                down=ex.down_proj, shared_gu=self._mbf_shared_gu, shared_down=self._mbf_shared_down,
                rank_id=rank, top_k=self.top_k, with_shared=bool(self.shard_shared), **_moe_gu_chunks(h))
        out = all_reduce(out, self.tp)
        if not self.shard_shared:
            out = out + torch.sigmoid(self.shared_expert_gate(x2)) * self.shared_expert(x2)
        return out.reshape(shape)

    def _routed_kernels(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        import vllm_neuron.functional as NF
        from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
        from vllm.distributed.parallel_state import get_tp_group

        from vllm_neuron.functional.moe.router import RouterComputationOrder

        # Decode / verify rows read the [H, E] copy of the router weight (the same values as gate.weight.T).
        g = self.gate
        router_weights = g._wio_t if g._wio_ready and 0 < x.shape[0] <= _WEIGHTS_IN_OUT_MAX_T else g.weight.T
        # softmax over all experts -> top-k -> L1 renorm -> scatter to [T, E]
        affinities32 = NF.router(
            hidden_states=x,
            router_weights=router_weights,
            top_k=self.top_k,
            activation="softmax",
            computation_dtype=torch.float32,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )
        affinities = affinities32.to(x.dtype)
        e, h, two_i = self.experts.gate_up_proj.shape  # e = local experts
        gate_up = self.experts.gate_up_proj.view(e, h, 2, two_i // 2)
        down = self.experts.down_proj
        rank = rank_tensor(self.tp, x.device)
        if self.experts.fp8:  # FP8 weights + row scales (Qwen4ExpExperts)
            return _routed_fp8(self, x, affinities, rank, is_decode)
        if is_decode:
            weights, experts = torch.topk(affinities, self.top_k, dim=-1)
            experts = experts.to(torch.int32)  # the kernel has no int64 index support
            from vllm_neuron.utils.neuron_utils import can_run_kernel

            if not can_run_kernel(x):
                # moe_tkg has no PyTorch fallback (kernel or NKI simulator only).
                return _moe_decode_gather(x, gate_up, down, weights, experts, rank * e)
            # With EP the kernel processes this rank's experts for every token (all-expert mode, rank_id selects the
            # expert block).
            all_experts = self.tp.size > 1 or x.shape[0] * self.top_k >= self.num_experts
            return NF.moe_tkg(
                hidden_input=x,
                expert_gate_up_weights=gate_up,
                expert_down_weights=down,
                # selective mode scales by the affinity as an fp32 scalar operand
                expert_affinities=affinities if all_experts else affinities32,
                expert_index=experts,
                is_all_expert=all_experts,
                rank_id=rank.reshape(1, 1) if all_experts else None,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        if self.tp.size > 1:
            local = torch.arange(e, device=x.device, dtype=torch.int32) + rank * e
            affinities = NF.get_local_expert_affinities(affinities, local)
        from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation

        masked, token_position_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
            expert_affinities=affinities,
            num_local_experts=e,
            num_experts_per_token=self.top_k,
            block_size=MOE_CTE_BLOCK_SIZE,
            moe_group=get_tp_group(),
            tp_degree=1,
        )
        from vllm_neuron.utils.neuron_utils import can_run_kernel

        if can_run_kernel(x):  # skip the compute of empty blocks (kernels/moe_cte_dynamic.py)
            from .kernels.moe_cte_dynamic import default_static_blocks, moe_cte_dynamic

            return moe_cte_dynamic(
                x, masked, gate_up, down, token_position_to_id.to(dtype=torch.int32),
                block_to_expert.to(dtype=torch.int32), conditions.to(dtype=torch.int32),
                MOE_CTE_BLOCK_SIZE, default_static_blocks(e), skip_token=True, skip_weight=False)
        return NF.moe_cte(  # CPU without the NKI simulator
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=x,
            expert_affinities_masked=masked,
            gate_up_proj_weight=gate_up,
            down_proj_weight=down,
            activation_function=ActFnType.SiLU,
            block_size=MOE_CTE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            skip_weight=False,
            is_tensor_update_accumulating=True,
        )


def _routed_fp8(moe: "Qwen4ExpSparseMoe", x: torch.Tensor, affinities: torch.Tensor, rank: torch.Tensor,
                is_decode: bool) -> torch.Tensor:
    """``Qwen4ExpSparseMoe._routed_kernels`` for FP8 experts: this rank's routed-expert sum ``[T, H]``."""
    import vllm_neuron.functional as NF
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_neuron.utils.neuron_utils import can_run_kernel

    ex = moe.experts
    e, h, two_i = ex.gate_up_proj.shape
    i = two_i // 2
    gate_up = ex.gate_up_proj.view(e, h, 2, i)
    down = ex.down_proj
    kernel = can_run_kernel(x)
    if is_decode:
        weights, experts = torch.topk(affinities, moe.top_k, dim=-1)
        experts = experts.to(torch.int32)
        if not kernel:
            return _moe_decode_gather(x, fp8_row_dequant(gate_up, ex.gate_up_scale, x.dtype),
                                      fp8_row_dequant(down, ex.down_scale, x.dtype), weights, experts, rank * e)
        from .kernels.moe_tkg_fp8 import moe_tkg_all_expert_fp8

        # Always all-expert mode (rank_id selects this rank's block; TP=1 is rank 0 of all experts).
        return _nki(moe_tkg_all_expert_fp8)(
            hidden_input=x, expert_gate_up_weights=gate_up, expert_down_weights=down, expert_affinities=affinities,
            expert_index=experts, rank_id=rank.reshape(1, 1),
            expert_gate_up_weights_scale=ex.gate_up_scale.view(e, 2, i), expert_down_weights_scale=ex.down_scale.view(e, h))
    if moe.tp.size > 1:
        local = torch.arange(e, device=x.device, dtype=torch.int32) + rank * e
        affinities = NF.get_local_expert_affinities(affinities, local)
    masked, token_position_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
        expert_affinities=affinities,
        num_local_experts=e,
        num_experts_per_token=moe.top_k,
        block_size=MOE_CTE_BLOCK_SIZE,
        moe_group=get_tp_group(),
        tp_degree=1,
    )
    if kernel:
        from .kernels.moe_cte_dynamic import default_static_blocks, moe_cte_dynamic

        # The FP8 path exists only in the moe_cte_dyn copy (skip_weight is not supported there).
        return moe_cte_dynamic(
            x, masked, gate_up, down, token_position_to_id.to(dtype=torch.int32),
            block_to_expert.to(dtype=torch.int32), conditions.to(dtype=torch.int32),
            MOE_CTE_BLOCK_SIZE, default_static_blocks(e), skip_token=True, skip_weight=False,
            gate_up_proj_scale=ex.gate_up_scale, down_proj_scale=ex.down_scale)
    from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    return NF.moe_cte(
        implementation=MoECTEImplementation.shard_on_block,
        conditions=conditions,
        hidden_states=x,
        expert_affinities_masked=masked,
        gate_up_proj_weight=fp8_row_dequant(gate_up, ex.gate_up_scale, x.dtype),
        down_proj_weight=fp8_row_dequant(down, ex.down_scale, x.dtype),
        activation_function=ActFnType.SiLU,
        block_size=MOE_CTE_BLOCK_SIZE,
        token_position_to_id=token_position_to_id.to(dtype=torch.int32),
        block_to_expert=block_to_expert.to(dtype=torch.int32),
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        skip_token=True,
        skip_weight=False,
        is_tensor_update_accumulating=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Decoder layer
# ─────────────────────────────────────────────────────────────────────────────


class Qwen4ExpDecoderLayer(nn.Module):
    """``[PLE] -> attn/GDN -> MoE``, each wrapped in a gated residual.

    ``state`` is a dict that holds this layer's per-request state: ``paged`` (the layer's runner metadata for the paged
    KV cache) and ``paged_idx`` (its QSA indexer cache, long context) for full attention, ``conv`` / ``rec`` for GDN and
    ``ple_conv`` when the layer owns a PLE module. The updated dict is returned.
    """

    def __init__(self, config: Qwen4ExpConfig, layer_idx: int, ngram_vocab_size: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == FULL_ATTENTION:
            self.self_attn = Qwen4ExpAttention(config)
        else:
            self.linear_attn = Qwen4ExpGatedDeltaNet(config)
        self.mlp = Qwen4ExpSparseMoe(config)
        self.ple = (
            Qwen4ExpPLELayer(config, ngram_vocab_size)
            if layer_idx in config.ple_layer_indices
            else None
        )
        self.attn_hyper_connection = Qwen4ExpGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpGatedResidual(config)

    def init_state(self, batch: int, dtype: torch.dtype, device=None) -> dict:
        state = {}
        if self.layer_type != FULL_ATTENTION:
            state["conv"], state["rec"] = self.linear_attn.init_state(batch, dtype, device)
        if self.ple is not None:
            state["ple_conv"] = self.ple.init_state(batch, dtype, device)
        return state

    def forward(self, streams, positions, ngram_ids, state: dict, num_valid=None, is_decode=False):
        state = dict(state)
        if self.ple is not None:
            ple_out, state["ple_conv"] = self.ple(streams, ngram_ids, state["ple_conv"], num_valid)
            streams = streams + ple_out

        x, streams, w = self.attn_hyper_connection(streams)
        if self.layer_type == FULL_ATTENTION:
            x = self.self_attn.forward_paged(x, positions, state["paged"], num_valid, state.get("paged_idx"))
        else:
            x, state["conv"], state["rec"] = self.linear_attn(
                x, state["conv"], state["rec"], num_valid
            )
        streams = inject(streams, x, w)

        x, streams, w = self.mlp_hyper_connection(streams)
        streams = inject(streams, self.mlp(x, is_decode), w)
        return streams, state


# ─────────────────────────────────────────────────────────────────────────────
# Paged KV cache: writes and window reads
# ─────────────────────────────────────────────────────────────────────────────


def kv_rows(slot_mapping: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """Row ids into ``cache.view(-1, D)`` for every (token, kv head), token-major; ``cache`` is
    ``[num_blocks, KVH, block_size, D]``. PAD_SLOT_ID (-1) and out-of-range slots go to slot 0 of the null block 0
    (``cache[blk, :, off]`` sent -1 to the last row of the last block by wrap-around)."""
    nb, kvh, bs, _ = cache.shape
    s = slot_mapping.long()
    s = torch.where((s < 0) | (s >= nb * bs), torch.zeros_like(s), s)
    if kvh == 1:
        return s
    h = torch.arange(kvh, device=s.device)
    return (((s // bs).view(-1, 1) * kvh + h) * bs + (s % bs).view(-1, 1)).reshape(-1)


def kv_write(cache: torch.Tensor, rows: torch.Tensor, new: torch.Tensor) -> None:
    """In-place ``cache[blk, h, off] = new[token, h]`` as a windowed row scatter (``new`` ``[T, KVH, D]``).

    ``cache[blk, :, off] = new`` lowers to an element-wise scatter with 2-byte indirect DMAs in the reused layer
    modules of neuronx-cc. A row scatter into ``view(-1, D)`` keeps 512-byte rows. A write before the window gather of
    the same cache (the callers mask the positions written in this step) also removes three whole-cache copies per
    write that neuronx-cc adds when the write is independent of an earlier read."""
    d = cache.shape[-1]
    cache.view(-1, d)[rows] = new.reshape(-1, d).to(cache.dtype)


def _kv_window_blocks(cache: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``cache[table]`` as the [B, KVH, nblk * bs, D] window (``table`` [B, nblk] long, entries >= 0).

    kv_window_tkg gathers <= 128 whole blocks per indirect DMA into SBUF and stores the window to HBM, bit for bit.
    The index_select form lowers to one software-DGE DMA per (row, token). The index_select stays where the kernel
    cannot run (CPU, a row count that the LNC grid does not divide).
    """
    nb, kvh, bs, d = cache.shape
    b, nblk = table.shape
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    if _kernels_available(cache) and (b * nblk) % get_logical_nc_config() == 0:
        from .kernels.kv_window import kv_window_tkg

        w = _nki(kv_window_tkg)(cache=cache.view(nb, kvh * bs * d), table=table.reshape(-1, 1).to(torch.int32))
    else:
        w = cache.index_select(0, table.flatten())
    return w.view(b, nblk, kvh, bs, d).permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)


def _kv_window(cache: torch.Tensor, table: torch.Tensor, max_len: int | None) -> torch.Tensor:
    """The decode / verify KV window, read in blocks of at most _KV_WINDOW_MAX_BLOCK_BYTES.

    With prefix caching a KV block holds 512 tokens (256 KB), and kv_window_tkg stages one block per SBUF partition
    (NCC_INLA001). With one KV head per rank a block is contiguous, so the window reads it as sub-blocks.

    A window of B >= _KV_WINDOW_ALIGN_MIN_B rows is then cut to a multiple of _KV_WINDOW_ALIGN tokens when that still
    holds every position (< ``max_len``, the serving max_model_len). For example, 416-token blocks give a 2,080-token
    window at max_model_len 2,048, and the mask / where over 2,080 columns costs many backend instructions in each
    decode step. The cut columns hold no valid position. At B = 1 the cut makes the step slower, so the cut starts at
    _KV_WINDOW_ALIGN_MIN_B rows.
    """
    nb, kvh, bs, d = cache.shape
    block_bytes = kvh * bs * d * cache.element_size()
    sb = bs
    while kvh * sb * d * cache.element_size() > _KV_WINDOW_MAX_BLOCK_BYTES and sb % 2 == 0:
        sb //= 2
    if kvh != 1 or sb == bs or block_bytes <= _KV_WINDOW_MAX_BLOCK_BYTES:
        w = _kv_window_blocks(cache, table)
    else:
        sub = bs // sb
        b, nblk = table.shape
        sub_table = (table.long().unsqueeze(-1) * sub + torch.arange(sub, device=table.device).view(1, 1, sub))
        w = _kv_window_blocks(cache.view(nb * sub, 1, sb, d), sub_table.reshape(b, nblk * sub))
    max_len = int(max_len or 0)
    s = w.shape[2]
    if max_len > 0 and s % _KV_WINDOW_ALIGN and w.shape[0] >= _KV_WINDOW_ALIGN_MIN_B:
        trimmed = (s // _KV_WINDOW_ALIGN) * _KV_WINDOW_ALIGN
        if trimmed >= max_len:
            return w[:, :, :trimmed]
    return w


# ─────────────────────────────────────────────────────────────────────────────
# Dense attention forms (max_model_len <= dense_attention_exact_len)
# ─────────────────────────────────────────────────────────────────────────────
# The row attends to its past positions (gathered from the cache, zeroed past them: never-written HBM can hold NaN)
# plus this step's own K/V, and the cache is written first (see kv_write). The result does not depend on whether the
# gather sees this step's cache writes.


def _paged_decode_dense(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """One-token decode; the window is read by :func:`_kv_window`.

    The current token is put at its own column p (S stays a multiple of the block size), not concatenated after the
    window: with the concatenate, the consumers read the HBM window in small pieces. The softmax then sums the same
    columns in another order (not bit-identical to the concatenate form).
    """
    b = x.shape[0]
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d = attn.num_kv_heads, attn.head_dim
    slots = meta["slot_mapping"].long()
    k_tok = k.reshape(b, kvh, d).to(attn.k_cache.dtype)
    v_tok = v.reshape(b, kvh, d).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k_tok)
    kv_write(attn.v_cache, rows_kv, v_tok)
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    max_len = attn.config.max_model_len
    kc, vc = _kv_window(attn.k_cache, table, max_len), _kv_window(attn.v_cache, table, max_len)
    s_ctx = kc.shape[2]
    col = torch.arange(s_ctx, device=x.device).view(1, 1, s_ctx, 1)
    p = positions.view(b, 1, 1, 1)
    # the current token at its own column p (< s_ctx: its block is in the table), S stays nblk * bs
    past, here = col < p, col == p
    kc = torch.where(past, kc, torch.where(here, k_tok.view(b, kvh, 1, d), torch.zeros_like(kc)))
    vc = torch.where(past, vc, torch.where(here, v_tok.view(b, kvh, 1, d), torch.zeros_like(vc)))
    mask = (col <= p).view(b, 1, 1, s_ctx)
    if not attn.dense:
        cur = positions.view(b, 1).long()
        sel = _qsa_token_mask(attn, x, positions, idx_meta, cur, None)
        mask = mask & sel[:, :, :s_ctx][:, None]  # column p is sel[..., p] (the reference's extra column)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask,
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, 1, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _paged_prefill_verify_dense(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """Dense steps of 2 .. _VKW_MAX_T tokens per row (MTP verify, T = 1 + k, and the draft's first pass).

    The window is read by :func:`_kv_window`, and this step's T keys / values go into their own window columns
    (start + j), set with where (not read back from the cache). With the concatenate of T columns after the window,
    from B = 2 the compiler puts the batch on the partition axis of the V select and adds PE transposes before P.V.
    """
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d = attn.num_kv_heads, attn.head_dim
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    max_len = attn.config.max_model_len
    kc, vc = _kv_window(attn.k_cache, table, max_len), _kv_window(attn.v_cache, table, max_len)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long().view(b, 1, 1, 1)
    col = torch.arange(s_ctx, device=x.device).view(1, 1, s_ctx, 1)
    past = col < start
    # Past columns from the cache; this step's columns from the projection; every other column 0 (never NaN x 0 in P.V).
    kc = torch.where(past, kc, torch.zeros_like(kc))
    vc = torch.where(past, vc, torch.zeros_like(vc))
    for j in range(t):
        here = col == start + j
        kc = torch.where(here, k_new[:, :, j:j + 1], kc)
        vc = torch.where(here, v_new[:, :, j:j + 1], vc)
    i = torch.arange(t, device=x.device).view(1, t, 1)
    colm = torch.arange(s_ctx, device=x.device).view(1, 1, s_ctx)
    st = start.view(b, 1, 1)
    mask = colm <= st + i  # causal: query i sees the past and this step's columns 0..i
    if num_valid is not None:
        mask = mask & (colm < st + num_valid.view(b, 1, 1))  # padding keys never attended
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask[:, None],
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _paged_prefill_dense(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """Chunked prefill.

    The row attends to the positions before this chunk (gathered from the cache with one ``index_select``, zeroed
    from the chunk start on) plus this chunk's own K/V appended, causally and up to ``num_valid``. Each row's valid
    tokens are consecutive positions that start at ``positions[:, 0]``.
    """
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    # Written before the window read (see kv_write): the window keeps only positions < start.
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    # Unused block-table entries can be negative (-1); they are masked, so read block 0.
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()  # [B, 1]
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start  # [B, S]
    kc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), kc, torch.zeros_like(kc)), k_new], dim=2)
    vc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), vc, torch.zeros_like(vc)), v_new], dim=2)
    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)  # causal within the chunk
    if num_valid is not None:
        own = own & (i.view(1, 1, t) < num_valid.view(b, 1, 1))  # padding keys never attended
    if not attn.dense:  # QSA mask over positions -> past columns and this chunk's columns
        sel = _qsa_token_mask(attn, x, positions, idx_meta, start, num_valid)
        cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)  # [B, T] position of each new key
        own = own & sel.gather(-1, cols.view(b, 1, t).expand(b, t, t))
        past = past.view(b, 1, s_ctx) & sel[:, :, :s_ctx]
    mask = torch.cat([past.view(b, -1, s_ctx).expand(b, t, s_ctx), own.expand(b, t, t)], dim=-1)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask[:, None],
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _paged_prefill_dense_tiled(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """:func:`_paged_prefill_dense` with SDPA over query tiles of _DENSE_PREFILL_QTILE rows (the same K / V / mask).

    On the device, the SDPA of a row with more than 1,024 query rows in one prefill chunk gives wrong values. Steps of
    at most one tile and QSA take the untiled form.
    """
    tile = _DENSE_PREFILL_QTILE
    b, t, _ = x.shape
    if t <= tile or not attn.dense:
        return _paged_prefill_dense(attn, x, positions, meta, num_valid, idx_meta)
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start
    kc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), kc, torch.zeros_like(kc)), k_new], dim=2)
    vc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), vc, torch.zeros_like(vc)), v_new], dim=2)
    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)
    if num_valid is not None:
        own = own & (i.view(1, 1, t) < num_valid.view(b, 1, 1))
    mask = torch.cat([past.view(b, -1, s_ctx).expand(b, t, s_ctx), own.expand(b, t, t)], dim=-1)
    qt, kq, vq = q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype)
    outs = [F.scaled_dot_product_attention(qt[:, :, a:a + tile], kq, vq, attn_mask=mask[:, None, a:a + tile],
                                           scale=attn.head_dim**-0.5, enable_gqa=True) for a in range(0, t, tile)]
    out = torch.cat(outs, dim=2)
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _qsa_token_mask(attn: Qwen4ExpAttention, x, positions, idx_meta, start, num_valid):
    """QSA token mask ``[B, T, S]`` (over key positions) from the paged raw indexer keys.

    This step's raw indexer keys are written to the cache FIRST, as kv_write does for K/V. The window of raw keys
    then keeps the cache's keys before ``start`` (each row's first position in this step), this step's keys at their
    positions (gathered from the projection, not index_put), and zeros elsewhere (never-written HBM can hold NaN), so
    the result does not depend on the order of write and read.
    """
    b, t, _ = x.shape
    iq, ik = attn.indexer.project(x, positions)
    cache = attn.idx_cache  # [blocks, 1, block, D]
    bs, dc = cache.shape[2], ik.shape[-1]
    slots = idx_meta["slot_mapping"].long()
    kv_write(cache, kv_rows(slots, cache), ik.reshape(b * t, 1, -1))
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    win = cache.index_select(0, table.flatten()).view(b, table.shape[1] * bs, -1)[..., :dc]
    s_ctx = win.shape[1]
    rel = torch.arange(s_ctx, device=x.device).view(1, s_ctx) - start  # [B, S]
    n_new = num_valid.view(b, 1) if num_valid is not None else t
    new = ik.to(win.dtype).gather(1, rel.clamp(0, t - 1).unsqueeze(-1).expand(b, s_ctx, dc))
    win = torch.where((rel < 0).unsqueeze(-1), win,
                      torch.where(((rel >= 0) & (rel < n_new)).unsqueeze(-1), new, torch.zeros_like(win)))
    return attn.indexer.select(iq, win.to(ik.dtype), positions)


# ─────────────────────────────────────────────────────────────────────────────
# QSA forms (long context: max_model_len > dense_attention_exact_len = 2,051)
# ─────────────────────────────────────────────────────────────────────────────
# The QSA forms without the [B, T, S] token-mask construction. A query at p sees c = (p + 1) // ratio complete blocks;
# every top-k block that it keeps is complete (j < c, so all its tokens are <= p) and the tail is the open block j == c
# up to p, so the reference mask is exactly
#     sel[t, s] = blk[t, s // ratio] & (s <= p_t),   blk = (j == c).scatter(top, True) & (j <= c)   ([B, T, nb] ops)
# and the past columns (s < start <= p_t) need one broadcast & of blk with s < start over [B, T, nb, ratio]. This step's
# indexer keys enter the raw-key window by a row index_select (one where) instead of the [S, D] element gather. Scores
# and top-k are the lines of Qwen4ExpQSAIndexerWeights.select, so the selection and the SDPA inputs are bit-identical.
# Steps of T <= _QSA_SPARSE_MAX_T (one-token decode / MTP draft, MTP verify) attend only to the top-k blocks and the
# open block gathered from the cache plus this step's own keys: the same key set and the same softmax over it, no
# S-wide K / V window; not bit-identical (another summation order).
_QSA_SPARSE_MAX_T = 4


def _qsa_cheap_window(attn: Qwen4ExpAttention, x, positions, idx_meta, start, num_valid):
    """The raw indexer-key window of :func:`_qsa_token_mask` (same values; the cache written first); returns
    ``(iq, window)``."""
    b, t, _ = x.shape
    iq, ik = attn.indexer.project(x, positions)
    cache = attn.idx_cache  # [blocks, 1, block, D]
    bs, dc = cache.shape[2], ik.shape[-1]
    slots = idx_meta["slot_mapping"].long()
    kv_write(cache, kv_rows(slots, cache), ik.reshape(b * t, 1, -1))
    table = idx_meta["block_table_tensor"][:b].long().clamp(min=0)
    win = cache.index_select(0, table.flatten()).view(b, table.shape[1] * bs, -1)[..., :dc]
    s_ctx = win.shape[1]
    rel = torch.arange(s_ctx, device=x.device).view(1, s_ctx) - start  # [B, S]
    n_new = num_valid.view(b, 1) if num_valid is not None else t
    src = torch.cat([ik.to(win.dtype).reshape(b * t, dc), win.new_zeros(1, dc)], dim=0)  # row b * t = 0
    row = rel.clamp(0, t - 1) + t * torch.arange(b, device=x.device).view(b, 1)
    row = torch.where((rel >= 0) & (rel < n_new), row, torch.full_like(row, b * t))
    new = src.index_select(0, row.flatten()).view(b, s_ctx, dc)
    win = torch.where((rel < 0).unsqueeze(-1), win, new)
    return iq, win.to(ik.dtype)


def _qsa_cheap_scores(ix: Qwen4ExpQSAIndexerWeights, q, raw_k, positions):
    """The block scores of :meth:`Qwen4ExpQSAIndexerWeights.select` (its lines): ``(scores [B, T, nb],
    complete [B, T], nb)``."""
    b, t = positions.shape
    s = raw_k.shape[1]
    r = ix.ratio
    nb = s // r
    pooled = raw_k[:, : nb * r].reshape(b, nb, r, ix.head_dim).float().mean(dim=2).to(raw_k.dtype)
    pooled = ix.k_layernorm(pooled)
    start = (torch.arange(nb, device=raw_k.device) * r).view(1, nb).expand(b, nb)
    cos, sin = rope_cos_sin(ix.config, start, raw_k.dtype)
    pooled = apply_partial_rope_no_concat(pooled.unsqueeze(2), cos, sin).squeeze(2)  # [B, nb, D]
    scores = torch.einsum("bthd,bjd->btjh", q.float(), pooled.float()).relu().sum(-1)
    scores = scores / ix.head_dim**0.5  # [B, T, nb]
    complete = (positions.long() + 1) // r
    valid = torch.arange(nb, device=raw_k.device).view(1, 1, nb) < complete.unsqueeze(-1)
    return torch.where(valid, scores, float("-inf")), complete, nb


def _qsa_cheap_blocks(scores, complete, k):
    """``[B, T, nb]``: selected complete blocks or the open block (``j == complete``)."""
    nb = scores.shape[-1]
    j = torch.arange(nb, device=scores.device).view(1, 1, nb)
    c = complete.unsqueeze(-1)
    top = _block_topk(scores, k)
    return (j == c).scatter(-1, top, True) & (j <= c)


def _qsa_sparse_fits(attn: Qwen4ExpAttention, meta: dict, t: int) -> bool:
    ix, bs = attn.indexer, attn.k_cache.shape[2]
    s = meta["block_table_tensor"].shape[1] * bs
    return 0 < t <= _QSA_SPARSE_MAX_T and bs % ix.ratio == 0 and (min(ix.block_topk, s // ix.ratio) + 1) * ix.ratio < s


def _qsa_sparse(attn: Qwen4ExpAttention, x, positions, meta, num_valid, idx_meta, decode: bool):
    """QSA over the gathered top-k blocks + the open block (cache, positions < this step's first) + this step's keys."""
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    ix = attn.indexer
    r = ix.ratio
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    # Written before the gather (see kv_write): the gathered keys keep only positions < start.
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    pos = positions.long()
    start = pos[:, :1]  # [B, 1] (decode: the current position, strict past as in the dense decode)
    nv = None if decode else num_valid
    iq, win = _qsa_cheap_window(attn, x, positions, idx_meta, start, nv)
    scores, complete, nb = _qsa_cheap_scores(ix, iq, win, positions)
    kk = min(ix.block_topk, nb)
    top = torch.topk(scores, kk, dim=-1).indices  # [B, T, kk]
    c = complete.unsqueeze(-1)  # [B, T, 1]
    blocks = torch.cat([top, c.clamp(max=nb - 1)], dim=-1)  # [B, T, kk + 1]: the top-k, then the open block
    tokp = blocks.unsqueeze(-1) * r + torch.arange(r, device=x.device)  # [B, T, kk + 1, r] key positions
    keep = torch.cat([(top < c).unsqueeze(-1).expand(b, t, kk, r),
                      (tokp[:, :, kk:] >= (c * r).unsqueeze(-1)) & (tokp[:, :, kk:] <= pos.view(b, t, 1, 1))], dim=2)
    keep = keep & (tokp < start.view(b, 1, 1, 1))
    # 4-token rows of the cache viewed as [-1, ratio * D] (kv heads inside a block are ratio-aligned runs of tokens).
    per = bs // r
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    s_ctx = table.shape[1] * bs
    pblk = table.gather(1, (blocks // per).view(b, -1)).view(b, t, 1, kk + 1)
    h = torch.arange(kvh, device=x.device).view(1, 1, kvh, 1)
    rows = ((pblk * kvh + h) * per + (blocks % per).view(b, t, 1, kk + 1)).flatten()
    n = (kk + 1) * r
    keep4 = keep.view(b * t, 1, n, 1)

    def gather(cache):  # positions not kept (never written, this step's, padding blocks) can hold NaN: zeroed
        g = cache.view(-1, r * d).index_select(0, rows).view(b * t, kvh, n, d)
        return torch.where(keep4, g, 0.0)

    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)  # causal within the step
    if nv is not None:
        own = own & (i.view(1, 1, t) < nv.view(b, 1, 1))
    cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)  # [B, T] position of each new key
    cb = (cols // r).view(b, 1, 1, t)
    in_top = ((top.unsqueeze(-1) == cb) & (top < c).unsqueeze(-1)).any(dim=2)  # [B, T, T]
    own = own & (in_top | ((cb.view(b, 1, t) == c) & (cols.view(b, 1, t) <= pos.view(b, t, 1))))

    def own_rows(new):  # [B, KVH, T, D] -> [B * T, KVH, T, D] (every query sees the whole step; 3-D expand)
        return new.reshape(b, 1, kvh * t * d).expand(b, t, kvh * t * d).reshape(b * t, kvh, t, d)

    kc = torch.cat([gather(attn.k_cache), own_rows(k_new)], dim=2)
    vc = torch.cat([gather(attn.v_cache), own_rows(v_new)], dim=2)
    mask = torch.cat([keep.view(b * t, 1, 1, n), own.expand(b, t, t).reshape(b * t, 1, 1, t)], dim=-1)
    out = F.scaled_dot_product_attention(
        q.reshape(b * t, 1, attn.num_heads, d).transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask,
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )  # [B * T, Hq, 1, D]
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _paged_decode_qsa(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """QSA one-token decode with the block-level mask (bit-identical to the token mask)."""
    b = x.shape[0]
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_tok = k.reshape(b, kvh, d).to(attn.k_cache.dtype)
    v_tok = v.reshape(b, kvh, d).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k_tok)
    kv_write(attn.v_cache, rows_kv, v_tok)
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    past = torch.arange(s_ctx, device=x.device).view(1, 1, s_ctx, 1) < positions.view(b, 1, 1, 1)
    kc = torch.cat([torch.where(past, kc, 0.0), k_tok.view(b, kvh, 1, d)], dim=2)
    vc = torch.cat([torch.where(past, vc, 0.0), v_tok.view(b, kvh, 1, d)], dim=2)
    ix = attn.indexer
    r = ix.ratio
    cur = positions.view(b, 1).long()
    iq, win = _qsa_cheap_window(attn, x, positions, idx_meta, cur, None)
    scores, complete, nb = _qsa_cheap_scores(ix, iq, win, positions)
    blk = _qsa_cheap_blocks(scores, complete, min(ix.block_topk, nb))  # [B, 1, nb]
    # past columns: blk & (s < p) (s < p implies s <= p); the current token: blk at its block (p <= p)
    mask = torch.cat([(blk.view(b, nb, 1) & past.view(b, nb, r)).view(b, 1, 1, s_ctx),
                      blk.gather(-1, (cur // r).view(b, 1, 1)).view(b, 1, 1, 1)], -1)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask,
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, 1, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


def _paged_prefill_qsa(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """QSA prefill with the block-level mask (bit-identical for every query at a position >= the row's first
    position in this step, i.e. every valid one)."""
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()  # [B, 1]
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start  # [B, S]
    kc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), kc, 0.0), k_new], dim=2)
    vc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), vc, 0.0), v_new], dim=2)
    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)  # causal within the chunk
    if num_valid is not None:
        own = own & (i.view(1, 1, t) < num_valid.view(b, 1, 1))  # padding keys never attended
    ix = attn.indexer
    r = ix.ratio
    iq, win = _qsa_cheap_window(attn, x, positions, idx_meta, start, num_valid)
    scores, complete, nb = _qsa_cheap_scores(ix, iq, win, positions)
    blk = _qsa_cheap_blocks(scores, complete, min(ix.block_topk, nb))  # [B, T, nb]
    cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)  # [B, T] position of each new key
    own = own & blk.gather(-1, (cols // r).view(b, 1, t).expand(b, t, t)) & (cols.view(b, 1, t) <= positions.long().view(b, t, 1))
    past = (blk.view(b, t, nb, 1) & past.view(b, 1, nb, r)).view(b, t, s_ctx)
    mask = torch.cat([past, own.expand(b, t, t)], dim=-1)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype), attn_mask=mask[:, None],
        scale=attn.head_dim**-0.5, enable_gqa=True,
    )
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


# QSA sparse prefill (and verify, when _qsa_sparse does not take it) without a [T, S]-sized tensor. At a long
# max_model_len (for example 81,920) the [T, S] token mask, the [Hq, T, S + T] SDPA scores and the [T, S / ratio, Hi]
# indexer scores do not fit the device. This form runs the chunk in query tiles of _QSA_SPF_TILE rows (128, also the
# top-k row limit at widths above 16,384). Per tile:
#   indexer   block scores [B, Tt, nb] against the pooled block keys (pooled once per chunk; select's lines), top-k
#             over the tile's rows, blk = selected complete blocks or the open block ([B, Tt, nb] bool);
#   past      keys before the chunk start: the top-k blocks + the open block of each query, gathered as 4-token rows of
#             the paged cache (as _qsa_sparse); n = (k + 1) * ratio keys per query, no S-wide window;
#   own       this chunk's keys 0 .. the tile's last query (causal), dense, masked by blk at their block (or the open
#             block up to p);
#   softmax   one exact normalization over every key set (common max, summed exponentials, fp32 statistics).
# The attended key set is the reference's; the outputs are not bit-identical (summation order).
_QSA_SPF_TILE = 128


def _qsa_spf_fits(attn: Qwen4ExpAttention, meta: dict, t: int) -> bool:
    ix, bs = attn.indexer, attn.k_cache.shape[2]
    s = meta["block_table_tensor"].shape[1] * bs
    if t <= _QSA_SPARSE_MAX_T:  # _qsa_sparse
        return False
    return bs % ix.ratio == 0 and (min(ix.block_topk, s // ix.ratio) + 1) * ix.ratio < s


def _qsa_spf_pooled(ix: Qwen4ExpQSAIndexerWeights, raw_k: torch.Tensor) -> torch.Tensor:
    """The pooled block keys of :meth:`Qwen4ExpQSAIndexerWeights.select` (its lines), as fp32 ``[B, nb, D]``."""
    b, s = raw_k.shape[:2]
    r = ix.ratio
    nb = s // r
    pooled = raw_k[:, : nb * r].reshape(b, nb, r, ix.head_dim).float().mean(dim=2).to(raw_k.dtype)
    pooled = ix.k_layernorm(pooled)
    start = (torch.arange(nb, device=raw_k.device) * r).view(1, nb).expand(b, nb)
    cos, sin = rope_cos_sin(ix.config, start, raw_k.dtype)
    pooled = apply_partial_rope_no_concat(pooled.unsqueeze(2), cos, sin).squeeze(2)  # [B, nb, D]
    return pooled.float()


def _qsa_spf_scores(ix: Qwen4ExpQSAIndexerWeights, q: torch.Tensor, pooled: torch.Tensor, positions: torch.Tensor):
    """Block scores of one query tile (select's lines): ``(scores [B, Tt, nb], -inf at blocks not complete;
    complete [B, Tt])``."""
    nb = pooled.shape[1]
    scores = torch.einsum("bthd,bjd->btjh", q.float(), pooled).relu().sum(-1)
    scores = scores / ix.head_dim**0.5  # [B, Tt, nb]
    complete = (positions.long() + 1) // ix.ratio
    valid = torch.arange(nb, device=q.device).view(1, 1, nb) < complete.unsqueeze(-1)
    return torch.where(valid, scores, float("-inf")), complete


def _qsa_spf_attend(q, rows, shared, scale):
    """Softmax attention of one query tile over several key sets under one normalization (exact; fp32 statistics).

    q ``[B, Tt, Hq, D]``. ``rows``: per-query sets ``(k, v, keep)``, k / v ``[B * Tt, KVH, n, D]``, keep
    ``[B * Tt, 1, 1, n]``. ``shared``: sets that every query of the tile sees ``(k, v, mask)``, k / v
    ``[B, KVH, w, D]``, mask ``[B, Tt, w]``. torch.where replaces masked scores by -inf (k there can hold NaN; v must
    be finite or zero). Both products run in q's dtype (as the reference's SDPA over ``kc / vc .to(q.dtype)``), the
    softmax statistics in fp32. Query head h reads KV head h // (Hq / KVH) (SDPA enable_gqa). A query with no attended
    key gets 0. Returns ``[B, Tt, Hq, D]`` in q's dtype."""
    b, tt, hq, d = q.shape
    kvh = (rows or shared)[0][0].shape[1]
    g = hq // kvh
    sd = torch.promote_types(q.dtype, torch.float32)  # statistics dtype (fp32; fp64 for an fp64 q)
    neg = float("-inf")
    qr = q.reshape(b * tt, kvh, g, d)
    qs = q.permute(0, 2, 1, 3).reshape(b * kvh, g * tt, d)
    sr, ss, m = [], [], None
    for k_, v_, keep in rows:
        s_ = torch.matmul(qr, k_.to(q.dtype).transpose(-1, -2)).to(sd) * scale  # [B*Tt, KVH, G, n]
        s_ = torch.where(keep, s_, neg)
        sr.append((s_, v_))
        mx = s_.amax(dim=-1).view(b, tt, hq).permute(0, 2, 1)  # [B, Hq, Tt]
        m = mx if m is None else torch.maximum(m, mx)
    for k_, v_, mask in shared:
        w = k_.shape[2]
        s_ = torch.matmul(qs, k_.to(q.dtype).reshape(b * kvh, w, d).transpose(-1, -2)).to(sd) * scale  # [B*KVH, G*Tt, w]
        s_ = s_.view(b * kvh, g, tt, w)
        mm = mask.view(b, 1, tt, w).expand(b, kvh, tt, w).reshape(b * kvh, 1, tt, w)
        s_ = torch.where(mm, s_, neg)
        ss.append((s_, v_))
        mx = s_.amax(dim=-1).view(b, hq, tt)
        m = mx if m is None else torch.maximum(m, mx)
    m = torch.where(torch.isfinite(m), m, 0.0)  # [B, Hq, Tt]
    mr, ms = m.permute(0, 2, 1).reshape(b * tt, kvh, g, 1), m.reshape(b * kvh, g, tt, 1)
    z, o = None, None
    for s_, v_ in sr:
        e = torch.exp(s_ - mr)
        zi = e.sum(dim=-1).view(b, tt, hq)
        oi = torch.matmul(e.to(q.dtype), v_.to(q.dtype)).to(sd).view(b, tt, hq, d)
        z, o = (zi, oi) if z is None else (z + zi, o + oi)
    for s_, v_ in ss:
        w = s_.shape[-1]
        e = torch.exp(s_ - ms)
        zi = e.sum(dim=-1).view(b, hq, tt).permute(0, 2, 1)
        oi = torch.matmul(e.view(b * kvh, g * tt, w).to(q.dtype), v_.to(q.dtype).reshape(b * kvh, w, d)).to(sd)
        oi = oi.view(b, hq, tt, d).permute(0, 2, 1, 3)
        z, o = (zi, oi) if z is None else (z + zi, o + oi)
    z = torch.where(z > 0, z, 1.0).unsqueeze(-1)  # [B, Tt, Hq, 1]
    return (o / z).to(q.dtype)


def _qsa_sparse_prefill(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """QSA prefill chunk over query tiles: the selected past keys (top-k blocks + open block, positions < the chunk
    start) and this chunk's own keys (causal, selected), one softmax. The same key set per valid query as the
    reference."""
    b, t, _ = x.shape
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    ix = attn.indexer
    r = ix.ratio
    slots = meta["slot_mapping"].long()
    # Written before the gather (see kv_write): the gathered keys keep only positions < start.
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    pos = positions.long()
    start = pos[:, :1]  # [B, 1]
    iq, win = _qsa_cheap_window(attn, x, positions, idx_meta, start, num_valid)
    pooled = _qsa_spf_pooled(ix, win)  # [B, nb, Di] fp32, shared by every tile
    nb = pooled.shape[1]
    kk = min(ix.block_topk, nb)
    n = (kk + 1) * r
    per = bs // r
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    s_ctx = table.shape[1] * bs
    i = torch.arange(t, device=x.device)
    cols = (start + i.view(1, t)).clamp(max=s_ctx - 1)  # [B, T] position of each new key
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    colv = None
    if num_valid is not None:  # padding keys never attended; zeroed (padding hidden states can be NaN on device)
        colv = i.view(1, t) < num_valid.view(b, 1)  # [B, T]
        k_new = torch.where(colv.view(b, 1, t, 1), k_new, 0.0)
        v_new = torch.where(colv.view(b, 1, t, 1), v_new, 0.0)
    h = torch.arange(kvh, device=x.device).view(1, 1, kvh, 1)
    kflat, vflat = attn.k_cache.view(-1, r * d), attn.v_cache.view(-1, r * d)
    jn = torch.arange(nb, device=x.device).view(1, 1, nb)
    tile = _QSA_SPF_TILE
    outs = []
    for t0 in range(0, t, tile):
        t1 = min(t, t0 + tile)
        tt = t1 - t0
        pt = pos[:, t0:t1]  # [B, Tt]
        scores, complete = _qsa_spf_scores(ix, iq[:, t0:t1], pooled, pt)
        top = _block_topk(scores, kk)  # [B, Tt, kk]
        c = complete.unsqueeze(-1)  # [B, Tt, 1]
        blk = (jn == c).scatter(-1, top, True) & (jn <= c)  # [B, Tt, nb]: selected complete blocks or the open block
        # the top-k blocks, then the open block; kept if complete-and-selected / open up to p, and before the chunk
        blocks = torch.cat([top, c.clamp(max=nb - 1)], dim=-1)  # [B, Tt, kk + 1]
        tokp = blocks.unsqueeze(-1) * r + torch.arange(r, device=x.device)  # [B, Tt, kk + 1, r]
        keep = torch.cat([(top < c).unsqueeze(-1).expand(b, tt, kk, r),
                          (tokp[:, :, kk:] >= (c * r).unsqueeze(-1)) & (tokp[:, :, kk:] <= pt.view(b, tt, 1, 1))], dim=2)
        keep = keep & (tokp < start.view(b, 1, 1, 1))
        pblk = table.gather(1, (blocks // per).view(b, -1)).view(b, tt, 1, kk + 1)
        rows = ((pblk * kvh + h) * per + (blocks % per).view(b, tt, 1, kk + 1)).flatten()
        # Rows that are not kept (never written, this chunk's positions, padding blocks) can hold NaN: V is zeroed
        # (0 * NaN in the weighted sum) and so is K (a NaN key can reach the score before the select).
        kg = torch.where(keep.view(b * tt, 1, n, 1), kflat.index_select(0, rows).view(b * tt, kvh, n, d), 0.0)
        vg = torch.where(keep.view(b * tt, 1, n, 1), vflat.index_select(0, rows).view(b * tt, kvh, n, d), 0.0)
        rows_sets, shared = [(kg, vg, keep.view(b * tt, 1, 1, n))], []
        # own: this chunk's keys up to the tile's last query (causal), selected at their block or open block up to p
        cw = cols[:, :t1]
        own = i[:t1].view(1, 1, t1) <= i[t0:t1].view(1, tt, 1)
        own = own & blk.gather(-1, (cw // r).view(b, 1, t1).expand(b, tt, t1)) & (cw.view(b, 1, t1) <= pt.view(b, tt, 1))
        if colv is not None:
            own = own & colv[:, :t1].view(b, 1, t1)
        shared.append((k_new[:, :, :t1], v_new[:, :, :t1], own))
        outs.append(_qsa_spf_attend(q[:, t0:t1], rows_sets, shared, attn.head_dim**-0.5))
    out = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]  # [B, T, Hq, D]
    if colv is not None:
        out = torch.where(colv.view(b, t, 1, 1), out, 0.0)
    out = out.reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


# Long context, opt-in at import (QWEN4_EXP_QSA_DENSE_SHORT=1): a QSA prefill step (T > _QSA_SPARSE_MAX_T) runs as the
# dense prefill when its window has at most indexer.block_topk complete blocks. Then top-k takes every block of the
# window, so the QSA key set of every valid query is the dense set (bit-identical outputs for valid queries), without
# the indexer scores, top-k, scatter and [T, T] gather. This step's raw indexer keys are still written to the key-only
# cache. The choice depends only on static shapes (table widths), so a graph is all dense or all QSA.
_QSA_DENSE_SHORT = __import__("os").environ.get("QWEN4_EXP_QSA_DENSE_SHORT", "0") == "1"


def _qsa_dense_short_fits(attn: Qwen4ExpAttention, meta: dict, idx_meta: dict | None, t: int) -> bool:
    import os

    if os.environ.get("QWEN4_EXP_QSA_DENSE_SHORT", "0") != "1" or attn.dense or idx_meta is None or t <= _QSA_SPARSE_MAX_T:
        return False
    ix = attn.indexer
    s_kv = meta["block_table_tensor"].shape[1] * attn.k_cache.shape[2]
    s_idx = idx_meta["block_table_tensor"].shape[1] * attn.idx_cache.shape[2]
    if s_kv != s_idx or s_kv % ix.ratio:
        return False
    if s_kv // ix.ratio <= ix.block_topk:
        return True
    # The ctx-2,048 table of the prefill context buckets (prefill_ctx.py) can be wider than the bucket (5 blocks x 416
    # = 2,080 tokens). The trim picks that table only for a step whose positions are all below the bucket. With
    # bucket = block_topk * ratio, top-k then takes every block, so the dense form is exact.
    bucket, bs = ix.block_topk * ix.ratio, attn.k_cache.shape[2]
    return os.environ.get("QWEN4_EXP_PREFILL_CTX_V2", "0") == "1" and s_kv <= -(-bucket // bs) * bs


def _paged_prefill_dense_short(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    b, t, _ = x.shape
    # The raw indexer keys of this chunk, as _qsa_cheap_window writes them.
    _, ik = attn.indexer.project(x, positions)
    icache = attn.idx_cache
    kv_write(icache, kv_rows(idx_meta["slot_mapping"].long(), icache), ik.reshape(b * t, 1, -1))
    # The dense prefill (_paged_prefill_dense_tiled without its attn.dense test).
    tile = _DENSE_PREFILL_QTILE
    q, k, v, gate = attn._qkv(x, positions)
    kvh, d, bs = attn.num_kv_heads, attn.head_dim, attn.k_cache.shape[2]
    slots = meta["slot_mapping"].long()
    k_new = k.transpose(1, 2).to(attn.k_cache.dtype)  # [B, KVH, T, D]
    v_new = v.transpose(1, 2).to(attn.v_cache.dtype)
    rows_kv = kv_rows(slots, attn.k_cache)
    kv_write(attn.k_cache, rows_kv, k.reshape(b * t, kvh, d))
    kv_write(attn.v_cache, rows_kv, v.reshape(b * t, kvh, d))
    table = meta["block_table_tensor"][:b].long().clamp(min=0)
    nblk = table.shape[1]

    def window(cache):
        w = cache.index_select(0, table.flatten()).view(b, nblk, kvh, bs, d)
        return w.permute(0, 2, 1, 3, 4).reshape(b, kvh, nblk * bs, d)

    kc, vc = window(attn.k_cache), window(attn.v_cache)
    s_ctx = kc.shape[2]
    start = positions[:, :1].long()
    past = torch.arange(s_ctx, device=x.device).view(1, s_ctx) < start
    kc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), kc, 0.0), k_new], dim=2)
    vc = torch.cat([torch.where(past.view(b, 1, s_ctx, 1), vc, 0.0), v_new], dim=2)
    i = torch.arange(t, device=x.device)
    own = i.view(1, 1, t) <= i.view(1, t, 1)
    if num_valid is not None:
        own = own & (i.view(1, 1, t) < num_valid.view(b, 1, 1))
    mask = torch.cat([past.view(b, -1, s_ctx).expand(b, t, s_ctx), own.expand(b, t, t)], dim=-1)
    qt, kq, vq = q.transpose(1, 2), kc.to(q.dtype), vc.to(q.dtype)
    if t <= tile:
        out = F.scaled_dot_product_attention(qt, kq, vq, attn_mask=mask[:, None], scale=attn.head_dim**-0.5, enable_gqa=True)
    else:
        out = torch.cat([F.scaled_dot_product_attention(qt[:, :, a:a + tile], kq, vq, attn_mask=mask[:, None, a:a + tile],
                                                        scale=attn.head_dim**-0.5, enable_gqa=True)
                         for a in range(0, t, tile)], dim=2)
    out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
    return all_reduce(attn.o_proj(out), attn.tp)


# ── The forms that forward_paged runs ──────────────────────────────────────────────────────────────────────────────
def _paged_decode(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """One-token decode: the dense form, or QSA (sparse gather or block mask)."""
    if attn.dense or idx_meta is None:
        return _paged_decode_dense(attn, x, positions, meta, num_valid, idx_meta)
    if _qsa_sparse_fits(attn, meta, 1):
        return _qsa_sparse(attn, x, positions, meta, None, idx_meta, True)
    return _paged_decode_qsa(attn, x, positions, meta, num_valid, idx_meta)


def _paged_prefill(attn: Qwen4ExpAttention, x, positions, meta, num_valid=None, idx_meta=None):
    """A step of T > 1 tokens per row (prefill chunk, MTP verify, MTP draft first pass)."""
    b, t, _ = x.shape
    if _QSA_DENSE_SHORT and _qsa_dense_short_fits(attn, meta, idx_meta, t):
        return _paged_prefill_dense_short(attn, x, positions, meta, num_valid, idx_meta)
    if attn.dense and t <= _VKW_MAX_T:
        return _paged_prefill_verify_dense(attn, x, positions, meta, num_valid, idx_meta)
    if attn.dense or idx_meta is None:
        return _paged_prefill_dense_tiled(attn, x, positions, meta, num_valid, idx_meta)
    if _qsa_spf_fits(attn, meta, t):
        return _qsa_sparse_prefill(attn, x, positions, meta, num_valid, idx_meta)
    if _qsa_sparse_fits(attn, meta, t):
        return _qsa_sparse(attn, x, positions, meta, num_valid, idx_meta, False)
    return _paged_prefill_qsa(attn, x, positions, meta, num_valid, idx_meta)


# ─────────────────────────────────────────────────────────────────────────────
# Speculative decoding: the target's verify step
# ─────────────────────────────────────────────────────────────────────────────


def verify_decoder_layer(layer: Qwen4ExpDecoderLayer, streams, positions, ngram_ids, state: dict):
    """:meth:`Qwen4ExpDecoderLayer.forward` for ``[B, 1 + k]`` verify tokens per row.

    Outputs are those of every token (each row's tokens are consecutive). The recurrent states are not committed
    here: the GDN recurrence keeps the state after each token, and the short convs (GDN, PLE) the window that ends
    at each token. Returns ``(streams, state, candidates)`` where ``candidates[key]`` is ``[B, 1 + k, ...]``. The
    full-attention K/V are written for every token; later steps overwrite the rejected positions before they read them
    (the mask is ``< position``).
    """
    state = dict(state)
    cand = {}
    if layer.ple is not None:
        ple_out, cand["ple_conv"] = _ple_verify(layer.ple, streams, ngram_ids, state["ple_conv"])
        streams = streams + ple_out
    x, streams, w = layer.attn_hyper_connection(streams)
    if layer.layer_type == FULL_ATTENTION:
        x = layer.self_attn.forward_paged(x, positions, state["paged"], None, state.get("paged_idx"))
    else:  # the 1 + k tokens in one gdn_tkg_multi call (in batch chunks above _GDN_VERIFY_MULTI_MAX_ROWS rows)
        x = _gdn_verify_multi(layer.linear_attn, x, state, cand)
    streams = inject(streams, x, w)
    x, streams, w = layer.mlp_hyper_connection(streams)
    streams = inject(streams, layer.mlp(x, True), w)
    return streams, state, cand


def _ple_gated(ple: Qwen4ExpPLELayer, streams, ngram_ids):
    emb = ple.ple_embedding(ngram_ids).to(streams.dtype)
    key = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc, ple.hidden))
    value = ple.value_proj(emb)
    query = ple.norm_query(streams).unflatten(-1, (ple.hc, ple.hidden))
    gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    return (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)


def _ple_verify(ple: Qwen4ExpPLELayer, streams, ngram_ids, conv_state):
    """:meth:`Qwen4ExpPLELayer.forward` that returns the conv window that ends at every token (``[B, T, C,
    state_len]``) instead of the last one.

    Kernel path: ple_conv_verify does the conv (+ silu) and the windows in one kernel (channel c = p * J + j on
    partition p, so each program does a few DMAs of contiguous rows). In torch, neuronx-cc reads the conv taps in
    [128, 3] tiles (6-byte DMA elements). The kernel has the sum order of the slice form of _ple_conv1d. When it
    cannot run, ple_conv_prefill + ple_windows_verify run for up to _PLE_VERIFY_KERNEL_MAX_B rows.
    """
    kernels = _kernels_available(streams) and ple.conv1d.in_channels % 128 == 0
    if (kernels and conv_state.dtype == streams.dtype
            and conv_state.shape[-1] == (ple.conv1d.kernel_size[0] - 1) * ple.dilation):
        from .kernels.ple_conv_verify import ple_conv_verify

        gated = _ple_gated(ple, streams, ngram_ids)
        conv, windows = _nki(ple_conv_verify)(mixed=ple.norm_conv(gated).contiguous(), conv_state=conv_state.contiguous(),
                                              weight=ple.conv1d.weight.squeeze(1).contiguous(), dilation=ple.dilation)
        return gated + conv, windows  # conv [B, T, C], windows [B, T, C, S]
    if kernels and streams.shape[0] <= _PLE_VERIFY_KERNEL_MAX_B:
        from .kernels.ple_conv_prefill import ple_conv_prefill
        from .kernels.ple_windows_verify import ple_windows_verify

        gated = _ple_gated(ple, streams, ngram_ids)
        x = torch.cat([conv_state, ple.norm_conv(gated).transpose(1, 2)], dim=-1).contiguous()  # [B, C, L + T]
        conv = _nki(ple_conv_prefill)(x=x, weight=ple.conv1d.weight.squeeze(1).contiguous(),
                                      dilation=ple.dilation).transpose(1, 2)  # [B, T, C]
        windows = _nki(ple_windows_verify)(x=x, state_len=ple.state_len)  # [B, T, C, L]
        return gated + conv, windows
    gated = _ple_gated(ple, streams, ngram_ids)
    x = torch.cat([conv_state, ple.norm_conv(gated).transpose(1, 2)], dim=-1)  # [B, C, L + T]
    t, n = gated.shape[1], ple.state_len
    windows = torch.stack([x[..., j + 1 : j + 1 + n] for j in range(t)], dim=1)
    return gated + F.silu(_ple_conv1d(ple.conv1d, x)).transpose(1, 2), windows


def _gdn_verify_args(la: Qwen4ExpGatedDeltaNet, x, conv, state):
    b, t, _ = x.shape
    q, k, v = conv.split([la.key_dim, la.key_dim, la.value_dim], dim=-1)
    rep = la.num_v_heads // la.num_k_heads
    # GQA-expand q/k to value heads (value head h reads key head h // rep), as _decode_kernel.
    q = q.reshape(b, t, la.num_k_heads, la.head_k_dim).repeat_interleave(rep, dim=2)
    k = k.reshape(b, t, la.num_k_heads, la.head_k_dim).repeat_interleave(rep, dim=2)
    return dict(
        q=q.to(x.dtype).contiguous(),
        k=k.to(x.dtype).contiguous(),
        v=v.reshape(b, t, la.num_v_heads, la.head_v_dim).to(x.dtype).contiguous(),
        b=la.in_proj_b(x).float().contiguous(),
        a=la.in_proj_a(x).float().contiguous(),
        A_log=la.A_log.float(),
        dt_bias=la.dt_bias.float(),
        z=la.in_proj_z(x).reshape(b, t, la.num_v_heads, la.head_v_dim).to(x.dtype).contiguous(),
        norm_weight=la.norm.weight.float(),
        state_in=state["rec"].float().contiguous(),
        gate_activation=la.norm.activation,
    )


def _gdn_verify_multi_unchunked(la: Qwen4ExpGatedDeltaNet, x: torch.Tensor, state: dict, cand: dict) -> torch.Tensor:
    """GDN mixer of :func:`verify_decoder_layer` for ``x`` ``[B, T, H]`` (T = 1 + k).

    Returns the projected, all-reduced output ``[B, T, H]`` and sets ``cand["conv"]`` ``[B, T, C, kernel]`` (the
    conv window that ends at each token) and ``cand["rec"]`` ``[B, T, Hv, Dk, Dv]`` fp32 (the recurrent state after
    each token).

    The GDN recurrence of the 1 + k tokens runs in ONE gdn_tkg_multi call (the recurrent state stays in SBUF between
    the tokens; the result of 1 + k gdn_tkg calls). On the kernel path the conv windows and the
    conv output come from gdn_conv_verify (each request written whole by one program, as the decode conv kernel).
    """
    b, t, _ = x.shape
    if _kernels_available(x) and la.conv1d.weight.shape[0] % 128 == 0:
        from .kernels.gdn_conv_verify import gdn_conv_verify
        from .kernels.gdn_tkg_multi import gdn_tkg_multi

        mixed = la.in_proj_qkv(x)  # [B, T, C]
        conv, wins = _nki(gdn_conv_verify)(
            mixed=mixed.contiguous(),
            conv_state=state["conv"].to(mixed.dtype).contiguous(),
            weight=la.conv1d.weight.squeeze(1).float().contiguous(),
        )  # [B, T, C], [B, T, C, kernel]
        out, recs = _nki(gdn_tkg_multi)(**_gdn_verify_args(la, x, conv, state))
    else:
        mixed = la.in_proj_qkv(x).transpose(1, 2)  # [B, C, T]
        weight = la.conv1d.weight.squeeze(1)
        xc = torch.cat([state["conv"], mixed], dim=-1)  # [B, C, kernel + T]
        # The one-token decode conv of Qwen4ExpGatedDeltaNet._conv, for every token's window.
        wins = torch.stack([xc[..., j + 1 : j + 1 + la.kernel] for j in range(t)], dim=1)  # [B, T, C, kernel]
        conv = F.silu((wins.float() * weight.float()).sum(-1)).to(mixed.dtype)  # [B, T, C]
        args = _gdn_verify_args(la, x, conv, state)
        if _kernels_available(x):
            from .kernels.gdn_tkg_multi import gdn_tkg_multi

            out, recs = _nki(gdn_tkg_multi)(**args)
        else:  # CPU without the simulator: the kernel's torch reference (fp32 recurrence)
            from .kernels.gdn_tkg_multi_torch import gdn_tkg_multi_torch

            out, recs = gdn_tkg_multi_torch(**args)
    cand["conv"], cand["rec"] = wins, recs
    out = out.to(x.dtype).reshape(b, t, la.value_dim)
    return all_reduce(la.out_proj(out), la.tp)


def _gdn_verify_multi(la, x, state, cand):
    """:func:`_gdn_verify_multi_unchunked` over batch chunks of a power-of-two size with chunk * T <=
    _GDN_VERIFY_MULTI_MAX_ROWS and chunk * T * Hv <= _GDN_VERIFY_MULTI_MAX_COLS (Hv: the value heads of this rank).

    gdn_tkg_multi keeps every (token, head) block of V / K on SBUF partition 0. At 32 rows that is a whole partition,
    and with the static FP8 MoE kernels of the same verify graph the compiler aborts in its spill code.
    """
    b, t = x.shape[0], x.shape[1]
    cols = t * la.num_v_heads  # columns of one batch row
    if b * t <= _GDN_VERIFY_MULTI_MAX_ROWS and b * cols <= _GDN_VERIFY_MULTI_MAX_COLS:
        return _gdn_verify_multi_unchunked(la, x, state, cand)
    bc = 1 << (max(1, min(_GDN_VERIFY_MULTI_MAX_ROWS // t, _GDN_VERIFY_MULTI_MAX_COLS // cols)).bit_length() - 1)
    outs, convs, recs = [], [], []
    for b0 in range(0, b, bc):
        sub = {"conv": state["conv"][b0 : b0 + bc], "rec": state["rec"][b0 : b0 + bc]}
        c = {}
        outs.append(_gdn_verify_multi_unchunked(la, x[b0 : b0 + bc], sub, c))
        convs.append(c["conv"])
        recs.append(c["rec"])
    cand["conv"], cand["rec"] = torch.cat(convs), torch.cat(recs)
    return torch.cat(outs)

