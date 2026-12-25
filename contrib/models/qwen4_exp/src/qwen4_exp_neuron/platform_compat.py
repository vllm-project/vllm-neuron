# SPDX-License-Identifier: Apache-2.0
"""Runtime changes to vLLM and vllm-neuron that this package applies (written for vllm-neuron 0.32.0.1.4.0).

A contrib model must not change files outside its folder. Thus this module changes some vLLM and vllm-neuron
objects at runtime. Every such change of the package is in this module. Each change would belong in vllm-neuron (or
vLLM) itself; when the core has it, remove the change here.

``install()`` runs when the package registers (``qwen4_exp_neuron.register``). ``install_prefill_ctx()`` runs when
the model is built with the long-context opt-in ``QWEN4_EXP_PREFILL_CTX_V2=1`` (prefill_ctx.py).

Before it changes an object, the module checks that the object exists, and for a wrapped function, that its signature
has the parameters that the wrapper uses. All checks run before the first change. If a check fails, ``install()``
raises ``RuntimeError`` with the name of the object and the vllm-neuron version that this package was written for,
and it changes nothing.

Changes (``install()`` unless noted):

1. ``vllm_neuron.model.registry.get_models``: add the model classes. The worker registers ``get_models()`` again after
   the plugins run.
2. ``NeuronPlatform.supported_quantization``: add ``"fp8"``. The FP8 checkpoint has ``quant_method: "fp8"``. The model
   reads the FP8 tensors itself; vLLM's Fp8Config builds no layers.
3. ``KeyOnlyAttentionSpec.merge``: raise AssertionError for a set that holds a non-attention spec (long context).
4. ``neuron_model_runner_v2._KV_CACHE_COPY_MAX_BUCKET``: at most 16 pages for each page-copy graph (prefix caching).
5. ``NeuronCachePageCopy._copy_rows`` and ``NeuronModelRunnerV2._kv_cache_page_copy_kernel``: copy the cache pages
   through the recurrent-state row kernels (prefix caching).
6. ``NeuronModelRunnerV2._load_draft_model``: the MTP draft hidden-state count from the model.
7. ``install_prefill_ctx()``: prefill context buckets in the V2 runner and worker (long context, opt-in).
8. ``SpeculativeConfig.hf_config_override``: the MTP draft config for ``qwen4_moe`` (Qwen4-35B-A3B).
9. ``MODELS_CONFIG_MAP`` and ``engram._NGRAM_LAYER_FIELDS``: the Qwen4-Exp entries for the ``Qwen4Moe*`` names.
10. ``ModelConfig.verify_with_parallel_config``: at TP 32, vLLM's check that the attention heads divide
    by the TP size sees the head count padded up to a multiple of the TP size (the model splits attention itself).
"""

from __future__ import annotations

import copy
import functools
import importlib
import inspect

VLLM_NEURON_VERSION = "0.32.0.1.4.0"

# Pages for each page-copy graph (the runner splits a larger mutation into passes of at most this many pages). The copy
# graph stages all pages of a bucket in SBUF, so a large bucket of 256 / 512 KB pages does not fit.
_PAGE_COPY_MAX_BUCKET = 16
_MAX_KERNEL_ROW_BYTES = 8192  # recurrent_state._MAX_ROW_BYTES: the row read / write kernels move rows of at most 8 KB

_MISSING = object()
_INSTALLED: list[bool] = []


# ── Checks ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _installed_version() -> str:
    try:
        from importlib.metadata import version

        return version("vllm-neuron")
    except Exception:  # not installed as a distribution (for example a source tree on PYTHONPATH)
        return "unknown"


def _fail(target: str, problem: str):
    raise RuntimeError(
        f"qwen4_exp: cannot apply the runtime change to {target}: {problem}. This package was written for "
        f"vllm-neuron {VLLM_NEURON_VERSION} (installed: {_installed_version()}). Use vllm-neuron "
        f"{VLLM_NEURON_VERSION}, or update qwen4_exp_neuron/platform_compat.py for the installed version.")


def _resolve(module: str, path: str = ""):
    """The object at the dotted ``path`` in ``module``. Fails if the module or an attribute does not exist."""
    target = f"{module}.{path}" if path else module
    try:
        obj = importlib.import_module(module)
    except Exception as e:
        _fail(target, f"the module does not import ({type(e).__name__}: {e})")
    for name in filter(None, path.split(".")):
        obj = getattr(obj, name, _MISSING)
        if obj is _MISSING:
            _fail(target, f"the attribute {name!r} does not exist")
    return obj


def _require_params(target: str, fn, names=(), keyword_only=()) -> None:
    """Fails if ``fn`` is not callable or if its signature does not have the parameters ``names`` + ``keyword_only``
    (``keyword_only`` must be keyword-only)."""
    if not callable(fn):
        _fail(target, "it is not callable")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError) as e:
        _fail(target, f"its signature cannot be read ({e})")
    missing = [n for n in (*names, *keyword_only) if n not in params]
    if missing:
        _fail(target, f"its signature has no parameter {', '.join(missing)}")
    for n in keyword_only:
        if params[n].kind is not inspect.Parameter.KEYWORD_ONLY:
            _fail(target, f"its parameter {n!r} is not keyword-only")


def _require_type(target: str, obj, kind) -> None:
    if not isinstance(obj, kind):
        _fail(target, f"it is a {type(obj).__name__}, not a {kind.__name__}")


def _require_keys(target: str, mapping, keys) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        _fail(target, f"it has no entry {', '.join(missing)}")


def _require_source(target: str, fn, text: str) -> None:
    """Fails if the source of ``fn`` does not contain ``text`` (skipped when the source is not available)."""
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return
    if text not in src:
        _fail(target, f"it does not set {text!r}")


_RUNNER = "vllm_neuron.vllm.worker.neuron_model_runner_v2"
_WORKER = "vllm_neuron.vllm.worker.neuron_worker"
_PAGE_COPY = "vllm_neuron.vllm.worker.neuron_cache_page_copy"
_STATE = "vllm_neuron.functional.recurrent_state"


# ── 1. Worker model registry ───────────────────────────────────────────────────────────────────────────────────────
def _check_worker_registry() -> None:
    _require_params("vllm_neuron.model.registry.get_models", _resolve("vllm_neuron.model.registry", "get_models"))


def _patch_worker_registry(models: list[tuple[str, type]]) -> None:
    """Add ``models`` (architecture name, model class) to ``vllm_neuron.model.registry.get_models()``.

    The worker registers ``get_models()`` again after the plugins run, so a ``ModelRegistry.register_model`` call of
    the plugin alone does not reach the worker. Same pattern as the other contrib models.
    """
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_qwen4_exp", False):
        return
    orig = registry.get_models
    names = {name for name, _cls in models}
    models = list(models)

    def get_models() -> list[tuple[str, type]]:
        return [m for m in orig() if m[0] not in names] + models

    get_models._qwen4_exp = True
    registry.get_models = get_models


# ── 2. FP8 checkpoint format ───────────────────────────────────────────────────────────────────────────────────────
def _check_fp8_quantization() -> None:
    target = "vllm_neuron.vllm.platform.NeuronPlatform.supported_quantization"
    _require_type(target, _resolve("vllm_neuron.vllm.platform", "NeuronPlatform.supported_quantization"), list)


def _patch_fp8_quantization() -> None:
    """Add ``"fp8"`` to ``NeuronPlatform.supported_quantization``.

    The FP8 checkpoint has ``quantization_config.quant_method: "fp8"`` (128 x 128 block scales), and the platform
    rejects it before the model loads. The model reads the FP8 tensors itself; vLLM's Fp8Config builds no layers.
    """
    from vllm_neuron.vllm.platform import NeuronPlatform

    if "fp8" not in NeuronPlatform.supported_quantization:
        NeuronPlatform.supported_quantization = [*NeuronPlatform.supported_quantization, "fp8"]


# ── 3. KeyOnlyAttentionSpec.merge ──────────────────────────────────────────────────────────────────────────────────
def _check_key_only_merge() -> None:
    target = "vllm_neuron.model.kv_cache.KeyOnlyAttentionSpec.merge"
    cls = _resolve("vllm_neuron.model.kv_cache", "KeyOnlyAttentionSpec")
    merge = vars(cls).get("merge", _MISSING)
    if not isinstance(merge, classmethod):
        _fail(target, "it is not a classmethod of KeyOnlyAttentionSpec")
    _require_params(target, merge.__func__, ("specs",))


def _patch_key_only_merge() -> None:
    """``KeyOnlyAttentionSpec.merge`` raises AssertionError for a set that holds a non-attention spec.

    vLLM tests if a set of KV cache specs is uniform: it calls ``merge`` and catches AssertionError. The original reads
    ``num_kv_heads`` of every spec, so with a recurrent (``MambaSpec``) spec in the set it raises AttributeError.
    This model has such sets only with long context (the key-only indexer caches of the sparse attention).
    """
    from vllm_neuron.model import kv_cache as kc

    cls = kc.KeyOnlyAttentionSpec
    orig = cls.__dict__["merge"]
    if getattr(orig, "_qwen4_exp_kinds", False):
        return
    func = orig.__func__

    def merge(klass, specs):
        if any(not hasattr(s, "num_kv_heads") for s in specs):
            raise AssertionError("KV caches of different kinds (attention and recurrent) cannot share a cache group")
        return func(klass, specs)

    merge._qwen4_exp_kinds = True
    cls.merge = classmethod(merge)
    cls.merge.__func__._qwen4_exp_kinds = True


# ── 4. Page-copy bucket ────────────────────────────────────────────────────────────────────────────────────────────
def _check_page_copy_bucket() -> None:
    _require_type(f"{_RUNNER}._KV_CACHE_COPY_MAX_BUCKET", _resolve(_RUNNER, "_KV_CACHE_COPY_MAX_BUCKET"), int)


def _patch_page_copy_bucket() -> None:
    """At most ``_PAGE_COPY_MAX_BUCKET`` (16) pages for each page-copy graph of prefix caching (core: 64).

    The page-copy graph stages all pages of a bucket in SBUF. The state pages of this model are 256 / 512 KB (the
    512-token block that holds a GDN state page), and a larger bucket does not compile (NCC_INLA001 "Allocated memory
    out of bound").
    """
    from vllm_neuron.vllm.worker import neuron_model_runner_v2 as mr

    if mr._KV_CACHE_COPY_MAX_BUCKET > _PAGE_COPY_MAX_BUCKET:
        mr._KV_CACHE_COPY_MAX_BUCKET = _PAGE_COPY_MAX_BUCKET


# ── 5. Page copy through the row kernels ───────────────────────────────────────────────────────────────────────────
def _check_page_copy_rows() -> None:
    cls = _resolve(_PAGE_COPY, "NeuronCachePageCopy")
    _require_params(f"{_PAGE_COPY}.NeuronCachePageCopy._copy_rows",
                    _resolve(_PAGE_COPY, "NeuronCachePageCopy._copy_rows"),
                    ("rows", "source_ids", "destination_ids", "zero_ids"))
    # _copy_rows_with_row_kernels reads these attributes; __init__ stores its parameters under the same names.
    _require_params(f"{_PAGE_COPY}.NeuronCachePageCopy.__init__", cls.__init__,
                    ("num_blocks", "block_axis", "byte_spans"))
    _require_params(f"{_RUNNER}.NeuronModelRunnerV2._kv_cache_page_copy_kernel",
                    _resolve(_RUNNER, "NeuronModelRunnerV2._kv_cache_page_copy_kernel"),
                    ("carrier", "block_axis", "byte_spans"), ("allow_compile",))
    _require_params(f"{_RUNNER}.NeuronModelRunnerV2._kv_cache_page_copy_input",
                    _resolve(_RUNNER, "NeuronModelRunnerV2._kv_cache_page_copy_input"),
                    ("carrier", "block_axis", "byte_spans"))
    for name in ("read_cache_rows", "write_cache_rows"):
        _require_params(f"{_STATE}.{name}", _resolve(_STATE, name), (), ("width",))
    # Private names of recurrent_state that the shim pre-warm uses.
    _require_params(f"{_STATE}._can_use_row_kernel", _resolve(_STATE, "_can_use_row_kernel"), ("base", "width"))
    _require_params(f"{_STATE}._build_row_shim", _resolve(_STATE, "_build_row_shim"), ("width", "read"))
    for name in ("_READ_SHIMS", "_WRITE_SHIMS"):
        _require_type(f"{_STATE}.{name}", _resolve(_STATE, name), dict)


def _kernel_row_width(page_elems: int, element: int) -> int:
    width = 1
    while page_elems % (2 * width) == 0 and 2 * width * element <= _MAX_KERNEL_ROW_BYTES:
        width *= 2
    return width


def _copy_rows_with_row_kernels(self, rows, source_ids, destination_ids, zero_ids) -> None:
    """``NeuronCachePageCopy._copy_rows`` through the recurrent-state row kernels (rows of at most 8 KB in HBM).

    The original indexes whole page rows with ``index_select`` / ``index_copy_``. The compiler stages them in SBUF,
    and a 256 / 512 KB page row with several layer spans fails with NCC_INLA001. The steps are the
    same: zero the pages of ``zero_ids`` (padding entries are skipped, so the null page keeps its bytes), then read
    every source before the first destination write. Padding copy entries (ID 0) copy the null page to itself.
    """
    import torch

    from vllm_neuron.functional.recurrent_state import read_cache_rows, write_cache_rows

    if rows.dim() != 2:
        raise ValueError("The row input of the page copy must be two-dimensional.")
    element = rows.element_size()
    page_elems = rows.shape[1]
    page_bytes = page_elems * element
    spans = self.byte_spans or ((0, rows.numel() * element),)
    bases = []
    for offset, _length in spans:
        base = offset // page_bytes
        bases.append(base)
        if self.block_axis == 1:
            bases.append(base + self.num_blocks)
    width = _kernel_row_width(page_elems, element)
    per_page = page_elems // width
    flat = rows.view(-1)
    sub = torch.arange(per_page, dtype=torch.int64, device=rows.device).reshape(1, -1)

    def fine(block_ids):  # page rows of every span -> kernel rows
        pages = torch.cat([block_ids.to(torch.int64) + b for b in bases]) if bases != [0] else block_ids.to(torch.int64)
        return (pages.reshape(-1, 1) * per_page + sub).reshape(-1)

    # Zero the pages of zero_ids. Padding entries (ID 0) get the row index -1, which the write kernel skips, so the
    # null page keeps its bytes. No read-modify-write: the compiler lays out a torch.where over the read rows as whole
    # pages per SBUF partition (NCC_INLA001).
    zero_dst = fine(zero_ids)
    zero_keep = (zero_ids != 0).repeat(len(bases)).reshape(-1, 1).expand(-1, per_page).reshape(-1)
    zero_dst = torch.where(zero_keep, zero_dst, torch.full_like(zero_dst, -1))
    write_cache_rows(flat, zero_dst, torch.zeros((zero_dst.shape[0], width), dtype=rows.dtype, device=rows.device),
                     width=width)
    source_rows = read_cache_rows(flat, fine(source_ids), width=width)
    write_cache_rows(flat, fine(destination_ids), source_rows, width=width)


def _prewarm_row_shims(rows) -> None:
    """Build the read and write trace shims of the row kernels for the copy width of a ``[rows, page]`` carrier view.

    Uses the private names ``_can_use_row_kernel``, ``_READ_SHIMS``, ``_WRITE_SHIMS`` and ``_build_row_shim`` of
    ``vllm_neuron.functional.recurrent_state``: the shims must be in its own cache before graph capture.
    """
    from vllm_neuron.functional import recurrent_state as rs

    width = _kernel_row_width(rows.shape[1], rows.element_size())
    base = rows.reshape(-1)
    if not rs._can_use_row_kernel(base, width):
        return
    if width not in rs._READ_SHIMS:
        rs._READ_SHIMS[width] = rs._build_row_shim(width, read=True)
    if width not in rs._WRITE_SHIMS:
        rs._WRITE_SHIMS[width] = rs._build_row_shim(width)


def _patch_page_copy_rows() -> None:
    """Copy the cache pages of prefix caching through the recurrent-state row kernels.

    Replaces ``NeuronCachePageCopy._copy_rows`` with ``_copy_rows_with_row_kernels``, and wraps
    ``NeuronModelRunnerV2._kv_cache_page_copy_kernel`` so that a new page-copy graph builds the trace shims of the row
    kernels before graph capture. Without this change, prefix caching does not compile for this model (its 256 /
    512 KB state pages, NCC_INLA001).
    """
    from vllm_neuron.vllm.worker import neuron_cache_page_copy as pc
    from vllm_neuron.vllm.worker import neuron_model_runner_v2 as mr

    cls = mr.NeuronModelRunnerV2
    if not getattr(cls._kv_cache_page_copy_kernel, "_qwen4_exp_prewarm", False):
        orig_kernel = cls._kv_cache_page_copy_kernel
        orig_input = cls._kv_cache_page_copy_input

        def page_copy_kernel(self, carrier, block_axis, byte_spans, *, allow_compile):
            key = (block_axis, carrier.dtype, tuple(carrier.shape), byte_spans)
            new = key not in self._kv_cache_page_copy_kernels
            copy_fn = orig_kernel(self, carrier, block_axis, byte_spans, allow_compile=allow_compile)
            if new:  # the row kernels of _copy_rows_with_row_kernels need their trace shims before graph capture
                rows = orig_input(self, carrier, block_axis, byte_spans)
                if rows is not carrier:
                    _prewarm_row_shims(rows)
            return copy_fn

        page_copy_kernel._qwen4_exp_prewarm = True
        cls._kv_cache_page_copy_kernel = page_copy_kernel
    pcls = pc.NeuronCachePageCopy
    if not getattr(pcls._copy_rows, "_qwen4_exp_row_kernels", False):
        pcls._qwen4_exp_orig_copy_rows = pcls._copy_rows
        _copy_rows_with_row_kernels._qwen4_exp_row_kernels = True
        pcls._copy_rows = _copy_rows_with_row_kernels


# ── 6. MTP draft hidden-state count ────────────────────────────────────────────────────────────────────────────────
def _check_mtp_hidden_state_count() -> None:
    target = f"{_RUNNER}.NeuronModelRunnerV2._load_draft_model"
    fn = _resolve(_RUNNER, "NeuronModelRunnerV2._load_draft_model")
    _require_params(target, fn)
    _require_source(target, fn, "_num_draft_hidden_states")


def _patch_mtp_hidden_state_count() -> None:
    """After the draft load, use the hidden-state count that the model gives (``mtp_hidden_state_count``, set by
    ``v2.enable_mtp_hidden_states``).

    For an MTP draft, the V2 runner sets one draft hidden state. The draft of this model reads the ``hc_count`` (4)
    hyper-connection streams of the target. Without this change, MTP does not run.
    """
    from vllm_neuron.vllm.worker import neuron_model_runner_v2 as mr

    cls = mr.NeuronModelRunnerV2
    orig = cls._load_draft_model
    if getattr(orig, "_qwen4_exp_mtp_count", False):
        return

    def _load_draft_model(self, *args, **kwargs):
        result = orig(self, *args, **kwargs)
        count = getattr(self.model, "mtp_hidden_state_count", None)
        if count is not None and getattr(self._speculator, "requires_final_hidden_states", False) is True:
            self._num_draft_hidden_states = int(count)
        return result

    _load_draft_model._qwen4_exp_mtp_count = True
    cls._load_draft_model = _load_draft_model


# ── 7. Prefill context buckets (long context, opt-in) ──────────────────────────────────────────────────────────────
def _check_prefill_ctx() -> None:
    for name, names, keyword_only in (
        ("build_kernel_block_rows", ("state", "group", "idx_mapping_np", "padded_num_reqs"),
         ("width", "output_device")),
        ("NeuronModelRunnerV2._assemble_model_input", (),
         ("is_prefill", "active_req_ids", "num_computed", "query_lens", "token_bucket")),
        ("NeuronModelRunnerV2.warmup_prefill", ("bucket_size", "kv_segment_size"), ()),
        ("NeuronModelRunnerV2.extract_prefill_graphs", ("bucket_size", "kv_segment_size"), ()),
        ("NeuronModelRunnerV2._capture_draft_model_input", ("model_input",), ()),
    ):
        _require_params(f"{_RUNNER}.{name}", _resolve(_RUNNER, name), names, keyword_only)
    for name, names in (
        ("NeuronWorker._build_prefill_trace_jobs", ("buckets",)),
        ("NeuronWorker._build_drafter_trace_jobs", ("prefill_buckets", "decode_targets")),
        ("NeuronWorker._extract_prefill_drafter_graphs", ("buckets",)),
        ("NeuronWorker._build_v2_draft_trace_jobs", ("prefill_buckets", "decode_targets")),
    ):
        _require_params(f"{_WORKER}.{name}", _resolve(_WORKER, name), names)


def _patch_prefill_ctx_worker(cls) -> None:
    """The parallel-trace pool and the sequential drafter capture build prefill inputs without warmup_prefill /
    extract_prefill_graphs: add the context-bucket variants to the job lists that they build."""
    from . import prefill_ctx as pctx

    orig_jobs = cls._build_prefill_trace_jobs
    orig_draft_jobs = cls._build_drafter_trace_jobs
    orig_draft_extract = cls._extract_prefill_drafter_graphs
    orig_v2_draft_jobs = cls._build_v2_draft_trace_jobs

    @functools.wraps(orig_jobs)
    def _build_prefill_trace_jobs(self, buckets, *args, **kwargs):
        jobs = orig_jobs(self, buckets, *args, **kwargs)
        r = self.model_runner
        for ctx in reversed(getattr(r, "_q4x_prefill_ctx_buckets", None) or []):
            sub = pctx._subset(buckets, ctx)
            if sub:
                pctx.STATS_V2["warmup"].extend(("trace_jobs", t, kv, ctx) for t, kv in sub)
                jobs += pctx._with_ctx(r, ctx, orig_jobs, self, sub, *args, **kwargs)
        return jobs

    @functools.wraps(orig_draft_jobs)
    def _build_drafter_trace_jobs(self, prefill_buckets, decode_targets):
        jobs = orig_draft_jobs(self, prefill_buckets, decode_targets)
        r = self.model_runner
        for ctx in reversed(getattr(r, "_q4x_prefill_ctx_buckets", None) or []):
            sub = pctx._subset(prefill_buckets, ctx)
            if sub:
                jobs += pctx._with_ctx(r, ctx, orig_draft_jobs, self, sub, [])
        return jobs

    @functools.wraps(orig_draft_extract)
    def _extract_prefill_drafter_graphs(self, buckets):
        orig_draft_extract(self, buckets)
        r = self.model_runner
        for ctx in getattr(r, "_q4x_prefill_ctx_buckets", None) or []:
            sub = pctx._subset(buckets, ctx)
            if sub:
                pctx._with_ctx(r, ctx, orig_draft_extract, self, sub)

    @functools.wraps(orig_v2_draft_jobs)
    def _build_v2_draft_trace_jobs(self, prefill_buckets, decode_targets):
        jobs = orig_v2_draft_jobs(self, prefill_buckets, decode_targets)
        r = self.model_runner
        for ctx in reversed(getattr(r, "_q4x_prefill_ctx_buckets", None) or []):
            sub = pctx._subset(prefill_buckets, ctx)
            if sub:
                pctx.STATS_V2["warmup"].extend(("v2_draft_jobs", t, kv, ctx) for t, kv in sub)
                jobs += pctx._with_ctx(r, ctx, orig_v2_draft_jobs, self, sub, [])
        return jobs

    cls._build_prefill_trace_jobs = _build_prefill_trace_jobs
    cls._build_drafter_trace_jobs = _build_drafter_trace_jobs
    cls._extract_prefill_drafter_graphs = _extract_prefill_drafter_graphs
    cls._build_v2_draft_trace_jobs = _build_v2_draft_trace_jobs


def _patch_prefill_ctx_runner(R2) -> None:
    """Prefill steps read the kernel block rows of the attention groups at the width of their context bucket."""
    from . import prefill_ctx as pctx

    cls = R2.NeuronModelRunnerV2
    orig_rows = R2.build_kernel_block_rows
    orig_assemble = cls._assemble_model_input
    orig_warmup = cls.warmup_prefill
    orig_extract = cls.extract_prefill_graphs
    orig_capture_draft = cls._capture_draft_model_input

    @functools.wraps(orig_rows)
    def build_kernel_block_rows(state, group, idx_mapping_np, padded_num_reqs, *, width=None, output_device=None):
        cur = pctx._V2_STEP_CTX[0]
        if cur is not None and width is None:
            runner, ctx = cur
            if not pctx._v2_skip_group(runner, group):
                width = -(-ctx // int(runner.block_sizes[group]))
                pctx.STATS_V2["rows_trimmed"] += 1
        return orig_rows(state, group, idx_mapping_np, padded_num_reqs, width=width, output_device=output_device)

    @functools.wraps(orig_assemble)
    def _assemble_model_input(self, **kw):
        if not kw.get("is_prefill"):
            return orig_assemble(self, **kw)
        stats = pctx.STATS_V2
        buckets = getattr(self, "_q4x_prefill_ctx_buckets", None) or []
        real = kw.get("active_req_ids") is not None
        if real:
            nc = kw["num_computed"]
            ql = kw["query_lens"]
            needed = (int((nc + ql).max()) if len(ql) else 0) + pctx.headroom(pctx._num_spec(self))
            ctx = pctx.pick(buckets, needed, int(kw["token_bucket"]))
            if ctx is None:
                stats["full"] += 1
            else:
                stats["trimmed"] += 1
                stats["by_ctx"][ctx] = stats["by_ctx"].get(ctx, 0) + 1
            n = stats["trimmed"] + stats["full"]
            if (ctx is not None and stats["trimmed"] == 1) or n % 64 == 0:
                pctx._v2_log(f"after {n} prefill steps")
        else:
            ctx = getattr(self, "_q4x_prefill_ctx", None)  # warm-up / trace: the target being built
        if ctx is None:
            return orig_assemble(self, **kw)
        pctx._V2_STEP_CTX[0] = (self, int(ctx))
        try:
            return orig_assemble(self, **kw)
        finally:
            pctx._V2_STEP_CTX[0] = None

    def _each_ctx(fn):
        @functools.wraps(fn)
        def run(self, bucket_size, kv_segment_size=0, *args, **kwargs):
            fn(self, bucket_size, kv_segment_size, *args, **kwargs)  # the full width first, as without buckets
            for ctx in getattr(self, "_q4x_prefill_ctx_buckets", None) or []:
                if ctx < bucket_size:
                    continue
                pctx.STATS_V2["warmup"].append((fn.__name__, bucket_size, kv_segment_size, ctx))
                self._q4x_prefill_ctx = ctx
                try:
                    fn(self, bucket_size, kv_segment_size, *args, **kwargs)
                finally:
                    self._q4x_prefill_ctx = None
            pctx._v2_log(f"{fn.__name__}({bucket_size}, {kv_segment_size}) done")

        return run

    @functools.wraps(orig_capture_draft)
    def _capture_draft_model_input(self, model_input):
        # The captured-key set has no table width: keep one set for each context bucket.
        ctx = getattr(self, "_q4x_prefill_ctx", None)
        if ctx is None or not getattr(model_input, "is_prefill", False):
            return orig_capture_draft(self, model_input)
        sets = self.__dict__.setdefault("_q4x_captured_draft_keys", {})
        saved = self._captured_draft_keys
        self._captured_draft_keys = sets.setdefault(int(ctx), set())
        try:
            return orig_capture_draft(self, model_input)
        finally:
            self._captured_draft_keys = saved

    cls._assemble_model_input = _assemble_model_input
    cls.warmup_prefill = _each_ctx(orig_warmup)
    cls.extract_prefill_graphs = _each_ctx(orig_extract)
    R2.build_kernel_block_rows = build_kernel_block_rows
    cls._capture_draft_model_input = _capture_draft_model_input


def install_prefill_ctx(buckets: list[int]) -> None:
    """Prefill context buckets in the V2 runner and worker (long context, ``QWEN4_EXP_PREFILL_CTX_V2=1``).

    The V2 runner builds every full-attention block table of a prefill step at the full ``max_model_len`` width. With
    these wrappers, a prefill step reads the attention block rows at the width of the smallest context bucket that
    holds the positions of the step (prefill_ctx.py). Warm-up and the trace jobs also build each prefill graph at each
    bucket. ``prefill_ctx.maybe_install`` calls this once per process, with the buckets of the serving config.
    """
    _check_prefill_ctx()
    from vllm_neuron.vllm.worker import neuron_model_runner_v2 as R2
    from vllm_neuron.vllm.worker import neuron_worker as W

    _patch_prefill_ctx_worker(W.NeuronWorker)
    _patch_prefill_ctx_runner(R2)
    R2.NeuronModelRunnerV2._q4x_prefill_ctx_buckets = list(buckets)
    R2.NeuronModelRunnerV2._q4x_prefill_ctx = None


# ── 8. MTP draft config of qwen4_moe ───────────────────────────────────────────────────────────────────────────────
def _check_qwen4_moe_draft_config() -> None:
    target = "vllm.config.speculative.SpeculativeConfig.hf_config_override"
    cls = _resolve("vllm.config.speculative", "SpeculativeConfig")
    cur = vars(cls).get("hf_config_override", _MISSING)
    if cur is _MISSING:
        _fail(target, "it does not exist")
    _require_params(target, cur.__func__ if isinstance(cur, staticmethod) else cur, ("hf_config",))


def _qwen4_moe_hf_config_override(hf_config):
    """``SpeculativeConfig.hf_config_override`` that also converts a ``qwen4_moe`` target to the MTP draft config."""
    from .qwen4_moe import MODEL_TYPES

    if getattr(hf_config, "model_type", None) in MODEL_TYPES:
        hf_config.model_type = "qwen4_exp"  # the next call makes it qwen4_exp_mtp / Qwen4ExpMTP
    return _qwen4_moe_hf_config_override._orig(hf_config)


def _patch_qwen4_moe_draft_config() -> None:
    """vLLM converts only ``qwen4_exp`` / ``qwen4_exp_text`` to the MTP draft config (``qwen4_exp_mtp``, architecture
    ``Qwen4ExpMTP``). Give ``qwen4_moe`` / ``qwen4_moe_text`` (Qwen4-35B-A3B) the same conversion, so that the draft
    is ``Qwen4ExpMTP`` with all of vLLM's handling for it."""
    from vllm.config.speculative import SpeculativeConfig

    cur = SpeculativeConfig.__dict__["hf_config_override"]
    fn = cur.__func__ if isinstance(cur, staticmethod) else cur
    if fn is _qwen4_moe_hf_config_override:
        return
    _qwen4_moe_hf_config_override._orig = fn
    SpeculativeConfig.hf_config_override = staticmethod(_qwen4_moe_hf_config_override)


# ── 9. Per-architecture vLLM tables for the Qwen4Moe names ─────────────────────────────────────────────────────────
def _check_qwen4_moe_arch_tables() -> None:
    from .qwen4_moe import ARCH_ALIASES

    for module, name in (("vllm.model_executor.models.config", "MODELS_CONFIG_MAP"),
                         ("vllm.config.engram", "_NGRAM_LAYER_FIELDS")):
        table = _resolve(module, name)
        _require_type(f"{module}.{name}", table, dict)
        _require_keys(f"{module}.{name}", table, ARCH_ALIASES.values())


def _patch_qwen4_moe_arch_tables() -> None:
    """Give the ``Qwen4Moe*`` architecture names the Qwen4-Exp entries of vLLM's per-architecture tables:
    ``MODELS_CONFIG_MAP`` (the mamba state dtype, the M-RoPE removal for a text-only run) and
    ``engram._NGRAM_LAYER_FIELDS`` (the n-gram layer field)."""
    from vllm.config import engram
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from .qwen4_moe import ARCH_ALIASES

    for new, old in ARCH_ALIASES.items():
        if old in MODELS_CONFIG_MAP:
            MODELS_CONFIG_MAP.setdefault(new, MODELS_CONFIG_MAP[old])
        if old in engram._NGRAM_LAYER_FIELDS:
            engram._NGRAM_LAYER_FIELDS.setdefault(new, engram._NGRAM_LAYER_FIELDS[old])


# ── 10. TP 32: vLLM's head-count check ─────────────────────────────────────────────────────────────────────────────────
# vLLM requires total_num_attention_heads % tensor_parallel_size == 0. This model splits attention over its own
# attention groups of 8 ranks (parallel.py, ep_degree = TP / 8) and checks that split itself, so for these
# architectures the vLLM check sees the head count padded up to a multiple of the TP size.
_TP_CHECK_ARCHS = {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP"}


def _wrapped_chain(fn, depth: int = 4):
    """``fn`` and the functions that its closure holds, recursively (vllm-neuron wraps this method for DCP)."""
    chain, todo = [], [fn]
    while todo and len(chain) < depth:
        f = todo.pop(0)
        chain.append(f)
        cells = getattr(f, "__closure__", None) or ()
        todo += [c.cell_contents for c in cells if inspect.isfunction(c.cell_contents)]
    return chain


def _check_tp_head_check() -> None:
    target = "vllm.config.model.ModelConfig.verify_with_parallel_config"
    fn = _resolve("vllm.config.model", "ModelConfig.verify_with_parallel_config")
    _require_params(target, fn, ("parallel_config",))
    text = "self.model_arch_config.total_num_attention_heads"
    for f in _wrapped_chain(fn):
        try:
            if text in inspect.getsource(f):
                return
        except (OSError, TypeError):
            return  # no source to check
    _fail(target, f"neither it nor a function that it wraps reads {text!r}")


def _config_for_tp_checks(model_config, tp: int):
    from .qwen4_moe import ARCH_ALIASES  # Qwen4-35B-A3B architecture names (the same model class)

    arch_config = getattr(model_config, "model_arch_config", None)
    names = getattr(model_config, "architectures", None) or ()
    if arch_config is None or not (_TP_CHECK_ARCHS | set(ARCH_ALIASES)).intersection(names):
        return model_config
    heads = arch_config.total_num_attention_heads
    if heads % tp == 0:
        return model_config
    padded_arch = copy.copy(arch_config)
    padded_arch.total_num_attention_heads = -(-heads // tp) * tp
    view = copy.copy(model_config)
    view.model_arch_config = padded_arch
    return view


def _patch_tp_head_check() -> None:
    from vllm.config.model import ModelConfig

    verify = ModelConfig.verify_with_parallel_config
    if getattr(verify, "_qwen4_exp_tp_check", False):
        return

    def patched(self, parallel_config):
        return verify(_config_for_tp_checks(self, parallel_config.tensor_parallel_size), parallel_config)

    patched._qwen4_exp_tp_check = True
    patched._neuron_dcp_patched = getattr(verify, "_neuron_dcp_patched", False)
    ModelConfig.verify_with_parallel_config = patched


# ── install ────────────────────────────────────────────────────────────────────────────────────────────────────────
def check() -> None:
    """Run the checks of every change of ``install()`` (and of ``install_prefill_ctx()`` when the long-context opt-in
    is set). Raises RuntimeError at the first failed check."""
    from . import prefill_ctx

    _check_worker_registry()
    _check_fp8_quantization()
    _check_key_only_merge()
    _check_page_copy_bucket()
    _check_page_copy_rows()
    _check_mtp_hidden_state_count()
    if prefill_ctx.requested():
        _check_prefill_ctx()
    _check_qwen4_moe_draft_config()
    _check_qwen4_moe_arch_tables()
    _check_tp_head_check()


def install(models: list[tuple[str, type]]) -> None:
    """Check, then apply the changes once per process. ``models``: the (architecture name, model class) entries of the
    worker registry."""
    if _INSTALLED:
        return
    check()
    _patch_worker_registry(models)
    _patch_fp8_quantization()
    _patch_tp_head_check()
    _patch_key_only_merge()
    _patch_page_copy_bucket()
    _patch_page_copy_rows()
    _patch_mtp_hidden_state_count()
    _patch_qwen4_moe_draft_config()
    _patch_qwen4_moe_arch_tables()
    _INSTALLED.append(True)
