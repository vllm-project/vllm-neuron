# SPDX-License-Identifier: Apache-2.0
"""Prefill (context-encoding) attention for head_dim 128, 256 and 512 through nkilib ``attention_cte``.

The plugin's ``NF.flash_attention`` caps head_dim at 128 (``MAX_HEAD_DIM`` in
``vllm_neuron/functional/attention/attention_cte.py``) and sends Gemma's 256 / 512 to its PyTorch path. Gemma 3 27B
(head_dim 128) also uses this module rather than the wrapper, so every checkpoint has one prefill path with the same
segmented-prior and sliding-window handling (the Gemma 3 scale ``query_pre_attn_scalar ** -0.5`` is folded into Q). The nkilib 2.34
kernel itself takes head_dim up to 512 (d-tiled QK, flash sections of ``8192 // ceil(d / 128)`` keys), native GQA,
the causal and sliding-window masks, and a prior K/V with a runtime length (its prefix-caching inputs). This module
calls the installed kernel the way the plugin wrapper does (``nki.jit`` + ``wrap_nki``, scale folded into Q,
``softmax_dtype=float32``), without patching the plugin. Nothing is vendored.

Three uses:

- first chunk / single-shot prefill: Q, K, V of the chunk only (``prior=None``);
- a later chunk (segmented prefill, ``kv_segment_size > 0``): this chunk's K/V as the active part, and the earlier
  tokens read from the paged cache as the prior. ``prior_used_len`` (a device tensor) masks the unused tail.
- packed prefill (plugins that pack several whole prompts into one step): the step's Q/K/V with per-token
  ``bound_min`` / ``bound_max`` (the kernel's sequence-packing inputs), so each token attends only its own prompt.

Sliding-window layers read only a trailing window of the prior (``trailing_window_blocks``): a static number of blocks
(``ceil(window / block) + 1``) starting at a runtime block offset, so a chunk at position 60K still reads ~1K tokens
per sliding layer instead of the whole table. The mask is shift-invariant: with the prior starting at token
``start * block``, ``prior_used_len = cached - start * block`` and the kernel's relative positions give the same
window as absolute ones. Full-attention layers read the whole table (static width = the block table's).

This prefill design (attention_cte at d 256 / 512 with a windowed prior for the sliding layers) is Armin
Agha-Ebrahim's approach (GitHub ``arminagha1234-aws``, used with permission), implemented here on this contrib's flat
paged cache.
"""

import os

import torch

__all__ = [
    "attention_cte_kernel",
    "prefill_attention",
    "prefill_kernel_supported",
    "trailing_window_blocks",
    "prior_block_ids",
]

# Kernel limits we rely on (nkilib 2.34 core/attention/attention_cte.py: _MAX_HEAD_DIM = 512; batch here is the
# folded query-head count of one rank).
MAX_HEAD_DIM = 512
MAX_HEADS = 512

# K layout passed to the kernel: "0" (default) = [heads, d, S] like the plugin wrapper (K transposed in torch),
# "1" = [heads, S, d] (the kernel transposes on load).
_TP_K = os.environ.get("GEMMA4_PREFILL_TPK", "0").strip() == "1"

try:
    import nki
    from nkilib.core.attention.attention_cte import attention_cte as _attention_cte

    attention_cte_kernel = nki.jit()(_attention_cte)
except ImportError:  # pragma: no cover - no nki in this environment
    attention_cte_kernel = None


def prefill_kernel_supported(
    head_dim: int, num_q_heads: int, num_kv_heads: int, cache_dtype
) -> bool:
    """Static (trace-time) shape check for the kernel path; anything else keeps the PyTorch prefill."""
    if attention_cte_kernel is None:
        return False
    if head_dim > MAX_HEAD_DIM or head_dim % 128:
        return False
    if num_q_heads > MAX_HEADS or num_q_heads % num_kv_heads:
        return False
    return cache_dtype in (None, torch.bfloat16)


def trailing_window_blocks(
    sliding_window: int, block_size: int, table_blocks: int
) -> int:
    """Static number of prior blocks a sliding layer reads: the window plus one block of slack, at most the table."""
    return min(-(-sliding_window // block_size) + 1, table_blocks)


def prior_block_ids(block_row, cached, block_size: int, sliding_window):
    """Block ids of the prior to gather (static count) and the valid prior length within them.

    block_row: ``[max_blocks]`` int block table of the one request (-1 = unallocated). cached: tensor, number of
    tokens already in the cache (a multiple of block_size for segmented prefill). Returns ``(ids [n] int64, used [1]
    int32)``: the prior is ``ids``' blocks laid end to end, of which the first ``used`` tokens are real.
    """
    table_blocks = block_row.shape[0]
    cached = cached.reshape(()).to(torch.int64)
    # Read only blocks this request owns. Unallocated columns (-1) and the null block (0) hold other requests' data
    # (decode padding rows write into the null block); vLLM also puts the null block in place of the sliding-window
    # blocks it freed because they fell out of the window. Those positions are masked, but
    # masked garbage is not harmless in the kernel (observed on trn2: a concurrency-dependent flip on 26B-A4B), so
    # point every such column at the block that holds the last cached token, which is always live.
    last = torch.clamp((cached - 1) // block_size, min=0, max=table_blocks - 1)
    # A row with no block at all (Model Runner V2's synthetic warmup prefill: every column is -1) has no live block
    # to point at; use the null block. Its prior length is 0 then, so the kernel masks every gathered row.
    live = torch.clamp(
        torch.index_select(block_row.to(torch.int64), 0, last.reshape(1)), min=0
    )
    row = torch.where(block_row > 0, block_row.to(torch.int64), live)
    if sliding_window is None:
        return row, cached.reshape(1).to(torch.int32)
    n = trailing_window_blocks(sliding_window, block_size, table_blocks)
    # First block with a token inside the window of the chunk's first query: every block before it may be freed.
    start = torch.clamp((cached - sliding_window + 1) // block_size, min=0)
    pos = torch.clamp(
        start + torch.arange(n, dtype=torch.int64, device=row.device),
        max=table_blocks - 1,
    )
    ids = torch.index_select(row, 0, pos)
    used = torch.clamp(cached - start * block_size, min=0)
    return ids, used.reshape(1).to(torch.int32)


def prefill_attention(
    launch,
    q,
    k,
    v,
    scale: float,
    sliding_window,
    k_prior=None,
    v_prior=None,
    prior_used_len=None,
    tp_k: bool | None = None,
    bound_min=None,
    bound_max=None,
):
    """Causal (optionally sliding-window) attention of one prompt chunk through ``launch``.

    launch: ``wrap_nki(attention_cte_kernel)[lnc]`` on device, ``nki.simulate(...)`` in tests.
    q: ``[Nh, T, d]``; k, v: ``[Nkv, T, d]`` (heads kv-major, ``Nh = Nkv * groups``).
    k_prior, v_prior: ``[Nkv, P, d]`` earlier tokens (or None); prior_used_len: ``[1]`` int32, valid prior length.
    bound_min, bound_max: ``[T]`` int (packed prefill, no prior): token i attends only keys j with
    ``bound_min[i] <= j < bound_max[i]``, its own prompt. They go to the kernel's sequence-packing inputs as
    ``[Nh, T, 1]`` int32.
    Returns ``[Nh, T, d]`` in q's dtype.
    """
    tp_k = _TP_K if tp_k is None else tp_k
    if scale != 1.0:
        q = (
            q * scale
        )  # the kernel's SWA / prefix paths need scale 1.0 (as in the plugin wrapper)

    def k_layout(t):
        return t if tp_k else t.transpose(1, 2)

    kwargs = dict(
        q=q,
        k=k_layout(k),
        v=v,
        scale=1.0,
        causal_mask=True,
        sliding_window=int(sliding_window or 0),
        tp_q=True,
        tp_k=tp_k,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=torch.float32,
    )
    if bound_min is not None:
        if k_prior is not None:
            raise ValueError(
                "packed prefill bounds do not combine with a prior (the kernel refuses both)"
            )
        nh, tokens = q.shape[0], q.shape[1]

        def per_head(b):
            return (
                b.reshape(1, tokens, 1)
                .to(torch.int32)
                .expand(nh, tokens, 1)
                .contiguous()
            )

        kwargs.update(bound_min=per_head(bound_min), bound_max=per_head(bound_max))
    if k_prior is not None:
        kwargs.update(
            k_prior=k_layout(k_prior),
            v_prior=v_prior,
            prior_used_len=prior_used_len,
        )
    return launch(**kwargs)
