# SPDX-License-Identifier: Apache-2.0
"""Functional wrapper for the fused EAGLE3 draft decode kernel.

``eagle3_draft_decode_kernel`` runs the whole EAGLE3 draft step of one decode step in
one NEFF. It folds the ``fc`` projection of the target's aux hidden states, then runs
the draft decoder layer once for each draft pass: pass 0 on every token of the step,
then ``n_rec`` recurrent passes of one token for each sequence. Each pass fuses the
embedding gather, the two EAGLE3 input norms, attention, the dense SwiGLU MLP, both
all-reduces and the sampling tail (final norm, lm_head and a cross-rank argmax).

The draft head for GPT-OSS-120B has ONE layer and a DENSE MLP, so this kernel has no
experts, no router, no expert parallelism, no sliding window, and no MXFP4.

This is a DECODE-ONLY, TRN3, LNC=1 kernel. There is no torch fallback in this module.
The caller keeps the torch draft for the case where
:func:`eagle3_draft_decode_reject_reason` gives a reason.

Example:
    >>> reason = eagle3_draft_decode_reject_reason(
    ...     probe=aux0, tp_size=8, B_attn=8, S_tkg=4, n_rec=2, lm_head_dp_size=16,
    ...     hidden=3072, hidden_actual=2880, head_dim=64, q_heads_per_rank=8,
    ...     kv_heads_per_rank=1)
    >>> if reason is None:
    ...     drafts = eagle3_draft_decode(aux0=aux0, fc_weight=w_fc, ...)
"""

import inspect
import logging
from typing import Any

from torch import Tensor

from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

# The draft kernel is in nkilib.models.gpt_oss.draft_giga_kernel. It is present only
# when the kernel library that has it is installed. Guard the import, so this module
# stays importable on a plain CPU host. Keep the error: a host that selects the kernel
# and cannot import it must fail with the cause (see require_eagle3_draft_kernel).
# The bottom of this module checks the kernel signature and wraps the kernel.
try:
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.models.gpt_oss.draft_giga_kernel.experimental.gpt_oss.draft_decode_layer import (  # noqa: E501
        eagle3_draft_decode_kernel as _eagle3_draft_decode_kernel,
    )

    _KERNEL_IMPORT_ERROR: Exception | None = None
except Exception as e:  # pragma: no cover - import availability is env-dependent
    _eagle3_draft_decode_kernel = None
    _KERNEL_IMPORT_ERROR = e
    logger.debug("[draft_gk] eagle3_draft_decode_kernel import failed: %r", e)
_wrapped_eagle3_draft_decode: Any = None

# The golden test of the kernel covers this geometry only. Each value is checked, so
# an unsupported caller takes the torch path. Widen a value only after the golden test
# covers it.
_SUPPORTED_HIDDEN = 3072
_SUPPORTED_HIDDEN_ACTUAL = 2880
_SUPPORTED_HEAD_DIM = 64
# nl.tile_size.pmax. Above it, the QKV dispatch needs the prefill kernel, which the
# decode-only kernel package does not have.
_MAX_B_TIMES_S = 128
# The same dispatch threshold, on the sequence axis alone.
_MAX_S_TKG = 96
# The fused tail scores B_attn rows for each lm_head DP rank in one partition tile.
_MAX_TAIL_ROWS = 128


def require_eagle3_draft_kernel() -> None:
    """Raise when the fused draft kernel is unavailable.

    Call it at model construction when ``VLLM_NEURON_DRAFT_GIGA_KERNEL`` selects the
    kernel on a host that can run NKI kernels. The error then comes before the first
    trace. :func:`eagle3_draft_decode` raises the same error.

    Raises:
        RuntimeError: The kernel import failed, or the installed kernel has another
            signature. The import error is the cause.

    Example:
        >>> require_eagle3_draft_kernel()  # no error on a host with the kernel
    """
    _kernel_caller()


def _kernel_caller() -> Any:
    """Give the wrapped kernel, or raise when the kernel is unavailable."""
    if _wrapped_eagle3_draft_decode is not None:
        return _wrapped_eagle3_draft_decode
    raise RuntimeError(
        "VLLM_NEURON_DRAFT_GIGA_KERNEL=1 selects the fused EAGLE3 draft kernel, but "
        "the kernel from nkilib.models.gpt_oss.draft_giga_kernel is unavailable: "
        f"{_KERNEL_IMPORT_ERROR!r}. Install the draft_giga_kernel package that has "
        "this eagle3_draft_decode_kernel signature, or set "
        "VLLM_NEURON_DRAFT_GIGA_KERNEL=0 to use the torch draft."
    ) from _KERNEL_IMPORT_ERROR


def eagle3_draft_decode_reject_reason(
    *,
    probe: Tensor,
    tp_size: int,
    B_attn: int,
    S_tkg: int,
    n_rec: int,
    lm_head_dp_size: int,
    hidden: int,
    hidden_actual: int,
    head_dim: int,
    q_heads_per_rank: int,
    kv_heads_per_rank: int,
) -> str | None:
    """Give the reason that the draft kernel cannot run, or ``None`` when it can.

    The reason is a short string for the log. Take the torch path when it is not
    ``None``. This function does not check ``VLLM_NEURON_DRAFT_GIGA_KERNEL`` or the
    kernel import. When the kernel is selected and its import failed,
    :func:`eagle3_draft_decode` raises with the cause.

    Args:
        probe: Any tensor of the draft layer. It selects the device.
        tp_size: The size of the draft tensor-parallel group.
        B_attn: The number of sequences for each replica.
        S_tkg: The number of query tokens for each sequence in pass 0.
        n_rec: The number of recurrent passes after pass 0.
        lm_head_dp_size: The lm_head data-parallel degree.
        hidden: The padded hidden size.
        hidden_actual: The real hidden size.
        head_dim: The attention head dimension.
        q_heads_per_rank: The number of query heads for each rank.
        kv_heads_per_rank: The number of key/value heads for each rank.

    Returns:
        The reason string, or ``None`` when the kernel can run.

    Example:
        >>> eagle3_draft_decode_reject_reason(
        ...     probe=t, tp_size=8, B_attn=8, S_tkg=4, n_rec=2, lm_head_dp_size=16,
        ...     hidden=3072, hidden_actual=2880, head_dim=64, q_heads_per_rank=8,
        ...     kv_heads_per_rank=1)
        None
    """
    # The kernel declares LNC=1.
    if not can_run_kernel(probe, is_lnc1_kernel=True):
        return "kernels-unavailable"
    if n_rec < 1:
        return f"n-rec-{n_rec}-unsupported-expected-at-least-1"
    # A rank that owns more than one KV head sends the attention block down its
    # kv-head folding path. The golden test does not cover that path.
    if kv_heads_per_rank != 1:
        return f"kv-heads-per-rank-{kv_heads_per_rank}-unsupported-expected-1"
    if hidden != _SUPPORTED_HIDDEN or hidden_actual != _SUPPORTED_HIDDEN_ACTUAL:
        return (
            f"hidden-{hidden}-{hidden_actual}-unsupported-expected-"
            f"{_SUPPORTED_HIDDEN}-{_SUPPORTED_HIDDEN_ACTUAL}"
        )
    if hidden % tp_size != 0:
        return f"hidden-{hidden}-not-divisible-by-tp-{tp_size}"
    if head_dim != _SUPPORTED_HEAD_DIM:
        return f"head-dim-{head_dim}-unsupported-expected-{_SUPPORTED_HEAD_DIM}"
    if S_tkg == 1:
        # A verify step with one token for each row: a row within K + 1 tokens of
        # max_model_len. The kernel compiles at this shape, but no device test checked
        # its drafts there. That draft graph takes the torch draft.
        return "s-tkg-1-unsupported"
    if B_attn * S_tkg > _MAX_B_TIMES_S:
        return f"b-times-s-{B_attn * S_tkg}-over-{_MAX_B_TIMES_S}"
    if S_tkg > _MAX_S_TKG:
        return f"s-tkg-{S_tkg}-over-{_MAX_S_TKG}"
    if B_attn * lm_head_dp_size > _MAX_TAIL_ROWS:
        return f"tail-rows-{B_attn * lm_head_dp_size}-over-{_MAX_TAIL_ROWS}"
    # B_attn * S_tkg needs no divisibility by tp_size. Every rank holds every token,
    # because both collectives are all-reduces.
    return None


def _mesh(groups) -> tuple[tuple[int, ...], ...]:
    """Give a rank mesh as a tuple of tuples of Python ints.

    The kernel builds its ReplicaGroups from the mesh at trace time. A ReplicaGroup
    cannot go to the compile workers or through the HOP boundary.

    Example:
        >>> _mesh([[0, 1], [2, 3]])
        ((0, 1), (2, 3))
    """
    return tuple(tuple(int(r) for r in g) for g in groups)


def eagle3_draft_decode(
    *,
    aux0: Tensor,
    fc_weight: Tensor,
    fc_norm_weight: Tensor,
    fc_norm_mask: Tensor,
    input_ids0: Tensor,
    embed_weight: Tensor,
    vocab_bounds: Tensor,
    input_norm_weight: Tensor,
    hidden_norm_weight: Tensor,
    W_qkv: Tensor,
    W_out: Tensor,
    K_cache: Tensor,
    V_cache: Tensor,
    active_blocks_table: Tensor,
    cos0: Tensor,
    sin0: Tensor,
    attention_mask0: Tensor,
    kv_cache_update_idx0: Tensor,
    pos_ids0: Tensor,
    cos_r: Tensor,
    sin_r: Tensor,
    attention_mask_r: Tensor,
    kv_cache_update_idx_r: Tensor,
    pos_ids_r: Tensor,
    post_attn_layernorm_weight: Tensor,
    gate_proj_weight: Tensor,
    up_proj_weight: Tensor,
    down_proj_weight: Tensor,
    final_norm_weight: Tensor,
    lm_head_weight: Tensor,
    tail_row_idx: Tensor,
    d2t_table: Tensor,
    dp_row_offset: Tensor,
    tp_replica_ranks,
    embed_replica_ranks,
    lm_head_replica_ranks,
    lm_head_dp_replica_ranks,
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> Tensor:
    """Run the whole EAGLE3 draft decode step, ``1 + n_rec`` passes, in one kernel.

    The arguments have the names and the meaning of the arguments of
    ``eagle3_draft_decode_kernel``. The V2 draft graph has no bonus ids, so the
    kernel gets ``bonus_ids=None``. The step layout comes from the tensor shapes:
    ``B_attn`` and ``S_tkg`` from ``kv_cache_update_idx0``, ``n_rec`` from
    ``kv_cache_update_idx_r``, and the number of aux hidden states from ``aux0``.

    The contract items that the caller must supply:

    - ``eps`` is the model's raw RMSNorm epsilon. The kernel gives
      ``eps * hidden_actual / H`` to the two norms that divide by the padded width.
    - ``post_attn_layernorm_weight`` is pre-scaled by ``sqrt(hidden_actual / H)``.
      ``final_norm_weight`` can be the checkpoint gamma or the gamma with the same
      pre-scale. A positive scale of the final norm does not change the argmax.
    - ``fc_norm_mask`` is uint8 ``[1, n_aux * H]``, 1 on a real column.
    - With an fp8 KV cache, ``softmax_scale`` is divided by ``k_scale`` and ``W_out``
      is divided by ``v_scale``.

    The kernel writes ``K_cache`` and ``V_cache`` in place and returns them after the
    ids. This function drops them from its result, as the target giga-kernel call
    does. The HOP keeps the write to the caches.

    Args:
        aux0: ``[B_attn * S_tkg, n_aux * H]`` the target's aux hidden states.
        fc_weight: ``[n_aux * H, H / tp]`` this rank's column shard of ``fc``.
        fc_norm_weight: ``[1, n_aux * H]`` gamma of the fc input norm.
        fc_norm_mask: ``[1, n_aux * H]`` uint8 mask of the real columns.
        input_ids0: ``[B_attn * S_tkg]`` int32 target-vocabulary ids of pass 0.
        embed_weight: ``[vocab / embed_tp, H]`` embedding shard.
        vocab_bounds: ``[2]`` int32 ``[start, end)`` of the embedding shard.
        input_norm_weight: ``[1, H]`` gamma of the embedding-half input norm.
        hidden_norm_weight: ``[1, H]`` gamma of the target-hidden-half input norm.
        W_qkv: ``[2H, head_dim * (q_heads + 2 * kv_heads)]`` QKV weight shard.
        W_out: ``[q_heads * head_dim, H]`` output-projection weight shard.
        K_cache: The paged key cache. The kernel writes it in place.
        V_cache: The paged value cache. The kernel writes it in place.
        active_blocks_table: ``[B_attn, max_blocks]`` block table.
        cos0: ``[head_dim // 2, B_attn, S_tkg]`` RoPE cosine table of pass 0.
        sin0: The RoPE sine table of pass 0, with the shape of ``cos0``.
        attention_mask0: ``[S_tkg, B_attn, q_heads, S_tkg]`` uint8 pass-0 mask.
        kv_cache_update_idx0: ``[B_attn, S_tkg]`` uint32 pass-0 write slots.
        pos_ids0: ``[B_attn, S_tkg]`` fp32 pass-0 positions.
        cos_r: ``[n_rec, head_dim // 2, B_attn, 1]`` recurrent RoPE cosine tables.
        sin_r: The recurrent RoPE sine tables, with the shape of ``cos_r``.
        attention_mask_r: ``[1, B_attn, q_heads, 1]`` uint8 recurrent mask.
        kv_cache_update_idx_r: ``[n_rec, B_attn, 1]`` uint32 recurrent write slots.
        pos_ids_r: ``[n_rec, B_attn, 1]`` fp32 recurrent positions.
        post_attn_layernorm_weight: ``[1, H]`` pre-scaled gamma of the MLP norm.
        gate_proj_weight: ``[H, I_local]`` MLP gate weight shard.
        up_proj_weight: ``[H, I_local]`` MLP up weight shard.
        down_proj_weight: ``[I_local, H]`` MLP down weight shard.
        final_norm_weight: ``[1, H]`` gamma of the final norm (see above).
        lm_head_weight: ``[H, V_local]`` lm_head shard of the draft vocabulary.
        tail_row_idx: ``[B_attn]`` int32 sampled row of each sequence in pass 0.
        d2t_table: ``[V_draft]`` int32 draft-to-target id map.
        dp_row_offset: ``[1]`` int32 lm_head DP rank times ``B_attn``.
        tp_replica_ranks: The TP mesh, as a sequence of rank sequences.
        embed_replica_ranks: The embedding group mesh.
        lm_head_replica_ranks: The lm_head group mesh (TP x lm_head DP ranks).
        lm_head_dp_replica_ranks: The lm_head DP column mesh, or ``()``.
        eps: The model's raw RMSNorm epsilon.
        hidden_actual: The real hidden width.
        softmax_scale: The attention softmax scale.
        k_scale: ``[1, 1]`` key scale tensor of an fp8 KV cache, in the dtype that
            the model keeps it in, or ``None``.
        v_scale: ``[1, 1]`` value scale tensor of an fp8 KV cache, in the dtype that
            the model keeps it in, or ``None``.

    Returns:
        ``[B_attn, 1 + n_rec]`` int32 draft ids in the target vocabulary.

    Raises:
        RuntimeError: The kernel is unavailable, or it returns an unexpected number
            of outputs.

    Example:
        >>> drafts = eagle3_draft_decode(aux0=aux0, fc_weight=w_fc, ...)
        >>> drafts.shape
        torch.Size([8, 3])
    """
    # Grid 1: the kernel runs at LNC=1.
    out = _kernel_caller()[1](
        aux0=aux0,
        fc_weight=fc_weight,
        fc_norm_weight=fc_norm_weight,
        fc_norm_mask=fc_norm_mask,
        input_ids0=input_ids0,
        embed_weight=embed_weight,
        vocab_bounds=vocab_bounds,
        input_norm_weight=input_norm_weight,
        hidden_norm_weight=hidden_norm_weight,
        W_qkv=W_qkv,
        W_out=W_out,
        K_cache=K_cache,
        V_cache=V_cache,
        active_blocks_table=active_blocks_table,
        cos0=cos0,
        sin0=sin0,
        attention_mask0=attention_mask0,
        kv_cache_update_idx0=kv_cache_update_idx0,
        pos_ids0=pos_ids0,
        cos_r=cos_r,
        sin_r=sin_r,
        attention_mask_r=attention_mask_r,
        kv_cache_update_idx_r=kv_cache_update_idx_r,
        pos_ids_r=pos_ids_r,
        post_attn_layernorm_weight=post_attn_layernorm_weight,
        gate_proj_weight=gate_proj_weight,
        up_proj_weight=up_proj_weight,
        down_proj_weight=down_proj_weight,
        final_norm_weight=final_norm_weight,
        lm_head_weight=lm_head_weight,
        tail_row_idx=tail_row_idx,
        d2t_table=d2t_table,
        dp_row_offset=dp_row_offset,
        tp_replica_ranks=_mesh(tp_replica_ranks),
        embed_replica_ranks=_mesh(embed_replica_ranks),
        lm_head_replica_ranks=_mesh(lm_head_replica_ranks),
        lm_head_dp_replica_ranks=_mesh(lm_head_dp_replica_ranks),
        eps=eps,
        hidden_actual=hidden_actual,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        bonus_ids=None,
    )
    # Without bonus ids the kernel returns the draft ids, then the K and V caches.
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        got = len(out) if isinstance(out, (tuple, list)) else 1
        raise RuntimeError(
            f"eagle3_draft_decode_kernel returned {got} outputs, expected 3 (the "
            "ids, then K_cache and V_cache). Use a kernel library that has this "
            "output contract."
        )
    return out[0]


def _signature_mismatch(kernel) -> ImportError | None:
    """Give an error when the kernel parameters differ from this wrapper's, else None.

    The wrapper passes every argument by name, so the parameter names must match. A
    kernel package of another version then fails here, and not with a missing
    argument in the trace. The wrapper passes ``bonus_ids`` itself.

    Example:
        >>> _signature_mismatch(_eagle3_draft_decode_kernel) is None
        True
    """
    want = [*inspect.signature(eagle3_draft_decode).parameters, "bonus_ids"]
    got = list(inspect.signature(getattr(kernel, "func", kernel)).parameters)
    if set(got) == set(want):
        return None
    missing = [n for n in want if n not in got]
    unexpected = [n for n in got if n not in want]
    return ImportError(
        "eagle3_draft_decode_kernel has the parameters of another kernel version. "
        f"Parameters that this plugin passes and the kernel lacks: {missing}. "
        f"Kernel parameters that this plugin does not pass: {unexpected}."
    )


if _eagle3_draft_decode_kernel is not None:
    _KERNEL_IMPORT_ERROR = _signature_mismatch(_eagle3_draft_decode_kernel)
    if _KERNEL_IMPORT_ERROR is None:
        # The kernel is an @nki.jit function. wrap_nki puts the keyword arguments in
        # the order of the kernel signature. LNC=1 gives a grid size of 1.
        _wrapped_eagle3_draft_decode = wrap_nki(_eagle3_draft_decode_kernel)
    else:
        logger.debug("[draft_gk] %s", _KERNEL_IMPORT_ERROR)
