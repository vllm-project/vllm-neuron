# SPDX-License-Identifier: Apache-2.0
"""``attention_decode`` with a per-token query scale (Llama 4 attention temperature).

:func:`attention_decode_qscale` calls the unchanged ``vllm_neuron.functional.attention_decode`` and, for the
duration of that call, swaps two names in its module:

* the NKI entry point, for one that forwards ``q_scale`` to the vendored ``attention_block_tkg``
  (:mod:`.attention_block_tkg_qscale`), and
* the torch fallback's RoPE, for one that multiplies Q by ``q_scale`` after RoPE (CPU mode, unsupported shapes).

Both apply the scale after RoPE, as Hugging Face Ministral 3 does. The swap happens at trace time, so the
compiled graph holds the scaled kernel call. Attention DP and decode context parallelism are not supported with
``q_scale`` (the kernel asserts it; :func:`attention_decode_qscale` raises first).
"""


import contextlib
from typing import Optional

import nki
import torch
from torch import Tensor

import vllm_neuron.functional.attention.attention_decode as _ad
from vllm_neuron.functional.attention.attention_decode import _maybe_build_sbm
from nkilib.core.utils.common_types import QuantizationType

from .attention_block_tkg_qscale import attention_block_tkg as _vendored_attention_block_tkg


@nki.jit
def _attention_block_tkg_qscale_kernel(
    # -- input
    X: Tensor,
    X_hidden_dim_actual: int = None,
    # -- rmsnorm X
    rmsnorm_X_enabled: bool = False,
    rmsnorm_X_eps: Optional[float] = None,
    rmsnorm_X_gamma: Tensor = None,
    # -- qkv projections
    W_qkv: Tensor = None,
    bias_qkv: Tensor = None,
    quantization_type_qkv: QuantizationType = QuantizationType.NONE,
    weight_dequant_scale_qkv: torch.Tensor = None,
    input_dequant_scale_qkv: torch.Tensor = None,
    # -- Q/K processing: pre-RoPE RMSNorm
    rmsnorm_QK_pre_rope_enabled: bool = False,
    rmsnorm_QK_pre_rope_eps: float = 1e-6,
    rmsnorm_QK_pre_rope_W_Q: Tensor = None,
    rmsnorm_QK_pre_rope_W_K: Tensor = None,
    # -- Q/K processing: RoPE
    cos: Optional[Tensor] = None,
    sin: Optional[Tensor] = None,
    rope_contiguous_layout: bool = True,
    # -- Q/K processing: post-RoPE RMSNorm
    rmsnorm_QK_post_rope_enabled: bool = False,
    rmsnorm_QK_post_rope_eps: float = 1e-6,
    rmsnorm_QK_post_rope_W_Q: Tensor = None,
    rmsnorm_QK_post_rope_W_K: Tensor = None,
    # -- attention
    K_cache_transposed: bool = False,
    active_blocks_table: Tensor = None,
    K_cache: Tensor = None,
    V_cache: Tensor = None,
    attention_mask: Tensor = None,
    sink: Tensor = None,
    softmax_scale: float = None,
    # -- in-kernel mask generation (when pos_ids is provided, the kernel
    #    generates the prior causal/SWA mask on-chip from pos_ids and
    #    attention_mask carries only the active-only portion)
    pos_ids: Tensor = None,
    swa_start_pos_ids: Tensor = None,
    # -- KV cache update
    update_cache: bool = False,
    kv_cache_update_idx: Tensor = None,
    k_scale: Tensor = None,
    v_scale: Tensor = None,
    # -- packed FP8 K cache layout
    fp8_packed: bool = False,
    # -- output projection
    W_out: Tensor = None,
    bias_out: Tensor = None,
    quantization_type_out: QuantizationType = QuantizationType.NONE,
    weight_dequant_scale_out: Tensor = None,
    input_dequant_scale_out: Tensor = None,
    transposed_out: bool = False,
    # -- output control
    out_in_sb: bool = False,
    skip_attention: bool = False,
    # -- STATIC_MX layout flag
    is_h_transposed_by_4: bool = False,
    # -- sbm
    sbm_lower_bound: int = None,
    sbm_upper_bound: int = None,
    sbm_use_auto_alloc: bool = True,
    sbm_default_stack_alloc: bool = True,
    # -- LoRA (Multi-LoRA serving)
    lora_qkv_A: Tensor = None,
    lora_k_A: Tensor = None,
    lora_v_A: Tensor = None,
    lora_qkv_B: Tensor = None,
    lora_o_A: Tensor = None,
    lora_o_B: Tensor = None,
    adapter_ids: Tensor = None,
    # -- per-token query scale [B, S_tkg] float32
    q_scale: Tensor = None,
):
    """
    Torch-friendly @nki.jit wrapper that reconstructs NKI-specific objects
    (SbufManager, QuantizationType) from plain scalar / tensor args and
    delegates to the library attention_block_tkg kernel.
    """

    sbm = _maybe_build_sbm(
        sbm_lower_bound, sbm_upper_bound, sbm_use_auto_alloc, sbm_default_stack_alloc
    )

    # Pass the LoRA arguments only when LoRA is in use, so that the base model
    # also runs with an nkilib build whose kernel has no LoRA parameters.
    _lora_active = any(
        _t is not None
        for _t in (lora_qkv_A, lora_k_A, lora_v_A, lora_qkv_B, lora_o_A, lora_o_B)
    )
    _lora_kwargs = (
        dict(
            lora_qkv_A=lora_qkv_A,
            lora_k_A=lora_k_A,
            lora_v_A=lora_v_A,
            lora_qkv_B=lora_qkv_B,
            lora_o_A=lora_o_A,
            lora_o_B=lora_o_B,
            adapter_ids=adapter_ids,
        )
        if _lora_active
        else {}
    )
    # Forward to the library kernel (no kv_heads argument — see the module header).
    return _vendored_attention_block_tkg(
        X=X,
        X_hidden_dim_actual=X_hidden_dim_actual,
        rmsnorm_X_enabled=rmsnorm_X_enabled,
        rmsnorm_X_eps=rmsnorm_X_eps,
        rmsnorm_X_gamma=rmsnorm_X_gamma,
        W_qkv=W_qkv,
        bias_qkv=bias_qkv,
        quantization_type_qkv=quantization_type_qkv,
        weight_dequant_scale_qkv=weight_dequant_scale_qkv,
        input_dequant_scale_qkv=input_dequant_scale_qkv,
        rmsnorm_QK_pre_rope_enabled=rmsnorm_QK_pre_rope_enabled,
        rmsnorm_QK_pre_rope_eps=rmsnorm_QK_pre_rope_eps,
        rmsnorm_QK_pre_rope_W_Q=rmsnorm_QK_pre_rope_W_Q,
        rmsnorm_QK_pre_rope_W_K=rmsnorm_QK_pre_rope_W_K,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=rope_contiguous_layout,
        rmsnorm_QK_post_rope_enabled=rmsnorm_QK_post_rope_enabled,
        rmsnorm_QK_post_rope_eps=rmsnorm_QK_post_rope_eps,
        rmsnorm_QK_post_rope_W_Q=rmsnorm_QK_post_rope_W_Q,
        rmsnorm_QK_post_rope_W_K=rmsnorm_QK_post_rope_W_K,
        K_cache_transposed=K_cache_transposed,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=sink,
        softmax_scale=softmax_scale,
        update_cache=update_cache,
        kv_cache_update_idx=kv_cache_update_idx,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_packed=fp8_packed,
        W_out=W_out,
        bias_out=bias_out,
        quantization_type_out=quantization_type_out,
        weight_dequant_scale_out=weight_dequant_scale_out,
        input_dequant_scale_out=input_dequant_scale_out,
        transposed_out=transposed_out,
        out_in_sb=out_in_sb,
        sbm=sbm,
        skip_attention=skip_attention,
        is_h_transposed_by_4=is_h_transposed_by_4,
        KVDP=1,
        KVDP_replica_group=None,
        pos_ids=pos_ids,
        swa_start_pos_ids=swa_start_pos_ids,
        S_ctx=None,
        q_scale=q_scale,
        **_lora_kwargs,
    )


class _QScaleCaller:
    """``wrap_nki(kernel)[lnc](...)`` stand-in that adds ``q_scale`` to the kernel call."""

    def __init__(self, caller, q_scale: Tensor):
        self._caller = caller
        self._q_scale = q_scale

    def __getitem__(self, lnc):
        inner = self._caller[lnc]

        def call(*args, **kwargs):
            return inner(*args, q_scale=self._q_scale, **kwargs)

        return call


@contextlib.contextmanager
def _scaled_dispatch(q_scale: Tensor):
    real_wrap = _ad.wrap_nki
    real_entry = _ad._torch_compatible_attention_block_tkg_kernel
    real_rope = _ad._torch_apply_rope

    def wrap_nki(kernel, **kw):
        if kernel is real_entry:
            return _QScaleCaller(real_wrap(_attention_block_tkg_qscale_kernel, **kw), q_scale)
        if kernel is _ad._torch_compatible_attention_block_tkg_kernel_dcp:
            raise NotImplementedError("Ministral 3: q_scale is not supported with decode context parallelism")
        return real_wrap(kernel, **kw)

    def apply_rope(q, k, cos, sin, contiguous):
        q, k = real_rope(q, k, cos, sin, contiguous)
        b, _, s, _ = q.shape  # [B, q_heads, S_tkg, d_head]
        return q * q_scale.to(q.dtype).view(b, 1, s, 1), k

    _ad.wrap_nki, _ad._torch_apply_rope = wrap_nki, apply_rope
    try:
        yield
    finally:
        _ad.wrap_nki, _ad._torch_apply_rope = real_wrap, real_rope


def attention_decode_qscale(*args, q_scale: Optional[Tensor] = None, **kwargs):
    """``vllm_neuron.functional.attention_decode`` plus ``q_scale`` [B, S_tkg] (float32, applied after RoPE)."""
    if q_scale is None:
        return _ad.attention_decode(*args, **kwargs)
    if kwargs.get("attention_dp", 1) > 1 or kwargs.get("dcp_size", 1) > 1:
        raise NotImplementedError("Ministral 3: q_scale is not supported with attention DP or DCP")
    X = kwargs.get("X", args[0] if args else None)
    q_scale = q_scale.to(torch.float32).reshape(X.shape[0], X.shape[1])
    with _scaled_dispatch(q_scale):
        return _ad.attention_decode(*args, **kwargs)
