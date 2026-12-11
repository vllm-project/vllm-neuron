# SPDX-License-Identifier: Apache-2.0
"""Head_dim-256 decode attention through the vendored nkilib kernel (``nkilib_d256``).

Status: sketch; not called by ``model.py``. The fused kernel has no V-norm, so the model uses ``swa_decode.py``
(attention only, on precomputed Q/K/V) instead.
The kernel itself is checked against a NumPy reference on the NKI simulator in
``test/unit/test_d256_kernels_sim.py``. Nothing here has run on hardware.

Why a separate wrapper: ``vllm_neuron.functional.attention.attention_decode`` binds the installed
``nkilib.experimental.transformer.attention_block_tkg`` at import, so it cannot reach the vendored copy (and must
not be monkeypatched). This module mirrors its torch-compatible ``@nki.jit`` entry point
(``_torch_compatible_attention_block_tkg_kernel``) for the subset Gemma 4 uses, and reuses the plugin's public
helpers for the mask and the per-head KV mapping.

Gemma 4 notes for the caller:
- ``softmax_scale=1.0`` (QK-norm, no 1/sqrt(d) scaling) must be passed explicitly; the kernel default is d**-0.5.
- The kernel has no V-norm. Gemma 4 applies a scale-free RMSNorm to V, so the fused QKV path is only usable if
  the V-norm is moved elsewhere (it cannot be folded into W_qkv). Until then the caller computes Q/K/V in torch
  and uses the kernel's attention over the cache only (see the open issues in the Task 034 notes).
- Mask: either ``pos_ids`` + ``swa_start_pos_ids`` in frame coordinates (absolute position -
  ``swa_kv_pos_offset``; nkilib 2.34 then appends the active KV as its own tile), or one external mask from
  ``gen_attention_decode_mask(..., kv_heads=kv_heads)`` with the active token in the frame tail. Never both.
- LNC2 with a small (s_prior-sharded) batch needs a frame that splits into 128-multiples per core: the runner's
  1152-token SWA frame (36 blocks of 32) does not; 1280 does.
"""

from typing import Optional

import torch

import nki

from nkilib.core.utils.common_types import QuantizationType

from .nkilib_d256.attention_block_tkg import (
    SUPPORTS_D256_BLOCK_KV_UPDATE,
    SUPPORTS_D256_OUT_PROJ,
    attention_block_tkg as _d256_attention_block_tkg,
)

__all__ = [
    "SUPPORTS_D256_BLOCK_KV_UPDATE",
    "SUPPORTS_D256_OUT_PROJ",
    "d256_attention_decode",
]


@nki.jit
def _torch_compatible_d256_kernel(
    X,
    W_qkv=None,
    rmsnorm_QK_pre_rope_enabled: bool = False,
    rmsnorm_QK_pre_rope_eps: float = 1e-6,
    rmsnorm_QK_pre_rope_W_Q=None,
    rmsnorm_QK_pre_rope_W_K=None,
    cos=None,
    sin=None,
    active_blocks_table=None,
    K_cache=None,
    V_cache=None,
    attention_mask=None,
    softmax_scale: float = 1.0,
    pos_ids=None,
    swa_start_pos_ids=None,
    update_cache: bool = False,
    kv_cache_update_idx=None,
    W_out=None,
):
    """Plain-argument entry point (no NKI objects), forwarding by keyword to the vendored kernel."""
    return _d256_attention_block_tkg(
        X=X,
        X_hidden_dim_actual=None,
        rmsnorm_X_enabled=False,
        rmsnorm_X_eps=None,
        rmsnorm_X_gamma=None,
        W_qkv=W_qkv,
        bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=rmsnorm_QK_pre_rope_enabled,
        rmsnorm_QK_pre_rope_eps=rmsnorm_QK_pre_rope_eps,
        rmsnorm_QK_pre_rope_W_Q=rmsnorm_QK_pre_rope_W_Q,
        rmsnorm_QK_pre_rope_W_K=rmsnorm_QK_pre_rope_W_K,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=1e-6,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=None,
        update_cache=update_cache,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        softmax_scale=softmax_scale,
        pos_ids=pos_ids,
        swa_start_pos_ids=swa_start_pos_ids,
    )


def d256_attention_decode(
    X: torch.Tensor,
    W_qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    block_table: torch.Tensor,
    K_cache: torch.Tensor,
    V_cache: torch.Tensor,
    *,
    eps: float,
    softmax_scale: float = 1.0,
    attention_mask: Optional[torch.Tensor] = None,
    pos_ids: Optional[torch.Tensor] = None,
    swa_start_pos_ids: Optional[torch.Tensor] = None,
    update_cache: bool = False,
    slot_mapping: Optional[torch.Tensor] = None,
    W_out: Optional[torch.Tensor] = None,
):
    """One decode step of a head_dim-256 layer on the vendored kernel.

    Args:
        X: [B, 1, H] hidden states (bf16).
        W_qkv: [H, d * (q_heads + 2 * kv_heads)] fused QKV weight of this rank.
        q_norm_w, k_norm_w: [1, d] QK-norm weights (applied before RoPE).
        cos, sin: [d // 2, B, 1] RoPE tables (contiguous halves).
        block_table: [B, n_blocks] shared vLLM table (trimmed SWA frame); -1 = null block.
        K_cache, V_cache: [num_blocks, kv_heads, block_size, d].
        attention_mask / pos_ids + swa_start_pos_ids: see the module docstring (exactly one mode).
        update_cache: write the new K/V in the kernel (SUPPORTS_D256_BLOCK_KV_UPDATE); needs slot_mapping [B, 1].
        W_out: [q_heads * d, H] to fuse the output projection (SUPPORTS_D256_OUT_PROJ); None returns the
            attention output [B, q_heads, d, 1].

    Returns:
        The kernel's (out, K, V) tuple: K/V are the new rows, or the updated caches when update_cache=True.
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.model.kv_cache import (
        build_per_head_block_table,
        build_per_head_slot_mapping,
    )
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    assert (attention_mask is None) != (pos_ids is None), (
        "pass either attention_mask or pos_ids, not both"
    )
    kv_heads = V_cache.shape[1]
    per_head_table = build_per_head_block_table(block_table, kv_heads)
    kv_idx = None
    if update_cache:
        assert slot_mapping is not None
        kv_idx = build_per_head_slot_mapping(
            slot_mapping, V_cache.shape[-2], kv_heads, X.shape[0]
        )
    if pos_ids is not None:
        # With pos_ids the kernel builds the prior mask; attention_mask carries only the active part
        # [S_tkg, B, q_heads, S_tkg].
        q_heads = W_qkv.shape[1] // V_cache.shape[-1] - 2 * kv_heads
        attention_mask = torch.ones(
            1, X.shape[0], q_heads, 1, dtype=torch.uint8, device=X.device
        )
    return wrap_nki(_torch_compatible_d256_kernel)[get_logical_nc_config()](
        X,
        W_qkv=W_qkv,
        rmsnorm_QK_pre_rope_enabled=True,
        rmsnorm_QK_pre_rope_eps=eps,
        rmsnorm_QK_pre_rope_W_Q=q_norm_w,
        rmsnorm_QK_pre_rope_W_K=k_norm_w,
        cos=cos,
        sin=sin,
        active_blocks_table=per_head_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        pos_ids=pos_ids,
        swa_start_pos_ids=swa_start_pos_ids,
        update_cache=update_cache,
        kv_cache_update_idx=kv_idx,
        W_out=W_out,
    )
