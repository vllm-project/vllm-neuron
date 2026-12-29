# SPDX-License-Identifier: Apache-2.0
"""Torch-friendly ``@nki.jit`` entry for the vendored decode attention block.

A copy of vllm_neuron ``_torch_compatible_attention_block_tkg_kernel`` (0.32.0.1.3.0)
without the LoRA and SBUF-bound arguments, which the guarded config never sets. It
forwards to the vendored ``attention_block_tkg`` and adds ``batch_shard_sprior_max``.
"""

import nki
from nkilib.core.utils.common_types import QuantizationType

from .attention_block_tkg import attention_block_tkg


@nki.jit
def attention_block_tkg_bs(
    X,
    X_hidden_dim_actual: int = None,
    rmsnorm_X_enabled: bool = False,
    rmsnorm_X_eps: float = None,
    rmsnorm_X_gamma=None,
    W_qkv=None,
    cos=None,
    sin=None,
    rope_contiguous_layout: bool = True,
    active_blocks_table=None,
    K_cache=None,
    V_cache=None,
    attention_mask=None,
    softmax_scale: float = None,
    kv_cache_update_idx=None,
    W_out=None,
    batch_shard_sprior_max: int = 0,
    active_blocks_table_u32=None,
    keep_v_sbuf: bool = False,
):
    """Decode attention block (RMSNorm, QKV, RoPE, block-KV attention, cache update, O-proj).

    ``batch_shard_sprior_max`` > 0 makes LNC2 shard the folded batch instead of s_prior for
    curr_sprior <= batch_shard_sprior_max. 0 traces the stock nkilib decisions.
    ``active_blocks_table_u32`` (optional, batch-sharded path only) is the per-step gather table
    from ``mistral_neuron.attn_tkg_bs.build_kernel_block_table``.

    Returns:
        (output [B*S_tkg, H], K_cache, V_cache); the caches are written in place.
    """
    return attention_block_tkg(
        X=X,
        X_hidden_dim_actual=X_hidden_dim_actual,
        rmsnorm_X_enabled=rmsnorm_X_enabled,
        rmsnorm_X_eps=rmsnorm_X_eps,
        rmsnorm_X_gamma=rmsnorm_X_gamma,
        W_qkv=W_qkv,
        bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=False,
        rmsnorm_QK_pre_rope_eps=1e-6,
        rmsnorm_QK_pre_rope_W_Q=None,
        rmsnorm_QK_pre_rope_W_K=None,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=rope_contiguous_layout,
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
        softmax_scale=softmax_scale,
        update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx,
        k_scale=None,
        v_scale=None,
        fp8_packed=False,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        sbm=None,
        skip_attention=False,
        is_h_transposed_by_4=False,
        KVDP=1,
        KVDP_replica_group=None,
        pos_ids=None,
        swa_start_pos_ids=None,
        S_ctx=None,
        batch_shard_sprior_max=batch_shard_sprior_max,
        active_blocks_table_u32=active_blocks_table_u32,
        keep_v_sbuf=keep_v_sbuf,
    )
