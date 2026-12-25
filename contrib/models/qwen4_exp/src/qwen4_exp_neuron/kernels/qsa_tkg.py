# SPDX-License-Identifier: Apache-2.0
"""NKI wrapper that runs the public nkilib ``attention_tkg`` (block KV) on the QSA decode selection
(``../qsa_decode_tkg.py``, ``../qsa_verify_tkg.py``).

The QSA decode selects 513 four-token blocks per sequence (512 top-k + the open block). The cache
``[num_vllm_blocks, 1, 512, 256]`` is viewed as a pool of four-token blocks ``[num_vllm_blocks * 128, 4, 256]``
and the selection is passed as ``active_blocks_table`` (pool indices, -1 = skipped).

Inputs (HBM):
  q          [d, B * H]  bf16, already scaled by d**-0.5 (index b * H + h), s_active = 1
  k_active   [d, B]      bf16, this step's key
  v_active   [B, 1, 1, d] bf16, this step's value
  k_prior    [NPOOL, BL, d] bf16  (the four-token-block view of the cache)
  v_prior    [NPOOL, BL, d] bf16
  mask       [M * BL, B, H, 1] uint8, the kernel's shuffled block-KV layout; the last slot is the active token
  table      [B, M] int32
Output: [B, H, d, 1] bf16.

The kernel moves q and k_active into the d-tiled SBUF layout ``[128, n_d_tiles * N]`` (d tile outermost on the
free axis), as ``contrib/models/glm4_moe_lite/src/kernels/block_kv_decode_attention.py`` does with transposes.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.attention.attention_tkg import attention_tkg
from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.logging import get_logger

P_MAX = 128


@nki.jit
def qsa_attn_tkg(q, k_active, v_active, k_prior, v_prior, mask, table):
    d_head, bh = q.shape
    _, batch = k_active.shape
    _, block_len, _ = k_prior.shape
    _, n_tbl = table.shape
    n_heads = bh // batch
    s_prior = n_tbl * block_len
    d_tile = P_MAX
    n_d = d_head // d_tile

    sbm = create_auto_alloc_manager(logger=get_logger("qsa-attn-tkg"))
    sbm.open_scope(name="qsa-attn-tkg-scope")
    q_sb = sbm.alloc_stack((d_tile, n_d * bh), dtype=q.dtype, buffer=nl.sbuf)
    k_sb = sbm.alloc_stack((d_tile, n_d * batch), dtype=k_active.dtype, buffer=nl.sbuf)
    for i in range(n_d):
        nisa.dma_copy(dst=q_sb[0:d_tile, i * bh : (i + 1) * bh], src=q[i * d_tile : (i + 1) * d_tile, 0:bh])
        nisa.dma_copy(dst=k_sb[0:d_tile, i * batch : (i + 1) * batch],
                      src=k_active[i * d_tile : (i + 1) * d_tile, 0:batch])

    out = nl.ndarray((batch, n_heads, d_head, 1), dtype=q.dtype, buffer=nl.shared_hbm)
    cfg = AttnTKGConfig(
        bs=batch,
        q_head=n_heads,
        s_active=1,
        curr_sprior=s_prior,
        full_sprior=s_prior,
        d_head=d_head,
        block_len=block_len,
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=False,
        fuse_rope=False,
        use_gpsimd_sb2sb=True,
        qk_in_sb=True,
        k_out_in_sb=False,
        out_in_sb=False,
        enable_fa_s_prior_tiling=True,
        fp8_packed=False,
    )
    attention_tkg(
        q=q_sb,
        k_active=k_sb,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=mask,
        out=out,
        cfg=cfg,
        sbm=sbm,
        active_blocks_table=table,
    )
    sbm.close_scope()
    return out
