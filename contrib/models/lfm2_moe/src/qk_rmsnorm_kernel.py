# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Q/K RMSNorm of the nkilib decode attention block for a head size below 128.

Adapted from ``_rms_norm_inplace`` in
``nkilib.experimental.transformer.attention_block_tkg`` (Neuron SDK 2.34).

The decode attention block that ``vllm_neuron.functional.attention_decode``
calls normalizes Q and K before RoPE with that nkilib function. The function
asserts a partition dimension of 128. A ``[d_head, BnS]`` tile with a head size
of 64 thus stops the kernel build with
``partition dim must be 128, got 64``. LFM2-8B-A1B has 32 heads of 64 with
QK-norm, so its decode attention needs a version that accepts a smaller
partition dimension.

:func:`rms_norm_inplace_small_d` normalizes a ``[d_head, BnS]`` tile for a
d_head below 128. For every other shape (d_head 128, and the d-tiled path of a
larger d_head) it calls the nkilib function, so those shapes keep the nkilib
code. :func:`enable_small_head_qk_rmsnorm` installs it in the nkilib module.
The model calls it when it builds an attention layer with a head size below
128. After the call, the only shapes that take a different code path are the
ones for which the nkilib function raises.
"""

import importlib

import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert

#: The nkilib module that holds the decode attention block and its Q/K RMSNorm.
ATTENTION_BLOCK_TKG_MODULE = "nkilib.experimental.transformer.attention_block_tkg"

# The nkilib function. Set by enable_small_head_qk_rmsnorm.
_nkilib_rms_norm_inplace = None


def rms_norm_inplace_small_d(x, eps, n_d_tiles=1, w=None, sbm=None):
    """RMS-normalize ``x`` in place over its partition dimension.

    Same contract as the nkilib ``_rms_norm_inplace``: ``x / sqrt(mean(x^2) +
    eps)``, scaled by ``w`` when given, computed in fp32 and written back in
    the dtype of ``x``.

    Args:
        x: ``[d_head, BnS]`` @ SBUF for ``n_d_tiles == 1``, or the
            ``[128, n_d_tiles * BnS]`` d-tiled layout. Modified in place.
        eps: Epsilon of the norm.
        n_d_tiles: Number of 128-wide d tiles (1 for d_head <= 128).
        w: Optional ``[d_head, 1]`` @ HBM gamma.
        sbm: SBUF manager of the kernel.
    """
    p_dim, total_free = x.shape
    if n_d_tiles != 1 or p_dim == nl.tile_size.pmax:
        _nkilib_rms_norm_inplace(x, eps, n_d_tiles=n_d_tiles, w=w, sbm=sbm)
    else:
        kernel_assert(
            p_dim < nl.tile_size.pmax,
            f"QK RMSNorm d_head {p_dim} is larger than {nl.tile_size.pmax}. "
            f"Use the d-tiled path for this d_head.",
        )
        # Sum x^2 across the d_head partitions with a [d, d] ones matmul.
        ones_sb = sbm.alloc_stack((p_dim, p_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(ones_sb, 1.0)
        eps_sb = sbm.alloc_stack((p_dim, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(eps_sb, eps)
        x_squared = sbm.alloc_stack(
            (p_dim, total_free), dtype=nl.float32, buffer=nl.sbuf
        )
        nisa.tensor_tensor(x_squared, x, x, nl.multiply)
        rsqrt_sb = sbm.alloc_stack(
            (p_dim, total_free), dtype=nl.float32, buffer=nl.sbuf
        )
        fmax = nl.tile_size.gemm_moving_fmax
        for t_start in range(0, total_free, fmax):
            t_size = min(fmax, total_free - t_start)
            psum_sb = nl.ndarray((p_dim, t_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                psum_sb,
                stationary=ones_sb,
                moving=x_squared[:, nl.ds(t_start, t_size)],
            )
            # rsqrt(sum(x^2) / d_head + eps)
            nisa.activation(
                dst=rsqrt_sb[:, nl.ds(t_start, t_size)],
                op=nl.rsqrt,
                data=psum_sb,
                bias=eps_sb,
                scale=1.0 / p_dim,
            )
        out_sb = sbm.alloc_stack((p_dim, total_free), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(out_sb, x, rsqrt_sb, nl.multiply)
        if w is not None:
            w_sb = sbm.alloc_stack((p_dim, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(w_sb, w.reshape((p_dim, 1)))
            nisa.tensor_scalar(dst=out_sb, data=out_sb, op0=nl.multiply, operand0=w_sb)
        nisa.tensor_copy(dst=x, src=out_sb)


def enable_small_head_qk_rmsnorm() -> None:
    """Install :func:`rms_norm_inplace_small_d` in the nkilib attention block.

    Safe to call more than once: a second call keeps the first installation.

    Example:
        >>> enable_small_head_qk_rmsnorm()  # doctest: +SKIP
    """
    global _nkilib_rms_norm_inplace
    module = importlib.import_module(ATTENTION_BLOCK_TKG_MODULE)
    current = module._rms_norm_inplace
    if current is rms_norm_inplace_small_d:
        return
    _nkilib_rms_norm_inplace = current
    module._rms_norm_inplace = rms_norm_inplace_small_d
