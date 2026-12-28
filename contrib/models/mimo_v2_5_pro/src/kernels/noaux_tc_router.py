# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Sigmoid router with a selection-only correction bias (``noaux_tc``) NKI kernel.

DeepSeek-V3-style and MiMo-V2 MoE layers select experts as follows::

    logits = x @ w                              # fp32
    scores = sigmoid(logits)
    idx    = topk(scores + correction_bias, k)  # the bias changes the selection only
    w_k    = scores[idx] / (sum(scores[idx]) + 1e-20) * routed_scaling_factor

The nkilib ``router_topk`` kernel adds its bias to the logits, so the bias also
changes the weights. This kernel keeps the bias out of the weights. It writes
the weights as a dense ``[T, E]`` affinity tensor (zero for the experts that a
token did not select), which is the layout that ``moe_cte`` and ``moe_tkg`` read.

The kernel supports ``n_group == 1`` and ``topk_group == 1`` only. Grouped
selection needs a group mask before the top-k step.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil, get_program_sharding_info

# Partition-dim tile height. The compiler needs Python ints for SBUF tile shapes.
P_MAX = 128

# One PSUM bank holds 2 KiB in each partition, that is 512 fp32 logits.
E_MAX = 512

# max8 and nc_find_index8 give 8 values in each partition.
TOPK_MAX = 8

# The weight stays in SBUF for all token tiles. Keep it below half of the
# SBUF partition, so the token tiles have space.
W_SBUF_BYTES_MAX = 96 * 1024

# Add this value to the denominator, as the reference implementation does.
RENORM_EPS = 1e-20


@nki.jit
def noaux_tc_router(
    x_t: nl.ndarray,
    router_w: nl.ndarray,
    correction_bias: nl.ndarray,
    top_k: int = 8,
    routed_scaling_factor: float = 1.0,
):
    """Compute the ``noaux_tc`` expert selection and the dense expert affinities.

    Dimensions:
        H: hidden size, a multiple of 128.
        T: number of tokens, any size. The kernel tiles T by 128 and divides
            the tiles between the programs of the launch grid.
        E: number of experts, from 8 to 512.

    Args:
        x_t: fp32 HBM tensor ``[H, T]``. It is the transposed router input.
        router_w: fp32 HBM tensor ``[H, E]``. It is the transposed router weight.
        correction_bias: fp32 HBM tensor ``[1, E]``. The kernel adds it to the
            scores for the top-k selection only.
        top_k: Number of experts for each token, from 1 to 8.
        routed_scaling_factor: Multiplier of the normalized weights.

    Returns:
        A tuple of two HBM tensors:
            - affinities: fp32 ``[T, E]``. The normalized and scaled weight of
              each selected expert. The other entries are zero.
            - expert_index: int32 ``[T, top_k]``. The selected expert ids, in
              descending order of ``scores + correction_bias``.

    Pseudocode:
        w_sb = load(router_w)                       # [128, H/128, E]
        for each token tile t:
            logits = sum_h1 matmul(x_t[:, h1, t], w_sb[:, h1, :])
            scores = sigmoid(logits)
            choice = scores + correction_bias
            idx = find_index8(choice, max8(choice))[:, :top_k]
            mask = one_hot(idx, E)
            weights = scores * mask
            weights *= routed_scaling_factor / (sum(weights) + 1e-20)
            store(affinities[t], weights)
            store(expert_index[t], idx)
    """
    hidden, num_tokens = x_t.shape
    w_hidden, num_experts = router_w.shape

    kernel_assert(
        hidden == w_hidden,
        f"Hidden size of x_t ({hidden}) and router_w ({w_hidden}) is different. "
        "Give x_t as [H, T] and router_w as [H, E].",
    )
    kernel_assert(
        hidden % P_MAX == 0,
        f"Hidden size ({hidden}) is not a multiple of {P_MAX}. Pad the hidden size.",
    )
    kernel_assert(
        TOPK_MAX <= num_experts <= E_MAX,
        f"Number of experts ({num_experts}) is outside [{TOPK_MAX}, {E_MAX}].",
    )
    kernel_assert(
        1 <= top_k <= TOPK_MAX,
        f"top_k ({top_k}) is outside [1, {TOPK_MAX}].",
    )
    kernel_assert(
        tuple(correction_bias.shape) == (1, num_experts),
        f"correction_bias shape {tuple(correction_bias.shape)} is not (1, {num_experts}).",
    )
    kernel_assert(
        x_t.dtype == nl.float32 and router_w.dtype == nl.float32,
        "x_t and router_w must be float32. The router selection needs fp32 logits.",
    )

    h1 = hidden // P_MAX
    kernel_assert(
        h1 * num_experts * 4 <= W_SBUF_BYTES_MAX,
        f"router_w needs {h1 * num_experts * 4} bytes in each SBUF partition. "
        f"The limit is {W_SBUF_BYTES_MAX}.",
    )

    affinities = nl.ndarray(
        (num_tokens, num_experts), dtype=nl.float32, buffer=nl.shared_hbm
    )
    expert_index = nl.ndarray((num_tokens, top_k), dtype=nl.int32, buffer=nl.shared_hbm)

    # Divide the token tiles between the programs. A program can get no tile
    # when the grid is larger than the number of tiles.
    _, n_prgs, prg_id = get_program_sharding_info()
    num_t_tiles = div_ceil(num_tokens, P_MAX)
    tiles_per_prg = div_ceil(num_t_tiles, n_prgs)
    tile_begin = min(prg_id * tiles_per_prg, num_t_tiles)
    tile_end = min(tile_begin + tiles_per_prg, num_t_tiles)

    # Use h = p * h1 + j for the contraction index. Then each partition reads
    # one contiguous block of rows from both HBM tensors.
    x_view = x_t.reshape((P_MAX, h1, num_tokens))
    w_sb = nl.ndarray((P_MAX, h1, num_experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=router_w.reshape((P_MAX, h1, num_experts)))

    # Put the correction bias in all partitions with a zero partition stride.
    bias_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=bias_sb,
        src=correction_bias.ap(pattern=[[0, P_MAX], [1, num_experts]], offset=0),
    )

    # Each row holds 0, 1, ..., E - 1. Compare it with an expert id to get a
    # one-hot row. This is the same method as in nkilib router_topk.
    expert_ids_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(
        dst=expert_ids_sb, pattern=[[1, num_experts]], offset=0, channel_multiplier=0
    )

    for tile_idx in nl.affine_range(tile_end - tile_begin):
        t_start = (tile_begin + tile_idx) * P_MAX
        t_size = min(P_MAX, num_tokens - t_start)

        x_sb = nl.ndarray((P_MAX, h1, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x_sb[0:P_MAX, 0:h1, 0:t_size],
            src=x_view[0:P_MAX, 0:h1, t_start : t_start + t_size],
        )

        # logits[t, e] = sum over h of x_t[h, t] * router_w[h, e].
        logits_psum = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.psum)
        for h_idx in nl.affine_range(h1):
            nisa.nc_matmul(
                dst=logits_psum[0:t_size, 0:num_experts],
                stationary=x_sb[0:P_MAX, h_idx, 0:t_size],
                moving=w_sb[0:P_MAX, h_idx, 0:num_experts],
                accumulate=(h_idx > 0),
            )

        scores_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=scores_sb[0:t_size, 0:num_experts],
            data=logits_psum[0:t_size, 0:num_experts],
            op=nl.sigmoid,
        )

        # The correction bias changes the selection only.
        choice_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=choice_sb[0:t_size, 0:num_experts],
            data1=scores_sb[0:t_size, 0:num_experts],
            data2=bias_sb[0:t_size, 0:num_experts],
            op=nl.add,
        )

        top8_sb = nl.ndarray((P_MAX, TOPK_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(
            dst=top8_sb[0:t_size, 0:TOPK_MAX], src=choice_sb[0:t_size, 0:num_experts]
        )
        index8_sb = nl.ndarray((P_MAX, TOPK_MAX), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(
            dst=index8_sb[0:t_size, 0:TOPK_MAX],
            data=choice_sb[0:t_size, 0:num_experts],
            vals=top8_sb[0:t_size, 0:TOPK_MAX],
        )

        # Make the one-hot mask of the top_k selected experts.
        index_f32_sb = nl.ndarray((P_MAX, TOPK_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=index_f32_sb[0:t_size, 0:TOPK_MAX], src=index8_sb[0:t_size, 0:TOPK_MAX]
        )
        mask_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=mask_sb[0:t_size, 0:num_experts], value=0.0)
        for k_idx in range(top_k):
            hit_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=hit_sb[0:t_size, 0:num_experts],
                data=expert_ids_sb[0:t_size, 0:num_experts],
                op0=nl.equal,
                operand0=index_f32_sb[0:t_size, k_idx : k_idx + 1],
            )
            nisa.tensor_tensor(
                dst=mask_sb[0:t_size, 0:num_experts],
                data1=mask_sb[0:t_size, 0:num_experts],
                data2=hit_sb[0:t_size, 0:num_experts],
                op=nl.add,
            )

        # The weights use the scores without the correction bias.
        weights_sb = nl.ndarray((P_MAX, num_experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=weights_sb[0:t_size, 0:num_experts],
            data1=scores_sb[0:t_size, 0:num_experts],
            data2=mask_sb[0:t_size, 0:num_experts],
            op=nl.multiply,
        )

        # factor = routed_scaling_factor / (sum(weights) + 1e-20)
        factor_sb = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=factor_sb[0:t_size, 0:1],
            data=weights_sb[0:t_size, 0:num_experts],
            op=nl.add,
            axis=1,
        )
        nisa.tensor_scalar(
            dst=factor_sb[0:t_size, 0:1],
            data=factor_sb[0:t_size, 0:1],
            op0=nl.add,
            operand0=RENORM_EPS,
        )
        nisa.reciprocal(dst=factor_sb[0:t_size, 0:1], data=factor_sb[0:t_size, 0:1])
        nisa.tensor_scalar(
            dst=factor_sb[0:t_size, 0:1],
            data=factor_sb[0:t_size, 0:1],
            op0=nl.multiply,
            operand0=routed_scaling_factor,
        )
        nisa.tensor_scalar(
            dst=weights_sb[0:t_size, 0:num_experts],
            data=weights_sb[0:t_size, 0:num_experts],
            op0=nl.multiply,
            operand0=factor_sb[0:t_size, 0:1],
        )

        index_i32_sb = nl.ndarray((P_MAX, TOPK_MAX), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=index_i32_sb[0:t_size, 0:top_k], src=index8_sb[0:t_size, 0:top_k]
        )

        nisa.dma_copy(
            dst=affinities[t_start : t_start + t_size, 0:num_experts],
            src=weights_sb[0:t_size, 0:num_experts],
        )
        nisa.dma_copy(
            dst=expert_index[t_start : t_start + t_size, 0:top_k],
            src=index_i32_sb[0:t_size, 0:top_k],
        )

    return affinities, expert_index


def noaux_tc_router_torch_ref(
    x_t: torch.Tensor,
    router_w: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int = 8,
    routed_scaling_factor: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Torch reference for :func:`noaux_tc_router`.

    The signature is the same as the signature of the kernel. The result is a
    dict keyed by output name.

    Args:
        x_t: fp32 ``[H, T]`` transposed router input.
        router_w: fp32 ``[H, E]`` transposed router weight.
        correction_bias: fp32 ``[1, E]`` selection-only bias.
        top_k: Number of experts for each token.
        routed_scaling_factor: Multiplier of the normalized weights.

    Returns:
        Dict with ``"affinities"`` (fp32 ``[T, E]``) and ``"expert_index"``
        (int32 ``[T, top_k]``, in descending order of the selection score).

    Example:
        >>> import torch
        >>> out = noaux_tc_router_torch_ref(
        ...     torch.randn(128, 4), torch.randn(128, 16), torch.zeros(1, 16), 2, 1.0
        ... )
        >>> out["affinities"].shape, out["expert_index"].shape
        (torch.Size([4, 16]), torch.Size([4, 2]))
    """
    logits = x_t.float().t() @ router_w.float()
    scores = logits.sigmoid()
    choice = scores + correction_bias.float().reshape(1, -1)
    _, index = torch.topk(choice, k=top_k, dim=-1, sorted=True)
    weights = scores.gather(1, index)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + RENORM_EPS)
    weights = weights * routed_scaling_factor
    affinities = torch.zeros_like(scores).scatter_(1, index, weights)
    return {"affinities": affinities, "expert_index": index.to(torch.int32)}
