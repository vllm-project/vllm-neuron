# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GPT-NeoX BF16 Implementation
============================

GPT-NeoX implementation for the Neuron native backend. The structure follows
the dense models of the plugin (TP + SP).

GPT-NeoX differs from those models in these items:

- LayerNorm with a bias, not RMSNorm.
- A bias on QKV, on the output projection and on both MLP projections.
- Multi-head attention (the KV head count equals the Q head count).
- Partial rotary embedding: only the first ``rotary_ndims`` dims of each head
  rotate, with the rotate_half pairing inside those dims.
- A non-gated GELU (tanh approximation) MLP.
- A parallel residual: ``x + attn(ln1(x)) + mlp(ln2(x))``.
- Untied input and output embeddings.

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep it when you
                                adapt this file to another model.
  # <-- MODEL-SPECIFIC: ...    GPT-NeoX-specific. Change it for another model.

PARTIAL ROTARY LAYOUT:
  The fused decode kernel and the NF torch fallbacks rotate the full head with
  the rotate_half pairing ``(i, i + head_dim / 2)``. The checkpoint pairs
  ``(i, i + rotary_ndims / 2)`` inside the first ``rotary_ndims`` dims. The
  weight loader permutes the Q and K rows of each head (see
  ``rotary_head_permutation``), so that the checkpoint pairs land at
  ``(i, i + head_dim / 2)``. The cos and sin tables hold 1 and 0 for the
  pass-through dims. The same permutation applies to Q and K, so the dot
  product Q.K does not change. V does not get the permutation, so the attention
  output keeps the checkpoint layout.

PADDED HEAD LAYOUT:
  The RoPE stage of the fused decode kernel accepts only a head dim of 64 or
  128. GPT-NeoX-20B has a head dim of 96. The loader pads each Q, K and V head
  with zero rows to ``kernel_head_dim`` (128), and it pads the output
  projection with zero rows. The zero dims add nothing to Q.K, and they give
  zero output dims that meet zero output-projection rows. The softmax scale
  stays ``checkpoint_head_dim ** -0.5``. Prefill, decode and the KV cache use
  the same padded layout.
"""

import torch
import torch.nn.functional as F
from nkilib.core.mlp.mlp_parameters import TKG_BS_SEQLEN_THRESHOLD
from nkilib.core.utils.common_types import ActFnType
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GPTNeoXConfig

# Checkpoint keys that hold non-persistent HF buffers. The model does not use
# them: it computes the causal mask and the rotary frequencies itself.
IGNORED_CHECKPOINT_KEY_SUFFIXES = (
    ".attention.bias",
    ".attention.masked_bias",
    ".attention.rotary_emb.inv_freq",
)


# =============================================================================
# Section 1: LayerNorm
# <-- MODEL-SPECIFIC: GPT-NeoX uses LayerNorm with a bias
# =============================================================================


class GPTNeoXLayerNorm(nn.Module):
    """LayerNorm with a weight and a bias, computed in FP32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        out = F.layer_norm(
            hidden_states.to(torch.float32),
            self.weight.shape,
            self.weight.to(torch.float32),
            self.bias.to(torch.float32),
            self.eps,
        )
        return out.to(input_dtype)


# =============================================================================
# Section 2: Partial Rotary Position Embedding
# <-- MODEL-SPECIFIC: rotate_half pairing inside the first rotary_ndims dims
# =============================================================================


def rotary_head_permutation(
    head_dim: int, rotary_ndims: int, padded_head_dim: int | None = None
) -> list[int]:
    """Return the per-head dim order that moves the rotary pairs to full-head pairs.

    The checkpoint pairs dim ``i`` with dim ``i + rotary_ndims / 2`` for
    ``i < rotary_ndims / 2``. After the permutation, the same pair is at
    ``(i, i + padded_head_dim / 2)``. Entry ``j`` of the result is the
    checkpoint dim that goes to position ``j``. An entry of -1 is a zero pad
    dim. Each half of the padded head holds half of the pass-through dims,
    and then its pad dims.

    Example:
        >>> rotary_head_permutation(8, 4)
        [0, 1, 4, 5, 2, 3, 6, 7]
        >>> rotary_head_permutation(6, 2, 8)
        [0, 2, 3, -1, 1, 4, 5, -1]
    """
    if padded_head_dim is None:
        padded_head_dim = head_dim
    if padded_head_dim < head_dim or padded_head_dim % 2 != 0:
        raise ValueError(
            f"padded_head_dim {padded_head_dim} is not valid for head_dim "
            f"{head_dim}. Use an even value that is not less than head_dim."
        )
    rot_half = rotary_ndims // 2
    pass_dims = head_dim - rotary_ndims
    pass_first = (pass_dims + 1) // 2
    pass_second = pass_dims - pass_first
    pad_first = padded_head_dim // 2 - rot_half - pass_first
    pad_second = padded_head_dim // 2 - rot_half - pass_second
    return (
        list(range(0, rot_half))
        + list(range(rotary_ndims, rotary_ndims + pass_first))
        + [-1] * pad_first
        + list(range(rot_half, rotary_ndims))
        + list(range(rotary_ndims + pass_first, head_dim))
        + [-1] * pad_second
    )


def _gather_head_dims(per_head: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Select the dims ``perm`` from dim 1 of ``per_head``. An entry of -1 gives zeros.

    Example:
        >>> _gather_head_dims(torch.ones(2, 3), [0, -1, 2]).tolist()
        [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    """
    head_dim = per_head.shape[1]
    zeros = per_head.new_zeros((per_head.shape[0], 1, *per_head.shape[2:]))
    extended = torch.cat([per_head, zeros], dim=1)
    index = torch.tensor(
        [head_dim if p < 0 else p for p in perm],
        dtype=torch.long,
        device=per_head.device,
    )
    return extended.index_select(1, index)


def permute_fused_qkv_rows(
    rows: torch.Tensor,
    num_heads: int,
    head_dim: int,
    perm: list[int],
    padded_head_dim: int | None = None,
) -> torch.Tensor:
    """Convert per-head ``[q, k, v]`` checkpoint rows to the ``[Q | K | V]`` layout.

    ``rows`` holds ``num_heads * 3 * head_dim`` rows in the GPT-NeoX order
    (head, then q/k/v, then dim). The result holds all Q rows, then all K rows,
    then all V rows, with ``padded_head_dim`` rows for each head. Q and K get
    the rotary permutation ``perm``. V keeps the checkpoint order, and zero
    rows follow it.

    Example:
        >>> rows = torch.arange(2 * 3 * 4).float()
        >>> permute_fused_qkv_rows(rows, 2, 4, [0, 2, 1, 3]).shape
        torch.Size([24])
    """
    if padded_head_dim is None:
        padded_head_dim = head_dim
    if len(perm) != padded_head_dim:
        raise ValueError(
            f"perm has {len(perm)} entries, but padded_head_dim is "
            f"{padded_head_dim}. Make perm with rotary_head_permutation."
        )
    rest = tuple(rows.shape[1:])
    per_head = rows.reshape(num_heads, 3, head_dim, *rest)
    v_perm = list(range(head_dim)) + [-1] * (padded_head_dim - head_dim)
    q = _gather_head_dims(per_head[:, 0], perm)
    k = _gather_head_dims(per_head[:, 1], perm)
    v = _gather_head_dims(per_head[:, 2], v_perm)
    return torch.cat(
        [
            q.reshape(num_heads * padded_head_dim, *rest),
            k.reshape(num_heads * padded_head_dim, *rest),
            v.reshape(num_heads * padded_head_dim, *rest),
        ],
        dim=0,
    )


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: Full-head rotate_half on the permuted head layout."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the rotary embedding to Q [Nh, T, Dh] and K [Nkv, T, Dh].

    cos and sin have the shape [T, Dh] in the permuted head layout.
    """
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class GPTNeoXRotaryEmbedding(nn.Module):
    """Partial rotary embedding in the permuted head layout.

    The first ``rotary_ndims / 2`` entries of each half get the rotary
    frequencies. The other entries get cos 1 and sin 0, so the pass-through
    dims and the zero pad dims do not change. The tables use the padded
    ``kernel_head_dim``.
    """

    def __init__(self, config: GPTNeoXConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.kernel_head_dim
        self.rotary_ndims = config.rotary_ndims

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_ndims, 2, dtype=torch.float, device=device)
                / self.rotary_ndims
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos and sin for the positions. Both have the shape [T, head_dim]."""
        inv_freq = self._compute_inv_freq(device)  # [R/2]
        positions = position_ids.to(torch.float32)
        freqs = positions[:, None] * inv_freq[None, :]  # [T, R/2]
        num_tokens = freqs.shape[0]
        pass_dims = self.head_dim // 2 - self.rotary_ndims // 2
        ones = torch.ones(num_tokens, pass_dims, dtype=torch.float32, device=device)
        zeros = torch.zeros(num_tokens, pass_dims, dtype=torch.float32, device=device)
        cos_half = torch.cat((freqs.cos(), ones), dim=-1)  # [T, Dh/2]
        sin_half = torch.cat((freqs.sin(), zeros), dim=-1)  # [T, Dh/2]
        cos = torch.cat((cos_half, cos_half), dim=-1)
        sin = torch.cat((sin_half, sin_half), dim=-1)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Weight loaders
# >>> PARALLELISM: TP sharding of the GPT-NeoX checkpoint tensors <<<
# =============================================================================


def fused_qkv_neox_loader(
    num_heads_per_rank: int,
    head_dim: int,
    perm: list[int],
    is_bias: bool,
    padded_head_dim: int | None = None,
) -> SafetensorsWeightLoader:
    """Make a loader for ``attention.query_key_value`` (weight or bias).

    Rank ``r`` reads the rows of its heads. The checkpoint stores all rows of
    one head together, so the rows of a rank are contiguous. With ``Dp`` the
    padded head dim, the result is ``[H, 3 * nh * Dp]`` for the weight and
    ``[1, 3 * nh * Dp]`` for the bias.

    Example:
        >>> perm = rotary_head_permutation(96, 24, 128)
        >>> loader = fused_qkv_neox_loader(2, 96, perm, is_bias=False, padded_head_dim=128)
    """
    rows_per_rank = num_heads_per_rank * 3 * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        start = rank * rows_per_rank
        rows = slices[0][start : start + rows_per_rank]
        out = permute_fused_qkv_rows(
            rows, num_heads_per_rank, head_dim, perm, padded_head_dim
        )
        if is_bias:
            return out.unsqueeze(0)
        return out.t()

    return SafetensorsWeightLoader(transform=transform)


def padded_o_proj_loader(
    num_heads_per_rank: int, head_dim: int, padded_head_dim: int
) -> SafetensorsWeightLoader:
    """Make a loader for ``attention.dense.weight`` in the padded head layout.

    The checkpoint stores ``[H, Nh * Dh]``. Rank ``r`` reads the input columns
    of its heads and transposes them. Each head then gets
    ``padded_head_dim - head_dim`` zero rows. The result is ``[nh * Dp, H]``.

    Example:
        >>> loader = padded_o_proj_loader(2, 96, 128)
    """
    cols_per_rank = num_heads_per_rank * head_dim

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        start = rank * cols_per_rank
        weight = slices[0][:, start : start + cols_per_rank].t()  # [nh * Dh, H]
        per_head = weight.reshape(num_heads_per_rank, head_dim, weight.shape[-1])
        perm = list(range(head_dim)) + [-1] * (padded_head_dim - head_dim)
        out = _gather_head_dims(per_head, perm)
        return out.reshape(num_heads_per_rank * padded_head_dim, weight.shape[-1])

    return SafetensorsWeightLoader(transform=transform)


def column_bias_loader(shard_size: int) -> SafetensorsWeightLoader:
    """Make a loader that gives each rank its shard of a column-parallel bias as [1, N].

    Example:
        >>> loader = column_bias_loader(768)
    """

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        start = rank * shard_size
        return slices[0][start : start + shard_size].unsqueeze(0)

    return SafetensorsWeightLoader(transform=transform)


def row_parallel_bias_loader() -> SafetensorsWeightLoader:
    """Make a loader for the bias of a row-parallel projection as [1, H].

    The partial outputs of all ranks are summed by an all-reduce or a
    reduce-scatter. Rank 0 keeps the full bias, and each other rank gets zeros,
    so the sum adds the bias one time. This keeps the checkpoint values exact.

    Example:
        >>> loader = row_parallel_bias_loader()
    """

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        bias = slices[0][:]
        if rank != 0:
            bias = torch.zeros_like(bias)
        return bias.unsqueeze(0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 4: Attention
# =============================================================================


class GPTNeoXAttention(nn.Module):
    """Multi-head attention with QKV and output biases and partial RoPE.

    >>> PARALLELISM: TP <<<
    - The Q, K and V heads are sharded across the TP ranks.
    - Prefill: QKV projection, RoPE, flash attention and output projection.
    - Decode: the fused attention block kernel, with an in-kernel cache update.

    With ``tp_collectives=True`` the module does its own collectives: an
    all-gather of the SP input and a reduce-scatter (prefill) or an all-reduce
    (decode) of the output. The decoder layer sets ``tp_collectives=False``,
    because the parallel residual sums the attention and MLP partial outputs
    before one reduction.
    """

    def __init__(self, config: GPTNeoXConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        # The weights, the activations and the KV cache use the padded head
        # dim. The softmax scale uses the checkpoint head dim.
        self.checkpoint_head_dim = config.head_dim
        self.head_dim = config.kernel_head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides "
                "the head count."
            )
        # <-- MODEL-SPECIFIC: MHA, so each rank holds the same Q and KV head count.
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_attention_heads_per_rank
        self.num_key_value_groups = 1

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(1, qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        self.o_proj_bias = nn.Parameter(
            torch.empty(1, self.hidden_size, dtype=self.dtype)
        )

        self.rotary_perm = rotary_head_permutation(
            self.checkpoint_head_dim, config.rotary_ndims, self.head_dim
        )

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the loaders for the checkpoint tensors.

        <-- MODEL-SPECIFIC: GPT-NeoX stores one fused QKV tensor in the
        per-head [q, k, v] order, with a bias.
        """
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_neox_loader(
                self.num_attention_heads_per_rank,
                self.checkpoint_head_dim,
                self.rotary_perm,
                is_bias=False,
                padded_head_dim=self.head_dim,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            fused_qkv_neox_loader(
                self.num_attention_heads_per_rank,
                self.checkpoint_head_dim,
                self.rotary_perm,
                is_bias=True,
                padded_head_dim=self.head_dim,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            padded_o_proj_loader(
                self.num_attention_heads_per_rank,
                self.checkpoint_head_dim,
                self.head_dim,
            ),
        )
        set_weight_loader(self.o_proj_bias, row_parallel_bias_loader())

    # -- KV cache write -------------------------------------------------------

    def write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the K/V of the prefill tokens into the paged cache.

        The cache of a rank is ``[num_blocks, nkh, block_size, head_dim]``.
        ``paged_slot_indices`` sends a padding slot (``-1``) to the null block,
        so a padding token never writes over the KV of a live sequence.

        Args:
            k: ``[nkh, T, head_dim]`` keys after RoPE.
            v: ``[nkh, T, head_dim]`` values.
            slot_mapping: ``[T]`` flat cache slots, ``-1`` for padding.
            block_size: Tokens per cache block.
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        # Row i of the flattened K/V is head i // T and token i % T.
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        tp_collectives: bool = True,
    ):
        """Send the call to the prefill path or the decode path."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            output = self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
            # >>> PARALLELISM: TP all-reduce after the fused decode kernel <<<
            if tp_collectives and self.world_size > 1:
                self.tp_group.all_reduce(output)
            return output

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if tp_collectives and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if tp_collectives and self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill attention on the full sequence. Return the partial output of this rank.

        Pipeline:
        1. QKV projection with bias  (NF.qkv_proj)
        2. Partial RoPE in torch on the permuted layout
        3. KV cache update
        4. Flash attention  (NF.flash_attention), or segmented attention
        5. Output projection with bias  (NF.o_proj)
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _hidden = hidden_states.shape
        hidden_3d = hidden_states.unsqueeze(0)

        # -- Step 1: QKV Projection -------------------------------------------
        qkv = NF.qkv_proj(
            hidden=hidden_3d,
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # -- Step 2: Partial RoPE ---------------------------------------------
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # -- Step 3: Update KV Cache -----------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self.write_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 4: Attention ------------------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend over the KV cache segments.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, Dh, T]
        else:
            q_flash = q.transpose(1, 2)  # [Nh, Dh, T]
            k_flash = k.transpose(1, 2)  # [Nh, Dh, T]
            v_flash = v  # [Nh, T, Dh]
            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        # -- Step 5: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, self.o_proj_bias)
        return attn_output.squeeze(0)  # [T, H]

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode with the fused attention block kernel. Return the partial output.

        The kernel does the QKV projection with bias, RoPE, the cache update,
        the attention and the output projection with bias.

        The call passes the shared 2D block table and the shared write slots.
        A rank holds more than one KV head (8 at TP 8). For the NKI kernel,
        ``NF.attention_decode`` then builds the per-head block table and the
        per-head write slots itself. The torch fallback uses the shared forms.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # Kernel RoPE layout: [T, Dh] -> [Dh/2, B, S]
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        # The kernel makes the causal mask on chip from the prior-token count.
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # The block table is int32 with -1 for an unused entry. The kernel reads
        # the write slots as uint32: vLLM's slot mapping is int64, and the
        # runtime refuses a decode graph with int64 slots. A padding slot (-1)
        # becomes an out-of-range slot. The kernel skips it, and the torch
        # fallback sends it to a cache slot that no sequence reads.
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        # The kernel writes the new K/V into the cache (update_cache=True).
        return NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=self.o_proj_bias,
            transposed_out=False,
            out_in_sb=False,
        )  # [B * S, H]


# =============================================================================
# Section 5: MLP (non-gated GELU)
# =============================================================================


class GPTNeoXMLP(nn.Module):
    """Non-gated MLP: ``dense_4h_to_h(gelu_tanh(dense_h_to_4h(x)))``, with biases.

    >>> PARALLELISM: TP <<<
    - dense_h_to_4h: hidden -> intermediate/TP for each rank (column parallel)
    - dense_4h_to_h: intermediate/TP -> hidden for each rank (row parallel)

    ``tp_collectives`` has the same function as in ``GPTNeoXAttention``.
    """

    def __init__(self, config: GPTNeoXConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_bias = nn.Parameter(
            torch.empty(1, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        self.down_proj_bias = nn.Parameter(
            torch.empty(1, config.hidden_size, dtype=dtype)
        )

        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.up_proj_bias, column_bias_loader(self.intermediate_size_per_rank)
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(self.down_proj_bias, row_parallel_bias_loader())

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        tp_collectives: bool = True,
    ) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if tp_collectives and is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: act(up(x)) with both biases. skip_gate gives
        # act(up(x)). The kernel does not read the gate weight, so the up weight
        # fills that argument. The decode (TKG) path of the kernel, which runs at
        # T <= TKG_BS_SEQLEN_THRESHOLD, reads the dtype of the gate bias to
        # allocate its bias tile, also when it skips the gate projection. Give
        # it the up bias there; with skip_gate the kernel adds no gate bias, so
        # the result does not change. The prefill (CTE) path gets no gate bias.
        gate_b = None
        if hidden_states.shape[0] <= TKG_BS_SEQLEN_THRESHOLD:
            gate_b = self.up_proj_bias
        output = NF.mlp(
            hidden_states,
            self.up_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,
            gate_b=gate_b,
            up_b=self.up_proj_bias,
            down_b=self.down_proj_bias,
        )

        # >>> PARALLELISM: Combine the TP shards <<<
        if tp_collectives and self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 6: Decoder Layer (parallel residual)
# =============================================================================


class GPTNeoXDecoderLayer(nn.Module):
    """One GPT-NeoX layer: ``x + attn(ln1(x)) + mlp(ln2(x))``.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: one all-gather of the SP input, then both norms on the full
      sequence. The attention and MLP partial outputs are summed, then one
      reduce-scatter returns the sum to the SP layout.
    - Decode: the partial outputs are summed in FP32, then one FP32
      all-reduce. The residual add is also in FP32.

    Rank 0 holds the full row-parallel biases and each other rank holds zeros,
    so the reduction adds each bias one time.
    """

    def __init__(self, config: GPTNeoXConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = GPTNeoXLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = GPTNeoXLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.self_attn = GPTNeoXAttention(config, layer_idx=layer_idx)
        self.mlp = GPTNeoXMLP(config, layer_idx=layer_idx)
        self.tp_group = self.self_attn.tp_group
        self.world_size = self.self_attn.world_size

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = not self._is_decode(attn_metadata)
        residual = hidden_states

        # >>> PARALLELISM: One all-gather from SP for both branches <<<
        full_states = hidden_states
        if is_prefill and self.world_size > 1:
            full_states = self.tp_group.all_gather(hidden_states, dim=0)

        attn_output = self.self_attn(
            hidden_states=self.input_layernorm(full_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            tp_collectives=False,
        )
        mlp_output = self.mlp(
            self.post_attention_layernorm(full_states),
            is_prefill=is_prefill,
            tp_collectives=False,
        )
        if is_prefill:
            output = attn_output + mlp_output
        else:
            # <-- MODEL-SPECIFIC: Sum the decode partials in FP32. A BF16 ring
            # all-reduce rounds at each hop, so its error grows with the TP
            # size. The all-reduce message is one token for each sequence, so
            # the FP32 cost is small.
            output = attn_output.float() + mlp_output.float()

        # >>> PARALLELISM: One reduction for both branches <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if is_prefill:
            return residual + output
        # Add the residual in FP32 too, and round one time to the model dtype.
        return (residual.float() + output).to(residual.dtype)


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class GPTNeoXModel(nn.Module):
    """GPT-NeoX transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    - Prefill: the embedding gives each rank T/world_size tokens. After the
      last layer, an all-gather makes the full sequence.
    - Decode: no SP. All ranks process all tokens.
    """

    def __init__(self, config: GPTNeoXConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [
                GPTNeoXDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GPTNeoXLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.rotary_emb = GPTNeoXRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to make the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


def checkpoint_key_mappings(num_layers: int) -> dict[str, str]:
    """Return the map from each model parameter name to its checkpoint key.

    Example:
        >>> checkpoint_key_mappings(1)["lm_head.weight"]
        'embed_out.weight'
    """
    mappings = {
        "model.embed_tokens.weight": "gpt_neox.embed_in.weight",
        "model.norm.weight": "gpt_neox.final_layer_norm.weight",
        "model.norm.bias": "gpt_neox.final_layer_norm.bias",
        "lm_head.weight": "embed_out.weight",
    }
    for layer_id in range(num_layers):
        dst = f"model.layers.{layer_id}"
        src = f"gpt_neox.layers.{layer_id}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            for p in ("weight", "bias"):
                mappings[f"{dst}.{norm}.{p}"] = f"{src}.{norm}.{p}"
        mappings[f"{dst}.self_attn.qkv_proj_weight"] = (
            f"{src}.attention.query_key_value.weight"
        )
        mappings[f"{dst}.self_attn.qkv_proj_bias"] = (
            f"{src}.attention.query_key_value.bias"
        )
        mappings[f"{dst}.self_attn.o_proj_weight"] = f"{src}.attention.dense.weight"
        mappings[f"{dst}.self_attn.o_proj_bias"] = f"{src}.attention.dense.bias"
        mappings[f"{dst}.mlp.up_proj_weight"] = f"{src}.mlp.dense_h_to_4h.weight"
        mappings[f"{dst}.mlp.up_proj_bias"] = f"{src}.mlp.dense_h_to_4h.bias"
        mappings[f"{dst}.mlp.down_proj_weight"] = f"{src}.mlp.dense_4h_to_h.weight"
        mappings[f"{dst}.mlp.down_proj_bias"] = f"{src}.mlp.dense_4h_to_h.bias"
    return mappings


class GPTNeoXForCausalLM(nn.Module):
    """GPT-NeoX model with a language modeling head.

    >>> PARALLELISM: Column-parallel linear for the LM head <<<

    <-- MODEL-SPECIFIC: Untied embeddings. lm_head loads from ``embed_out``.
    """

    def __init__(self, config: GPTNeoXConfig):
        super().__init__()
        self.config = config
        self.model = GPTNeoXModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        # Gather the logits if max_logprobs != 0 or if debug logits is on.
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides the vocabulary."
            )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "GPT-NeoX does not support inputs_embeds. Send input_ids instead."
            )

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not valid for SP with world_size "
                f"({self.world_size}). Use a prefill bucket that is a multiple of "
                "world_size and larger than it."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = GPTNeoXConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights from the checkpoint.

        >>> PARALLELISM: The weight loaders do the TP sharding <<<
        <-- MODEL-SPECIFIC: GPT-NeoX checkpoint keys (see checkpoint_key_mappings)
        """
        mappings = checkpoint_key_mappings(len(self.model.layers))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        unknown = [
            key
            for key in result.unexpected_keys
            if not key.endswith(IGNORED_CHECKPOINT_KEY_SUFFIXES)
        ]
        if unknown:
            raise RuntimeError(
                f"The checkpoint has {len(unknown)} keys that no parameter maps, "
                f"for example {unknown[:5]}. Update checkpoint_key_mappings."
            )
        rank_sharded = result.state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
