# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ChatGLM BF16 Implementation
===========================

Implementation of ChatGLM2 / ChatGLM3 for the Neuron backend. The structure
follows the plugin's Llama3 BF16 model (``vllm_neuron/model/llama3/model.py``),
a dense GQA decoder.

ChatGLM is a dense pre-norm decoder. These items are different from Llama:

* One fused ``query_key_value`` projection with a bias, in the order
  [all Q heads | all K groups | all V groups]. Q head ``h`` uses KV group
  ``h // (num_heads // num_groups)``.
* Partial RoPE: only the first ``kv_channels // 2`` dims of each head rotate.
  The original implementation rotates adjacent pairs (2j, 2j+1).
* One fused ``dense_h_to_4h`` projection: rows [0, I) are the gate and rows
  [I, 2I) are the up projection. The MLP computes ``silu(gate) * up``.

RoPE LAYOUT:
  The load path permutes the Q and K rows of each head. Pair j of the
  original layout moves to dims (j, j + Dh/2). The model then uses the
  contiguous rotate_half form on the full head, with cos=1 and sin=0 for
  the dims that do not rotate. Q and K use the same permutation, so the
  attention scores do not change. V is not permuted.

Supported parallelism: TP, SP. The TP reductions of the attention and MLP
outputs use FP32 (see Section 3b).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    ChatGLM-specific code.
"""

import torch
import torch.nn.functional as F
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

from .config import ChatGLMConfig
from .linear_fp32_acc import linear_fp32_acc

# =============================================================================
# Section 1: Weight layout helpers
# <-- MODEL-SPECIFIC: ChatGLM fused QKV and fused gate/up layouts
# =============================================================================


def rope_head_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the per-head row permutation that converts the original
    interleaved partial RoPE layout to the contiguous rotate_half layout.

    ``new[j] = orig[perm[j]]``. Pair p = (2p, 2p+1) of the rotary part moves
    to dims (p, p + head_dim // 2). The dims that do not rotate fill the
    remaining positions in their original order.

    Args:
        head_dim: Size of one attention head.
        rotary_dim: Number of dims that rotate (must be even).

    Returns:
        A long tensor of shape [head_dim].

    Example:
        >>> rope_head_permutation(8, 4).tolist()
        [0, 2, 4, 5, 1, 3, 6, 7]
    """
    half = head_dim // 2
    n_pairs = rotary_dim // 2
    pass_dims = list(range(rotary_dim, head_dim))
    n_pass_first = half - n_pairs
    first = [2 * p for p in range(n_pairs)] + pass_dims[:n_pass_first]
    second = [2 * p + 1 for p in range(n_pairs)] + pass_dims[n_pass_first:]
    return torch.tensor(first + second, dtype=torch.long)


def select_qkv_rows(
    tensor: torch.Tensor,
    rank: int,
    num_heads: int,
    num_kv_groups: int,
    head_dim: int,
    rotary_dim: int,
    world_size: int,
) -> torch.Tensor:
    """Select the fused QKV rows of one TP rank and permute the Q/K rows for RoPE.

    The checkpoint stores ``query_key_value`` with the rows
    [Q heads | K groups | V groups]. This function takes the Q heads of this
    rank and the KV group of these heads (with replication when
    ``world_size > num_kv_groups``). Then it permutes the Q and K rows of each
    head with ``rope_head_permutation``.

    Args:
        tensor: Checkpoint rows. A weight [rows, hidden] or a bias [rows].
        rank: TP rank.
        num_heads: Total number of Q heads.
        num_kv_groups: Total number of KV groups.
        head_dim: Size of one head.
        rotary_dim: Number of dims that rotate.
        world_size: TP world size.

    Returns:
        The rows of this rank in the order [Q | K | V].

    Example:
        >>> w = torch.arange(16 * 2).view(16, 2).float()
        >>> select_qkv_rows(w, 0, 2, 1, 4, 2, 1).shape
        torch.Size([16, 2])
    """
    heads_per_rank = num_heads // world_size
    if world_size >= num_kv_groups:
        kv_per_rank = 1
        kv_start = rank // (world_size // num_kv_groups)
    else:
        kv_per_rank = num_kv_groups // world_size
        kv_start = rank * kv_per_rank

    q_rows = num_heads * head_dim
    kv_rows = num_kv_groups * head_dim
    q = tensor[
        rank * heads_per_rank * head_dim : (rank + 1) * heads_per_rank * head_dim
    ]
    k = tensor[
        q_rows + kv_start * head_dim : q_rows + (kv_start + kv_per_rank) * head_dim
    ]
    v = tensor[
        q_rows + kv_rows + kv_start * head_dim : q_rows
        + kv_rows
        + (kv_start + kv_per_rank) * head_dim
    ]

    perm = rope_head_permutation(head_dim, rotary_dim)

    def _permute(x: torch.Tensor, n: int) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(n, head_dim, *shape[1:])
        x = x.index_select(1, perm)
        return x.reshape(shape)

    q = _permute(q, heads_per_rank)
    k = _permute(k, kv_per_rank)
    return torch.cat([q, k, v], dim=0)


def chatglm_qkv_weight_loader(
    num_heads: int,
    num_kv_groups: int,
    head_dim: int,
    rotary_dim: int,
    world_size: int,
    is_bias: bool,
) -> SafetensorsWeightLoader:
    """Create the loader for the ChatGLM fused QKV weight or bias.

    The weight parameter has the shape [hidden, qkv_size_per_rank]. The bias
    parameter has the shape [1, qkv_size_per_rank].

    Args:
        num_heads: Total number of Q heads.
        num_kv_groups: Total number of KV groups.
        head_dim: Size of one head.
        rotary_dim: Number of dims that rotate.
        world_size: TP world size.
        is_bias: True for ``query_key_value.bias``.

    Returns:
        A SafetensorsWeightLoader.

    Example:
        >>> loader = chatglm_qkv_weight_loader(32, 2, 128, 64, 16, is_bias=False)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        full = slices[0][:]
        rows = select_qkv_rows(
            full, rank, num_heads, num_kv_groups, head_dim, rotary_dim, world_size
        )
        if is_bias:
            return rows.unsqueeze(0)
        return rows.T

    return SafetensorsWeightLoader(transform=transform)


def chatglm_gate_up_weight_loader(
    ffn_hidden_size: int, world_size: int, is_up: bool
) -> SafetensorsWeightLoader:
    """Create the loader for one half of ``dense_h_to_4h``.

    The checkpoint weight has the shape [2 * I, hidden]. Rows [0, I) are the
    gate and rows [I, 2I) are the up projection. The parameter has the shape
    [hidden, I / world_size].

    Args:
        ffn_hidden_size: The MLP intermediate size I.
        world_size: TP world size.
        is_up: True for the up half, False for the gate half.

    Returns:
        A SafetensorsWeightLoader.

    Example:
        >>> loader = chatglm_gate_up_weight_loader(13696, 16, is_up=True)
    """
    shard = ffn_hidden_size // world_size
    offset = ffn_hidden_size if is_up else 0

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        start = offset + rank * shard
        return slices[0][start : start + shard].T

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 2: RMS Normalization
# =============================================================================


class ChatGLMRMSNorm(nn.Module):
    """RMS normalization. The original model computes it in FP32 and casts the
    result to the input dtype.

    Prefill uses ``NF.rmsnorm_residual_prefill`` with no residual. Decode uses
    ``F.rms_norm``.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(
        self, hidden_states: torch.Tensor, is_prefill: bool = False
    ) -> torch.Tensor:
        if is_prefill:
            normed, _ = NF.rmsnorm_residual_prefill(
                hidden_states, self.weight, eps=self.variance_epsilon
            )
            return normed
        return F.rms_norm(
            hidden_states, self.weight.shape, self.weight, self.variance_epsilon
        )


# =============================================================================
# Section 3: Rotary Position Embedding (partial RoPE)
# <-- MODEL-SPECIFIC: Only the first rotary_dim dims rotate
# =============================================================================


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class ChatGLMRotaryEmbedding(nn.Module):
    """Partial RoPE tables in the permuted (contiguous) layout.

    ``forward`` returns cos/sin of shape [T, head_dim // 2]. Entry j < n_pairs
    holds the angle of pair j. The other entries hold cos=1 and sin=0, so the
    dims that do not rotate keep their value.
    """

    def __init__(self, config: ChatGLMConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_pairs = self.rotary_dim // 2
        half = self.head_dim // 2
        theta = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
                / self.rotary_dim
            )
        )
        freqs = position_ids.float()[:, None] * theta[None, :]  # [T, n_pairs]
        # <-- MODEL-SPECIFIC: The original model casts the RoPE cache to the
        # model dtype before it applies the rotation.
        cos = freqs.cos().to(dtype)
        sin = freqs.sin().to(dtype)
        pad = half - n_pairs
        if pad > 0:
            cos = F.pad(cos, (0, pad), value=1.0)
            sin = F.pad(sin, (0, pad), value=0.0)
        return cos, sin


# =============================================================================
# Section 3b: FP32 TP reductions
# >>> PARALLELISM: Sum the TP partial outputs in FP32 <<<
# =============================================================================
# A BF16 collective rounds each partial output and each partial sum. An FP32
# collective rounds the sum one time, as a single-device forward does. It sends
# 2x the bytes.


def _reduce_scatter_fp32(tp_group, x: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter ``x`` on dim 0 in FP32, then cast to the dtype of ``x``.

    Example:
        >>> out = _reduce_scatter_fp32(get_tp_group(), partial)  # [T / tp, H]
    """
    return tp_group.reduce_scatter(x.float(), dim=0).to(x.dtype)


def _all_reduce_fp32(tp_group, x: torch.Tensor) -> torch.Tensor:
    """All-reduce ``x`` in FP32, then cast to the dtype of ``x``.

    Example:
        >>> out = _all_reduce_fp32(get_tp_group(), partial)  # [T, H]
    """
    return tp_group.all_reduce(x.float()).to(x.dtype)


# =============================================================================
# Section 4: Attention
# =============================================================================


class ChatGLMAttention(nn.Module):
    """GQA attention with a fused QKV bias and partial RoPE.

    >>> PARALLELISM: TP <<<
    - Q heads are sharded across TP ranks.
    - KV groups are replicated when the TP size is larger than the group count.
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: QKV proj with FP32 accumulation -> block-cache flash attention ->
      O proj with an FP32 partial -> FP32 all-reduce
    """

    def __init__(self, config: ChatGLMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.has_qkv_bias = config.add_qkv_bias or config.add_bias_linear

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding calculation <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: ChatGLM has a bias on the fused QKV projection.
        if self.has_qkv_bias:
            self.qkv_proj_bias = nn.Parameter(
                torch.empty(1, qkv_size, dtype=self.dtype)
            )
        else:
            self.qkv_proj_bias = None
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        loader_args = dict(
            num_heads=self.num_attention_heads,
            num_kv_groups=self.num_key_value_heads,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            world_size=self.world_size,
        )
        set_weight_loader(
            self.qkv_proj_weight,
            chatglm_qkv_weight_loader(**loader_args, is_bias=False),
        )
        if self.qkv_proj_bias is not None:
            set_weight_loader(
                self.qkv_proj_bias,
                chatglm_qkv_weight_loader(**loader_args, is_bias=True),
            )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- KV cache write ------------------------------------------------------

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write K/V ``[Nkv, T, Dh]`` to the paged cache at ``slot_mapping``.

        ``paged_slot_indices`` sends a pad slot (-1) and any slot outside the
        cache to the null block, so a padded token never overwrites the KV of
        a live sequence.
        """
        nkv = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        head_indices = torch.arange(
            nkv, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkv), head_indices, position_indices.repeat(nkv))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # -- Step 1: QKV projection with bias ---------------------------------
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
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

        # -- Step 2: Partial RoPE in the permuted layout ----------------------
        cos, sin = position_embeddings  # [T, Dh/2]
        cos = torch.cat([cos, cos], dim=-1).unsqueeze(0)  # [1, T, Dh]
        sin = torch.cat([sin, sin], dim=-1).unsqueeze(0)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # -- Step 3: Update KV cache ------------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self._write_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 4: Causal attention -----------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend to the cached context and this chunk.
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
            # Full prefill: the prompt is in this step only. The factory
            # rejects a configuration that can split a prompt into steps
            # without segmented prefill (check_prefill_fits_one_step).
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dh, T]
                k.transpose(1, 2),  # [Nh, Dh, T]
                v,  # [Nh, T, Dh]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        # -- Step 5: Output projection (no bias) ------------------------------
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = _reduce_scatter_fp32(self.tp_group, attn_output)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, _ = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        Nh = self.num_attention_heads_per_rank
        Nkv = self.num_key_value_heads_per_rank

        # <-- MODEL-SPECIFIC: A decomposed decode, not the plugin's fused decode
        # kernel (NF.attention_decode). The projections accumulate in FP32 and
        # round one time, and the TP partial of the output projection stays in
        # FP32 until after the all-reduce.

        # -- Step 1: QKV projection with bias --------------------------------
        # linear_fp32_acc adds the bias in FP32 and rounds one time. It also
        # applies the softmax scale to the Q columns in FP32 before the
        # rounding. RoPE is linear, so the scale can come before RoPE.
        q_width = Nh * self.head_dim
        qkv = linear_fp32_acc(
            hidden_states,
            self.qkv_proj_weight,
            bias=self.qkv_proj_bias,
            scale_cols=q_width,
            col_scale=self.scaling,
        )

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, Nh, self.head_dim).transpose(0, 1)  # [Nh, T, Dh]
        k = k.view(tokens, Nkv, self.head_dim).transpose(0, 1)  # [Nkv, T, Dh]
        v = v.view(tokens, Nkv, self.head_dim).transpose(0, 1)

        # -- Step 2: Partial RoPE in the permuted layout ----------------------
        cos, sin = position_embeddings  # [T, Dh/2]
        cos = torch.cat([cos, cos], dim=-1).unsqueeze(0)  # [1, T, Dh]
        sin = torch.cat([sin, sin], dim=-1).unsqueeze(0)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # -- Step 3: Write the new K/V tokens into the cache ------------------
        self._write_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 4: Read the context from the block cache --------------------
        # A padded block table holds -1. Read block 0 for these entries. The
        # prior length of the attention kernel removes them.
        safe_table = torch.where(
            block_table < 0, torch.zeros_like(block_table), block_table
        )
        flat_idx = safe_table.long().reshape(-1)  # [B * max_blocks_per_seq]
        k_ctx = self.k_cache[flat_idx].view(
            B, max_blocks_per_seq, Nkv, block_size, self.head_dim
        )
        v_ctx = self.v_cache[flat_idx].view(
            B, max_blocks_per_seq, Nkv, block_size, self.head_dim
        )
        k_ctx = k_ctx.permute(0, 2, 1, 3, 4).reshape(B, Nkv, S_ctx, self.head_dim)
        v_ctx = v_ctx.permute(0, 2, 1, 3, 4).reshape(B, Nkv, S_ctx, self.head_dim)

        # -- Step 5: Attention with the prefix-caching flash kernel -----------
        # The prior part holds the cache positions before the first new token
        # of each sequence. The active part holds the new tokens, with a
        # causal mask. The kernel uses native GQA. The prior length is one
        # value for all heads, so call the kernel one time for each sequence.
        # Q already holds the softmax scale, so use scale=1.0.
        q = q.reshape(Nh, B, S_decode, self.head_dim)
        k = k.reshape(Nkv, B, S_decode, self.head_dim)
        v = v.reshape(Nkv, B, S_decode, self.head_dim)
        prior_len = positions.to(torch.int32).view(B, S_decode)[:, 0:1]
        attn = torch.stack(
            [
                NF.flash_attention(
                    q[:, b].contiguous(),  # [Nh, S, Dh]
                    k[:, b].contiguous(),  # [Nkv, S, Dh]
                    v[:, b].contiguous(),  # [Nkv, S, Dh]
                    scale=1.0,
                    causal_mask=True,
                    tp_q=True,
                    tp_k=True,
                    tp_out=False,
                    k_prior=k_ctx[b],  # [Nkv, S_ctx, Dh]
                    v_prior=v_ctx[b],
                    prior_used_len=prior_len[b],
                )
                for b in range(B)
            ],
            dim=0,
        )  # [B, Nh, S, Dh]
        attn = attn.permute(0, 2, 1, 3).reshape(tokens, q_width)

        # -- Step 6: Output projection (no bias) with an FP32 partial ---------
        # NF.o_proj has no FP32 output option, so the partial of each rank
        # would round to BF16 before the all-reduce.
        output = linear_fp32_acc(attn, self.o_proj_weight, fp32_out=True)

        # >>> PARALLELISM: TP all-reduce in FP32, then one rounding <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output.to(self.dtype)


# =============================================================================
# Section 5: MLP (SwiGLU with a fused gate/up checkpoint weight)
# =============================================================================


class ChatGLMMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding.

    <-- MODEL-SPECIFIC: The checkpoint fuses gate and up in ``dense_h_to_4h``.
    The loader splits it into two parameters, so ``NF.mlp`` computes
    ``down(silu(gate(x)) * up(x))``. No projection has a bias.
    """

    def __init__(self, config: ChatGLMConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.ffn_hidden_size = config.ffn_hidden_size
        self.intermediate_size_per_rank = config.ffn_hidden_size // self.world_size

        shape_in = (config.hidden_size, self.intermediate_size_per_rank)
        self.gate_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=config.torch_dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=config.torch_dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        set_weight_loader(
            self.gate_proj_weight,
            chatglm_gate_up_weight_loader(
                self.ffn_hidden_size, self.world_size, is_up=False
            ),
        )
        set_weight_loader(
            self.up_proj_weight,
            chatglm_gate_up_weight_loader(
                self.ffn_hidden_size, self.world_size, is_up=True
            ),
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # >>> PARALLELISM: Combine TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = _reduce_scatter_fp32(self.tp_group, output)
            else:
                output = _all_reduce_fp32(self.tp_group, output)

        return output


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class ChatGLMDecoderLayer(nn.Module):
    """Pre-norm decoder layer.

    hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual
    """

    def __init__(self, config: ChatGLMConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = ChatGLMRMSNorm(
            config.hidden_size, config.layernorm_epsilon, config.torch_dtype
        )
        self.post_attention_layernorm = ChatGLMRMSNorm(
            config.hidden_size, config.layernorm_epsilon, config.torch_dtype
        )
        self.self_attn = ChatGLMAttention(config, layer_idx=layer_idx)
        self.mlp = ChatGLMMLP(config)
        self.layer_idx = layer_idx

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
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states, is_prefill=not is_decode)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(
            hidden_states, is_prefill=not is_decode
        )
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class ChatGLMModel(nn.Module):
    """ChatGLM transformer backbone with SP during prefill."""

    def __init__(self, config: ChatGLMConfig):
        super().__init__()
        self.config = config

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
        self.layers = nn.ModuleList(
            [ChatGLMDecoderLayer(config, i) for i in range(config.num_layers)]
        )
        self.norm = ChatGLMRMSNorm(
            config.hidden_size, config.layernorm_epsilon, config.torch_dtype
        )
        self.rotary_emb = ChatGLMRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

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

        hidden_states = self.norm(hidden_states, is_prefill=is_prefill)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class ChatGLMForCausalLM(nn.Module):
    """ChatGLM model with an untied, column-parallel output layer."""

    def __init__(self, config: ChatGLMConfig):
        super().__init__()
        self.config = config
        self.model = ChatGLMModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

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
                "ChatGLM does not support inputs_embeds. Send token IDs as input."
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
                f"Prompt length ({T}) is not valid for SP. Use a length that is "
                f"larger than world_size ({self.world_size}) and divisible by it."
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

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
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
        config = ChatGLMConfig.from_configs(hf_config, neuron_config)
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
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Bind a KV cache for each layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int, has_qkv_bias: bool) -> dict:
        """Return the parameter name to checkpoint key mappings.

        Example:
            >>> m = ChatGLMForCausalLM.checkpoint_mappings(1, True)
            >>> m["lm_head.weight"]
            'transformer.output_layer.weight'
        """
        mappings = {
            "model.embed_tokens.weight": "transformer.embedding.word_embeddings.weight",
            "model.norm.weight": "transformer.encoder.final_layernorm.weight",
            "lm_head.weight": "transformer.output_layer.weight",
        }
        for i in range(num_layers):
            src = f"transformer.encoder.layers.{i}"
            dst = f"model.layers.{i}"
            mappings[f"{dst}.input_layernorm.weight"] = f"{src}.input_layernorm.weight"
            mappings[f"{dst}.post_attention_layernorm.weight"] = (
                f"{src}.post_attention_layernorm.weight"
            )
            mappings[f"{dst}.self_attn.qkv_proj_weight"] = (
                f"{src}.self_attention.query_key_value.weight"
            )
            if has_qkv_bias:
                mappings[f"{dst}.self_attn.qkv_proj_bias"] = (
                    f"{src}.self_attention.query_key_value.bias"
                )
            mappings[f"{dst}.self_attn.o_proj_weight"] = (
                f"{src}.self_attention.dense.weight"
            )
            mappings[f"{dst}.mlp.gate_proj_weight"] = f"{src}.mlp.dense_h_to_4h.weight"
            mappings[f"{dst}.mlp.up_proj_weight"] = f"{src}.mlp.dense_h_to_4h.weight"
            mappings[f"{dst}.mlp.down_proj_weight"] = f"{src}.mlp.dense_4h_to_h.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the original ChatGLM checkpoint and cast it to the model dtype."""
        mappings = self.checkpoint_mappings(
            len(self.model.layers),
            self.model.layers[0].self_attn.qkv_proj_bias is not None,
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
