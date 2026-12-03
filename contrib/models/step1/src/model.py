# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Step1 BF16 Implementation
=========================

Annotated implementation of Step1 for the Neuron backend. Step1 is the LLM of
Step-Audio-EditX. It takes token IDs only: text tokens and discrete audio
tokens. The audio tokenizer and the audio decoder are not part of this model.

Step1 is a dense GQA decoder (48 Q heads, 4 KV heads, SwiGLU, pre-norm RMSNorm,
untied lm_head). It has ONE important difference from Llama: it has no RoPE.
Its attention adds a square-root ALiBi bias to the scaled scores:

    bias[h, i, j] = -slope[h] * sqrt(i - j)      for j <= i

Supported parallelism: TP, with sequence parallelism (SP) in prefill.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Step1-specific code.

PARALLELISM SHARDING:
  TP-only:  Attention heads sharded, MLP intermediate sharded. The ALiBi slopes
            are sharded with the Q heads.

ATTENTION ROUTE:
  The fused decode megakernel (NF.attention_decode) has no bias input. Thus
  prefill and decode both use ``flash_attention_with_bias``
  (``attention_bias_kernel.py``, the NKI ``attention_cte`` kernel with its
  ``position_bias`` input) with a dense position bias. The bias also holds the
  mask, so the kernel runs with no causal mask. The dense bias is O(T * S) per
  head, so its size grows with the square of the prefill bucket.
"""

import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler

import vllm_neuron.nn as neuron_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

from .attention_bias_kernel import BIAS_Q_TILE, flash_attention_with_bias
from .config import Step1Config
from .factory import SEGMENTED_PREFILL_ERROR

logger = logging.getLogger(__name__)

# The bias value for a masked score. It is finite, so that a fully masked pad
# row gives no NaN. bf16 keeps it at about -3e4, and exp() of it is 0.
ALIBI_MASK_VALUE = -30000.0

# The attention_cte kernel needs a query length that is a multiple of 128 when
# it receives a position bias. Decode pads the query rows to this value.
DECODE_Q_TILE = BIAS_Q_TILE


# =============================================================================
# Section 1: ALiBi slopes and bias
# <-- MODEL-SPECIFIC: Step1 square-root ALiBi
# =============================================================================


def step_alibi_slopes(total_heads: int) -> torch.Tensor:
    """Return the Step1 ALiBi slopes for all heads, in FP32.

    This is the same formula as ``build_alibi_cache`` in the HF Step1 code.

    Example:
        >>> step_alibi_slopes(48).shape
        torch.Size([48])
    """
    n = 2 ** math.floor(math.log2(total_heads))
    m0 = 2.0 ** (-8.0 / n)
    slopes = torch.pow(torch.tensor(m0, dtype=torch.float64), torch.arange(1, n + 1))
    if n < total_heads:
        m1 = 2.0 ** (-4.0 / n)
        extra = torch.pow(
            torch.tensor(m1, dtype=torch.float64),
            torch.arange(1, 1 + 2 * (total_heads - n), 2),
        )
        slopes = torch.cat([slopes, extra])
    return slopes.to(torch.float32)


def build_prefill_alibi_bias(
    slopes: torch.Tensor,
    positions: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the prefill bias ``[num_heads, T, T]``. It holds the mask too.

    Query ``i`` sees key ``j`` when ``j <= i`` and both tokens are in the same
    sequence. Two tokens are in the same sequence when their position
    difference equals their index difference. This is true for packed prompts
    that each start at position 0, which is the case without prefix caching.

    Example:
        >>> b = build_prefill_alibi_bias(step_alibi_slopes(4), torch.arange(8),
        ...                              torch.bfloat16)
        >>> b.shape
        torch.Size([4, 8, 8])
    """
    T = positions.shape[0]
    idx = torch.arange(T, device=positions.device, dtype=torch.int32)
    dist = idx.view(T, 1) - idx.view(1, T)  # [T, T], i - j
    pos = positions.to(torch.int32)
    pos_dist = pos.view(T, 1) - pos.view(1, T)
    visible = (dist >= 0) & (pos_dist == dist)
    sqrt_dist = dist.clamp(min=0).to(torch.float32).sqrt()
    bias = -slopes.to(torch.float32).view(-1, 1, 1) * sqrt_dist.unsqueeze(0)
    bias = torch.where(
        visible.unsqueeze(0), bias, torch.full_like(bias, ALIBI_MASK_VALUE)
    )
    return bias.to(dtype)


def build_decode_alibi_bias(
    slopes: torch.Tensor,
    positions: torch.Tensor,
    batch_size: int,
    num_kv_heads: int,
    s_ctx: int,
    q_rows: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the decode bias ``[B * num_kv_heads, q_rows, s_ctx]``.

    Batch entry ``b * num_kv_heads + kvh`` holds the Q heads of KV head ``kvh``.
    Row ``g * S + s`` is Q head ``kvh * groups + g`` at decode token ``s``. The
    key ``j`` is visible when ``j <= positions[b, s]``. Rows after
    ``groups * S`` are padding and get a zero bias.

    Example:
        >>> b = build_decode_alibi_bias(step_alibi_slopes(3), torch.tensor([5, 9]),
        ...                             2, 1, 16, 128, torch.bfloat16)
        >>> b.shape
        torch.Size([2, 128, 16])
    """
    num_heads = slopes.shape[0]
    groups = num_heads // num_kv_heads
    S = positions.shape[0] // batch_size
    pos = positions.to(torch.int32).view(batch_size, 1, 1, S, 1)
    j = torch.arange(s_ctx, device=positions.device, dtype=torch.int32)
    dist = pos - j.view(1, 1, 1, 1, s_ctx)  # [B, 1, 1, S, s_ctx]
    sqrt_dist = dist.clamp(min=0).to(torch.float32).sqrt()
    slopes_g = slopes.to(torch.float32).view(1, num_kv_heads, groups, 1, 1)
    bias = -slopes_g * sqrt_dist  # [B, nkh, groups, S, s_ctx]
    bias = torch.where(dist >= 0, bias, torch.full_like(bias, ALIBI_MASK_VALUE))
    bias = bias.reshape(batch_size * num_kv_heads, groups * S, s_ctx)
    pad_rows = q_rows - groups * S
    if pad_rows > 0:
        bias = F.pad(bias, (0, 0, 0, pad_rows))
    return bias.to(dtype)


# =============================================================================
# Section 2: RMS Normalization
# <-- MODEL-SPECIFIC: Step1 uses standard RMSNorm with a weight
# =============================================================================


class Step1RMSNorm(nn.Module):
    """RMS Normalization (no mean subtraction, no bias)."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states, self.weight.shape, self.weight, self.variance_epsilon
        )


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, no RoPE, square-root ALiBi bias)
# =============================================================================


def tp_combine(tp_group, partial: torch.Tensor, is_prefill: bool) -> torch.Tensor:
    """Sum the per-rank partial outputs of a row-parallel projection.

    >>> PARALLELISM: reduce-scatter for prefill, all-reduce for decode <<<

    The collective adds the partials in FP32, and the sum goes back to the
    input dtype once. A BF16 collective would round each of the ``TP - 1``
    intermediate sums, where an unsharded projection rounds its sum once.

    Example:
        >>> out = tp_combine(get_tp_group(), partial, is_prefill=True)
        >>> out.dtype == partial.dtype
        True
    """
    dtype = partial.dtype
    partial = partial.to(torch.float32)
    if is_prefill:
        combined = tp_group.reduce_scatter(partial, dim=0)
    else:
        combined = tp_group.all_reduce(partial)
    return combined.to(dtype)


class Step1Attention(nn.Module):
    """GQA attention with TP head sharding and a square-root ALiBi bias.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - KV heads are replicated when there are fewer than the TP size (GQA)
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: QKV proj -> attention over the paged cache -> O proj -> all-reduce

    <-- MODEL-SPECIFIC:
    - No RoPE. The position signal is the ALiBi bias from the backbone.
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: Step1Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        _validate_tp_size(config, self.world_size)

        # >>> PARALLELISM: Head sharding calculation <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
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
        """Attach weight loaders for checkpoint -> parameter transformation.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        <-- MODEL-SPECIFIC: Step1 stores separate Q, K, V weights (no bias).
        """
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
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
        positions: torch.Tensor,
        alibi_bias: torch.Tensor,
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill or the decode path from the metadata.

        ``alibi_bias`` comes from ``Step1Model``. Its layout is different for
        prefill and for decode. See ``build_prefill_alibi_bias`` and
        ``build_decode_alibi_bias``.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(hidden_states, alibi_bias, attn_metadata)

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return self.forward_prefill(hidden_states, alibi_bias, attn_metadata)

    def _qkv(self, hidden_states: torch.Tensor):
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
        ).squeeze(0)
        return torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

    def _write_kv(self, k, v, attn_metadata, device):
        """Write the new K/V ([nkh, T, D]) into the paged cache.

        >>> PARALLELISM: The cache is per rank (TP sharded KV heads) <<<
        A pad slot goes to the null block (see ``paged_slot_indices``).
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank, dtype=torch.long, device=device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        alibi_bias: torch.Tensor,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: full-sequence flash attention with the ALiBi bias.

        Pipeline:
        1. QKV projection          >>> PARALLELISM: TP sharded heads <<<
        2. KV cache update         >>> PARALLELISM: per-rank cache <<<
        3. Flash attention          <-- MODEL-SPECIFIC: ALiBi bias, no RoPE
        4. Output projection       >>> PARALLELISM: reduce-scatter after O proj <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        layer_name = f"layers.{self.layer_idx}.self_attn"
        if attn_metadata[layer_name].get("kv_segment_size"):
            raise ValueError(SEGMENTED_PREFILL_ERROR)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # -- Step 1: QKV Projection -------------------------------------------
        q, k, v = self._qkv(hidden_states)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # -- Step 2: Update KV Cache ------------------------------------------
        self._write_kv(k, v, attn_metadata, hidden_states.device)

        # -- Step 3: Attention ------------------------------------------------
        # <-- MODEL-SPECIFIC: The bias holds the ALiBi term and the causal mask.
        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)

        attn_output = flash_attention_with_bias(
            q.transpose(1, 2),  # [Nh, Dh, T]
            k.transpose(1, 2),  # [Nh, Dh, T]
            v,  # [Nh, T, Dh]
            position_bias=alibi_bias,  # [Nh, T, T]
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [Nh, Dh, T]

        # -- Step 4: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)  # [1, T, H]
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = tp_combine(self.tp_group, attn_output, is_prefill=True)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        alibi_bias: torch.Tensor,
        attn_metadata: object,
    ):
        """Decode: flash attention over the paged KV cache with the ALiBi bias.

        The fused decode megakernel has no bias input, so this path uses
        attention_cte. Each kernel batch entry is one (request, KV head) pair.
        Its query rows are the ``groups * S`` Q rows of that KV head, padded
        to ``DECODE_Q_TILE``.

        >>> PARALLELISM: TP all-reduce after the O projection <<<
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, _ = hidden_states.shape
        S = tokens // B
        assert tokens == B * S

        nkh = self.num_key_value_heads_per_rank
        groups = self.num_key_value_groups
        rows = groups * S
        q_rows = alibi_bias.shape[1]

        hidden_states = hidden_states.to(self.dtype)

        # -- Step 1: QKV Projection -------------------------------------------
        q, k, v = self._qkv(hidden_states)

        # -- Step 2: Write the new tokens, then read the context --------------
        k_new = k.view(tokens, nkh, self.head_dim).transpose(0, 1)
        v_new = v.view(tokens, nkh, self.head_dim).transpose(0, 1)
        self._write_kv(k_new, v_new, attn_metadata, hidden_states.device)

        # A -1 entry is the null block. The bias masks those keys, because
        # they are after the current position.
        table = block_table[:, :max_blocks_per_seq].clamp(min=0).to(torch.long)
        S_ctx = table.shape[1] * block_size
        # [B, MB, nkh, bs, D] -> [B, nkh, MB * bs, D]
        k_ctx = (
            self.k_cache[table]
            .permute(0, 2, 1, 3, 4)
            .reshape(B * nkh, S_ctx, self.head_dim)
        )
        v_ctx = (
            self.v_cache[table]
            .permute(0, 2, 1, 3, 4)
            .reshape(B * nkh, S_ctx, self.head_dim)
        )

        # [B*S, Nh_r*D] -> [B, S, nkh, groups, D] -> [B*nkh, D, groups*S]
        q_k = (
            q.view(B, S, nkh, groups, self.head_dim)
            .permute(0, 2, 4, 3, 1)
            .reshape(B * nkh, self.head_dim, rows)
        )
        if q_rows > rows:
            q_k = F.pad(q_k, (0, q_rows - rows))

        # -- Step 3: Attention ------------------------------------------------
        attn_output = flash_attention_with_bias(
            q_k,  # [B*nkh, D, q_rows]
            k_ctx.transpose(1, 2).to(self.dtype),  # [B*nkh, D, S_ctx]
            v_ctx.to(self.dtype),  # [B*nkh, S_ctx, D]
            position_bias=alibi_bias,  # [B*nkh, q_rows, S_ctx]
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )  # [B*nkh, D, q_rows]

        # [B*nkh, D, rows] -> [B, nkh, D, groups, S] -> [nkh, groups, D, B, S]
        attn_output = (
            attn_output[:, :, :rows]
            .reshape(B, nkh, self.head_dim, groups, S)
            .permute(1, 3, 2, 0, 4)
            .reshape(nkh * groups, self.head_dim, tokens)
        )

        # -- Step 4: Output Projection ----------------------------------------
        output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        output = output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = tp_combine(self.tp_group, output, is_prefill=False)

        return output


def _validate_tp_size(config: Step1Config, tp_size: int) -> None:
    """Make sure that the heads, KV heads and MLP shard evenly over TP."""
    nh = config.num_attention_heads
    nkv = config.num_key_value_heads
    problems = []
    if nh % tp_size != 0:
        problems.append(f"num_attention_heads ({nh}) is not divisible by TP")
    if nkv % tp_size != 0 and tp_size % nkv != 0:
        problems.append(f"num_key_value_heads ({nkv}) and TP do not divide")
    if config.intermediate_size % tp_size != 0:
        problems.append(
            f"intermediate_size ({config.intermediate_size}) is not divisible by TP"
        )
    if config.vocab_size % tp_size != 0:
        problems.append(f"vocab_size ({config.vocab_size}) is not divisible by TP")
    if problems:
        raise ValueError(
            f"Tensor-parallel size {tp_size} is not valid for Step1: "
            f"{'; '.join(problems)}. For Step-Audio-EditX, use a TP size of "
            f"1, 2, 4, 8 or 16."
        )


# =============================================================================
# Section 4: MLP (Dense)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SwiGLU: down(silu(gate) * up))
# =============================================================================


class Step1MLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding."""

    def __init__(self, config: Step1Config):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )

        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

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
            output = tp_combine(self.tp_group, output, is_prefill)

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class Step1DecoderLayer(nn.Module):
    """hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual"""

    def __init__(self, config: Step1Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = Step1RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Step1RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Step1Attention(config, layer_idx=layer_idx)
        self.mlp = Step1MLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        alibi_bias: torch.Tensor,
        attn_metadata: object | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            alibi_bias=alibi_bias,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class Step1Model(nn.Module):
    """Step1 transformer backbone.

    >>> PARALLELISM: SP during prefill (scatter after embedding, gather at end) <<<

    <-- MODEL-SPECIFIC: The backbone builds the ALiBi bias once per step, in
    FP32 from the slopes of this rank. All layers use the same bias.
    """

    def __init__(self, config: Step1Config):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [Step1DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Step1RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # >>> PARALLELISM: The slopes are sharded with the Q heads <<<
        # The buffer is not persistent, because the checkpoint has no slopes.
        # The runner makes the model on the meta device, so this is only a
        # placeholder. load_weights() writes the real slopes.
        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        first_attn = self.layers[0].self_attn
        self.num_kv_heads_per_rank = first_attn.num_key_value_heads_per_rank
        self.register_buffer(
            "alibi_slopes",
            torch.empty(self.num_heads_per_rank, dtype=torch.float32),
            persistent=False,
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

    def rank_alibi_slopes(self, device: torch.device) -> torch.Tensor:
        """Return the FP32 slopes of the Q heads of this rank."""
        start = self.rank * self.num_heads_per_rank
        # Make the slopes on the CPU, also when a meta device context is active.
        with torch.device("cpu"):
            slopes = step_alibi_slopes(self.config.num_attention_heads)
        return slopes[start : start + self.num_heads_per_rank].to(device)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        meta0 = attn_metadata[first_layer_name]
        is_prefill = meta0["max_query_len"] > meta0["decode_token_threshold"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        dtype = hidden_states.dtype
        slopes = self.alibi_slopes.to(device=positions.device)

        # <-- MODEL-SPECIFIC: Build the ALiBi bias once for all layers.
        if is_prefill:
            alibi_bias = build_prefill_alibi_bias(slopes, positions, dtype)
        else:
            B = meta0["block_table_tensor"].shape[0]
            S = positions.shape[0] // B
            s_ctx = meta0["max_blocks_per_seq"] * meta0["block_size"]
            rows = (self.num_heads_per_rank // self.num_kv_heads_per_rank) * S
            q_rows = -(-rows // DECODE_Q_TILE) * DECODE_Q_TILE
            alibi_bias = build_decode_alibi_bias(
                slopes,
                positions,
                B,
                self.num_kv_heads_per_rank,
                s_ctx,
                q_rows,
                dtype,
            )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                alibi_bias=alibi_bias,
                attn_metadata=attn_metadata,
                is_prefill=is_prefill,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class Step1ForCausalLM(nn.Module):
    """Step1 model with an untied, column-parallel language model head."""

    def __init__(self, config: Step1Config):
        super().__init__()
        self.config = config
        self.model = Step1Model(config)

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
                "Step1 on Neuron does not support inputs_embeds. Give input_ids."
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
                f"Prompt length ({T}) is not valid for SP. It must be larger than "
                f"and divisible by world_size ({self.world_size})."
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
        config = Step1Config.from_configs(hf_config, neuron_config)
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
                    f"KV cache for layer {layer_name} is not initialized. Call "
                    f"bind_kv_cache with a cache for each layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the map from a parameter name to its HF checkpoint key(s).

        A parameter that is not in the map uses its own name as the key:
        ``model.embed_tokens.weight``, the norm weights and ``lm_head.weight``.
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            prefix = f"model.layers.{layer_id}"
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_proj.weight"
            )
            mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of each weight from the checkpoint."""
        mappings = self.checkpoint_mappings(len(self.model.layers))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The slopes are not in the checkpoint. Put them on the weight device.
        self.model.alibi_slopes = self.model.rank_alibi_slopes(device)
