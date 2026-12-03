# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Spark2.5 BF16 Implementation
============================

Annotated implementation of Spark2.5 (``Spark2_5ForCausalLM``) for the
Neuron native backend. The model-specific parts follow the ``modeling_spark.py``
of the checkpoint.

Spark2.5 has these differences from a Llama-style decoder:

- The residual stream is FP32. The embedding output is cast to FP32. Each
  norm output is cast back to BF16 before the attention, the MLP or the LM
  head, as the checkpoint's modeling code does.
- The layers alternate between sliding-window attention (window 512) and full
  attention (``layer_types``). Each layer type has its own RoPE theta.
- A full-attention layer rotates only the first ``head_dim * 0.25`` dimensions
  of each head (partial RoPE).
- A head-wise sigmoid gate (``g_proj``, one scalar for each head) scales the
  attention output before the output projection.
- The MLP is ``down(gelu(gate(x)) * up(x))`` with exact (erf) GELU.
- ``head_dim`` is 256. Decode uses the NKI attention block kernel without the
  fused output projection and without the in-kernel cache update, because the
  kernel supports these two steps only for ``head_dim <= 128``. The model
  writes the new K/V to the cache, applies the gate and calls the O proj
  kernel on 128-wide parts of each head.
- Prefill computes the fused QKV projection with the NKI QKV kernel, then
  applies the partial RoPE. The NKI QKV kernel also computes the head gate
  projection in prefill and decode. The gate weight has zero padding to 128
  columns.
- The MLP uses the NKI MLP kernel with exact GELU. Prefill splits the
  intermediate dimension into chunks that fit in the PSUM banks.
- The checkpoint stores one fused ``q_k_v_proj`` weight and ties the LM head
  to ``model.embedding.weight``.

Supported parallelism: TP, SP. Supported input modality: text.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    Spark2.5-specific. Change when porting.
"""

import logging
import math

import torch
from nkilib.core.utils.common_types import ActFnType, QKVOutputLayout
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.mlp import (
    _NUM_HW_PSUM_BANKS,
    _SRC_PROJ_INT_DIM_TILE_SIZE,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .attention_cte import prefill_flash_attention
from .config import FULL_ATTENTION, SLIDING_ATTENTION, Spark2_5Config

logger = logging.getLogger(__name__)

# The output projection kernel needs a head dimension of 128 or less. A head of
# 256 is two adjacent 128-wide parts of the same row of the O proj weight.
_O_PROJ_HEAD_TILE = 128

# The head gate projection has one output column for each local head (8 at
# TP 2). The model zero-pads the gate weight to one full tile of 128 columns,
# so that the NKI QKV kernel gets a full output tile. The model reads only the
# first columns of the result.
GATE_PROJ_PADDED_COLS = 128


def mlp_intermediate_chunks(intermediate_size: int) -> int:
    """Return the number of intermediate chunks for the prefill MLP kernel.

    The prefill (CTE) MLP kernel keeps one intermediate tile of 512 in each of
    the 8 PSUM banks. Thus it accepts an intermediate size of 4096 or less.
    The function returns the smallest divisor ``n`` of ``intermediate_size``
    that gives a chunk that the kernel accepts.

    Example:
        >>> mlp_intermediate_chunks(5120)
        2
        >>> mlp_intermediate_chunks(4096)
        1
    """
    for n in range(1, intermediate_size + 1):
        if intermediate_size % n:
            continue
        chunk = intermediate_size // n
        if math.ceil(chunk / _SRC_PROJ_INT_DIM_TILE_SIZE) <= _NUM_HW_PSUM_BANKS:
            return n
    return intermediate_size


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: FP32 compute. The output keeps the input dtype (FP32 on
# the residual stream).
# =============================================================================


class Spark2_5RMSNorm(nn.Module):
    """RMSNorm that computes in FP32, as the checkpoint's modeling code does."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float() * hidden_states).to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding (partial RoPE for each layer type)
# <-- MODEL-SPECIFIC
# =============================================================================


def compute_rope_cos_sin(
    positions: torch.Tensor, rope_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``cos`` and ``sin`` with the shape ``[T, rope_dim]``.

    The frequency layout is ``cat(freqs, freqs)`` (rotate_half style).

    Example:
        >>> cos, sin = compute_rope_cos_sin(torch.arange(4), 64, 5e6)
        >>> cos.shape
        torch.Size([4, 64])
    """
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, rope_dim, 2, dtype=torch.float32, device=positions.device)
            / rope_dim
        )
    )
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` dimensions of ``x`` in FP32.

    Args:
        x: ``[N, T, D]``
        cos, sin: ``[T, rope_dim]`` with ``rope_dim <= D``

    The other dimensions pass through. The result has the dtype of ``x``.
    """
    rope_dim = cos.shape[-1]
    x_f32 = x.float()
    c = cos.unsqueeze(0)
    s = sin.unsqueeze(0)
    if rope_dim < x.shape[-1]:
        x_rot = x_f32[..., :rope_dim]
        x_pass = x_f32[..., rope_dim:]
        x_rot = x_rot * c + _rotate_half(x_rot) * s
        out = torch.cat((x_rot, x_pass), dim=-1)
    else:
        out = x_f32 * c + _rotate_half(x_f32) * s
    return out.to(x.dtype)


class Spark2_5RotaryEmbedding(nn.Module):
    """Compute one ``(cos, sin)`` pair for each layer type."""

    def __init__(self, config: Spark2_5Config):
        super().__init__()
        self.params = {}
        for layer_type in sorted(set(config.layer_types)):
            self.params[layer_type] = (
                config.get_rope_dim(layer_type),
                config.get_rope_theta(layer_type),
            )

    def forward(
        self, positions: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {
            layer_type: compute_rope_cos_sin(positions, rope_dim, theta)
            for layer_type, (rope_dim, theta) in self.params.items()
        }


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (gated output, partial RoPE, sliding window)
# =============================================================================


class Spark2_5Attention(nn.Module):
    """GQA attention with a head-wise sigmoid output gate.

    >>> PARALLELISM: TP <<<
    - Q heads and gate heads are sharded across TP ranks.
    - KV heads are replicated when the TP degree is larger than the KV heads.
    - Prefill: all-gather input -> attention -> O proj -> reduce-scatter.
    - Decode: attention -> O proj -> all-reduce.

    <-- MODEL-SPECIFIC:
    - head_dim 256: the decode kernel returns the head outputs and the new
      K/V. The model applies the O proj and writes the cache.
    - The gate multiplies each head output before the O proj.
    - A sliding layer attends to the last ``sliding_window`` tokens.
    """

    def __init__(self, config: Spark2_5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_type(layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        # <-- MODEL-SPECIFIC: Sliding window for SWA layers, None for full layers
        self.sliding_window = (
            config.sliding_window if config.is_sliding(layer_idx) else None
        )

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: One gate scalar for each local head. The columns
        # after the local heads are zero padding for the NKI QKV kernel.
        if self.num_attention_heads_per_rank > GATE_PROJ_PADDED_COLS:
            raise ValueError(
                f"Spark2.5 has {self.num_attention_heads_per_rank} query heads on "
                f"each rank. The gate projection holds {GATE_PROJ_PADDED_COLS} or "
                "fewer. Increase the TP degree."
            )
        self.g_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, GATE_PROJ_PADDED_COLS, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Weight loaders handle TP sharding. <<<"""
        # <-- MODEL-SPECIFIC: The checkpoint stores Q, K and V in one tensor
        # (q_k_v_proj). The loader splits its rows and shards each part.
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
            self.g_proj_weight,
            sharding_weight_loader_with_padding(
                shard_dim=1,
                shard_size=self.num_attention_heads_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=1,
                padded_size=GATE_PROJ_PADDED_COLS,
                unpadded_size=self.num_attention_heads_per_rank,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # -- Shared helpers -------------------------------------------------------

    def _gate(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the BF16 head-wise sigmoid gate ``[B, S, Nh]`` of BF16 ``[B, S, H]``.

        The NKI QKV kernel computes the BF16 projection. It selects the CTE
        kernel for a prefill and the TKG kernel for a decode.

        <-- MODEL-SPECIFIC: The sigmoid computes in FP32, as the checkpoint's
        modeling code does.
        """
        gate_score = NF.qkv_proj(
            hidden_states, self.g_proj_weight, output_layout=QKVOutputLayout.BSD
        )[..., : self.num_attention_heads_per_rank]
        return torch.sigmoid(gate_score.float()).to(self.dtype)

    def _o_proj(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Apply the O proj kernel to the head outputs ``[B, Nh, D, S]``.

        Return the partial sum ``[B, S, H]`` of this rank as FP32.

        The kernel needs a head dimension of 128 or less. Split each head of
        256 into two adjacent parts of 128. The flat index ``n * D + d`` of
        each channel does not change, so the result is the same.
        """
        B, Nh, D, S = attn_output.shape
        attn_output = attn_output.reshape(
            B, Nh * D // _O_PROJ_HEAD_TILE, _O_PROJ_HEAD_TILE, S
        )
        output = NF.o_proj(attn_output, self.o_proj_weight, None)
        # The TP partial sums are reduced in FP32 and added to the FP32
        # residual stream.
        return output.float()

    def _project(
        self,
        hidden_states: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
    ):
        """Return q ``[Nh, T, D]`` and k and v ``[Nkv, T, D]`` for prefill.

        The NKI QKV (CTE) kernel computes the fused projection. The kernel
        cannot apply a partial RoPE, so the model applies it after the kernel.
        """
        tokens = hidden_states.shape[0]
        qkv = NF.qkv_proj(
            hidden_states.unsqueeze(0),
            self.qkv_proj_weight,
            output_layout=QKVOutputLayout.BSD,
        ).squeeze(0)  # [T, q_size + 2 * kv_size]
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

        # <-- MODEL-SPECIFIC: Partial RoPE in FP32
        cos, sin = rope
        q = apply_partial_rotary(q, cos, sin)
        k = apply_partial_rotary(k, cos, sin)
        return q, k, v

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Scatter K/V ``[Nkv, T, D]`` into the paged cache.

        The runner pads ``slot_mapping`` with -1. ``paged_slot_indices`` sends
        a padded token to the null block, which no sequence reads.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping.to(torch.long), block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        num_tokens = slot_mapping.shape[0]
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(num_tokens)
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
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(hidden_states, positions, rope, attn_metadata)

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, positions, rope, attn_metadata)

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Prefill: causal attention over the prompt (and the prior KV)."""
        hidden_states = hidden_states.to(self.dtype)
        q, k, v = self._project(hidden_states, rope)
        gate = self._gate(hidden_states.unsqueeze(0)).squeeze(0).transpose(0, 1)
        # gate: [Nh, T]

        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        block_size = meta["block_size"]
        kv_segment_size = meta.get("kv_segment_size")

        self._write_kv_cache(k, v, meta["slot_mapping"], block_size)

        if kv_segment_size:
            # Segmented prefill: the chunk attends to the cached prior tokens
            # through the full (not trimmed) block table, so no SWA position
            # offset applies.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
                sliding_window=self.sliding_window,
            )  # [Nh, D, T]
        else:
            # Native GQA: K and V keep Nkv heads. A sliding layer masks key j
            # for query i when i - j >= sliding_window, as the checkpoint's
            # sliding-window mask does.
            attn_output = prefill_flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                sliding_window=self.sliding_window,
            )  # [Nh, D, T]

        # <-- MODEL-SPECIFIC: Gate each head output
        attn_output = attn_output.to(self.dtype) * gate.unsqueeze(1)  # [Nh, D, T]

        attn_output = self._o_proj(attn_output.unsqueeze(0)).squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: paged attention, then the cache write, the gate and the O proj.

        On a NeuronCore the NKI attention block kernel (``NF.attention_decode``)
        computes the QKV projection, the partial RoPE and the paged attention.
        With ``head_dim`` 256, the kernel cannot apply the O proj or write the
        cache. Thus it returns the head outputs ``[B, Nh, D, S]`` and the new
        K/V. Off a NeuronCore (CPU mode), ``_decode_attention_torch`` computes
        the same three outputs. The model then writes the new K/V to the
        cache, applies the head-wise gate and calls the O proj kernel.

        Prior slot ``j`` of the block table is valid when
        ``swa_start <= j < pos_id``. The active token is the last key.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode
        nkh = self.num_key_value_heads_per_rank

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, self.hidden_size)

        # Positions in the frame of the (maybe trimmed) block table.
        pos_ids = positions.view(B, S_decode)
        swa_start_pos_ids = None
        if self.sliding_window is not None:
            # For an SWA layer, the runner trims the block table to the window
            # blocks and gives swa_kv_pos_offset = start_block * block_size.
            swa_kv_pos_offset = meta.get("swa_kv_pos_offset")
            if swa_kv_pos_offset is not None:
                pos_ids = pos_ids - swa_kv_pos_offset.view(B, 1)
                # A padded row has position 0 and a positive offset. Clamp it.
                pos_ids = torch.clamp(pos_ids, min=0)
            # The checkpoint keeps key j for query i when i - j < sliding_window.
            swa_start_pos_ids = torch.clamp(pos_ids - self.sliding_window + 1, min=0)

        cos, sin = rope
        if can_run_kernel(X):
            attn_output, K_new, V_new = self._decode_attention_kernel(
                X, cos, sin, block_table, pos_ids, swa_start_pos_ids
            )
        else:
            attn_output, K_new, V_new = self._decode_attention_torch(
                X, cos, sin, block_table, pos_ids, swa_start_pos_ids
            )

        # K_new: [D, B, Nkv, S]. V_new: [B, Nkv, S, D].
        K_new = K_new.reshape(self.head_dim, B, nkh, S_decode)
        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            K_new,
            V_new,
            meta["slot_mapping"],
            block_size,
            nkh,
            self.head_dim,
        )

        # <-- MODEL-SPECIFIC: Gate each head output. gate: [B, Nh, S]
        gate = self._gate(X).permute(0, 2, 1)
        attn_output = attn_output.to(self.dtype) * gate.unsqueeze(2)

        output = self._o_proj(attn_output).reshape(tokens, self.hidden_size)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output

    def _decode_attention_kernel(
        self,
        X: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_table: torch.Tensor,
        pos_ids: torch.Tensor,
        swa_start_pos_ids: torch.Tensor | None,
    ):
        """Run the NKI attention block kernel through ``NF.attention_decode``.

        The kernel rotates the first ``2 * rotary_half`` channels of each head
        and keeps the other channels (partial RoPE). It takes the shared 2D
        block table and converts it to its per-head KV mapping.
        """
        B, S_decode, _ = X.shape
        rotary_half = cos.shape[-1] // 2
        cos_kernel = (
            cos[:, :rotary_half]
            .reshape(B, S_decode, rotary_half)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :rotary_half]
            .reshape(B, S_decode, rotary_half)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        return NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            rmsnorm_QK_post_rope_enabled=False,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=None,
            softmax_scale=self.scaling,
            pos_ids=pos_ids.to(torch.float32),
            swa_start_pos_ids=(
                None
                if swa_start_pos_ids is None
                else swa_start_pos_ids.to(torch.float32)
            ),
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
        )  # [B, Nh, D, S], K_new, V_new

    def _decode_attention_torch(
        self,
        X: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_table: torch.Tensor,
        pos_ids: torch.Tensor,
        swa_start_pos_ids: torch.Tensor | None,
    ):
        """Compute the outputs of the decode kernel with torch (CPU mode).

        Returns:
            ``(attn_output [B, Nh, D, S], K_new [D, B, Nkv, S],
            V_new [B, Nkv, S, D])``, the layouts of ``NF.attention_decode``.

        The QKV projection and the attention scores are BF16 matmuls, the
        partial RoPE and the softmax are FP32, as in the checkpoint's modeling
        code. Each active token attends to the valid prior slots of its row
        and to the active tokens up to itself.
        """
        B, S, _ = X.shape
        nh = self.num_attention_heads_per_rank
        nkh = self.num_key_value_heads_per_rank
        D = self.head_dim

        qkv = torch.matmul(X, self.qkv_proj_weight)  # [B, S, q + 2 kv]
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [heads, B * S, D] for apply_partial_rotary
        q = q.reshape(B * S, nh, D).transpose(0, 1)
        k = k.reshape(B * S, nkh, D).transpose(0, 1)
        v = v.reshape(B, S, nkh, D).transpose(1, 2)  # [B, Nkv, S, D]
        q = apply_partial_rotary(q, cos, sin).reshape(nh, B, S, D).permute(1, 0, 2, 3)
        k = apply_partial_rotary(k, cos, sin).reshape(nkh, B, S, D).permute(1, 0, 2, 3)

        # Gather the prior K/V of each row: [B, Nkv, S_ctx, D].
        blocks = torch.clamp(block_table.to(torch.long), min=0)
        num_blocks_per_seq = blocks.shape[1]
        block_len = self.k_cache.shape[2]
        s_ctx = num_blocks_per_seq * block_len
        k_prior = (self.k_cache[blocks].to(self.dtype).permute(0, 2, 1, 3, 4)).reshape(
            B, nkh, s_ctx, D
        )
        v_prior = (self.v_cache[blocks].to(self.dtype).permute(0, 2, 1, 3, 4)).reshape(
            B, nkh, s_ctx, D
        )

        keys = torch.cat([k_prior, k], dim=2).repeat_interleave(
            self.num_key_value_groups, dim=1
        )
        values = torch.cat([v_prior, v], dim=2).repeat_interleave(
            self.num_key_value_groups, dim=1
        )

        # Mask [B, S, S_ctx + S]: prior slot j is valid when
        # swa_start <= j < pos_id; active token a is valid for query s <= a.
        slots = torch.arange(s_ctx, device=X.device).view(1, 1, s_ctx)
        prior_valid = slots < pos_ids.to(torch.long).unsqueeze(-1)
        if swa_start_pos_ids is not None:
            prior_valid = prior_valid & (
                slots >= swa_start_pos_ids.to(torch.long).unsqueeze(-1)
            )
        active_valid = torch.ones(S, S, dtype=torch.bool, device=X.device).tril()
        valid = torch.cat(
            [prior_valid, active_valid.unsqueeze(0).expand(B, S, S)], dim=-1
        ).unsqueeze(1)

        scores = torch.matmul(q, keys.transpose(-2, -1)) * self.scaling
        scores = scores.float().masked_fill(~valid, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(self.dtype)
        attn_output = torch.matmul(probs, values)  # [B, Nh, S, D]

        K_new = k.permute(3, 0, 1, 2)  # [D, B, Nkv, S]
        return attn_output.transpose(2, 3), K_new, v


# =============================================================================
# Section 4: MLP (Dense, exact GELU)
# =============================================================================


class Spark2_5MLP(nn.Module):
    """Dense MLP ``down(gelu(gate(x)) * up(x))`` with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather -> compute -> reduce-scatter (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC: Exact (erf) GELU through ``NF.mlp`` with
    ``ActFnType.GELU``. Decode sends all of the intermediate dimension to the
    kernel. The prefill kernel accepts an intermediate size of 4096 or less, so
    prefill splits the rank shard into chunks and adds the chunk outputs. The
    down projection is linear, so the sum is the full result.
    """

    def __init__(self, config: Spark2_5Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )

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

        self.num_prefill_chunks = mlp_intermediate_chunks(
            self.intermediate_size_per_rank
        )
        self.prefill_chunk_size = (
            self.intermediate_size_per_rank // self.num_prefill_chunks
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: down(gelu(gate) * up) with BF16 input
        hidden_states = hidden_states.to(self.gate_proj_weight.dtype)
        if not is_prefill:
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                act_fn=ActFnType.GELU,
            ).float()
        else:
            output = None
            for i in range(self.num_prefill_chunks):
                a = i * self.prefill_chunk_size
                b = a + self.prefill_chunk_size
                part = NF.mlp(
                    hidden_states,
                    self.gate_proj_weight[:, a:b].contiguous(),
                    self.up_proj_weight[:, a:b].contiguous(),
                    self.down_proj_weight[a:b, :],
                    act_fn=ActFnType.GELU,
                ).float()
                output = part if output is None else output + part

        # >>> PARALLELISM: Combine TP shards <<<
        # The TP partial sums are reduced in FP32 and added to the FP32
        # residual stream.
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: FP32 residual and BF16 sublayer inputs.
# =============================================================================


def decoder_layer_checkpoint_mappings(layer_idx: int) -> dict[str, str]:
    """Return the map from each decoder-layer parameter name to its checkpoint key.

    The parameter names are relative to ``Spark2_5DecoderLayer``. The
    checkpoint keys are the full keys of the checkpoint.

    Example:
        >>> decoder_layer_checkpoint_mappings(0)["self_attn.qkv_proj_weight"]
        'model.layers.0.self_attn.q_k_v_proj.weight'
    """
    prefix = f"model.layers.{layer_idx}"
    # <-- MODEL-SPECIFIC: Fused q_k_v_proj, g_proj and out_proj names
    mappings = {
        "self_attn.qkv_proj_weight": f"{prefix}.self_attn.q_k_v_proj.weight",
        "self_attn.g_proj_weight": f"{prefix}.self_attn.g_proj.weight",
        "self_attn.o_proj_weight": f"{prefix}.self_attn.out_proj.weight",
    }
    for norm in ("input_layernorm", "post_attention_layernorm"):
        mappings[f"{norm}.weight"] = f"{prefix}.{norm}.weight"
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mappings[f"mlp.{proj}_weight"] = f"{prefix}.mlp.{proj}.weight"
    return mappings


class Spark2_5DecoderLayer(nn.Module):
    """hidden(FP32) -> norm -> attn -> +residual -> norm -> MLP -> +residual.

    Prefill and decode cast each norm output to BF16, as the checkpoint's
    modeling code does.
    """

    def __init__(self, config: Spark2_5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_type(layer_idx)
        self.dtype = config.torch_dtype
        self.input_layernorm = Spark2_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Spark2_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Spark2_5Attention(config, layer_idx=layer_idx)
        self.mlp = Spark2_5MLP(config)

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rope: dict[str, tuple[torch.Tensor, torch.Tensor]],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        # The norm output is FP32. Round the sublayer inputs to BF16, as the
        # checkpoint's modeling code does.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states).to(self.dtype)
        hidden_states = self.self_attn(
            hidden_states,
            positions=positions,
            rope=rope[self.layer_type],
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states).to(self.dtype)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states
        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class Spark2_5Model(nn.Module):
    """Spark2.5 transformer backbone.

    >>> PARALLELISM: SP <<<
    - Prefill: the embedding scatters the tokens across TP ranks. The final
      hidden states are all-gathered.
    - Decode: no SP.
    """

    def __init__(self, config: Spark2_5Config):
        super().__init__()
        self.config = config
        self.dtype = config.torch_dtype

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        # <-- MODEL-SPECIFIC: The checkpoint name is "model.embedding".
        self.embedding = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embedding.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embedding.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [
                Spark2_5DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Spark2_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Spark2_5RotaryEmbedding(config)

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

        hidden_states = self.embedding(input_ids, scatter_tokens=is_prefill, rank=rank)
        # <-- MODEL-SPECIFIC: FP32 residual stream
        hidden_states = hidden_states.float()

        rope = self.rotary_emb(positions)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                rope=rope,
                attn_metadata=attn_metadata,
            )

        # <-- MODEL-SPECIFIC: The final norm computes in FP32, and its output
        # is rounded to BF16 for the LM head, as the checkpoint's modeling
        # code does.
        hidden_states = self.norm(hidden_states).to(self.dtype)

        # >>> PARALLELISM: SP - all-gather to reconstruct the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class Spark2_5ForCausalLM(nn.Module):
    """Spark2.5 with a column-parallel BF16 LM head tied to the embedding."""

    def __init__(self, config: Spark2_5Config):
        super().__init__()
        self.config = config
        self.model = Spark2_5Model(config)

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
            raise ValueError("Spark2.5 does not support inputs_embeds. Send token IDs.")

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
                f"Prompt length {T} is not valid for SP with world_size "
                f"{self.world_size}. Use a prefill bucket that is larger than "
                "world_size and divisible by world_size."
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

        # >>> PARALLELISM: Gather sharded logits for logprobs <<<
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
        config = Spark2_5Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    # <-- MODEL-SPECIFIC: SWA layers declare the window
                    sliding_window_size=attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Check the KV spec of the model."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str]:
        """Return the map from each parameter name to its checkpoint key."""
        mappings = {
            "model.embedding.weight": "model.embedding.weight",
            "model.norm.weight": "model.norm.weight",
        }
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            for name, key in decoder_layer_checkpoint_mappings(layer_id).items():
                mappings[f"{prefix}.{name}"] = key

        # <-- MODEL-SPECIFIC: Tied LM head. The checkpoint has no lm_head key.
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embedding.weight"
        else:
            mappings["lm_head.weight"] = "lm_head.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        missing = [
            name for name, _ in self.named_parameters() if name not in rank_sharded
        ]
        if missing:
            raise RuntimeError(
                f"The checkpoint load gave no tensor for {len(missing)} parameters, "
                f"for example {missing[:4]}. Check the checkpoint mappings."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)


__all__ = [
    "FULL_ATTENTION",
    "SLIDING_ATTENTION",
    "Spark2_5ForCausalLM",
    "Spark2_5Model",
    "apply_partial_rotary",
    "compute_rope_cos_sin",
    "decoder_layer_checkpoint_mappings",
]
