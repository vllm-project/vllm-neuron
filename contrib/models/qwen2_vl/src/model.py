# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2-VL text decoder (BF16)
============================

The text decoder of ``Qwen2VLForConditionalGeneration`` for the native route,
with the LM head and the on-device sampler. The model takes text input only:
the vision encoder (``visual``) is not implemented, and its checkpoint tensors
are not loaded.

Text decoder:
  - GQA attention with a bias on Q, K and V. The O projection has no bias.
  - No QK norm.
  - M-RoPE with sections (not interleaved). mrope_section gives the number of
    frequency pairs for the temporal, height and width axes, in this order.
    For text input the three axes have the same position, so M-RoPE equals
    1D RoPE.
  - SwiGLU MLP, RMSNorm, tied word embeddings.
  - Each rank holds the full O projection and MLP weights. Thus the text
    decoder has no bf16 TP partial sum.
  - The projection weights keep a zero-padded hidden dim
    (``padded_hidden_size``). The decode attention kernel and the MLP kernel
    shard the hidden dim over the LNC degree, and 896 / 128 = 7 tiles do not
    divide by LNC 2.

The module does not import the HF transformers library.

Markers:
  # >>> PARALLELISM: ... <<<   Tensor- and sequence-parallel code.
  # <-- MODEL-SPECIFIC: ...    Code that is specific to Qwen2-VL.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    build_per_head_slot_mapping,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import Qwen2VLTextConfig
from .weight_loaders import text_qkv_bias_loader, zero_pad_loader


# HF checkpoint prefix of the text decoder (transformers 4.x layout).
HF_TEXT_PREFIX = "model"

# Row count of each prefill chunk of the text MLP. nkilib sends a call with
# 96 rows or fewer to the TKG path of the MLP kernel. The TKG path can tile
# the full intermediate dim. See Qwen2VLTextMLP.forward.
_MLP_TKG_CHUNK = 64


def padded_hidden_size(hidden_size: int) -> int:
    """Return ``hidden_size`` rounded up to a multiple of ``128 * LNC``.

    The decode attention kernel and the decode MLP kernel shard the
    ``H // 128`` partition tiles over the LNC degree. H=896 gives 7 tiles,
    which LNC2 cannot divide. The text projection weights keep zero rows or
    zero columns to this size, so that the kernels can run. The function
    returns ``hidden_size`` when no padding is necessary.

    Example:
        >>> padded_hidden_size(896)  # at LNC2
        1024
    """
    tile = 128 * get_logical_nc_config()
    return -(-hidden_size // tile) * tile


def tp_head_layout(
    num_attention_heads: int, num_key_value_heads: int, world_size: int
) -> tuple[int, int, int]:
    """Return the Q heads, the KV heads and the KV replicas of each TP rank.

    The Q heads split over the ranks. The KV heads split over the ranks when
    the TP size is smaller than the KV head count. Otherwise each rank holds
    one KV head, and ``world_size // num_key_value_heads`` ranks hold the same
    one.

    Raises:
        ValueError: If the TP size does not divide the Q heads, or does not
            divide (or is not a multiple of) the KV heads.

    Example:
        >>> tp_head_layout(14, 2, 2)
        (7, 1, 1)
    """
    if num_attention_heads % world_size != 0:
        raise ValueError(
            f"num_attention_heads {num_attention_heads} is not divisible by "
            f"the TP size {world_size}. Use a TP size that divides it."
        )
    q_per_rank = num_attention_heads // world_size
    if world_size >= num_key_value_heads:
        if world_size % num_key_value_heads != 0:
            raise ValueError(
                f"TP size {world_size} is not a multiple of "
                f"num_key_value_heads {num_key_value_heads}. "
                "Use a TP size that is a multiple of it."
            )
        return q_per_rank, 1, world_size // num_key_value_heads
    if num_key_value_heads % world_size != 0:
        raise ValueError(
            f"num_key_value_heads {num_key_value_heads} is not divisible by "
            f"the TP size {world_size}. Use a TP size that divides it."
        )
    return q_per_rank, num_key_value_heads // world_size, 1


# ---------------------------------------------------------------------------
# Section 1: RMSNorm
# ---------------------------------------------------------------------------


class Qwen2VLTextRMSNorm(nn.Module):
    """RMSNorm of the Qwen2 text decoder."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The same steps as the HF Qwen2 RMSNorm: normalize in fp32, round to
        # the input dtype, then scale by the weight in that dtype.
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# ---------------------------------------------------------------------------
# Section 2: M-RoPE with sections
# ---------------------------------------------------------------------------
# HF Qwen2-VL computes cos/sin for each of the 3 axes on the full head_dim.
# Then it takes contiguous sections: the first mrope_section[0] frequency
# pairs come from the temporal axis, the next mrope_section[1] pairs from the
# height axis, and the last mrope_section[2] pairs from the width axis. The
# same selection applies to the two halves of head_dim. This module returns
# the half-dim [T, head_dim / 2] values. The attention doubles them.


class Qwen2VLTextRotaryEmbedding(nn.Module):
    """M-RoPE for Qwen2-VL. Returns ``(cos, sin)``, each ``[T, head_dim / 2]``."""

    inv_freq: torch.Tensor

    def __init__(self, config: Qwen2VLTextConfig):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(config.mrope_section)

    def forward(
        self,
        position_ids: torch.Tensor,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin from the position IDs.

        Args:
            position_ids: ``[T]`` for text only, or ``[3, T]`` for M-RoPE.
            device: Not used. The argument keeps the Llama call convention.
            dtype: Output dtype.

        Returns:
            ``(cos, sin)``, each ``[T, head_dim / 2]``.
        """
        if position_ids.ndim == 1:
            position_ids = position_ids[None, :].expand(3, -1)
        # [3, T, half] = [3, T, 1] * [half]
        freqs = position_ids[..., None].float() * self.inv_freq.float()
        freqs = self.select_sections(freqs, self.mrope_section)
        return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)

    @staticmethod
    def select_sections(freqs: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        """Take contiguous T, H and W sections from ``freqs [3, T, half]``.

        Returns:
            ``[T, half]``.
        """
        chunks = torch.split(freqs, mrope_section, dim=-1)
        return torch.cat([chunk[i % 3] for i, chunk in enumerate(chunks)], dim=-1)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------


class Qwen2VLTextAttention(nn.Module):
    """GQA attention with a QKV bias.

    Parallelism:
    - Q/K/V heads sharded across TP ranks. KV heads are replicated when the
      TP size is larger than the number of KV heads.
    - Prefill: SP all-gather -> QKV and attention on the heads of the rank
      -> head all-gather -> O projection of the SP slice with the full weight.
    - Decode: fused megakernel without the O projection -> head all-gather
      -> O projection with the full weight on each rank.
    - Each rank holds the full O projection weight, so no phase has a bf16
      TP partial sum.
    """

    def __init__(self, config: Qwen2VLTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding calculation <<<
        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        ) = tp_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        self.q_size = self.num_attention_heads_per_rank * self.head_dim
        self.kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = self.q_size + 2 * self.kv_size
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        # The weights hold a zero-padded hidden dim. See padded_hidden_size.
        self.padded_hidden_size = padded_hidden_size(self.hidden_size)
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.padded_hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Qwen2 has a bias on Q, K and V.
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        # Each rank holds the full O projection. The ranks all-gather the
        # attention heads, and each rank applies the full projection. Thus the
        # O projection has no bf16 TP partial sum in prefill or in decode.
        self.o_proj_weight = nn.Parameter(
            torch.empty(
                self.num_attention_heads * self.head_dim,
                self.padded_hidden_size,
                dtype=self.dtype,
            )
        )

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Weight loaders handle the TP sharding. <<<"""
        set_weight_loader(
            self.qkv_proj_weight,
            zero_pad_loader(
                fused_qkv_weight_loader(
                    q_size=self.q_size,
                    kv_size=self.kv_size,
                    shard_dim=1,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                    num_kv_replicas=self.num_kv_replicas,
                ),
                tuple(self.qkv_proj_weight.shape),
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            text_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        # One shard of the full size gives the same full tensor on each rank.
        set_weight_loader(
            self.o_proj_weight,
            zero_pad_loader(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.num_attention_heads * self.head_dim,
                    num_shards=1,
                    is_storage_transposed=True,
                ),
                tuple(self.o_proj_weight.shape),
            ),
        )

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

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj (with bias and RoPE) -> flash attention -> O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        # The first hidden_size rows of the padded weight are a contiguous view.
        qkv_weights = self.qkv_proj_weight[: self.hidden_size]
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=qkv_weights,
            bias=self.qkv_proj_bias.unsqueeze(0),
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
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

        # Write the KV cache.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        put_index = (
            block_indices.repeat(nkh),
            head_indices,
            position_indices.repeat(nkh),
        )
        self.k_cache.index_put_(put_index, k.reshape(-1, self.head_dim))
        self.v_cache.index_put_(put_index, v.reshape(-1, self.head_dim))

        if kv_segment_size:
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
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # The attention output is [heads_per_rank, d_head, T]. The ranks
        # all-gather the heads, which is exact. Each rank then applies the full
        # O projection to its sequence slice. This gives the SP layout with no
        # reduce-scatter. A TP shard of the O projection gives a partial sum,
        # and each rank rounds it to bf16 before the reduce-scatter.
        # >>> PARALLELISM: All-gather the heads, then keep the SP slice. <<<
        if self.world_size > 1:
            attn_output = self.tp_group.all_gather(attn_output, dim=0)
            attn_output = shard_select(attn_output, 2, self.tp_group)
        attn_output = attn_output.contiguous().unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight).squeeze(0)
        # The padded output columns are zero. Remove them.
        return attn_output[..., : self.hidden_size].contiguous()

    def _decode_cos_sin(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        B: int,
        S_decode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Change ``[T, head_dim / 2]`` cos/sin to the kernel layout ``[half_d, B, S]``."""
        cos, sin = position_embeddings
        half_d = self.head_dim // 2

        def _layout(x: torch.Tensor) -> torch.Tensor:
            return (
                x[:, :half_d]
                .view(B, S_decode, half_d)
                .permute(2, 0, 1)
                .contiguous()
                .to(self.dtype)
            )

        return _layout(cos), _layout(sin)

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused megakernel with the QKV bias and RoPE."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count {tokens} is not a multiple of the batch size "
                f"{B}. Check the decode bucket configuration."
            )

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank
        # The kernel shards the H // 128 partition tiles over the LNC degree.
        # H=896 gives 7 tiles, so give the kernel X with columns to the padded
        # hidden size. The pad columns meet the pad weight rows.
        X = hidden_states.view(B, S_decode, hidden)
        W_qkv = self.qkv_proj_weight
        bias_qkv = self.qkv_proj_bias.unsqueeze(0)
        hidden_dim_actual = hidden
        if self.padded_hidden_size > hidden:
            # Fold the QKV bias into the matmul. Column `hidden` of X holds 1.0,
            # and row `hidden` of W_qkv holds the bias. The kernel then adds the
            # bias in the fp32 accumulation and rounds xW + b to bf16 one time,
            # as HF does. The kernel bias input can round xW to bf16 before the
            # add, which rounds two times.
            ones = torch.ones(B, S_decode, 1, dtype=X.dtype, device=X.device)
            X = torch.nn.functional.pad(
                torch.cat([X, ones], dim=-1),
                (0, self.padded_hidden_size - hidden - 1),
            )
            W_qkv = torch.cat([W_qkv[:hidden], bias_qkv, W_qkv[hidden + 1 :]], dim=0)
            bias_qkv = None
            # The bias column is not zero padding. The kernel must contract
            # over the full padded hidden dim.
            hidden_dim_actual = None
        cos_kernel, sin_kernel = self._decode_cos_sin(position_embeddings, B, S_decode)
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # The kernel folds the 4D cache into a [num_blocks * nkh] pool. The
        # per-head table and the per-head slots use the same block numbering.
        active_blocks_table = build_per_head_block_table(block_table, nkh)
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=hidden_dim_actual,
            W_qkv=W_qkv,
            bias_qkv=bias_qkv,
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
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # The kernel returns the attention heads [B, heads_per_rank, d_head, S]
        # without the O projection. An O projection on each rank gives a TP
        # partial sum, and each rank rounds it to bf16 before the all-reduce.
        # The head all-gather is exact, so the full O projection rounds one
        # time, as the HF O projection does.
        # >>> PARALLELISM: All-gather the heads. Rank order is head order. <<<
        if self.world_size > 1:
            output = self.tp_group.all_gather(output, dim=1)
        output = NF.o_proj(output, self.o_proj_weight)
        # The padded output columns are zero. Remove them.
        return output.reshape(tokens, self.padded_hidden_size)[:, :hidden]


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class Qwen2VLTextMLP(nn.Module):
    """SwiGLU MLP with the full weights on each rank. No bias.

    Prefill applies the MLP to the SP sequence slice of the rank. Decode
    applies it to all decode tokens. Neither phase has a collective.
    """

    def __init__(self, config: Qwen2VLTextConfig, layer_idx: int = 0):
        super().__init__()

        def _param(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(rows, cols, dtype=config.torch_dtype))

        # The weights hold a zero-padded hidden dim. See padded_hidden_size.
        self.hidden_size = config.hidden_size
        self.padded_hidden_size = padded_hidden_size(config.hidden_size)
        self.layer_idx = layer_idx
        # Each rank holds the full weights, so the output has no TP partial
        # sum and rounds to bf16 one time, as the HF MLP does. With TP shards,
        # each rank rounds its partial sum to bf16, and the collective adds
        # the rounded partials. At TP 2, the full weights use about 360 MB
        # more on each rank than the shards.
        self.gate_proj_weight = _param(
            self.padded_hidden_size, config.intermediate_size
        )
        self.up_proj_weight = _param(self.padded_hidden_size, config.intermediate_size)
        self.down_proj_weight = _param(
            config.intermediate_size, self.padded_hidden_size
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Load the full weights. One shard of the full size gives the full tensor."""
        full_size = self.gate_proj_weight.shape[1]
        gate_up_loader = sharding_weight_loader(
            shard_dim=1, shard_size=full_size, num_shards=1, is_storage_transposed=True
        )
        down_loader = sharding_weight_loader(
            shard_dim=0, shard_size=full_size, num_shards=1, is_storage_transposed=True
        )
        for param, loader in (
            (self.gate_proj_weight, gate_up_loader),
            (self.up_proj_weight, gate_up_loader),
            (self.down_proj_weight, down_loader),
        ):
            set_weight_loader(param, zero_pad_loader(loader, tuple(param.shape)))

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # The weights keep a zero-padded hidden dim, because LNC2 cannot divide
        # the 7 partition tiles of H=896. Give the input zero columns to the
        # padded hidden size.
        hidden = hidden_states.shape[-1]
        if self.padded_hidden_size != hidden:
            hidden_states = torch.nn.functional.pad(
                hidden_states, (0, self.padded_hidden_size - hidden)
            )
        weights = (self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight)

        # The CTE path of NF.mlp allows 8 PSUM banks, and the full intermediate
        # dim of 4864 needs 10 banks. The TKG path tiles the intermediate dim.
        # Thus prefill sends chunks of _MLP_TKG_CHUNK rows to the TKG path.
        # >>> PARALLELISM: Each rank computes its SP slice. No collective. <<<
        tokens = hidden_states.shape[0]
        chunk = _MLP_TKG_CHUNK if is_prefill else tokens
        outputs = [
            NF.mlp(hidden_states[start : start + chunk], *weights)
            for start in range(0, tokens, chunk)
        ]
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        # The padded output columns are zero. Remove them.
        return output[:, :hidden].contiguous()


# ---------------------------------------------------------------------------
# Section 5: Decoder layer and backbone
# ---------------------------------------------------------------------------


class Qwen2VLTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm -> attention -> RMSNorm -> MLP."""

    def __init__(self, config: Qwen2VLTextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen2VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen2VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen2VLTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen2VLTextMLP(config, layer_idx=layer_idx)
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]

        # The residual stream stays in the model dtype (BF16), as in HF.
        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states),
            is_prefill=not is_decode,
        )
        return residual + hidden_states


class Qwen2VLTextModel(nn.Module):
    """Qwen2-VL text backbone: embedding -> decoder layers -> final norm."""

    def __init__(self, config: Qwen2VLTextConfig):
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
        self.layers = nn.ModuleList(
            [
                Qwen2VLTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen2VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen2VLTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Backbone forward.

        Args:
            input_ids: Token IDs.
            positions: Sequential positions for the KV cache.
            rotary_position_ids: M-RoPE positions ``[3, T]`` or ``[T]``. When
                None, the RoPE uses ``positions``: for text input the three
                M-RoPE axes have the same position.
            attn_metadata: Attention metadata dict.
            rank: TP rank tensor.
        """
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        if rotary_position_ids is None:
            rotary_position_ids = positions
        position_embeddings = self.rotary_emb(
            rotary_position_ids, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Top-level model
# ---------------------------------------------------------------------------


def build_text_weight_mappings(
    num_layers: int, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each text parameter name to its HF checkpoint key or keys.

    Example:
        >>> m = build_text_weight_mappings(24, True)
        >>> m["lm_head.weight"]
        'model.embed_tokens.weight'
    """
    p = HF_TEXT_PREFIX
    mappings: dict[str, str | list[str]] = {}
    for i in range(num_layers):
        hf = f"{p}.layers.{i}"
        ours = f"language_model.layers.{i}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.qkv_proj_bias"] = [
            f"{hf}.self_attn.q_proj.bias",
            f"{hf}.self_attn.k_proj.bias",
            f"{hf}.self_attn.v_proj.bias",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{hf}.post_attention_layernorm.weight"
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
    mappings["language_model.embed_tokens.weight"] = f"{p}.embed_tokens.weight"
    mappings["language_model.norm.weight"] = f"{p}.norm.weight"
    mappings["lm_head.weight"] = (
        f"{p}.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
    )
    return mappings


class Qwen2VLTextForCausalLM(nn.Module):
    """Qwen2-VL text decoder with the LM head and the on-device sampler."""

    def __init__(self, config: Qwen2VLTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config
        self.language_model = Qwen2VLTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size {config.vocab_size} is not divisible by the TP size "
                f"{self.world_size}. Use a TP size that divides it."
            )
        # >>> PARALLELISM: Column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )
        self.sampler = None
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> "Qwen2VLTextForCausalLM":
        """Build the model from the HF config and the Neuron config."""
        return cls(Qwen2VLTextConfig.from_configs(hf_config, neuron_config))

    # ── Forward ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} is not a multiple of the TP size "
                f"{self.world_size} that is larger than the TP size. "
                "Use prefill buckets that are multiples of the TP size."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            rotary_position_ids=rotary_position_ids,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # >>> PARALLELISM: Gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: The KV spec uses the head counts of each rank <<<

    def get_kv_spec(self):
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.language_model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the bind."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ──────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text weights from the checkpoint.

        Each parameter must have a checkpoint tensor. The function raises an
        error if a parameter has no tensor. The vision tensors of the
        checkpoint (``visual.*``) have no mapping and are not read.
        """
        mappings = build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        if result.missing_keys:
            raise RuntimeError(
                f"Weights are missing for {len(result.missing_keys)} parameters, "
                f"for example {result.missing_keys[:4]}. Check the checkpoint keys."
            )
        target_dtype = self.config.torch_dtype
        state_dict = {
            name: t if t.dtype == target_dtype else t.to(target_dtype)
            for name, t in result.state_dict.items()
        }
        self.load_state_dict(state_dict, strict=False, assign=True)
