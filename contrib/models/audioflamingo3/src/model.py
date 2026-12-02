# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Audio Flamingo 3 composed model (BF16).

``AudioFlamingo3ForConditionalGeneration``: the audio encoder and projector,
the Qwen2 text decoder, and the merge of the audio embeddings into the
``<sound>`` positions. Music Flamingo uses the same architecture.

The text decoder is a Qwen2 decoder: GQA with 28 Q heads and 4 KV heads,
head_dim 128, a Q, K and V bias, no QK-norm, a SiLU gated MLP, 1D RoPE (theta
1e6) and an untied lm_head.

Kernel paths (text decoder):
  - Prefill: ``NF.qkv_proj`` (fused RMSNorm, QKV bias and RoPE),
    ``NF.flash_attention`` or ``NF.segmented_attention``, ``NF.o_proj``,
    ``NF.mlp`` (CTE).
  - Decode: ``NF.attention_decode`` (fused attention block with the QKV bias
    and the in-kernel cache update), ``NF.mlp`` (TKG, fused residual add and
    RMSNorm).

The MLP intermediate size on each rank (9472 at TP 2) is larger than the CTE
kernel limit of 8 PSUM banks of 512 columns. The model stores the MLP weights
as 3 intermediate slices (3200, 3200, 3072). Each slice is in the kernel
limit. The sum of the slice outputs is the full MLP output, because the down
projection is linear in the intermediate dimension.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Audio Flamingo 3 specific.
"""

from __future__ import annotations

import logging
import math
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .audio_encoder import AudioFlamingo3Encoder
from .audio_helpers import merge_audio_embeddings
from .config import (
    NUM_MEL_FRAMES_PER_WINDOW,
    AudioFlamingo3Config,
    AudioFlamingo3TextConfig,
    conv_output_len,
    encoder_block_buckets,
    mlp_intermediate_slices,
    pooled_output_len,
)
from .weight_loaders import (
    mlp_column_slice_loader,
    mlp_row_slice_loader,
    text_qkv_bias_loader,
)

logger = logging.getLogger(__name__)

# HF checkpoint prefixes.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def audio_cache_write_indices(
    embed_lens: list[int],
    windows_per_item: list[int],
    item_cache_blocks: list[list[int]],
    cache_block_size: int,
    scratch_block_id: int,
    num_blocks: int,
    window_embeds: int,
) -> torch.Tensor:
    """Map each encoder output row to its flat encoder-cache row.

    The encoder gives ``window_embeds`` rows for each of its ``num_blocks``
    blocks, one window for each block. The embeddings of an item are the
    valid rows of its windows, in order, and the item stores them densely in
    its cache blocks: embedding ``j`` of the item goes to row
    ``blocks[j // cache_block_size] * cache_block_size + j % cache_block_size``.
    The other rows (the pad tail of a partial window and the rows of a padding
    block) go to the scratch block.

    Args:
        embed_lens: Valid embeddings of each window, for all windows in item
            order.
        windows_per_item: Windows of each item.
        item_cache_blocks: Cache blocks of each item, from
            ``EncoderCacheBlocks.allocate``.
        cache_block_size: Embedding rows in one cache block.
        scratch_block_id: The cache block that takes the padding rows.
        num_blocks: Encoder blocks of this run (at least the window count).
        window_embeds: Output rows of one block (750).

    Returns:
        ``[num_blocks * window_embeds]`` int64 flat cache rows.

    Example:
        >>> audio_cache_write_indices([3], [1], [[2]], 4, 9, 2, 4).tolist()
        [8, 9, 10, 36, 36, 36, 36, 36]
    """
    rows = torch.full(
        (num_blocks * window_embeds,),
        scratch_block_id * cache_block_size,
        dtype=torch.int64,
    )
    window = 0
    for count, blocks in zip(windows_per_item, item_cache_blocks):
        run = torch.as_tensor(blocks, dtype=torch.int64)
        offset = 0
        for _ in range(count):
            n = embed_lens[window]
            j = torch.arange(offset, offset + n, dtype=torch.int64)
            start = window * window_embeds
            rows[start : start + n] = (
                run[j // cache_block_size] * cache_block_size + j % cache_block_size
            )
            offset += n
            window += 1
    return rows


# =============================================================================
# Text decoder
# =============================================================================


class AudioFlamingo3TextRMSNorm(nn.Module):
    """RMS normalization. The prefill MLP and the final norm use it in torch."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states.to(input_dtype)).to(input_dtype)


class AudioFlamingo3TextRotaryEmbedding(nn.Module):
    """Default RoPE (no scaling). <-- MODEL-SPECIFIC: rope_theta 1e6."""

    def __init__(self, config: AudioFlamingo3TextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class AudioFlamingo3TextAttention(nn.Module):
    """Multi-head attention with TP head sharding and a QKV bias.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when there are fewer than the TP size (GQA)
    - Prefill: all-gather from SP -> QKV (fused norm, bias, RoPE) -> attention
      -> O proj -> reduce-scatter to SP
    - Decode: fused attention block (fused norm and bias) -> all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 28 Q heads / 4 KV heads
    - Q, K and V have a bias. O has no bias.
    - No QK-norm, no sinks, no sliding window
    """

    def __init__(self, config: AudioFlamingo3TextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding <<<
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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: fused QKV bias
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # Pre-attention input RMSNorm. The kernels fold it in.
        self.input_layernorm = AudioFlamingo3TextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # KV caches, bound by bind_kv_cache.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the QKV weight, the QKV bias and O-proj. <<<"""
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
            self.qkv_proj_bias,
            text_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<

        This module owns ``input_layernorm`` and folds it into the QKV kernel on
        each path. The caller must not normalize ``hidden_states`` first.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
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
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: fused input RMSNorm + QKV projection + bias + RoPE
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: update the KV cache. paged_slot_indices sends the padding
        # slots (-1) to the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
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

        # Step 3: attention. No sinks, no sliding window.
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

        # Step 4: output projection (no bias)
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused attention block with TP. <<<

        <-- MODEL-SPECIFIC: the kernel adds the QKV bias (``bias_qkv``). No
        QK-norm, no sinks, no sliding window.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count ({tokens}) is not a multiple of the batch "
                f"size ({B}). Fix the decode batch padding."
            )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size

        X = hidden_states.view(B, S_decode, hidden)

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

        if positions is None:
            raise ValueError(
                "Decode has no positions. The causal decode mask needs positions."
            )
        # The mask layout depends on the KV heads of the cache it reads.
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # Pass vLLM's shared KV mapping as is: the 2D block table and the slots
        # [B, S]. attention_decode builds the kernel's per-head mapping from
        # them. Pass the bound 4D cache itself, not a view of it, because the
        # kernel writes the new K and V into it in place (update_cache=True).
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class AudioFlamingo3TextMLP(nn.Module):
    """Dense SiLU gated MLP with TP sharding and intermediate slices.

    >>> PARALLELISM: TP + SP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: norm on the SP shard -> all-gather -> slices -> reduce-scatter
    - Decode: slices -> all-reduce

    <-- MODEL-SPECIFIC: SiLU gate, no bias, 3 intermediate slices at TP 2.
    """

    def __init__(self, config: AudioFlamingo3TextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Text intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the TP size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.slices = mlp_intermediate_slices(self.intermediate_size_per_rank)
        dtype = config.torch_dtype

        self.post_attention_layernorm = AudioFlamingo3TextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )

        self.gate_proj_weights = nn.ParameterList()
        self.up_proj_weights = nn.ParameterList()
        self.down_proj_weights = nn.ParameterList()
        for start, end in self.slices:
            width = end - start
            gate = nn.Parameter(torch.empty(self.hidden_size, width, dtype=dtype))
            up = nn.Parameter(torch.empty(self.hidden_size, width, dtype=dtype))
            down = nn.Parameter(torch.empty(width, self.hidden_size, dtype=dtype))
            column_loader = mlp_column_slice_loader(
                self.intermediate_size_per_rank, start, end
            )
            set_weight_loader(gate, column_loader)
            set_weight_loader(up, column_loader)
            set_weight_loader(
                down,
                mlp_row_slice_loader(self.intermediate_size_per_rank, start, end),
            )
            self.gate_proj_weights.append(gate)
            self.up_proj_weights.append(up)
            self.down_proj_weights.append(down)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """>>> PARALLELISM: SP gather and reduce-scatter on prefill, all-reduce on decode. <<<

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first. On decode, ``fused_add_tensor`` folds the attention
        residual into the first slice. The return is then ``(output, sum)``.
        The other slices read the sum and normalize it in the kernel.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path does not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        fused_add_result = None
        if is_prefill:
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        output = None
        for i in range(len(self.slices)):
            fuse_add = fused_add_tensor is not None and i == 0
            result = NF.mlp(
                hidden_states,
                self.gate_proj_weights[i],
                self.up_proj_weights[i],
                self.down_proj_weights[i],
                column_tiling=False,
                eps=self.post_attention_layernorm.variance_epsilon,
                ln_w=ln_w,
                norm_type=norm_type,
                fused_add_tensor=fused_add_tensor if fuse_add else None,
                store_fused_add_result=fuse_add,
            )
            if fuse_add:
                result, fused_add_result = result
                # The next slices normalize the sum, not the attention output.
                hidden_states = fused_add_result
            output = result if output is None else output + result

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class AudioFlamingo3TextDecoderLayer(nn.Module):
    """One Qwen2 decoder layer.

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm. Decode folds the attention residual add into the MLP
    kernel.
    """

    def __init__(self, config: AudioFlamingo3TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = AudioFlamingo3TextAttention(config, layer_idx=layer_idx)
        self.mlp = AudioFlamingo3TextMLP(config)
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
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        if is_decode:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        return residual + hidden_states


class AudioFlamingo3TextModel(nn.Module):
    """Qwen2 text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP-only.
    """

    def __init__(self, config: AudioFlamingo3TextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                AudioFlamingo3TextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = AudioFlamingo3TextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = AudioFlamingo3TextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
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

        # Audio merge (prefill only). Scatter the encoder outputs from the
        # on-device cache into the audio placeholder positions. The slot
        # mapping gives one flat cache row for each batch position.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states = merge_audio_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)

        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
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

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Composed model
# =============================================================================


class AudioFlamingo3ForConditionalGeneration(nn.Module):
    """Composed Audio Flamingo 3 model: audio encoder + Qwen2 text decoder.

    ``get_encoder`` and ``build_encoder_synthetic_inputs`` are the encoder
    warmup methods that the Neuron worker calls (``SupportsEncoderWarmup``).
    """

    def __init__(self, config: AudioFlamingo3Config):
        super().__init__()

        # >>> PARALLELISM: encoder/LM pool role flags <<<
        audio_neuron_config = (
            config.audio_config.neuron_config if config.audio_config else None
        )
        self.mm_encoder_only = bool(
            audio_neuron_config and audio_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            audio_neuron_config and audio_neuron_config.mm_language_model_only
        )

        self.config = config
        self.text_config = config.text_config

        if config.audio_config is not None and not self.mm_language_model_only:
            self.audio_tower = AudioFlamingo3Encoder(
                config.audio_config, output_dim=config.text_config.hidden_size
            )
        else:
            self.audio_tower = None

        if not self.mm_encoder_only:
            self.language_model = AudioFlamingo3TextModel(config.text_config)
        else:
            self.language_model = None

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
            self.lm_head = neuron_nn.ColumnParallelLinear(
                config.text_config.hidden_size,
                config.text_config.vocab_size,
                bias=False,
                dtype=config.text_config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            transposed = self.lm_head.weight_layout == "in_out"
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1 if transposed else 0,
                    shard_size=self.text_config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=transposed,
                    pad_dim=0 if transposed else 1,
                    padded_size=self.text_config.hidden_size,
                    unpadded_size=self.text_config.hidden_size,
                ),
            )
            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )
            else:
                self.sampler = None
        else:
            self.lm_head = None
            self.sampler = None

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The decode graph and the audio encoder graph compile at ``-O3``.
        Prefill keeps the base level.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])  # doctest: +SKIP
            ['-O3']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved arguments of one graph for an in-process compile."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the composed model from the HF config and the neuron configs."""
        config = AudioFlamingo3Config.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            audio_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill step (with the audio merge) or one decode step."""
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
                f"Prompt length {T} is too short for sequence parallelism "
                f"(world_size={self.world_size}). Use a prompt with length > "
                f"{self.world_size} and divisible by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache wiring (text layers)
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        layers = []
        for i, layer in enumerate(self.language_model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls,
        num_hidden_layers: int,
        tie_word_embeddings: bool,
        num_mlp_slices: int,
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its checkpoint key or keys."""
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
            "lm_head.weight": (
                f"{HF_TEXT_PREFIX}.embed_tokens.weight"
                if tie_word_embeddings
                else HF_LM_HEAD_KEY
            ),
        }
        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.qkv_proj_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
            mappings[f"{our}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{our}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            for s in range(num_mlp_slices):
                mappings[f"{our}.mlp.gate_proj_weights.{s}"] = (
                    f"{hf}.mlp.gate_proj.weight"
                )
                mappings[f"{our}.mlp.up_proj_weights.{s}"] = f"{hf}.mlp.up_proj.weight"
                mappings[f"{our}.mlp.down_proj_weights.{s}"] = (
                    f"{hf}.mlp.down_proj.weight"
                )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text decoder weights, then the audio tower weights."""
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers),
                self.text_config.tie_word_embeddings,
                len(self.language_model.layers[0].mlp.slices),
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            rank_sharded = checkpoint.load_sharded_pipelined(
                self.rank,
                self.world_size,
                self,
                mappings,
                device,
                strict=False,
            ).state_dict
            for name, tensor in rank_sharded.items():
                if tensor.dtype != self.text_config.torch_dtype:
                    rank_sharded[name] = tensor.to(self.text_config.torch_dtype)
            self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The audio tower loads its own weights on the encoder TP group.
        if self.audio_tower is not None:
            self.audio_tower.load_weights(checkpoint_path, "cpu", cache_dir)

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the audio tower. None on a language-only pool."""
        return self.audio_tower

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only inputs for ``audio_tower(**kwargs)``.

        A bucket counts encoder blocks. One block of the attention block size
        (1536 tokens) holds one 30-second window. The worker adds the
        ``encoder_cache_buffer`` argument.
        """
        ac = self.config.audio_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        dp = encoder_neuron_config.dp_size
        num_blocks = math.ceil(bucket / dp) * dp
        return {
            "input_features": torch.zeros(
                num_blocks,
                ac.num_mel_bins,
                NUM_MEL_FRAMES_PER_WINDOW,
                dtype=ac.torch_dtype,
                device=device,
            ),
            "bound_min": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "write_indices": torch.zeros(
                num_blocks * ac.window_embeds, dtype=torch.int64, device=device
            ),
        }

    # ------------------------------------------------------------------
    # Audio path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        input_features: torch.Tensor | list[torch.Tensor] | None = None,
        feature_attention_mask: torch.Tensor | list[torch.Tensor] | None = None,
        chunk_counts: torch.Tensor | list | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode audio windows and write the embeddings into the encoder cache.

        Each 30-second window uses one encoder block. A window gives
        ``pooled_output_len(mel_len)`` embeddings, and the windows of an item
        give as many embeddings as the processor puts ``<sound>`` tokens in
        the prompt. Each item stores its embeddings densely in its own cache
        blocks, so any cache block size works.

        Args:
            input_features: ``[num_windows, num_mel_bins, 3000]`` mel windows of
                all items in this call.
            feature_attention_mask: ``[num_windows, 3000]`` valid mel frames.
            chunk_counts: Windows of each item.
            encoder_cache: ``EncoderCacheBlocks`` (buffer, block_size,
                allocate, scratch_block_id).
            mm_hashes: One identifier for each item, in item order.
        """
        if input_features is None or feature_attention_mask is None:
            raise ValueError(
                "embed_multimodal has no input_features or no "
                "feature_attention_mask. Send audio through the Audio Flamingo 3 "
                "processor."
            )
        if self.audio_tower is None:
            raise RuntimeError(
                "embed_multimodal was called on a pool without an audio tower."
            )
        t_start = _time.perf_counter()
        ac = self.config.audio_config
        enc_cfg = ac.neuron_config

        if isinstance(input_features, (list, tuple)):
            input_features = torch.cat(list(input_features), dim=0)
            feature_attention_mask = torch.cat(list(feature_attention_mask), dim=0)
        num_windows = input_features.shape[0]
        if chunk_counts is None:
            counts = [1] * num_windows
        elif isinstance(chunk_counts, torch.Tensor):
            counts = [int(c) for c in chunk_counts.flatten().tolist()]
        else:
            counts = [int(c) for c in chunk_counts]
        if sum(counts) != num_windows:
            raise ValueError(
                f"chunk_counts sum ({sum(counts)}) is not the window count "
                f"({num_windows}). Fix the audio batching."
            )
        if mm_hashes is None or len(mm_hashes) != len(counts):
            raise ValueError(
                f"embed_multimodal has {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {len(counts)} audio items. Give one hash for each "
                "item."
            )

        mel_lens = [int(v) for v in feature_attention_mask.sum(-1).tolist()]
        conv_lens = [conv_output_len(m) for m in mel_lens]
        embed_lens = [pooled_output_len(m) for m in mel_lens]

        # 1. Pick the smallest bucket (in blocks) that holds all windows.
        dp = enc_cfg.dp_size
        bucket_blocks = [math.ceil(b / dp) * dp for b in encoder_block_buckets(enc_cfg)]
        fitting = [n for n in bucket_blocks if n >= num_windows]
        if not fitting:
            raise ValueError(
                f"The audio needs {num_windows} encoder blocks, but the largest "
                f"graph holds {max(bucket_blocks, default=0)} blocks. Add a "
                'graph with more blocks to "encoder_graph_shapes".'
            )
        num_blocks = fitting[0]
        block_size = enc_cfg.encoder_attention_block_size

        # 2. Reserve the cache blocks of each item. The embeddings of an item
        #    fill its blocks densely.
        item_cache_blocks: list[list[int]] = []
        start = 0
        for item, count in enumerate(counts):
            num_embeds = sum(embed_lens[start : start + count])
            item_cache_blocks.append(
                encoder_cache.allocate(
                    mm_hashes[item],
                    encoder_cache.dense_tokens_per_block(
                        num_embeds, encoder_cache.block_size
                    ),
                )
            )
            start += count

        # 3. Build the padded inputs. A padding block holds zeros, has a
        #    bound_max of zero, and writes into the scratch block.
        features = input_features.new_zeros(
            num_blocks, ac.num_mel_bins, NUM_MEL_FRAMES_PER_WINDOW
        )
        features[:num_windows] = input_features[..., :NUM_MEL_FRAMES_PER_WINDOW]
        bound_min = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
        bound_max = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
        bound_max[:num_windows] = torch.tensor(conv_lens, dtype=torch.int32).view(
            -1, 1, 1
        )
        write_indices = audio_cache_write_indices(
            embed_lens,
            counts,
            item_cache_blocks,
            encoder_cache.block_size,
            encoder_cache.scratch_block_id,
            num_blocks,
            ac.window_embeds,
        )

        # 4. Run the encoder in cache-write mode, with the keyword arguments of
        #    the encoder warmup.
        device = next(self.audio_tower.parameters()).device
        with self._scoped_compiler_args("encoder"):
            self.audio_tower(
                input_features=features.to(dtype=ac.torch_dtype, device=device),
                bound_min=bound_min.to(device),
                bound_max=bound_max.to(device),
                write_indices=write_indices.to(device),
                encoder_cache_buffer=encoder_cache.buffer,
            )
        logger.debug(
            "[embed_multimodal] %d items, %d windows, %d blocks: %.1fms",
            len(counts),
            num_windows,
            num_blocks,
            (_time.perf_counter() - t_start) * 1000,
        )
