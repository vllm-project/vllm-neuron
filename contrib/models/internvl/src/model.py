# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
InternVL3 text decoder (BF16)
=============================

The Qwen2 text decoder and the ``lm_head`` of an InternVL3 checkpoint, for
text generation. The InternViT vision tower and the multimodal projector are
not implemented, and the model takes text input only.

Text decoder (Qwen2):
- GQA with bias on Q, K and V. No bias on O.
- 1-D RoPE (rotate_half). No QK norm.
- SwiGLU MLP without bias, RMSNorm.
- Separate LM head (``tie_word_embeddings`` comes from ``text_config``).

RoPE scaling: the InternVL3-1B config sets ``rope_type: dynamic`` with factor 2.
HF dynamic NTK scaling changes the frequencies only when the sequence is longer
than ``max_position_embeddings`` (32768). This model uses the unscaled
frequencies, and the factory rejects a ``max_model_len`` above 32768.

Hidden padding: the fused NKI kernels shard the hidden size in tiles of 128
over the LNC cores. The hidden size 896 has 7 tiles, which does not divide by
an LNC degree of 2. The text decoder thus runs at a hidden size of 1024. The
embedding output gets 128 zero columns. The weights get zero rows on their
input side and zero columns on their output side. The RMSNorm divides by 896
and has a zero gamma in the pad. Thus the pad stays zero in each layer, and
the result is the same as the result at 896.

Head padding: InternVL3-1B has 14 query heads and 2 KV heads. At TP 2, each
rank has 7 query heads and 1 KV head. The fused decode kernel needs an even
number of query heads on each rank. Thus each rank adds one zero query head.
The O projection rows of the zero head are also zero, so the output does not
change. See ``weight_loaders.py``.

Row-parallel precision: the O projection and the MLP kernels round each rank
partial sum to BF16. The attention and the MLP then cast the partial sum to
FP32 and reduce it in FP32. The decoder layer adds the residual in FP32 and
rounds one time.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    InternVL-specific code.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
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
    last_dim_padding_weight_loader,
    set_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import InternVLTextConfig
from .weight_loaders import (
    padded_o_proj_weight_loader,
    padded_qkv_bias_loader,
    padded_qkv_weight_loader,
)

# HF checkpoint prefixes of the text decoder.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD = "language_model.lm_head.weight"


def check_tp_degree(config: InternVLTextConfig, tp_size: int) -> None:
    """Reject a TP degree that the text decoder cannot shard.

    The query heads, the intermediate size and the vocabulary must divide by
    the TP degree. The KV heads must divide by the TP degree, or the TP
    degree must be a multiple of the KV heads (each KV head is then
    replicated). A rank with an odd number of query heads gets one padded
    zero head, which needs exactly one KV head on that rank.

    Raises:
        ValueError: If ``tp_size`` does not shard the decoder.

    Example:
        >>> check_tp_degree(InternVLTextConfig(), 2)
        >>> check_tp_degree(InternVLTextConfig(), 7)
        Traceback (most recent call last):
        ...
        ValueError: TP size 7 is not a multiple of num_key_value_heads 2. ...
    """
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    if heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads {heads} is not divisible by the TP size "
            f"{tp_size}. Select a TP size that divides the number of attention "
            "heads."
        )
    if tp_size >= kv_heads:
        if tp_size % kv_heads != 0:
            raise ValueError(
                f"TP size {tp_size} is not a multiple of num_key_value_heads "
                f"{kv_heads}. Select a TP size that is a multiple of the KV head "
                "count."
            )
        kv_per_rank = 1
    else:
        if kv_heads % tp_size != 0:
            raise ValueError(
                f"num_key_value_heads {kv_heads} is not divisible by the TP size "
                f"{tp_size}. Select a TP size that divides the KV head count."
            )
        kv_per_rank = kv_heads // tp_size
    q_per_rank = heads // tp_size
    if q_per_rank % 2 != 0 and kv_per_rank != 1:
        raise ValueError(
            f"TP size {tp_size} gives {q_per_rank} query heads and {kv_per_rank} "
            "KV heads on each rank. Head padding needs one KV head on each rank. "
            "Select a TP size that is a multiple of num_key_value_heads."
        )
    if config.intermediate_size % tp_size != 0:
        raise ValueError(
            f"intermediate_size {config.intermediate_size} is not divisible by "
            f"the TP size {tp_size}. Select a TP size that divides the "
            "intermediate size."
        )
    if config.vocab_size % tp_size != 0:
        raise ValueError(
            f"vocab_size {config.vocab_size} is not divisible by the TP size "
            f"{tp_size}. Select a TP size that divides the vocab size."
        )


# ---------------------------------------------------------------------------
# Section 1: RMSNorm, RoPE and MLP
# ---------------------------------------------------------------------------


class InternVLTextRMSNorm(nn.Module):
    """RMSNorm on a zero-padded hidden dimension.

    <-- MODEL-SPECIFIC: The variance divides the sum of squares by the real
    hidden size. The pad columns of the input are zero, so the result is the
    RMSNorm of the real columns. The gamma of the pad is zero, so the pad of the
    output is also zero. The normalization runs in FP32 and rounds one time.

    Args:
        config: The text config.
    """

    def __init__(self, config: InternVLTextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size_padded
        self.unpadded_hidden_size = config.hidden_size
        self.weight = nn.Parameter(
            torch.ones(self.hidden_size, dtype=config.torch_dtype)
        )
        self.variance_epsilon = config.rms_norm_eps
        set_weight_loader(self.weight, last_dim_padding_weight_loader(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = (
            hidden_states.pow(2).sum(-1, keepdim=True) / self.unpadded_hidden_size
        )
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class InternVLTextMLP(nn.Module):
    """Qwen2 SwiGLU MLP without bias, on the padded hidden size.

    The gate and up weights have zero rows in the hidden pad. The down weight
    has zero columns in the hidden pad.

    Parallelism:
    - gate/up/down projections sharded on the intermediate dim across TP
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: compute -> all-reduce
    - The reduce runs in FP32, and the output is FP32
    """

    def __init__(self, config: InternVLTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size_padded
        self.unpadded_hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, self.hidden_size, dtype=dtype)
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the MLP weights, zero hidden pad. <<<"""
        gate_up_loader = sharding_weight_loader_with_padding(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=0,
            padded_size=self.hidden_size,
            unpadded_size=self.unpadded_hidden_size,
        )
        down_loader = sharding_weight_loader_with_padding(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
            pad_dim=1,
            padded_size=self.hidden_size,
            unpadded_size=self.unpadded_hidden_size,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with SP/TP collectives."""
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32. A BF16 reduce
        # adds one rounding that the HF model does not have.
        output = output.float()

        # >>> PARALLELISM: Combine the TP shards <<<
        if is_prefill:
            if self.world_size > 1:
                output = self.tp_group.reduce_scatter(output, dim=0)
        elif self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


class InternVLTextRotaryEmbedding(nn.Module):
    """Unscaled 1-D RoPE for the Qwen2 text decoder.

    Returns cos and sin with shape ``[T, head_dim / 2]``. The attention
    doubles them to ``[T, head_dim]`` (rotate_half layout).
    """

    inv_freq: torch.Tensor

    def __init__(self, config: InternVLTextConfig):
        super().__init__()
        dim = config.head_dim
        base = config.rope_theta
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.reshape(-1).float()[:, None] * self.inv_freq[None, :].float()
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 2: Attention
# ---------------------------------------------------------------------------


class InternVLTextAttention(nn.Module):
    """Qwen2 GQA attention with QKV bias and padded query heads.

    Parallelism:
    - Q/K/V heads sharded across the TP ranks
    - KV heads replicated when the TP size is larger than the KV head count
    - Prefill: SP all-gather -> compute -> reduce-scatter
    - Decode: ``NF.attention_decode``, then TP all-reduce
    """

    def __init__(self, config: InternVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        # <-- MODEL-SPECIFIC: the device hidden size has a zero pad
        self.hidden_size = config.hidden_size_padded
        self.unpadded_hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        self.num_real_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        # <-- MODEL-SPECIFIC: pad the query heads on each rank to an even count.
        # A padded head joins the KV group of the rank's only KV head
        # (check_tp_degree rejects a TP degree that needs padding with more
        # than one KV head on a rank).
        self.num_attention_heads_per_rank = self.num_real_heads_per_rank + (
            self.num_real_heads_per_rank % 2
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.zeros(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: the loaders shard and pad the checkpoint tensors. <<<"""
        set_weight_loader(
            self.qkv_proj_weight,
            padded_qkv_weight_loader(
                self.num_real_heads_per_rank,
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                self.num_kv_replicas,
                hidden_size_padded=self.hidden_size,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            padded_qkv_bias_loader(
                self.num_real_heads_per_rank,
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            padded_o_proj_weight_loader(
                self.num_real_heads_per_rank,
                self.num_attention_heads_per_rank,
                self.head_dim,
                hidden_size_padded=self.hidden_size,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Dispatch to the prefill path or the decode path."""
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
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj with bias and RoPE -> KV write -> attention -> O proj."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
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

        # KV cache write. paged_slot_indices sends the padding slots (-1) to
        # the null block.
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
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k.reshape(-1, self.head_dim),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v.reshape(-1, self.head_dim),
        )

        # Segmented prefill reads the earlier KV from the paged cache. A prefill
        # without segments attends over the current tokens only, so the factory
        # rejects a chunked prefill without segments.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)
        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32
        attn_output = attn_output.float()

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: QKV with bias, RoPE, attention, KV write and O proj in one call.

        ``NF.attention_decode`` writes the new K/V into the paged cache
        (``update_cache=True``) and builds the causal mask from ``pos_ids``.
        It takes vLLM's shared block table and write slots, and converts them
        to the per-head form of the kernel when a rank has more than one KV
        head. A padding slot (-1) becomes out of range after the uint32 cast:
        the kernel skips it, and the torch fallback writes it to the last
        cache slot, which holds no token.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # [T, Dh/2] -> [Dh/2, B, S] for the kernel
        cos, sin = position_embeddings
        cos_kernel = (
            cos.view(B, S_decode, -1).permute(2, 0, 1).contiguous().to(self.dtype)
        )
        sin_kernel = (
            sin.view(B, S_decode, -1).permute(2, 0, 1).contiguous().to(self.dtype)
        )

        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.reshape(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            # <-- MODEL-SPECIFIC: X has a zero hidden pad
            X_hidden_dim_actual=self.unpadded_hidden_size,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: Qwen2 QKV bias, no QK norm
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
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )
        # <-- MODEL-SPECIFIC: reduce the partial sums in FP32
        output = output.float()

        # >>> PARALLELISM: TP all-reduce after the fused kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Section 3: Decoder layer and backbone
# ---------------------------------------------------------------------------


class InternVLTextDecoderLayer(nn.Module):
    """Pre-norm Qwen2 decoder layer."""

    def __init__(self, config: InternVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = InternVLTextRMSNorm(config)
        self.post_attention_layernorm = InternVLTextRMSNorm(config)
        self.self_attn = InternVLTextAttention(config, layer_idx)
        self.mlp = InternVLTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        is_prefill: bool,
    ) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: the attention and the MLP give FP32 outputs. Add
        # the residual in FP32 and round one time, as the HF BF16 add does.
        dtype = hidden_states.dtype
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
        )
        hidden_states = (residual.float() + hidden_states).to(dtype)
        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return (residual.float() + hidden_states).to(dtype)


class InternVLTextModel(nn.Module):
    """Qwen2 text backbone: embedding, decoder layers and final norm."""

    def __init__(self, config: InternVLTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding (it sets its own loader) <<<
        # <-- MODEL-SPECIFIC: the embedding keeps the checkpoint hidden size.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                InternVLTextDecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = InternVLTextRMSNorm(config)
        self.rotary_emb = InternVLTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # <-- MODEL-SPECIFIC: add the zero hidden pad after the embedding.
        pad = self.config.hidden_size_padded - hidden_states.shape[-1]
        if pad > 0:
            hidden_states = F.pad(hidden_states, (0, pad))

        # The attention all-gathers the SP shards, so RoPE covers all tokens.
        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 4: Top-level model
# ---------------------------------------------------------------------------


class InternVLTextForCausalLM(nn.Module):
    """InternVL3 BF16 text decoder with its LM head and on-device sampler."""

    def __init__(self, config: InternVLTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_degree(config, self.world_size)

        self.language_model = InternVLTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head on the padded hidden size <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size_padded,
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
                padded_size=config.hidden_size_padded,
                unpadded_size=config.hidden_size,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "InternVLTextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(InternVLTextConfig.from_configs(hf_config, neuron_config))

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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step of the text decoder."""
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )
        T = input_ids.shape[0]
        # >>> PARALLELISM: sequence parallelism splits the prefill tokens evenly <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not valid for SP with TP size "
                f"{self.world_size}. Use a prefill bucket that is larger than and "
                "divisible by the TP size."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: gather the sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    # ── KV cache ───────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head counts <<<

    def get_kv_spec(self) -> KVSpec:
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. Allocate "
                    "the KV cache before binding."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ─────────────────────────────────────────────────

    @staticmethod
    def build_weight_mappings(
        num_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Map the parameter names of this model to the InternVL checkpoint keys.

        The vision tower and the projector keys of the checkpoint are not
        mapped, so the load skips them.

        Example:
            >>> m = InternVLTextForCausalLM.build_weight_mappings(24, False)
            >>> m["lm_head.weight"]
            'language_model.lm_head.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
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
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
        mappings["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if tie_word_embeddings
            else HF_LM_HEAD
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and LM head weights of this TP rank.

        Every parameter must have its checkpoint tensor (``strict=True``).
        """
        mappings = self.build_weight_mappings(
            self.config.num_hidden_layers, self.config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state_dict = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in state_dict.items():
            if tensor.dtype != target_dtype:
                state_dict[name] = tensor.to(target_dtype)
        self.load_state_dict(state_dict, strict=False, assign=True)


__all__ = [
    "HF_LM_HEAD",
    "HF_TEXT_PREFIX",
    "InternVLTextForCausalLM",
    "check_tp_degree",
]
