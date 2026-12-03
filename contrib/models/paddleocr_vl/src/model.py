# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PaddleOCR-VL model (BF16).

PaddleOCR-VL has an ERNIE-4.5 style text decoder (0.3B) and a SigLIP-style
NaViT vision encoder with a 2 x 2 merge projector (``vision_encoder.py``).

Text decoder:

- GQA attention (16 Q heads, 2 KV heads, head_dim 128), no bias, no QK-norm.
- Chunked M-RoPE: ``mrope_section`` [16, 24, 24] takes the temporal, height
  and width frequencies in 3 contiguous chunks (Qwen3-VL interleaves them).
- RMSNorm, SwiGLU MLP and a separate lm_head (the checkpoint does not tie it).

The attention, MLP, backbone forward and top-level forward are adapted from
the Qwen3-VL model of the plugin (``vllm_neuron/model/qwen3_vl/model_bf16.py``
and ``model_common.py``), which has the same tensor-parallel and multimodal
layout. Every weight, activation and collective is BF16, as in the
checkpoint.

Comment markers:
  # >>> PARALLELISM: ... <<<   Tensor and sequence parallel code.
  # <-- MODEL-SPECIFIC: ...    PaddleOCR-VL choices.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.multimodal.inputs import MultiModalFeatureSpec

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import (
    EncoderNeuronConfig,
    NeuronConfig,
    compiled_block_count,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import (
    PaddleOCRVLConfig,
    PaddleOCRVLTextConfig,
    check_tensor_parallel_size,
)
from .vision_encoder import PaddleOCRVLVisionModel
from .vision_preprocessing import (
    compute_block_bounds,
    compute_half_pixel_indices_and_weights,
    compute_merge_order_permutation,
    compute_mrope_positions,
    compute_rotary_pos_emb,
)

logger = logging.getLogger(__name__)

#: The checkpoint prefix of the text decoder.
HF_TEXT_PREFIX = "model"
#: The checkpoint key of the separate LM head.
HF_LM_HEAD_KEY = "lm_head.weight"


def _is_decode(attn_metadata, layer_idx: int) -> bool:
    layer_name = f"layers.{layer_idx}.self_attn"
    return (
        attn_metadata[layer_name]["max_query_len"]
        <= attn_metadata[layer_name]["decode_token_threshold"]
    )


# =============================================================================
# Text decoder
# =============================================================================


class PaddleOCRVLTextRMSNorm(nn.Module):
    """RMSNorm in the order of the reference.

    The variance and the normalization are computed in float32. The result is
    cast to the input dtype and then scaled by the weight, as in the HF
    ERNIE-4.5 RMSNorm.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class PaddleOCRVLTextRotaryEmbedding(nn.Module):
    """Chunked M-RoPE of the PaddleOCR-VL text decoder.

    The ``head_dim / 2`` frequency slots are split into the ``mrope_section``
    chunks [16, 24, 24]. Chunk ``i`` takes its frequencies from the position
    axis ``i % 3`` (temporal, height, width). A text token has the same value
    on the 3 axes, so it gets the standard 1D RoPE.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: PaddleOCRVLTextConfig):
        super().__init__()
        dim = config.head_dim
        base = config.rope_parameters["rope_theta"]
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(config.rope_parameters["mrope_section"])

    def forward(
        self,
        position_ids: torch.Tensor,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos and sin from the position IDs.

        Args:
            position_ids: ``[T]`` (text only) or ``[3, T]`` (M-RoPE).
            device: Not used. The argument keeps the backbone call convention.
            dtype: The output dtype.

        Returns:
            ``(cos, sin)``, each ``[T, head_dim / 2]``.
        """
        if position_ids.ndim == 1:
            position_ids = position_ids[None, :].expand(3, -1)
        # freqs: [3, T, head_dim / 2]
        freqs = position_ids[:, :, None].float() * self.inv_freq[None, None, :].float()
        freqs = self.compute_chunked_mrope(freqs, self.mrope_section)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    @staticmethod
    def compute_chunked_mrope(
        freqs: torch.Tensor, mrope_section: list[int]
    ) -> torch.Tensor:
        """Select the T, H and W frequencies in contiguous chunks.

        Args:
            freqs: ``[3, ..., head_dim / 2]`` frequencies of each axis.
            mrope_section: The chunk sizes, for example ``[16, 24, 24]``.

        Returns:
            ``[..., head_dim / 2]`` frequencies.

        Example:
            >>> f = torch.arange(3.0)[:, None, None].expand(3, 1, 4)
            >>> PaddleOCRVLTextRotaryEmbedding.compute_chunked_mrope(f, [2, 1, 1])
            tensor([[0., 0., 1., 2.]])
        """
        chunks = freqs.split(mrope_section, dim=-1)
        return torch.cat([chunk[i % 3] for i, chunk in enumerate(chunks)], dim=-1)


class PaddleOCRVLTextAttention(nn.Module):
    """GQA attention without QK-norm, with TP head sharding.

    Adapted from ``Qwen3VLTextAttention`` of the plugin, without the per-head
    Q and K RMSNorm. Prefill runs the fused QKV projection with M-RoPE, writes
    the paged KV cache through ``paged_slot_indices`` and runs flash attention
    (or segmented attention over the cached prefix when the scheduler splits
    the prompt into KV segments). Decode runs the fused decode kernel.

    Parallelism:
    - Q heads sharded across TP ranks. KV heads are replicated when the TP
      size is larger than the KV head count.
    - Prefill: SP all-gather -> attention -> reduce-scatter.
    - Decode: fused kernel -> all-reduce.
    """

    def __init__(self, config: PaddleOCRVLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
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
        self.o_proj_weight = nn.Parameter(
            torch.empty(
                self.num_attention_heads * self.head_dim // self.world_size,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        self.k_cache = None
        self.v_cache = None

        # >>> PARALLELISM: the loaders shard the checkpoint tensors over TP <<<
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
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
    ) -> torch.Tensor:
        """Run the decode path or the prefill path."""
        if _is_decode(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: all-gather the SP shards before attention <<<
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
        """Prefill: QKV projection and M-RoPE -> attention -> O projection."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: fused QKV projection and M-RoPE.
        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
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

        # Step 2: write the paged KV cache. paged_slot_indices sends the
        # padding slots (-1) to the null block.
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
        block_indices = block_indices.repeat(nkh)
        position_indices = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (block_indices, head_indices, position_indices),
            k.reshape(-1, self.head_dim),
        )
        self.v_cache.index_put_(
            (block_indices, head_indices, position_indices),
            v.reshape(-1, self.head_dim),
        )

        # Step 3: attention. A segmented prefill reads the earlier segments
        # from the paged cache. A one-step prefill attends to the prompt.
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

        # Step 4: output projection.
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode: one fused kernel for QKV, RoPE, attention and O projection."""
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        s_decode = tokens // batch
        hidden_states = hidden_states.to(self.dtype)

        # [T, head_dim / 2] -> the kernel layout [head_dim / 2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(batch, s_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(batch, s_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        # The kernel writes the new K and V into the bound cache in place.
        output = NF.attention_decode(
            X=hidden_states.view(batch, s_decode, hidden),
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(batch, s_decode).to(torch.float32),
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(batch, s_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: all-reduce the partial outputs <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class PaddleOCRVLTextMLP(nn.Module):
    """SwiGLU MLP with the intermediate width sharded over TP.

    Adapted from ``Qwen3VLTextMLP`` of the plugin:
    ``down_proj(silu(gate_proj(x)) * up_proj(x))``, no bias.
    """

    def __init__(self, config: PaddleOCRVLTextConfig):
        super().__init__()
        # >>> PARALLELISM: intermediate width sharded across TP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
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
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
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
        # >>> PARALLELISM: all-gather the SP shards for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # >>> PARALLELISM: combine the TP partial sums <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


class PaddleOCRVLTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm -> attention -> RMSNorm -> MLP."""

    def __init__(self, config: PaddleOCRVLTextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = PaddleOCRVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = PaddleOCRVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = PaddleOCRVLTextAttention(config, layer_idx=layer_idx)
        self.mlp = PaddleOCRVLTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = _is_decode(attn_metadata, self.layer_idx)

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
            self.post_attention_layernorm(hidden_states), is_prefill=not is_decode
        )
        return residual + hidden_states


class PaddleOCRVLTextModel(nn.Module):
    """Text backbone: embedding -> decoder layers -> final RMSNorm.

    The forward is adapted from ``Qwen3VLTextBackboneForwardMixin`` of the
    plugin. In a prefill step it scatters the image embeddings of the encoder
    cache into the token embeddings (``merge_multimodal_embeddings``).
    PaddleOCR-VL has no deepstack levels.
    """

    def __init__(self, config: PaddleOCRVLTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: vocab-sharded embedding <<<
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
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [
                PaddleOCRVLTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = PaddleOCRVLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = PaddleOCRVLTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the backbone.

        Args:
            input_ids: The token IDs.
            positions: The sequential positions (attention and KV cache).
            rotary_position_ids: ``[3, T]`` M-RoPE positions, or ``[T]``.
            attn_metadata: The attention metadata dict.
            rank: The TP rank tensor.
            encoder_embedding_buffer: The on-device encoder cache buffer
                ``[num_blocks, block_size, hidden]`` (prefill only).
            encoder_slot_mapping: ``[T]`` int32 flat cache slot of each
                position, or a value past the buffer for a text position.
        """
        is_prefill = not _is_decode(attn_metadata, 0)

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # The image embeddings enter in prefill only.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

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

        # >>> PARALLELISM: SP all-gather of the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Top-level model
# =============================================================================


class PaddleOCRVLForConditionalGeneration(nn.Module):
    """PaddleOCR-VL with the LM head. It takes text and image+text prompts.

    The forward, the KV-cache spec and the per-graph compiler arguments are
    adapted from ``Qwen3VLGenerationMixin`` of the plugin. ``embed_multimodal``
    runs the vision encoder with one image in each attention block and writes
    the projected rows into the on-device encoder cache.
    """

    def __init__(self, config: PaddleOCRVLConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        check_tensor_parallel_size(config.text_config, get_tp_group().world_size)

        self.visual = PaddleOCRVLVisionModel(config.vision_config, dtype=torch.bfloat16)
        self.language_model = PaddleOCRVLTextModel(config.text_config)

        # >>> PARALLELISM: text TP group (LM head and logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: column-parallel LM head, sharded on the vocab <<<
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

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ):
        """Build the model from the HF config and the Neuron configs."""
        config = PaddleOCRVLConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The decode graph and the encoder graph compile at ``-O3``. Prefill
        keeps the base level. An explicit ``--optimization-level`` from the
        caller wins, and the runner then does not call this policy.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O2"])  # doctest: +SKIP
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
    # Forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step and sample (or return the logits)."""
        if spec_decode_metadata is not None:
            raise ValueError(
                "PaddleOCR-VL on Neuron does not implement speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        is_prefill = not _is_decode(attn_metadata, 0)

        num_tokens = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and (
            num_tokens <= self.world_size or num_tokens % self.world_size != 0
        ):
            raise ValueError(
                f"Prompt length {num_tokens} must be larger than and divisible by "
                f"the TP size ({self.world_size}) for sequence parallelism."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            rotary_position_ids=rotary_position_ids,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # >>> PARALLELISM: gather the vocab shards for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Compute the 3D M-RoPE positions and the decode delta of one prompt."""
        return compute_mrope_positions(
            input_tokens, mm_features, self.config.vision_config.spatial_merge_size
        )

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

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
                raise KeyError(f"The KV cache of {layer_name} is not initialized.")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Vision encoder
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module:
        """Return the vision tower, which the runner compiles as the encoder graph."""
        return self.visual

    def _graph_block_counts(self, encoder_neuron_config: EncoderNeuronConfig):
        """Return the block counts of the compiled encoder graphs, ascending."""
        block_size = encoder_neuron_config.encoder_attention_block_size
        return sorted(
            {
                compiled_block_count(bucket, block_size, encoder_neuron_config.dp_size)
                for bucket in encoder_neuron_config.num_encoder_input_buckets
            }
        )

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only inputs for the vision encoder graph of one bucket.

        The runner adds ``encoder_cache_buffer``. The dtypes are the dtypes
        that ``embed_multimodal`` sends.

        Returns:
            A kwargs dict for ``model.visual(**kwargs)``.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        shape = (num_blocks, block_size)
        merged_rows = block_size // (vc.spatial_merge_size**2)
        return {
            "pixel_values": torch.zeros(
                *shape, vc.patch_dim, dtype=torch.bfloat16, device=device
            ),
            "pos_emb_idx": torch.zeros(4, *shape, dtype=torch.int32, device=device),
            "pos_emb_weight": torch.zeros(
                4, *shape, dtype=torch.float32, device=device
            ),
            "cos": torch.zeros(*shape, vc.head_dim, dtype=torch.float32, device=device),
            "sin": torch.zeros(*shape, vc.head_dim, dtype=torch.float32, device=device),
            "bound_min": torch.zeros(*shape, 1, dtype=torch.int32, device=device),
            "bound_max": torch.zeros(*shape, 1, dtype=torch.int32, device=device),
            "write_indices": torch.zeros(
                num_blocks * merged_rows, dtype=torch.int64, device=device
            ),
        }

    def _flatten_pixel_values(
        self, pixel_values, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Return ``[total_patches, patch_dim]`` pixels in merge order."""
        patch_dim = self.config.vision_config.patch_dim
        if isinstance(pixel_values, (list, tuple)):
            flat = torch.cat([p.reshape(-1, patch_dim) for p in pixel_values], dim=0)
        else:
            flat = pixel_values.reshape(-1, patch_dim)
        expected = int(image_grid_thw.prod(dim=1).sum().item())
        if flat.shape[0] != expected:
            raise ValueError(
                f"PaddleOCR-VL got {flat.shape[0]} pixel patches, but "
                f"image_grid_thw gives {expected}. Send the output of the "
                "PaddleOCR-VL image processor."
            )
        perm = compute_merge_order_permutation(
            image_grid_thw, self.config.vision_config.spatial_merge_size
        )
        return flat.index_select(0, perm)

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_grid_thw: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the images and write the projected rows into the encoder cache.

        Each image takes one attention block of the vision encoder and its own
        run of encoder cache blocks. One encoder call runs as many images as
        the largest compiled graph has blocks. The unused blocks of a call
        have empty bounds and write to the scratch block.

        Args:
            pixel_values: ``[total_patches, 3, 14, 14]`` in raster order, or a
                list with one such tensor for each image.
            image_grid_thw: ``[num_images, 3]`` grid of each image.
            encoder_cache: The ``EncoderCacheBlocks`` of the runner.
            mm_hashes: The mm_hash of each image, in grid order.

        Raises:
            ValueError: For video input, a missing input, an image with more
                patches than the encoder block, or a wrong pixel count.
        """
        if kwargs.get("pixel_values_videos") is not None:
            raise ValueError(
                "PaddleOCR-VL on Neuron does not support video input. Send image "
                "input only."
            )
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("embed_multimodal needs pixel_values and image_grid_thw.")
        if isinstance(image_grid_thw, (list, tuple)):
            image_grid_thw = torch.stack([torch.as_tensor(g) for g in image_grid_thw])
        grid = image_grid_thw.reshape(-1, 3).to(torch.int64)
        num_images = grid.shape[0]
        if mm_hashes is None or len(mm_hashes) != num_images:
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {num_images} images. Give one mm_hash per image."
            )

        cache = encoder_cache
        vc = self.config.vision_config
        enc = vc.neuron_config
        block_size = enc.encoder_attention_block_size
        merge_unit = vc.spatial_merge_size**2
        merged_rows = block_size // merge_unit
        cache_block_size = cache.block_size

        # 1. Check and preprocess every image before any cache allocation, so
        #    that an image that is not valid leaves no orphan cache block.
        tokens_per_image = grid.prod(dim=1).tolist()
        for i, n in enumerate(tokens_per_image):
            if n > block_size:
                raise ValueError(
                    f"Image {i} has {n} patches, more than "
                    f"encoder_attention_block_size={block_size}. Increase the "
                    "encoder block size, or decrease max_pixels."
                )
        pixels = self._flatten_pixel_values(pixel_values, grid).to(torch.bfloat16)
        cos, sin = compute_rotary_pos_emb(
            grid, vc.head_dim, vc.spatial_merge_size, theta=vc.rope_theta
        )
        pos_idx, pos_weight = compute_half_pixel_indices_and_weights(
            grid, vc.num_grid_per_side, vc.spatial_merge_size
        )
        pixels = pixels.split(tokens_per_image)
        cos = cos.split(tokens_per_image)
        sin = sin.split(tokens_per_image)
        pos_idx = pos_idx.split(tokens_per_image, dim=1)
        pos_weight = pos_weight.split(tokens_per_image, dim=1)

        # 2. Allocate the cache blocks of each image and map each projected
        #    row to its flat cache slot.
        slots = []
        for i, n in enumerate(tokens_per_image):
            num_merged = n // merge_unit
            blocks = torch.tensor(
                cache.allocate(
                    mm_hashes[i],
                    cache.dense_tokens_per_block(num_merged, cache_block_size),
                ),
                dtype=torch.int64,
            )
            rows = torch.arange(num_merged, dtype=torch.int64)
            slots.append(
                blocks[rows // cache_block_size] * cache_block_size
                + rows % cache_block_size
            )
        scratch = cache.scratch_block_id * cache_block_size + (
            torch.arange(merged_rows, dtype=torch.int64) % cache_block_size
        )

        # 3. Run the encoder on chunks of images, one image in each block.
        graph_blocks = self._graph_block_counts(enc)
        device = next(self.visual.parameters()).device
        for start in range(0, num_images, graph_blocks[-1]):
            chunk = list(range(start, min(start + graph_blocks[-1], num_images)))
            num_blocks = next(g for g in graph_blocks if g >= len(chunk))
            shape = (num_blocks, block_size)
            packed_pixels = torch.zeros(*shape, vc.patch_dim, dtype=torch.bfloat16)
            packed_cos = torch.zeros(*shape, vc.head_dim, dtype=torch.float32)
            packed_sin = torch.zeros(*shape, vc.head_dim, dtype=torch.float32)
            packed_idx = torch.zeros(4, *shape, dtype=torch.int32)
            packed_weight = torch.zeros(4, *shape, dtype=torch.float32)
            write_indices = []
            for b, i in enumerate(chunk):
                n = tokens_per_image[i]
                packed_pixels[b, :n] = pixels[i]
                packed_cos[b, :n] = cos[i]
                packed_sin[b, :n] = sin[i]
                packed_idx[:, b, :n] = pos_idx[i]
                packed_weight[:, b, :n] = pos_weight[i]
                write_indices.append(
                    torch.cat([slots[i], scratch[slots[i].shape[0] :]])
                )
            write_indices.extend([scratch] * (num_blocks - len(chunk)))
            bound_min, bound_max = compute_block_bounds(
                [tokens_per_image[i] for i in chunk] + [0] * (num_blocks - len(chunk)),
                block_size,
            )

            # Scope the "encoder" graph arguments, so that the graph hashes to
            # the same arguments (-O3) as the warmup.
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    packed_pixels.to(device),
                    packed_idx.to(device),
                    packed_weight.to(device),
                    packed_cos.to(device),
                    packed_sin.to(device),
                    bound_min.to(device),
                    bound_max.to(device),
                    cache.buffer,
                    torch.cat(write_indices).to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images, %d patches, %d encoder calls",
            num_images,
            sum(tokens_per_image),
            math.ceil(num_images / graph_blocks[-1]),
        )

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, has_lm_head: bool
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its checkpoint key or keys.

        Args:
            num_layers: The number of text decoder layers.
            has_lm_head: True if the checkpoint has ``lm_head.weight``. If
                False, the LM head reads the embedding.

        Example:
            >>> m = PaddleOCRVLForConditionalGeneration.build_text_weight_mappings(
            ...     18, True
            ... )
            >>> m["lm_head.weight"]
            'lm_head.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            ours = f"language_model.layers.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            for proj in ("gate", "up", "down"):
                mappings[f"{ours}.mlp.{proj}_proj_weight"] = (
                    f"{hf}.mlp.{proj}_proj.weight"
                )

        embed_key = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        mappings["language_model.embed_tokens.weight"] = embed_key
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        mappings["lm_head.weight"] = HF_LM_HEAD_KEY if has_lm_head else embed_key
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text and vision weights of this rank from the checkpoint.

        The text decoder is under ``model.*``, the vision encoder under
        ``visual.vision_model.*``, the projector under ``mlp_AR.*`` and the
        head is ``lm_head.weight``. The LM head reads ``lm_head.weight`` when
        the checkpoint has it, and the embedding otherwise.

        Raises:
            RuntimeError: If a mapped checkpoint key is missing.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        names = checkpoint.get_tensor_names()
        has_lm_head = HF_LM_HEAD_KEY in names
        if not has_lm_head:
            logger.info(
                "The PaddleOCR-VL checkpoint has no %s. The LM head reads %s.",
                HF_LM_HEAD_KEY,
                f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            )
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), has_lm_head
        )
        missing = sorted(
            {k for v in mappings.values() for k in (v if isinstance(v, list) else [v])}
            - set(names)
        )
        if missing:
            raise RuntimeError(
                f"The PaddleOCR-VL checkpoint has no tensor for {len(missing)} "
                f"keys, for example {missing[:4]}. Use the original checkpoint."
            )

        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision encoder uses the encoder TP group, not the text TP group.
        self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
