# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BLIP-2 image encoder: ViT-g vision tower, Q-Former and language projection.

One encoder graph runs the full image path:

    pixel_values [n, 3, 224, 224]
      -> patch embedding + CLS + learned positions      [n, 257, 1408]
      -> 39 pre-LN ViT layers (encoder TP)              [n, 257, 1408]
      -> post_layernorm
      -> Q-Former (32 query tokens, replicated)         [n, 32, 768]
      -> language_projection                            [n, 32, 2560]
      -> write into the encoder cache (1 image = 1 block)

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    BLIP-2-specific code.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig
from .weight_loaders import (
    patch_embedding_weight_loader,
    vision_qkv_bias_loader,
    vision_qkv_weight_loader,
)

# The attention kernel reads the bounds with a stride of 128 tokens. Pad the
# vision sequence (257 tokens) to a multiple of this value.
_ATTN_SEQ_ALIGN = 128

# HF checkpoint prefixes.
HF_VISION_PREFIX = "vision_model"
HF_QFORMER_PREFIX = "qformer"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU. Dynamo cannot trace the patched F.gelu on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def layer_norm_fp32_stats(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply ``norm`` with FP32 statistics and round the result to ``x.dtype`` once.

    This is what the BF16 reference computes: the host LayerNorm kernel of
    torch takes the mean, the variance and the normalization of a BF16 input in
    FP32 and rounds the output once. The explicit casts keep the compiled
    graph from computing the statistics in BF16.
    """
    return F.layer_norm(
        x.float(),
        norm.normalized_shape,
        norm.weight.float(),
        norm.bias.float(),
        norm.eps,
    ).to(x.dtype)


def padded_vision_seq_len(num_positions: int) -> int:
    """Return the vision sequence length after the pad to the kernel alignment."""
    return math.ceil(num_positions / _ATTN_SEQ_ALIGN) * _ATTN_SEQ_ALIGN


# =============================================================================
# Vision tower
# =============================================================================


class Blip2VisionEmbeddings(nn.Module):
    """Patch embedding, CLS token and learned absolute positions.

    <-- MODEL-SPECIFIC: Conv2d(kernel=stride=14) runs as a reshape and one
    matmul. The checkpoint weight is packed to [C * P * P, hidden].
    """

    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        hidden = config.hidden_size
        self.patch_weight = nn.Parameter(
            torch.empty(config.patch_dim, hidden, dtype=dtype)
        )
        self.patch_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(1, 1, hidden, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(1, config.num_positions, hidden, dtype=dtype)
        )
        set_weight_loader(self.patch_weight, patch_embedding_weight_loader())

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n, c, h, w = pixel_values.shape
        p = self.config.patch_size
        gh, gw = h // p, w // p
        # [n, C, gh, P, gw, P] -> [n, gh, gw, C, P, P] -> [n, gh * gw, C * P * P]
        patches = (
            pixel_values.view(n, c, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(n, gh * gw, c * p * p)
        )
        x = patches @ self.patch_weight + self.patch_bias
        cls = self.class_embedding.expand(n, 1, -1)
        x = torch.cat([cls, x], dim=1)
        return x + self.position_embedding[:, : x.shape[1], :]


class Blip2VisionAttention(nn.Module):
    """ViT self-attention with fused LayerNorm and fused QKV bias.

    >>> PARALLELISM: encoder TP <<<
    - Heads are sharded across the encoder TP ranks.
    - The output projection is row-parallel. All-reduce, then add the bias.

    <-- MODEL-SPECIFIC:
    - layer_norm1 is folded into the QKV kernel.
    - One fused ``qkv`` Linear in the checkpoint.
    - Bidirectional attention. The bounds mask the padded tokens.
    """

    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision num_attention_heads ({self.num_heads}) is not divisible "
                f"by the encoder TP size ({self.world_size}). Set "
                "encoder_neuron_config.tp_size to a divisor of the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        shard = self.num_heads_per_rank * self.head_dim

        self.layer_norm1 = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * shard, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * shard, dtype=self.dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(shard, self.hidden_size, dtype=self.dtype)
        )
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        set_weight_loader(
            self.qkv_weight,
            vision_qkv_weight_loader(
                self.hidden_size,
                self.num_heads_per_rank,
                self.head_dim,
                self.world_size,
            ),
        )
        set_weight_loader(
            self.qkv_bias,
            vision_qkv_bias_loader(
                self.hidden_size,
                self.num_heads_per_rank,
                self.head_dim,
                self.world_size,
            ),
        )
        set_weight_loader(
            self.proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=shard,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Run attention on ``[n, S, H]``. The bounds are ``[n * h_r, S, 1]`` int32."""
        n, seq_len, _ = hidden_states.shape
        hr, hd = self.num_heads_per_rank, self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            norm_weights=self.layer_norm1.weight.unsqueeze(0),
            eps=self.layer_norm1.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias.unsqueeze(0),
            norm_b=self.layer_norm1.bias.unsqueeze(0),
        )
        shard = hr * hd
        q = qkv[:, :, :shard]
        k = qkv[:, :, shard : 2 * shard]
        v = qkv[:, :, 2 * shard :]

        # [n, S, h_r, d] -> [n * h_r, S, d]
        q = q.view(n, seq_len, hr, hd).permute(0, 2, 1, 3).reshape(n * hr, seq_len, hd)
        k = k.view(n, seq_len, hr, hd).permute(0, 2, 1, 3).reshape(n * hr, seq_len, hd)
        v = v.view(n, seq_len, hr, hd).permute(0, 2, 1, 3).reshape(n * hr, seq_len, hd)

        attn = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )
        # [n * h_r, d, S] -> [n, h_r, d, S] for NF.o_proj
        attn = attn.view(n, hr, hd, seq_len)
        output = NF.o_proj(attn, self.proj_weight)

        # >>> PARALLELISM: row-parallel projection. Add the bias after the reduce. <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


class Blip2VisionMLP(nn.Module):
    """ViT MLP: fc1 -> GELU -> fc2.

    >>> PARALLELISM: fc1 is column-parallel, fc2 is row-parallel. <<<
    """

    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        dtype = config.torch_dtype
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Vision intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the encoder TP size ({self.world_size})."
            )
        inter = config.intermediate_size // self.world_size
        hidden = config.hidden_size
        self.fc1_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(inter, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=inter, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up = hidden_states @ self.fc1_weight + self.fc1_bias
        output = gelu(up) @ self.fc2_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


class Blip2VisionLayer(nn.Module):
    """Pre-LN ViT layer. ``self_attn`` owns layer_norm1."""

    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.self_attn = Blip2VisionAttention(config)
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=config.torch_dtype
        )
        self.mlp = Blip2VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            hidden_states, bound_min, bound_max
        )
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


# =============================================================================
# Q-Former (replicated on each rank)
# =============================================================================
#
# The module names match the HF checkpoint keys, so the weight mapping is the
# identity. The Q-Former and the query tokens run in BF16, the served dtype.
# A BF16 load of the transformers Blip2ForConditionalGeneration does the same:
# its ``_keep_in_fp32_modules = ["query_tokens", "qformer"]`` applies to an FP16
# load only (transformers 5.17).


class Blip2QFormerMultiHeadAttention(nn.Module):
    """Q-Former attention. Cross-attention takes K and V from the image embeds."""

    def __init__(self, config: Blip2QFormerConfig, is_cross_attention: bool):
        super().__init__()
        dtype = config.torch_dtype
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        kv_in = config.encoder_hidden_size if is_cross_attention else config.hidden_size
        self.query = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.key = nn.Linear(kv_in, config.hidden_size, dtype=dtype)
        self.value = nn.Linear(kv_in, config.hidden_size, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_states: torch.Tensor,
        kv_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n, q_len, _ = hidden_states.shape
        kv_len = kv_states.shape[1]
        h, d = self.num_heads, self.head_dim
        q = self.query(hidden_states).view(n, q_len, h, d).transpose(1, 2)
        k = self.key(kv_states).view(n, kv_len, h, d).transpose(1, 2)
        v = self.value(kv_states).view(n, kv_len, h, d).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (d**-0.5)
        if kv_bias is not None:
            scores = scores + kv_bias
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)  # [n, h, q_len, d]
        return out.transpose(1, 2).reshape(n, q_len, h * d)


class Blip2QFormerSelfOutput(nn.Module):
    """Dense projection, then LayerNorm(h + input)."""

    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        dtype = config.torch_dtype
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor):
        return layer_norm_fp32_stats(
            self.LayerNorm, self.dense(hidden_states) + input_tensor
        )


class Blip2QFormerAttention(nn.Module):
    def __init__(self, config: Blip2QFormerConfig, is_cross_attention: bool = False):
        super().__init__()
        self.attention = Blip2QFormerMultiHeadAttention(config, is_cross_attention)
        self.output = Blip2QFormerSelfOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_states: torch.Tensor,
        kv_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.output(
            self.attention(hidden_states, kv_states, kv_bias), hidden_states
        )


class Blip2QFormerIntermediate(nn.Module):
    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        self.dense = nn.Linear(
            config.hidden_size, config.intermediate_size, dtype=config.torch_dtype
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return gelu(self.dense(hidden_states))


class Blip2QFormerOutput(nn.Module):
    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        dtype = config.torch_dtype
        self.dense = nn.Linear(
            config.intermediate_size, config.hidden_size, dtype=dtype
        )
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor):
        return layer_norm_fp32_stats(
            self.LayerNorm, self.dense(hidden_states) + input_tensor
        )


class Blip2QFormerLayer(nn.Module):
    """Self-attention, cross-attention on even layers, then the query MLP.

    <-- MODEL-SPECIFIC: BLIP-2 has no text input to the Q-Former, so only the
    query branch (``intermediate_query`` / ``output_query``) runs.
    """

    def __init__(self, config: Blip2QFormerConfig, layer_idx: int):
        super().__init__()
        self.attention = Blip2QFormerAttention(config)
        self.has_cross_attention = config.has_cross_attention(layer_idx)
        if self.has_cross_attention:
            self.crossattention = Blip2QFormerAttention(config, is_cross_attention=True)
        self.intermediate_query = Blip2QFormerIntermediate(config)
        self.output_query = Blip2QFormerOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_embeds: torch.Tensor,
        image_bias: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.attention(hidden_states, hidden_states)
        if self.has_cross_attention:
            hidden_states = self.crossattention(hidden_states, image_embeds, image_bias)
        return self.output_query(self.intermediate_query(hidden_states), hidden_states)


class Blip2QFormerEncoder(nn.Module):
    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        self.layer = nn.ModuleList(
            [Blip2QFormerLayer(config, i) for i in range(config.num_hidden_layers)]
        )


class Blip2QFormerModel(nn.Module):
    """Q-Former over the query tokens."""

    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        self.config = config
        self.layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=config.torch_dtype
        )
        self.encoder = Blip2QFormerEncoder(config)

    def forward(
        self,
        query_embeds: torch.Tensor,
        image_embeds: torch.Tensor,
        image_bias: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = layer_norm_fp32_stats(self.layernorm, query_embeds)
        for layer in self.encoder.layer:
            hidden_states = layer(hidden_states, image_embeds, image_bias)
        return hidden_states


# =============================================================================
# Top-level encoder
# =============================================================================


class Blip2Encoder(nn.Module):
    """Full BLIP-2 image encoder. The output goes to the encoder cache.

    Args:
        config: Composed BLIP-2 config. The encoder reads vision_config,
            qformer_config, num_query_tokens and text_config.hidden_size.
    """

    def __init__(self, config: Blip2Config) -> None:
        super().__init__()
        self.config = config
        vc = config.vision_config
        self.vision_config = vc
        self.num_query_tokens = config.num_query_tokens
        self.seq_len = vc.num_positions
        self.padded_seq_len = padded_vision_seq_len(self.seq_len)

        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
        )

        dp_group = get_neuron_encoder_dp_group()
        dp_size = dp_group.world_size if dp_group else 1
        if dp_size != 1:
            raise ValueError(
                f"BLIP-2 encoder data parallelism is not supported (dp_size="
                f"{dp_size}). Set encoder_neuron_config.dp_size to 1."
            )
        self.tp_group = get_neuron_encoder_tp_group()
        self.num_heads_per_rank = vc.num_attention_heads // self.tp_group.world_size

        dtype = vc.torch_dtype
        self.embeddings = Blip2VisionEmbeddings(vc)
        self.layers = nn.ModuleList(
            [Blip2VisionLayer(vc) for _ in range(vc.num_hidden_layers)]
        )
        self.post_layernorm = nn.LayerNorm(
            vc.hidden_size, eps=vc.layer_norm_eps, dtype=dtype
        )

        qc = config.qformer_config
        self.query_tokens = nn.Parameter(
            torch.empty(
                1, config.num_query_tokens, qc.hidden_size, dtype=qc.torch_dtype
            )
        )
        self.qformer = Blip2QFormerModel(qc)
        self.language_projection = nn.Linear(
            qc.hidden_size, config.text_config.hidden_size, dtype=dtype
        )

    def _vision_bounds(self, n: int, device: torch.device):
        """Build the attention bounds. Each token attends to the real tokens only."""
        shape = (n * self.num_heads_per_rank, self.padded_seq_len, 1)
        bound_min = torch.zeros(shape, dtype=torch.int32, device=device)
        bound_max = torch.full(shape, self.seq_len, dtype=torch.int32, device=device)
        return bound_min, bound_max

    def forward_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run the vision tower. Return the post-LN image embeds ``[n, 257, H]``."""
        n = pixel_values.shape[0]
        x = self.embeddings(pixel_values.to(self.vision_config.torch_dtype))
        pad = self.padded_seq_len - self.seq_len
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        bound_min, bound_max = self._vision_bounds(n, x.device)
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)
        x = self.post_layernorm(x)
        return x[:, : self.seq_len, :]

    def forward_qformer(self, image_embeds: torch.Tensor) -> torch.Tensor:
        """Run the Q-Former and the projection. Return ``[n, num_query_tokens, H_text]``."""
        n, kv_len, _ = image_embeds.shape
        query = self.query_tokens.expand(n, -1, -1)
        # Every image token is real, so the cross-attention bias is zero.
        image_bias = torch.zeros(
            n, 1, 1, kv_len, dtype=query.dtype, device=image_embeds.device
        )
        out = self.qformer(query, image_embeds.to(query.dtype), image_bias)
        return self.language_projection(out.to(self.language_projection.weight.dtype))

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_cache_buffer: torch.Tensor | None = None,
        write_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of images and write the result into the encoder cache.

        Args:
            pixel_values: ``[n, 3, 224, 224]``. A pad image (zeros) writes to the
                scratch block.
            encoder_cache_buffer: optional ``[num_cache_blocks, block_size, H_text]``
                device cache (input-output alias).
            write_block_ids: ``[n]`` int64. Image ``i`` goes to cache block
                ``write_block_ids[i]``. A pad image goes to the scratch block.

        Returns:
            The updated cache buffer, or ``[n, num_query_tokens, H_text]``
            when the call gives no cache.
        """
        x = self.forward_qformer(self.forward_vision(pixel_values))
        if encoder_cache_buffer is None:
            return x
        if write_block_ids is None or write_block_ids.shape[0] != x.shape[0]:
            raise ValueError(
                "The encoder cache write needs one write_block_ids entry for each "
                f"image: got {None if write_block_ids is None else write_block_ids.shape[0]} "
                f"for {x.shape[0]} images."
            )
        block_size = encoder_cache_buffer.shape[1]
        if block_size < self.num_query_tokens:
            raise ValueError(
                f"Encoder cache block size ({block_size}) is smaller than "
                f"num_query_tokens ({self.num_query_tokens}). Set "
                f"encoder_attention_block_size to {self.num_query_tokens}."
            )
        if block_size > self.num_query_tokens:
            x = F.pad(x, (0, 0, 0, block_size - self.num_query_tokens))
        encoder_cache_buffer.index_put_(
            (write_block_ids,), x.to(encoder_cache_buffer.dtype)
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(
        cls, num_vision_layers: int
    ) -> dict[str, str | list[str]]:
        """Map each encoder parameter name to its HF checkpoint key.

        The Q-Former, ``query_tokens`` and ``language_projection`` use the HF
        names, so they need no entry here.
        """
        v = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "embeddings.patch_weight": f"{v}.embeddings.patch_embedding.weight",
            "embeddings.patch_bias": f"{v}.embeddings.patch_embedding.bias",
            "embeddings.class_embedding": f"{v}.embeddings.class_embedding",
            "embeddings.position_embedding": f"{v}.embeddings.position_embedding",
            "post_layernorm.weight": f"{v}.post_layernorm.weight",
            "post_layernorm.bias": f"{v}.post_layernorm.bias",
        }
        for i in range(num_vision_layers):
            ours, hf = f"layers.{i}", f"{v}.encoder.layers.{i}"
            mappings.update(
                {
                    f"{ours}.self_attn.layer_norm1.weight": f"{hf}.layer_norm1.weight",
                    f"{ours}.self_attn.layer_norm1.bias": f"{hf}.layer_norm1.bias",
                    f"{ours}.self_attn.qkv_weight": f"{hf}.self_attn.qkv.weight",
                    f"{ours}.self_attn.qkv_bias": f"{hf}.self_attn.qkv.bias",
                    f"{ours}.self_attn.proj_weight": f"{hf}.self_attn.projection.weight",
                    f"{ours}.self_attn.proj_bias": f"{hf}.self_attn.projection.bias",
                    f"{ours}.layer_norm2.weight": f"{hf}.layer_norm2.weight",
                    f"{ours}.layer_norm2.bias": f"{hf}.layer_norm2.bias",
                    f"{ours}.mlp.fc1_weight": f"{hf}.mlp.fc1.weight",
                    f"{ours}.mlp.fc1_bias": f"{hf}.mlp.fc1.bias",
                    f"{ours}.mlp.fc2_weight": f"{hf}.mlp.fc2.weight",
                    f"{ours}.mlp.fc2_bias": f"{hf}.mlp.fc2.bias",
                }
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: str = "cpu", *, cpu_mode: bool = True
    ) -> None:
        """Load the encoder weights from the HF safetensors checkpoint.

        The loader casts each FP32 checkpoint tensor to the BF16 dtype of its
        parameter. A missing checkpoint key raises an error.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_rank = self.tp_group.rank_in_group
        tp_size = self.tp_group.world_size
        mappings = self.build_weight_mappings(len(self.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        load = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        sd = load(
            rank=tp_rank,
            world_size=tp_size,
            model=self,
            mappings=mappings,
            device=device,
        ).state_dict

        params = dict(self.named_parameters())
        for name, tensor in sd.items():
            target = params[name]
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(
                    f"Encoder weight {name} has shape {tuple(tensor.shape)}. The "
                    f"parameter has shape {tuple(target.shape)}. Check the "
                    "checkpoint and the encoder TP size."
                )
            if tensor.dtype != target.dtype:
                sd[name] = tensor.to(target.dtype)
        self.load_state_dict(sd, strict=True, assign=True)
