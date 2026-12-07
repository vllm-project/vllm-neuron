# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PaddleOCR-VL vision encoder and projector (BF16).

Architecture::

    pixel_values -> patch embedding (matmul) + resized position embedding
    -> 27 x [LayerNorm -> attention (2D RoPE) -> LayerNorm -> MLP]
    -> post LayerNorm -> projector (LayerNorm -> 2x2 merge -> MLP)
    -> encoder cache write

The encoder is a SigLIP-style NaViT. The attention, MLP and projector modules
are adapted from the Qwen3-VL vision encoder of the plugin
(``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py``), which has the same
block-packed layout. These are the PaddleOCR-VL parts:

- The checkpoint has separate q, k and v projections. The loaders fuse them.
- The encoder MLP uses the tanh GELU (``gelu_pytorch_tanh``). The projector
  uses the erf GELU.
- The 2D RoPE is applied in float32 and cast back, as the reference does.
- The patch embedding is a Conv2d with a temporal patch size of 1, run as a
  matmul.
- The learned 27 x 27 position grid is resized with half-pixel bilinear
  weights (``align_corners=False``). The host computes the 4 corners and
  their weights, and the graph does the lookup and the weighted sum.
- A post LayerNorm comes before the projector. The projector LayerNorm uses
  ``eps=1e-5``.

All tensors are ``[num_blocks, block_size, hidden]``. Each block holds at most
one image, and the rows of an image are in merge order.

PARALLELISM:
  DP: The blocks are split across the encoder DP group, and the projected
      rows are all-gathered before the cache write.
  TP: The attention heads, the MLP width and the projector width are sharded
      across the encoder TP group.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .weight_loaders import patch_embed_weight_loader, vis_qkv_bias_loader

HF_VISION_PREFIX = "visual.vision_model"
HF_PROJECTOR_PREFIX = "mlp_AR"

#: The checkpoint keeps a SigLIP pooling head and a packing position table.
#: The model forward does not use them, and transformers and vLLM ignore them
#: too, so they are not loaded.
IGNORED_CHECKPOINT_PREFIXES = (
    f"{HF_VISION_PREFIX}.head.",
    f"{HF_VISION_PREFIX}.embeddings.packing_position_embedding.",
)

#: The sequence-packed attention kernel loads the bounds in tiles of this many
#: rows, so the attention sequence of a block must be a multiple of it. The
#: encoder pads each block up to it (the Qwen3-VL vision encoder of the plugin
#: does the same).
ATTN_SEQ_ALIGN = 128


@allow_in_graph_cacheable
def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Tanh GELU (``gelu_pytorch_tanh``) that Dynamo traces on Neuron."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@allow_in_graph_cacheable
def gelu_erf(x: torch.Tensor) -> torch.Tensor:
    """Erf GELU (``nn.GELU()``) that Dynamo traces on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension: ``[-x2, x1]``."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class PaddleOCRVLVisionMLP(nn.Module):
    """Encoder MLP: fc1 -> tanh GELU -> fc2, with the width sharded over TP.

    Adapted from ``Qwen3VLVisionMLP`` of the plugin.

    Args:
        hidden_size: The input and output width.
        intermediate_size: The MLP width.
        dtype: The weight dtype.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        # >>> PARALLELISM: encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The vision intermediate_size ({intermediate_size}) is not a "
                f"multiple of the encoder TP size ({self.world_size})."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size

        self.fc1_weight = nn.Parameter(
            torch.empty(hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        # >>> PARALLELISM: fc1 sharded on its output, fc2 on its input <<<
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = hidden_states @ self.fc1_weight + self.fc1_bias
        output = gelu_tanh(output)
        output = output @ self.fc2_weight

        # >>> PARALLELISM: all-reduce across the encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output + self.fc2_bias


class PaddleOCRVLVisionAttention(nn.Module):
    """Bidirectional encoder attention with 2D RoPE and per-block bounds.

    Adapted from ``Qwen3VLVisionAttention`` of the plugin. The checkpoint has
    separate q, k and v projections, which the loaders fuse into
    ``qkv_weight`` and ``qkv_bias``.

    Args:
        num_heads: The total vision heads.
        head_dim: The dimension of one head.
        hidden_size: The vision width (``num_heads * head_dim``).
        dtype: The weight dtype.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.scale = head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: heads sharded across the encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"The vision heads ({num_heads}) are not a multiple of the "
                f"encoder TP size ({self.world_size})."
            )
        self.num_heads_per_rank = num_heads // self.world_size
        hd = self.num_heads_per_rank * head_dim

        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * hd, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        # >>> PARALLELISM: shard q, k and v by heads, then fuse <<<
        set_weight_loader(
            self.qkv_weight,
            fused_qkv_weight_loader(
                q_size=hd,
                kv_size=hd,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=1,
            ),
        )
        set_weight_loader(
            self.qkv_bias, vis_qkv_bias_loader(self.num_heads_per_rank, head_dim)
        )
        set_weight_loader(
            self.proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=hd,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Attention inside each block.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden]``.
            cos: ``[num_blocks, block_size, head_dim]`` float32.
            sin: ``[num_blocks, block_size, head_dim]`` float32.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive.

        Returns:
            ``[num_blocks, block_size, hidden]``.
        """
        num_blocks, block_size, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)
        nh = self.num_heads_per_rank

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        hd = nh * self.head_dim
        q = qkv[:, :, :hd].view(num_blocks, block_size, nh, self.head_dim)
        k = qkv[:, :, hd : 2 * hd].view(num_blocks, block_size, nh, self.head_dim)
        v = qkv[:, :, 2 * hd :].view(num_blocks, block_size, nh, self.head_dim)

        # <-- MODEL-SPECIFIC: the reference applies the RoPE in float32 and
        # casts the result back to the weight dtype.
        cos_sq = cos.to(torch.float32).unsqueeze(2)
        sin_sq = sin.to(torch.float32).unsqueeze(2)
        q32 = q.to(torch.float32)
        k32 = k.to(torch.float32)
        q = (q32 * cos_sq + _rotate_half(q32) * sin_sq).to(self.dtype)
        k = (k32 * cos_sq + _rotate_half(k32) * sin_sq).to(self.dtype)

        q = q.permute(0, 2, 1, 3).reshape(num_blocks * nh, block_size, self.head_dim)
        k = k.permute(0, 2, 1, 3).reshape(num_blocks * nh, block_size, self.head_dim)
        v = v.permute(0, 2, 1, 3).reshape(num_blocks * nh, block_size, self.head_dim)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(nh, dim=0),
            bound_max=bound_max.repeat_interleave(nh, dim=0),
        )

        # [num_blocks * nh, S, D] -> [num_blocks, nh, D, S] for NF.o_proj.
        attn_output = attn_output.view(
            num_blocks, nh, block_size, self.head_dim
        ).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)

        # >>> PARALLELISM: all-reduce across the encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output + self.proj_bias


class PaddleOCRVLVisionBlock(nn.Module):
    """One pre-norm encoder layer: LN1 -> attention -> LN2 -> MLP."""

    def __init__(self, config, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        eps = config.layer_norm_eps
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.attn = PaddleOCRVLVisionAttention(
            config.num_attention_heads, config.head_dim, config.hidden_size, dtype
        )
        self.mlp = PaddleOCRVLVisionMLP(
            config.hidden_size, config.intermediate_size, dtype
        )

    def forward(self, hidden_states, cos, sin, bound_min, bound_max):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cos, sin, bound_min, bound_max
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class PaddleOCRVLProjector(nn.Module):
    """The projector: LayerNorm -> 2 x 2 merge -> Linear -> GELU -> Linear.

    Adapted from ``Qwen3VLVisionPatchMerger`` of the plugin (the variant with
    the LayerNorm before the merge). Each group of ``spatial_merge_size ** 2``
    adjacent rows is one window, so the merge is a reshape.

    Args:
        hidden_size: The vision width.
        out_hidden_size: The text width.
        spatial_merge_size: The merge factor of each spatial axis.
        eps: The LayerNorm epsilon.
        dtype: The weight dtype.
    """

    def __init__(
        self,
        hidden_size: int,
        out_hidden_size: int,
        spatial_merge_size: int,
        eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.merged_hidden_size = hidden_size * self.spatial_merge_unit

        # >>> PARALLELISM: encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.merged_hidden_size % self.world_size != 0:
            raise ValueError(
                f"The projector width ({self.merged_hidden_size}) is not a "
                f"multiple of the encoder TP size ({self.world_size})."
            )
        self.merged_hidden_per_rank = self.merged_hidden_size // self.world_size

        self.norm = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.fc1_weight = nn.Parameter(
            torch.empty(
                self.merged_hidden_size, self.merged_hidden_per_rank, dtype=dtype
            )
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.merged_hidden_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.merged_hidden_per_rank, out_hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(out_hidden_size, dtype=dtype))

        # >>> PARALLELISM: fc1 sharded on its output, fc2 on its input <<<
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.merged_hidden_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.merged_hidden_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.merged_hidden_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``[N, B, hidden]`` -> ``[N, B / merge_unit, out_hidden_size]``."""
        num_blocks, block_size, _ = hidden_states.shape
        if block_size % self.spatial_merge_unit != 0:
            raise ValueError(
                f"The block size {block_size} is not a multiple of the merge "
                f"unit {self.spatial_merge_unit}."
            )
        x = self.norm(hidden_states).reshape(-1, self.merged_hidden_size)
        x = gelu_erf(x @ self.fc1_weight + self.fc1_bias)
        x = x @ self.fc2_weight

        # >>> PARALLELISM: all-reduce across the encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(x)

        x = x + self.fc2_bias
        return x.view(num_blocks, block_size // self.spatial_merge_unit, -1)


class PaddleOCRVLVisionModel(nn.Module):
    """The PaddleOCR-VL vision encoder and projector, with the cache write.

    Args:
        config: A ``PaddleOCRVLVisionConfig``.
        dtype: The weight dtype.
    """

    def __init__(self, config, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        hidden = config.hidden_size

        # >>> PARALLELISM: encoder DP group for the block scatter and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_weight = nn.Parameter(
            torch.empty(config.patch_dim, hidden, dtype=dtype)
        )
        self.patch_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))
        set_weight_loader(self.patch_weight, patch_embed_weight_loader())

        self.position_embedding = nn.Embedding(
            config.num_grid_per_side**2, hidden, dtype=dtype
        )
        self.blocks = nn.ModuleList(
            [
                PaddleOCRVLVisionBlock(config, dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(
            hidden, eps=config.layer_norm_eps, dtype=dtype
        )
        self.merger = PaddleOCRVLProjector(
            hidden_size=hidden,
            out_hidden_size=config.out_hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            eps=config.projector_layer_norm_eps,
            dtype=dtype,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        pos_emb_idx: torch.Tensor,
        pos_emb_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the packed blocks and write the rows into the encoder cache.

        Args:
            pixel_values: ``[num_blocks, block_size, patch_dim]``.
            pos_emb_idx: ``[4, num_blocks, block_size]`` int32 grid corners.
            pos_emb_weight: ``[4, num_blocks, block_size]`` float32 weights.
            cos: ``[num_blocks, block_size, head_dim]`` float32.
            sin: ``[num_blocks, block_size, head_dim]`` float32.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                out_hidden_size]``, the on-device encoder cache (updated in
                place).
            write_indices: ``[num_blocks * block_size / merge_unit]`` int64.
                The flat cache slot ``cache_block * cache_block_size + offset``
                of each projected row, in block-major order. Pad rows map to
                the scratch block.

        Returns:
            The updated ``encoder_cache_buffer`` (the same tensor).
        """
        # >>> PARALLELISM: DP scatter, each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            blocks_per_rank = pixel_values.shape[0] // self.dp_size
            dp_offset = (
                self.dp_group.rank_in_group_tensor.to(torch.int64) * blocks_per_rank
            )
            dp_indices = (
                torch.arange(
                    blocks_per_rank, device=pixel_values.device, dtype=torch.int64
                )
                + dp_offset
            )
            pixel_values = pixel_values.index_select(0, dp_indices)
            pos_emb_idx = pos_emb_idx.index_select(1, dp_indices)
            pos_emb_weight = pos_emb_weight.index_select(1, dp_indices)
            cos = cos.index_select(0, dp_indices)
            sin = sin.index_select(0, dp_indices)
            bound_min = bound_min.index_select(0, dp_indices)
            bound_max = bound_max.index_select(0, dp_indices)

        # Pad the attention sequence to a multiple of ATTN_SEQ_ALIGN. The pad
        # rows have bound_min == bound_max == 0, so they attend to nothing.
        real_block_size = pixel_values.shape[1]
        padded_block_size = math.ceil(real_block_size / ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN
        seq_pad = padded_block_size - real_block_size
        real_merged = real_block_size // self.merger.spatial_merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))
            pos_emb_idx = F.pad(pos_emb_idx, (0, seq_pad))
            pos_emb_weight = F.pad(pos_emb_weight, (0, seq_pad))

        # Step 1: patch embedding and the resized position embedding.
        hidden_states = (
            pixel_values.to(self.dtype) @ self.patch_weight + self.patch_bias
        )
        corners = self.position_embedding(pos_emb_idx.long()).to(torch.float32)
        pos_embeds = (corners * pos_emb_weight.to(torch.float32).unsqueeze(-1)).sum(0)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        # Step 2: encoder layers and the post LayerNorm.
        for block in self.blocks:
            hidden_states = block(hidden_states, cos, sin, bound_min, bound_max)
        hidden_states = self.post_layernorm(hidden_states)

        # Step 3: projector. [N, B, 1152] -> [N, B / 4, out_hidden_size].
        merged = self.merger(hidden_states)
        if seq_pad > 0:
            merged = merged[:, :real_merged]

        # >>> PARALLELISM: DP gather, combine the blocks of all DP ranks <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        # Step 4: scatter each projected row into its cache slot. Index the 3D
        # buffer with (block, offset): an in-place write through a reshaped
        # view does not reach the aliased buffer on the device.
        cache_block_size = encoder_cache_buffer.shape[1]
        out_dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            merged.reshape(-1, out_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map each parameter name to its checkpoint key or keys."""
        v = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "patch_weight": f"{v}.embeddings.patch_embedding.weight",
            "patch_bias": f"{v}.embeddings.patch_embedding.bias",
            "position_embedding.weight": f"{v}.embeddings.position_embedding.weight",
            "post_layernorm.weight": f"{v}.post_layernorm.weight",
            "post_layernorm.bias": f"{v}.post_layernorm.bias",
        }
        for i in range(num_layers):
            ours = f"blocks.{i}"
            ckpt = f"{v}.encoder.layers.{i}"
            attn = f"{ckpt}.self_attn"
            mappings[f"{ours}.attn.qkv_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{ours}.attn.qkv_bias"] = [
                f"{attn}.q_proj.bias",
                f"{attn}.k_proj.bias",
                f"{attn}.v_proj.bias",
            ]
            mappings[f"{ours}.attn.proj_weight"] = f"{attn}.out_proj.weight"
            mappings[f"{ours}.attn.proj_bias"] = f"{attn}.out_proj.bias"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{ckpt}.mlp.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{ckpt}.mlp.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{ckpt}.mlp.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{ckpt}.mlp.fc2.bias"
            for norm in ("1", "2"):
                for p in ("weight", "bias"):
                    mappings[f"{ours}.norm{norm}.{p}"] = f"{ckpt}.layer_norm{norm}.{p}"

        a = HF_PROJECTOR_PREFIX
        mappings["merger.norm.weight"] = f"{a}.pre_norm.weight"
        mappings["merger.norm.bias"] = f"{a}.pre_norm.bias"
        mappings["merger.fc1_weight"] = f"{a}.linear_1.weight"
        mappings["merger.fc1_bias"] = f"{a}.linear_1.bias"
        mappings["merger.fc2_weight"] = f"{a}.linear_2.weight"
        mappings["merger.fc2_bias"] = f"{a}.linear_2.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
    ) -> None:
        """Load the encoder and projector weights of this encoder TP rank.

        Raises:
            RuntimeError: If a parameter gets no checkpoint tensor.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        load = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        sd = load(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
        ).state_dict

        missing = sorted(set(dict(self.named_parameters())) - set(sd))
        if missing:
            raise RuntimeError(
                f"The PaddleOCR-VL vision weights miss {len(missing)} parameters, "
                f"for example {missing[:4]}. Use the original checkpoint."
            )
        for name, tensor in sd.items():
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=False, assign=True)
