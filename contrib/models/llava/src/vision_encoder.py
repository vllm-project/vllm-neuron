# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA vision tower (BF16): CLIP ViT encoder and multimodal projector.

Pipeline::

    pixel patches -> patch matmul -> [CLS | patches] + position embedding
    -> pre_layrnorm -> encoder layers (up to vision_feature_layer)
    -> drop the class token -> projector (linear, GELU, linear)
    -> write into the on-device encoder cache

Each image occupies one block. A block holds the 576 patches of one image.
The encoder adds the class token, which gives 577 rows. Then it pads the rows to
640, a multiple of _ATTN_SEQ_ALIGN. The attention bounds of each row are
[0, 577), so a pad row reads real rows only and no real row reads a pad row.

The encoder stops at vision_feature_layer. For llava-1.5 this is -2, so the
encoder builds 23 of the 24 CLIP layers, and it does not build post_layernorm.
HF LLaVA reads hidden_states[-2], so the last layer and post_layernorm have no
effect on the output.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    Code specific to LLaVA.

PARALLELISM SHARDING:
  TP: Attention heads, MLP intermediate dim and projector intermediate dim are
      sharded on the encoder TP group. That group is independent of the text
      TP group.
  DP: Blocks are scattered across the encoder DP group and gathered after the
      projector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .activation import vision_mlp
from .config import _ATTN_SEQ_ALIGN, LlavaVisionConfig
from .weight_loaders import (
    clip_patch_embed_loader,
    clip_qkv_bias_loader,
    clip_qkv_weight_loader,
)


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU activation via erf, traceable by torch.compile on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


class LlavaVisionAttention(nn.Module):
    """CLIP self-attention with the fused pre-attention LayerNorm.

    <-- MODEL-SPECIFIC: Separate Q/K/V with bias, no RoPE, bidirectional
    attention, LayerNorm with bias fused into the QKV kernel.
    """

    def __init__(self, config: LlavaVisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision num_attention_heads ({self.num_heads}) is not divisible "
                f"by the encoder TP size ({self.world_size}). Use an encoder TP "
                "size that divides the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        self.layer_norm1 = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * hd, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=self.dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(hd, self.hidden_size, dtype=self.dtype)
        )
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        set_weight_loader(
            self.qkv_weight,
            clip_qkv_weight_loader(self.num_heads_per_rank, self.head_dim),
        )
        set_weight_loader(
            self.qkv_bias,
            clip_qkv_bias_loader(self.num_heads_per_rank, self.head_dim),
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
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize, attend in each block and project.

        Args:
            hidden_states: ``[num_blocks, seq, hidden]``. Not normalized.
            bound_min: ``[num_blocks, seq, 1]`` int32 inclusive lower bound.
            bound_max: ``[num_blocks, seq, 1]`` int32 exclusive upper bound.

        Returns:
            ``[num_blocks, seq, hidden]``
        """
        num_blocks, seq, _ = hidden_states.shape
        n = self.num_heads_per_rank
        d = self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype),
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.view(1, -1),
            norm_type=NormType.LAYER_NORM,
            norm_weights=self.layer_norm1.weight.view(1, -1),
            norm_b=self.layer_norm1.bias.view(1, -1),
            eps=self.layer_norm1.eps,
        )
        hd = n * d
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        # [B, S, N*D] -> [B*N, S, D]
        q = q.view(num_blocks, seq, n, d).permute(0, 2, 1, 3).reshape(-1, seq, d)
        k = k.view(num_blocks, seq, n, d).permute(0, 2, 1, 3).reshape(-1, seq, d)
        v = v.view(num_blocks, seq, n, d).permute(0, 2, 1, 3).reshape(-1, seq, d)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(n, dim=0),
            bound_max=bound_max.repeat_interleave(n, dim=0),
        )

        # [B*N, S, D] -> [B, N, D, S] for NF.o_proj
        attn_output = attn_output.view(num_blocks, n, seq, d).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)  # [B, S, H]

        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output + self.proj_bias


class LlavaVisionMLP(nn.Module):
    """CLIP MLP with the fused pre-MLP LayerNorm.

    <-- MODEL-SPECIFIC: fc1 -> quick_gelu -> fc2, with bias. The NKI kernel
    Swish activation is x * sigmoid(1.702 * x), which is quick_gelu.
    ``activation.vision_mlp`` runs the same computation in torch where the
    kernel cannot run.
    """

    def __init__(self, config: LlavaVisionConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Vision intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the encoder TP size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        self.fc2_bias = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))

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
        """Normalize, then fc1 -> quick_gelu -> fc2 -> all-reduce -> + bias.

        Args:
            hidden_states: ``[num_blocks, seq, hidden]``. Not normalized.

        Returns:
            ``[num_blocks, seq, hidden]``
        """
        num_blocks, seq, hidden = hidden_states.shape
        x = hidden_states.reshape(num_blocks * seq, hidden)
        output = vision_mlp(
            x,
            self.layer_norm2.weight,
            self.layer_norm2.bias,
            self.layer_norm2.eps,
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
        )

        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        output = output + self.fc2_bias
        return output.view(num_blocks, seq, hidden)


class LlavaVisionEncoderLayer(nn.Module):
    """One pre-norm CLIP encoder layer.

    ``self_attn`` owns layer_norm1 and ``mlp`` owns layer_norm2, so this layer
    calls neither norm.
    """

    def __init__(self, config: LlavaVisionConfig) -> None:
        super().__init__()
        self.self_attn = LlavaVisionAttention(config)
        self.mlp = LlavaVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            hidden_states, bound_min, bound_max
        )
        hidden_states = hidden_states + self.mlp(hidden_states)
        return hidden_states


class LlavaMultiModalProjector(nn.Module):
    """Projector from the vision width to the text width.

    <-- MODEL-SPECIFIC: linear_1 -> GELU (erf) -> linear_2, with bias.

    >>> PARALLELISM: linear_1 is column-parallel and linear_2 is row-parallel
    on the encoder TP group, with one all-reduce. <<<

    The NKI MLP kernel needs the same input and output width. This projector
    maps 1024 to 4096, so it uses compiler-lowered matmuls.
    """

    def __init__(self, config: LlavaVisionConfig) -> None:
        super().__init__()
        dtype = config.torch_dtype
        out_dim = config.text_hidden_size

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if out_dim % self.world_size != 0:
            raise ValueError(
                f"Projector width ({out_dim}) is not divisible by the encoder TP "
                f"size ({self.world_size})."
            )
        self.out_per_rank = out_dim // self.world_size

        self.linear_1_weight = nn.Parameter(
            torch.empty(config.hidden_size, self.out_per_rank, dtype=dtype)
        )
        self.linear_1_bias = nn.Parameter(torch.empty(self.out_per_rank, dtype=dtype))
        self.linear_2_weight = nn.Parameter(
            torch.empty(self.out_per_rank, out_dim, dtype=dtype)
        )
        self.linear_2_bias = nn.Parameter(torch.empty(out_dim, dtype=dtype))

        set_weight_loader(
            self.linear_1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.linear_1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.linear_2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = gelu(hidden_states @ self.linear_1_weight + self.linear_1_bias)
        output = output @ self.linear_2_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.linear_2_bias


class LlavaVisionModel(nn.Module):
    """LLaVA vision tower: CLIP encoder up to the feature layer and projector."""

    def __init__(self, config: LlavaVisionConfig) -> None:
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        hidden = config.hidden_size

        # >>> PARALLELISM: Vision DP group for block scatter/gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.num_layers_used = config.num_layers_used
        self.num_positions = config.num_positions

        self.patch_embed_weight = nn.Parameter(
            torch.empty(config.patch_dim, hidden, dtype=dtype)
        )
        set_weight_loader(self.patch_embed_weight, clip_patch_embed_loader())
        self.class_embedding = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(self.num_positions, hidden, dtype=dtype)
        )
        self.pre_layrnorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [LlavaVisionEncoderLayer(config) for _ in range(self.num_layers_used)]
        )
        self.multi_modal_projector = LlavaMultiModalProjector(config)

    def padded_seq_len(self) -> int:
        """Return the attention sequence length after the class token and pad."""
        return (
            (self.num_positions + _ATTN_SEQ_ALIGN - 1) // _ATTN_SEQ_ALIGN
        ) * _ATTN_SEQ_ALIGN

    def forward(
        self,
        pixel_patches: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_block_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the image blocks and write the features into the cache.

        All shapes are static for a bucket. An unused block holds zero pixels
        and writes to the scratch cache block.

        Args:
            pixel_patches: ``[num_blocks, num_patches, patch_dim]``. One image
                in each block. The patch rows use ``(C, P, P)`` order.
            bound_min: ``[num_blocks, padded_seq, 1]`` int32.
            bound_max: ``[num_blocks, padded_seq, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, num_patches, text_hidden]``
                on-device cache (input-output alias).
            write_block_ids: ``[num_blocks]`` int64 cache block of each block.

        Returns:
            The updated encoder_cache_buffer.
        """
        # >>> PARALLELISM: DP scatter: each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            assert pixel_patches.shape[0] % self.dp_size == 0, (
                f"num_blocks ({pixel_patches.shape[0]}) must be divisible by "
                f"dp_size ({self.dp_size})"
            )
            blocks_per_rank = pixel_patches.shape[0] // self.dp_size
            dp_offset = (
                self.dp_group.rank_in_group_tensor.to(torch.int64) * blocks_per_rank
            )
            dp_indices = (
                torch.arange(
                    blocks_per_rank, device=pixel_patches.device, dtype=torch.int64
                )
                + dp_offset
            )
            pixel_patches = pixel_patches.index_select(0, dp_indices)
            bound_min = bound_min.index_select(0, dp_indices)
            bound_max = bound_max.index_select(0, dp_indices)

        num_blocks = pixel_patches.shape[0]
        hidden = self.config.hidden_size

        # Step 1: Patch embedding (Conv2d with stride == kernel, as a matmul).
        patch_embeds = pixel_patches.to(self.patch_embed_weight.dtype) @ (
            self.patch_embed_weight
        )

        # Step 2: Class token + position embedding + pre-LayerNorm.
        cls = self.class_embedding.view(1, 1, hidden).expand(num_blocks, 1, hidden)
        hidden_states = torch.cat([cls, patch_embeds], dim=1)
        hidden_states = hidden_states + self.position_embedding.unsqueeze(0)
        hidden_states = self.pre_layrnorm(hidden_states)

        # Step 3: Pad the sequence for the attention kernel.
        seq_pad = self.padded_seq_len() - self.num_positions
        if seq_pad > 0:
            hidden_states = F.pad(hidden_states, (0, 0, 0, seq_pad))

        # Step 4: Encoder layers up to vision_feature_layer.
        for layer in self.layers:
            hidden_states = layer(hidden_states, bound_min, bound_max)

        # Step 5: Drop the class token and the pad rows ("default" strategy).
        features = hidden_states[:, 1 : self.num_positions]

        # Step 6: Projector to the text width.
        features = self.multi_modal_projector(features)

        # >>> PARALLELISM: DP gather: combine blocks from all DP ranks <<<
        if self.dp_size > 1:
            features = self.dp_group.all_gather(features, dim=0)

        encoder_cache_buffer.index_put_(
            (write_block_ids,), features.to(encoder_cache_buffer.dtype)
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(
        num_layers: int, vision_prefix: str, projector_prefix: str
    ) -> dict[str, str | list[str]]:
        """Map each vision parameter name to its checkpoint key or keys."""
        e = f"{vision_prefix}.embeddings"
        mappings: dict[str, str | list[str]] = {
            "patch_embed_weight": f"{e}.patch_embedding.weight",
            "class_embedding": f"{e}.class_embedding",
            "position_embedding": f"{e}.position_embedding.weight",
            "pre_layrnorm.weight": f"{vision_prefix}.pre_layrnorm.weight",
            "pre_layrnorm.bias": f"{vision_prefix}.pre_layrnorm.bias",
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            hf = f"{vision_prefix}.encoder.layers.{i}"
            attn = f"{hf}.self_attn"
            mappings[f"{ours}.self_attn.qkv_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_bias"] = [
                f"{attn}.q_proj.bias",
                f"{attn}.k_proj.bias",
                f"{attn}.v_proj.bias",
            ]
            mappings[f"{ours}.self_attn.proj_weight"] = f"{attn}.out_proj.weight"
            mappings[f"{ours}.self_attn.proj_bias"] = f"{attn}.out_proj.bias"
            mappings[f"{ours}.self_attn.layer_norm1.weight"] = (
                f"{hf}.layer_norm1.weight"
            )
            mappings[f"{ours}.self_attn.layer_norm1.bias"] = f"{hf}.layer_norm1.bias"
            mappings[f"{ours}.mlp.layer_norm2.weight"] = f"{hf}.layer_norm2.weight"
            mappings[f"{ours}.mlp.layer_norm2.bias"] = f"{hf}.layer_norm2.bias"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{hf}.mlp.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{hf}.mlp.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{hf}.mlp.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{hf}.mlp.fc2.bias"

        p = projector_prefix
        mappings["multi_modal_projector.linear_1_weight"] = f"{p}.linear_1.weight"
        mappings["multi_modal_projector.linear_1_bias"] = f"{p}.linear_1.bias"
        mappings["multi_modal_projector.linear_2_weight"] = f"{p}.linear_2.weight"
        mappings["multi_modal_projector.linear_2_bias"] = f"{p}.linear_2.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
        vision_prefix: str,
        projector_prefix: str,
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision tower and projector weights from the checkpoint.

        Raise an error when a vision parameter has no checkpoint tensor.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(
            self.num_layers_used, vision_prefix, projector_prefix
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        loader = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        result = loader(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
            strict=True,
        )
        sd = result.state_dict
        for name, tensor in sd.items():
            if tensor.dtype != self.config.torch_dtype:
                sd[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(sd, strict=True, assign=True)
