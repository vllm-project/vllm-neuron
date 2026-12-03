# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mage-VL vision tower (BF16).

Architecture::

    pixel_values -> patch embedding (matmul, no bias) -> LayerNorm (pre)
    -> layer 0 ... layer N-1 -> merger (LayerNorm, 2 x 2 merge, MLP)
    -> encoder cache write

All tensors have the shape ``[num_blocks, block_size, ...]`` (block packing):
each attention block holds whole images, and the attention bounds keep each
image to its own patches. After the merger, the encoder writes the merged
tokens into the on-device encoder cache with ``index_put_``.

The attention, MLP and merger modules and the cache write are adapted from
``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py`` of vLLM Neuron
0.32.0.1.3.0. The differences:

* No learned position embedding. A 3D (t, h, w) RoPE gives the position.
* The patch embedding is a Conv2d without bias, with the kernel size equal to
  the stride. The encoder applies it as a matmul on the flattened patches.
* A LayerNorm follows the patch embedding.
* The RoPE is interleaved. The weight loaders permute the Q and K channels of
  each head, so the split rotate_half here gives the same scores (see
  ``vision_rope.py``). The RoPE math is in FP32, as in the checkpoint's code.
* The LayerNorms use the ``layer_norm_eps`` of the checkpoint.
* No deepstack outputs.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Mage-VL vision-specific.

PARALLELISM SHARDING:
  TP:  Attention heads, the MLP intermediate and the merger MLP are sharded
       over the vision TP group.
  DP:  Blocks are scattered over the vision DP ranks and gathered after the
       merger.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import MageVLVisionConfig
from .weight_loaders import (
    mage_patch_embed_weight_loader,
    mage_vis_qkv_bias_loader,
    mage_vis_qkv_weight_loader,
)

# The packed attention kernel reads the bounds in tiles of this size, so the
# attention sequence length must be a multiple of it. The encoder pads its
# sequence to this alignment (see MageVLVisionModel.forward).
ATTN_SEQ_ALIGN = 128


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in a form that torch.compile traces on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split rotate_half: ``(x1, x2) -> (-x2, x1)`` over the two halves."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class MageVLVisionMLP(nn.Module):
    """Vision MLP ``fc2(gelu(fc1(x)))`` with the intermediate dim sharded.

    >>> PARALLELISM: fc1 is sharded on its output dim and fc2 on its input
    dim. An all-reduce follows fc2, then the replicated fc2 bias is added. <<<
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The vision intermediate_size {intermediate_size} does not divide "
                f"by the vision TP degree {self.world_size}."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size

        per_rank = self.intermediate_size_per_rank
        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, per_rank, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(per_rank, hidden_size, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=per_rank, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = gelu(hidden_states @ self.fc1_weight + self.fc1_bias)
        output = output @ self.fc2_weight
        # >>> PARALLELISM: All-reduce over the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


class MageVLVisionAttention(nn.Module):
    """Bidirectional vision attention with the 3D RoPE and block bounds.

    The fused QKV projection and the output projection have a bias. The QKV
    loaders apply the RoPE channel permutation to the Q and K rows of each
    head, so the split rotate_half applies the interleaved RoPE of the
    checkpoint.

    >>> PARALLELISM: The heads are sharded over the vision TP group. The output
    projection is sharded on its input dim and all-reduced. <<<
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

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"The {num_heads} vision heads do not divide by the vision TP "
                f"degree {self.world_size}."
            )
        self.num_heads_per_rank = num_heads // self.world_size

        hd = self.num_heads_per_rank * head_dim
        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * hd, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.qkv_weight,
            mage_vis_qkv_weight_loader(self.num_heads_per_rank, head_dim, hidden_size),
        )
        set_weight_loader(
            self.qkv_bias,
            mage_vis_qkv_bias_loader(self.num_heads_per_rank, head_dim, hidden_size),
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
        """Attention over each block with the per-row bounds.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden_size]``.
            cos: ``[num_blocks, block_size, head_dim]`` FP32, permuted channels.
            sin: ``[num_blocks, block_size, head_dim]`` FP32, permuted channels.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        num_blocks, block_size, _ = hidden_states.shape
        heads = self.num_heads_per_rank
        hidden_states = hidden_states.to(self.dtype)

        # >>> PARALLELISM: Each rank computes only its Q, K and V heads <<<
        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        hd = heads * self.head_dim
        q = qkv[:, :, :hd].view(num_blocks, block_size, heads, self.head_dim)
        k = qkv[:, :, hd : 2 * hd].view(num_blocks, block_size, heads, self.head_dim)
        v = qkv[:, :, 2 * hd :].view(num_blocks, block_size, heads, self.head_dim)

        # <-- MODEL-SPECIFIC: RoPE in FP32, then back to the weight dtype.
        cos = cos.to(torch.float32).unsqueeze(2)
        sin = sin.to(torch.float32).unsqueeze(2)
        q32 = q.to(torch.float32)
        k32 = k.to(torch.float32)
        q = (q32 * cos + _rotate_half(q32) * sin).to(self.dtype)
        k = (k32 * cos + _rotate_half(k32) * sin).to(self.dtype)

        def heads_first(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 1, 3).reshape(
                num_blocks * heads, block_size, self.head_dim
            )

        attn_output = NF.flash_attention(
            heads_first(q),
            heads_first(k),
            heads_first(v),
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(heads, dim=0),
            bound_max=bound_max.repeat_interleave(heads, dim=0),
        )

        # >>> PARALLELISM: Output projection + all-reduce over vision TP <<<
        attn_output = attn_output.view(
            num_blocks, heads, block_size, self.head_dim
        ).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


class MageVLVisionLayer(nn.Module):
    """Pre-norm vision layer: LayerNorm -> attention -> LayerNorm -> MLP."""

    def __init__(
        self, config: MageVLVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        eps = config.layer_norm_eps
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.self_attn = MageVLVisionAttention(
            config.num_attention_heads, config.head_dim, config.hidden_size, dtype
        )
        self.mlp = MageVLVisionMLP(config.hidden_size, config.intermediate_size, dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), cos, sin, bound_min, bound_max
        )
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class MageVLVisionPatchMerger(nn.Module):
    """LayerNorm, then merge each 2 x 2 window, then ``fc2(gelu(fc1(x)))``.

    The image processor writes the patches of each merge window next to each
    other, so the merge is a reshape.

    >>> PARALLELISM: fc1 is sharded on its output dim and fc2 on its input
    dim, with an all-reduce after fc2. <<<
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

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.merged_hidden_size % self.world_size != 0:
            raise ValueError(
                f"The merger hidden size {self.merged_hidden_size} does not divide "
                f"by the vision TP degree {self.world_size}."
            )
        per_rank = self.merged_hidden_size // self.world_size
        self.merged_hidden_per_rank = per_rank

        self.norm = nn.LayerNorm(hidden_size, eps=eps, dtype=dtype)
        self.fc1_weight = nn.Parameter(
            torch.empty(self.merged_hidden_size, per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(per_rank, out_hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(out_hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=per_rank, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Merge ``[num_blocks, block_size, H]`` to ``[num_blocks, block_size / 4, D]``."""
        num_blocks, block_size, _ = hidden_states.shape
        if block_size % self.spatial_merge_unit != 0:
            raise ValueError(
                f"The vision block size {block_size} does not divide by the merge "
                f"unit {self.spatial_merge_unit}."
            )
        x = self.norm(hidden_states).reshape(-1, self.merged_hidden_size)
        x = gelu(x @ self.fc1_weight + self.fc1_bias)
        x = x @ self.fc2_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(x)
        x = x + self.fc2_bias
        return x.view(num_blocks, block_size // self.spatial_merge_unit, -1)


class MageVLVisionModel(nn.Module):
    """The Mage-VL vision tower (ViT and merger) with the encoder cache write.

    Args:
        config: The vision config.
        dtype: The weight dtype.
    """

    def __init__(
        self, config: MageVLVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config

        # >>> PARALLELISM: Vision DP group for the block scatter and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1
        self.tp_group = get_neuron_encoder_tp_group()

        # <-- MODEL-SPECIFIC: the Conv2d patch embedding as a replicated matmul.
        self.patch_embed_weight = nn.Parameter(
            torch.empty(config.patch_dim, config.hidden_size, dtype=dtype)
        )
        set_weight_loader(self.patch_embed_weight, mage_patch_embed_weight_loader())

        self.layernorm_pre = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                MageVLVisionLayer(config, dtype=dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.merger = MageVLVisionPatchMerger(
            hidden_size=config.hidden_size,
            out_hidden_size=config.out_hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            eps=config.layer_norm_eps,
            dtype=dtype,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vision tower and write the merged tokens into the cache.

        The bucket fixes every input shape.

        Args:
            pixel_values: ``[num_blocks, block_size, patch_dim]``.
            cos: ``[num_blocks, block_size, head_dim]`` FP32.
            sin: ``[num_blocks, block_size, head_dim]`` FP32.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                D]`` on-device encoder cache (input-output alias).
            write_indices: ``[num_blocks * block_size / 4]`` int64 flat cache
                slot of each merged output row, block-major. Padding rows go
                to the scratch block.

        Returns:
            The updated ``encoder_cache_buffer`` (the same tensor).
        """
        # >>> PARALLELISM: DP scatter: each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            if pixel_values.shape[0] % self.dp_size != 0:
                raise ValueError(
                    f"The {pixel_values.shape[0]} vision blocks do not divide by "
                    f"the vision DP degree {self.dp_size}."
                )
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
            cos = cos.index_select(0, dp_indices)
            sin = sin.index_select(0, dp_indices)
            bound_min = bound_min.index_select(0, dp_indices)
            bound_max = bound_max.index_select(0, dp_indices)

        # Pad the attention sequence to a multiple of ATTN_SEQ_ALIGN. Pad rows
        # have bound_min == bound_max == 0, so they attend to nothing, and they
        # sit after the bound_max of every real image, so no real row attends
        # to them. The merged pad rows are dropped after the merger.
        real_block_size = pixel_values.shape[1]
        padded_block_size = -(-real_block_size // ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN
        seq_pad = padded_block_size - real_block_size
        real_merged = real_block_size // self.merger.spatial_merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))

        # <-- MODEL-SPECIFIC: patch embedding, then the pre-norm.
        hidden_states = pixel_values.to(self.patch_embed_weight.dtype)
        hidden_states = self.layernorm_pre(hidden_states @ self.patch_embed_weight)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, bound_min, bound_max)

        merged = self.merger(hidden_states)
        if seq_pad > 0:
            merged = merged[:, :real_merged]

        # >>> PARALLELISM: DP gather: combine the blocks of all DP ranks <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        # Split each flat slot into (block, offset) and index the 3D buffer: an
        # in-place write through a reshaped view does not reach the aliased
        # buffer on the device backend.
        cache_block_size = encoder_cache_buffer.shape[1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            merged.reshape(-1, encoder_cache_buffer.shape[-1]),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str]:
        """Return the map from the parameter name to the checkpoint key.

        Example:
            >>> m = MageVLVisionModel.build_weight_mappings(24)
            >>> m["merger.fc1_weight"]
            'model.visual.merger.mlp.0.weight'
        """
        mappings: dict[str, str] = {
            "patch_embed_weight": "model.visual.embeddings.patch_embedding.weight",
            "layernorm_pre.weight": "model.visual.layernorm_pre.weight",
            "layernorm_pre.bias": "model.visual.layernorm_pre.bias",
        }
        for i in range(num_layers):
            p = f"layers.{i}"
            c = f"model.visual.encoder.layers.{i}"
            mappings[f"{p}.self_attn.qkv_weight"] = f"{c}.self_attn.qkv.weight"
            mappings[f"{p}.self_attn.qkv_bias"] = f"{c}.self_attn.qkv.bias"
            mappings[f"{p}.self_attn.proj_weight"] = f"{c}.self_attn.proj.weight"
            mappings[f"{p}.self_attn.proj_bias"] = f"{c}.self_attn.proj.bias"
            mappings[f"{p}.mlp.fc1_weight"] = f"{c}.mlp.fc1.weight"
            mappings[f"{p}.mlp.fc1_bias"] = f"{c}.mlp.fc1.bias"
            mappings[f"{p}.mlp.fc2_weight"] = f"{c}.mlp.fc2.weight"
            mappings[f"{p}.mlp.fc2_bias"] = f"{c}.mlp.fc2.bias"
            for norm in ("layer_norm1", "layer_norm2"):
                mappings[f"{p}.{norm}.weight"] = f"{c}.{norm}.weight"
                mappings[f"{p}.{norm}.bias"] = f"{c}.{norm}.bias"
        mappings["merger.norm.weight"] = "model.visual.merger.ln_q.weight"
        mappings["merger.norm.bias"] = "model.visual.merger.ln_q.bias"
        mappings["merger.fc1_weight"] = "model.visual.merger.mlp.0.weight"
        mappings["merger.fc1_bias"] = "model.visual.merger.mlp.0.bias"
        mappings["merger.fc2_weight"] = "model.visual.merger.mlp.2.weight"
        mappings["merger.fc2_bias"] = "model.visual.merger.mlp.2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: str = "cpu", cache_dir: str | None = None
    ) -> None:
        """Load this vision TP rank's weights from the safetensors checkpoint.

        Raises:
            RuntimeError: If the checkpoint has no tensor for a vision parameter
                (``load_sharded`` is strict).
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        result = SafetensorsCheckpoint(checkpoint_path, cache_dir).load_sharded(
            rank=self.tp_group.rank_in_group,
            world_size=self.tp_group.world_size,
            model=self,
            mappings=self.build_weight_mappings(self.config.num_hidden_layers),
            device=device,
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
