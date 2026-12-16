# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Keye-VL-1.5 vision encoder (SigLIP + ``mlp_AR`` projector), BF16.

The block-packing layout, the vision data-parallel scatter and gather, the
attention sequence padding and the encoder cache write are adapted from
``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py`` of vLLM Neuron
0.32.0.1.3.0. The layers are those of the Keye-VL-1.5 checkpoint:

- The patch embedding is a Conv2d whose stride equals its kernel size. It runs
  as one matmul on the flattened ``[C * P * P]`` patch.
- The position embedding blends 4 bilinear corners of the learned 27 x 27
  table with FP32 weights, as the FP32 ``F.interpolate`` of the checkpoint's
  forward does.
- The attention has separate Q, K and V checkpoint tensors (with bias), which
  the loaders fuse for each rank. The 2D RoPE runs in FP32.
- The MLP is ``fc2(gelu_tanh(fc1(x)))`` through ``NF.mlp`` with
  ``skip_gate=True``. Each rank pads its intermediate shard with zeros to a
  multiple of 128 columns.
- ``post_layernorm`` runs after the last layer. The projector merges the 2 x 2
  windows, then runs ``LayerNorm(eps=1e-5)``, ``linear_1``, the erf GELU and
  ``linear_2``.

All activations are ``[num_blocks, block_size, hidden]``. Each attention block
holds whole images, and the attention bounds keep each image to itself.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Keye-VL-1.5 vision-specific.

PARALLELISM SHARDING:
  TP: attention heads, MLP intermediate and projector hidden are sharded over
      the vision TP group, which is separate from the text TP group.
  DP: the attention blocks of one call split over the vision DP group.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import KeyeVL1_5VisionConfig
from .weight_loaders import (
    mlp_intermediate_chunks,
    padded_intermediate_size,
    padded_mlp_loaders,
    patch_embed_weight_loader,
    split_qkv_bias_loader,
    split_qkv_weight_loader,
)

#: The packed-sequence attention kernel reads its bounds in tiles of 128 rows,
#: so the encoder pads each attention block to a multiple of 128 rows.
ATTN_SEQ_ALIGN = 128
#: LayerNorm epsilon of the projector ``pre_norm``.
PROJECTOR_LN_EPS = 1e-5

#: Checkpoint prefixes of the vision tower and the projector.
HF_VISION_PREFIX = "visual.vision_model"
HF_PROJECTOR_PREFIX = "mlp_AR"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in plain torch operations, which Dynamo traces."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class KeyeVisionPatchEmbed(nn.Module):
    """Patch embedding as one matmul on the flattened patch.

    Args:
        patch_dim: The values in one patch, ``C * P * P``.
        hidden_size: The vision hidden size.
        dtype: The weight dtype.
    """

    def __init__(
        self, patch_dim: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(patch_dim, hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        set_weight_loader(self.weight, patch_embed_weight_loader())

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Project ``[num_blocks, block_size, patch_dim]`` to the hidden size."""
        # <-- MODEL-SPECIFIC: Conv2d with stride == kernel equals this matmul.
        return pixel_values.to(self.weight.dtype) @ self.weight + self.bias


class KeyeVisionPosEmbed(nn.Module):
    """Bilinear position embedding, blended in FP32.

    The 4 corner indices and weights come from the CPU
    (``keye_position_indices_and_weights``).
    """

    def __init__(
        self, num_positions: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.pos_embed = nn.Embedding(num_positions, hidden_size, dtype=dtype)

    def forward(
        self, pos_emb_idx: torch.Tensor, pos_emb_weight: torch.Tensor
    ) -> torch.Tensor:
        """Blend the 4 corners.

        Args:
            pos_emb_idx: ``[4, num_blocks, block_size]`` int32.
            pos_emb_weight: ``[4, num_blocks, block_size]`` FP32. Padding rows
                have the weight 0.

        Returns:
            ``[num_blocks, block_size, hidden_size]`` in the table dtype.
        """
        # <-- MODEL-SPECIFIC: FP32 accumulation, rounded one time.
        embeds = self.pos_embed(pos_emb_idx.long()).float()  # [4, N, B, H]
        weighted = embeds * pos_emb_weight.float().unsqueeze(-1)
        return weighted.sum(dim=0).to(self.pos_embed.weight.dtype)


class KeyeVisionAttention(nn.Module):
    """SigLIP self-attention with 2D RoPE and per-image bounds.

    ``NF.qkv_proj`` with bias, FP32 2D RoPE, ``NF.flash_attention`` with the
    block-local bounds (no causal mask), ``NF.o_proj``, then a TP all-reduce
    and the output bias.

    Args:
        num_heads: The attention heads.
        head_dim: The dimension of one head.
        hidden_size: The vision hidden size.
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
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group and head sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"The {num_heads} vision heads do not divide by the vision TP "
                f"degree {self.world_size}. Set encoder_neuron_config tp_size to "
                "a divisor of the head count."
            )
        self.num_heads_per_rank = num_heads // self.world_size
        local = self.num_heads_per_rank * head_dim

        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * local, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * local, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(local, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        # >>> PARALLELISM: Fuse the Q, K and V head slices of the rank <<<
        set_weight_loader(
            self.qkv_weight, split_qkv_weight_loader(self.num_heads_per_rank, head_dim)
        )
        set_weight_loader(
            self.qkv_bias, split_qkv_bias_loader(self.num_heads_per_rank, head_dim)
        )
        set_weight_loader(
            self.proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=local,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    @staticmethod
    def apply_rope(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the 2D RoPE in FP32, then cast back to the dtype of ``q``.

        Args:
            q: ``[num_blocks, block_size, heads, head_dim]``.
            k: ``[num_blocks, block_size, heads, head_dim]``.
            cos: ``[num_blocks, block_size, head_dim]``.
            sin: ``[num_blocks, block_size, head_dim]``.
        """
        # <-- MODEL-SPECIFIC: the checkpoint's vision RoPE runs in FP32.
        cos_sq = cos.float().unsqueeze(2)
        sin_sq = sin.float().unsqueeze(2)
        qf, kf = q.float(), k.float()
        q_out = qf * cos_sq + _rotate_half(qf) * sin_sq
        k_out = kf * cos_sq + _rotate_half(kf) * sin_sq
        return q_out.to(q.dtype), k_out.to(k.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Attention over ``[num_blocks, block_size, hidden_size]``.

        ``bound_min`` and ``bound_max`` are ``[num_blocks, block_size, 1]``
        int32: the inclusive and exclusive key bounds of each query row.
        """
        num_blocks, block_size, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)
        hpr, hd = self.num_heads_per_rank, self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        local = hpr * hd
        q = qkv[:, :, :local].view(num_blocks, block_size, hpr, hd)
        k = qkv[:, :, local : 2 * local].view(num_blocks, block_size, hpr, hd)
        v = qkv[:, :, 2 * local :].view(num_blocks, block_size, hpr, hd)

        q, k = self.apply_rope(q, k, cos, sin)

        # [num_blocks, block_size, hpr, hd] -> [num_blocks * hpr, block_size, hd]
        q = q.permute(0, 2, 1, 3).reshape(num_blocks * hpr, block_size, hd)
        k = k.permute(0, 2, 1, 3).reshape(num_blocks * hpr, block_size, hd)
        v = v.permute(0, 2, 1, 3).reshape(num_blocks * hpr, block_size, hd)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(hpr, dim=0),
            bound_max=bound_max.repeat_interleave(hpr, dim=0),
        )

        # [num_blocks * hpr, block_size, hd] -> [num_blocks, hpr, hd, block_size]
        attn_output = attn_output.view(num_blocks, hpr, block_size, hd).permute(
            0, 1, 3, 2
        )
        output = NF.o_proj(attn_output, self.proj_weight)  # [num_blocks, S, H]

        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


class KeyeVisionMLP(nn.Module):
    """SigLIP MLP ``fc2(gelu_tanh(fc1(x)))`` through ``NF.mlp``.

    Parallelism: fc1 is sharded on the intermediate dimension and fc2 on its
    input. Each rank pads its shard with zeros to a multiple of 128 columns
    (538 to 640 at vision TP 8). A TP all-reduce runs after fc2, then the fc2
    bias is added.

    Kernel tiling: the prefill arm of the ``NF.mlp`` kernel takes 4096
    intermediate columns at most. A larger shard (4352 columns at vision TP 1)
    runs as one call for each column range, and the partial outputs are added.

    Args:
        hidden_size: The input and output dimension.
        intermediate_size: The unsharded intermediate dimension.
        dtype: The weight dtype.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The vision intermediate size {intermediate_size} does not divide "
                f"by the vision TP degree {self.world_size}. Set "
                "encoder_neuron_config tp_size to a divisor of it."
            )
        self.hidden_size = hidden_size
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        padded = padded_intermediate_size(self.intermediate_size_per_rank)

        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, padded, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(padded, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(padded, hidden_size, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        self.intermediate_chunks = mlp_intermediate_chunks(padded)

        loaders = padded_mlp_loaders(self.intermediate_size_per_rank, self.world_size)
        set_weight_loader(self.fc1_weight, loaders["fc1_weight"])
        set_weight_loader(self.fc1_bias, loaders["fc1_bias"])
        set_weight_loader(self.fc2_weight, loaders["fc2_weight"])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the MLP on ``[num_blocks, block_size, hidden_size]``."""
        leading = hidden_states.shape[:-1]
        x = hidden_states.reshape(-1, self.hidden_size)

        if len(self.intermediate_chunks) == 1:
            output = self._mlp_call(x, self.fc1_weight, self.fc1_bias, self.fc2_weight)
        else:
            output = None
            for start, end in self.intermediate_chunks:
                part = self._mlp_call(
                    x,
                    self.fc1_weight[:, start:end].contiguous(),
                    self.fc1_bias[start:end],
                    self.fc2_weight[start:end],
                )
                output = part if output is None else output + part

        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        output = output + self.fc2_bias
        return output.view(*leading, self.hidden_size)

    @staticmethod
    def _mlp_call(
        x: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_bias: torch.Tensor,
        fc2_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``fc2(gelu_tanh(fc1(x)))`` for one intermediate column range."""
        # <-- MODEL-SPECIFIC: tanh GELU on the up projection (no gate).
        return NF.mlp(
            x,
            gate_w=fc1_weight,
            up_w=fc1_weight,
            down_w=fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,
            up_b=fc1_bias.unsqueeze(0),
        )


class KeyeVisionBlock(nn.Module):
    """SigLIP encoder layer: LN1, attention, residual, LN2, MLP, residual."""

    def __init__(self, config: KeyeVL1_5VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        h, eps = config.hidden_size, config.layer_norm_eps
        self.norm1 = nn.LayerNorm(h, eps=eps, dtype=dtype)
        self.norm2 = nn.LayerNorm(h, eps=eps, dtype=dtype)
        self.attn = KeyeVisionAttention(config.num_heads, config.head_dim, h, dtype)
        self.mlp = KeyeVisionMLP(h, config.intermediate_size, dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cos, sin, bound_min, bound_max
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class KeyeProjector(nn.Module):
    """``post_layernorm`` of the encoder, then the ``mlp_AR`` projector.

    The projector groups the 4 window-order rows of each 2 x 2 window into one
    row of ``4 * hidden_size``, then runs ``pre_norm``, ``linear_1``, the erf
    GELU and ``linear_2``.

    Parallelism: ``linear_1`` is column parallel and ``linear_2`` row
    parallel over the vision TP group, with an all-reduce after ``linear_2``.

    Args:
        hidden_size: The vision hidden size.
        out_hidden_size: The text hidden size.
        spatial_merge_size: The patches merged on each spatial axis.
        layer_norm_eps: The epsilon of ``post_layernorm``.
        dtype: The weight dtype.
    """

    def __init__(
        self,
        hidden_size: int,
        out_hidden_size: int,
        spatial_merge_size: int,
        layer_norm_eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.merged_hidden_size = hidden_size * self.spatial_merge_unit

        # >>> PARALLELISM: Projector hidden sharded across the vision TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.merged_hidden_size % self.world_size != 0:
            raise ValueError(
                f"The projector width {self.merged_hidden_size} does not divide by "
                f"the vision TP degree {self.world_size}."
            )
        per_rank = self.merged_hidden_size // self.world_size

        self.post_layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        self.norm = nn.LayerNorm(
            self.merged_hidden_size, eps=PROJECTOR_LN_EPS, dtype=dtype
        )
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
        """``[num_blocks, block_size, H]`` -> ``[num_blocks, block_size / 4, D]``."""
        num_blocks, block_size, _ = hidden_states.shape
        if block_size % self.spatial_merge_unit != 0:
            raise ValueError(
                f"The attention block size {block_size} does not divide by the "
                f"merge unit {self.spatial_merge_unit}."
            )
        x = self.post_layernorm(hidden_states)
        # <-- MODEL-SPECIFIC: window-order rows merge as (p1 p2 d).
        x = self.norm(x.reshape(-1, self.merged_hidden_size))
        x = gelu(x @ self.fc1_weight + self.fc1_bias)
        x = x @ self.fc2_weight

        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(x)
        x = x + self.fc2_bias
        return x.view(num_blocks, block_size // self.spatial_merge_unit, -1)


class KeyeVisionModel(nn.Module):
    """Keye-VL-1.5 vision encoder that writes its output into the encoder cache.

    Args:
        config: The vision config.
        dtype: The weight dtype.
    """

    def __init__(
        self, config: KeyeVL1_5VisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config

        # >>> PARALLELISM: Vision DP group for the block scatter and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_embed = KeyeVisionPatchEmbed(
            config.patch_dim, config.hidden_size, dtype=dtype
        )
        self.pos_embed = KeyeVisionPosEmbed(
            config.num_position_embeddings, config.hidden_size, dtype=dtype
        )
        self.blocks = nn.ModuleList(
            [KeyeVisionBlock(config, dtype) for _ in range(config.depth)]
        )
        self.merger = KeyeProjector(
            hidden_size=config.hidden_size,
            out_hidden_size=config.out_hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            layer_norm_eps=config.layer_norm_eps,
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
        """Encode the packed images and write the tokens into the cache.

        All shapes are static for a bucket. Padding rows have zero pixels,
        zero position weights and empty bounds.

        Args:
            pixel_values: ``[num_blocks, block_size, patch_dim]``.
            pos_emb_idx: ``[4, num_blocks, block_size]`` int32.
            pos_emb_weight: ``[4, num_blocks, block_size]`` FP32.
            cos: ``[num_blocks, block_size, head_dim]`` FP32.
            sin: ``[num_blocks, block_size, head_dim]`` FP32.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                out_hidden_size]``, written in place.
            write_indices: ``[num_blocks * block_size / 4]`` int64, the flat
                cache slot of each merged row. Padding rows map to the scratch
                block.

        Returns:
            The updated ``encoder_cache_buffer``.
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

        # Pad each attention block to a multiple of ATTN_SEQ_ALIGN rows. The
        # pad rows have empty bounds and sit past every image, so no real row
        # attends to them. Their merged rows are dropped before the cache write.
        real_block_size = pixel_values.shape[1]
        merge_unit = self.merger.spatial_merge_unit
        seq_pad = -real_block_size % ATTN_SEQ_ALIGN
        real_merged = real_block_size // merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))
            pos_emb_idx = F.pad(pos_emb_idx, (0, seq_pad))
            pos_emb_weight = F.pad(pos_emb_weight, (0, seq_pad))

        hidden_states = self.patch_embed(pixel_values) + self.pos_embed(
            pos_emb_idx, pos_emb_weight
        )
        for block in self.blocks:
            hidden_states = block(hidden_states, cos, sin, bound_min, bound_max)

        merged = self.merger(hidden_states)  # [num_blocks, merged_bs, D]
        if seq_pad > 0:
            merged = merged[:, :real_merged]

        # >>> PARALLELISM: DP gather of the blocks of all DP ranks <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        # Write each merged row to its cache slot. Index the 3D buffer with
        # (block, offset): an in-place write through a reshaped view does not
        # reach the aliased buffer on the XLA backend.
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
    def build_weight_mappings(depth: int) -> dict[str, str | list[str]]:
        """Return the parameter name to checkpoint key mappings.

        A fused parameter maps to its Q, K and V checkpoint keys, in order.

        Example:
            >>> KeyeVisionModel.build_weight_mappings(27)["merger.fc2_weight"]
            'mlp_AR.linear_2.weight'
        """
        vp = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "pos_embed.pos_embed.weight": f"{vp}.embeddings.position_embedding.weight",
            "patch_embed.weight": f"{vp}.embeddings.patch_embedding.weight",
            "patch_embed.bias": f"{vp}.embeddings.patch_embedding.bias",
        }
        for i in range(depth):
            ours = f"blocks.{i}"
            ckpt = f"{vp}.encoder.layers.{i}"
            mappings[f"{ours}.attn.qkv_weight"] = [
                f"{ckpt}.self_attn.{p}_proj.weight" for p in "qkv"
            ]
            mappings[f"{ours}.attn.qkv_bias"] = [
                f"{ckpt}.self_attn.{p}_proj.bias" for p in "qkv"
            ]
            mappings[f"{ours}.attn.proj_weight"] = f"{ckpt}.self_attn.out_proj.weight"
            mappings[f"{ours}.attn.proj_bias"] = f"{ckpt}.self_attn.out_proj.bias"
            for leaf in ("fc1", "fc2"):
                mappings[f"{ours}.mlp.{leaf}_weight"] = f"{ckpt}.mlp.{leaf}.weight"
                mappings[f"{ours}.mlp.{leaf}_bias"] = f"{ckpt}.mlp.{leaf}.bias"
            for norm in ("1", "2"):
                for leaf in ("weight", "bias"):
                    mappings[f"{ours}.norm{norm}.{leaf}"] = (
                        f"{ckpt}.layer_norm{norm}.{leaf}"
                    )
        for leaf in ("weight", "bias"):
            mappings[f"merger.post_layernorm.{leaf}"] = f"{vp}.post_layernorm.{leaf}"
            pp = HF_PROJECTOR_PREFIX
            mappings[f"merger.norm.{leaf}"] = f"{pp}.pre_norm.{leaf}"
            mappings[f"merger.fc1_{leaf}"] = f"{pp}.linear_1.{leaf}"
            mappings[f"merger.fc2_{leaf}"] = f"{pp}.linear_2.{leaf}"
        return mappings

    def load_weights(self, checkpoint_path: str, device: str = "cpu") -> None:
        """Load the vision weights of this rank from the safetensors checkpoint.

        The shards follow the vision TP group, not the text TP group.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        state_dict = checkpoint.load_sharded(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=self.build_weight_mappings(self.config.depth),
            device=device,
        ).state_dict
        self.load_state_dict(state_dict, strict=False, assign=True)
