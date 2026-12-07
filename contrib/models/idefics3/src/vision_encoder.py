# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Idefics3 vision encoder (SigLIP tower and pixel-shuffle connector).

The encoder runs this sequence for each image tile:
patch embedding -> position embedding -> 27 encoder layers -> post LayerNorm
-> pixel shuffle -> modality projection -> encoder cache write.

All tensors use the block layout ``[num_blocks, block_size, hidden]``. One block
holds one 364x364 tile (676 patches). Attention uses bounds masking, so each
block attends only to itself.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Idefics3-specific.

PARALLELISM SHARDING:
  TP: The encoder TP group shards the attention heads and the MLP intermediate
      dimension. The connector projection is replicated.
  DP: The encoder DP group scatters the blocks before the tower and gathers
      them before the cache write.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import Idefics3VisionConfig
from .weight_loaders import (
    patch_embed_weight_loader,
    transpose_weight_loader,
    vis_qkv_bias_loader,
    vis_qkv_weight_loader,
)

# The sequence-packed attention kernel loads the bounds in tiles of this size.
# Thus, the attention sequence length must be a multiple of this value.
_ATTN_SEQ_ALIGN = 128
# Pad the patch dimension (3*14*14 = 588) to a multiple of 128 for the GEMM.
_PATCH_DIM_ALIGN = 128


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def padded_patch_dim(config: Idefics3VisionConfig) -> int:
    """Return the patch dimension after the pad to ``_PATCH_DIM_ALIGN``."""
    return _round_up(config.patch_dim, _PATCH_DIM_ALIGN)


def unfold_patches(
    pixel_values: torch.Tensor, patch_size: int, padded_dim: int
) -> torch.Tensor:
    """Cut each tile into flat patches for the GEMM patch embedding.

    The patch order is row-major, which is the order of
    ``Conv2d(...).flatten(2)``. The value order in one patch is
    ``(c, kh, kw)``, which is the order of ``conv_weight.reshape(D, -1)``.

    Args:
        pixel_values: ``[num_tiles, C, H, W]``. H and W must be multiples of
            ``patch_size``.
        patch_size: Edge length of one square patch.
        padded_dim: Width of the result. The values after ``C*P*P`` are zero.

    Returns:
        ``[num_tiles, (H/P)*(W/P), padded_dim]``.
    """
    n, c, h, w = pixel_values.shape
    if h % patch_size or w % patch_size:
        raise ValueError(
            f"Tile size {h}x{w} is not a multiple of the patch size {patch_size}. "
            "Use the Idefics3 image processor to resize the image."
        )
    gh, gw = h // patch_size, w // patch_size
    x = pixel_values.reshape(n, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(n, gh * gw, c * patch_size * patch_size)
    if padded_dim > x.shape[-1]:
        x = F.pad(x, (0, padded_dim - x.shape[-1]))
    return x


def ordered_tp_reduce(group, partial: torch.Tensor) -> torch.Tensor:
    """Add the TP partial sums in rank order, with FP32 accumulation.

    An all-reduce can add the partial sums in a different order in each TP
    group, because the order follows the chip topology of the group. Then two
    encoder TP groups give different BF16 results for the same tile. This
    function gathers the partial sums, which is an exact copy, and adds them
    in rank order. Thus each rank of each group gives the same bits, and the
    result rounds to the partial dtype only one time.

    Args:
        group: The encoder TP group coordinator.
        partial: ``[..., hidden]``. The partial sum of this rank.

    Returns:
        The sum of the partial sums of the group, with the shape and the dtype
        of ``partial``.

    Example:
        >>> out = ordered_tp_reduce(get_neuron_encoder_tp_group(), partial)
    """
    world_size = group.world_size
    if world_size == 1:
        return partial
    flat = partial.reshape(-1, partial.shape[-1])
    gathered = group.all_gather(flat, dim=0).view(world_size, *flat.shape)
    total = gathered[0].float()
    for r in range(1, world_size):
        total = total + gathered[r].float()
    return total.to(partial.dtype).view(partial.shape)


def pixel_shuffle(x: torch.Tensor, scale_factor: int) -> torch.Tensor:
    """Merge each ``scale x scale`` patch group into one token.

    This function is a copy of ``Idefics3Connector.pixel_shuffle`` in
    HuggingFace. Keep the exact reshape order.

    Args:
        x: ``[batch, seq, dim]``. ``seq`` must be a square number.
        scale_factor: Edge length of the merged patch group.

    Returns:
        ``[batch, seq / scale**2, dim * scale**2]``.
    """
    bsz, seq, embed_dim = x.shape
    height = width = int(seq**0.5)
    x = x.reshape(bsz, height, width, embed_dim)
    x = x.reshape(bsz, height, width // scale_factor, embed_dim * scale_factor)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(
        bsz,
        width // scale_factor,
        height // scale_factor,
        embed_dim * scale_factor * scale_factor,
    )
    x = x.permute(0, 2, 1, 3)
    return x.reshape(
        bsz, seq // (scale_factor * scale_factor), embed_dim * scale_factor**2
    )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class Idefics3VisionEmbeddings(nn.Module):
    """Patch embedding as a GEMM, plus the learned position embedding.

    Each tile is full (676 of 676 patches), so the position ids are
    ``0 .. 675`` in row-major order.
    """

    def __init__(self, config: Idefics3VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_patches = config.num_patches
        self.padded_patch_dim = padded_patch_dim(config)

        self.patch_weight = nn.Parameter(
            torch.empty(self.padded_patch_dim, self.hidden_size, dtype=dtype)
        )
        self.patch_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        self.position_embedding = nn.Embedding(
            self.num_patches, self.hidden_size, dtype=dtype
        )
        set_weight_loader(
            self.patch_weight, patch_embed_weight_loader(self.padded_patch_dim)
        )

    def forward(self, pixel_patches: torch.Tensor) -> torch.Tensor:
        """Embed the patches.

        Args:
            pixel_patches: ``[num_blocks, block_size, padded_patch_dim]``. The
                first ``num_patches`` rows of each block are real patches.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        block_size = pixel_patches.shape[1]
        hidden = NF.qkv_proj(
            hidden=pixel_patches.to(self.patch_weight.dtype),
            qkv_weights=self.patch_weight,
            bias=self.patch_bias.unsqueeze(0),
        )
        # <-- MODEL-SPECIFIC: full tiles give the identity position ids.
        pos = self.position_embedding.weight
        if block_size > self.num_patches:
            pos = F.pad(pos, (0, 0, 0, block_size - self.num_patches))
        return hidden + pos.unsqueeze(0)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class Idefics3VisionAttention(nn.Module):
    """Bidirectional self-attention with the fused layer_norm1.

    NF.qkv_proj applies layer_norm1, the QKV GEMM and the QKV bias in one call.
    NF.flash_attention uses bounds masking. NF.o_proj and an ordered encoder
    TP reduce (``ordered_tp_reduce``) give the output. The code adds the
    out_proj bias after the reduce.
    """

    def __init__(self, config: Idefics3VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: encoder TP group (decoupled from text TP) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision head count {self.num_heads} is not divisible by the "
                f"encoder TP size {self.world_size}. Set an encoder tp_size that "
                "divides the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size

        self.norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )

        # >>> PARALLELISM: QKV weight shapes (per-rank sharded heads) <<<
        hd = self.num_heads_per_rank * self.head_dim
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * hd, dtype=dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        # >>> PARALLELISM: O-proj input sharded across TP ranks <<<
        self.proj_weight = nn.Parameter(torch.empty(hd, self.hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))

        set_weight_loader(
            self.qkv_weight,
            vis_qkv_weight_loader(self.num_heads_per_rank, self.head_dim),
        )
        set_weight_loader(
            self.qkv_bias, vis_qkv_bias_loader(self.num_heads_per_rank, self.head_dim)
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
        """Attention forward with per-block bounds masking.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden_size]``. This is
                the residual stream before layer_norm1.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        num_blocks, block_size, _ = hidden_states.shape
        n, d = self.num_heads_per_rank, self.head_dim
        hidden_states = hidden_states.to(self.dtype)

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            norm_weights=self.norm.weight.unsqueeze(0),
            eps=self.norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias.unsqueeze(0),
            norm_b=self.norm.bias.unsqueeze(0),
        )

        hd = n * d
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        # [num_blocks, S, N*D] -> [num_blocks * N, S, D]
        q = q.view(num_blocks, block_size, n, d).permute(0, 2, 1, 3)
        k = k.view(num_blocks, block_size, n, d).permute(0, 2, 1, 3)
        v = v.view(num_blocks, block_size, n, d).permute(0, 2, 1, 3)
        q = q.reshape(num_blocks * n, block_size, d)
        k = k.reshape(num_blocks * n, block_size, d)
        v = v.reshape(num_blocks * n, block_size, d)

        attn_bound_min = bound_min.repeat_interleave(n, dim=0)
        attn_bound_max = bound_max.repeat_interleave(n, dim=0)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=attn_bound_min,
            bound_max=attn_bound_max,
        )

        # >>> PARALLELISM: O-proj + ordered reduce across encoder TP ranks <<<
        # [num_blocks * N, D, S] -> [num_blocks, N, D, S]
        attn_output = attn_output.view(num_blocks, n, d, block_size)
        output = NF.o_proj(attn_output, self.proj_weight)  # [num_blocks, S, H]
        output = ordered_tp_reduce(self.tp_group, output)
        return output + self.proj_bias


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class Idefics3VisionMLP(nn.Module):
    """Non-gated MLP with the fused layer_norm2: fc1 -> GELU(tanh) -> fc2.

    NF.mlp applies layer_norm2, fc1 with its bias, the GELU and fc2. The code
    adds the fc2 bias after the ordered encoder TP reduce.

    The intermediate size (4304) is not divisible by 128 for each rank at
    encoder TP4. Thus, each rank holds a slice padded with zeros to a multiple
    of 128 (1152 at TP4). A zero fc1
    column with a zero bias gives GELU(0) = 0, so the pad does not change the
    result.
    """

    def __init__(self, config: Idefics3VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # >>> PARALLELISM: encoder TP group (decoupled from text TP) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        per_rank = -(-config.intermediate_size // self.world_size)
        self.intermediate_size_per_rank = _round_up(per_rank, 128)

        self.norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        i_r = self.intermediate_size_per_rank
        self.fc1_weight = nn.Parameter(torch.empty(self.hidden_size, i_r, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(i_r, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(i_r, self.hidden_size, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))

        # >>> PARALLELISM: TP sharding of MLP weights (zero pad on the last rank) <<<
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=i_r,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_shard=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=i_r, num_shards=self.world_size, pad_shard=True
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=i_r,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_shard=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """MLP forward.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden_size]``. This is
                the residual stream before layer_norm2.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        shape = hidden_states.shape
        output = NF.mlp(
            hidden_states.reshape(-1, self.hidden_size),
            gate_w=self.fc1_weight,
            up_w=self.fc1_weight,
            down_w=self.fc2_weight,
            eps=self.norm.eps,
            ln_w=self.norm.weight.unsqueeze(0),
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,  # <-- MODEL-SPECIFIC: gelu_pytorch_tanh
            up_b=self.fc1_bias.unsqueeze(0),
            norm_b=self.norm.bias.unsqueeze(0),
            norm_type=NormType.LAYER_NORM,
        )
        # >>> PARALLELISM: row-parallel fc2 -> ordered reduce of the partial sums <<<
        output = ordered_tp_reduce(self.tp_group, output)
        return (output + self.fc2_bias).view(shape)


# ---------------------------------------------------------------------------
# Encoder layer
# ---------------------------------------------------------------------------


class Idefics3EncoderLayer(nn.Module):
    """Pre-norm SigLIP layer. The attention and the MLP each fuse their norm."""

    def __init__(self, config: Idefics3VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.self_attn = Idefics3VisionAttention(config, dtype)
        self.mlp = Idefics3VisionMLP(config, dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            hidden_states, bound_min, bound_max
        )
        return hidden_states + self.mlp(hidden_states)


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------


class Idefics3Connector(nn.Module):
    """Pixel shuffle, then the modality projection (no bias)."""

    def __init__(self, config: Idefics3VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.scale_factor = config.scale_factor
        self.in_features = config.hidden_size * config.scale_factor**2
        self.proj_weight = nn.Parameter(
            torch.empty(self.in_features, config.out_hidden_size, dtype=dtype)
        )
        set_weight_loader(self.proj_weight, transpose_weight_loader())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Merge and project the tile tokens.

        Args:
            hidden_states: ``[num_blocks, num_patches, hidden_size]``.

        Returns:
            ``[num_blocks, num_patches / scale**2, out_hidden_size]``.
        """
        merged = pixel_shuffle(hidden_states, self.scale_factor)
        return NF.qkv_proj(hidden=merged, qkv_weights=self.proj_weight)


# ---------------------------------------------------------------------------
# Vision model (top level)
# ---------------------------------------------------------------------------


class Idefics3VisionModel(nn.Module):
    """Complete Idefics3 vision path: the SigLIP tower and the connector.

    Args:
        config: Vision config.
        dtype: Weight dtype. Default: torch.bfloat16.
    """

    def __init__(
        self, config: Idefics3VisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config
        self.num_patches = config.num_patches

        # >>> PARALLELISM: encoder DP group for block scatter/gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.embeddings = Idefics3VisionEmbeddings(config, dtype)
        self.layers = nn.ModuleList(
            [
                Idefics3EncoderLayer(config, dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.connector = Idefics3Connector(config, dtype)

    def forward(
        self,
        pixel_patches: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vision path and write the result into the encoder cache.

        All input shapes are static for one bucket. Unused blocks hold zeros,
        and their write indices point to the scratch block.

        Args:
            pixel_patches: ``[num_blocks, num_patches, padded_patch_dim]``.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                out_hidden_size]``. The on-device encoder cache (input-output
                alias).
            write_indices: ``[num_blocks * merged_tokens_per_tile]`` int64. The
                flat cache row for each merged output row.

        Returns:
            The updated encoder_cache_buffer (same tensor).
        """
        # >>> PARALLELISM: DP scatter, each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            if pixel_patches.shape[0] % self.dp_size != 0:
                raise ValueError(
                    f"Block count {pixel_patches.shape[0]} is not divisible by the "
                    f"encoder DP size {self.dp_size}. Pad the blocks to a multiple "
                    "of the DP size."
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

        # Pad the attention sequence to a multiple of _ATTN_SEQ_ALIGN. A pad row
        # has bound_min == bound_max == 0, so it attends to nothing. A real row
        # has bound_max == num_patches, so it does not attend a pad row.
        num_blocks, real_block_size, _ = pixel_patches.shape
        block_size = _round_up(real_block_size, _ATTN_SEQ_ALIGN)
        if block_size > real_block_size:
            pixel_patches = F.pad(
                pixel_patches, (0, 0, 0, block_size - real_block_size)
            )

        rows = torch.arange(block_size, device=pixel_patches.device, dtype=torch.int32)
        bound_max = torch.where(
            rows < real_block_size,
            torch.full_like(rows, real_block_size),
            torch.zeros_like(rows),
        )
        bound_max = bound_max.view(1, block_size, 1).expand(num_blocks, -1, -1)
        bound_max = bound_max.contiguous()
        bound_min = torch.zeros_like(bound_max)

        hidden_states = self.embeddings(pixel_patches)
        for layer in self.layers:
            hidden_states = layer(hidden_states, bound_min, bound_max)

        hidden_states = hidden_states[:, :real_block_size]
        hidden_states = self.post_layernorm(hidden_states)
        merged = self.connector(hidden_states)  # [num_blocks, 169, out_hidden]

        # >>> PARALLELISM: DP gather, combine the blocks from all DP ranks <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        # Split each flat cache row into (block, offset). Index the 3D buffer
        # directly, because an in-place write through a reshaped view does not
        # reach the aliased buffer.
        cache_block_size = encoder_cache_buffer.shape[1]
        fat_dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            merged.reshape(-1, fat_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map each parameter name to its checkpoint key or keys."""
        vis = "model.vision_model"
        mappings: dict[str, str | list[str]] = {
            "embeddings.patch_weight": f"{vis}.embeddings.patch_embedding.weight",
            "embeddings.patch_bias": f"{vis}.embeddings.patch_embedding.bias",
            "embeddings.position_embedding.weight": (
                f"{vis}.embeddings.position_embedding.weight"
            ),
            "post_layernorm.weight": f"{vis}.post_layernorm.weight",
            "post_layernorm.bias": f"{vis}.post_layernorm.bias",
            "connector.proj_weight": "model.connector.modality_projection.proj.weight",
        }
        for i in range(num_layers):
            p = f"layers.{i}"
            c = f"{vis}.encoder.layers.{i}"
            mappings[f"{p}.self_attn.qkv_weight"] = [
                f"{c}.self_attn.q_proj.weight",
                f"{c}.self_attn.k_proj.weight",
                f"{c}.self_attn.v_proj.weight",
            ]
            mappings[f"{p}.self_attn.qkv_bias"] = [
                f"{c}.self_attn.q_proj.bias",
                f"{c}.self_attn.k_proj.bias",
                f"{c}.self_attn.v_proj.bias",
            ]
            mappings[f"{p}.self_attn.proj_weight"] = f"{c}.self_attn.out_proj.weight"
            mappings[f"{p}.self_attn.proj_bias"] = f"{c}.self_attn.out_proj.bias"
            mappings[f"{p}.self_attn.norm.weight"] = f"{c}.layer_norm1.weight"
            mappings[f"{p}.self_attn.norm.bias"] = f"{c}.layer_norm1.bias"
            mappings[f"{p}.mlp.fc1_weight"] = f"{c}.mlp.fc1.weight"
            mappings[f"{p}.mlp.fc1_bias"] = f"{c}.mlp.fc1.bias"
            mappings[f"{p}.mlp.fc2_weight"] = f"{c}.mlp.fc2.weight"
            mappings[f"{p}.mlp.fc2_bias"] = f"{c}.mlp.fc2.bias"
            mappings[f"{p}.mlp.norm.weight"] = f"{c}.layer_norm2.weight"
            mappings[f"{p}.mlp.norm.bias"] = f"{c}.layer_norm2.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision weights from a HuggingFace safetensors checkpoint."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        load = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        sd = load(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
            strict=False,
        ).state_dict

        missing = [name for name in mappings if name not in sd]
        if missing:
            raise RuntimeError(
                f"Vision checkpoint load did not supply {len(missing)} parameters, "
                f"for example {missing[:3]}. Make sure that the checkpoint is "
                "the Idefics3 checkpoint."
            )
        self.load_state_dict(sd, strict=False, assign=True)
