# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OpenVLA fused vision backbone (DINOv2 + SigLIP) and projector (BF16).

The Prismatic backbone of OpenVLA has two timm ViT towers that see the same
224 x 224 image:

- ``featurizer``: DINOv2 ViT-L/14 with 1 class token, 4 register tokens and
  LayerScale.
- ``fused_featurizer``: SigLIP So400m/14 without a class token.

Prismatic calls ``get_intermediate_layers(n={depth - 2})`` on each tower. That
returns the output of the second-to-last block, without the final norm and
without the prefix tokens. So this module builds only blocks ``0 .. depth - 2``
of each tower; the last block, the final norm and the SigLIP attention-pool
head are not used. The two feature maps are concatenated (1024 + 1152 = 2176
channels), and the 3-layer MLP projector maps them to the text hidden size.

Layout: one image is one block of 256 patch tokens, and all tensors flow as
``[num_blocks, tokens, hidden]``. The attention pads each block to a multiple
of 128 tokens (261 -> 384 for DINOv2) and masks the pad keys with the bounds
of ``NF.flash_attention``. The projector output is scatter-written into the
on-device encoder cache at the rows of ``write_indices``.

Numerics: weights and activations are BF16. The matmuls run in BF16 and the TP
partial sums are all-reduced in BF16, as in the plugin's Qwen3-VL vision
encoder. A linear layer whose output needs no all-reduce adds its bias in the
matmul (``torch.addmm``), as ``nn.Linear`` does. LayerNorm and GELU take a
BF16 input and give a BF16 output; their internal arithmetic is FP32, as in
the PyTorch kernels of these BF16 ops.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    OpenVLA-specific code.

PARALLELISM SHARDING (encoder TP group):
  Attention heads, the ViT MLP intermediate and the projector fc1 / fc2 are
  sharded. fc3 is replicated.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import OpenVLAVisionConfig, OpenVLAVisionTowerConfig
from .weight_loaders import (
    patch_embed_loader,
    transpose_loader,
    vis_qkv_bias_loader,
    vis_qkv_weight_loader,
)

# The sequence-packed attention kernel reads the bounds in tiles of 128 rows.
# Pad the attention sequence to a multiple of this value.
_ATTN_SEQ_ALIGN = 128


# ---------------------------------------------------------------------------
# Elementwise ops
# ---------------------------------------------------------------------------


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU that torch.compile can trace on Neuron.

    timm uses the exact ``nn.GELU()`` in both towers, and the Prismatic
    projector uses it too. The arithmetic is FP32 and the output has the dtype
    of ``x``, as the PyTorch kernel of ``F.gelu`` on a BF16 tensor does. In
    BF16 arithmetic, ``1 + erf(x)`` loses most of its precision for a negative
    ``x``.

    Example:
        >>> gelu(torch.zeros(2)).tolist()
        [0.0, 0.0]
    """
    xf = x.float()
    return (0.5 * xf * (1.0 + torch.erf(xf / 1.4142135623730951))).to(x.dtype)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``x @ weight + bias`` for a ``[in, out]`` weight, with one rounding.

    ``torch.addmm`` adds the bias to the matmul accumulator, as ``nn.Linear``
    does, instead of rounding the matmul output to BF16 before the add.

    Example:
        >>> linear(torch.ones(2, 3, 4), torch.ones(4, 5), torch.zeros(5)).shape
        torch.Size([2, 3, 5])
    """
    shape = x.shape
    out = torch.addmm(bias, x.reshape(-1, shape[-1]), weight)
    return out.reshape(*shape[:-1], weight.shape[-1])


def layer_norm(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply ``norm`` with FP32 arithmetic and return the dtype of ``x``.

    The PyTorch kernel of ``nn.LayerNorm`` on a BF16 tensor computes the mean,
    the variance and the affine transform in FP32 and rounds the output once.
    """
    return F.layer_norm(
        x.float(),
        norm.normalized_shape,
        norm.weight.float(),
        norm.bias.float(),
        norm.eps,
    ).to(x.dtype)


# ---------------------------------------------------------------------------
# CPU preprocessing
# ---------------------------------------------------------------------------


def patchify_pixel_values(
    pixel_values: torch.Tensor, image_size: int = 224, patch_size: int = 14
) -> torch.Tensor:
    """Convert the 6-channel OpenVLA pixels into flat patches for each tower.

    The order of each patch is (channel, row, column), the order of the
    flattened timm ``Conv2d`` patch embedding weight. The patches are in
    row-major order, as in ``Conv2d(...).flatten(2).transpose(1, 2)``.

    Args:
        pixel_values: ``[num_images, 6, image_size, image_size]``. Channels 0-2
            have the DINOv2 normalization, channels 3-5 the SigLIP one.
        image_size: The image side.
        patch_size: The patch side.

    Returns:
        ``[num_images, num_patches, 2 * 3 * patch_size**2]``. The first half of
        the last dim is the DINOv2 patch, the second half the SigLIP patch.

    Example:
        >>> patchify_pixel_values(torch.zeros(1, 6, 224, 224)).shape
        torch.Size([1, 256, 1176])
    """
    if pixel_values.dim() != 4 or tuple(pixel_values.shape[1:]) != (
        6,
        image_size,
        image_size,
    ):
        raise ValueError(
            f"The OpenVLA pixel_values have the shape {tuple(pixel_values.shape)}. "
            f"Supply [num_images, 6, {image_size}, {image_size}] pixels."
        )
    n = pixel_values.shape[0]
    grid = image_size // patch_size
    patch_dim = 3 * patch_size * patch_size
    towers = []
    for start in (0, 3):
        x = pixel_values[:, start : start + 3]
        x = x.reshape(n, 3, grid, patch_size, grid, patch_size)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, patch_dim)
        towers.append(x)
    return torch.cat(towers, dim=-1).contiguous()


# ---------------------------------------------------------------------------
# ViT MLP
# ---------------------------------------------------------------------------


class OpenVLAVisionMLP(nn.Module):
    """timm ViT MLP ``fc1 -> GELU -> fc2``, with TP on the intermediate dim.

    >>> PARALLELISM: fc1 is column-sharded, fc2 is row-sharded. An all-reduce
    follows fc2, and then the full fc2 bias is added. <<<
    """

    def __init__(
        self, hidden_size: int, intermediate_size: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        tp_rank = self.tp_group.rank_in_group
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The vision MLP width {intermediate_size} does not divide by the "
                f"encoder TP degree {self.world_size}. Use another encoder tp_size."
            )
        ipr = intermediate_size // self.world_size
        self.intermediate_size_per_rank = ipr

        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, ipr, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(ipr, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(ipr, hidden_size, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        # >>> PARALLELISM: shard with the encoder TP rank <<<
        _set_column_loaders(
            self.fc1_weight, self.fc1_bias, ipr, self.world_size, tp_rank
        )
        _set_row_loader(self.fc2_weight, ipr, self.world_size, tp_rank)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = gelu(linear(hidden_states, self.fc1_weight, self.fc1_bias))
        if self.world_size == 1:
            return linear(output, self.fc2_weight, self.fc2_bias)
        # >>> PARALLELISM: all-reduce the partial sums, then add the full bias <<<
        output = self.tp_group.all_reduce(output @ self.fc2_weight)
        return output + self.fc2_bias


# ---------------------------------------------------------------------------
# ViT attention
# ---------------------------------------------------------------------------


class OpenVLAVisionAttention(nn.Module):
    """timm ViT self-attention: fused QKV with bias, no RoPE, bidirectional.

    >>> PARALLELISM: the heads are sharded over the encoder TP group. The
    output projection is row-sharded and followed by an all-reduce. <<<
    """

    def __init__(self, hidden_size: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        tp_rank = self.tp_group.rank_in_group
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"{num_heads} vision heads do not divide by the encoder TP degree "
                f"{self.world_size}. Use another encoder tp_size."
            )
        self.num_heads_per_rank = num_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * hd, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        # >>> PARALLELISM: timm stores qkv as [Q_all | K_all | V_all]. Take the
        # heads of this rank from each of the three parts. <<<
        set_weight_loader(
            self.qkv_weight,
            with_rank_override(
                vis_qkv_weight_loader(
                    self.num_heads_per_rank, self.head_dim, hidden_size
                ),
                rank=tp_rank,
            ),
        )
        set_weight_loader(
            self.qkv_bias,
            with_rank_override(
                vis_qkv_bias_loader(
                    self.num_heads_per_rank, self.head_dim, hidden_size
                ),
                rank=tp_rank,
            ),
        )
        _set_row_loader(self.proj_weight, hd, self.world_size, tp_rank)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Attention within each block.

        Args:
            hidden_states: ``[num_blocks, seq, hidden]``. ``seq`` is a multiple
                of 128.
            bound_min: ``[num_blocks * heads_per_rank, seq, 1]`` int32.
            bound_max: ``[num_blocks * heads_per_rank, seq, 1]`` int32.
        """
        num_blocks, seq, _ = hidden_states.shape
        hpr = self.num_heads_per_rank
        hd = hpr * self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        def _heads_first(x: torch.Tensor) -> torch.Tensor:
            x = x.reshape(num_blocks, seq, hpr, self.head_dim)
            return x.permute(0, 2, 1, 3).reshape(num_blocks * hpr, seq, self.head_dim)

        attn_output = NF.flash_attention(
            _heads_first(q),
            _heads_first(k),
            _heads_first(v),
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )

        # [num_blocks * N, S, D] -> [num_blocks, N, D, S] for NF.o_proj
        attn_output = attn_output.view(num_blocks, hpr, seq, self.head_dim).permute(
            0, 1, 3, 2
        )
        output = NF.o_proj(attn_output, self.proj_weight)  # [num_blocks, S, H]

        # >>> PARALLELISM: all-reduce over the encoder TP group <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output + self.proj_bias


# ---------------------------------------------------------------------------
# ViT block and tower
# ---------------------------------------------------------------------------


class OpenVLAViTBlock(nn.Module):
    """Pre-norm timm ViT block, with optional LayerScale (DINOv2)."""

    def __init__(
        self, tower: OpenVLAVisionTowerConfig, eps: float, dtype: torch.dtype
    ) -> None:
        super().__init__()
        hidden = tower.hidden_size
        self.norm1 = nn.LayerNorm(hidden, eps=eps, dtype=dtype)
        self.attn = OpenVLAVisionAttention(hidden, tower.num_heads, dtype)
        self.norm2 = nn.LayerNorm(hidden, eps=eps, dtype=dtype)
        self.mlp = OpenVLAVisionMLP(hidden, tower.intermediate_size, dtype)
        self.layer_scale = tower.layer_scale
        if self.layer_scale:
            # <-- MODEL-SPECIFIC: Prismatic names the timm "gamma" "scale_factor".
            self.ls1_scale = nn.Parameter(torch.empty(hidden, dtype=dtype))
            self.ls2_scale = nn.Parameter(torch.empty(hidden, dtype=dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.attn(layer_norm(self.norm1, hidden_states), bound_min, bound_max)
        if self.layer_scale:
            attn = attn * self.ls1_scale
        hidden_states = hidden_states + attn
        mlp = self.mlp(layer_norm(self.norm2, hidden_states))
        if self.layer_scale:
            mlp = mlp * self.ls2_scale
        return hidden_states + mlp


class OpenVLAViTTower(nn.Module):
    """One timm ViT tower, cut after block ``depth - 2``."""

    def __init__(
        self,
        tower: OpenVLAVisionTowerConfig,
        vision: OpenVLAVisionConfig,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.tower = tower
        self.num_patches = vision.num_patches
        self.num_prefix_tokens = tower.num_prefix_tokens
        self.tp_group = get_neuron_encoder_tp_group()
        self.num_heads_per_rank = tower.num_heads // self.tp_group.world_size
        hidden = tower.hidden_size

        self.patch_embed_weight = nn.Parameter(
            torch.empty(vision.patch_dim, hidden, dtype=dtype)
        )
        self.patch_embed_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.pos_embed = nn.Parameter(
            torch.empty(1, vision.num_patches, hidden, dtype=dtype)
        )
        if tower.num_register_tokens:
            self.cls_token = nn.Parameter(torch.empty(1, 1, hidden, dtype=dtype))
            self.reg_token = nn.Parameter(
                torch.empty(1, tower.num_register_tokens, hidden, dtype=dtype)
            )
        set_weight_loader(self.patch_embed_weight, patch_embed_loader())

        self.blocks = nn.ModuleList(
            [
                OpenVLAViTBlock(tower, vision.layer_norm_eps, dtype)
                for _ in range(tower.num_used_blocks)
            ]
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Encode flat patches ``[num_blocks, P, 3*p*p]`` to ``[num_blocks, P, D]``."""
        num_blocks = patches.shape[0]
        x = linear(
            patches.to(self.patch_embed_weight.dtype),
            self.patch_embed_weight,
            self.patch_embed_bias,
        )
        # <-- MODEL-SPECIFIC: timm adds pos_embed to the patches only (DINOv2
        # uses "no_embed_class"), then puts the prefix tokens first.
        x = x + self.pos_embed
        if self.num_prefix_tokens:
            prefix = torch.cat(
                [
                    self.cls_token.expand(num_blocks, -1, -1),
                    self.reg_token.expand(num_blocks, -1, -1),
                ],
                dim=1,
            )
            x = torch.cat([prefix, x], dim=1)

        real_len = x.shape[1]
        padded_len = -(-real_len // _ATTN_SEQ_ALIGN) * _ATTN_SEQ_ALIGN
        if padded_len > real_len:
            x = F.pad(x, (0, 0, 0, padded_len - real_len))

        # Every row, pad rows too, attends the keys [0, real_len). No row has
        # an empty softmax, and the pad keys never contribute.
        rows = num_blocks * self.num_heads_per_rank
        bound_min = torch.zeros(rows, padded_len, 1, dtype=torch.int32, device=x.device)
        bound_max = torch.full(
            (rows, padded_len, 1), real_len, dtype=torch.int32, device=x.device
        )

        for block in self.blocks:
            x = block(x, bound_min, bound_max)

        start = self.num_prefix_tokens
        return x[:, start : start + self.num_patches]

    def build_weight_mappings(self, prefix: str) -> dict[str, str]:
        """Map the tower parameter names to the checkpoint keys."""
        ckpt = self.tower.checkpoint_prefix
        m = {
            f"{prefix}.patch_embed_weight": f"{ckpt}.patch_embed.proj.weight",
            f"{prefix}.patch_embed_bias": f"{ckpt}.patch_embed.proj.bias",
            f"{prefix}.pos_embed": f"{ckpt}.pos_embed",
        }
        if self.num_prefix_tokens:
            m[f"{prefix}.cls_token"] = f"{ckpt}.cls_token"
            m[f"{prefix}.reg_token"] = f"{ckpt}.reg_token"
        for i in range(len(self.blocks)):
            p, c = f"{prefix}.blocks.{i}", f"{ckpt}.blocks.{i}"
            for ours, theirs in (
                ("norm1.weight", "norm1.weight"),
                ("norm1.bias", "norm1.bias"),
                ("norm2.weight", "norm2.weight"),
                ("norm2.bias", "norm2.bias"),
                ("attn.qkv_weight", "attn.qkv.weight"),
                ("attn.qkv_bias", "attn.qkv.bias"),
                ("attn.proj_weight", "attn.proj.weight"),
                ("attn.proj_bias", "attn.proj.bias"),
                ("mlp.fc1_weight", "mlp.fc1.weight"),
                ("mlp.fc1_bias", "mlp.fc1.bias"),
                ("mlp.fc2_weight", "mlp.fc2.weight"),
                ("mlp.fc2_bias", "mlp.fc2.bias"),
            ):
                m[f"{p}.{ours}"] = f"{c}.{theirs}"
            if self.tower.layer_scale:
                m[f"{p}.ls1_scale"] = f"{c}.ls1.scale_factor"
                m[f"{p}.ls2_scale"] = f"{c}.ls2.scale_factor"
        return m

    def unused_checkpoint_prefixes(self) -> tuple[str, ...]:
        """The checkpoint keys of this tower that Prismatic never reads.

        The last block and the final norm, plus the attention-pool head of a
        tower without a class token (SigLIP).
        """
        ckpt = self.tower.checkpoint_prefix
        prefixes = (f"{ckpt}.blocks.{self.tower.depth - 1}.", f"{ckpt}.norm.")
        if not self.num_prefix_tokens:
            prefixes += (f"{ckpt}.attn_pool.",)
        return prefixes


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------


class OpenVLAProjector(nn.Module):
    """Prismatic fused projector ``fc1 -> GELU -> fc2 -> GELU -> fc3``.

    >>> PARALLELISM: fc1 is column-sharded and fc2 row-sharded over the encoder
    TP group. fc3 is replicated, so no collective follows it. <<<
    """

    def __init__(self, vision_dim: int, text_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        tp_rank = self.tp_group.rank_in_group
        intermediate = 4 * vision_dim
        if intermediate % self.world_size != 0:
            raise ValueError(
                f"The projector width {intermediate} does not divide by the encoder "
                f"TP degree {self.world_size}. Use another encoder tp_size."
            )
        ipr = intermediate // self.world_size

        self.fc1_weight = nn.Parameter(torch.empty(vision_dim, ipr, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(ipr, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(ipr, text_dim, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(text_dim, dtype=dtype))
        self.fc3_weight = nn.Parameter(torch.empty(text_dim, text_dim, dtype=dtype))
        self.fc3_bias = nn.Parameter(torch.empty(text_dim, dtype=dtype))

        _set_column_loaders(
            self.fc1_weight, self.fc1_bias, ipr, self.world_size, tp_rank
        )
        _set_row_loader(self.fc2_weight, ipr, self.world_size, tp_rank)
        set_weight_loader(self.fc3_weight, transpose_loader())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = gelu(linear(features, self.fc1_weight, self.fc1_bias))
        if self.world_size == 1:
            x = linear(x, self.fc2_weight, self.fc2_bias)
        else:
            # >>> PARALLELISM: all-reduce the partial sums, then add the bias <<<
            x = self.tp_group.all_reduce(x @ self.fc2_weight) + self.fc2_bias
        return linear(gelu(x), self.fc3_weight, self.fc3_bias)

    @staticmethod
    def build_weight_mappings(prefix: str, ckpt_prefix: str) -> dict[str, str]:
        """Map the projector parameter names to the checkpoint keys."""
        m = {}
        for fc in ("fc1", "fc2", "fc3"):
            m[f"{prefix}.{fc}_weight"] = f"{ckpt_prefix}.{fc}.weight"
            m[f"{prefix}.{fc}_bias"] = f"{ckpt_prefix}.{fc}.bias"
        return m


# ---------------------------------------------------------------------------
# Top-level vision model
# ---------------------------------------------------------------------------


class OpenVLAVisionModel(nn.Module):
    """The fused DINOv2 + SigLIP backbone and the projector, with the cache write."""

    def __init__(
        self, config: OpenVLAVisionConfig, dtype: torch.dtype = torch.bfloat16
    ):
        super().__init__()
        self.config = config
        self.featurizer = OpenVLAViTTower(config.featurizer, config, dtype)
        self.fused_featurizer = OpenVLAViTTower(config.fused_featurizer, config, dtype)
        self.projector = OpenVLAProjector(
            config.vision_dim, config.text_hidden_size, dtype
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the image blocks and write them into the encoder cache.

        Args:
            pixel_values: ``[num_blocks, 256, 1176]`` flat patches (see
                :func:`patchify_pixel_values`). Pad blocks are zero.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                text_hidden]``, the on-device encoder cache.
            write_indices: ``[num_blocks * 256]`` int64 flat cache row
                (``block_id * cache_block_size + offset``) of each output row.
                Pad blocks write the scratch block.

        Returns:
            The updated ``encoder_cache_buffer`` (the same tensor).
        """
        patch_dim = self.config.patch_dim
        dino = self.featurizer(pixel_values[:, :, :patch_dim])
        siglip = self.fused_featurizer(pixel_values[:, :, patch_dim:])
        embeds = self.projector(torch.cat([dino, siglip], dim=-1))

        cache_block_size = encoder_cache_buffer.shape[1]
        fat_dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            embeds.reshape(-1, fat_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    def build_weight_mappings(self, prefix: str = "visual") -> dict[str, str]:
        """Map every vision parameter name to its checkpoint key."""
        m: dict[str, str] = {}
        m.update(self.featurizer.build_weight_mappings(f"{prefix}.featurizer"))
        m.update(
            self.fused_featurizer.build_weight_mappings(f"{prefix}.fused_featurizer")
        )
        m.update(
            OpenVLAProjector.build_weight_mappings(
                f"{prefix}.projector", self.config.projector_checkpoint_prefix
            )
        )
        return m

    def unused_checkpoint_prefixes(self) -> tuple[str, ...]:
        return (
            self.featurizer.unused_checkpoint_prefixes()
            + self.fused_featurizer.unused_checkpoint_prefixes()
        )


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _set_column_loaders(
    weight: nn.Parameter, bias: nn.Parameter, size: int, num_shards: int, rank: int
) -> None:
    """Shard a ``[in, out]`` weight and its bias along the output dim."""
    set_weight_loader(
        weight,
        with_rank_override(
            sharding_weight_loader(
                shard_dim=1,
                shard_size=size,
                num_shards=num_shards,
                is_storage_transposed=True,
            ),
            rank=rank,
        ),
    )
    set_weight_loader(
        bias,
        with_rank_override(
            sharding_weight_loader(shard_dim=0, shard_size=size, num_shards=num_shards),
            rank=rank,
        ),
    )


def _set_row_loader(
    weight: nn.Parameter, size: int, num_shards: int, rank: int
) -> None:
    """Shard a ``[in, out]`` weight along the input dim."""
    set_weight_loader(
        weight,
        with_rank_override(
            sharding_weight_loader(
                shard_dim=0,
                shard_size=size,
                num_shards=num_shards,
                is_storage_transposed=True,
            ),
            rank=rank,
        ),
    )
