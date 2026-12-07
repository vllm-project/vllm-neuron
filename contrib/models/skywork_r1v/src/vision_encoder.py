# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Skywork-R1V vision encoder (BF16).

InternViT-style encoder: Conv2d patch embedding + CLS token + learned position
embedding, then 45 pre-norm layers, then pixel shuffle and the ``mlp1``
projector. The encoder writes the projected tokens into the on-device encoder
cache buffer.

Layout:
    One 448x448 image tile is one encoder block. A tile has 1024 patches plus
    one CLS token (1025 rows). The encoder pads the sequence to 1152 rows,
    because the attention kernel needs a multiple of 128. Pad rows attend to
    nothing, and no real row attends to a pad row. After the layers, the
    encoder drops the CLS row and the pad rows. Pixel shuffle (ratio 0.5) then
    gives 256 tokens of dimension 12800 for each tile.

Parallelism (encoder TP group, independent of the text TP group):
    Attention: the 25 heads are padded to a multiple of the TP degree. Each
    rank holds the same number of heads. A pad head has zero weights. The QK
    RMSNorm normalizes over all 3200 dims, so each rank computes its local sum
    of squares and the encoder all-reduces it.
    MLP: fc1 is sharded on the intermediate dim, fc2 on its input dim. The
    encoder all-reduces after fc2, then adds the fc2 bias.
    Projector: the same column/row sharding as the MLP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Skywork-R1V specific.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import SkyworkR1VVisionConfig
from .weight_loaders import (
    vis_padded_head_vector_loader,
    vis_padded_proj_weight_loader,
    vis_padded_qkv_weight_loader,
)

# The attention kernel reads the bounds in tiles of 128 rows. The sequence
# length must be a multiple of this value.
_ATTN_SEQ_ALIGN = 128

# Checkpoint key prefixes.
HF_VISION_PREFIX = "vision_model"
HF_PROJECTOR_PREFIX = "mlp1"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU activation via erf, traceable by torch.compile on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def padded_num_heads(num_heads: int, tp_size: int) -> int:
    """Return the head count rounded up to a multiple of the TP degree."""
    return math.ceil(num_heads / tp_size) * tp_size


def padded_seq_len(seq_len: int) -> int:
    """Return the sequence length rounded up to the attention alignment."""
    return math.ceil(seq_len / _ATTN_SEQ_ALIGN) * _ATTN_SEQ_ALIGN


class SkyworkVisionRMSNorm(nn.Module):
    """RMSNorm that matches the HF SkyworkRMSNorm.

    Normalize in fp32, cast to the input dtype, then multiply by the weight.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class SkyworkVisionAttention(nn.Module):
    """Bidirectional vision attention with cross-rank QK RMSNorm.

    Architecture:
    - Fused QKV projection without bias (NF.qkv_proj)
    - RMSNorm on Q and on K over the full hidden size (3200 dims)
    - Flash attention with per-block bounds (NF.flash_attention)
    - Output projection (NF.o_proj) + TP all-reduce + bias
    """

    def __init__(self, config: SkyworkR1VVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.eps = config.layer_norm_eps
        self.qk_normalization = config.qk_normalization
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Pad the heads to a multiple of the TP degree <<<
        self.num_heads_padded = padded_num_heads(self.num_heads, self.world_size)
        self.num_heads_per_rank = self.num_heads_padded // self.world_size
        hd = self.num_heads_per_rank * self.head_dim
        self.local_size = hd

        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * hd, dtype=dtype)
        )
        self.proj_weight = nn.Parameter(torch.empty(hd, self.hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        if self.qk_normalization:
            self.q_norm_weight = nn.Parameter(torch.ones(hd, dtype=dtype))
            self.k_norm_weight = nn.Parameter(torch.ones(hd, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: Weight loaders shard and pad the heads. <<<"""
        set_weight_loader(
            self.qkv_weight,
            vis_padded_qkv_weight_loader(
                self.num_heads_per_rank,
                self.head_dim,
                self.num_heads,
                self.hidden_size,
            ),
        )
        set_weight_loader(
            self.proj_weight,
            vis_padded_proj_weight_loader(
                self.num_heads_per_rank, self.head_dim, self.num_heads
            ),
        )
        if self.qk_normalization:
            head_vector_loader = vis_padded_head_vector_loader(
                self.num_heads_per_rank, self.head_dim, self.num_heads
            )
            set_weight_loader(self.q_norm_weight, head_vector_loader)
            set_weight_loader(self.k_norm_weight, head_vector_loader)

    def _qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RMSNorm over the full hidden size to the local Q and K.

        <-- MODEL-SPECIFIC: HF normalizes the flattened heads (3200 dims).
        A pad head adds zero to the sum of squares. The mean divides by the
        real hidden size, not the padded size.
        """
        q32 = q.to(torch.float32)
        k32 = k.to(torch.float32)
        sum_sq = torch.cat(
            [q32.pow(2).sum(-1, keepdim=True), k32.pow(2).sum(-1, keepdim=True)],
            dim=-1,
        )
        # >>> PARALLELISM: Sum the squares across the vision TP ranks <<<
        if self.world_size > 1:
            sum_sq = self.tp_group.all_reduce(sum_sq)
        inv_rms = torch.rsqrt(sum_sq / self.hidden_size + self.eps)
        q = self.q_norm_weight * (q32 * inv_rms[..., 0:1]).to(q.dtype)
        k = self.k_norm_weight * (k32 * inv_rms[..., 1:2]).to(k.dtype)
        return q, k

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Attention forward.

        Args:
            hidden_states: ``[num_blocks, seq, hidden_size]``.
            bound_min: ``[num_blocks * heads_per_rank, seq, 1]`` int32.
            bound_max: ``[num_blocks * heads_per_rank, seq, 1]`` int32.

        Returns:
            ``[num_blocks, seq, hidden_size]``
        """
        num_blocks, seq, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)
        hpr = self.num_heads_per_rank
        hd = self.local_size

        qkv = NF.qkv_proj(hidden=hidden_states, qkv_weights=self.qkv_weight)
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        if self.qk_normalization:
            q, k = self._qk_norm(q, k)

        # [num_blocks, seq, hpr * d] -> [num_blocks * hpr, seq, d]
        q = (
            q.reshape(num_blocks, seq, hpr, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(num_blocks * hpr, seq, self.head_dim)
        )
        k = (
            k.reshape(num_blocks, seq, hpr, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(num_blocks * hpr, seq, self.head_dim)
        )
        v = (
            v.reshape(num_blocks, seq, hpr, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(num_blocks * hpr, seq, self.head_dim)
        )

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )

        # >>> PARALLELISM: O-proj + all-reduce across vision TP ranks <<<
        attn_output = attn_output.view(num_blocks, hpr, seq, self.head_dim).permute(
            0, 1, 3, 2
        )  # [num_blocks, N, D, S]
        output = NF.o_proj(attn_output, self.proj_weight)  # [num_blocks, S, H]
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output + self.proj_bias


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class SkyworkVisionMLP(nn.Module):
    """Vision MLP: ``fc2(gelu(fc1(x)))`` on the NKI MLP kernel.

    NF.mlp runs with ``skip_gate=True`` and exact GELU, so the kernel computes
    ``gelu(x @ fc1 + fc1_bias) @ fc2``. The fc2 bias is not sharded. The MLP
    adds it after the all-reduce.
    """

    def __init__(self, config: SkyworkR1VVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.fc1_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, self.hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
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
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        output = NF.mlp(
            x,
            self.fc1_weight,  # Not read: skip_gate=True.
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU,
            up_b=self.fc1_bias.unsqueeze(0),
        )
        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        output = output + self.fc2_bias
        return output.view(shape)


# ---------------------------------------------------------------------------
# Encoder layer
# ---------------------------------------------------------------------------


class SkyworkVisionEncoderLayer(nn.Module):
    """Pre-norm layer with layer scale.

    ``h = h + attn(norm1(h)) * ls1``, then ``h = h + mlp(norm2(h)) * ls2``.
    """

    def __init__(
        self, config: SkyworkR1VVisionConfig, layer_idx: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = SkyworkVisionRMSNorm(
            config.hidden_size, config.layer_norm_eps, dtype
        )
        self.norm2 = SkyworkVisionRMSNorm(
            config.hidden_size, config.layer_norm_eps, dtype
        )
        self.attn = SkyworkVisionAttention(config, dtype)
        self.mlp = SkyworkVisionMLP(config, dtype)
        self.ls1 = nn.Parameter(torch.ones(config.hidden_size, dtype=dtype))
        self.ls2 = nn.Parameter(torch.ones(config.hidden_size, dtype=dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + (
            self.attn(self.norm1(hidden_states), bound_min, bound_max) * self.ls1
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states)) * self.ls2
        return hidden_states


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class SkyworkVisionEmbeddings(nn.Module):
    """Conv2d patch embedding, CLS token and learned position embedding.

    The HF code interpolates the position embedding to the patch grid. At the
    fixed 448x448 tile size the grid is 32x32, so the interpolation is an
    identity. The encoder config accepts only this tile size.
    """

    def __init__(self, config: SkyworkR1VVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.class_embedding = nn.Parameter(
            torch.empty(1, 1, config.hidden_size, dtype=dtype)
        )
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            dtype=dtype,
        )
        self.position_embedding = nn.Parameter(
            torch.empty(1, config.num_patches + 1, config.hidden_size, dtype=dtype)
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Embed ``[num_blocks, 3, 448, 448]`` to ``[num_blocks, 1025, H]``."""
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(target_dtype))
        num_blocks = patch_embeds.shape[0]
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(num_blocks, 1, -1).to(target_dtype)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        return embeddings + self.position_embedding.to(target_dtype)


# ---------------------------------------------------------------------------
# Projector (mlp1)
# ---------------------------------------------------------------------------


class SkyworkVisionProjector(nn.Module):
    """``mlp1``: LayerNorm(12800) -> Linear(12800, 5120) -> GELU -> Linear.

    <-- MODEL-SPECIFIC: fc1 is column-parallel and fc2 is row-parallel over
    the vision TP group, with an all-reduce after fc2. The projector runs in
    torch matmuls.
    """

    def __init__(self, config: SkyworkR1VVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.in_size = config.hidden_size * config.merge_unit
        self.out_size = config.llm_hidden_size

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.out_per_rank = self.out_size // self.world_size

        self.norm = nn.LayerNorm(self.in_size, eps=1e-5, dtype=dtype)
        self.fc1_weight = nn.Parameter(
            torch.empty(self.in_size, self.out_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(self.out_per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(self.out_per_rank, self.out_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(self.out_size, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: TP sharding of projector weights. <<<"""
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.out_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``[..., 12800]`` to ``[..., 5120]``."""
        x = self.norm(x)
        x = (x @ self.fc1_weight) + self.fc1_bias
        x = gelu(x)
        x = x @ self.fc2_weight
        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            x = self.tp_group.all_reduce(x)
        return x + self.fc2_bias


def pixel_shuffle(
    x: torch.Tensor, scale_factor: float, ps_version: str
) -> torch.Tensor:
    """Pixel shuffle that matches the HF ``SkyworkChatModel.pixel_shuffle``.

    Args:
        x: ``[n, w, h, c]``.
        scale_factor: The downsample ratio (0.5).
        ps_version: ``"v2"`` swaps the height and width back. ``"v1"`` does not.

    Returns:
        ``[n, h * scale, w * scale, c / scale**2]``.
    """
    n, w, h, c = x.shape
    x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.reshape(
        n,
        int(h * scale_factor),
        int(w * scale_factor),
        int(c / (scale_factor * scale_factor)),
    )
    if ps_version != "v1":
        x = x.permute(0, 2, 1, 3).contiguous()
    return x


# ---------------------------------------------------------------------------
# Vision model (top level)
# ---------------------------------------------------------------------------


class SkyworkR1VVisionModel(nn.Module):
    """Complete Skywork-R1V vision encoder (ViT + pixel shuffle + mlp1).

    Architecture::

        pixel_values [nb, 3, 448, 448] -> embeddings [nb, 1025, 3200]
        -> pad to [nb, 1152, 3200] -> layers x 45
        -> drop CLS and pad rows -> [nb, 32, 32, 3200]
        -> pixel shuffle -> [nb, 256, 12800] -> mlp1 -> [nb, 256, 5120]
        -> scatter-write into the encoder cache buffer
    """

    def __init__(
        self, config: SkyworkR1VVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.seq_len = config.num_patches + 1
        self.padded_seq_len = padded_seq_len(self.seq_len)

        # >>> PARALLELISM: Vision DP group for block scatter/gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.embeddings = SkyworkVisionEmbeddings(config, dtype)
        self.layers = nn.ModuleList(
            [
                SkyworkVisionEncoderLayer(config, i, dtype)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.mlp1 = SkyworkVisionProjector(config, dtype)
        self.heads_per_rank = self.layers[0].attn.num_heads_per_rank

    def _attention_bounds(
        self, num_blocks: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the per-row attention bounds for one padded tile.

        A real row attends to the rows ``[0, 1025)``. A pad row gets
        ``bound_min == bound_max == 0``, so it attends to nothing.
        """
        rows = torch.arange(self.padded_seq_len, dtype=torch.int32, device=device)
        real = rows < self.seq_len
        bound_max = torch.where(
            real,
            torch.full_like(rows, self.seq_len),
            torch.zeros_like(rows),
        )
        bound_min = torch.zeros_like(rows)
        n = num_blocks * self.heads_per_rank
        bound_min = bound_min.view(1, -1, 1).expand(n, -1, 1).contiguous()
        bound_max = bound_max.view(1, -1, 1).expand(n, -1, 1).contiguous()
        return bound_min, bound_max

    def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode tiles to projected tokens.

        Args:
            pixel_values: ``[num_blocks, 3, 448, 448]``.

        Returns:
            ``[num_blocks, 256, llm_hidden_size]``.
        """
        cfg = self.config
        num_blocks = pixel_values.shape[0]
        hidden_states = self.embeddings(pixel_values)
        seq_pad = self.padded_seq_len - self.seq_len
        if seq_pad > 0:
            hidden_states = F.pad(hidden_states, (0, 0, 0, seq_pad))
        bound_min, bound_max = self._attention_bounds(num_blocks, pixel_values.device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, bound_min, bound_max)

        # <-- MODEL-SPECIFIC: drop CLS and pad rows, then pixel shuffle.
        vit_embeds = hidden_states[:, 1 : self.seq_len]
        grid = cfg.grid_size
        vit_embeds = vit_embeds.reshape(num_blocks, grid, grid, cfg.hidden_size)
        vit_embeds = pixel_shuffle(vit_embeds, cfg.downsample_ratio, cfg.ps_version)
        vit_embeds = vit_embeds.reshape(num_blocks, -1, vit_embeds.shape[-1])
        return self.mlp1(vit_embeds)

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Full encoder forward with the cache write.

        Args:
            pixel_values: ``[num_blocks, 3, 448, 448]``. One tile per block.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                llm_hidden_size]``. The on-device encoder cache (alias).
            write_indices: ``[num_blocks * 256]`` int64. The flat cache slot
                of each output token. Pad tiles map to the scratch block.

        Returns:
            The updated encoder_cache_buffer (the same tensor).
        """
        # >>> PARALLELISM: DP scatter, each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            assert pixel_values.shape[0] % self.dp_size == 0, (
                f"num_blocks ({pixel_values.shape[0]}) must be divisible by "
                f"dp_size ({self.dp_size})"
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

        out = self.extract_feature(pixel_values)

        # >>> PARALLELISM: DP gather, combine blocks from all DP ranks <<<
        if self.dp_size > 1:
            out = self.dp_group.all_gather(out, dim=0)

        cache_block_size = encoder_cache_buffer.shape[1]
        fat_dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            out.reshape(-1, fat_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int, qk_normalization: bool) -> dict:
        """Build the parameter name to checkpoint key mappings."""
        v = HF_VISION_PREFIX
        mappings: dict[str, str] = {
            "embeddings.class_embedding": f"{v}.embeddings.class_embedding",
            "embeddings.position_embedding": f"{v}.embeddings.position_embedding",
            "embeddings.patch_embedding.weight": (
                f"{v}.embeddings.patch_embedding.weight"
            ),
            "embeddings.patch_embedding.bias": f"{v}.embeddings.patch_embedding.bias",
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            ckpt = f"{v}.encoder.layers.{i}"
            mappings[f"{ours}.attn.qkv_weight"] = f"{ckpt}.attn.qkv.weight"
            mappings[f"{ours}.attn.proj_weight"] = f"{ckpt}.attn.proj.weight"
            mappings[f"{ours}.attn.proj_bias"] = f"{ckpt}.attn.proj.bias"
            if qk_normalization:
                mappings[f"{ours}.attn.q_norm_weight"] = f"{ckpt}.attn.q_norm.weight"
                mappings[f"{ours}.attn.k_norm_weight"] = f"{ckpt}.attn.k_norm.weight"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{ckpt}.mlp.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{ckpt}.mlp.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{ckpt}.mlp.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{ckpt}.mlp.fc2.bias"
            mappings[f"{ours}.norm1.weight"] = f"{ckpt}.norm1.weight"
            mappings[f"{ours}.norm2.weight"] = f"{ckpt}.norm2.weight"
            mappings[f"{ours}.ls1"] = f"{ckpt}.ls1"
            mappings[f"{ours}.ls2"] = f"{ckpt}.ls2"

        p = HF_PROJECTOR_PREFIX
        mappings["mlp1.norm.weight"] = f"{p}.0.weight"
        mappings["mlp1.norm.bias"] = f"{p}.0.bias"
        mappings["mlp1.fc1_weight"] = f"{p}.1.weight"
        mappings["mlp1.fc1_bias"] = f"{p}.1.bias"
        mappings["mlp1.fc2_weight"] = f"{p}.3.weight"
        mappings["mlp1.fc2_bias"] = f"{p}.3.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
    ) -> None:
        """Load the sharded encoder weights from a safetensors checkpoint."""
        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(
            self.config.num_hidden_layers, self.config.qk_normalization
        )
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
        missing = sorted(set(mappings) - set(sd))
        if missing:
            raise ValueError(
                f"The checkpoint has no tensor for {len(missing)} vision "
                f"parameters (first: {missing[:3]}). Supply the full "
                "Skywork-R1V checkpoint."
            )
        for name, tensor in sd.items():
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=False, assign=True)
