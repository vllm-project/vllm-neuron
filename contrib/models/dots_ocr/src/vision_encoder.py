# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""dots.ocr vision encoder (BF16).

The encoder is a ViT: PatchEmbed (Conv2d + RMSNorm), then 42 blocks, then a
post-trunk RMSNorm, then a LayerNorm + GELU patch merger. Each block has
RMSNorm, attention with 2D RoPE and no bias, and a SwiGLU MLP.

The layout and the parallelism come from the Qwen3-VL BF16 vision encoder
(``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py``). All tensors flow as
3D ``[num_blocks, block_size, hidden_size]`` (block packing layout). Bounds
masking keeps each image inside its block. After the merger, the encoder
writes each merged row into the on-device encoder cache with ``index_put_``,
at the cache slot that ``write_indices`` gives for it.

Main-path kernels:
  - QKV projection: ``NF.qkv_proj`` (no bias). At encoder TP=1 the fused width
    (4608) is too large for one call, so Q, K and V get one call each.
  - Attention: ``NF.flash_attention`` with ``bound_min`` and ``bound_max``.
  - Output projection: ``NF.o_proj``.
  - SwiGLU MLP: ``NF.mlp`` (gate = fc1, up = fc3, down = fc2). At encoder TP=1
    the intermediate dim (4224) is too large for one call, so the MLP runs 2
    calls of 2112 columns and adds the outputs in FP32.

Torch operations that stay outside the kernels are the same as in the Qwen3-VL
encoder: the patch embedding projection (``Qwen3VLVisionPatchEmbed``), the
norms (``Qwen3VLVisionBlock.norm1/norm2``) and the asymmetric patch merger
(``Qwen3VLVisionPatchMerger``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code (TP sharding, DP scatter).
  # <-- MODEL-SPECIFIC: ...    dots.ocr vision-specific code.

PARALLELISM SHARDING:
  TP:  Attention heads sharded, MLP intermediate sharded, merger MLP sharded.
       The vision TP group is independent of the text TP group.
  DP:  Blocks are split across the vision DP ranks, then gathered.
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
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import DotsVisionConfig
from .vision_utils import vis_qkv_weight_loader

# The sequence-packed attention kernel loads bounds in tiles of this size. Pad
# the vision sequence to a multiple of it. See the same constant in the
# Qwen3-VL vision encoder.
_ATTN_SEQ_ALIGN = 128

VISION_CHECKPOINT_PREFIX = "vision_tower."

# The QKV kernel takes a maximum fused output width of 4096
# (``_can_use_qkv_kernel``). At encoder TP=1 the fused width is 3 * 1536 = 4608.
QKV_PROJ_MAX_WIDTH = 4096
# The prefill MLP kernel tiles the intermediate dim in 512-column tiles, and the
# PSUM has 8 banks. H = 1536 is too small for I-sharding, so one call takes a
# maximum of 4096 columns. At encoder TP=1 the intermediate dim is 4224.
MLP_MAX_INTERMEDIATE = 4096


def vision_qkv_num_chunks(qkv_width: int) -> int:
    """Return the number of QKV kernel calls for one fused per-rank QKV width.

    One call takes the fused Q|K|V width when it fits the kernel. Otherwise
    each of Q, K and V gets one call.

    Example::
        vision_qkv_num_chunks(2304)  # 1 (encoder TP=2)
        vision_qkv_num_chunks(4608)  # 3 (encoder TP=1)
    """
    if qkv_width <= QKV_PROJ_MAX_WIDTH:
        return 1
    assert qkv_width // 3 <= QKV_PROJ_MAX_WIDTH, (
        f"Vision Q width {qkv_width // 3} is larger than the QKV kernel limit "
        f"({QKV_PROJ_MAX_WIDTH}). Increase the vision TP size."
    )
    return 3


def vision_mlp_num_chunks(intermediate_size: int) -> int:
    """Return the number of equal MLP kernel calls for one per-rank intermediate dim.

    Example::
        vision_mlp_num_chunks(2112)  # 1 (encoder TP=2)
        vision_mlp_num_chunks(4224)  # 2 (encoder TP=1), 2112 columns each
    """
    num_chunks = -(-intermediate_size // MLP_MAX_INTERMEDIATE)
    assert intermediate_size % num_chunks == 0, (
        f"Vision intermediate size {intermediate_size} is not divisible into "
        f"{num_chunks} equal MLP chunks. Use a different vision TP size."
    )
    return num_chunks


def _chunk_major_loader(
    base: SafetensorsWeightLoader, num_chunks: int, split_dim: int
) -> SafetensorsWeightLoader:
    """Return a loader that splits a 2D rank-local weight into equal chunks.

    The result is ``[num_chunks, ...]``. Each chunk is contiguous, so the
    forward gives each kernel call a weight view without a copy.

    Example::
        # [H, 4224] -> [2, H, 2112]
        loader = _chunk_major_loader(base, num_chunks=2, split_dim=1)
    """

    def transform(slices, rank):
        weight = base.load(slices, rank)
        return torch.stack(torch.chunk(weight, num_chunks, dim=split_dim))

    return SafetensorsWeightLoader(transform=transform)


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Return the erf GELU (``nn.GELU()``). torch.compile can trace it on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class DotsVisionRMSNorm(nn.Module):
    """RMSNorm with the HF dots.ocr numerics.

    <-- MODEL-SPECIFIC: HF normalizes in FP32, casts to the input dtype, and
    then multiplies by the weight in the input dtype.
    """

    def __init__(self, dim: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class DotsVisionMLP(nn.Module):
    """SwiGLU MLP: ``fc2(silu(fc1(x)) * fc3(x))``. It has no bias.

    The MLP uses the ``NF.mlp`` kernel. fc1 is the gate, fc3 is the up
    projection and fc2 is the down projection.

    Parallelism:
    - fc1 and fc3 are sharded on the intermediate dim (column parallel).
    - fc2 is sharded on the intermediate dim (row parallel), then all-reduced.
    """

    def __init__(
        self, hidden_size: int, intermediate_size: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        assert intermediate_size % self.world_size == 0, (
            f"Vision intermediate_size {intermediate_size} is not divisible by "
            f"the vision TP size {self.world_size}. Use a TP size that divides it."
        )
        self.intermediate_size_per_rank = intermediate_size // self.world_size

        # The weights are chunk-major: [num_chunks, H, I_chunk] for fc1 and fc3,
        # and [num_chunks, I_chunk, H] for fc2. At encoder TP=1, I = 4224 is too
        # large for one kernel call, so the MLP runs 2 calls of 2112 columns.
        self.num_chunks = vision_mlp_num_chunks(self.intermediate_size_per_rank)
        chunk = self.intermediate_size_per_rank // self.num_chunks

        self.fc1_weight = nn.Parameter(
            torch.empty(self.num_chunks, hidden_size, chunk, dtype=dtype)
        )
        self.fc3_weight = nn.Parameter(
            torch.empty(self.num_chunks, hidden_size, chunk, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.num_chunks, chunk, hidden_size, dtype=dtype)
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: TP sharding of the MLP weights, then the chunk split. <<<"""
        for param in (self.fc1_weight, self.fc3_weight):
            set_weight_loader(
                param,
                _chunk_major_loader(
                    sharding_weight_loader(
                        shard_dim=1,
                        shard_size=self.intermediate_size_per_rank,
                        num_shards=self.world_size,
                        is_storage_transposed=True,
                    ),
                    self.num_chunks,
                    split_dim=1,
                ),
            )
        set_weight_loader(
            self.fc2_weight,
            _chunk_major_loader(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.intermediate_size_per_rank,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
                self.num_chunks,
                split_dim=0,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the MLP to ``[num_blocks, block_size, hidden_size]``.

        The SwiGLU is independent for each intermediate column, and the down
        projection is a sum over the intermediate dim. Thus the sum of the chunk
        outputs is the full MLP output. Add the chunk outputs in FP32.
        """
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        if self.num_chunks == 1:
            output = NF.mlp(
                flat, self.fc1_weight[0], self.fc3_weight[0], self.fc2_weight[0]
            )
        else:
            output = None
            for c in range(self.num_chunks):
                part = NF.mlp(
                    flat, self.fc1_weight[c], self.fc3_weight[c], self.fc2_weight[c]
                ).float()
                output = part if output is None else output + part
            output = output.to(hidden_states.dtype)
        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output.view(shape)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class DotsVisionAttention(nn.Module):
    """Bidirectional vision attention with 2D RoPE and bounds masking.

    <-- MODEL-SPECIFIC: dots.ocr has no bias on QKV or on the output
    projection. HF applies RoPE in FP32 and casts the result to BF16.
    """

    def __init__(
        self, num_heads: int, head_dim: int, hidden_size: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.scale = head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group setup and head sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        assert num_heads % self.world_size == 0, (
            f"Vision num_heads {num_heads} is not divisible by the vision TP "
            f"size {self.world_size}. Use a TP size that divides it."
        )
        self.num_heads_per_rank = num_heads // self.world_size

        # The QKV weight is chunk-major: [num_chunks, H, width]. One chunk holds
        # Q|K|V when the fused width fits the kernel (encoder TP=2). Otherwise
        # Q, K and V are 3 chunks, and each gets one kernel call (encoder TP=1).
        qkv_size_per_rank = 3 * self.num_heads_per_rank * head_dim
        self.qkv_num_chunks = vision_qkv_num_chunks(qkv_size_per_rank)
        self.qkv_weight = nn.Parameter(
            torch.empty(
                self.qkv_num_chunks,
                hidden_size,
                qkv_size_per_rank // self.qkv_num_chunks,
                dtype=dtype,
            )
        )
        self.proj_weight = nn.Parameter(
            torch.empty(self.num_heads_per_rank * head_dim, hidden_size, dtype=dtype)
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: Interleaved head sharding of QKV, row sharding of O. <<<"""
        set_weight_loader(
            self.qkv_weight,
            _chunk_major_loader(
                vis_qkv_weight_loader(
                    self.num_heads_per_rank, self.head_dim, self.hidden_size
                ),
                self.qkv_num_chunks,
                split_dim=1,
            ),
        )
        set_weight_loader(
            self.proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_heads_per_rank * self.head_dim,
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
        """Apply attention to ``[num_blocks, block_size, hidden_size]``.

        ``cos`` and ``sin`` are ``[num_blocks, block_size, head_dim]`` FP32.
        ``bound_min`` and ``bound_max`` are ``[num_blocks, block_size, 1]``
        int32. Each query attends to the keys in ``[bound_min, bound_max)``.
        """
        num_blocks, block_size, _ = hidden_states.shape
        heads = self.num_heads_per_rank
        hidden_states = hidden_states.to(self.dtype)

        hd = heads * self.head_dim
        shape = (num_blocks, block_size, heads, self.head_dim)
        if self.qkv_num_chunks == 1:
            qkv = NF.qkv_proj(hidden=hidden_states, qkv_weights=self.qkv_weight[0])
            q = qkv[:, :, :hd].reshape(shape)
            k = qkv[:, :, hd : 2 * hd].reshape(shape)
            v = qkv[:, :, 2 * hd :].reshape(shape)
        else:
            q, k, v = [
                NF.qkv_proj(
                    hidden=hidden_states, qkv_weights=self.qkv_weight[c]
                ).reshape(shape)
                for c in range(3)
            ]

        # <-- MODEL-SPECIFIC: 2D RoPE (rotate_half) in FP32, as in HF dots.ocr
        cos_sq = cos.float().unsqueeze(2)
        sin_sq = sin.float().unsqueeze(2)
        qf = q.float()
        kf = k.float()
        q = (qf * cos_sq + _rotate_half(qf) * sin_sq).to(self.dtype)
        k = (kf * cos_sq + _rotate_half(kf) * sin_sq).to(self.dtype)

        # [nb, bs, h, d] -> [nb * h, bs, d]
        q = q.permute(0, 2, 1, 3).reshape(num_blocks * heads, block_size, self.head_dim)
        k = k.permute(0, 2, 1, 3).reshape(num_blocks * heads, block_size, self.head_dim)
        v = v.permute(0, 2, 1, 3).reshape(num_blocks * heads, block_size, self.head_dim)

        attn_bound_min = bound_min.repeat_interleave(heads, dim=0)
        attn_bound_max = bound_max.repeat_interleave(heads, dim=0)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=attn_bound_min,
            bound_max=attn_bound_max,
        )

        # [nb * h, bs, d] -> [nb, h, d, bs] for NF.o_proj
        attn_output = attn_output.view(
            num_blocks, heads, block_size, self.head_dim
        ).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)

        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Block, patch embedding and merger
# ---------------------------------------------------------------------------


class DotsVisionBlock(nn.Module):
    """Pre-norm ViT block: ``x + attn(norm1(x))``, then ``x + mlp(norm2(x))``."""

    def __init__(self, config: DotsVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.norm1 = DotsVisionRMSNorm(config.embed_dim, config.rms_norm_eps, dtype)
        self.norm2 = DotsVisionRMSNorm(config.embed_dim, config.rms_norm_eps, dtype)
        self.attn = DotsVisionAttention(
            config.num_attention_heads, config.head_dim, config.embed_dim, dtype
        )
        self.mlp = DotsVisionMLP(config.embed_dim, config.intermediate_size, dtype)

    def forward(self, hidden_states, cos, sin, bound_min, bound_max):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cos, sin, bound_min, bound_max
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class DotsVisionPatchEmbed(nn.Module):
    """Patch embedding: Conv2d with a stride equal to the kernel, then RMSNorm.

    The convolution has no overlap, so it is the same as one matmul of the
    flattened ``[C * P * P]`` patch with the flattened weight. HF takes the
    first temporal slice. dots.ocr has ``temporal_patch_size == 1``.
    """

    def __init__(self, config: DotsVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        self.proj = nn.Conv2d(
            config.num_channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
            dtype=dtype,
        )
        self.norm = DotsVisionRMSNorm(config.embed_dim, config.rms_norm_eps, dtype)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Map ``[nb, bs, C * T * P * P]`` to ``[nb, bs, embed_dim]``."""
        cfg = self.config
        num_blocks, block_size, _ = pixel_values.shape
        x = pixel_values.to(self.proj.weight.dtype).reshape(
            num_blocks * block_size,
            cfg.num_channels,
            cfg.temporal_patch_size,
            cfg.patch_size * cfg.patch_size,
        )[:, :, 0]
        x = x.reshape(num_blocks * block_size, -1)
        weight = self.proj.weight.reshape(self.embed_dim, -1)
        x = F.linear(x, weight, self.proj.bias)
        return self.norm(x).view(num_blocks, block_size, self.embed_dim)


class DotsVisionPatchMerger(nn.Module):
    """Patch merger: LayerNorm, merge 2x2 patches, then Linear + GELU + Linear.

    Parallelism (same as ``Qwen3VLVisionPatchMerger``):
    - fc1 is column sharded with a bias shard.
    - fc2 is row sharded. The bias is added after the all-reduce.
    """

    def __init__(
        self,
        context_dim: int,
        out_dim: int,
        spatial_merge_size: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.merged_hidden_size = context_dim * self.spatial_merge_unit

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.merged_hidden_per_rank = self.merged_hidden_size // self.world_size

        # <-- MODEL-SPECIFIC: HF PatchMerger uses LayerNorm(eps=1e-6) on context_dim
        self.ln_q = nn.LayerNorm(context_dim, eps=1e-6, dtype=dtype)
        self.fc1_weight = nn.Parameter(
            torch.empty(
                self.merged_hidden_size, self.merged_hidden_per_rank, dtype=dtype
            )
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.merged_hidden_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.merged_hidden_per_rank, out_dim, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(out_dim, dtype=dtype))
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: TP sharding of the merger weights. <<<"""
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
        """Map ``[nb, bs, context_dim]`` to ``[nb, bs // merge_unit, out_dim]``."""
        num_blocks, block_size, _ = hidden_states.shape
        assert block_size % self.spatial_merge_unit == 0, (
            f"Vision block size {block_size} is not divisible by the spatial "
            f"merge unit {self.spatial_merge_unit}. Use a divisible block size."
        )
        x = self.ln_q(hidden_states).reshape(-1, self.merged_hidden_size)
        x = gelu(x @ self.fc1_weight + self.fc1_bias)
        x = x @ self.fc2_weight
        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(x)
        x = x + self.fc2_bias
        return x.view(num_blocks, block_size // self.spatial_merge_unit, -1)


# ---------------------------------------------------------------------------
# Vision model (top level)
# ---------------------------------------------------------------------------


class DotsVisionModel(nn.Module):
    """Complete dots.ocr vision encoder with the encoder cache write.

    Args:
        config: The dots.ocr vision config.
        dtype: Weight dtype. Default: torch.bfloat16.
    """

    def __init__(
        self, config: DotsVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config

        # >>> PARALLELISM: Vision DP group for block scatter/gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_embed = DotsVisionPatchEmbed(config, dtype)
        self.blocks = nn.ModuleList(
            [DotsVisionBlock(config, dtype) for _ in range(config.num_hidden_layers)]
        )
        self.post_trunk_norm = (
            DotsVisionRMSNorm(config.embed_dim, config.rms_norm_eps, dtype)
            if config.post_norm
            else None
        )
        self.merger = DotsVisionPatchMerger(
            context_dim=config.embed_dim,
            out_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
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
        """Encode the packed pixel blocks and write the result to the cache.

        Args:
            pixel_values: ``[num_blocks, block_size, patch_dim]``.
            cos: ``[num_blocks, block_size, head_dim]`` FP32.
            sin: ``[num_blocks, block_size, head_dim]`` FP32.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size, hidden]``.
            write_indices: ``[num_blocks * block_size // merge_unit]`` int64,
                the flat cache slot (``block_id * cache_block_size + row``) of
                each merged output row. Padding rows go to the scratch block.

        Returns:
            The updated ``encoder_cache_buffer``.
        """
        # >>> PARALLELISM: DP scatter. Each rank takes its slice of blocks. <<<
        if self.dp_size > 1:
            assert pixel_values.shape[0] % self.dp_size == 0, (
                f"Vision block count {pixel_values.shape[0]} is not divisible by "
                f"the vision DP size {self.dp_size}."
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

        # Pad the sequence dim to a multiple of _ATTN_SEQ_ALIGN. The pad rows
        # have bound_min == bound_max == 0, so they attend to nothing. Remove the
        # pad rows after the merger.
        real_block_size = pixel_values.shape[1]
        merge_unit = self.merger.spatial_merge_unit
        padded = -(-real_block_size // _ATTN_SEQ_ALIGN) * _ATTN_SEQ_ALIGN
        seq_pad = padded - real_block_size
        real_merged = real_block_size // merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))

        hidden_states = self.patch_embed(pixel_values)
        for block in self.blocks:
            hidden_states = block(hidden_states, cos, sin, bound_min, bound_max)
        if self.post_trunk_norm is not None:
            hidden_states = self.post_trunk_norm(hidden_states)

        merged = self.merger(hidden_states)
        if seq_pad > 0:
            merged = merged[:, :real_merged]
        # >>> PARALLELISM: DP gather. Combine the blocks of all DP ranks. <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        cache_block_size = encoder_cache_buffer.shape[1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            merged.reshape(-1, merged.shape[-1]).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(
        num_layers: int, prefix: str = VISION_CHECKPOINT_PREFIX
    ) -> dict:
        """Map each parameter name to its checkpoint key."""
        p = prefix
        mappings = {
            "patch_embed.proj.weight": f"{p}patch_embed.patchifier.proj.weight",
            "patch_embed.proj.bias": f"{p}patch_embed.patchifier.proj.bias",
            "patch_embed.norm.weight": f"{p}patch_embed.patchifier.norm.weight",
            "post_trunk_norm.weight": f"{p}post_trunk_norm.weight",
            "merger.ln_q.weight": f"{p}merger.ln_q.weight",
            "merger.ln_q.bias": f"{p}merger.ln_q.bias",
            "merger.fc1_weight": f"{p}merger.mlp.0.weight",
            "merger.fc1_bias": f"{p}merger.mlp.0.bias",
            "merger.fc2_weight": f"{p}merger.mlp.2.weight",
            "merger.fc2_bias": f"{p}merger.mlp.2.bias",
        }
        for i in range(num_layers):
            src = f"{p}blocks.{i}"
            dst = f"blocks.{i}"
            mappings[f"{dst}.attn.qkv_weight"] = f"{src}.attn.qkv.weight"
            mappings[f"{dst}.attn.proj_weight"] = f"{src}.attn.proj.weight"
            mappings[f"{dst}.mlp.fc1_weight"] = f"{src}.mlp.fc1.weight"
            mappings[f"{dst}.mlp.fc2_weight"] = f"{src}.mlp.fc2.weight"
            mappings[f"{dst}.mlp.fc3_weight"] = f"{src}.mlp.fc3.weight"
            mappings[f"{dst}.norm1.weight"] = f"{src}.norm1.weight"
            mappings[f"{dst}.norm2.weight"] = f"{src}.norm2.weight"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str | torch.device = "cpu",
        *,
        cpu_mode: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision weights from the dots.ocr safetensors checkpoint.

        Every vision parameter must have a checkpoint key. A missing key stops
        the load.
        """
        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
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
        )
        missing = set(dict(self.named_parameters())) - set(result.state_dict)
        if missing:
            raise RuntimeError(
                f"dots.ocr vision weights are missing for {len(missing)} parameters "
                f"(for example {sorted(missing)[:5]}). Use the complete checkpoint."
            )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
