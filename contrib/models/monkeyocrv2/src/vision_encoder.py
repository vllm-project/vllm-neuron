# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MonkeyOCRv2 vision encoder (BF16).

Architecture: patch embedding (linear with bias, then RMSNorm), 12 pre-norm
ViT blocks, ``post_trunk_norm``, then the 2 x 2 patch merger.

- Each block is RMSNorm -> attention -> residual -> RMSNorm -> SwiGLU MLP ->
  residual. The attention and the MLP have no bias.
- The attention applies the 2D RoPE in FP32, as the checkpoint's code does.
- The merger is ``LayerNorm(eps=1e-6)`` -> group the 4 patches of each 2 x 2
  window -> ``fc1`` -> erf GELU -> ``fc2``, both linears with bias.

The block-packing layout, the vision data-parallel scatter and gather, the
attention sequence padding, the fused QKV loader and the encoder cache write
are adapted from ``vllm_neuron/model/qwen3_vl/vision_encoder_bf16.py`` and
``vllm_neuron/model/qwen3_vl/weight_loaders.py`` of vLLM Neuron 0.32.0.1.3.0.

All activations are ``[num_blocks, block_size, hidden]``. Each attention block
holds whole images, and the attention bounds keep each image to itself.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    MonkeyOCRv2 vision-specific.

PARALLELISM SHARDING:
  TP: attention heads, MLP intermediate and merger hidden are sharded over
      the vision TP group, which is separate from the text TP group.
  DP: the attention blocks of one call split over the vision DP group.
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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import MonkeyOCRv2VisionConfig

#: The packed-sequence attention kernel reads its bounds in tiles of 128 rows,
#: so the encoder pads each attention block to a multiple of 128 rows.
ATTN_SEQ_ALIGN = 128
#: LayerNorm epsilon of the merger, fixed in the checkpoint's code.
MERGER_LN_EPS = 1e-6
#: Checkpoint prefix of the vision tower.
HF_VISION_PREFIX = "vision_tower"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in plain torch operations, which Dynamo traces."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fused_qkv_weight_loader(
    num_heads_per_rank: int, head_dim: int, embed_dim: int
) -> SafetensorsWeightLoader:
    """Load this rank's heads of the fused ``qkv`` weight ``[3 * E, E]``.

    The checkpoint stacks all Q rows, then all K rows, then all V rows. Rank
    ``r`` takes rows ``[r * hd, (r + 1) * hd)`` of each part, with
    ``hd = num_heads_per_rank * head_dim``, and the result is transposed to
    the ``[E, 3 * hd]`` layout of ``NF.qkv_proj``.
    """
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        w = slices[0][:]
        parts = [
            w[i * embed_dim + rank * hd : i * embed_dim + (rank + 1) * hd]
            for i in range(3)
        ]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def patch_embed_weight_loader(embed_dim: int) -> SafetensorsWeightLoader:
    """Load the Conv2d weight ``[E, C, P, P]`` as a linear weight ``[C*P*P, E]``.

    The kernel size equals the stride, so the Conv2d is a linear projection of
    each flattened ``(C, P, P)`` patch.
    """

    def transform(slices, rank):
        return slices[0][:].reshape(embed_dim, -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


class MonkeyOCRv2VisionRMSNorm(nn.Module):
    """RMSNorm in the order of the checkpoint's code.

    The normalization runs in FP32, the result is cast to the input dtype, and
    then it is scaled by the weight.
    """

    def __init__(self, dim: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight


class MonkeyOCRv2VisionPatchEmbed(nn.Module):
    """Patch projection (the Conv2d as a linear, with bias) and RMSNorm.

    Input ``[num_blocks, block_size, C * P * P]``, output
    ``[num_blocks, block_size, embed_dim]``.
    """

    def __init__(self, config: MonkeyOCRv2VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.proj_weight = nn.Parameter(
            torch.empty(config.patch_dim, config.embed_dim, dtype=dtype)
        )
        self.proj_bias = nn.Parameter(torch.empty(config.embed_dim, dtype=dtype))
        self.norm = MonkeyOCRv2VisionRMSNorm(
            config.embed_dim, config.rms_norm_eps, dtype
        )
        set_weight_loader(self.proj_weight, patch_embed_weight_loader(config.embed_dim))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.to(self.proj_weight.dtype) @ self.proj_weight
        return self.norm(x + self.proj_bias)


class MonkeyOCRv2VisionMLP(nn.Module):
    """SwiGLU MLP without bias: ``fc2(silu(fc1(x)) * fc3(x))``.

    Parallelism: ``fc1`` and ``fc3`` are column-sharded, ``fc2`` is
    row-sharded and all-reduced.
    """

    def __init__(
        self, embed_dim: int, intermediate_size: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        # >>> PARALLELISM: Vision TP group and intermediate sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        per_rank = intermediate_size // self.world_size

        self.fc1_weight = nn.Parameter(torch.empty(embed_dim, per_rank, dtype=dtype))
        self.fc3_weight = nn.Parameter(torch.empty(embed_dim, per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(per_rank, embed_dim, dtype=dtype))

        column = sharding_weight_loader(
            shard_dim=1,
            shard_size=per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.fc1_weight, column)
        set_weight_loader(self.fc3_weight, column)
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: SwiGLU without bias.
        out = (F.silu(x @ self.fc1_weight) * (x @ self.fc3_weight)) @ self.fc2_weight
        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out


class MonkeyOCRv2VisionAttention(nn.Module):
    """Bidirectional attention without bias, with the FP32 2D RoPE.

    Parallelism: the heads are sharded over the vision TP ranks. The output
    projection is row-sharded and all-reduced.
    """

    def __init__(
        self, num_heads: int, head_dim: int, embed_dim: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group and head sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.num_heads_per_rank = num_heads // self.world_size
        local = self.num_heads_per_rank * head_dim

        self.qkv_weight = nn.Parameter(torch.empty(embed_dim, 3 * local, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(local, embed_dim, dtype=dtype))
        set_weight_loader(
            self.qkv_weight,
            fused_qkv_weight_loader(self.num_heads_per_rank, head_dim, embed_dim),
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Attention over ``[num_blocks, block_size, embed_dim]``.

        ``bound_min`` and ``bound_max`` are ``[num_blocks, block_size, 1]``
        int32: the inclusive and exclusive key bounds of each query row.
        """
        nb, bs, _ = hidden_states.shape
        hpr, d = self.num_heads_per_rank, self.head_dim
        hidden_states = hidden_states.to(self.dtype)

        qkv = NF.qkv_proj(hidden=hidden_states, qkv_weights=self.qkv_weight)
        local = hpr * d
        q = qkv[:, :, :local].reshape(nb, bs, hpr, d)
        k = qkv[:, :, local : 2 * local].reshape(nb, bs, hpr, d)
        v = qkv[:, :, 2 * local :].reshape(nb, bs, hpr, d)

        # <-- MODEL-SPECIFIC: the checkpoint applies the vision RoPE in FP32.
        cos = cos.float().unsqueeze(2)
        sin = sin.float().unsqueeze(2)
        qf, kf = q.float(), k.float()
        q = (qf * cos + _rotate_half(qf) * sin).to(self.dtype)
        k = (kf * cos + _rotate_half(kf) * sin).to(self.dtype)

        # [nb, bs, hpr, d] -> [nb * hpr, bs, d]
        q = q.permute(0, 2, 1, 3).reshape(nb * hpr, bs, d)
        k = k.permute(0, 2, 1, 3).reshape(nb * hpr, bs, d)
        v = v.permute(0, 2, 1, 3).reshape(nb * hpr, bs, d)

        attn = NF.flash_attention(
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

        # [nb * hpr, bs, d] -> [nb, hpr, d, bs]
        attn = attn.view(nb, hpr, bs, d).permute(0, 1, 3, 2)
        out = NF.o_proj(attn, self.proj_weight)
        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out


class MonkeyOCRv2VisionBlock(nn.Module):
    """Pre-norm block: ``x + attn(norm1(x))``, then ``x + mlp(norm2(x))``."""

    def __init__(self, config: MonkeyOCRv2VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        e, eps = config.embed_dim, config.rms_norm_eps
        self.norm1 = MonkeyOCRv2VisionRMSNorm(e, eps, dtype)
        self.norm2 = MonkeyOCRv2VisionRMSNorm(e, eps, dtype)
        self.attn = MonkeyOCRv2VisionAttention(
            config.num_attention_heads, config.head_dim, e, dtype
        )
        self.mlp = MonkeyOCRv2VisionMLP(e, config.intermediate_size, dtype)

    def forward(self, x, cos, sin, bound_min, bound_max):
        x = x + self.attn(self.norm1(x), cos, sin, bound_min, bound_max)
        return x + self.mlp(self.norm2(x))


class MonkeyOCRv2VisionPatchMerger(nn.Module):
    """``LayerNorm`` -> group each 2 x 2 window -> ``fc1`` -> GELU -> ``fc2``.

    Parallelism: ``fc1`` is column-sharded, ``fc2`` is row-sharded and
    all-reduced. The ``fc2`` bias is added after the all-reduce.
    """

    def __init__(
        self,
        embed_dim: int,
        out_dim: int,
        spatial_merge_size: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.spatial_merge_unit = spatial_merge_size**2
        self.merged_hidden_size = embed_dim * self.spatial_merge_unit

        # >>> PARALLELISM: Vision TP group and hidden sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        per_rank = self.merged_hidden_size // self.world_size

        self.norm = nn.LayerNorm(embed_dim, eps=MERGER_LN_EPS, dtype=dtype)
        self.fc1_weight = nn.Parameter(
            torch.empty(self.merged_hidden_size, per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(per_rank, out_dim, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(out_dim, dtype=dtype))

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
        nb, bs, _ = hidden_states.shape
        x = self.norm(hidden_states).reshape(-1, self.merged_hidden_size)
        x = gelu(x @ self.fc1_weight + self.fc1_bias) @ self.fc2_weight
        # >>> PARALLELISM: All-reduce across the vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(x)
        x = x + self.fc2_bias
        return x.view(nb, bs // self.spatial_merge_unit, -1)


class MonkeyOCRv2VisionModel(nn.Module):
    """MonkeyOCRv2 vision tower that writes its output into the encoder cache.

    Args:
        config: The vision config.
        dtype: The weight dtype.
    """

    def __init__(
        self, config: MonkeyOCRv2VisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config

        # >>> PARALLELISM: Vision DP group for the block scatter and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_embed = MonkeyOCRv2VisionPatchEmbed(config, dtype)
        self.blocks = nn.ModuleList(
            [
                MonkeyOCRv2VisionBlock(config, dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_trunk_norm = MonkeyOCRv2VisionRMSNorm(
            config.embed_dim, config.rms_norm_eps, dtype
        )
        self.merger = MonkeyOCRv2VisionPatchMerger(
            embed_dim=config.embed_dim,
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
        """Encode the packed images and write the tokens into the cache.

        All shapes are static for a bucket. Padding rows have zero pixels and
        empty bounds.

        Args:
            pixel_values: ``[num_blocks, block_size, patch_dim]``.
            cos: ``[num_blocks, block_size, head_dim]`` FP32.
            sin: ``[num_blocks, block_size, head_dim]`` FP32.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                hidden_size]``, written in place.
            write_indices: ``[num_blocks * block_size / 4]`` int64, the flat
                cache slot of each merged row. Padding rows map to the scratch
                block.

        Returns:
            The updated ``encoder_cache_buffer``.
        """
        # >>> PARALLELISM: DP scatter, each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            per_rank = pixel_values.shape[0] // self.dp_size
            offset = self.dp_group.rank_in_group_tensor.to(torch.int64) * per_rank
            idx = (
                torch.arange(per_rank, device=pixel_values.device, dtype=torch.int64)
                + offset
            )
            pixel_values = pixel_values.index_select(0, idx)
            cos = cos.index_select(0, idx)
            sin = sin.index_select(0, idx)
            bound_min = bound_min.index_select(0, idx)
            bound_max = bound_max.index_select(0, idx)

        # Pad each attention block to a multiple of ATTN_SEQ_ALIGN rows. The
        # pad rows have empty bounds and sit past every image, so no real row
        # attends to them. Their merged rows are dropped before the cache write.
        real_block_size = pixel_values.shape[1]
        seq_pad = -real_block_size % ATTN_SEQ_ALIGN
        real_merged = real_block_size // self.merger.spatial_merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))

        x = self.patch_embed(pixel_values)
        for block in self.blocks:
            x = block(x, cos, sin, bound_min, bound_max)
        merged = self.merger(self.post_trunk_norm(x))  # [nb, merged_bs, D]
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
    def build_weight_mappings(depth: int) -> dict[str, str]:
        """Return the parameter name to checkpoint key mappings.

        Example:
            >>> MonkeyOCRv2VisionModel.build_weight_mappings(12)["merger.fc2_weight"]
            'vision_tower.merger.mlp.2.weight'
        """
        p = HF_VISION_PREFIX
        mappings = {
            "patch_embed.proj_weight": f"{p}.patch_embed.patchifier.proj.weight",
            "patch_embed.proj_bias": f"{p}.patch_embed.patchifier.proj.bias",
            "patch_embed.norm.weight": f"{p}.patch_embed.patchifier.norm.weight",
            "post_trunk_norm.weight": f"{p}.post_trunk_norm.weight",
            "merger.norm.weight": f"{p}.merger.ln_q.weight",
            "merger.norm.bias": f"{p}.merger.ln_q.bias",
            "merger.fc1_weight": f"{p}.merger.mlp.0.weight",
            "merger.fc1_bias": f"{p}.merger.mlp.0.bias",
            "merger.fc2_weight": f"{p}.merger.mlp.2.weight",
            "merger.fc2_bias": f"{p}.merger.mlp.2.bias",
        }
        for i in range(depth):
            ckpt, ours = f"{p}.blocks.{i}", f"blocks.{i}"
            mappings[f"{ours}.norm1.weight"] = f"{ckpt}.norm1.weight"
            mappings[f"{ours}.norm2.weight"] = f"{ckpt}.norm2.weight"
            mappings[f"{ours}.attn.qkv_weight"] = f"{ckpt}.attn.qkv.weight"
            mappings[f"{ours}.attn.proj_weight"] = f"{ckpt}.attn.proj.weight"
            for fc in ("fc1", "fc2", "fc3"):
                mappings[f"{ours}.mlp.{fc}_weight"] = f"{ckpt}.mlp.{fc}.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: str = "cpu", cache_dir: str | None = None
    ) -> None:
        """Load this rank's vision weights from the safetensors checkpoint.

        The shards follow the vision TP group, not the text TP group. Every
        parameter must have a checkpoint tensor.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state_dict = checkpoint.load_sharded(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=self.build_weight_mappings(self.config.num_hidden_layers),
            device=device,
        ).state_dict
        params = dict(self.named_parameters())
        state_dict = {k: v.to(params[k].dtype) for k, v in state_dict.items()}
        self.load_state_dict(state_dict, strict=True, assign=True)
