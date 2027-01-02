# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""H2OVL-Mississippi vision encoder (InternViT-300M + MLP projector).

Pipeline for each 448x448 tile::

    unfolded patches [1024, 588] -> patch matmul -> cat CLS -> + pos embed
    -> 24 x InternViT layer -> drop CLS -> pixel shuffle (0.5, v2)
    -> mlp1 (LayerNorm, Linear, GELU, Linear) -> [256, text_hidden]

The tensors flow as 3D ``[num_tiles, seq, hidden]``. One tile is one encoder
attention block. The encoder writes the 256 tokens of each tile into the
on-device encoder cache with ``index_put_``, at the flat cache rows
(``block_id * block_size + offset``) that the model gives.

Comment markers:
  # >>> PARALLELISM: ... <<<   The sharding and the collectives.
  # <-- MODEL-SPECIFIC: ...    InternViT-specific choices.

Sharding:
  TP: Attention heads, MLP intermediate dim and mlp1 intermediate dim are
      sharded on the encoder TP group.
  DP: Tiles are split across the encoder DP group. An all-gather on dim 0
      collects the outputs before the cache write.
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
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import H2OVLChatConfig
from .weight_loaders import (
    flatten_leading_loader,
    patch_embedding_weight_loader,
    vis_qkv_bias_loader,
    vis_qkv_weight_loader,
)

# The sequence-packed attention kernel reads the bounds in tiles of this size.
# The attention sequence length must be a multiple of it. The encoder pads the
# 1025-token tile sequence (CLS + 1024 patches) to the next multiple.
ATTN_SEQ_ALIGN = 128


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU that torch.compile can trace on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def padded_tile_seq_len(num_patches: int) -> int:
    """Return the attention sequence length for one tile (CLS + patches, aligned).

    Example:
        >>> padded_tile_seq_len(1024)
        1152
    """
    return math.ceil((num_patches + 1) / ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN


def pixel_shuffle_v2(x: torch.Tensor, merge_size: int) -> torch.Tensor:
    """InternVL pixel shuffle (ps_version v2) on ``[n, side * side, c]`` tokens.

    Args:
        x: ``[n, side * side, c]`` patch features in row-major order.
        merge_size: Patches that merge along each axis (2 for ratio 0.5).

    Returns:
        ``[n, (side // merge_size) ** 2, c * merge_size ** 2]``.

    Example:
        >>> pixel_shuffle_v2(torch.zeros(1, 1024, 8), 2).shape
        torch.Size([1, 256, 32])
    """
    n, tokens, c = x.shape
    side = int(math.isqrt(tokens))
    m = merge_size
    x = x.reshape(n, side, side // m, c * m)
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.reshape(n, side // m, side // m, c * m * m)
    x = x.permute(0, 2, 1, 3).contiguous()
    return x.reshape(n, (side // m) ** 2, c * m * m)


def unfold_pixel_values(pixel_values: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Unfold ``[n, C, H, W]`` tiles into ``[n, num_patches, C * P * P]`` patches.

    The patch order is row-major. The feature order is (c, kh, kw). This order
    matches the Conv2d weight of the patch embedding.

    Example:
        >>> unfold_pixel_values(torch.zeros(2, 3, 448, 448), 14).shape
        torch.Size([2, 1024, 588])
    """
    n, c, h, w = pixel_values.shape
    gh, gw = h // patch_size, w // patch_size
    x = pixel_values.reshape(n, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(n, gh * gw, c * patch_size * patch_size)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class H2OVLVisionAttention(nn.Module):
    """InternViT bidirectional self-attention with fused QKV (with bias).

    Parallelism:
    - The QKV weight is sharded per head with vis_qkv_weight_loader.
    - The proj weight is sharded on the input dim. An all-reduce follows.
    """

    def __init__(self, num_heads: int, hidden_size: int, dtype: torch.dtype):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        self.scale = self.head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision num_heads {num_heads} does not divide by the encoder "
                f"tp_size {self.world_size}. Use an encoder tp_size that divides "
                f"{num_heads}."
            )
        self.num_heads_per_rank = num_heads // self.world_size

        qkv_per_rank = 3 * self.num_heads_per_rank * self.head_dim
        self.qkv_weight = nn.Parameter(
            torch.empty(hidden_size, qkv_per_rank, dtype=dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(qkv_per_rank, dtype=dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(
                self.num_heads_per_rank * self.head_dim, hidden_size, dtype=dtype
            )
        )
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.qkv_weight,
            vis_qkv_weight_loader(self.num_heads_per_rank, self.head_dim, hidden_size),
        )
        set_weight_loader(
            self.qkv_bias,
            vis_qkv_bias_loader(self.num_heads_per_rank, self.head_dim, hidden_size),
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
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Run attention on ``[num_tiles, S, H]`` with per-row key bounds."""
        num_tiles, seq, _ = hidden_states.shape
        nh = self.num_heads_per_rank
        hd = self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype),
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        width = nh * hd
        q = qkv[:, :, :width]
        k = qkv[:, :, width : 2 * width]
        v = qkv[:, :, 2 * width :]

        # [T, S, nh * hd] -> [T * nh, S, hd]
        q = q.view(num_tiles, seq, nh, hd).permute(0, 2, 1, 3).reshape(-1, seq, hd)
        k = k.view(num_tiles, seq, nh, hd).permute(0, 2, 1, 3).reshape(-1, seq, hd)
        v = v.view(num_tiles, seq, nh, hd).permute(0, 2, 1, 3).reshape(-1, seq, hd)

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

        # [T * nh, S, hd] -> [T, nh, hd, S] for NF.o_proj
        attn_output = attn_output.view(num_tiles, nh, seq, hd).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)

        # >>> PARALLELISM: All-reduce across encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


# ---------------------------------------------------------------------------
# MLP (ViT layer MLP and the mlp1 projector share this shape)
# ---------------------------------------------------------------------------


class H2OVLVisionMLP(nn.Module):
    """Two-layer GELU MLP: ``fc1 -> GELU -> fc2``, with bias.

    Parallelism: fc1 is column-sharded and fc2 is row-sharded on the encoder TP
    group. An all-reduce follows fc2. The fc2 bias is added after the reduce.

    Kernels: the square ViT layer MLP (``in_features == out_features``) uses
    ``NF.mlp`` with ``skip_gate`` and exact GELU. The kernel adds the fc1 bias
    before the activation. The mlp1 projector (4096 -> 2560 -> 2560) is not
    square. The nkilib MLP layout needs ``up_w [H, I]`` and ``down_w [I, H]``,
    so mlp1 keeps the torch path.
    """

    def __init__(
        self,
        in_features: int,
        intermediate_size: int,
        out_features: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        # >>> PARALLELISM: Encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Vision MLP size {intermediate_size} does not divide by the "
                f"encoder tp_size {self.world_size}. Use another encoder tp_size."
            )
        self.intermediate_per_rank = intermediate_size // self.world_size
        # <-- MODEL-SPECIFIC: only a square MLP fits the NF.mlp weight layout.
        self.use_nf_mlp = in_features == out_features

        self.fc1_weight = nn.Parameter(
            torch.empty(in_features, self.intermediate_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.intermediate_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(self.intermediate_per_rank, out_features, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(out_features, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_nf_mlp:
            # The kernel ignores gate_w when skip_gate is True. The eligibility
            # check reads the intermediate size from gate_w, so pass fc1_weight.
            shape = hidden_states.shape
            output = NF.mlp(
                hidden_states.reshape(-1, shape[-1]),
                gate_w=self.fc1_weight,
                up_w=self.fc1_weight,
                down_w=self.fc2_weight,
                skip_gate=True,
                act_fn=ActFnType.GELU,  # <-- MODEL-SPECIFIC: exact GELU
                up_b=self.fc1_bias.unsqueeze(0),
            ).reshape(*shape[:-1], -1)
        else:
            output = hidden_states @ self.fc1_weight + self.fc1_bias
            output = gelu(output)  # <-- MODEL-SPECIFIC: exact GELU
            output = output @ self.fc2_weight
        # >>> PARALLELISM: All-reduce across encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


# ---------------------------------------------------------------------------
# Encoder layer
# ---------------------------------------------------------------------------


class H2OVLVisionLayer(nn.Module):
    """InternViT layer with layer scale.

    ``h = h + attn(norm1(h)) * ls1`` then ``h = h + mlp(norm2(h)) * ls2``.
    """

    def __init__(self, vision_config, dtype: torch.dtype):
        super().__init__()
        hidden = vision_config.hidden_size
        eps = vision_config.layer_norm_eps
        self.norm1 = nn.LayerNorm(hidden, eps=eps, dtype=dtype)
        self.norm2 = nn.LayerNorm(hidden, eps=eps, dtype=dtype)
        self.attn = H2OVLVisionAttention(
            vision_config.num_attention_heads, hidden, dtype
        )
        self.mlp = H2OVLVisionMLP(
            hidden, vision_config.intermediate_size, hidden, dtype
        )
        self.ls1 = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.ls2 = nn.Parameter(torch.empty(hidden, dtype=dtype))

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
# Vision model (top level)
# ---------------------------------------------------------------------------


class H2OVLVisionModel(nn.Module):
    """InternViT encoder plus the mlp1 projector, with an encoder-cache write.

    Args:
        config: The top-level H2OVLChatConfig.
        dtype: Weight dtype. Default: torch.bfloat16.
    """

    def __init__(self, config: H2OVLChatConfig, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.config = config
        vc = config.vision_config
        self.vision_config = vc
        self.dtype = dtype
        self.num_patches = vc.num_patches
        self.merge_size = config.merge_size
        self.tile_seq_len = padded_tile_seq_len(vc.num_patches)

        # >>> PARALLELISM: Encoder DP group for the tile split and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        hidden = vc.hidden_size
        self.patch_weight = nn.Parameter(torch.empty(vc.patch_dim, hidden, dtype=dtype))
        self.patch_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(vc.num_patches + 1, hidden, dtype=dtype)
        )
        set_weight_loader(self.patch_weight, patch_embedding_weight_loader())
        set_weight_loader(self.class_embedding, flatten_leading_loader((hidden,)))
        set_weight_loader(
            self.position_embedding,
            flatten_leading_loader((vc.num_patches + 1, hidden)),
        )

        self.layers = nn.ModuleList(
            [H2OVLVisionLayer(vc, dtype) for _ in range(vc.num_hidden_layers)]
        )

        # <-- MODEL-SPECIFIC: mlp1 projector. nn.LayerNorm default eps is 1e-5.
        merged_hidden = hidden * config.merge_factor
        text_hidden = config.text_config.hidden_size
        self.mlp1_norm = nn.LayerNorm(merged_hidden, eps=1e-5, dtype=dtype)
        self.mlp1 = H2OVLVisionMLP(merged_hidden, text_hidden, text_hidden, dtype)

    def forward(
        self,
        pixel_values: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode tiles and write the tokens of each tile into the encoder cache.

        All shapes are static for one bucket.

        Args:
            pixel_values: ``[num_tiles, num_patches, patch_dim]`` unfolded patches.
            bound_min: ``[num_tiles, tile_seq_len, 1]`` int32, inclusive key bound.
            bound_max: ``[num_tiles, tile_seq_len, 1]`` int32, exclusive key bound.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                text_hidden]``.
            write_indices: ``[num_tiles * tokens_per_tile]`` int64 flat cache
                row (``block_id * cache_block_size + offset``) of each output
                token, in tile order.

        Returns:
            The updated encoder_cache_buffer (the same tensor).
        """
        # >>> PARALLELISM: DP split. Each rank encodes its slice of tiles. <<<
        if self.dp_size > 1:
            tiles_per_rank = pixel_values.shape[0] // self.dp_size
            offset = self.dp_group.rank_in_group_tensor.to(torch.int64) * tiles_per_rank
            dp_indices = (
                torch.arange(
                    tiles_per_rank, device=pixel_values.device, dtype=torch.int64
                )
                + offset
            )
            pixel_values = pixel_values.index_select(0, dp_indices)
            bound_min = bound_min.index_select(0, dp_indices)
            bound_max = bound_max.index_select(0, dp_indices)

        num_tiles = pixel_values.shape[0]
        hidden = self.vision_config.hidden_size

        # Step 1: Patch embedding (Conv2d with stride == kernel, as one matmul)
        x = pixel_values.to(self.dtype) @ self.patch_weight + self.patch_bias
        cls = self.class_embedding.view(1, 1, hidden).expand(num_tiles, 1, hidden)
        x = torch.cat([cls, x], dim=1)
        x = x + self.position_embedding.unsqueeze(0)

        # Step 2: Pad the sequence for the attention kernel. The bounds keep the
        # pad keys out of every query row.
        seq_pad = self.tile_seq_len - x.shape[1]
        if seq_pad > 0:
            x = F.pad(x, (0, 0, 0, seq_pad))

        # Step 3: Transformer layers
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)

        # Step 4: Drop CLS and pad rows, pixel shuffle, mlp1
        x = x[:, 1 : 1 + self.num_patches]
        x = pixel_shuffle_v2(x, self.merge_size)
        x = self.mlp1(self.mlp1_norm(x))

        # >>> PARALLELISM: DP gather of the tile outputs <<<
        if self.dp_size > 1:
            x = self.dp_group.all_gather(x, dim=0)

        cache_block_size = encoder_cache_buffer.shape[1]
        text_hidden = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            x.reshape(-1, text_hidden).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str]:
        """Map each parameter name (relative to this module) to a checkpoint key.

        Example:
            >>> H2OVLVisionModel.build_weight_mappings(1)["layers.0.ls1"]
            'vision_model.encoder.layers.0.ls1'
        """
        emb = "vision_model.embeddings"
        mappings = {
            "patch_weight": f"{emb}.patch_embedding.weight",
            "patch_bias": f"{emb}.patch_embedding.bias",
            "class_embedding": f"{emb}.class_embedding",
            "position_embedding": f"{emb}.position_embedding",
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            ckpt = f"vision_model.encoder.layers.{i}"
            mappings.update(
                {
                    f"{ours}.attn.qkv_weight": f"{ckpt}.attn.qkv.weight",
                    f"{ours}.attn.qkv_bias": f"{ckpt}.attn.qkv.bias",
                    f"{ours}.attn.proj_weight": f"{ckpt}.attn.proj.weight",
                    f"{ours}.attn.proj_bias": f"{ckpt}.attn.proj.bias",
                    f"{ours}.mlp.fc1_weight": f"{ckpt}.mlp.fc1.weight",
                    f"{ours}.mlp.fc1_bias": f"{ckpt}.mlp.fc1.bias",
                    f"{ours}.mlp.fc2_weight": f"{ckpt}.mlp.fc2.weight",
                    f"{ours}.mlp.fc2_bias": f"{ckpt}.mlp.fc2.bias",
                    f"{ours}.norm1.weight": f"{ckpt}.norm1.weight",
                    f"{ours}.norm1.bias": f"{ckpt}.norm1.bias",
                    f"{ours}.norm2.weight": f"{ckpt}.norm2.weight",
                    f"{ours}.norm2.bias": f"{ckpt}.norm2.bias",
                    f"{ours}.ls1": f"{ckpt}.ls1",
                    f"{ours}.ls2": f"{ckpt}.ls2",
                }
            )
        mappings.update(
            {
                "mlp1_norm.weight": "mlp1.0.weight",
                "mlp1_norm.bias": "mlp1.0.bias",
                "mlp1.fc1_weight": "mlp1.1.weight",
                "mlp1.fc1_bias": "mlp1.1.bias",
                "mlp1.fc2_weight": "mlp1.3.weight",
                "mlp1.fc2_bias": "mlp1.3.bias",
            }
        )
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
    ) -> None:
        """Load the vision weights from an HF safetensors checkpoint.

        Every parameter must be in the checkpoint (strict load).
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.vision_config.num_hidden_layers)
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
        for name, tensor in sd.items():
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=False, assign=True)
