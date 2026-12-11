# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-NeXT-Video vision encoder (BF16).

The encoder runs the CLIP ViT-L/14-336 vision tower, the 2x2 spatial average
pool and the two-layer projector, then writes the projected frame features
into the on-device encoder cache.

Pipeline for one frame (one encoder attention block):

    pixels [576, 588] -> patch matmul -> prepend CLS -> + position embedding
    -> pre_layrnorm -> CLIP layers 0 .. N-2 -> drop CLS -> 2x2 average pool
    -> linear_1 -> GELU -> linear_2 -> encoder cache rows [144, text_hidden]

The feature layer is ``vision_feature_layer = -2``, so the encoder runs every
CLIP layer but the last, and it does not apply ``post_layernorm``. The model
loads the last layer and ``post_layernorm`` so that the weight set stays
complete. HF runs the last layer and drops its output.

Parallelism: TP on the encoder TP group. The attention heads and the MLP
intermediate dimension are sharded. The patch embedding, the layer norms and
the projector are replicated.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Specific to LLaVA-NeXT-Video.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import LlavaNextVideoVisionConfig

# The flash attention kernel reads its bounds in tiles of 128 rows, so the
# attention sequence length must be a multiple of 128. One frame has 577 rows
# (576 patches and CLS), so the encoder pads each block to 640 rows.
ATTN_SEQ_ALIGN = 128

HF_VISION_PREFIX = "vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "multi_modal_projector"


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU (erf form), the ``gelu`` of the projector.

    libtorch_neuronx_lite replaces ``F.gelu`` with a C extension that Dynamo
    cannot trace, so this function writes the erf form.
    """
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    """CLIP quick GELU: ``x * sigmoid(1.702 * x)``."""
    return x * torch.sigmoid(1.702 * x)


# ---------------------------------------------------------------------------
# Weight loaders
# ---------------------------------------------------------------------------


def transposed_loader() -> SafetensorsWeightLoader:
    """Load a replicated ``[out, in]`` linear weight as ``[in, out]``."""
    return SafetensorsWeightLoader(transform=lambda s, rank: s[0][:].T.contiguous())


def vis_qkv_weight_loader(heads_per_rank: int, head_dim: int):
    """Fuse the Q, K and V weights of one CLIP layer and shard them by head.

    Each checkpoint tensor is ``[H, H]`` (``[out, in]``). Rank ``r`` takes the
    rows ``[r * hd, (r + 1) * hd)`` of each one, with ``hd = heads_per_rank *
    head_dim``. The result is transposed to ``[H, 3 * hd]`` for ``NF.qkv_proj``.
    """
    hd = heads_per_rank * head_dim

    def transform(slices, rank):
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]
        return torch.cat(parts, dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def vis_qkv_bias_loader(heads_per_rank: int, head_dim: int):
    """Fuse the Q, K and V biases of one CLIP layer and shard them by head."""
    hd = heads_per_rank * head_dim

    def transform(slices, rank):
        return torch.cat([s[rank * hd : (rank + 1) * hd] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class LlavaNextVideoVisionMLP(nn.Module):
    """CLIP MLP ``fc1 -> quick GELU -> fc2`` with the intermediate dim sharded.

    On Neuron the MLP runs the nkilib MLP kernel (``NF.mlp``) with
    ``skip_gate=True`` and ``ActFnType.Swish``. The kernel computes Swish as
    ``x * sigmoid(1.702 * x)``, the CLIP quick GELU, and applies it to the up
    projection (fc1). The torch fallback of ``NF.mlp`` maps ``Swish`` to SiLU,
    so where the kernel cannot run (CPU mode, NKI kernels turned off) this
    module runs its own torch path with quick GELU.

    The CLIP shapes always pass the tiling checks of the kernel: the hidden
    size is a multiple of 128 and the per-rank intermediate size is at most
    4096 (checked in ``__init__``). ``can_run_kernel`` therefore gives the
    same choice as ``NF.mlp``.

    >>> PARALLELISM: fc1 is sharded on the output dim, fc2 on the input dim.
    The fc2 partial sums are all-reduced, then the fc2 bias is added once. <<<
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
                f"The vision intermediate size {intermediate_size} does not divide "
                f"by the encoder TP size {self.world_size}. Use a different tp_size."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        if hidden_size % 128 != 0 or self.intermediate_size_per_rank > 4096:
            raise ValueError(
                f"The vision MLP shape (hidden {hidden_size}, intermediate "
                f"{self.intermediate_size_per_rank} per rank) is outside the "
                "shapes that this module implements: a hidden size that divides "
                "by 128 and at most 4096 intermediate rows per rank."
            )
        isr = self.intermediate_size_per_rank

        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, isr, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(isr, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(isr, hidden_size, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=isr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=isr, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=isr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lead_shape = hidden_states.shape[:-1]
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        if can_run_kernel(x):
            # <-- MODEL-SPECIFIC: the kernel reads only up_w with skip_gate.
            output = NF.mlp(
                x,
                gate_w=self.fc1_weight,
                up_w=self.fc1_weight,
                down_w=self.fc2_weight,
                skip_gate=True,
                act_fn=ActFnType.Swish,
                up_b=self.fc1_bias.unsqueeze(0),
            )
        else:
            up = quick_gelu(x @ self.fc1_weight + self.fc1_bias)
            output = up @ self.fc2_weight
        output = output.view(*lead_shape, output.shape[-1])

        # >>> PARALLELISM: all-reduce across the encoder TP ranks, then the
        # replicated bias, so that the bias is added once. <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class LlavaNextVideoVisionAttention(nn.Module):
    """CLIP bidirectional self-attention with per-block key bounds.

    The fused QKV projection, the flash attention and the output projection
    use the NKI kernels through ``NF``. CLIP has no RoPE: the position
    embedding is added before the first layer.

    >>> PARALLELISM: the heads are sharded across the encoder TP group. The
    output projection is sharded on its input dim and all-reduced. <<<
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
                f"The {num_heads} vision heads do not divide by the encoder TP "
                f"size {self.world_size}. Use a different tp_size."
            )
        self.num_heads_per_rank = num_heads // self.world_size

        hd = self.num_heads_per_rank * head_dim
        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * hd, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.qkv_weight, vis_qkv_weight_loader(self.num_heads_per_rank, head_dim)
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
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Run attention on ``[num_blocks, block_size, hidden]``.

        ``bound_min`` and ``bound_max`` are ``[num_blocks, block_size, 1]``
        int32. Query row ``i`` attends to the key rows ``[bound_min, bound_max)``.
        """
        num_blocks, block_size, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)
        hpr = self.num_heads_per_rank

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        hd = hpr * self.head_dim
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        def _heads(x):
            # [nb, S, hpr * D] -> [nb * hpr, S, D]
            return (
                x.view(num_blocks, block_size, hpr, self.head_dim)
                .permute(0, 2, 1, 3)
                .reshape(num_blocks * hpr, block_size, self.head_dim)
            )

        attn_output = NF.flash_attention(
            _heads(q),
            _heads(k),
            _heads(v),
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(hpr, dim=0),
            bound_max=bound_max.repeat_interleave(hpr, dim=0),
        )

        # [nb * hpr, S, D] -> [nb, hpr, D, S] for NF.o_proj
        attn_output = attn_output.view(
            num_blocks, hpr, block_size, self.head_dim
        ).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.proj_weight)  # [nb, S, H]

        # >>> PARALLELISM: all-reduce across the encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


# ---------------------------------------------------------------------------
# Encoder layer and projector
# ---------------------------------------------------------------------------


class LlavaNextVideoVisionLayer(nn.Module):
    """CLIP layer: LN1 -> attention -> residual -> LN2 -> MLP -> residual."""

    def __init__(
        self, config: LlavaNextVideoVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.self_attn = LlavaNextVideoVisionAttention(
            config.num_attention_heads, config.head_dim, config.hidden_size, dtype
        )
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.mlp = LlavaNextVideoVisionMLP(
            config.hidden_size, config.intermediate_size, dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), bound_min, bound_max
        )
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class LlavaNextVideoProjector(nn.Module):
    """Two-layer projector ``linear_1 -> GELU (erf) -> linear_2``. Replicated."""

    def __init__(
        self, vision_hidden: int, text_hidden: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.linear_1_weight = nn.Parameter(
            torch.empty(vision_hidden, text_hidden, dtype=dtype)
        )
        self.linear_1_bias = nn.Parameter(torch.empty(text_hidden, dtype=dtype))
        self.linear_2_weight = nn.Parameter(
            torch.empty(text_hidden, text_hidden, dtype=dtype)
        )
        self.linear_2_bias = nn.Parameter(torch.empty(text_hidden, dtype=dtype))
        set_weight_loader(self.linear_1_weight, transposed_loader())
        set_weight_loader(self.linear_2_weight, transposed_loader())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = gelu(x @ self.linear_1_weight + self.linear_1_bias)
        return x @ self.linear_2_weight + self.linear_2_bias


# ---------------------------------------------------------------------------
# Full encoder
# ---------------------------------------------------------------------------


def patchify_frames(frames: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert frames ``[N, C, S, S]`` to patch rows ``[N, P, C * p * p]``.

    The patch order is row-major over the patch grid, and the element order in
    a row is ``(c, kh, kw)``. This matches the HF Conv2d patch embedding with
    its weight reshaped to ``[hidden, C * p * p]``.

    Example:
        >>> patchify_frames(torch.zeros(2, 3, 336, 336), 14).shape
        torch.Size([2, 576, 588])
    """
    n, c, h, w = frames.shape
    gh, gw = h // patch_size, w // patch_size
    x = frames.reshape(n, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(n, gh * gw, c * patch_size * patch_size)


class LlavaNextVideoVisionModel(nn.Module):
    """CLIP vision tower, spatial pool and projector, with the cache write.

    Each encoder attention block holds one frame (576 patches). The forward
    writes the ``tokens_per_frame`` (144) projected rows of each block to the
    flat encoder cache rows that ``write_indices`` gives.
    """

    def __init__(
        self, config: LlavaNextVideoVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype

        # >>> PARALLELISM: the vision tower implements encoder TP only <<<
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
        )

        dp_group = get_neuron_encoder_dp_group()
        dp_size = dp_group.world_size if dp_group else 1
        if dp_size != 1:
            raise ValueError(
                f"Encoder data parallelism (dp_size={dp_size}) is not supported "
                "for LLaVA-NeXT-Video. Set tp_size in encoder_neuron_config to the "
                "text tensor parallel size."
            )

        hidden = config.hidden_size
        self.num_patches = config.num_patches
        self.num_layers_used = config.num_encoder_layers_used

        # <-- MODEL-SPECIFIC: CLIP embeddings (replicated, no patch bias)
        self.patch_weight = nn.Parameter(
            torch.empty(config.patch_dim, hidden, dtype=dtype)
        )
        self.class_embedding = nn.Parameter(torch.empty(hidden, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(self.num_patches + 1, hidden, dtype=dtype)
        )
        set_weight_loader(
            self.patch_weight,
            SafetensorsWeightLoader(
                transform=lambda s, rank: s[0][:].reshape(hidden, -1).T.contiguous()
            ),
        )
        self.pre_layrnorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                LlavaNextVideoVisionLayer(config, dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        # Loaded for a complete weight set. Feature layer -2 does not use it.
        self.post_layernorm = nn.LayerNorm(
            hidden, eps=config.layer_norm_eps, dtype=dtype
        )
        self.projector = LlavaNextVideoProjector(hidden, config.text_hidden_size, dtype)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return the projected features ``[num_blocks, tokens_per_frame, text_hidden]``.

        Args:
            pixel_values: ``[num_blocks, num_patches, patch_dim]``, one frame
                for each block, from :func:`patchify_frames`.
        """
        cfg = self.config
        num_blocks = pixel_values.shape[0]
        pixel_values = pixel_values.to(self.dtype)

        # Step 1: patch embedding, CLS token and position embedding.
        patches = pixel_values @ self.patch_weight  # [nb, P, H]
        cls = self.class_embedding.view(1, 1, -1).expand(num_blocks, 1, -1)
        hidden_states = torch.cat([cls.to(patches.dtype), patches], dim=1)
        hidden_states = hidden_states + self.position_embedding.unsqueeze(0)
        hidden_states = self.pre_layrnorm(hidden_states)

        # Step 2: pad the sequence to the attention alignment. A pad row
        # attends to no row, and no real row attends to a pad row.
        real_len = hidden_states.shape[1]
        padded_len = -(-real_len // ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN
        if padded_len > real_len:
            hidden_states = F.pad(hidden_states, (0, 0, 0, padded_len - real_len))
        rows = torch.arange(padded_len, device=hidden_states.device, dtype=torch.int32)
        bound_max = torch.where(
            rows < real_len, torch.full_like(rows, real_len), torch.zeros_like(rows)
        )
        bound_max = bound_max.view(1, padded_len, 1).expand(num_blocks, -1, -1)
        bound_max = bound_max.contiguous()
        bound_min = torch.zeros_like(bound_max)

        # Step 3: the CLIP layers up to the feature layer.
        for layer in self.layers[: self.num_layers_used]:
            hidden_states = layer(hidden_states, bound_min, bound_max)

        # Step 4: drop CLS and the pad rows, then the 2x2 average pool.
        features = hidden_states[:, 1:real_len]  # [nb, P, H]
        side = cfg.num_patches_per_side
        stride = cfg.spatial_pool_stride
        pooled_side = side // stride
        features = features.reshape(
            num_blocks, pooled_side, stride, pooled_side, stride, cfg.hidden_size
        )
        features = features.float().mean(dim=(2, 4)).to(self.dtype)
        features = features.reshape(num_blocks, pooled_side * pooled_side, -1)

        # Step 5: the projector.
        return self.projector(features)

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the frames and write the features into the encoder cache.

        Args:
            pixel_values: ``[num_blocks, num_patches, patch_dim]``. A padding
                block holds zeros, and its rows write to the scratch block.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                text_hidden]``, the on-device cache (an input-output alias).
            write_indices: ``[num_blocks * tokens_per_frame]`` int64. The flat
                cache row (``block * cache_block_size + offset``) of each output
                row, in the order of the encoder output.

        Returns:
            The updated ``encoder_cache_buffer``.
        """
        features = self.encode(pixel_values)
        # Split the flat row into (block, offset) and index the 3D buffer. An
        # in-place write through a reshaped view does not reach the aliased
        # buffer on the device.
        cache_block_size = encoder_cache_buffer.shape[1]
        fat_dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            features.reshape(-1, fat_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the parameter name to checkpoint key mappings.

        Example:
            >>> m = LlavaNextVideoVisionModel.build_weight_mappings(24)
            >>> m["projector.linear_1_weight"]
            'multi_modal_projector.linear_1.weight'
        """
        v = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "patch_weight": f"{v}.embeddings.patch_embedding.weight",
            "class_embedding": f"{v}.embeddings.class_embedding",
            "position_embedding": f"{v}.embeddings.position_embedding.weight",
            "pre_layrnorm.weight": f"{v}.pre_layrnorm.weight",
            "pre_layrnorm.bias": f"{v}.pre_layrnorm.bias",
            "post_layernorm.weight": f"{v}.post_layernorm.weight",
            "post_layernorm.bias": f"{v}.post_layernorm.bias",
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            ckpt = f"{v}.encoder.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_weight"] = [
                f"{ckpt}.self_attn.q_proj.weight",
                f"{ckpt}.self_attn.k_proj.weight",
                f"{ckpt}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_bias"] = [
                f"{ckpt}.self_attn.q_proj.bias",
                f"{ckpt}.self_attn.k_proj.bias",
                f"{ckpt}.self_attn.v_proj.bias",
            ]
            mappings[f"{ours}.self_attn.proj_weight"] = (
                f"{ckpt}.self_attn.out_proj.weight"
            )
            mappings[f"{ours}.self_attn.proj_bias"] = f"{ckpt}.self_attn.out_proj.bias"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{ckpt}.mlp.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{ckpt}.mlp.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{ckpt}.mlp.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{ckpt}.mlp.fc2.bias"
            for norm in ("layer_norm1", "layer_norm2"):
                mappings[f"{ours}.{norm}.weight"] = f"{ckpt}.{norm}.weight"
                mappings[f"{ours}.{norm}.bias"] = f"{ckpt}.{norm}.bias"
        p = HF_PROJECTOR_PREFIX
        for lin in ("linear_1", "linear_2"):
            mappings[f"projector.{lin}_weight"] = f"{p}.{lin}.weight"
            mappings[f"projector.{lin}_bias"] = f"{p}.{lin}.bias"
        return mappings

    def load_weights(self, checkpoint_path: str, device: str = "cpu") -> None:
        """Load this encoder TP rank's vision weights from the HF checkpoint.

        The load is strict: a missing checkpoint key raises an error.

        Example:
            >>> model.visual.load_weights("/path/to/checkpoint", device="cpu")
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        sd = checkpoint.load_sharded(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
            strict=True,
        ).state_dict
        for name, tensor in sd.items():
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=True, assign=True)
