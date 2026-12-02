# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-3-Vision image encoder (BF16).

The encoder has 3 parts:

1. CLIP ViT-L/14-336 on each 336 x 336 crop. The encoder runs layers 0 to 22,
   because ``layer_idx = -2`` selects the output of layer 22. The CLS token is
   removed after the last layer.
2. The HD transform of the reference ``Phi3ImageEmbedding.hd_feature_transform``.
   A 2x2 merge gives 144 rows of 4096 features for each crop. The sub-crop grid,
   the ``sub_GN`` newline rows, the ``glb_GN`` separator row and the global crop
   make the image-token sequence.
3. The projector ``Linear(4096, 3072) -> GELU -> Linear(3072, 3072)``.

The projector is a row-wise operation. Thus the encoder projects one table of
unique rows (all merged crop rows, ``sub_GN``, ``glb_GN`` and one zero row),
then it gathers the table rows into the image-token order with one
``index_select``. The CPU makes the gather indices. The graph shape depends
only on the crop bucket.

Reference: ``image_embedding_phi3_v.py`` of
microsoft/Phi-3-vision-128k-instruct@ed2772fabe9dc9acd0caad54b62761d92520cc44
(SHA256 a4a3ab2c86448b34e1402b7dac3ea17d074a7c5f86ad46c0047f2db6267808b2).

Comment markers: ``>>> PARALLELISM: ... <<<`` marks the tensor-parallel
structure, ``<-- MODEL-SPECIFIC: ...`` marks what is specific to Phi-3-Vision.

PARALLELISM SHARDING (encoder TP group):
  CLIP attention: heads sharded. The O projection is row-parallel with an
  all-reduce. CLIP MLP: fc1 column-parallel, fc2 row-parallel with an
  all-reduce. Projector: both linears are column-parallel, and each output is
  all-gathered. The projector thus has no partial-sum reduction.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import (
    MERGED_PER_SIDE,
    PATCHES_PER_SIDE,
    TOKENS_PER_CROP,
    Phi3VVisionConfig,
    num_gather_rows,
    num_image_tokens,
)
from .weight_loaders import (
    clip_qkv_bias_loader,
    clip_qkv_weight_loader,
    column_parallel_bias_loader,
    column_parallel_weight_loader,
    patch_embed_weight_loader,
)

# The flash attention kernel needs a sequence length that is a multiple of 128.
# CLIP has 577 tokens (576 patches and CLS), so the encoder pads to 640.
CLIP_SEQ_ALIGN = 128
# The patch GEMM pads the 588 patch features to 640, a multiple of 128.
PATCH_DIM_ALIGN = 128

HF_VISION_PREFIX = "model.vision_embed_tokens"
HF_CLIP_PREFIX = f"{HF_VISION_PREFIX}.img_processor.vision_model"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU (erf). It matches ``nn.GELU()`` of the reference projector.

    libtorch_neuronx_lite replaces ``F.gelu`` with a C extension that Dynamo
    cannot trace, so this function writes the erf form.
    """
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    """CLIP ``quick_gelu``: ``x * sigmoid(1.702 * x)``."""
    return x * torch.sigmoid(1.702 * x)


def _align(value: int, alignment: int) -> int:
    return math.ceil(value / alignment) * alignment


def _linear_nf(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    norm: nn.LayerNorm | None = None,
) -> torch.Tensor:
    """Run ``[B, S, K] @ [K, N] (+ bias)`` on the NKI projection kernel.

    ``NF.qkv_proj`` is a general fused-norm GEMM. With ``norm`` it also applies
    that LayerNorm to ``x`` first, in the kernel.
    """
    kwargs = {}
    if norm is not None:
        kwargs = dict(
            norm_weights=norm.weight.unsqueeze(0),
            norm_b=norm.bias.unsqueeze(0),
            eps=norm.eps,
            norm_type=NormType.LAYER_NORM,
        )
    return NF.qkv_proj(
        hidden=x,
        qkv_weights=weight,
        bias=None if bias is None else bias.unsqueeze(0),
        **kwargs,
    )


# =============================================================================
# CLIP layers
# =============================================================================


class Phi3VClipAttention(nn.Module):
    """CLIP self-attention with fused LayerNorm, QKV kernel and flash attention."""

    def __init__(self, config: Phi3VVisionConfig) -> None:
        super().__init__()
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5

        # >>> PARALLELISM: encoder TP group, heads sharded <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"CLIP has {self.num_heads} heads. The encoder TP size "
                f"{self.world_size} must divide it."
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
        self.out_proj_weight = nn.Parameter(
            torch.empty(hd, self.hidden_size, dtype=self.dtype)
        )
        self.out_proj_bias = nn.Parameter(
            torch.empty(self.hidden_size, dtype=self.dtype)
        )

        set_weight_loader(
            self.qkv_weight,
            clip_qkv_weight_loader(self.num_heads_per_rank, self.head_dim),
        )
        set_weight_loader(
            self.qkv_bias, clip_qkv_bias_loader(self.num_heads_per_rank, self.head_dim)
        )
        set_weight_loader(
            self.out_proj_weight,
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
        """Run attention on ``[B, S, hidden]`` crops. The bounds mask the pad keys."""
        batch, seq, _ = hidden_states.shape
        nh = self.num_heads_per_rank
        hd = nh * self.head_dim

        qkv = _linear_nf(
            hidden_states, self.qkv_weight, self.qkv_bias, self.layer_norm1
        )
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        # [B, S, nh * d] -> [B * nh, S, d]
        def heads(x):
            return (
                x.view(batch, seq, nh, self.head_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch * nh, seq, self.head_dim)
            )

        # <-- MODEL-SPECIFIC: bidirectional attention. The bounds remove the pad keys.
        attn = NF.flash_attention(
            heads(q),
            heads(k),
            heads(v),
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )  # [B * nh, d, S]

        attn = attn.view(batch, nh, self.head_dim, seq)
        output = NF.o_proj(attn, self.out_proj_weight)  # [B, S, hidden]

        # >>> PARALLELISM: row-parallel O projection, then the replicated bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.out_proj_bias


class Phi3VClipMLP(nn.Module):
    """CLIP MLP: fused LayerNorm + fc1 kernel, quick_gelu, fc2 kernel."""

    def __init__(self, config: Phi3VVisionConfig) -> None:
        super().__init__()
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size

        # >>> PARALLELISM: intermediate dim sharded across the encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"CLIP intermediate size {config.intermediate_size} does not "
                f"divide by the encoder TP size {self.world_size}."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        isr = self.intermediate_size_per_rank

        self.layer_norm2 = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(self.hidden_size, isr, dtype=self.dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(isr, dtype=self.dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(isr, self.hidden_size, dtype=self.dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        set_weight_loader(self.fc1_weight, column_parallel_weight_loader(isr))
        set_weight_loader(self.fc1_bias, column_parallel_bias_loader(isr))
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
        up = _linear_nf(hidden_states, self.fc1_weight, self.fc1_bias, self.layer_norm2)
        output = _linear_nf(quick_gelu(up), self.fc2_weight)

        # >>> PARALLELISM: row-parallel fc2, then the replicated bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


class Phi3VClipLayer(nn.Module):
    """CLIP pre-norm layer. Each sub-module owns the LayerNorm in front of it."""

    def __init__(self, config: Phi3VVisionConfig) -> None:
        super().__init__()
        self.self_attn = Phi3VClipAttention(config)
        self.mlp = Phi3VClipMLP(config)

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


class Phi3VClipEmbeddings(nn.Module):
    """CLIP patch, class and position embeddings, then ``pre_layrnorm``.

    The patch convolution has stride equal to the kernel size, so the module
    runs it as one GEMM on the NKI projection kernel. The patch features and the
    packed weight are both padded with zeros from 588 to 640.
    """

    def __init__(self, config: Phi3VVisionConfig) -> None:
        super().__init__()
        self.dtype = config.torch_dtype
        self.patch_size = config.patch_size
        self.patch_dim = config.patch_dim
        self.padded_patch_dim = _align(self.patch_dim, PATCH_DIM_ALIGN)
        self.hidden_size = config.hidden_size

        self.patch_weight = nn.Parameter(
            torch.empty(self.padded_patch_dim, self.hidden_size, dtype=self.dtype)
        )
        self.class_embedding = nn.Parameter(
            torch.empty(self.hidden_size, dtype=self.dtype)
        )
        self.position_embedding = nn.Embedding(
            config.num_patches + 1, self.hidden_size, dtype=self.dtype
        )
        self.pre_layrnorm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )
        set_weight_loader(
            self.patch_weight, patch_embed_weight_loader(self.padded_patch_dim)
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[B, 3, 336, 336]`` -> ``[B, 577, hidden]``."""
        batch, channels, _, _ = pixel_values.shape
        p = self.patch_size
        g = PATCHES_PER_SIDE
        # [B, C, gh, p, gw, p] -> [B, gh, gw, C, p, p] -> [B, 576, C * p * p].
        # The feature order (c, kh, kw) matches the packed conv weight.
        patches = (
            pixel_values.to(self.dtype)
            .reshape(batch, channels, g, p, g, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, g * g, self.patch_dim)
        )
        patches = F.pad(patches, (0, self.padded_patch_dim - self.patch_dim))
        x = _linear_nf(patches, self.patch_weight)  # [B, 576, hidden]

        cls = self.class_embedding.view(1, 1, -1).expand(batch, 1, -1)
        x = torch.cat([cls.to(x.dtype), x], dim=1)
        x = x + self.position_embedding.weight.unsqueeze(0)
        return self.pre_layrnorm(x)


# =============================================================================
# HD gather plan (CPU)
# =============================================================================


def build_hd_gather_plan(
    image_grids: list[tuple[int, int]],
    num_crops_bucket: int,
) -> tuple[torch.Tensor, list[int]]:
    """Return the table-row index of each image token, in reference order.

    The projected table has ``num_crops_bucket * 144`` merged crop rows, then
    the ``sub_GN`` row, the ``glb_GN`` row and one zero row. The crops of the
    images are packed in order. Each image uses ``1 + h * w`` crops: the global
    crop first, then the sub crops in row-major order.

    The order of one image follows the reference ``hd_feature_transform`` with
    ``hd_transform_order == "sub_glb"``: the sub-crop grid of ``12h`` rows and
    ``12w`` columns with one ``sub_GN`` row after each grid row, then
    ``glb_GN``, then the 12 x 12 global grid with one ``sub_GN`` row after each
    grid row.

    Args:
        image_grids: ``(h_crop, w_crop)`` for each image.
        num_crops_bucket: The crop bucket of the graph.

    Returns:
        ``(gather_indices, tokens_per_image)``. ``gather_indices`` is int64 with
        ``num_gather_rows(num_crops_bucket)`` entries. The pad entries point at
        the zero row.

    Example:
        >>> idx, counts = build_hd_gather_plan([(1, 1)], 2)
        >>> counts
        [313]
        >>> int(idx[12]), int(idx[13])  # the newline after the first sub row
        (299, 288)
    """
    sub_gn = num_crops_bucket * TOKENS_PER_CROP
    glb_gn = sub_gn + 1
    zero = sub_gn + 2
    m = MERGED_PER_SIDE

    indices: list[int] = []
    counts: list[int] = []
    crop_base = 0
    for h_crop, w_crop in image_grids:
        start = len(indices)
        for row in range(h_crop * m):
            for col in range(w_crop * m):
                crop = crop_base + 1 + (row // m) * w_crop + col // m
                indices.append(crop * TOKENS_PER_CROP + (row % m) * m + col % m)
            indices.append(sub_gn)
        indices.append(glb_gn)
        for row in range(m):
            for col in range(m):
                indices.append(crop_base * TOKENS_PER_CROP + row * m + col)
            indices.append(sub_gn)
        counts.append(len(indices) - start)
        if counts[-1] != num_image_tokens(h_crop, w_crop):
            raise AssertionError(
                f"The HD plan gives {counts[-1]} tokens for grid "
                f"({h_crop}, {w_crop}). The reference formula gives "
                f"{num_image_tokens(h_crop, w_crop)}."
            )
        crop_base += 1 + h_crop * w_crop

    if crop_base > num_crops_bucket:
        raise ValueError(
            f"The images use {crop_base} crops. The bucket holds "
            f"{num_crops_bucket} crops. Select a larger bucket."
        )
    total = num_gather_rows(num_crops_bucket)
    if len(indices) > total:
        raise AssertionError(
            f"The HD plan has {len(indices)} rows. The bucket graph has {total} rows."
        )
    indices.extend([zero] * (total - len(indices)))
    return torch.tensor(indices, dtype=torch.int64), counts


# =============================================================================
# Image encoder (top level)
# =============================================================================


class Phi3VImageEncoder(nn.Module):
    """CLIP + HD transform + projector. It writes the image tokens to the cache.

    Args:
        config: The vision config.
    """

    def __init__(self, config: Phi3VVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: encoder TP group. Encoder DP is not supported. <<<
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
        )

        dp_group = get_neuron_encoder_dp_group()
        if dp_group is not None and dp_group.world_size > 1:
            raise ValueError(
                f"The Phi-3-Vision encoder does not support encoder DP "
                f"(dp_size={dp_group.world_size}). Set "
                f"encoder_neuron_config.tp_size to the world size."
            )
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size

        self.embeddings = Phi3VClipEmbeddings(config)
        self.layers = nn.ModuleList(
            [Phi3VClipLayer(config) for _ in range(config.num_layers_to_run)]
        )
        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        self.num_tokens = config.num_patches + 1
        self.padded_seq_len = _align(self.num_tokens, CLIP_SEQ_ALIGN)

        # <-- MODEL-SPECIFIC: HD separators and projector
        feat = 4 * config.image_dim_out
        text_hidden = config.text_hidden_size
        if text_hidden % self.world_size != 0:
            raise ValueError(
                f"Text hidden size {text_hidden} does not divide by the "
                f"encoder TP size {self.world_size}."
            )
        self.proj_shard = text_hidden // self.world_size
        self.glb_GN = nn.Parameter(torch.empty(1, 1, feat, dtype=self.dtype))
        self.sub_GN = nn.Parameter(torch.empty(1, 1, 1, feat, dtype=self.dtype))
        self.proj1_weight = nn.Parameter(
            torch.empty(feat, self.proj_shard, dtype=self.dtype)
        )
        self.proj1_bias = nn.Parameter(torch.empty(self.proj_shard, dtype=self.dtype))
        self.proj2_weight = nn.Parameter(
            torch.empty(text_hidden, self.proj_shard, dtype=self.dtype)
        )
        self.proj2_bias = nn.Parameter(torch.empty(self.proj_shard, dtype=self.dtype))
        for weight, bias in (
            (self.proj1_weight, self.proj1_bias),
            (self.proj2_weight, self.proj2_bias),
        ):
            set_weight_loader(weight, column_parallel_weight_loader(self.proj_shard))
            set_weight_loader(bias, column_parallel_bias_loader(self.proj_shard))

    # ------------------------------------------------------------------

    def clip_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return the patch features of layer 22 without CLS: ``[B, 576, 1024]``."""
        batch = pixel_values.shape[0]
        x = self.embeddings(pixel_values)  # [B, 577, H]
        x = F.pad(x, (0, 0, 0, self.padded_seq_len - self.num_tokens))

        # Each query attends to the keys [0, 577). The pad queries give
        # rows that the code removes below.
        rows = batch * self.num_heads_per_rank
        bound_min = torch.zeros(
            rows, self.padded_seq_len, 1, dtype=torch.int32, device=x.device
        )
        bound_max = torch.full(
            (rows, self.padded_seq_len, 1),
            self.num_tokens,
            dtype=torch.int32,
            device=x.device,
        )
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)
        return x[:, 1 : self.num_tokens]

    def project_table(self, features: torch.Tensor) -> torch.Tensor:
        """Merge 2x2, add the separators and project. Returns ``[R, 3072]``.

        Args:
            features: ``[B, 576, 1024]`` CLIP patch features.
        """
        batch, _, channels = features.shape
        g, m = PATCHES_PER_SIDE, MERGED_PER_SIDE
        # Reference reshape_hd_patches_2x2merge: the feature order is (dy, dx, c).
        merged = (
            features.reshape(batch, m, 2, m, 2, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch * TOKENS_PER_CROP, 4 * channels)
        )
        assert g == 2 * m
        num_rows = batch * TOKENS_PER_CROP + 3
        pad = _align(num_rows, 128) - num_rows
        table = torch.cat(
            [
                merged,
                self.sub_GN.view(1, -1).to(merged.dtype),
                self.glb_GN.view(1, -1).to(merged.dtype),
                merged.new_zeros(1 + pad, 4 * channels),
            ],
            dim=0,
        ).unsqueeze(0)

        # >>> PARALLELISM: 2 column-parallel linears. Each all-gather joins
        # the output columns, so no partial sum is reduced. <<<
        x = gelu(_linear_nf(table, self.proj1_weight, self.proj1_bias))
        if self.world_size > 1:
            x = self.tp_group.all_gather(x, dim=-1)
        x = _linear_nf(x, self.proj2_weight, self.proj2_bias)
        if self.world_size > 1:
            x = self.tp_group.all_gather(x, dim=-1)
        return x.squeeze(0)

    def forward(
        self,
        pixel_values: torch.Tensor,
        gather_indices: torch.Tensor,
        write_indices: torch.Tensor,
        encoder_cache_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode one crop bucket and write the image tokens to the cache.

        Args:
            pixel_values: ``[B, 3, 336, 336]`` crops of the bucket.
            gather_indices: ``[num_gather_rows(B)]`` int64 table rows, from
                ``build_hd_gather_plan``.
            write_indices: ``[num_gather_rows(B)]`` int64 flat cache rows
                (``block * block_size + offset``). The pad rows point at the
                scratch block.
            encoder_cache_buffer: ``[num_blocks, block_size, 3072]`` cache, or
                None. None returns the image tokens.

        Returns:
            The updated cache buffer, or ``[num_gather_rows(B), 3072]`` tokens.
        """
        table = self.project_table(self.clip_features(pixel_values))
        tokens = torch.index_select(table, 0, gather_indices)

        if encoder_cache_buffer is not None:
            # Index the 3D buffer directly. An in-place write through a view
            # does not reach the aliased buffer.
            block_size = encoder_cache_buffer.shape[1]
            encoder_cache_buffer.index_put_(
                (write_indices // block_size, write_indices % block_size),
                tokens.to(encoder_cache_buffer.dtype),
            )
            return encoder_cache_buffer
        return tokens

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(cls, num_layers: int) -> dict[str, str | list[str]]:
        """Return the encoder parameter name -> checkpoint key(s) map.

        ``post_layernorm`` and the last CLIP layer are not mapped, because the
        reference model reads the hidden state of layer 22.
        """
        c = HF_CLIP_PREFIX
        v = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "embeddings.patch_weight": f"{c}.embeddings.patch_embedding.weight",
            "embeddings.class_embedding": f"{c}.embeddings.class_embedding",
            "embeddings.position_embedding.weight": f"{c}.embeddings.position_embedding.weight",
            "embeddings.pre_layrnorm.weight": f"{c}.pre_layrnorm.weight",
            "embeddings.pre_layrnorm.bias": f"{c}.pre_layrnorm.bias",
            "glb_GN": f"{v}.glb_GN",
            "sub_GN": f"{v}.sub_GN",
            "proj1_weight": f"{v}.img_projection.0.weight",
            "proj1_bias": f"{v}.img_projection.0.bias",
            "proj2_weight": f"{v}.img_projection.2.weight",
            "proj2_bias": f"{v}.img_projection.2.bias",
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            hf = f"{c}.encoder.layers.{i}"
            attn = f"{hf}.self_attn"
            mappings.update(
                {
                    f"{ours}.self_attn.layer_norm1.weight": f"{hf}.layer_norm1.weight",
                    f"{ours}.self_attn.layer_norm1.bias": f"{hf}.layer_norm1.bias",
                    f"{ours}.self_attn.qkv_weight": [
                        f"{attn}.q_proj.weight",
                        f"{attn}.k_proj.weight",
                        f"{attn}.v_proj.weight",
                    ],
                    f"{ours}.self_attn.qkv_bias": [
                        f"{attn}.q_proj.bias",
                        f"{attn}.k_proj.bias",
                        f"{attn}.v_proj.bias",
                    ],
                    f"{ours}.self_attn.out_proj_weight": f"{attn}.out_proj.weight",
                    f"{ours}.self_attn.out_proj_bias": f"{attn}.out_proj.bias",
                    f"{ours}.mlp.layer_norm2.weight": f"{hf}.layer_norm2.weight",
                    f"{ours}.mlp.layer_norm2.bias": f"{hf}.layer_norm2.bias",
                    f"{ours}.mlp.fc1_weight": f"{hf}.mlp.fc1.weight",
                    f"{ours}.mlp.fc1_bias": f"{hf}.mlp.fc1.bias",
                    f"{ours}.mlp.fc2_weight": f"{hf}.mlp.fc2.weight",
                    f"{ours}.mlp.fc2_bias": f"{hf}.mlp.fc2.bias",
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
        """Load the encoder shard of this encoder TP rank from the checkpoint."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        rank = self.tp_group.rank_in_group
        mappings = self.build_weight_mappings(len(self.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path)
        loader = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        sd = loader(
            rank=rank,
            world_size=self.world_size,
            model=self,
            mappings=mappings,
            device=device,
        ).state_dict
        for name, tensor in sd.items():
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=False, assign=True)
