# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-NeXT vision encoder (BF16): CLIP ViT-L/14-336 and the projector.

The encoder runs a fixed number of 336 x 336 crops in one call. One crop gives
577 tokens (class token and 576 patches). The encoder pads each crop to one
attention block of 640 tokens, so all tensors flow as
``[num_crops, 640, hidden]``. The bounds mask the 63 padding tokens.

The encoder runs only the layers that ``vision_feature_layer`` reads (23 of
24 for ``-2``). It drops the class token, applies the projector, and writes the
features and the ``image_newline`` vectors straight into the on-device encoder
cache. The CPU computes the anyres merge as write indices (see ``anyres.py``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other models can reuse.
  # <-- MODEL-SPECIFIC: ...    Code specific to LLaVA-NeXT.

PARALLELISM SHARDING:
  TP:  Attention heads and the MLP intermediate dimension are sharded across
       the encoder TP group (get_neuron_encoder_tp_group). The default
       resolution gives encoder TP 1.
  DP:  Crops are independent, so the encoder DP group splits the crops across
       its ranks. An all-gather collects the projected features before the
       cache write.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
    shard_select,
)
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .activation import vision_mlp
from .config import LlavaNextVisionConfig, crop_block_size
from .weight_loaders import (
    patch_embedding_weight_loader,
    vision_qkv_bias_loader,
    vision_qkv_weight_loader,
)

# HF checkpoint prefixes.
HF_VISION_PREFIX = "vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "multi_modal_projector"
HF_IMAGE_NEWLINE_KEY = "image_newline"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU through erf. The projector uses ``projector_hidden_act='gelu'``.

    libtorch_neuronx_lite replaces F.gelu with a C extension that Dynamo cannot
    trace, so the code writes the formula.
    """
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


# =============================================================================
# MLP
# =============================================================================


class LlavaNextVisionMLP(nn.Module):
    """CLIP MLP: ``fc2(quick_gelu(fc1(x)))`` with biases.

    The NKI MLP kernel runs it with ``skip_gate=True``. The kernel activation
    ``ActFnType.Swish`` is ``x * sigmoid(1.702 * x)``, which is the CLIP
    ``quick_gelu``. Where the kernel cannot run, ``activation.vision_mlp`` runs
    the same computation in torch.

    Parallelism: fc1 is column-parallel and fc2 is row-parallel. The fc2 bias is
    added after the all-reduce.
    """

    def __init__(self, config: LlavaNextVisionConfig):
        super().__init__()
        # >>> PARALLELISM: encoder TP group (decoupled from text TP) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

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
        """Run the MLP on ``[num_crops, block_size, hidden]``."""
        num_crops, block_size, hidden = hidden_states.shape
        # Add the fc2 bias in the MLP only when no all-reduce follows.
        output = vision_mlp(
            hidden_states.reshape(num_crops * block_size, hidden),
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
            self.fc2_bias if self.world_size == 1 else None,
        )
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
            output = output + self.fc2_bias
        return output.view(num_crops, block_size, hidden)


# =============================================================================
# Attention
# =============================================================================


class LlavaNextVisionAttention(nn.Module):
    """CLIP bidirectional self-attention with bounds masking.

    - The QKV projection kernel fuses ``layer_norm1`` and the QKV bias.
    - The flash attention kernel masks the crop padding with the bounds.
    - The output projection kernel runs ``out_proj``. The bias is added after
      the TP all-reduce.
    """

    def __init__(self, config: LlavaNextVisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: encoder TP group and head sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision num_attention_heads ({self.num_heads}) is not divisible "
                f"by the encoder TP size ({self.world_size}). Use an encoder TP "
                "size that divides the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size

        # <-- MODEL-SPECIFIC: CLIP layer_norm1, fused into the QKV kernel.
        self.norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )

        hd = self.num_heads_per_rank * self.head_dim
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * hd, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=self.dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(hd, self.hidden_size, dtype=self.dtype)
        )
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        set_weight_loader(
            self.qkv_weight,
            vision_qkv_weight_loader(self.num_heads_per_rank, self.head_dim),
        )
        set_weight_loader(
            self.qkv_bias,
            vision_qkv_bias_loader(self.num_heads_per_rank, self.head_dim),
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
        """Run attention on ``[num_crops, block_size, hidden]``.

        Args:
            hidden_states: ``[num_crops, block_size, hidden]``. The caller does
                not normalize it. The QKV kernel applies ``layer_norm1``.
            bound_min: ``[num_crops, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_crops, block_size, 1]`` int32, exclusive.
        """
        num_crops, block_size, _ = hidden_states.shape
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

        hd = self.num_heads_per_rank * self.head_dim
        heads = self.num_heads_per_rank

        def to_heads(t: torch.Tensor) -> torch.Tensor:
            # [C, S, heads * Dh] -> [C * heads, S, Dh]
            return (
                t.view(num_crops, block_size, heads, self.head_dim)
                .permute(0, 2, 1, 3)
                .reshape(num_crops * heads, block_size, self.head_dim)
            )

        q = to_heads(qkv[:, :, :hd])
        k = to_heads(qkv[:, :, hd : 2 * hd])
        v = to_heads(qkv[:, :, 2 * hd :])

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=bound_min.repeat_interleave(heads, dim=0),
            bound_max=bound_max.repeat_interleave(heads, dim=0),
        )

        # [C * heads, Dh, S] -> [C, heads, Dh, S] for NF.o_proj
        attn_output = attn_output.view(num_crops, heads, self.head_dim, block_size)
        output = NF.o_proj(attn_output, self.proj_weight)  # [C, S, hidden]

        # >>> PARALLELISM: row-parallel output projection <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


# =============================================================================
# Encoder layer
# =============================================================================


class LlavaNextVisionEncoderLayer(nn.Module):
    """CLIP pre-norm encoder layer.

    ``x = x + attn(layer_norm1(x))`` and then ``x = x + mlp(layer_norm2(x))``.
    The attention module owns ``layer_norm1``.
    """

    def __init__(self, config: LlavaNextVisionConfig):
        super().__init__()
        self.attn = LlavaNextVisionAttention(config)
        self.norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=config.torch_dtype
        )
        self.mlp = LlavaNextVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(hidden_states, bound_min, bound_max)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


# =============================================================================
# Projector
# =============================================================================


class LlavaNextMultiModalProjector(nn.Module):
    """``linear_2(gelu(linear_1(x)))``. Maps the vision width to the text width.

    The projector stays in torch, as in the HF and vLLM reference models
    (``LlavaNextMultiModalProjector``). It runs once on the selected features.
    """

    def __init__(self, config: LlavaNextVisionConfig):
        super().__init__()
        dtype = config.torch_dtype
        self.linear_1 = nn.Linear(
            config.hidden_size, config.text_hidden_size, dtype=dtype
        )
        self.linear_2 = nn.Linear(
            config.text_hidden_size, config.text_hidden_size, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(gelu(self.linear_1(x)))


# =============================================================================
# Vision encoder (top level)
# =============================================================================


class LlavaNextVisionEncoder(nn.Module):
    """CLIP vision tower, projector and encoder-cache writer.

    Args:
        config: Vision config. It also holds the projector and the pinpoint
            fields from the top-level HF config.
    """

    def __init__(self, config: LlavaNextVisionConfig):
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.patches_per_side = config.patches_per_side
        self.num_patches = config.num_patches
        self.seq_len = config.seq_len
        self.block_size = crop_block_size(self.seq_len)

        # >>> PARALLELISM: encoder DP group <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        patch_dim = config.num_channels * self.patch_size * self.patch_size
        # Conv2d(stride == kernel, no bias) packed as one matrix multiplication.
        self.patch_embedding_weight = nn.Parameter(
            torch.empty(patch_dim, self.hidden_size, dtype=dtype)
        )
        set_weight_loader(self.patch_embedding_weight, patch_embedding_weight_loader())
        self.class_embedding = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(self.seq_len, self.hidden_size, dtype=dtype)
        )
        # The HF name is "pre_layrnorm".
        self.pre_layernorm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )

        # <-- MODEL-SPECIFIC: only the layers that vision_feature_layer reads.
        self.layers = nn.ModuleList(
            [LlavaNextVisionEncoderLayer(config) for _ in range(config.num_layers_used)]
        )
        self.projector = LlavaNextMultiModalProjector(config)
        self.image_newline = nn.Parameter(
            torch.empty(config.text_hidden_size, dtype=dtype)
        )

    def embed_crops(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return the padded crop embeddings ``[num_crops, block_size, hidden]``."""
        num_crops = pixel_values.shape[0]
        p = self.patch_size
        g = self.patches_per_side
        # [C, 3, g*p, g*p] -> [C, g, g, 3, p, p] -> [C, g*g, 3*p*p]
        patches = (
            pixel_values.view(num_crops, -1, g, p, g, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(num_crops, g * g, -1)
        )
        x = patches @ self.patch_embedding_weight  # [C, 576, hidden]
        cls = self.class_embedding.view(1, 1, -1).expand(num_crops, 1, -1)
        x = torch.cat([cls.to(x.dtype), x], dim=1)  # [C, 577, hidden]
        x = x + self.position_embedding.unsqueeze(0)
        x = self.pre_layernorm(x)
        return F.pad(x, (0, 0, 0, self.block_size - self.seq_len))

    def forward(
        self,
        pixel_values: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor | None = None,
        write_indices: torch.Tensor | None = None,
        newline_write_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a fixed number of crops and write them to the encoder cache.

        Args:
            pixel_values: ``[num_crops, 3, 336, 336]`` normalized crops. Padding
                crops are zero.
            bound_min: ``[num_crops, block_size, 1]`` int32 (0 for each token).
            bound_max: ``[num_crops, block_size, 1]`` int32 (577 for each token).
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                text_hidden]`` on-device cache. The forward updates it in place
                and returns it.
            write_indices: ``[num_crops * 576]`` int64. The flat cache row of
                each projected patch feature, in crop-major order. Unused rows
                point at the scratch block.
            newline_write_indices: ``[num_crops * 24]`` int64. The flat cache row
                of each ``image_newline`` token. Unused entries point at the
                scratch block.

        Returns:
            The updated ``encoder_cache_buffer``. Without a cache, the projected
            features ``[num_crops, 576, text_hidden]``.
        """
        num_crops = pixel_values.shape[0]
        nc = self.config.neuron_config
        if nc is not None and bound_min.shape[1] != nc.encoder_attention_block_size:
            raise ValueError(
                f"The bounds block size ({bound_min.shape[1]}) does not match "
                f"encoder_attention_block_size ({nc.encoder_attention_block_size}). "
                "Build the bounds with the configured block size."
            )

        # >>> PARALLELISM: DP scatter — each rank takes its share of crops <<<
        if self.dp_size > 1:
            if num_crops % self.dp_size != 0:
                raise ValueError(
                    f"The crop count ({num_crops}) is not a multiple of the "
                    f"encoder DP size ({self.dp_size}). Pad the crops to a "
                    "multiple of the DP size."
                )
            pixel_values = shard_select(pixel_values, 0, self.dp_group)
            bound_min = shard_select(bound_min, 0, self.dp_group)
            bound_max = shard_select(bound_max, 0, self.dp_group)

        x = self.embed_crops(pixel_values.to(self.patch_embedding_weight.dtype))
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)

        # <-- MODEL-SPECIFIC: strategy "default" drops the class token.
        x = x[:, 1 : self.seq_len]  # [C_rank, 576, hidden]
        x = self.projector(x)  # [C_rank, 576, text_hidden]

        # >>> PARALLELISM: DP gather — the cache write needs every crop <<<
        if self.dp_size > 1:
            x = self.dp_group.all_gather(x, dim=0)

        if encoder_cache_buffer is None:
            return x

        cache_block_size = encoder_cache_buffer.shape[1]
        out_dim = encoder_cache_buffer.shape[-1]
        newlines = self.image_newline.view(1, -1).expand(
            newline_write_indices.shape[0], out_dim
        )
        # Index the 3D buffer directly. An in-place write through a reshaped
        # view does not reach the aliased buffer.
        encoder_cache_buffer.index_put_(
            (
                newline_write_indices // cache_block_size,
                newline_write_indices % cache_block_size,
            ),
            newlines.to(encoder_cache_buffer.dtype),
        )
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            x.reshape(-1, out_dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(cls, num_layers: int) -> dict[str, str | list[str]]:
        """Map each encoder parameter name to its checkpoint key or keys."""
        p = HF_VISION_PREFIX
        mappings: dict[str, str | list[str]] = {
            "patch_embedding_weight": f"{p}.embeddings.patch_embedding.weight",
            "class_embedding": f"{p}.embeddings.class_embedding",
            "position_embedding": f"{p}.embeddings.position_embedding.weight",
            "pre_layernorm.weight": f"{p}.pre_layrnorm.weight",
            "pre_layernorm.bias": f"{p}.pre_layrnorm.bias",
            "projector.linear_1.weight": f"{HF_PROJECTOR_PREFIX}.linear_1.weight",
            "projector.linear_1.bias": f"{HF_PROJECTOR_PREFIX}.linear_1.bias",
            "projector.linear_2.weight": f"{HF_PROJECTOR_PREFIX}.linear_2.weight",
            "projector.linear_2.bias": f"{HF_PROJECTOR_PREFIX}.linear_2.bias",
            "image_newline": HF_IMAGE_NEWLINE_KEY,
        }
        for i in range(num_layers):
            lp, cp = f"layers.{i}", f"{p}.encoder.layers.{i}"
            mappings[f"{lp}.attn.norm.weight"] = f"{cp}.layer_norm1.weight"
            mappings[f"{lp}.attn.norm.bias"] = f"{cp}.layer_norm1.bias"
            mappings[f"{lp}.attn.qkv_weight"] = [
                f"{cp}.self_attn.q_proj.weight",
                f"{cp}.self_attn.k_proj.weight",
                f"{cp}.self_attn.v_proj.weight",
            ]
            mappings[f"{lp}.attn.qkv_bias"] = [
                f"{cp}.self_attn.q_proj.bias",
                f"{cp}.self_attn.k_proj.bias",
                f"{cp}.self_attn.v_proj.bias",
            ]
            mappings[f"{lp}.attn.proj_weight"] = f"{cp}.self_attn.out_proj.weight"
            mappings[f"{lp}.attn.proj_bias"] = f"{cp}.self_attn.out_proj.bias"
            mappings[f"{lp}.norm2.weight"] = f"{cp}.layer_norm2.weight"
            mappings[f"{lp}.norm2.bias"] = f"{cp}.layer_norm2.bias"
            mappings[f"{lp}.mlp.fc1_weight"] = f"{cp}.mlp.fc1.weight"
            mappings[f"{lp}.mlp.fc1_bias"] = f"{cp}.mlp.fc1.bias"
            mappings[f"{lp}.mlp.fc2_weight"] = f"{cp}.mlp.fc2.weight"
            mappings[f"{lp}.mlp.fc2_bias"] = f"{cp}.mlp.fc2.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision tower, projector and newline weights."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(len(self.layers))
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
        ).state_dict
        # The checkpoint stores float16. Cast to the bfloat16 parameter dtype.
        dtype = self.config.torch_dtype
        sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
        self.load_state_dict(sd, strict=False, assign=True)
