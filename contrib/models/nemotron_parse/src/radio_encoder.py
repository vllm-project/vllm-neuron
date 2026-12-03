# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Nemotron-Parse RADIO image encoder with the Nemotron-Parse neck (BF16).

The encoder is RADIO v2.5-H (ViT-H/16): patch embedding, position embedding,
4 CLS tokens and 4 register tokens, then 32 pre-norm ViT blocks. The neck then
gives the decoder rows:

- Patch features: ``conv1`` (1x1) -> LayerNorm -> ``conv2`` (1x4, stride 4
  along the width) -> LayerNorm. The 2048 x 1648 image gives a 128 x 103 patch
  grid. ``conv2`` drops the last 3 patch columns, so the result is 128 x 25.
- Summary: the 3 teacher CLS tokens -> ``sum_proj`` -> LayerNorm. It is the
  last row.

The output has ``128 * 25 + 1 = 3201`` rows. The forward pads the output to
``encoder_attention_block_size`` rows and writes it into the on-device encoder
cache.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Nemotron-Parse specific.

PARALLELISM SHARDING:
  TP:  The ViT attention heads and the MLP intermediate dimension are sharded.
       The encoder uses the encoder TP group (get_neuron_encoder_tp_group).
       The patch embedding and the neck are replicated. They are small.
       No SP: each TP rank processes the full sequence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType, NormType

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import NECK_COLUMN_MERGE, RADIO_SUMMARY_IDXS, NemotronParseEncoderConfig
from .weight_loaders import (
    as_dtype,
    column_merge_conv_as_linear_loader,
    conv1x1_as_linear_loader,
    fused_qkv_bias_loader,
    fused_qkv_weight_loader,
    pos_embed_crop_loader,
    transposed_loader,
)

# HF checkpoint prefixes.
RADIO_PREFIX = "encoder.model_encoder.radio_model.model"
NECK_PREFIX = "encoder"

# The summary CLS tokens as one slice. The forward uses the slice in place of a
# list index, so the slice must give the same tokens in the same order.
_SUMMARY_START = RADIO_SUMMARY_IDXS[0]
_SUMMARY_STOP = RADIO_SUMMARY_IDXS[-1] + 1
if tuple(range(_SUMMARY_START, _SUMMARY_STOP)) != tuple(RADIO_SUMMARY_IDXS):
    raise ValueError(
        f"RADIO_SUMMARY_IDXS {RADIO_SUMMARY_IDXS} are not contiguous and in "
        "order. Change the summary slice in NemotronParseRadioEncoder.neck."
    )

# Checkpoint keys that the encoder does not load, with the reason.
# - input_conditioner: the checkpoint config sets image_processor_normalizes,
#   so the image processor does the CLIP mean/std normalization and the HF
#   model does not use the conditioner. The values equal the image_mean and
#   image_std of preprocessor_config.json.
# - summary_idxs: a buffer that holds the teacher CLS indices [0, 1, 2]. The
#   encoder uses the constant RADIO_SUMMARY_IDXS.
RADIO_SKIPPED_KEYS = (
    "encoder.model_encoder.radio_model.input_conditioner.norm_mean",
    "encoder.model_encoder.radio_model.input_conditioner.norm_std",
    "encoder.model_encoder.radio_model.summary_idxs",
)


class RadioAttention(nn.Module):
    """ViT self-attention with a fused LayerNorm and QKV projection.

    >>> PARALLELISM: TP head sharding on the encoder TP group. <<<
    """

    def __init__(self, config: NemotronParseEncoderConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: encoder TP group (decoupled from the decoder TP) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"The encoder head count ({self.num_heads}) is not a multiple of "
                f"the encoder TP size ({self.world_size}). Set an encoder tp_size "
                "that divides the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size

        # norm1 of the timm block. NF.qkv_proj fuses it.
        self.norm = nn.LayerNorm(
            self.hidden_size, eps=config.layer_norm_eps, dtype=self.dtype
        )
        qkv_size_per_rank = 3 * self.num_heads_per_rank * self.head_dim
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size_per_rank, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(qkv_size_per_rank, dtype=self.dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(
                self.num_heads_per_rank * self.head_dim,
                self.hidden_size,
                dtype=self.dtype,
            )
        )
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        # timm stores qkv fused as [Q_all | K_all | V_all]. Each rank takes its
        # heads from each of Q, K and V.
        set_weight_loader(
            self.qkv_weight,
            fused_qkv_weight_loader(
                self.num_heads_per_rank, self.head_dim, self.hidden_size
            ),
        )
        set_weight_loader(
            self.qkv_bias,
            fused_qkv_bias_loader(
                self.num_heads_per_rank, self.head_dim, self.hidden_size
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
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Run bidirectional attention on ``[1, S, H]`` with key bounds.

        Args:
            hidden_states: ``[1, S, hidden]``.
            bound_min: ``[1, S, 1]`` int32. The inclusive lower key bound.
            bound_max: ``[1, S, 1]`` int32. The exclusive upper key bound.

        Returns:
            ``[1, S, hidden]``.
        """
        batch, seq_len, _ = hidden_states.shape
        nh, hd = self.num_heads_per_rank, self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states.to(self.dtype),
            qkv_weights=self.qkv_weight,
            norm_weights=self.norm.weight.unsqueeze(0),
            eps=self.norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias.unsqueeze(0),
            norm_b=self.norm.bias.unsqueeze(0),
        )
        q = qkv[:, :, : nh * hd]
        k = qkv[:, :, nh * hd : 2 * nh * hd]
        v = qkv[:, :, 2 * nh * hd :]

        # [B, S, nh * hd] -> [B * nh, S, hd]
        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return (
                t.view(batch, seq_len, nh, hd)
                .permute(0, 2, 1, 3)
                .reshape(batch * nh, seq_len, hd)
            )

        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        attn_output = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            bound_min=bound_min.repeat_interleave(nh, dim=0),
            bound_max=bound_max.repeat_interleave(nh, dim=0),
        )

        # >>> PARALLELISM: O-proj, then all-reduce across the encoder TP ranks <<<
        # [B * nh, hd, S] -> [B, nh, hd, S] for NF.o_proj.
        attn_output = attn_output.view(batch, nh, hd, seq_len)
        output = NF.o_proj(attn_output, self.proj_weight)
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias


class RadioMLP(nn.Module):
    """ViT MLP: fc1 -> exact GELU -> fc2.

    >>> PARALLELISM: column-parallel fc1, row-parallel fc2, all-reduce. <<<
    """

    def __init__(self, config: NemotronParseEncoderConfig) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The encoder MLP size ({config.intermediate_size}) is not a "
                f"multiple of the encoder TP size ({self.world_size})."
            )
        hidden = config.hidden_size
        inter = config.intermediate_size // self.world_size
        dtype = config.torch_dtype
        self.fc1_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(inter, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(hidden, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=inter, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the MLP on ``[T, hidden]``. The caller applies norm2 first."""
        # <-- MODEL-SPECIFIC: non-gated MLP with bias and exact GELU. The gate
        # weight argument is not used when skip_gate is True.
        output = NF.mlp(
            hidden_states,
            self.fc1_weight,
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU,
            up_b=self.fc1_bias.view(1, -1),
            norm_type=NormType.NO_NORM,
            column_tiling=False,
        )
        # The replicated fc2 bias is added after the reduce.
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.fc2_bias


class RadioBlock(nn.Module):
    """One pre-norm timm ViT block (no layer scale)."""

    def __init__(self, config: NemotronParseEncoderConfig) -> None:
        super().__init__()
        self.attn = RadioAttention(config)
        self.norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=config.torch_dtype
        )
        self.mlp = RadioMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(hidden_states, bound_min, bound_max)
        batch, seq_len, hidden = hidden_states.shape
        mlp_in = self.norm2(hidden_states).view(batch * seq_len, hidden)
        mlp_out = self.mlp(mlp_in).view(batch, seq_len, hidden)
        return hidden_states + mlp_out


class NemotronParseRadioEncoder(nn.Module):
    """RADIO ViT-H/16 encoder and the Nemotron-Parse neck.

    Args:
        config: The encoder config.
    """

    def __init__(self, config: NemotronParseEncoderConfig) -> None:
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        hidden = config.hidden_size
        neck = config.neck_hidden_size
        patch_dim = 3 * config.patch_size * config.patch_size

        # <-- MODEL-SPECIFIC: RADIO patch generator.
        self.patch_embed_weight = nn.Parameter(
            torch.empty(patch_dim, hidden, dtype=dtype)
        )
        self.pos_embed = nn.Parameter(
            torch.empty(config.num_patches, hidden, dtype=dtype)
        )
        self.cls_token = nn.Parameter(
            torch.empty(config.num_prefix_tokens, hidden, dtype=dtype)
        )
        set_weight_loader(self.patch_embed_weight, transposed_loader())
        set_weight_loader(
            self.pos_embed,
            pos_embed_crop_loader(config.pos_embed_grid, config.grid_h, config.grid_w),
        )

        self.blocks = nn.ModuleList(
            [RadioBlock(config) for _ in range(config.num_hidden_layers)]
        )

        # <-- MODEL-SPECIFIC: Nemotron-Parse neck (replicated on each rank).
        self.conv1_weight = nn.Parameter(torch.empty(hidden, neck, dtype=dtype))
        self.conv1_bias = nn.Parameter(torch.empty(neck, dtype=dtype))
        self.conv2_weight = nn.Parameter(
            torch.empty(NECK_COLUMN_MERGE * neck, neck, dtype=dtype)
        )
        self.sum_proj_weight = nn.Parameter(
            torch.empty(len(RADIO_SUMMARY_IDXS) * hidden, neck, dtype=dtype)
        )
        self.sum_proj_bias = nn.Parameter(torch.empty(neck, dtype=dtype))
        eps = config.neck_layer_norm_eps
        self.layer_norm1 = nn.LayerNorm(neck, eps=eps, dtype=dtype)
        self.layer_norm2 = nn.LayerNorm(neck, eps=eps, dtype=dtype)
        self.layer_norm3 = nn.LayerNorm(neck, eps=eps, dtype=dtype)
        set_weight_loader(self.conv1_weight, conv1x1_as_linear_loader())
        set_weight_loader(self.conv2_weight, column_merge_conv_as_linear_loader())
        set_weight_loader(self.sum_proj_weight, transposed_loader())

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def embed_patches(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Give the ViT input tokens ``[B, 8 + num_patches, hidden]``.

        Args:
            pixel_values: ``[B, 3, H, W]`` normalized pixels.
        """
        cfg = self.config
        batch = pixel_values.shape[0]
        p = cfg.patch_size
        # Im2Patches: "b c (py yy) (px xx) -> b (py px) (c yy xx)".
        x = pixel_values.to(self.patch_embed_weight.dtype)
        x = x.reshape(batch, 3, cfg.grid_h, p, cfg.grid_w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(batch, cfg.num_patches, 3 * p * p)
        x = x @ self.patch_embed_weight + self.pos_embed
        cls = self.cls_token.unsqueeze(0).expand(batch, -1, -1)
        return torch.cat([cls, x], dim=1)

    def neck(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the neck to the final ViT tokens.

        Args:
            features: ``[B, 8 + num_patches, hidden]`` ViT output, not padded.

        Returns:
            ``[B, num_output_tokens, neck_hidden]``. The summary row is last.
        """
        cfg = self.config
        batch = features.shape[0]
        neck = cfg.neck_hidden_size
        patches = features[:, cfg.num_prefix_tokens :]

        x = self.layer_norm1(patches @ self.conv1_weight + self.conv1_bias)
        # conv2: kernel 1 x 4 and stride 4 along the width. The convolution
        # drops the columns after the last whole window.
        x = x.view(batch, cfg.grid_h, cfg.grid_w, neck)
        x = x[:, :, : cfg.neck_grid_w * NECK_COLUMN_MERGE]
        x = x.reshape(batch, cfg.grid_h * cfg.neck_grid_w, NECK_COLUMN_MERGE * neck)
        x = self.layer_norm2(x @ self.conv2_weight)

        # Use a slice, not a list index. A list index puts a constant index
        # tensor into the graph, and some compile paths reject or change such
        # constants.
        summary = features[:, _SUMMARY_START:_SUMMARY_STOP].reshape(batch, -1)
        summary = self.layer_norm3(summary @ self.sum_proj_weight + self.sum_proj_bias)
        return torch.cat([x, summary.unsqueeze(1)], dim=1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_cache_buffer: torch.Tensor | None = None,
        write_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode one image and write the rows into the encoder cache.

        Args:
            pixel_values: ``[1, 3, H, W]`` normalized pixels.
            encoder_cache_buffer: Optional ``[num_blocks, block_size, neck_hidden]``
                on-device cache (input-output alias).
            write_block_ids: ``[1]`` int64. The cache block for the image.

        Returns:
            The updated ``encoder_cache_buffer``. With no cache, the encoder rows
            ``[1, num_output_tokens, neck_hidden]``.
        """
        cfg = self.config
        if pixel_values.shape[0] != 1:
            raise ValueError(
                f"The encoder takes one image for each call, but it got "
                f"{pixel_values.shape[0]}. Call it one time for each image."
            )
        x = self.embed_patches(pixel_values)

        # Pad the ViT sequence for the attention kernel. The bounds keep the
        # padding keys out of the attention of every query.
        real_len = cfg.vit_seq_len
        padded_len = cfg.vit_seq_len_padded
        if padded_len > real_len:
            x = F.pad(x, (0, 0, 0, padded_len - real_len))
        bound_min = torch.zeros(1, padded_len, 1, dtype=torch.int32, device=x.device)
        bound_max = torch.full(
            (1, padded_len, 1), real_len, dtype=torch.int32, device=x.device
        )

        for block in self.blocks:
            x = block(x, bound_min, bound_max)

        out = self.neck(x[:, :real_len])

        if encoder_cache_buffer is None:
            return out

        # Pad the rows to one cache block, then write the block.
        block_size = encoder_cache_buffer.shape[1]
        if block_size < out.shape[1]:
            raise ValueError(
                f"The encoder cache block size ({block_size}) is smaller than the "
                f"encoder output ({out.shape[1]} rows). Set "
                f"encoder_attention_block_size to a minimum of {out.shape[1]}."
            )
        out = F.pad(out, (0, 0, 0, block_size - out.shape[1]))
        encoder_cache_buffer.index_put_(
            (write_block_ids,), out.to(encoder_cache_buffer.dtype)
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(cls, num_layers: int) -> dict[str, str]:
        """Map each encoder parameter name to its checkpoint key."""
        r, n = RADIO_PREFIX, NECK_PREFIX
        mappings = {
            "patch_embed_weight": f"{r}.patch_generator.embedder.weight",
            "pos_embed": f"{r}.patch_generator.pos_embed",
            "cls_token": f"{r}.patch_generator.cls_token.token",
            "conv1_weight": f"{n}.conv1.weight",
            "conv1_bias": f"{n}.conv1.bias",
            "conv2_weight": f"{n}.conv2.weight",
            "sum_proj_weight": f"{n}.sum_proj.weight",
            "sum_proj_bias": f"{n}.sum_proj.bias",
        }
        for i in (1, 2, 3):
            mappings[f"layer_norm{i}.weight"] = f"{n}.layer_norm{i}.weight"
            mappings[f"layer_norm{i}.bias"] = f"{n}.layer_norm{i}.bias"
        for i in range(num_layers):
            ours, ck = f"blocks.{i}", f"{r}.blocks.{i}"
            mappings[f"{ours}.attn.norm.weight"] = f"{ck}.norm1.weight"
            mappings[f"{ours}.attn.norm.bias"] = f"{ck}.norm1.bias"
            mappings[f"{ours}.attn.qkv_weight"] = f"{ck}.attn.qkv.weight"
            mappings[f"{ours}.attn.qkv_bias"] = f"{ck}.attn.qkv.bias"
            mappings[f"{ours}.attn.proj_weight"] = f"{ck}.attn.proj.weight"
            mappings[f"{ours}.attn.proj_bias"] = f"{ck}.attn.proj.bias"
            mappings[f"{ours}.norm2.weight"] = f"{ck}.norm2.weight"
            mappings[f"{ours}.norm2.bias"] = f"{ck}.norm2.bias"
            mappings[f"{ours}.mlp.fc1_weight"] = f"{ck}.mlp.fc1.weight"
            mappings[f"{ours}.mlp.fc1_bias"] = f"{ck}.mlp.fc1.bias"
            mappings[f"{ours}.mlp.fc2_weight"] = f"{ck}.mlp.fc2.weight"
            mappings[f"{ours}.mlp.fc2_bias"] = f"{ck}.mlp.fc2.bias"
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
    ) -> None:
        """Load the encoder weights from the safetensors checkpoint.

        The checkpoint is FP32. The loader casts each tensor to the encoder dtype.
        Every parameter must have a checkpoint tensor (strict load).
        """
        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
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
        sd = {k: as_dtype(v, self.config.torch_dtype) for k, v in sd.items()}
        if cpu_mode:
            # Some loaders give transposed views. Give each CPU tensor its own
            # dense storage, so a later module copy to a device keeps the layout.
            sd = {k: v.contiguous() for k, v in sd.items()}
        self.load_state_dict(sd, strict=True, assign=True)
