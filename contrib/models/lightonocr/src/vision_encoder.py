# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LightOnOCR vision encoder (BF16): Pixtral tower + LightOnOCR projector.

Architecture::

    patches -> patch matmul (Conv2d k=s=14) -> ln_pre (RMSNorm)
    -> 24 x [attention_norm -> attention (2D rope) -> + residual
             -> ffn_norm -> gated MLP -> + residual]
    -> projector norm (RMSNorm) -> 2x2 patch merge -> merging_layer
    -> linear_1 -> GELU (erf) -> linear_2
    -> scatter-write into the on-device encoder cache

All tensors are ``[num_blocks, block_size, hidden]``. One block holds one
image. The attention bounds keep each row inside the real patches of its
image. The CPU side orders the patches so that each 2x2 merge window is four
adjacent rows (see ``vision_preprocessing.py``).

The runner compiles this module as the "encoder" graph through
``get_encoder()`` of the composed model.

Comment markers:
  # >>> PARALLELISM: ... <<<   Tensor and data parallel code.
  # <-- MODEL-SPECIFIC: ...    LightOnOCR vision-specific choices.

PARALLELISM SHARDING:
  TP:  Attention heads and the MLP intermediate dim are sharded on the encoder
       TP group. o_proj and down_proj all-reduce. The patch matmul, the norms
       and the projector are replicated.
  DP:  The blocks scatter across the encoder DP group, and the merged output
       gathers back before the cache write.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import _ATTN_SEQ_ALIGN, LightOnOCRVisionConfig

HF_VISION_PREFIX = "model.vision_encoder"
HF_PROJECTOR_PREFIX = "model.vision_projection"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU through erf, traceable by torch.compile on Neuron."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


class LightOnOCRRMSNorm(nn.Module):
    """RMSNorm in float32, with the weight applied in the input dtype."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class LightOnOCRVisionAttention(nn.Module):
    """Pixtral self-attention: fused QKV, 2D rope, bounded flash attention.

    <-- MODEL-SPECIFIC: separate q/k/v/o projections in the checkpoint, no
    bias, no GQA, scale head_dim**-0.5, non-causal.
    """

    def __init__(self, config: LightOnOCRVisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: Encoder TP group and head sharding <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision num_attention_heads ({self.num_heads}) is not divisible "
                f"by the encoder TP size ({self.world_size}). Set an encoder "
                "tp_size that divides the head count."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        self.hd_per_rank = self.num_heads_per_rank * self.head_dim

        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * self.hd_per_rank, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.hd_per_rank, self.hidden_size, dtype=self.dtype)
        )

        set_weight_loader(
            self.qkv_weight,
            fused_qkv_weight_loader(
                q_size=self.hd_per_rank,
                kv_size=self.hd_per_rank,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.hd_per_rank,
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
        """Run the bounded attention of each block.

        Args:
            hidden_states: [num_blocks, block_size, hidden], already normalized.
            cos: [num_blocks, block_size, head_dim].
            sin: [num_blocks, block_size, head_dim].
            bound_min: [num_blocks, block_size, 1] int32, inclusive.
            bound_max: [num_blocks, block_size, 1] int32, exclusive.

        Returns:
            [num_blocks, block_size, hidden], after the TP all-reduce.
        """
        num_blocks, block_size, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)

        # >>> PARALLELISM: Each rank computes its own Q/K/V heads <<<
        qkv = NF.qkv_proj(hidden=hidden_states, qkv_weights=self.qkv_weight)
        hd = self.hd_per_rank
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        q = q.view(num_blocks, block_size, self.num_heads_per_rank, self.head_dim)
        k = k.view(num_blocks, block_size, self.num_heads_per_rank, self.head_dim)
        v = v.view(num_blocks, block_size, self.num_heads_per_rank, self.head_dim)

        # <-- MODEL-SPECIFIC: Pixtral 2D axial rope (rotate_half form)
        cos = cos.to(dtype=hidden_states.dtype).unsqueeze(2)
        sin = sin.to(dtype=hidden_states.dtype).unsqueeze(2)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # [NB, S, Nh, D] -> [NB * Nh, S, D]
        q = q.permute(0, 2, 1, 3).reshape(-1, block_size, self.head_dim)
        k = k.permute(0, 2, 1, 3).reshape(-1, block_size, self.head_dim)
        v = v.permute(0, 2, 1, 3).reshape(-1, block_size, self.head_dim)

        attn_bound_min = bound_min.repeat_interleave(self.num_heads_per_rank, dim=0)
        attn_bound_max = bound_max.repeat_interleave(self.num_heads_per_rank, dim=0)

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

        # [NB * Nh, S, D] -> [NB, Nh, D, S] for NF.o_proj
        attn_output = attn_output.view(
            num_blocks, self.num_heads_per_rank, block_size, self.head_dim
        ).permute(0, 1, 3, 2)
        output = NF.o_proj(attn_output, self.o_proj_weight)

        # >>> PARALLELISM: All-reduce across the encoder TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class LightOnOCRVisionMLP(nn.Module):
    """Pixtral gated MLP: down(act(gate(x)) * up(x)), no bias.

    >>> PARALLELISM: gate/up sharded on the output dim, down on the input
    dim, then a TP all-reduce. <<<
    """

    def __init__(self, config: LightOnOCRVisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.act_fn = ActFnType.SiLU if config.hidden_act == "silu" else ActFnType.GELU

        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Vision intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the encoder TP size ({self.world_size}). Set an "
                "encoder tp_size that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.intermediate_size_per_rank, dtype=self.dtype
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.intermediate_size_per_rank, dtype=self.dtype
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, self.hidden_size, dtype=self.dtype
            )
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the MLP on [num_blocks, block_size, hidden], already normalized."""
        num_blocks, block_size, hidden = hidden_states.shape
        flat = hidden_states.to(self.dtype).reshape(num_blocks * block_size, hidden)
        output = NF.mlp(
            flat,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            act_fn=self.act_fn,
        )
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output.view(num_blocks, block_size, hidden)


class LightOnOCRVisionLayer(nn.Module):
    """Pixtral pre-norm transformer layer."""

    def __init__(self, config: LightOnOCRVisionConfig):
        super().__init__()
        eps = config.vision_rms_norm_eps
        self.attention_norm = LightOnOCRRMSNorm(
            config.hidden_size, eps, config.torch_dtype
        )
        self.attention = LightOnOCRVisionAttention(config)
        self.ffn_norm = LightOnOCRRMSNorm(config.hidden_size, eps, config.torch_dtype)
        self.feed_forward = LightOnOCRVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states), cos, sin, bound_min, bound_max
        )
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states


class LightOnOCRProjector(nn.Module):
    """LightOnOCR projector: RMSNorm -> 2x2 patch merge -> 2-layer GELU MLP.

    The input rows of a block are in merge-window order. Each group of four
    adjacent rows is one 2x2 window in (ki, kj) row-major order. The HF
    unfold puts the feature c of the window position k at index c * 4 + k,
    so the merge is a view, a transpose and a reshape.

    The projector is small, so each rank keeps a full copy of its weights.
    """

    def __init__(self, config: LightOnOCRVisionConfig):
        super().__init__()
        dtype = config.torch_dtype
        hidden = config.hidden_size
        self.merge_unit = config.spatial_merge_size**2
        self.norm = LightOnOCRRMSNorm(hidden, config.projector_rms_norm_eps, dtype)
        # Weights are stored [in, out] so that the forward is x @ w.
        self.merging_weight = nn.Parameter(
            torch.empty(hidden * self.merge_unit, hidden, dtype=dtype)
        )
        self.linear_1_weight = nn.Parameter(
            torch.empty(hidden, config.out_hidden_size, dtype=dtype)
        )
        self.linear_2_weight = nn.Parameter(
            torch.empty(config.out_hidden_size, config.out_hidden_size, dtype=dtype)
        )
        for param in (self.merging_weight, self.linear_1_weight, self.linear_2_weight):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=param.shape[0],
                    num_shards=1,
                    is_storage_transposed=True,
                ),
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Merge [NB, S, hidden] into [NB, S // 4, out_hidden]."""
        num_blocks, block_size, hidden = hidden_states.shape
        if block_size % self.merge_unit != 0:
            raise ValueError(
                f"Block size {block_size} is not a multiple of the merge unit "
                f"({self.merge_unit}). Use a block size that is a multiple of it."
            )
        x = self.norm(hidden_states)
        merged = block_size // self.merge_unit
        # [NB, S/4, 4, d] -> [NB, S/4, d, 4] -> [NB, S/4, 4d] (index c * 4 + k)
        x = (
            x.view(num_blocks, merged, self.merge_unit, hidden)
            .transpose(-1, -2)
            .reshape(num_blocks, merged, self.merge_unit * hidden)
        )
        x = x @ self.merging_weight
        x = x @ self.linear_1_weight
        x = gelu(x)
        x = x @ self.linear_2_weight
        return x


class LightOnOCRVisionModel(nn.Module):
    """Pixtral vision tower and LightOnOCR projector with a cache write."""

    def __init__(self, config: LightOnOCRVisionConfig):
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        self.patch_dim = config.num_channels * config.patch_size**2

        # >>> PARALLELISM: Encoder DP group for block scatter/gather <<<
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
        )

        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        # <-- MODEL-SPECIFIC: Conv2d(k=s=patch, no bias) as a matmul on the
        #     flat (c, kh, kw) patches. Stored [patch_dim, hidden].
        self.patch_weight = nn.Parameter(
            torch.empty(self.patch_dim, config.hidden_size, dtype=dtype)
        )
        set_weight_loader(self.patch_weight, _patch_conv_weight_loader())

        self.ln_pre = LightOnOCRRMSNorm(
            config.hidden_size, config.vision_rms_norm_eps, dtype
        )
        self.layers = nn.ModuleList(
            [LightOnOCRVisionLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.projector = LightOnOCRProjector(config)
        self.spatial_merge_unit = config.spatial_merge_size**2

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
        """Encode the blocks and scatter-write them into the encoder cache.

        All shapes are static for one bucket. The CPU side sets the image
        content through the data values and the bounds.

        Args:
            pixel_values: [num_blocks, block_size, C * p * p].
            cos: [num_blocks, block_size, head_dim].
            sin: [num_blocks, block_size, head_dim].
            bound_min: [num_blocks, block_size, 1] int32.
            bound_max: [num_blocks, block_size, 1] int32.
            encoder_cache_buffer: [num_cache_blocks, cache_block_size, fat_dim]
                on-device cache (input-output alias).
            write_indices: [num_blocks * (block_size // 4)] int64 flat cache
                row (``cache_block * cache_block_size + offset``) of each
                merged output row. Rows of a pad block point at the scratch
                block.

        Returns:
            The updated encoder_cache_buffer.
        """
        # >>> PARALLELISM: DP scatter, each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            if pixel_values.shape[0] % self.dp_size != 0:
                raise ValueError(
                    f"num_blocks ({pixel_values.shape[0]}) is not divisible by "
                    f"the encoder dp_size ({self.dp_size})."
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

        # Pad the sequence up to _ATTN_SEQ_ALIGN. Pad rows have bounds 0/0 and
        # sit past every real bound_max, so no real row attends to them. The
        # merged pad rows are removed before the cache write.
        real_block_size = pixel_values.shape[1]
        padded_block_size = (
            (real_block_size + _ATTN_SEQ_ALIGN - 1) // _ATTN_SEQ_ALIGN
        ) * _ATTN_SEQ_ALIGN
        seq_pad = padded_block_size - real_block_size
        real_merged = real_block_size // self.spatial_merge_unit
        if seq_pad > 0:
            pixel_values = F.pad(pixel_values, (0, 0, 0, seq_pad))
            cos = F.pad(cos, (0, 0, 0, seq_pad))
            sin = F.pad(sin, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))

        hidden_states = pixel_values.to(self.patch_weight.dtype) @ self.patch_weight
        hidden_states = self.ln_pre(hidden_states)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, bound_min, bound_max)

        merged = self.projector(hidden_states)

        # Write zeros to each merged row that is not a full real merge window.
        # A real patch row r has r < bound_max. The pad rows (and the pad
        # blocks, with bound_max 0) attend to real patches, so their projector
        # output is not zero. Use torch.where, so a non-finite pad value also
        # becomes zero.
        num_blocks, num_merged_rows, _ = merged.shape
        window_last_row = (
            torch.arange(num_merged_rows, device=merged.device, dtype=torch.int32)
            * self.spatial_merge_unit
            + (self.spatial_merge_unit - 1)
        ).view(1, num_merged_rows, 1)
        window_bound = bound_max.view(
            num_blocks, num_merged_rows, self.spatial_merge_unit
        )[:, :, :1]
        merged = torch.where(
            window_last_row < window_bound, merged, torch.zeros_like(merged)
        )

        if seq_pad > 0:
            merged = merged[:, :real_merged]

        # >>> PARALLELISM: DP gather, combine the blocks of all DP ranks <<<
        if self.dp_size > 1:
            merged = self.dp_group.all_gather(merged, dim=0)

        # Split each flat row into (block, offset) and index the 3D buffer. An
        # in-place write through a reshaped view of the buffer does not reach
        # the aliased buffer on the device backend.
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
    def build_weight_mappings(num_hidden_layers: int) -> dict[str, str | list[str]]:
        """Map each vision parameter name to its HF checkpoint key(s)."""
        mappings: dict[str, str | list[str]] = {
            "patch_weight": f"{HF_VISION_PREFIX}.patch_conv.weight",
            "ln_pre.weight": f"{HF_VISION_PREFIX}.ln_pre.weight",
            "projector.norm.weight": f"{HF_PROJECTOR_PREFIX}.norm.weight",
            "projector.merging_weight": (
                f"{HF_PROJECTOR_PREFIX}.patch_merger.merging_layer.weight"
            ),
            "projector.linear_1_weight": f"{HF_PROJECTOR_PREFIX}.linear_1.weight",
            "projector.linear_2_weight": f"{HF_PROJECTOR_PREFIX}.linear_2.weight",
        }
        for i in range(num_hidden_layers):
            ours = f"layers.{i}"
            hf = f"{HF_VISION_PREFIX}.transformer.layers.{i}"
            mappings[f"{ours}.attention.qkv_weight"] = [
                f"{hf}.attention.q_proj.weight",
                f"{hf}.attention.k_proj.weight",
                f"{hf}.attention.v_proj.weight",
            ]
            mappings[f"{ours}.attention.o_proj_weight"] = (
                f"{hf}.attention.o_proj.weight"
            )
            mappings[f"{ours}.attention_norm.weight"] = f"{hf}.attention_norm.weight"
            mappings[f"{ours}.ffn_norm.weight"] = f"{hf}.ffn_norm.weight"
            mappings[f"{ours}.feed_forward.gate_proj_weight"] = (
                f"{hf}.feed_forward.gate_proj.weight"
            )
            mappings[f"{ours}.feed_forward.up_proj_weight"] = (
                f"{hf}.feed_forward.up_proj.weight"
            )
            mappings[f"{ours}.feed_forward.down_proj_weight"] = (
                f"{hf}.feed_forward.down_proj.weight"
            )
        return mappings

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
        cache_dir: str | None = None,
    ) -> list[str]:
        """Load the vision and projector weights from the HF checkpoint.

        Args:
            checkpoint_path: Local checkpoint directory or HF model id.
            device: Device of the loaded tensors.
            cpu_mode: Use the plain CPU loader, not the pipelined device loader.
            cache_dir: HF download directory for a model id.

        Returns:
            The names of the parameters that the checkpoint did not supply.
            The list is empty, because a missing parameter raises.
        """
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(self.config.num_hidden_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        loader = (
            checkpoint.load_sharded if cpu_mode else checkpoint.load_sharded_pipelined
        )
        sd = loader(
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
        ).state_dict
        for name, tensor in sd.items():
            if tensor.dtype != self.config.torch_dtype:
                sd[name] = tensor.to(self.config.torch_dtype)
        missing = [n for n, _ in self.named_parameters() if n not in sd]
        if missing:
            raise ValueError(
                f"The checkpoint did not supply {len(missing)} vision parameters, "
                f"for example {missing[:4]}. Check the vision weight mappings "
                "against the checkpoint keys."
            )
        self.load_state_dict(sd, strict=False, assign=True)
        return missing


def _patch_conv_weight_loader():
    """Load the [hidden, C, p, p] Conv2d weight as a [C * p * p, hidden] matrix."""
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    def transform(slices, rank):
        w = slices[0][:]  # [hidden, C, p, p]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)
