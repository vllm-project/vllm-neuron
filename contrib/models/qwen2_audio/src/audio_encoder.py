# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2-Audio audio encoder and projector (BF16).

The encoder is a Whisper-large-v3 style transformer:
conv1 -> GELU -> conv2 (stride 2) -> GELU -> + learned positions -> 32 pre-LN
layers -> AvgPool1d(2, 2) -> LayerNorm -> multi-modal projector (1280 -> 4096).

Block layout: one encoder block holds one clip (one 30-second window). The
processor pads each clip to 3000 mel frames, so the conv stem gives 1500
encoder tokens. The encoder pads them to the attention block size (1536). The
bounds mask the keys at and after the valid token count of the clip, as the HF
attention mask does. A padded query still computes, but no reader uses its
output.

After the average pool and the projector, a clip gives 750 embedding rows.
``write_indices`` maps each row to its row of the on-device encoder cache: a
real embedding goes to the cache row of its clip, and every other row (the pad
tail of a clip and the rows of a padding block) goes to the scratch block.

Kernel paths:
  - QKV projection with the fused LayerNorm and bias: ``NF.qkv_proj``.
  - Bidirectional attention with bounds: ``NF.flash_attention``.
  - Output projection: ``NF.o_proj``.
  - FFN with the fused LayerNorm, the fc1 bias and exact GELU:
    ``NF.mlp(skip_gate=True)``.

Precision of the row-parallel outputs: each kernel writes its partial sum in
bf16. The TP reduce, the bias add and the residual add run in fp32, and the
layer rounds to bf16 one time, at the residual add, as the bf16 reference
rounds its residual add.

These operations stay in torch: the two convolutions (as an im2col matrix
product), the average pool, the final LayerNorm and the projector, which is
replicated on each rank.

Parallelism: TP on the encoder TP group (heads and FFN intermediate sharded).
Optional DP over blocks on the encoder DP group.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
    shard_select,
)
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import NUM_MEL_FRAMES_PER_WINDOW, Qwen2AudioAudioConfig
from .weight_loaders import (
    audio_conv_weight_loader,
    audio_qkv_bias_loader,
    audio_qkv_weight_loader,
)

# HF checkpoint prefixes.
HF_AUDIO_TOWER_PREFIX = "audio_tower"
HF_PROJECTOR_PREFIX = "multi_modal_projector"


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in plain torch ops, so that Dynamo traces it.

    The function computes in FP32 and rounds to the input dtype once, as
    ``torch.nn.functional.gelu`` does for a BF16 input.

    Example:
        >>> float(gelu(torch.tensor(0.0)))
        0.0
    """
    y = x.float()
    return (0.5 * y * (1.0 + torch.erf(y * 0.7071067811865476))).to(x.dtype)


# =============================================================================
# Attention
# =============================================================================


class Qwen2AudioEncoderAttention(nn.Module):
    """Bidirectional encoder self-attention with bounds masking.

    ``self_attn_layer_norm`` is fused into the QKV projection. The checkpoint
    has no ``k_proj`` bias, so the fused bias holds zeros in the K slot.

    The output is fp32: the sum of the bf16 partial outputs of the ranks, plus
    the bias. The caller rounds it to bf16 at the residual add.
    """

    def __init__(self, config: Qwen2AudioAudioConfig) -> None:
        super().__init__()
        self.num_heads = config.encoder_attention_heads
        self.d_model = config.d_model
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: encoder TP group (not the text TP group) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Encoder attention heads ({self.num_heads}) do not divide by the "
                f"encoder tp_size ({self.world_size}). Set an encoder tp_size "
                f"that divides {self.num_heads}."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        # self_attn_layer_norm. The QKV kernel fuses it.
        self.norm = nn.LayerNorm(self.d_model, eps=1e-5, dtype=self.dtype)
        self.qkv_weight = nn.Parameter(
            torch.empty(self.d_model, 3 * hd, dtype=self.dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=self.dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, self.d_model, dtype=self.dtype))
        self.proj_bias = nn.Parameter(torch.empty(self.d_model, dtype=self.dtype))

        set_weight_loader(
            self.qkv_weight,
            audio_qkv_weight_loader(self.num_heads_per_rank, self.head_dim),
        )
        set_weight_loader(
            self.qkv_bias,
            audio_qkv_bias_loader(self.num_heads_per_rank, self.head_dim),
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
        """Run the attention on ``[num_blocks, block_size, d_model]``.

        Args:
            hidden_states: ``[num_blocks, block_size, d_model]``.
            bound_min: ``[num_blocks, block_size, 1]`` int32 inclusive key bound.
            bound_max: ``[num_blocks, block_size, 1]`` int32 exclusive key bound.

        Returns:
            ``[num_blocks, block_size, d_model]`` in fp32.
        """
        num_blocks, block_size, _ = hidden_states.shape
        nh, dh = self.num_heads_per_rank, self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            norm_weights=self.norm.weight.unsqueeze(0),
            eps=self.norm.eps,
            norm_type=NormType.LAYER_NORM,
            bias=self.qkv_bias.unsqueeze(0),
            norm_b=self.norm.bias.unsqueeze(0),
        )
        hd = nh * dh
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        # [nb, S, nh * dh] -> [nb * nh, S, dh]
        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return (
                t.view(num_blocks, block_size, nh, dh)
                .permute(0, 2, 1, 3)
                .reshape(num_blocks * nh, block_size, dh)
            )

        q, k, v = to_heads(q), to_heads(k), to_heads(v)

        # <-- MODEL-SPECIFIC: bidirectional attention, key bounds per block.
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

        # [nb * nh, dh, S] -> [nb, nh, dh, S] for NF.o_proj
        attn_output = attn_output.view(num_blocks, nh, dh, block_size)
        output = NF.o_proj(attn_output, self.proj_weight).float()  # [nb, S, H]

        # >>> PARALLELISM: row-parallel out_proj -> fp32 reduce, then the bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.proj_bias.float()


# =============================================================================
# MLP
# =============================================================================


class Qwen2AudioEncoderMLP(nn.Module):
    """Non-gated FFN: LayerNorm -> fc1 + bias -> GELU -> fc2 -> reduce -> + bias.

    ``final_layer_norm`` and the fc1 bias are fused into ``NF.mlp``. fc1 is
    column-parallel and fc2 is row-parallel. The fc2 bias is added after the
    TP reduce, so the sum holds one copy of the bias. The reduce and the fc2
    bias add run in fp32, and the output is fp32. The caller rounds it to bf16
    at the residual add.
    """

    def __init__(self, config: Qwen2AudioAudioConfig) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.d_model = config.d_model
        if config.encoder_ffn_dim % self.world_size != 0:
            raise ValueError(
                f"encoder_ffn_dim ({config.encoder_ffn_dim}) does not divide by the "
                f"encoder tp_size ({self.world_size}). Change the encoder tp_size."
            )
        self.intermediate_size_per_rank = config.encoder_ffn_dim // self.world_size
        dtype = config.torch_dtype

        self.norm = nn.LayerNorm(self.d_model, eps=1e-5, dtype=dtype)
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.d_model, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.up_proj_bias = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, self.d_model, dtype=dtype)
        )
        self.down_proj_bias = nn.Parameter(torch.empty(self.d_model, dtype=dtype))

        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.up_proj_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
            ),
        )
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
        """Run the FFN on ``[..., d_model]`` and return the same shape in fp32."""
        shape = hidden_states.shape
        # skip_gate=True computes act(x @ up_w + up_b) @ down_w. NF.mlp reads
        # gate_w for its shape only, so pass up_w in that slot.
        output = NF.mlp(
            hidden_states.reshape(-1, self.d_model),
            self.up_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            eps=self.norm.eps,
            ln_w=self.norm.weight.unsqueeze(0),
            skip_gate=True,
            act_fn=ActFnType.GELU,
            up_b=self.up_proj_bias.unsqueeze(0),
            norm_b=self.norm.bias.unsqueeze(0),
            norm_type=NormType.LAYER_NORM,
            column_tiling=False,
        ).float()
        # >>> PARALLELISM: row-parallel fc2 -> fp32 reduce, then the bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return (output + self.down_proj_bias.float()).view(shape)


# =============================================================================
# Encoder layer and encoder
# =============================================================================


class Qwen2AudioEncoderLayer(nn.Module):
    """One pre-LN encoder layer. Each sub-module owns its LayerNorm.

    Each sub-module returns fp32. The residual add runs in fp32 and rounds to
    the layer dtype one time, as the bf16 reference rounds its residual add.
    """

    def __init__(self, config: Qwen2AudioAudioConfig) -> None:
        super().__init__()
        self.attn = Qwen2AudioEncoderAttention(config)
        self.mlp = Qwen2AudioEncoderMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        attn_output = self.attn(hidden_states, bound_min, bound_max)
        hidden_states = (hidden_states.float() + attn_output).to(dtype)
        return (hidden_states.float() + self.mlp(hidden_states)).to(dtype)


class Qwen2AudioEncoder(nn.Module):
    """Qwen2-Audio audio tower plus the multi-modal projector.

    It writes the projected audio embeddings into the encoder cache.

    Args:
        config: The audio sub-config. It reads d_model, the layer and head
            counts, num_mel_bins, max_source_positions, output_dim and
            torch_dtype.
    """

    def __init__(self, config: Qwen2AudioAudioConfig) -> None:
        super().__init__()
        self.config = config
        dtype = config.torch_dtype
        d_model = config.d_model

        # >>> PARALLELISM: encoder TP and DP groups <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        # <-- MODEL-SPECIFIC: Whisper conv stem, packed for im2col. The stem is
        #     replicated on each rank.
        self.conv1_weight = nn.Parameter(
            torch.empty(3 * config.num_mel_bins, d_model, dtype=dtype)
        )
        self.conv1_bias = nn.Parameter(torch.empty(d_model, dtype=dtype))
        self.conv2_weight = nn.Parameter(torch.empty(3 * d_model, d_model, dtype=dtype))
        self.conv2_bias = nn.Parameter(torch.empty(d_model, dtype=dtype))
        set_weight_loader(self.conv1_weight, audio_conv_weight_loader())
        set_weight_loader(self.conv2_weight, audio_conv_weight_loader())

        self.embed_positions = nn.Parameter(
            torch.empty(config.max_source_positions, d_model, dtype=dtype)
        )
        self.layers = nn.ModuleList(
            [Qwen2AudioEncoderLayer(config) for _ in range(config.encoder_layers)]
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-5, dtype=dtype)
        # multi_modal_projector.linear, replicated on each rank.
        self.proj = nn.Linear(d_model, config.output_dim, dtype=dtype)

    @staticmethod
    def _conv_im2col(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, stride: int
    ) -> torch.Tensor:
        """Run a Conv1d (kernel 3, padding 1) as one matrix product.

        Args:
            x: ``[B, C_in, T]``.
            weight: ``[3 * C_in, C_out]`` from ``audio_conv_weight_loader``.
            bias: ``[C_out]``.
            stride: 1 or 2.

        Returns:
            ``[B, T_out, C_out]`` with ``T_out = (T - 1) // stride + 1``.
        """
        batch, channels, length = x.shape
        out_len = (length - 1) // stride + 1
        padded = F.pad(x, (1, 1)).transpose(1, 2)  # [B, T + 2, C_in]
        patches = torch.cat(
            [
                padded[:, tap : tap + stride * (out_len - 1) + 1 : stride, :]
                for tap in range(3)
            ],
            dim=-1,
        )  # [B, T_out, 3 * C_in]
        out = torch.addmm(bias, patches.reshape(-1, 3 * channels), weight)
        return out.view(batch, out_len, -1)

    def forward(
        self,
        input_features: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        write_indices: torch.Tensor | None = None,
        encoder_cache_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode the clips and write the embeddings into the cache.

        Args:
            input_features: ``[num_blocks, num_mel_bins, 3000]`` log-mel. A
                padding block holds zeros.
            bound_min: ``[num_blocks, block_size, 1]`` int32. Zero for all rows.
            bound_max: ``[num_blocks, block_size, 1]`` int32. The conv output
                length of the clip for all rows. 1500 for a padding block.
            write_indices: ``[num_blocks * 750]`` int64 flat cache row of each
                output row (block-major).
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                output_dim]`` on-device cache. The encoder writes in place.

        Returns:
            The updated cache buffer. Without a cache, the embeddings
            ``[num_blocks, 750, output_dim]``.
        """
        num_blocks, _, num_frames = input_features.shape
        block_size = bound_min.shape[1]
        window_tokens = self.config.window_tokens
        window_embeds = self.config.window_embeds
        if num_frames != NUM_MEL_FRAMES_PER_WINDOW:
            raise ValueError(
                f"input_features has {num_frames} mel frames in each clip. Pad "
                f"each clip to {NUM_MEL_FRAMES_PER_WINDOW} frames."
            )
        if block_size < window_tokens:
            raise ValueError(
                f"The bounds block size ({block_size}) is smaller than one clip "
                f"({window_tokens} encoder tokens)."
            )

        # >>> PARALLELISM: DP scatter. Each rank takes its slice of blocks. <<<
        # The blocks are independent. Shard before the convolutions, so each
        # rank runs the stem on its own clips only.
        if self.dp_size > 1:
            if num_blocks % self.dp_size != 0:
                raise ValueError(
                    f"num_blocks ({num_blocks}) is not a multiple of the encoder "
                    f"dp_size ({self.dp_size}). Pad the blocks to a multiple of "
                    "dp_size."
                )
            input_features = shard_select(input_features, 0, self.dp_group)
            bound_min = shard_select(bound_min, 0, self.dp_group)
            bound_max = shard_select(bound_max, 0, self.dp_group)

        # Step 1: conv stem and positions. [nb, 1500, d_model]
        x = input_features.to(self.conv1_weight.dtype)
        x = gelu(self._conv_im2col(x, self.conv1_weight, self.conv1_bias, 1))
        x = gelu(
            self._conv_im2col(x.transpose(1, 2), self.conv2_weight, self.conv2_bias, 2)
        )
        x = x + self.embed_positions[:window_tokens]

        # Step 2: pad each clip to the attention block size (1500 -> 1536).
        x = F.pad(x, (0, 0, 0, block_size - window_tokens))

        # Step 3: transformer layers.
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)

        # Step 4: <-- MODEL-SPECIFIC: AvgPool1d(2, 2) over the 1500 tokens,
        #     then the final LayerNorm and the projector.
        local_blocks = x.shape[0]
        x = (
            x[:, :window_tokens]
            .float()
            .reshape(local_blocks, window_embeds, 2, -1)
            .mean(2)
            .to(self.layer_norm.weight.dtype)
        )
        x = self.layer_norm(x)
        x = self.proj(x)  # [nb_local, 750, output_dim]

        # >>> PARALLELISM: DP gather. The cache write needs all blocks. <<<
        if self.dp_size > 1:
            x = self.dp_group.all_gather(x, dim=0)

        # Step 5: write each output row to its cache row. Index the 3D buffer
        # with (block, offset): an in-place write through a reshaped view does
        # not reach the aliased buffer on the device backend.
        if encoder_cache_buffer is not None:
            if write_indices is None:
                raise ValueError("A cache write needs write_indices.")
            cache_block_size = encoder_cache_buffer.shape[1]
            encoder_cache_buffer.index_put_(
                (write_indices // cache_block_size, write_indices % cache_block_size),
                x.reshape(-1, self.config.output_dim).to(encoder_cache_buffer.dtype),
            )
            return encoder_cache_buffer
        return x

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(cls, encoder_layers: int) -> dict[str, str | list[str]]:
        """Map each encoder parameter name to its checkpoint key or keys.

        A list value fuses the tensors of the list (the QKV weight and bias).
        """
        p = HF_AUDIO_TOWER_PREFIX
        mappings: dict[str, str | list[str]] = {
            "conv1_weight": f"{p}.conv1.weight",
            "conv1_bias": f"{p}.conv1.bias",
            "conv2_weight": f"{p}.conv2.weight",
            "conv2_bias": f"{p}.conv2.bias",
            "embed_positions": f"{p}.embed_positions.weight",
            "layer_norm.weight": f"{p}.layer_norm.weight",
            "layer_norm.bias": f"{p}.layer_norm.bias",
            "proj.weight": f"{HF_PROJECTOR_PREFIX}.linear.weight",
            "proj.bias": f"{HF_PROJECTOR_PREFIX}.linear.bias",
        }
        for i in range(encoder_layers):
            lp, cp = f"layers.{i}", f"{p}.layers.{i}"
            mappings[f"{lp}.attn.norm.weight"] = f"{cp}.self_attn_layer_norm.weight"
            mappings[f"{lp}.attn.norm.bias"] = f"{cp}.self_attn_layer_norm.bias"
            mappings[f"{lp}.attn.qkv_weight"] = [
                f"{cp}.self_attn.q_proj.weight",
                f"{cp}.self_attn.k_proj.weight",
                f"{cp}.self_attn.v_proj.weight",
            ]
            # The checkpoint has no k_proj.bias. The loader adds a zero K bias.
            mappings[f"{lp}.attn.qkv_bias"] = [
                f"{cp}.self_attn.q_proj.bias",
                f"{cp}.self_attn.v_proj.bias",
            ]
            mappings[f"{lp}.attn.proj_weight"] = f"{cp}.self_attn.out_proj.weight"
            mappings[f"{lp}.attn.proj_bias"] = f"{cp}.self_attn.out_proj.bias"
            mappings[f"{lp}.mlp.norm.weight"] = f"{cp}.final_layer_norm.weight"
            mappings[f"{lp}.mlp.norm.bias"] = f"{cp}.final_layer_norm.bias"
            mappings[f"{lp}.mlp.up_proj_weight"] = f"{cp}.fc1.weight"
            mappings[f"{lp}.mlp.up_proj_bias"] = f"{cp}.fc1.bias"
            mappings[f"{lp}.mlp.down_proj_weight"] = f"{cp}.fc2.weight"
            mappings[f"{lp}.mlp.down_proj_bias"] = f"{cp}.fc2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: str = "cpu", cache_dir: str | None = None
    ) -> None:
        """Load the encoder and projector weights on the encoder TP group."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        mappings = self.build_weight_mappings(self.config.encoder_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        sd = checkpoint.load_sharded(
            rank=self.tp_group.rank_in_group,
            world_size=self.tp_group.world_size,
            model=self,
            mappings=mappings,
            device=device,
        ).state_dict
        for name, tensor in sd.items():
            if tensor.dtype != self.config.torch_dtype:
                sd[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(sd, strict=False, assign=True)
