# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Audio Flamingo 3 audio encoder and projector (BF16).

The encoder is a Whisper-style transformer:
conv1 -> GELU -> conv2 (stride 2) -> GELU -> + learned positions ->
32 pre-norm layers -> average pool (2, 2) -> LayerNorm -> projector.

Block layout: one encoder block holds one 30-second window. The 1500 encoder
tokens of a window are padded to the attention block size (1536). The bounds
mask the padded keys of each block. A padded query still computes, but no
reader uses its output.

After the average pool and the projector, a window gives 750 embedding rows.
``write_indices`` maps each row to its row of the on-device encoder cache: a
real embedding goes to the cache row of its item, and every other row (the
pad tail of a partial window and the rows of a padding block) goes to the
scratch block.

Kernel paths:
  - QKV projection with the fused LayerNorm and bias: ``NF.qkv_proj``.
  - Bidirectional attention with bounds: ``NF.flash_attention``.
  - Output projection: ``NF.o_proj``.
  - FFN with the fused LayerNorm, the fc1 bias and exact GELU:
    ``NF.mlp(skip_gate=True)``, one call for each intermediate slice.

Precision of the row-parallel outputs: each kernel writes its partial sum in
bf16. The TP reduce, the bias add and the residual add run in fp32, and the
layer rounds to bf16 one time, at the residual add, as the bf16 reference
rounds its residual add.

These operations stay in torch: the two convolutions (as an im2col matrix
product), the average pool, the final LayerNorm, the bias adds after a reduce
and the projector (linear -> GELU -> linear). The projector changes the width
(1280 -> 3584), and ``NF.mlp`` needs an output width equal to its input width.

Parallelism: TP on the encoder TP group (heads, FFN intermediate and projector
hidden sharded). Optional DP over blocks on the encoder DP group.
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

from .audio_helpers import gelu
from .config import (
    NUM_MEL_FRAMES_PER_WINDOW,
    AudioFlamingo3AudioConfig,
    mlp_intermediate_slices,
)
from .weight_loaders import (
    audio_conv_weight_loader,
    audio_qkv_bias_loader,
    audio_qkv_weight_loader,
    bias_slice_loader,
    mlp_column_slice_loader,
    mlp_row_slice_loader,
)

# HF checkpoint prefixes.
HF_AUDIO_PREFIX = "audio_tower"
HF_PROJECTOR_PREFIX = "multi_modal_projector"


class AudioFlamingo3AudioAttention(nn.Module):
    """Bidirectional self-attention with bounds masking.

    ``self_attn_layer_norm`` is fused into the QKV projection. The checkpoint
    has no ``k_proj`` bias, so the fused bias holds zeros in the K slot.

    The output is fp32: the sum of the bf16 partial outputs of the ranks, plus
    the bias. The caller rounds it to bf16 at the residual add.
    """

    def __init__(self, config: AudioFlamingo3AudioConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.d_model = config.hidden_size
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: encoder TP group (separate from the text TP group) <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"Audio num_attention_heads ({self.num_heads}) is not divisible "
                f"by the encoder TP size ({self.world_size}). Set an encoder "
                f"tp_size that divides {self.num_heads}."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        self.norm = nn.LayerNorm(self.d_model, dtype=self.dtype)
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
        """Run attention on ``[num_blocks, block_size, d_model]``.

        Args:
            hidden_states: ``[num_blocks, block_size, d_model]``.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive key bound.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive key bound.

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


class AudioFlamingo3AudioMLP(nn.Module):
    """Non-gated FFN: LayerNorm -> fc1 + bias -> GELU -> fc2 -> reduce -> + bias.

    ``final_layer_norm`` and the fc1 bias are fused into ``NF.mlp``. The fc2
    bias is added after the TP reduce, so it is added one time only. The slice
    sum, the reduce and the fc2 bias add run in fp32, and the output is fp32.
    The caller rounds it to bf16 at the residual add.

    The CTE kernel holds at most 4096 intermediate columns. The weights are
    stored as intermediate slices (``mlp_intermediate_slices``). Each slice is
    one kernel call, and the sum of the slice outputs is the full output. At
    encoder TP 1 the 5120 columns give 2 slices. At encoder TP 2 one slice holds
    all 2560 columns.
    """

    def __init__(self, config: AudioFlamingo3AudioConfig) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        self.d_model = config.hidden_size
        dtype = config.torch_dtype
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Audio intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the encoder TP size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.slices = mlp_intermediate_slices(self.intermediate_size_per_rank)

        self.norm = nn.LayerNorm(self.d_model, dtype=dtype)
        self.up_proj_weights = nn.ParameterList()
        self.up_proj_biases = nn.ParameterList()
        self.down_proj_weights = nn.ParameterList()
        for start, end in self.slices:
            width = end - start
            up = nn.Parameter(torch.empty(self.d_model, width, dtype=dtype))
            up_b = nn.Parameter(torch.empty(width, dtype=dtype))
            down = nn.Parameter(torch.empty(width, self.d_model, dtype=dtype))
            set_weight_loader(
                up,
                mlp_column_slice_loader(self.intermediate_size_per_rank, start, end),
            )
            set_weight_loader(
                up_b, bias_slice_loader(self.intermediate_size_per_rank, start, end)
            )
            set_weight_loader(
                down,
                mlp_row_slice_loader(self.intermediate_size_per_rank, start, end),
            )
            self.up_proj_weights.append(up)
            self.up_proj_biases.append(up_b)
            self.down_proj_weights.append(down)
        self.down_proj_bias = nn.Parameter(torch.empty(self.d_model, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the FFN on ``[..., d_model]`` and return the same shape in fp32."""
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, self.d_model)
        output = None
        for i in range(len(self.slices)):
            # skip_gate=True computes act(x @ up_w + up_b) @ down_w. NF.mlp reads
            # gate_w for its shape only, so pass up_w in that slot.
            result = NF.mlp(
                flat,
                self.up_proj_weights[i],
                self.up_proj_weights[i],
                self.down_proj_weights[i],
                eps=self.norm.eps,
                ln_w=self.norm.weight.unsqueeze(0),
                skip_gate=True,
                act_fn=ActFnType.GELU,
                up_b=self.up_proj_biases[i].unsqueeze(0),
                norm_b=self.norm.bias.unsqueeze(0),
                norm_type=NormType.LAYER_NORM,
                column_tiling=False,
            )
            result = result.float()
            output = result if output is None else output + result
        # >>> PARALLELISM: row-parallel fc2 -> fp32 reduce, then the bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return (output + self.down_proj_bias.float()).view(shape)


class AudioFlamingo3AudioEncoderLayer(nn.Module):
    """One pre-norm encoder layer. Each sub-module owns its LayerNorm.

    Each sub-module returns fp32. The residual add runs in fp32 and rounds to
    the layer dtype one time, as the bf16 reference rounds its residual add.
    """

    def __init__(self, config: AudioFlamingo3AudioConfig) -> None:
        super().__init__()
        self.self_attn = AudioFlamingo3AudioAttention(config)
        self.mlp = AudioFlamingo3AudioMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        attn_output = self.self_attn(hidden_states, bound_min, bound_max)
        hidden_states = (hidden_states.float() + attn_output).to(dtype)
        return (hidden_states.float() + self.mlp(hidden_states)).to(dtype)


class AudioFlamingo3Projector(nn.Module):
    """Projector: linear_1 -> GELU -> linear_2, with bias, TP sharded.

    linear_1 is column parallel and linear_2 is row parallel. The linear_2 bias
    is added after the reduce.
    """

    def __init__(self, in_dim: int, out_dim: int, dtype: torch.dtype, tp_group) -> None:
        super().__init__()
        self.tp_group = tp_group
        self.world_size = tp_group.world_size
        if out_dim % self.world_size != 0:
            raise ValueError(
                f"Projector width ({out_dim}) is not divisible by the encoder "
                f"TP size ({self.world_size})."
            )
        self.hidden_per_rank = out_dim // self.world_size
        self.linear_1_weight = nn.Parameter(
            torch.empty(in_dim, self.hidden_per_rank, dtype=dtype)
        )
        self.linear_1_bias = nn.Parameter(
            torch.empty(self.hidden_per_rank, dtype=dtype)
        )
        self.linear_2_weight = nn.Parameter(
            torch.empty(self.hidden_per_rank, out_dim, dtype=dtype)
        )
        self.linear_2_bias = nn.Parameter(torch.empty(out_dim, dtype=dtype))

        set_weight_loader(
            self.linear_1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.hidden_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.linear_1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.hidden_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.linear_2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.hidden_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = gelu(x @ self.linear_1_weight + self.linear_1_bias)
        out = h @ self.linear_2_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out + self.linear_2_bias


class AudioFlamingo3Encoder(nn.Module):
    """Audio encoder plus projector. It writes into the encoder cache.

    Args:
        config: Audio sub-config.
        output_dim: Projector output width (the text hidden size).
    """

    def __init__(self, config: AudioFlamingo3AudioConfig, output_dim: int) -> None:
        super().__init__()
        self.config = config
        self.output_dim = output_dim
        dtype = config.torch_dtype
        d_model = config.hidden_size

        # >>> PARALLELISM: encoder TP and DP groups <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        # <-- MODEL-SPECIFIC: Whisper conv stem, packed for im2col.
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
            [
                AudioFlamingo3AudioEncoderLayer(config)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(d_model, dtype=dtype)
        self.projector = AudioFlamingo3Projector(
            d_model, output_dim, dtype, self.tp_group
        )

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
        """Encode audio windows and write the embeddings into the cache.

        Args:
            input_features: ``[num_blocks, num_mel_bins, 3000]`` mel windows.
                A padding block holds zeros.
            bound_min: ``[num_blocks, block_size, 1]`` int32. Zero for all rows.
            bound_max: ``[num_blocks, block_size, 1]`` int32. The conv output
                length of the window for all rows. Zero for a padding block.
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
                f"input_features has {num_frames} mel frames in each window. "
                f"Pad each window to {NUM_MEL_FRAMES_PER_WINDOW} frames."
            )
        if block_size < window_tokens:
            raise ValueError(
                f"The bounds block size ({block_size}) is smaller than one "
                f"window ({window_tokens} tokens)."
            )

        # Step 1: conv stem and positions. [nb, 1500, d_model]
        x = input_features.to(self.conv1_weight.dtype)
        x = gelu(self._conv_im2col(x, self.conv1_weight, self.conv1_bias, 1))
        x = gelu(
            self._conv_im2col(x.transpose(1, 2), self.conv2_weight, self.conv2_bias, 2)
        )
        x = x + self.embed_positions[:window_tokens]

        # Step 2: pad each window to the attention block size.
        x = F.pad(x, (0, 0, 0, block_size - window_tokens))

        # >>> PARALLELISM: DP scatter over blocks <<<
        if self.dp_size > 1:
            x = shard_select(x, 0, self.dp_group)
            bound_min = shard_select(bound_min, 0, self.dp_group)
            bound_max = shard_select(bound_max, 0, self.dp_group)

        # Step 3: transformer layers.
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)

        # Step 4: average pool (kernel 2, stride 2), final norm, projector.
        local_blocks = x.shape[0]
        x = x[:, :window_tokens].reshape(local_blocks, window_embeds, 2, -1).mean(2)
        x = self.layer_norm(x)
        x = self.projector(x)  # [nb, 750, output_dim]

        # >>> PARALLELISM: DP gather <<<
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
                x.reshape(-1, self.output_dim).to(encoder_cache_buffer.dtype),
            )
            return encoder_cache_buffer
        return x

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_weight_mappings(
        cls, num_layers: int, num_mlp_slices: int
    ) -> dict[str, str | list[str]]:
        """Map each parameter name to its checkpoint key or keys.

        Args:
            num_layers: Encoder layers.
            num_mlp_slices: Intermediate slices of each encoder MLP. All slices
                read the same checkpoint key. Each slice loader keeps its part.
        """
        p, pp = HF_AUDIO_PREFIX, HF_PROJECTOR_PREFIX
        mappings: dict[str, str | list[str]] = {
            "conv1_weight": f"{p}.conv1.weight",
            "conv1_bias": f"{p}.conv1.bias",
            "conv2_weight": f"{p}.conv2.weight",
            "conv2_bias": f"{p}.conv2.bias",
            "embed_positions": f"{p}.embed_positions.weight",
            "layer_norm.weight": f"{p}.layer_norm.weight",
            "layer_norm.bias": f"{p}.layer_norm.bias",
            "projector.linear_1_weight": f"{pp}.linear_1.weight",
            "projector.linear_1_bias": f"{pp}.linear_1.bias",
            "projector.linear_2_weight": f"{pp}.linear_2.weight",
            "projector.linear_2_bias": f"{pp}.linear_2.bias",
        }
        for i in range(num_layers):
            lp, cp = f"layers.{i}", f"{p}.layers.{i}"
            mappings[f"{lp}.self_attn.norm.weight"] = (
                f"{cp}.self_attn_layer_norm.weight"
            )
            mappings[f"{lp}.self_attn.norm.bias"] = f"{cp}.self_attn_layer_norm.bias"
            mappings[f"{lp}.self_attn.qkv_weight"] = [
                f"{cp}.self_attn.q_proj.weight",
                f"{cp}.self_attn.k_proj.weight",
                f"{cp}.self_attn.v_proj.weight",
            ]
            # The checkpoint has no k_proj bias. The loader adds zeros.
            mappings[f"{lp}.self_attn.qkv_bias"] = [
                f"{cp}.self_attn.q_proj.bias",
                f"{cp}.self_attn.v_proj.bias",
            ]
            mappings[f"{lp}.self_attn.proj_weight"] = f"{cp}.self_attn.out_proj.weight"
            mappings[f"{lp}.self_attn.proj_bias"] = f"{cp}.self_attn.out_proj.bias"
            mappings[f"{lp}.mlp.norm.weight"] = f"{cp}.final_layer_norm.weight"
            mappings[f"{lp}.mlp.norm.bias"] = f"{cp}.final_layer_norm.bias"
            for s in range(num_mlp_slices):
                mappings[f"{lp}.mlp.up_proj_weights.{s}"] = f"{cp}.fc1.weight"
                mappings[f"{lp}.mlp.up_proj_biases.{s}"] = f"{cp}.fc1.bias"
                mappings[f"{lp}.mlp.down_proj_weights.{s}"] = f"{cp}.fc2.weight"
            mappings[f"{lp}.mlp.down_proj_bias"] = f"{cp}.fc2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: str = "cpu", cache_dir: str | None = None
    ) -> None:
        """Load the encoder and projector weights from a safetensors checkpoint."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        mappings = self.build_weight_mappings(
            self.config.num_hidden_layers, len(self.layers[0].mlp.slices)
        )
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
