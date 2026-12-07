# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Bee vision tower (SigLIP), projector and anyres packing (BF16).

Data flow, all with static shapes from the encoder bucket:

  pixel patches [nb, 729, 588]
    -> patch embedding (matmul) + learned position embedding
    -> 26 SigLIP encoder layers (pre-norm LayerNorm, attention, GELU-tanh MLP)
    -> projector (LayerNorm -> linear_1 -> GELU (erf) -> linear_2)
    -> anyres pack: 4-tap gather (unpad, bilinear downscale, newline column)
    -> scatter write into the on-device encoder cache with index_put_

One attention block holds one 384x384 tile (729 patch tokens). The encoder pads
each block to 768 rows, because the packed attention kernel reads the bounds in
tiles of 128 rows. Pad rows have bounds 0/0 and the encoder drops them before
the projector output is packed.

The HF model takes ``hidden_states[-1]`` of the SigLIP encoder. This is the
output of the last encoder layer before ``post_layernorm``, so this tower does
not apply ``post_layernorm`` (and does not load its weights).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Bee specific.

PARALLELISM SHARDING (encoder TP group, independent of the text TP group):
  Attention heads, MLP intermediate and projector intermediate are sharded.
  The sequence is not sharded. Each rank computes all tiles.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_neuron.functional as NF
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_encoder_tp_group
from vllm_neuron.utils.dynamo_graph import allow_in_graph_cacheable
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import BeeConfig, BeeVisionConfig

# The packed attention kernel loads bounds in tiles of 128 rows. Pad the
# attention sequence to a multiple of this value.
_ATTN_SEQ_ALIGN = 128

# The o_proj kernel contracts over N x D with D <= 128. Pad a sharded
# intermediate dimension to a multiple of this value.
_GEMM_CONTRACT_TILE = 128

HF_VISION_PREFIX = "model.vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "model.multi_modal_projector"
HF_NEWLINE_KEY = "model.image_newline"


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


@allow_in_graph_cacheable
def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """GELU with the tanh approximation (SigLIP ``gelu_pytorch_tanh``)."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@allow_in_graph_cacheable
def gelu_erf(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU with erf (HF ``GELUActivation`` of the Bee projector)."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


# ---------------------------------------------------------------------------
# GEMM through the o_proj kernel
# ---------------------------------------------------------------------------


def _gemm_bsh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute ``x @ weight (+ bias)`` for ``x [B, S, K]`` with the NF.o_proj kernel.

    NF.o_proj contracts an attention output ``[B, N, D, S]`` with a weight
    ``[N * D, H]``. This is a dense GEMM. Split K into N tiles of 128 rows (or
    one tile when K <= 128) and transpose x into that layout. A bias ``[H]``
    goes to the kernel as ``[1, H]``.
    """
    B, S, K = x.shape
    d = _GEMM_CONTRACT_TILE if K % _GEMM_CONTRACT_TILE == 0 else K
    n = K // d
    active = x.view(B, S, n, d).permute(0, 2, 3, 1)  # [B, N, D, S]
    if bias is not None:
        bias = bias.unsqueeze(0)
    return NF.o_proj(active, weight, bias)  # [B, S, H]


def _padded_shard(size: int, world_size: int) -> int:
    per_rank = size // world_size
    return math.ceil(per_rank / _GEMM_CONTRACT_TILE) * _GEMM_CONTRACT_TILE


def _sharded_padded_loader(
    shard_dim: int, shard_size: int, padded_size: int
) -> SafetensorsWeightLoader:
    """Shard a transposed 2D HF Linear weight (or a 1D bias) and zero-pad the shard.

    ``shard_dim`` is the dimension of the parameter (input x output layout). The
    zero pad adds intermediate columns (or rows) that give zero output, so the
    result is exact.
    """

    def transform(slices, rank):
        t = slices[0]
        shape = t.get_shape()
        start, end = rank * shard_size, (rank + 1) * shard_size
        if len(shape) == 1:
            out = t[start:end]
            return F.pad(out, (0, padded_size - shard_size))
        # HF Linear stores [out, in]. The parameter is [in, out].
        if shard_dim == 1:
            out = t[start:end, :].T
            return F.pad(out, (0, padded_size - shard_size))
        out = t[:, start:end].T
        return F.pad(out, (0, 0, 0, padded_size - shard_size))

    return SafetensorsWeightLoader(transform=transform)


def _vision_qkv_loader(hd: int, *, is_bias: bool) -> SafetensorsWeightLoader:
    """Fuse the separate HF q/k/v projections into one per-rank QKV tensor.

    Rank r takes rows ``[r*hd, (r+1)*hd)`` of each of q, k and v. The weight
    result is transposed to ``[H, 3*hd]`` for NF.qkv_proj.
    """

    def transform(slices, rank):
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]
        fused = torch.cat(parts, dim=0)
        return fused if is_bias else fused.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


# ---------------------------------------------------------------------------
# SigLIP encoder layer
# ---------------------------------------------------------------------------


class BeeVisionAttention(nn.Module):
    """SigLIP bidirectional self-attention with per-tile bounds masking.

    Parallelism: Q/K/V heads sharded across the encoder TP group. The output
    projection is row-parallel, then all-reduced, then the bias is added.
    """

    def __init__(self, config: BeeVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = self.head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Encoder TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"Vision head count {config.num_attention_heads} does not divide by "
                f"the encoder TP degree {self.world_size}. Use an encoder TP degree "
                "that divides the head count."
            )
        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * hd, dtype=dtype)
        )
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(hd, self.hidden_size, dtype=dtype)
        )
        self.out_proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))

        set_weight_loader(self.qkv_weight, _vision_qkv_loader(hd, is_bias=False))
        set_weight_loader(self.qkv_bias, _vision_qkv_loader(hd, is_bias=True))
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
        """Args: hidden_states ``[nb, S, H]``, bounds ``[nb, S, 1]`` int32."""
        nb, S, _ = hidden_states.shape
        n = self.num_heads_per_rank
        hd = n * self.head_dim

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        q = qkv[:, :, :hd].view(nb, S, n, self.head_dim)
        k = qkv[:, :, hd : 2 * hd].view(nb, S, n, self.head_dim)
        v = qkv[:, :, 2 * hd :].view(nb, S, n, self.head_dim)

        # [nb, S, n, d] -> [nb * n, S, d]
        q = q.permute(0, 2, 1, 3).reshape(nb * n, S, self.head_dim)
        k = k.permute(0, 2, 1, 3).reshape(nb * n, S, self.head_dim)
        v = v.permute(0, 2, 1, 3).reshape(nb * n, S, self.head_dim)

        # <-- MODEL-SPECIFIC: SigLIP attention is bidirectional, with no RoPE.
        attn = NF.flash_attention(
            q,
            k,
            v,
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min.repeat_interleave(n, dim=0),
            bound_max=bound_max.repeat_interleave(n, dim=0),
        )

        # [nb * n, S, d] -> [nb, n, d, S] for NF.o_proj
        attn = attn.view(nb, n, S, self.head_dim).permute(0, 1, 3, 2)
        output = NF.o_proj(attn, self.out_proj_weight)

        # >>> PARALLELISM: Row-parallel all-reduce, then the bias <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output + self.out_proj_bias


class BeeVisionMLP(nn.Module):
    """SigLIP MLP: fc1 -> GELU (tanh) -> fc2.

    Parallelism: fc1 column-parallel and fc2 row-parallel on the encoder TP
    group. The per-rank intermediate (4304 / TP) is zero-padded to a multiple of
    128 for the o_proj GEMM kernel. GELU(0 + 0) = 0 and the padded fc2 rows are
    zero, so the pad does not change the result.
    """

    def __init__(self, config: BeeVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        H = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Vision intermediate size {config.intermediate_size} does not divide "
                f"by the encoder TP degree {self.world_size}. Use an encoder TP "
                "degree that divides it."
            )
        shard = config.intermediate_size // self.world_size
        padded = _padded_shard(config.intermediate_size, self.world_size)
        self.intermediate_size_per_rank = padded

        self.fc1_weight = nn.Parameter(torch.empty(H, padded, dtype=dtype))
        self.fc1_bias = nn.Parameter(torch.empty(padded, dtype=dtype))
        self.fc2_weight = nn.Parameter(torch.empty(padded, H, dtype=dtype))
        self.fc2_bias = nn.Parameter(torch.empty(H, dtype=dtype))

        set_weight_loader(self.fc1_weight, _sharded_padded_loader(1, shard, padded))
        set_weight_loader(self.fc1_bias, _sharded_padded_loader(1, shard, padded))
        set_weight_loader(self.fc2_weight, _sharded_padded_loader(0, shard, padded))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Args: hidden_states ``[nb, S, H]``. Returns ``[nb, S, H]``."""
        x = _gemm_bsh(hidden_states, self.fc1_weight) + self.fc1_bias
        x = gelu_tanh(x)  # <-- MODEL-SPECIFIC: gelu_pytorch_tanh
        x = _gemm_bsh(x, self.fc2_weight)
        if self.world_size > 1:
            self.tp_group.all_reduce(x)
        return x + self.fc2_bias


class BeeVisionEncoderLayer(nn.Module):
    """SigLIP pre-norm layer: LN1 -> attention -> residual -> LN2 -> MLP -> residual."""

    def __init__(self, config: BeeVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.self_attn = BeeVisionAttention(config, dtype)
        self.mlp = BeeVisionMLP(config, dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), bound_min, bound_max
        )
        hidden_states = hidden_states + self.mlp(self.layer_norm2(hidden_states))
        return hidden_states


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------


class BeeMultiModalProjector(nn.Module):
    """Bee projector: LayerNorm(1152) -> linear_1 -> GELU (erf) -> linear_2.

    Parallelism: linear_1 column-parallel and linear_2 row-parallel on the
    encoder TP group, then all-reduce, then the linear_2 bias.
    """

    def __init__(self, config: BeeVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        H_in = config.hidden_size
        H_out = config.text_hidden_size
        inter = 4 * H_out  # <-- MODEL-SPECIFIC: text_hidden_size * 4
        if inter % self.world_size != 0:
            raise ValueError(
                f"Projector size {inter} does not divide by the encoder TP degree "
                f"{self.world_size}. Use an encoder TP degree that divides it."
            )
        shard = inter // self.world_size
        padded = _padded_shard(inter, self.world_size)

        self.pre_norm = nn.LayerNorm(
            H_in, eps=config.projector_layer_norm_eps, dtype=dtype
        )
        self.linear_1_weight = nn.Parameter(torch.empty(H_in, padded, dtype=dtype))
        self.linear_1_bias = nn.Parameter(torch.empty(padded, dtype=dtype))
        self.linear_2_weight = nn.Parameter(torch.empty(padded, H_out, dtype=dtype))
        self.linear_2_bias = nn.Parameter(torch.empty(H_out, dtype=dtype))

        set_weight_loader(
            self.linear_1_weight, _sharded_padded_loader(1, shard, padded)
        )
        set_weight_loader(self.linear_1_bias, _sharded_padded_loader(1, shard, padded))
        set_weight_loader(
            self.linear_2_weight, _sharded_padded_loader(0, shard, padded)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Args: hidden_states ``[nb, S, 1152]``. Returns ``[nb, S, 4096]``.

        The LayerNorm calculates in FP32 and rounds its output to BF16 one
        time. The HF BF16 LayerNorm also accumulates in FP32. A BF16 mean and
        variance give a larger error. The kernel adds the linear_1 bias before
        it rounds the output. GELU, the all-reduce and the linear_2 bias use
        FP32. In BF16, ``1 + erf(x)`` loses most of its precision for a
        negative x, and each all-reduce step rounds the partial sum. HF
        ``F.gelu`` also calculates in FP32.
        """
        norm = self.pre_norm
        x = F.layer_norm(
            hidden_states.float(),
            norm.normalized_shape,
            norm.weight.float(),
            norm.bias.float(),
            norm.eps,
        ).to(hidden_states.dtype)
        x = _gemm_bsh(x, self.linear_1_weight, self.linear_1_bias)
        x = gelu_erf(x.float()).to(hidden_states.dtype)
        x = _gemm_bsh(x, self.linear_2_weight).float()
        if self.world_size > 1:
            x = self.tp_group.all_reduce(x)
        return (x + self.linear_2_bias.float()).to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# Full vision model
# ---------------------------------------------------------------------------


class BeeVisionModel(nn.Module):
    """SigLIP tower + projector + anyres pack + encoder cache write.

    Args:
        config: The top-level BeeConfig.
        dtype: Weight dtype. Default: torch.bfloat16.
    """

    def __init__(self, config: BeeConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        vc = config.vision_config
        self.config = vc
        self.dtype = dtype
        self.tokens_per_tile = vc.tokens_per_tile
        self.patch_dim = vc.num_channels * vc.patch_size * vc.patch_size

        # <-- MODEL-SPECIFIC: Conv2d(3, 1152, 14, stride 14) as a matmul on
        # unfolded patches. The weight is stored as [588, 1152].
        self.patch_embedding_weight = nn.Parameter(
            torch.empty(self.patch_dim, vc.hidden_size, dtype=dtype)
        )
        self.patch_embedding_bias = nn.Parameter(
            torch.empty(vc.hidden_size, dtype=dtype)
        )
        self.position_embedding = nn.Parameter(
            torch.empty(self.tokens_per_tile, vc.hidden_size, dtype=dtype)
        )
        set_weight_loader(
            self.patch_embedding_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: slices[0][:]
                .reshape(slices[0].get_shape()[0], -1)
                .T.contiguous()
            ),
        )

        self.layers = nn.ModuleList(
            [BeeVisionEncoderLayer(vc, dtype) for _ in range(vc.num_hidden_layers)]
        )
        self.multi_modal_projector = BeeMultiModalProjector(vc, dtype)
        self.image_newline = nn.Parameter(torch.empty(vc.text_hidden_size, dtype=dtype))

    def forward(
        self,
        pixel_values: torch.Tensor,
        gather_idx: torch.Tensor,
        gather_weight: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode tiles, pack the anyres layout and write to the encoder cache.

        Args:
            pixel_values: ``[nb, 729, 588]`` unfolded patches, one tile per block.
            gather_idx: ``[4, M]`` int32 row indices into the projected rows
                ``[nb * 729]`` + one newline row (``nb * 729``) + one zero row
                (``nb * 729 + 1``). ``M = nb * 756`` (the bucket upper bound).
            gather_weight: ``[4, M]`` float32 tap weights (bilinear taps).
            bound_min: ``[nb, 729, 1]`` int32 inclusive key lower bound.
            bound_max: ``[nb, 729, 1]`` int32 exclusive key upper bound.
            encoder_cache_buffer: ``[num_cache_blocks, block_size, 4096]``.
            write_indices: ``[M]`` int64 flat cache slot for each packed row.
                Unused rows go to the scratch block.

        Returns:
            The updated encoder_cache_buffer (aliased).
        """
        nb, real_s, _ = pixel_values.shape
        padded_s = math.ceil(real_s / _ATTN_SEQ_ALIGN) * _ATTN_SEQ_ALIGN
        seq_pad = padded_s - real_s

        # Patch embedding + learned position embedding (729 positions).
        hidden = pixel_values.to(self.dtype) @ self.patch_embedding_weight
        hidden = hidden + self.patch_embedding_bias + self.position_embedding

        if seq_pad > 0:
            hidden = F.pad(hidden, (0, 0, 0, seq_pad))
            bound_min = F.pad(bound_min, (0, 0, 0, seq_pad))
            bound_max = F.pad(bound_max, (0, 0, 0, seq_pad))

        for layer in self.layers:
            hidden = layer(hidden, bound_min, bound_max)

        # <-- MODEL-SPECIFIC: vision_feature_layer -1 means no post_layernorm.
        projected = self.multi_modal_projector(hidden)  # [nb, S_pad, 4096]
        if seq_pad > 0:
            projected = projected[:, :real_s]
        D = projected.shape[-1]
        rows = projected.reshape(nb * real_s, D)
        extra = torch.stack(
            [self.image_newline.to(rows.dtype), torch.zeros_like(self.image_newline)]
        ).to(rows.dtype)
        rows = torch.cat([rows, extra], dim=0)  # [nb * 729 + 2, D]

        # <-- MODEL-SPECIFIC: anyres pack as a 4-tap gather (base tile copy,
        # unpad crop, bilinear downscale, newline column). Accumulate in fp32.
        idx = gather_idx.to(torch.int64)
        packed = None
        for tap in range(gather_idx.shape[0]):
            term = rows.index_select(0, idx[tap]).to(torch.float32) * gather_weight[
                tap
            ].unsqueeze(-1)
            packed = term if packed is None else packed + term
        packed = packed.to(encoder_cache_buffer.dtype)

        cache_block_size = encoder_cache_buffer.shape[1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            packed,
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map each parameter name to its HF checkpoint key or keys."""
        p = HF_VISION_PREFIX
        m: dict[str, str | list[str]] = {
            "patch_embedding_weight": f"{p}.embeddings.patch_embedding.weight",
            "patch_embedding_bias": f"{p}.embeddings.patch_embedding.bias",
            "position_embedding": f"{p}.embeddings.position_embedding.weight",
            "image_newline": HF_NEWLINE_KEY,
        }
        for i in range(num_layers):
            ours, hf = f"layers.{i}", f"{p}.encoder.layers.{i}"
            m[f"{ours}.self_attn.qkv_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            m[f"{ours}.self_attn.qkv_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            m[f"{ours}.self_attn.out_proj_weight"] = f"{hf}.self_attn.out_proj.weight"
            m[f"{ours}.self_attn.out_proj_bias"] = f"{hf}.self_attn.out_proj.bias"
            m[f"{ours}.mlp.fc1_weight"] = f"{hf}.mlp.fc1.weight"
            m[f"{ours}.mlp.fc1_bias"] = f"{hf}.mlp.fc1.bias"
            m[f"{ours}.mlp.fc2_weight"] = f"{hf}.mlp.fc2.weight"
            m[f"{ours}.mlp.fc2_bias"] = f"{hf}.mlp.fc2.bias"
            for ln in ("layer_norm1", "layer_norm2"):
                m[f"{ours}.{ln}.weight"] = f"{hf}.{ln}.weight"
                m[f"{ours}.{ln}.bias"] = f"{hf}.{ln}.bias"
        q = HF_PROJECTOR_PREFIX
        m["multi_modal_projector.pre_norm.weight"] = f"{q}.pre_norm.weight"
        m["multi_modal_projector.pre_norm.bias"] = f"{q}.pre_norm.bias"
        m["multi_modal_projector.linear_1_weight"] = f"{q}.linear_1.weight"
        m["multi_modal_projector.linear_1_bias"] = f"{q}.linear_1.bias"
        m["multi_modal_projector.linear_2_weight"] = f"{q}.linear_2.weight"
        m["multi_modal_projector.linear_2_bias"] = f"{q}.linear_2.bias"
        return m

    def load_weights(
        self,
        checkpoint_path: str,
        device: str | torch.device = "cpu",
        cache_dir: str | None = None,
        *,
        cpu_mode: bool = True,
    ) -> None:
        """Load the vision tower, projector and newline weights for this encoder rank."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(len(self.layers))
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
            if tensor.dtype != self.dtype:
                sd[name] = tensor.to(self.dtype)
        self.load_state_dict(sd, strict=False, assign=True)
