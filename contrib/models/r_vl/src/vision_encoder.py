# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
R-4B Vision Tower (SigLIP + projector + anyres packing)
=======================================================

The vision tower of ``RForConditionalGeneration`` encodes the anyres crops of
one or more images and writes the packed image embeddings into the on-device
encoder cache.

Architecture::

    crop pixels [729, 588] -> patch matmul -> + position embedding
    -> 26 x (LN -> attention -> LN -> MLP)       (SigLIP encoder)
    -> projector (LN -> linear_1 -> GELU -> linear_2)
    -> anyres packing (base crop, unpadded grid, newline column)
    -> encoder cache write

Block layout: one encoder attention block holds one 384 x 384 crop. A crop has
729 real patch tokens. The remaining rows of the block are pad rows. The
attention bounds of every row are [0, 729), so the attention of each crop is
complete and no row reads a pad key.

The anyres packing is a gather. The host computes ``gather_index``. Each output
row gets one projected crop row or the ``image_newline`` row. The gather order
is the HF ``pack_image_features`` order.

Kernel paths:
- Attention: NF.qkv_proj, NF.flash_attention, NF.o_proj.
- MLP: NF.mlp with skip_gate=True and GELU_Tanh_Approx. The intermediate
  dimension is zero-padded to a multiple of 128 and split into chunks, so that
  each chunk fits the prefill MLP kernel PSUM bound. The activation is
  elementwise, so the sum of the chunk outputs is exact.
- Patch embedding, the norms and the projector use torch.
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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

# The flash attention kernel needs a sequence length that is a multiple of 128.
_ATTN_SEQ_ALIGN = 128
# The prefill MLP kernel tiles the intermediate dimension in 512-column tiles
# and has 8 PSUM banks. One chunk can thus hold a maximum of 4096 columns.
_MLP_MAX_CHUNK = 8 * 512
_MLP_CHUNK_ALIGN = 128

HF_VISION_PREFIX = "model.vision_tower.vision_model"
HF_PROJECTOR_PREFIX = "model.multi_modal_projector"
HF_IMAGE_NEWLINE = "model.image_newline"


@allow_in_graph_cacheable
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU. This is the projector activation of R-4B."""
    return 0.5 * x * (1.0 + torch.erf(x / 1.4142135623730951))


def mlp_chunk_layout(intermediate_size: int, tp_size: int) -> tuple[int, int, int]:
    """Return the per-rank MLP chunk layout for the vision tower.

    Args:
        intermediate_size: The full MLP intermediate size of the checkpoint.
        tp_size: The encoder tensor-parallel degree.

    Returns:
        A tuple (real_per_rank, num_chunks, chunk_size). The padded per-rank
        size is num_chunks * chunk_size. Each chunk_size is a multiple of 128.

    Raises:
        ValueError: If the intermediate size does not divide by tp_size.

    Example:
        >>> mlp_chunk_layout(4304, 1)
        (4304, 2, 2176)
    """
    if intermediate_size % tp_size != 0:
        raise ValueError(
            f"Vision intermediate size {intermediate_size} does not divide by the "
            f"encoder tensor-parallel degree {tp_size}. Use a degree that divides it."
        )
    real = intermediate_size // tp_size
    aligned = math.ceil(real / _MLP_CHUNK_ALIGN) * _MLP_CHUNK_ALIGN
    num_chunks = math.ceil(aligned / _MLP_MAX_CHUNK)
    chunk = math.ceil(aligned / num_chunks / _MLP_CHUNK_ALIGN) * _MLP_CHUNK_ALIGN
    return real, num_chunks, chunk


def _split_heads_loader(
    num_heads_per_rank: int, head_dim: int, transpose: bool
) -> SafetensorsWeightLoader:
    """Fuse the q, k and v slices of this rank. Optionally transpose."""
    hd = num_heads_per_rank * head_dim

    def transform(slices, rank):
        parts = [s[rank * hd : (rank + 1) * hd] for s in slices]
        fused = torch.cat(parts, dim=0)
        return fused.T.contiguous() if transpose else fused

    return SafetensorsWeightLoader(transform=transform)


def _chunked_fc1_loader(
    real: int, num_chunks: int, chunk: int, is_bias: bool
) -> SafetensorsWeightLoader:
    """Load fc1 as [num_chunks, H, chunk] (or [num_chunks, 1, chunk] for the bias).

    The rows past ``real`` are zero. A zero weight column and a zero bias give
    GELU(0) = 0, so the pad columns add nothing to the output.
    """
    padded = num_chunks * chunk

    def transform(slices, rank):
        if is_bias:
            b = slices[0][rank * real : (rank + 1) * real]
            b = F.pad(b, (0, padded - real))
            return b.view(num_chunks, 1, chunk)
        w = slices[0][rank * real : (rank + 1) * real]  # [real, H]
        w = F.pad(w, (0, 0, 0, padded - real))  # [padded, H]
        return w.view(num_chunks, chunk, -1).transpose(1, 2).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _chunked_fc2_loader(
    real: int, num_chunks: int, chunk: int
) -> SafetensorsWeightLoader:
    """Load fc2 as [num_chunks, chunk, H]. The pad rows are zero."""
    padded = num_chunks * chunk

    def transform(slices, rank):
        w = slices[0][:, rank * real : (rank + 1) * real]  # [H, real]
        w = F.pad(w, (0, padded - real))  # [H, padded]
        return w.T.contiguous().view(num_chunks, chunk, -1)

    return SafetensorsWeightLoader(transform=transform)


def _patch_weight_loader() -> SafetensorsWeightLoader:
    """Load the patch conv weight [D, C, P, P] as a matmul weight [C*P*P, D]."""

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


class RVisionAttention(nn.Module):
    """SigLIP self-attention with per-row bounds masking. No RoPE.

    Parallelism: heads are sharded over the encoder TP group. The output
    projection is all-reduced, then the bias is added.
    """

    def __init__(
        self, hidden_size: int, num_heads: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group setup <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if num_heads % self.world_size != 0:
            raise ValueError(
                f"Vision head count {num_heads} does not divide by the encoder "
                f"tensor-parallel degree {self.world_size}. Use a degree that "
                "divides the head count."
            )
        self.num_heads_per_rank = num_heads // self.world_size
        hd = self.num_heads_per_rank * self.head_dim

        self.qkv_weight = nn.Parameter(torch.empty(hidden_size, 3 * hd, dtype=dtype))
        self.qkv_bias = nn.Parameter(torch.empty(3 * hd, dtype=dtype))
        self.proj_weight = nn.Parameter(torch.empty(hd, hidden_size, dtype=dtype))
        self.proj_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.qkv_weight,
            _split_heads_loader(self.num_heads_per_rank, self.head_dim, True),
        )
        set_weight_loader(
            self.qkv_bias,
            _split_heads_loader(self.num_heads_per_rank, self.head_dim, False),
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
        """Run block-local bidirectional attention.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden_size]``.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        nb, S, _ = hidden_states.shape
        hpr, D = self.num_heads_per_rank, self.head_dim
        hd = hpr * D

        qkv = NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_weight,
            bias=self.qkv_bias.unsqueeze(0),
        )
        q = qkv[:, :, :hd]
        k = qkv[:, :, hd : 2 * hd]
        v = qkv[:, :, 2 * hd :]

        # [nb, S, hpr, D] -> [nb * hpr, S, D]
        q = q.reshape(nb, S, hpr, D).permute(0, 2, 1, 3).reshape(nb * hpr, S, D)
        k = k.reshape(nb, S, hpr, D).permute(0, 2, 1, 3).reshape(nb * hpr, S, D)
        v = v.reshape(nb, S, hpr, D).permute(0, 2, 1, 3).reshape(nb * hpr, S, D)

        attn_bound_min = bound_min.repeat_interleave(hpr, dim=0)
        attn_bound_max = bound_max.repeat_interleave(hpr, dim=0)

        attn = NF.flash_attention(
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

        # [nb * hpr, S, D] -> [nb, hpr, D, S] for NF.o_proj
        attn = attn.view(nb, hpr, S, D).permute(0, 1, 3, 2)
        output = NF.o_proj(attn, self.proj_weight)

        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output + self.proj_bias


class RVisionMLP(nn.Module):
    """SigLIP MLP: fc1 -> GELU (tanh) -> fc2, on the NF.mlp kernel.

    The intermediate dimension is sharded over the encoder TP group, padded with
    zeros, and split into chunks. Each chunk is one NF.mlp call with
    ``skip_gate=True``. The sum of the chunk outputs equals the full MLP output.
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
        real, num_chunks, chunk = mlp_chunk_layout(intermediate_size, self.world_size)
        self.num_chunks = num_chunks

        self.fc1_weight = nn.Parameter(
            torch.empty(num_chunks, hidden_size, chunk, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(num_chunks, 1, chunk, dtype=dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(num_chunks, chunk, hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight, _chunked_fc1_loader(real, num_chunks, chunk, False)
        )
        set_weight_loader(
            self.fc1_bias, _chunked_fc1_loader(real, num_chunks, chunk, True)
        )
        set_weight_loader(self.fc2_weight, _chunked_fc2_loader(real, num_chunks, chunk))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the MLP.

        Args:
            hidden_states: ``[num_blocks, block_size, hidden_size]``.

        Returns:
            ``[num_blocks, block_size, hidden_size]``.
        """
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        output = None
        for c in range(self.num_chunks):
            up_w = self.fc1_weight[c]
            part = NF.mlp(
                x,
                gate_w=up_w,
                up_w=up_w,
                down_w=self.fc2_weight[c],
                skip_gate=True,
                act_fn=ActFnType.GELU_Tanh_Approx,
                up_b=self.fc1_bias[c],
            )
            output = part if output is None else output + part

        # >>> PARALLELISM: All-reduce across vision TP ranks <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        output = output + self.fc2_bias
        return output.reshape(shape)


class RVisionLayer(nn.Module):
    """One SigLIP encoder layer: pre-norm attention and pre-norm MLP."""

    def __init__(self, config, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        eps = config.layer_norm_eps
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=eps, dtype=dtype)
        self.self_attn = RVisionAttention(
            config.hidden_size, config.num_attention_heads, dtype
        )
        self.mlp = RVisionMLP(config.hidden_size, config.intermediate_size, dtype)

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


class RMultiModalProjector(nn.Module):
    """Projector: LayerNorm -> linear_1 -> GELU (erf) -> linear_2.

    The projector is replicated on each rank. It uses torch matmuls, because the
    NF.mlp kernel needs equal input and output widths (1152 is not 2560).
    """

    def __init__(
        self, vision_hidden: int, text_hidden: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(vision_hidden, eps=1e-6, dtype=dtype)
        self.linear_1_weight = nn.Parameter(
            torch.empty(vision_hidden, text_hidden, dtype=dtype)
        )
        self.linear_1_bias = nn.Parameter(torch.empty(text_hidden, dtype=dtype))
        self.linear_2_weight = nn.Parameter(
            torch.empty(text_hidden, text_hidden, dtype=dtype)
        )
        self.linear_2_bias = nn.Parameter(torch.empty(text_hidden, dtype=dtype))
        for p in (self.linear_1_weight, self.linear_2_weight):
            set_weight_loader(
                p,
                SafetensorsWeightLoader(
                    transform=lambda slices, rank: slices[0][:].T.contiguous()
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre_norm(x)
        x = x @ self.linear_1_weight + self.linear_1_bias
        x = gelu(x)
        return x @ self.linear_2_weight + self.linear_2_bias


class RVisionModel(nn.Module):
    """R-4B vision tower with the anyres packing and the encoder cache write.

    Args:
        config: An ``RVisionConfig``.
        text_hidden_size: The text hidden size (the projector output width).
        dtype: The weight dtype.
    """

    def __init__(
        self, config, text_hidden_size: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config
        self.text_hidden_size = text_hidden_size
        self.num_patches = config.num_patches

        # >>> PARALLELISM: Vision DP group for block scatter/gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_weight = nn.Parameter(
            torch.empty(config.patch_dim, config.hidden_size, dtype=dtype)
        )
        self.patch_bias = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(config.num_patches, config.hidden_size, dtype=dtype)
        )
        set_weight_loader(self.patch_weight, _patch_weight_loader())

        self.layers = nn.ModuleList(
            [RVisionLayer(config, dtype) for _ in range(config.num_hidden_layers)]
        )
        self.projector = RMultiModalProjector(
            config.hidden_size, text_hidden_size, dtype
        )
        self.image_newline = nn.Parameter(torch.empty(text_hidden_size, dtype=dtype))

    def forward(
        self,
        pixel_patches: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        gather_index: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_block_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the crops, pack the embeddings, and write the cache.

        All shapes are static for one bucket. Variable image content uses data
        values (zero pad rows, bounds, gather indices), not shape changes.

        Args:
            pixel_patches: ``[num_blocks, block_size, patch_dim]`` bf16. Block i
                holds one crop in rows [0, 729). The other rows are zero.
            bound_min: ``[num_blocks, block_size, 1]`` int32.
            bound_max: ``[num_blocks, block_size, 1]`` int32.
            gather_index: ``[num_blocks * block_size]`` int64. Output row r
                gets projected row ``gather_index[r]``. The index
                ``num_blocks * block_size`` selects the image_newline row.
            encoder_cache_buffer: ``[num_cache_blocks, block_size, text_hidden]``
                cache buffer (input-output alias).
            write_block_ids: ``[num_blocks]`` int64. Output block i goes to
                cache block ``write_block_ids[i]``.

        Returns:
            The updated encoder_cache_buffer.
        """
        num_blocks, block_size, _ = pixel_patches.shape

        # >>> PARALLELISM: DP scatter — each rank takes its slice of blocks <<<
        if self.dp_size > 1:
            blocks_per_rank = num_blocks // self.dp_size
            dp_offset = (
                self.dp_group.rank_in_group_tensor.to(torch.int64) * blocks_per_rank
            )
            dp_indices = (
                torch.arange(
                    blocks_per_rank, device=pixel_patches.device, dtype=torch.int64
                )
                + dp_offset
            )
            pixel_patches = pixel_patches.index_select(0, dp_indices)
            bound_min = bound_min.index_select(0, dp_indices)
            bound_max = bound_max.index_select(0, dp_indices)

        # Patch embedding (a conv with stride == kernel is a matmul).
        hidden_states = pixel_patches @ self.patch_weight + self.patch_bias
        pos = F.pad(self.position_embedding, (0, 0, 0, block_size - self.num_patches))
        hidden_states = hidden_states + pos

        for layer in self.layers:
            hidden_states = layer(hidden_states, bound_min, bound_max)

        # vision_feature_layer = -1 selects the last encoder layer output. The
        # SigLIP post_layernorm is not applied.
        projected = self.projector(hidden_states)

        # >>> PARALLELISM: DP gather — combine blocks from all DP ranks <<<
        if self.dp_size > 1:
            projected = self.dp_group.all_gather(projected, dim=0)

        flat = projected.reshape(num_blocks * block_size, self.text_hidden_size)
        flat = torch.cat([flat, self.image_newline.view(1, -1).to(flat.dtype)], dim=0)
        packed = flat.index_select(0, gather_index).view(
            num_blocks, block_size, self.text_hidden_size
        )

        encoder_cache_buffer.index_put_((write_block_ids,), packed)
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the parameter name -> checkpoint key mappings."""
        v = HF_VISION_PREFIX
        m: dict[str, str | list[str]] = {
            "patch_weight": f"{v}.embeddings.patch_embedding.weight",
            "patch_bias": f"{v}.embeddings.patch_embedding.bias",
            "position_embedding": f"{v}.embeddings.position_embedding.weight",
            "image_newline": HF_IMAGE_NEWLINE,
        }
        for i in range(num_layers):
            ours = f"layers.{i}"
            ck = f"{v}.encoder.layers.{i}"
            m[f"{ours}.self_attn.qkv_weight"] = [
                f"{ck}.self_attn.q_proj.weight",
                f"{ck}.self_attn.k_proj.weight",
                f"{ck}.self_attn.v_proj.weight",
            ]
            m[f"{ours}.self_attn.qkv_bias"] = [
                f"{ck}.self_attn.q_proj.bias",
                f"{ck}.self_attn.k_proj.bias",
                f"{ck}.self_attn.v_proj.bias",
            ]
            m[f"{ours}.self_attn.proj_weight"] = f"{ck}.self_attn.out_proj.weight"
            m[f"{ours}.self_attn.proj_bias"] = f"{ck}.self_attn.out_proj.bias"
            m[f"{ours}.mlp.fc1_weight"] = f"{ck}.mlp.fc1.weight"
            m[f"{ours}.mlp.fc1_bias"] = f"{ck}.mlp.fc1.bias"
            m[f"{ours}.mlp.fc2_weight"] = f"{ck}.mlp.fc2.weight"
            m[f"{ours}.mlp.fc2_bias"] = f"{ck}.mlp.fc2.bias"
            for n in ("layer_norm1", "layer_norm2"):
                m[f"{ours}.{n}.weight"] = f"{ck}.{n}.weight"
                m[f"{ours}.{n}.bias"] = f"{ck}.{n}.bias"
        p = HF_PROJECTOR_PREFIX
        m["projector.pre_norm.weight"] = f"{p}.pre_norm.weight"
        m["projector.pre_norm.bias"] = f"{p}.pre_norm.bias"
        m["projector.linear_1_weight"] = f"{p}.linear_1.weight"
        m["projector.linear_1_bias"] = f"{p}.linear_1.bias"
        m["projector.linear_2_weight"] = f"{p}.linear_2.weight"
        m["projector.linear_2_bias"] = f"{p}.linear_2.bias"
        return m

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        *,
        cpu_mode: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision tower and projector weights from the checkpoint.

        Raises:
            RuntimeError: If a mapped checkpoint key is missing.
        """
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
            strict=True,
        ).state_dict
        for name, tensor in sd.items():
            if tensor.dtype != torch.bfloat16:
                sd[name] = tensor.to(torch.bfloat16)
        self.load_state_dict(sd, strict=True, assign=True)
