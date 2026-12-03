# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NVLM-D vision tower: InternViT-6B and the mlp1 projector.

Layout
------
The encoder puts one image tile in each attention block. A tile has 1024
patches plus one CLS row, so 1025 real rows. The block size is
``encoder_attention_block_size`` (1152 for NVLM-D-72B, which is 1025 rounded up
to a multiple of 128). The rows from 1025 to the block end are pad rows.

Per-row attention bounds isolate each block:

- A real row of a real tile attends rows ``[0, 1025)``.
- A pad row, and each row of a pad block, has ``bound_min == bound_max == 0``.

After the last layer, the encoder drops the CLS row and the pad rows. It
applies the v2 pixel shuffle (1024 rows to 256 rows, 3200 to 12800 channels)
and the ``mlp1`` projector (LayerNorm, Linear, GELU, Linear). Then it writes
the 256 rows of each tile into the encoder cache.

>>> PARALLELISM <<<
- DP: The blocks are split across the encoder DP ranks, and an all-gather
  joins the results before the cache write.
- TP: The 32 padded heads (25 real and 7 zero heads) are split across the
  encoder TP ranks. The MLP and ``mlp1`` intermediate dims are split. Each
  partial output is all-reduced.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType, NormType

import vllm_neuron.functional as NF
from vllm_neuron.functional.mlp import _MIN_I_FOR_I_SHARDING
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_encoder_dp_group,
    get_neuron_encoder_tp_group,
)
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import NVLMDVisionConfig
from .layer_norm import torch_layer_norm
from .weight_loaders import vis_qkv_weight_loader

# The attention kernel loads bounds in tiles of 128 rows. The block size must
# be a multiple of this value.
ATTN_SEQ_ALIGN = 128

HF_VISION_PREFIX = "vision_model"
HF_PROJECTOR_PREFIX = "mlp1"


def padded_block_size(num_rows: int) -> int:
    """Return ``num_rows`` rounded up to a multiple of 128."""
    return ((num_rows + ATTN_SEQ_ALIGN - 1) // ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN


def patchify(pixel_values: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split tiles into flat patches in the order of the conv weight.

    Args:
        pixel_values: ``[n, C, H, W]`` tiles.
        patch_size: The patch side length.

    Returns:
        ``[n, (H/p)*(W/p), C*p*p]``. The patch order is row-major. The order
        in each patch is ``(c, kh, kw)``, which is the flatten order of a
        ``[out, C, p, p]`` conv weight.
    """
    n, c, h, w = pixel_values.shape
    gh, gw = h // patch_size, w // patch_size
    x = pixel_values.reshape(n, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(n, gh * gw, c * patch_size * patch_size)


def pixel_shuffle_v2(x: torch.Tensor, scale_factor: float = 0.5) -> torch.Tensor:
    """Apply the InternVL v2 pixel shuffle.

    Args:
        x: ``[n, w, h, c]``.
        scale_factor: The downsample ratio.

    Returns:
        ``[n, h*s, w*s, c/(s*s)]``.
    """
    n, w, h, c = x.shape
    x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(
        n,
        int(h * scale_factor),
        int(w * scale_factor),
        int(c / (scale_factor * scale_factor)),
    )
    return x.permute(0, 2, 1, 3)


def _patch_weight_loader() -> SafetensorsWeightLoader:
    """Load the conv weight ``[out, C, p, p]`` as a matmul weight ``[C*p*p, out]``."""

    def transform(slices, rank):
        w = slices[0][:]
        return w.reshape(w.shape[0], -1).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _flatten_loader() -> SafetensorsWeightLoader:
    """Load a ``[1, 1, H]`` or ``[1, N, H]`` tensor with its shape unchanged."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:])


class InternRMSNorm(nn.Module):
    """InternViT RMSNorm. Cast to the input dtype before the weight multiply."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(input_dtype) * self.weight


class InternVisionAttention(nn.Module):
    """InternViT attention with the padded heads and the masked QK RMSNorm.

    The QK norm divides the sum of squares of the first ``hidden_size`` (3200)
    dims by 3200. It then normalizes all 4096 padded dims. Each TP rank holds
    a contiguous slice of the 4096 dims. Thus each rank masks the dims at or
    above 3200, and an all-reduce adds the partial sums.
    """

    def __init__(self, config: NVLMDVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_padded_heads
        self.eps = config.layer_norm_eps
        self.scale = config.head_dim**-0.5
        self.dtype = dtype

        # >>> PARALLELISM: Vision TP group <<<
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_heads % self.world_size != 0:
            raise ValueError(
                f"The padded vision head count {self.num_heads} does not divide by "
                f"the encoder TP degree {self.world_size}. Use an encoder TP "
                "degree that divides 32."
            )
        self.num_heads_per_rank = self.num_heads // self.world_size
        self.dim_per_rank = self.num_heads_per_rank * self.head_dim

        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * self.dim_per_rank, dtype=dtype)
        )
        self.q_norm_weight = nn.Parameter(torch.empty(self.dim_per_rank, dtype=dtype))
        self.k_norm_weight = nn.Parameter(torch.empty(self.dim_per_rank, dtype=dtype))
        self.proj_weight = nn.Parameter(
            torch.empty(self.dim_per_rank, self.hidden_size, dtype=dtype)
        )
        self.proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: Shard the heads across the encoder TP ranks. <<<"""
        # The checkpoint qkv is [3 * 4096, 3200] with the layout [q | k | v].
        set_weight_loader(
            self.qkv_weight,
            vis_qkv_weight_loader(
                self.num_heads_per_rank,
                self.head_dim,
                self.num_heads * self.head_dim,
            ),
        )
        for p in (self.q_norm_weight, self.k_norm_weight):
            set_weight_loader(
                p,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.dim_per_rank,
                    num_shards=self.world_size,
                ),
            )
        set_weight_loader(
            self.proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.dim_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _qk_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Apply the masked RMSNorm to ``x`` ``[B, S, dim_per_rank]``."""
        # Global dim index of each local dim. A dim at or above hidden_size is
        # a zero-head dim and is not in the variance.
        rank = self.tp_group.rank_in_group_tensor.to(torch.int64)
        dims = (
            torch.arange(self.dim_per_rank, device=x.device, dtype=torch.int64)
            + rank * self.dim_per_rank
        )
        mask = (dims < self.hidden_size).to(torch.float32)
        xf = x.to(torch.float32)
        sq_sum = (xf * xf * mask).sum(-1, keepdim=True)
        # >>> PARALLELISM: Add the partial sums of all TP ranks <<<
        if self.world_size > 1:
            sq_sum = self.tp_group.all_reduce(sq_sum)
        var = sq_sum / self.hidden_size
        out = xf * torch.rsqrt(var + self.eps)
        return out.to(x.dtype) * weight

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        """Run attention on ``[num_blocks, block_size, hidden_size]``."""
        nb, bs, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.dtype)

        qkv = NF.qkv_proj(hidden=hidden_states, qkv_weights=self.qkv_weight)
        d = self.dim_per_rank
        q = self._qk_norm(qkv[:, :, :d], self.q_norm_weight)
        k = self._qk_norm(qkv[:, :, d : 2 * d], self.k_norm_weight)
        v = qkv[:, :, 2 * d :]

        def to_heads(t: torch.Tensor) -> torch.Tensor:
            t = t.reshape(nb, bs, self.num_heads_per_rank, self.head_dim)
            return t.permute(0, 2, 1, 3).reshape(
                nb * self.num_heads_per_rank, bs, self.head_dim
            )

        q, k, v = to_heads(q), to_heads(k), to_heads(v)
        attn_bound_min = bound_min.repeat_interleave(self.num_heads_per_rank, dim=0)
        attn_bound_max = bound_max.repeat_interleave(self.num_heads_per_rank, dim=0)

        # <-- MODEL-SPECIFIC: Bidirectional attention in each block.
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
        # [nb * N, S, D] -> [nb, N, D, S] for NF.o_proj
        attn = attn.reshape(nb, self.num_heads_per_rank, bs, self.head_dim).permute(
            0, 1, 3, 2
        )
        out = NF.o_proj(attn, self.proj_weight)
        # >>> PARALLELISM: All-reduce the row-parallel output <<<
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out + self.proj_bias


class InternVisionMLP(nn.Module):
    """InternViT MLP: norm2, fc1 + bias, exact GELU, fc2, all-reduce, + bias.

    The norm2 RMSNorm is fused into ``NF.mlp``.
    """

    def __init__(self, config: NVLMDVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.eps = config.layer_norm_eps
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The vision intermediate size {config.intermediate_size} does not "
                f"divide by the encoder TP degree {self.world_size}."
            )
        self.inter_per_rank = config.intermediate_size // self.world_size

        self.norm_weight = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        self.fc1_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.inter_per_rank, dtype=dtype)
        )
        self.fc1_bias = nn.Parameter(torch.empty(self.inter_per_rank, dtype=dtype))
        self.fc2_weight = nn.Parameter(
            torch.empty(self.inter_per_rank, self.hidden_size, dtype=dtype)
        )
        self.fc2_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=dtype))
        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        """>>> PARALLELISM: Shard the intermediate dim. <<<"""
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.inter_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0, shard_size=self.inter_per_rank, num_shards=self.world_size
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.inter_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the MLP on ``[..., hidden_size]`` (pre-norm input)."""
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        out = NF.mlp(
            x,
            gate_w=self.fc1_weight,
            up_w=self.fc1_weight,
            down_w=self.fc2_weight,
            eps=self.eps,
            ln_w=self.norm_weight.unsqueeze(0),
            skip_gate=True,
            act_fn=ActFnType.GELU,
            up_b=self.fc1_bias.unsqueeze(0),
            norm_type=NormType.RMS_NORM,
        )
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        out = out + self.fc2_bias
        return out.reshape(shape)


class InternVisionLayer(nn.Module):
    """One InternViT layer with layer scale."""

    def __init__(self, config: NVLMDVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.norm1 = InternRMSNorm(config.hidden_size, config.layer_norm_eps, dtype)
        self.attn = InternVisionAttention(config, dtype)
        self.mlp = InternVisionMLP(config, dtype)
        self.ls1 = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))
        self.ls2 = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.attn(self.norm1(hidden_states), bound_min, bound_max)
        hidden_states = hidden_states + attn * self.ls1
        hidden_states = hidden_states + self.mlp(hidden_states) * self.ls2
        return hidden_states


# The maximum number of NF.mlp calls in one projector forward.
_PROJECTOR_MAX_CHUNKS = 16


def projector_chunk_size(inter_per_rank: int) -> int:
    """Return the intermediate size of each NF.mlp call of the projector.

    At LNC 2, the prefill MLP kernel of nkilib splits the intermediate dim
    across the 2 cores when the intermediate is 1024 or more
    (``_MIN_I_FOR_I_SHARDING`` of ``vllm_neuron.functional.mlp``). Each core
    then rounds its half of the down projection to BF16, and the kernel adds
    the 2 halves in BF16. The projector has no residual add, so this extra
    rounding reaches the image tokens unchanged.

    A chunk below 1024 makes the kernel split the rows across the cores. Each
    core then adds the full chunk in FP32 PSUM and rounds one time. The caller
    adds the chunk outputs in FP32. At LNC 1 the kernel does not split the
    intermediate dim, so the chunks only change the order of the FP32 sums.

    The result is the largest divisor of ``inter_per_rank`` that is below the
    kernel limit. An intermediate below the limit gives one chunk. The
    projector accepts a maximum of ``_PROJECTOR_MAX_CHUNKS`` chunks.

    Example:
        >>> projector_chunk_size(3696)  # encoder TP 8
        924
        >>> projector_chunk_size(512)
        512
    """
    for num_chunks in range(1, _PROJECTOR_MAX_CHUNKS + 1):
        if inter_per_rank % num_chunks != 0:
            continue
        size = inter_per_rank // num_chunks
        if 0 < size < _MIN_I_FOR_I_SHARDING:
            return size
    raise ValueError(
        f"The projector intermediate size {inter_per_rank} on each rank has no "
        f"divisor below {_MIN_I_FOR_I_SHARDING} with a maximum of "
        f"{_PROJECTOR_MAX_CHUNKS} chunks. Use a different encoder TP degree."
    )


class NVLMDProjector(nn.Module):
    """The mlp1 projector: LayerNorm(12800), Linear, GELU, Linear (no bias).

    ``NF.mlp`` runs the LayerNorm, the skip-gate GELU and both projections.
    The forward runs one ``NF.mlp`` call for each intermediate chunk (see
    :func:`projector_chunk_size`). Where the NKI kernel cannot run (CPU mode),
    the forward runs the same math in torch, with the LayerNorm statistics in
    FP32 (``layer_norm.torch_layer_norm``).

    The NKI MLP kernel reads the hidden size from the last dim of the down
    weight. It needs the same size at the input and the output. The ``mlp1``
    input is 12800 and the output is 8192. Thus the loader adds zero columns
    to ``fc2`` until its output is 12800. The forward then keeps the first
    8192 columns. Each output column is an independent dot product, so the
    result does not change.
    """

    def __init__(self, config: NVLMDVisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.in_dim = config.hidden_size * config.merge_factor
        self.out_dim = config.out_hidden_size
        self.eps = config.projector_ln_eps
        self.tp_group = get_neuron_encoder_tp_group()
        self.world_size = self.tp_group.world_size
        if config.projector_hidden_size % self.world_size != 0:
            raise ValueError(
                f"The projector hidden size {config.projector_hidden_size} does "
                f"not divide by the encoder TP degree {self.world_size}."
            )
        self.inter_per_rank = config.projector_hidden_size // self.world_size
        if self.out_dim > self.in_dim:
            raise ValueError(
                f"The projector output size {self.out_dim} is larger than its "
                f"input size {self.in_dim}. The zero-pad layout of fc2 needs an "
                "output size that is not larger than the input size."
            )

        self.ln_weight = nn.Parameter(torch.empty(self.in_dim, dtype=dtype))
        self.ln_bias = nn.Parameter(torch.empty(self.in_dim, dtype=dtype))
        self.fc1_weight = nn.Parameter(
            torch.empty(self.in_dim, self.inter_per_rank, dtype=dtype)
        )
        # The NKI MLP kernel needs H_in == H_out. Zero-pad the fc2 output
        # columns from out_dim to in_dim.
        self.fc2_weight = nn.Parameter(
            torch.empty(self.inter_per_rank, self.in_dim, dtype=dtype)
        )
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.inter_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader_with_padding(
                shard_dim=0,
                shard_size=self.inter_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=1,
                padded_size=self.in_dim,
                unpadded_size=self.out_dim,
            ),
        )

        self.chunk_size = projector_chunk_size(self.inter_per_rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``[..., in_dim]`` to ``[..., out_dim]``."""
        lead = x.shape[:-1]
        x = x.reshape(-1, self.in_dim)
        if not can_run_kernel(x):
            out = self._forward_torch(x)
        else:
            out = self._forward_kernel(x)
        # The all-reduce writes in place and reads the storage as contiguous.
        # A strided view gives a different partial sum on each rank.
        out = out.contiguous()
        # >>> PARALLELISM: All-reduce the row-parallel output in FP32 <<<
        # The projector has no residual add, so the reduction error is not
        # hidden. A BF16 ring sum rounds at each step, and the error increases
        # with the TP degree. Add the partial sums in FP32, then round one time.
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out.to(self.fc2_weight.dtype).reshape(*lead, self.out_dim)

    def _forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Return the FP32 partial output of this rank without the NKI kernel.

        The same math as ``NF.mlp`` with the LayerNorm and the skip-gate
        GELU, with the LayerNorm statistics in FP32 (``torch_layer_norm``).
        """
        h = torch_layer_norm(
            x, self.ln_weight.unsqueeze(0), self.ln_bias.unsqueeze(0), self.eps
        )
        h = F.gelu(h @ self.fc1_weight)
        return (h @ self.fc2_weight[:, : self.out_dim]).float()

    def _forward_kernel(self, x: torch.Tensor) -> torch.Tensor:
        """Return the FP32 partial output of this rank with the NKI MLP kernel."""
        # Run one NF.mlp call for each intermediate chunk, and add the chunk
        # outputs in FP32. See projector_chunk_size for the reason.
        out = None
        for start in range(0, self.inter_per_rank, self.chunk_size):
            # The column slice of fc1 is a strided view. Give the kernel a
            # contiguous copy. The row slice of fc2 is contiguous.
            fc1 = self.fc1_weight[:, start : start + self.chunk_size].contiguous()
            part = NF.mlp(
                x,
                gate_w=fc1,
                up_w=fc1,
                down_w=self.fc2_weight[start : start + self.chunk_size],
                eps=self.eps,
                ln_w=self.ln_weight.unsqueeze(0),
                skip_gate=True,
                act_fn=ActFnType.GELU,
                norm_b=self.ln_bias.unsqueeze(0),
                norm_type=NormType.LAYER_NORM,
            )
            # Drop the zero-pad columns.
            part = part[:, : self.out_dim].float()
            out = part if out is None else out + part
        return out


class NVLMDVisionModel(nn.Module):
    """InternViT-6B, pixel shuffle and mlp1, with a write into the encoder cache."""

    def __init__(
        self, config: NVLMDVisionConfig, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        H = config.hidden_size
        self.num_patches = config.num_patches
        self.num_rows = config.num_patches + 1
        self.grid = config.image_size // config.patch_size
        self.tokens_per_tile = config.tokens_per_tile

        # >>> PARALLELISM: Vision DP group for the block scatter and gather <<<
        self.dp_group = get_neuron_encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1

        self.patch_weight = nn.Parameter(torch.empty(config.patch_dim, H, dtype=dtype))
        self.patch_bias = nn.Parameter(torch.empty(H, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(1, 1, H, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.empty(1, self.num_rows, H, dtype=dtype)
        )
        set_weight_loader(self.patch_weight, _patch_weight_loader())
        set_weight_loader(self.class_embedding, _flatten_loader())
        set_weight_loader(self.position_embedding, _flatten_loader())

        self.layers = nn.ModuleList(
            [InternVisionLayer(config, dtype) for _ in range(config.num_hidden_layers)]
        )
        self.projector = NVLMDProjector(config, dtype)

    def forward(
        self,
        pixel_patches: torch.Tensor,
        bound_min: torch.Tensor,
        bound_max: torch.Tensor,
        encoder_cache_buffer: torch.Tensor,
        write_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the tiles and write the image embeddings into the cache.

        Args:
            pixel_patches: ``[num_blocks, 1024, 588]`` bf16. One tile in each
                block. A pad block holds zeros.
            bound_min: ``[num_blocks, block_size, 1]`` int32, inclusive.
            bound_max: ``[num_blocks, block_size, 1]`` int32, exclusive.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                hidden]``. The encoder writes into this buffer in place.
            write_indices: ``[num_blocks * 256]`` int64 flat cache rows. Rows of
                pad blocks point at the scratch block.

        Returns:
            The updated encoder cache buffer.
        """
        block_size = bound_min.shape[1]

        # >>> PARALLELISM: DP scatter. Each rank takes its slice of blocks. <<<
        if self.dp_size > 1:
            blocks_per_rank = pixel_patches.shape[0] // self.dp_size
            offset = (
                self.dp_group.rank_in_group_tensor.to(torch.int64) * blocks_per_rank
            )
            idx = (
                torch.arange(
                    blocks_per_rank, device=pixel_patches.device, dtype=torch.int64
                )
                + offset
            )
            pixel_patches = pixel_patches.index_select(0, idx)
            bound_min = bound_min.index_select(0, idx)
            bound_max = bound_max.index_select(0, idx)
        nb = pixel_patches.shape[0]

        # <-- MODEL-SPECIFIC: The patch conv is a matmul on the flat patches.
        h = pixel_patches.to(self.dtype) @ self.patch_weight + self.patch_bias
        cls = self.class_embedding.expand(nb, 1, -1)
        h = torch.cat([cls, h], dim=1) + self.position_embedding
        pad = block_size - self.num_rows
        if pad > 0:
            h = F.pad(h, (0, 0, 0, pad))

        for layer in self.layers:
            h = layer(h, bound_min, bound_max)

        # <-- MODEL-SPECIFIC: Drop CLS and pad rows. Then pixel shuffle and mlp1.
        h = h[:, 1 : self.num_rows]
        h = h.reshape(nb, self.grid, self.grid, -1)
        h = pixel_shuffle_v2(h, self.config.downsample_ratio)
        h = h.reshape(nb, self.tokens_per_tile, -1)
        h = self.projector(h)

        # >>> PARALLELISM: DP gather of the blocks of all DP ranks <<<
        if self.dp_size > 1:
            h = self.dp_group.all_gather(h, dim=0)

        cache_block_size = encoder_cache_buffer.shape[1]
        dim = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            h.reshape(-1, dim).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_layers: int) -> dict[str, str]:
        """Return the parameter name to checkpoint key mappings."""
        v = HF_VISION_PREFIX
        m: dict[str, str] = {
            "patch_weight": f"{v}.embeddings.patch_embedding.weight",
            "patch_bias": f"{v}.embeddings.patch_embedding.bias",
            "class_embedding": f"{v}.embeddings.class_embedding",
            "position_embedding": f"{v}.embeddings.position_embedding",
            "projector.ln_weight": f"{HF_PROJECTOR_PREFIX}.0.weight",
            "projector.ln_bias": f"{HF_PROJECTOR_PREFIX}.0.bias",
            "projector.fc1_weight": f"{HF_PROJECTOR_PREFIX}.1.weight",
            "projector.fc2_weight": f"{HF_PROJECTOR_PREFIX}.3.weight",
        }
        for i in range(num_layers):
            p = f"layers.{i}"
            c = f"{v}.encoder.layers.{i}"
            m[f"{p}.norm1.weight"] = f"{c}.norm1.weight"
            m[f"{p}.attn.qkv_weight"] = f"{c}.attn.qkv.weight"
            m[f"{p}.attn.q_norm_weight"] = f"{c}.attn.q_norm.weight"
            m[f"{p}.attn.k_norm_weight"] = f"{c}.attn.k_norm.weight"
            m[f"{p}.attn.proj_weight"] = f"{c}.attn.proj.weight"
            m[f"{p}.attn.proj_bias"] = f"{c}.attn.proj.bias"
            m[f"{p}.mlp.norm_weight"] = f"{c}.norm2.weight"
            m[f"{p}.mlp.fc1_weight"] = f"{c}.mlp.fc1.weight"
            m[f"{p}.mlp.fc1_bias"] = f"{c}.mlp.fc1.bias"
            m[f"{p}.mlp.fc2_weight"] = f"{c}.mlp.fc2.weight"
            m[f"{p}.mlp.fc2_bias"] = f"{c}.mlp.fc2.bias"
            m[f"{p}.ls1"] = f"{c}.ls1"
            m[f"{p}.ls2"] = f"{c}.ls2"
        return m

    def load_weights(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        cache_dir: str | None = None,
    ) -> None:
        """Load the vision tower and mlp1 weights from the NVLM-D checkpoint."""
        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        tp_group = get_neuron_encoder_tp_group()
        mappings = self.build_weight_mappings(len(self.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        sd = checkpoint.load_sharded(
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
