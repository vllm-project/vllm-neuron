# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen3.5 dense text stack (BF16)
===============================

Neuron implementation of the ``qwen3_5_text`` decoder, the language model of
openbmb/MiniCPM-V-4.6. The decoder is a hybrid dense model:

  - 18 gated-delta-net (GDN) linear-attention layers. Each layer keeps a
    per-request recurrent state: a causal-conv state and an fp32 delta-rule
    state.
  - 6 gated full-attention layers (each fourth layer) with per-head QK-norm,
    partial RoPE (64 of 256 dims) and a sigmoid output gate.
  - A dense SiLU MLP in each layer, and an LM head tied to the embedding.

The recurrent state lives in the recurrent cache of vLLM Neuron Model Runner
V2: each GDN layer declares a ``RecurrentLayerSpec`` and reads and writes one
state page per request with ``read_mamba_state_pages`` and
``write_mamba_state_pages``. The attention layers use the paged KV cache.

Supported parallelism: TP. Hidden states stay replicated on each rank. Each
token mixer and each MLP ends with one all-reduce.

Kernels on the device (each has a torch path, which CPU mode uses):
  - Full attention: ``NF.qkv_proj`` for the fused q|gate|k|v projection and
    ``NF.o_proj``. ``NF.flash_attention`` takes the torch path at head_dim
    256, over the paged context with per-query bounds.
  - GDN: ``NF.qkv_proj`` for the fused qkv|z|b|a input projection,
    ``gdn_conv1d``, ``gdn_prefill`` (gdn_cte), ``gdn_decode`` (gdn_tkg) and
    ``NF.o_proj`` for out_proj, from ``vllm_neuron.functional.gated_delta_net``.
  - MLP: ``NF.mlp``.

The vision tower is not part of this module. See README.md for the modality
coverage.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Model-specific code.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional import gated_delta_net as gdn
from vllm_neuron.functional.recurrent_state import (
    prepare_mamba_state_cache_access,
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen3_5Config,
    gdn_recurrent_layer_spec,
    gdn_state_layout,
)

logger = logging.getLogger(__name__)

# Prefix of the text stack in the checkpoint.
CHECKPOINT_TEXT_PREFIX = "model.language_model"

# A projection weight for the qkv_proj kernel gets zero columns up to a
# multiple of this value. The model drops the output of these columns.
PROJ_COLUMN_ALIGN = 128


def _aligned_width(width: int) -> int:
    return -(-width // PROJ_COLUMN_ALIGN) * PROJ_COLUMN_ALIGN


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Append zero rows to ``tensor`` until it has ``rows`` rows."""
    pad = rows - tensor.shape[0]
    if pad == 0:
        return tensor
    zeros = torch.zeros(
        pad, *tensor.shape[1:], dtype=tensor.dtype, device=tensor.device
    )
    return torch.cat([tensor, zeros], dim=0)


def _project_columns(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``x @ weight`` for ``x`` ``[T, H]`` with the qkv_proj kernel.

    The kernel takes the BSD layout ``[1, T, H]`` and applies no norm.
    """
    return NF.qkv_proj(hidden=x.unsqueeze(0), qkv_weights=weight).squeeze(0)


def validate_tp_size(config: Qwen3_5Config, tp_size: int) -> None:
    """Raise ValueError if the TP degree cannot shard the text stack.

    The LM head shares the embedding weight and shards the vocabulary without
    padding, so the TP degree must divide the vocabulary size.
    """
    divisible = {
        "num_attention_heads": config.num_attention_heads,
        "linear_num_key_heads": config.linear_num_key_heads,
        "linear_num_value_heads": config.linear_num_value_heads,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in divisible.items():
        if value % tp_size != 0:
            raise ValueError(
                f"{name} ({value}) is not divisible by the tensor-parallel size "
                f"({tp_size}). Use a tensor-parallel size that divides {value}."
            )
    nkv = config.num_key_value_heads
    if nkv % tp_size != 0 and tp_size % nkv != 0:
        raise ValueError(
            f"num_key_value_heads ({nkv}) and the tensor-parallel size "
            f"({tp_size}) do not divide each other. Use a tensor-parallel size "
            f"that is a factor or a multiple of {nkv}."
        )


# =============================================================================
# Section 1: Norms and RoPE
# =============================================================================


class Qwen3_5RMSNorm(nn.Module):
    """RMSNorm that scales by ``1 + weight``. Compute in fp32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = x * (1.0 + self.weight.to(torch.float32))
        return x.to(input_dtype)


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """GDN output norm: ``weight * rmsnorm(x) * silu(gate)``. The weight is
    not offset by 1."""
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * xf.to(input_dtype)
    out = out * F.silu(gate.to(torch.float32))
    return out.to(input_dtype)


def rotary_cos_sin(
    positions: torch.Tensor, rotary_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 ``cos`` and ``sin`` of shape ``[T, rotary_dim]``.

    <-- MODEL-SPECIFIC: The text stack has a multimodal RoPE. For text tokens
    the three position components are equal, so it is equal to 1D RoPE on the
    first ``rotary_dim`` dims.
    """
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=positions.device)
            / rotary_dim
        )
    )
    freqs = positions.to(torch.float32).reshape(-1, 1) * inv_freq.reshape(1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotate-half RoPE to the first ``cos.shape[-1]`` dims of ``x``.

    ``x`` is ``[T, heads, head_dim]``. ``cos`` and ``sin`` are ``[T, rotary_dim]``.
    """
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    xf = x.to(torch.float32)
    x_rot, x_pass = xf[..., :rotary_dim], xf[..., rotary_dim:]
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    x_rot = x_rot * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)
    return torch.cat((x_rot, x_pass), dim=-1).to(x.dtype)


# =============================================================================
# Section 2: Gated full attention
# =============================================================================


class Qwen3_5Attention(nn.Module):
    """Gated GQA attention with QK-norm and partial RoPE.

    >>> PARALLELISM: TP <<<
    - Q heads are sharded. KV heads are replicated when TP > num_kv_heads.
    - The O projection is row-parallel and ends with an all-reduce.

    Kernels: ``NF.qkv_proj`` (BSD layout, no norm) for q|gate|k|v,
    ``NF.flash_attention`` and ``NF.o_proj``.

    <-- MODEL-SPECIFIC:
    - q_proj gives [q_h | gate_h] for each head h. The output is
      ``attn * sigmoid(gate)``.
    - head_dim is 256. The attention kernels of vLLM Neuron 0.32 support a
      maximum of 128. The model gathers the paged context of each request and
      calls ``NF.flash_attention``, which takes its torch path at this head
      dim, for prefill and decode. Per-query bounds give the causal mask.
    """

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        self.num_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_kv_heads_per_rank = self.num_key_value_heads // self.world_size
            self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_heads_per_rank // self.num_kv_heads_per_rank
        )

        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        # Per-rank column layout: [q | gate | k | v].
        self.split_sizes = [self.q_size, self.q_size, self.kv_size, self.kv_size]
        self.qkvg_weight = nn.Parameter(
            torch.empty(self.hidden_size, sum(self.split_sizes), dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )

        # <-- MODEL-SPECIFIC: Per-head QK-norm with a (1 + w) scale
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches are bound externally: [num_blocks, kv_heads, block_size, head_dim]
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _kv_heads_of_rank(self, rank: int) -> list[int]:
        if self.num_kv_replicas > 1:
            return [rank // self.num_kv_replicas]
        start = rank * self.num_kv_heads_per_rank
        return list(range(start, start + self.num_kv_heads_per_rank))

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Shard Q/gate by head and select the KV heads. <<<"""
        head_dim = self.head_dim
        heads_per_rank = self.num_heads_per_rank

        def qkvg_transform(slices, rank):
            q_proj, k_proj, v_proj = slices
            q_parts, gate_parts = [], []
            for head in range(rank * heads_per_rank, (rank + 1) * heads_per_rank):
                base = head * 2 * head_dim
                q_parts.append(q_proj[base : base + head_dim, :])
                gate_parts.append(q_proj[base + head_dim : base + 2 * head_dim, :])
            k_parts, v_parts = [], []
            for head in self._kv_heads_of_rank(rank):
                k_parts.append(k_proj[head * head_dim : (head + 1) * head_dim, :])
                v_parts.append(v_proj[head * head_dim : (head + 1) * head_dim, :])
            return torch.cat(q_parts + gate_parts + k_parts + v_parts, dim=0).T

        set_weight_loader(
            self.qkvg_weight, SafetensorsWeightLoader(transform=qkvg_transform)
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        block_table = meta["block_table_tensor"]
        block_size = meta["block_size"]
        slot_mapping = meta["slot_mapping"]

        tokens = hidden_states.shape[0]
        batch = block_table.shape[0]
        if tokens % batch != 0:
            raise ValueError(
                f"The token count ({tokens}) is not a multiple of the batch size "
                f"({batch}). Speculative decode is not supported for this model."
            )
        tokens_per_seq = tokens // batch

        # The qkv kernel gives [1, T, q | gate | k | v] in the BSD layout. The
        # QK-norm and the partial RoPE do not fit the fused kernel options, so
        # apply them after the projection.
        proj = _project_columns(hidden_states.to(self.dtype), self.qkvg_weight)
        q, gate, k, v = torch.split(proj, self.split_sizes, dim=-1)
        q = self.q_norm(q.reshape(tokens, self.num_heads_per_rank, self.head_dim))
        k = self.k_norm(k.reshape(tokens, self.num_kv_heads_per_rank, self.head_dim))
        v = v.reshape(tokens, self.num_kv_heads_per_rank, self.head_dim)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)

        # Step 1: Write the new K/V to the paged cache. paged_slot_indices
        # sends a pad slot (-1) to the null block.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkv = self.num_kv_heads_per_rank
        head_indices = torch.arange(
            nkv, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(tokens)
        put_index = (
            block_indices.repeat(nkv),
            head_indices,
            position_indices.repeat(nkv),
        )
        self.k_cache.index_put_(
            put_index,
            k.transpose(0, 1).reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            put_index,
            v.transpose(0, 1).reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        # Step 2: Read the full context of each sequence from the cache. The
        # runner gives -1 for an unused block. Read block 0 for it, because
        # the KV bounds remove these keys.
        safe_table = torch.where(block_table >= 0, block_table, 0).to(torch.long)
        num_blocks = safe_table.shape[1]
        context_len = num_blocks * block_size
        keys = self.k_cache[safe_table]  # [B, nb, nkv, bs, D]
        values = self.v_cache[safe_table]
        # [B * nkv, ctx, D]. The KV batch index is b * nkv + kv_head.
        keys = keys.permute(0, 2, 1, 3, 4).reshape(
            batch * nkv, context_len, self.head_dim
        )
        values = values.permute(0, 2, 1, 3, 4).reshape(
            batch * nkv, context_len, self.head_dim
        )

        # Step 3: Causal attention over the context. The Q batch index is
        # (b * nkv + kv_head) * groups + g, so each Q batch maps to its KV
        # batch (native GQA).
        groups = self.num_key_value_groups
        query = (
            q.reshape(batch, tokens_per_seq, nkv, groups, self.head_dim)
            .permute(0, 2, 3, 1, 4)
            .reshape(batch * nkv * groups, tokens_per_seq, self.head_dim)
        )
        # Query i of a sequence reads the keys [0, position_i]. A pad token
        # can have a negative position. Clamp its bound so that it reads key 0.
        query_bound_max = (
            (positions.to(torch.int32) + 1)
            .clamp(min=1)
            .reshape(batch, 1, tokens_per_seq)
            .expand(batch, nkv * groups, tokens_per_seq)
            .reshape(batch * nkv * groups, tokens_per_seq, 1)
            .contiguous()
        )
        query_bound_min = torch.zeros_like(query_bound_max)
        attn_output = NF.flash_attention(
            query.to(self.dtype),
            keys.to(self.dtype),
            values.to(self.dtype),
            scale=self.scaling,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=query_bound_min,
            bound_max=query_bound_max,
        )  # [B * nkv * groups, S, D]
        attn_output = (
            attn_output.reshape(batch, nkv * groups, tokens_per_seq, self.head_dim)
            .transpose(1, 2)
            .reshape(tokens, self.q_size)
        )

        # <-- MODEL-SPECIFIC: Sigmoid output gate
        attn_output = attn_output * torch.sigmoid(gate)
        output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 3: Gated delta net
# =============================================================================


class Qwen3_5GatedDeltaNet(nn.Module):
    """Gated-delta-net linear attention with a per-request recurrent state.

    >>> PARALLELISM: TP <<<
    - Rank r owns the K heads [r*nk, (r+1)*nk) and the V heads that read them.
      in_proj_qkv and conv1d are sharded block by block (q, k, v).
    - z, a, b, A_log and dt_bias are sharded by V head. out_proj is
      row-parallel and ends with an all-reduce.

    State (``gdn_state_layout``, one page for each request, bound by
    ``bind_kv_cache``):
    - conv: ``[conv_dim_per_rank, K - 1]`` in the model dtype.
    - ssm: ``[Hv_per_rank, Dk, Dv]`` in fp32.
    The step reads the page in ``recurrent_state_read_page_ids`` (zeros for a
    cold request) and writes the page in ``recurrent_state_write_page_ids``.
    Page 0 is the null page: a pad row reads zeros and writes nothing.

    Kernels (each has a torch path):
    - Prefill and decode: ``NF.qkv_proj`` for the fused input projection and
      ``NF.o_proj`` for out_proj, ``gdn.gdn_conv1d`` for the causal conv.
    - Prefill: ``gdn.gdn_prefill`` (gdn_cte).
    - Decode: ``gdn.gdn_decode`` (gdn_tkg). The decode kernel also does the
      L2 norm, the gates and the gated RMSNorm.
    """

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.linear_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel = config.linear_conv_kernel_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim

        # >>> PARALLELISM: Head sharding <<<
        self.nk = self.num_k_heads // self.world_size
        self.nv = self.num_v_heads // self.world_size
        self.key_dim_per_rank = self.nk * self.head_k_dim
        self.value_dim_per_rank = self.nv * self.head_v_dim
        self.conv_dim_per_rank = 2 * self.key_dim_per_rank + self.value_dim_per_rank
        self.state_shapes, self.state_dtypes = gdn_state_layout(config, self.world_size)

        # One fused input projection for the qkv_proj kernel. Per-rank column
        # layout: [qkv | z | b | a | zero pad].
        self.in_proj_split = [
            self.conv_dim_per_rank,
            self.value_dim_per_rank,
            self.nv,
            self.nv,
        ]
        self.in_proj_width = _aligned_width(sum(self.in_proj_split))
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.in_proj_width, dtype=self.dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, self.conv_kernel, dtype=self.dtype)
        )
        # Keep A_log and dt_bias in fp32 to hold the checkpoint values exactly.
        self.A_log = nn.Parameter(torch.empty(self.nv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.nv, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.empty(self.head_v_dim, dtype=self.dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.value_dim_per_rank, self.hidden_size, dtype=self.dtype)
        )

        # Bound by bind_kv_cache. The Model Runner V2 forward adapter finds the
        # recurrent cache owners by ``state_cache_bases``.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

        # Constant masks of gdn_cte. The buffer is on the CPU and moves to the
        # device with the model. It is not in the checkpoint.
        self.register_buffer(
            "gdn_mask_pack", gdn.build_gdn_mask_pack(), persistent=False
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Block-wise sharding of the fused q/k/v rows. <<<"""
        kd, vd = self.key_dim_per_rank, self.value_dim_per_rank
        key_dim, nv = self.key_dim, self.nv

        def qkv_rows(tensor, rank):
            return torch.cat(
                [
                    tensor[rank * kd : (rank + 1) * kd],
                    tensor[key_dim + rank * kd : key_dim + (rank + 1) * kd],
                    tensor[2 * key_dim + rank * vd : 2 * key_dim + (rank + 1) * vd],
                ],
                dim=0,
            )

        width = self.in_proj_width

        def in_proj_transform(slices, rank):
            qkv, z, b, a = slices
            rows = torch.cat(
                [
                    qkv_rows(qkv, rank),
                    z[rank * vd : (rank + 1) * vd],
                    b[rank * nv : (rank + 1) * nv],
                    a[rank * nv : (rank + 1) * nv],
                ],
                dim=0,
            )
            return _pad_rows(rows, width).T

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform)
        )
        set_weight_loader(
            self.conv1d_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: qkv_rows(slices[0], rank).reshape(
                    kd * 2 + vd, -1
                )
            ),
        )
        for param in (self.A_log, self.dt_bias):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=0, shard_size=nv, num_shards=self.world_size
                ),
            )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=vd,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # -- Shared math ----------------------------------------------------------

    def _project(self, hidden_states: torch.Tensor):
        """Return ``mixed_qkv``, ``z``, ``b`` and ``a`` with one qkv_proj kernel."""
        proj = _project_columns(hidden_states.to(self.dtype), self.in_proj_weight)
        mixed_qkv, z, b, a, _ = torch.split(
            proj,
            self.in_proj_split + [self.in_proj_width - sum(self.in_proj_split)],
            dim=-1,
        )
        # The conv and GDN kernels read their inputs from HBM. Give them
        # dense tensors, not column views of the fused output.
        return mixed_qkv.contiguous(), z.contiguous(), b.contiguous(), a.contiguous()

    def _torch_conv(self, window: torch.Tensor) -> torch.Tensor:
        """Depthwise causal conv and SiLU of ``[R, C, L]``, without left padding.

        Return ``[R, C, L - K + 1]``. Compute in fp32 and round to the model
        dtype, as the conv kernels do.
        """
        out = F.conv1d(
            window.to(torch.float32),
            self.conv1d_weight.to(torch.float32).unsqueeze(1),
            groups=self.conv_dim_per_rank,
        )
        return F.silu(out).to(self.dtype)

    def _conv(self, mixed: torch.Tensor, prev_conv: torch.Tensor) -> torch.Tensor:
        """Causal conv and SiLU of ``mixed`` ``[R, C, S]`` after ``prev_conv``.

        ``prev_conv`` is ``[R, C, K - 1]``, the last ``K - 1`` inputs before
        ``mixed``. Return ``[R, C, S]``.
        """
        prev_conv = prev_conv.to(self.dtype)
        if gdn.gdn_conv1d_reject_reason(mixed, prev_conv, self.conv_kernel) is None:
            return gdn.gdn_conv1d(mixed, self.conv1d_weight, prev_conv)
        return self._torch_conv(torch.cat([prev_conv, mixed], dim=-1))

    def _conv_tail(
        self, prev_conv: torch.Tensor, mixed: torch.Tensor, num_valid: torch.Tensor
    ) -> torch.Tensor:
        """Return the new conv state, the last ``K - 1`` real inputs of each row.

        In the window ``[prev_conv | mixed]`` (``[R, C, K - 1 + S]``), these are
        the columns ``[num_valid, num_valid + K - 1)``. The window is not built:
        a slice of a concat reads two parent tensors, which the compiler
        rejects (NCC_IRAC901). Each source gets a one-hot matmul. Each output
        column has one nonzero term, so the selection is exact.
        """
        history = self.conv_kernel - 1
        device = mixed.device
        out_col = torch.arange(history, device=device).reshape(1, 1, -1)
        target = num_valid.reshape(-1, 1, 1).to(torch.long) + out_col  # [R, 1, K-1]
        prev_col = torch.arange(history, device=device).reshape(1, -1, 1)
        new_col = (
            torch.arange(mixed.shape[-1], device=device).reshape(1, -1, 1) + history
        )
        from_prev = (prev_col == target).to(self.dtype)  # [R, K-1, K-1]
        from_new = (new_col == target).to(self.dtype)  # [R, S, K-1]
        return torch.bmm(prev_conv.to(self.dtype), from_prev) + torch.bmm(
            mixed, from_new
        )

    def _shift_conv(self, prev_conv: torch.Tensor, mixed: torch.Tensor) -> torch.Tensor:
        """Return ``[prev_conv[..., 1:] | mixed]`` for one new token of each row.

        ``prev_conv`` is ``[R, C, K - 1]`` and ``mixed`` is ``[R, C, 1]``. One-hot
        matmuls place the columns, so no op reads a concat and the copy is
        exact.
        """
        history = self.conv_kernel - 1
        device = mixed.device
        row = torch.arange(history, device=device).reshape(-1, 1)
        col = torch.arange(history, device=device).reshape(1, -1)
        shift = (row == col + 1).to(self.dtype)  # [K-1, K-1]
        place = (col == history - 1).to(self.dtype)  # [1, K-1]
        return prev_conv.to(self.dtype) @ shift + mixed @ place

    def _split_heads(self, conv_out: torch.Tensor):
        """Split ``[..., C]`` into raw ``q``, ``k`` (K heads) and ``v`` (V heads)."""
        lead = conv_out.shape[:-1]
        kd = self.key_dim_per_rank
        q = conv_out[..., :kd].reshape(*lead, self.nk, self.head_k_dim)
        k = conv_out[..., kd : 2 * kd].reshape(*lead, self.nk, self.head_k_dim)
        v = conv_out[..., 2 * kd :].reshape(*lead, self.nv, self.head_v_dim)
        return q, k, v

    def _gates(self, b: torch.Tensor, a: torch.Tensor, valid: torch.Tensor):
        """Return the fp32 log decay ``g`` and the update gate ``beta``.

        A pad token gets ``g = 0`` and ``beta = 0``, so it does not change the
        state.
        """
        beta = torch.sigmoid(b).to(torch.float32)
        g = -self.A_log.to(torch.float32).exp() * F.softplus(
            a.to(torch.float32) + self.dt_bias.to(torch.float32)
        )
        mask = valid.to(torch.float32).unsqueeze(-1)
        return g * mask, beta * mask

    def _norm(self, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Apply the gated RMSNorm to ``[T, Hv, Dv]`` and return ``[T, Hv * Dv]``."""
        tokens = z.shape[0]
        core = core.to(self.dtype).reshape(tokens * self.nv, self.head_v_dim)
        z = z.reshape(tokens * self.nv, self.head_v_dim)
        out = gated_rms_norm(core, z, self.norm_weight, self.eps)
        return out.reshape(tokens, self.value_dim_per_rank)

    def _out_proj(self, out: torch.Tensor) -> torch.Tensor:
        output = NF.o_proj(
            out.to(self.dtype).unsqueeze(0), self.out_proj_weight
        ).squeeze(0)
        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    # -- Recurrent state ------------------------------------------------------

    def _read_state(self, meta: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(conv [R, C, K - 1], ssm [R, Hv, Dk, Dv])``. A cold row reads zeros."""
        conv, ssm = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_read_page_ids"].to(torch.int32),
            cold=meta["recurrent_state_cold"],
        )
        return conv, ssm

    def _write_state(self, meta: dict, conv: torch.Tensor, ssm: torch.Tensor) -> None:
        """Write the new state of each row to its write page. Page 0 writes nothing."""
        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"].to(torch.int32),
            (conv.to(self.state_dtypes[0]), ssm.to(self.state_dtypes[1])),
        )

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Mix the tokens of each request with the gated delta rule.

        Args:
            hidden_states: ``[T, H]`` normalized hidden states.
            attn_metadata: Per-layer step metadata of the runner.
            valid: ``[T]`` bool, True for a real token.
            is_prefill: True for a prefill step.
        """
        if not self.state_cache_bases:
            raise RuntimeError(
                f"The recurrent state of {self.layer_name} is not bound. Call "
                "bind_kv_cache() before the forward."
            )
        meta = attn_metadata[self.layer_name]
        if is_prefill:
            return self._forward_prefill(hidden_states, meta, valid)
        return self._forward_decode(hidden_states, meta, valid)

    def _forward_prefill(self, hidden_states, meta, valid):
        rows = meta["recurrent_state_read_page_ids"].shape[0]
        tokens = hidden_states.shape[0]
        if tokens % rows != 0:
            raise ValueError(
                f"The prefill step has {tokens} tokens for {rows} requests. The "
                "gated delta net needs the same padded length for each request."
            )
        seq = tokens // rows
        mixed_qkv, z, b, a = self._project(hidden_states)
        # Zero the pad tokens before the conv. The runner puts the pad tokens
        # of a request after its real tokens.
        mixed_qkv = mixed_qkv * valid.to(mixed_qkv.dtype).unsqueeze(-1)
        mixed = (
            mixed_qkv.reshape(rows, seq, -1).transpose(1, 2).contiguous()
        )  # [R, C, S]

        prev_conv, prev_ssm = self._read_state(meta)
        conv_out = self._conv(mixed, prev_conv).transpose(1, 2)  # [R, S, C]
        q, k, v = self._split_heads(conv_out)
        g, beta = self._gates(b, a, valid)
        g = g.reshape(rows, seq, self.nv)
        beta = beta.reshape(rows, seq, self.nv)

        q, k, v = q.to(self.dtype), k.to(self.dtype), v.to(self.dtype)
        if gdn.gdn_prefill_reject_reason(q, v) is None:
            # gdn_cte normalizes q and k and maps the V heads to the K heads.
            core, new_ssm = gdn.gdn_prefill(
                q, k, v, g, beta, prev_ssm, self.gdn_mask_pack
            )
        else:
            q, k = gdn.repeat_gdn_key_heads(q, k, self.nv)
            core, new_ssm = gdn.chunked_gated_delta_rule(
                q, k, v, g, beta, initial_state=prev_ssm
            )
        num_valid = valid.reshape(rows, seq).to(torch.long).sum(dim=1)
        new_conv = self._conv_tail(prev_conv, mixed, num_valid)
        self._write_state(meta, new_conv, new_ssm)
        core = core.reshape(tokens, self.nv, self.head_v_dim)
        return self._out_proj(self._norm(core, z))

    def _forward_decode(self, hidden_states, meta, valid):
        rows = hidden_states.shape[0]
        if meta["recurrent_state_read_page_ids"].shape[0] != rows:
            raise ValueError(
                f"The decode step has {rows} tokens for "
                f"{meta['recurrent_state_read_page_ids'].shape[0]} requests. The "
                "gated delta net takes one token for each request. Speculative "
                "decoding is not supported for this model."
            )
        mixed_qkv, z, b, a = self._project(hidden_states)
        prev_conv, prev_ssm = self._read_state(meta)
        prev_conv = prev_conv.to(self.dtype)
        mixed = mixed_qkv.unsqueeze(-1)  # [R, C, 1]
        conv_out = self._conv(mixed, prev_conv)[..., 0]  # [R, C]
        new_conv = self._shift_conv(prev_conv, mixed)
        q, k, v = self._split_heads(conv_out.unsqueeze(1))  # [R, 1, heads, D]

        if gdn.gdn_decode_reject_reason(q, v, self.eps) is None:
            # gdn_tkg does the L2 norm, the gates and the gated RMSNorm. A pad
            # row gets no-op gates.
            out, new_ssm = gdn.gdn_decode(
                q,
                k,
                v,
                a.reshape(rows, 1, self.nv),
                b.reshape(rows, 1, self.nv),
                z.reshape(rows, 1, self.nv, self.head_v_dim),
                self.A_log,
                self.dt_bias,
                self.norm_weight,
                prev_ssm,
                token_valid_mask=valid,
            )
            out = out.reshape(rows, self.value_dim_per_rank)
        else:
            g, beta = self._gates(b, a, valid)
            q, k = gdn.repeat_gdn_key_heads(q, k, self.nv)
            core, new_ssm = gdn.recurrent_gated_delta_rule(
                q, k, v, g.unsqueeze(1), beta.unsqueeze(1), initial_state=prev_ssm
            )
            out = self._norm(core.reshape(rows, self.nv, self.head_v_dim), z)

        # A pad row keeps its state. Its write page is the null page, so the
        # write does not reach the cache either.
        keep = valid.reshape(-1, 1, 1)
        new_conv = torch.where(keep, new_conv, prev_conv)
        new_ssm = torch.where(keep.unsqueeze(-1), new_ssm.to(prev_ssm.dtype), prev_ssm)
        self._write_state(meta, new_conv, new_ssm)
        return self._out_proj(out)


# =============================================================================
# Section 4: Dense MLP
# =============================================================================


class Qwen3_5MLP(nn.Module):
    """SiLU-gated MLP.

    >>> PARALLELISM: TP <<<
    gate_proj and up_proj are column-parallel, down_proj is row-parallel and
    ends with an all-reduce.
    """

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype
        hidden = config.hidden_size
        inter = config.intermediate_size // self.world_size
        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, inter, dtype=self.dtype)
        )
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=self.dtype))
        self.down_proj_weight = nn.Parameter(
            torch.empty(inter, hidden, dtype=self.dtype)
        )
        column = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, column)
        set_weight_loader(self.up_proj_weight, column)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = NF.mlp(
            x.to(self.dtype),
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out


# =============================================================================
# Section 5: Decoder layer and text model
# =============================================================================


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == LINEAR_ATTENTION:
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self, hidden_states, positions, cos, sin, attn_metadata, valid, is_prefill
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == LINEAR_ATTENTION:
            hidden_states = self.linear_attn(
                hidden_states, attn_metadata, valid, is_prefill
            )
        else:
            hidden_states = self.self_attn(
                hidden_states, positions, cos, sin, attn_metadata
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3_5TextModel(nn.Module):
    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()

        # >>> PARALLELISM: Vocab-sharded embedding, full token output <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        input_ids,
        positions,
        attn_metadata,
        valid,
        is_prefill: bool,
        rank=None,
        inputs_embeds=None,
        is_token_ids=None,
    ):
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )
        cos, sin = rotary_cos_sin(
            positions, self.config.rotary_dim, self.config.rope_theta
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, cos, sin, attn_metadata, valid, is_prefill
            )
        return self.norm(hidden_states)


# =============================================================================
# Section 6: LM head, KV spec and weight loading
# =============================================================================


class Qwen3_5ForCausalLM(nn.Module):
    """Qwen3.5 dense text stack with a column-parallel LM head."""

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size)

        self.model = Qwen3_5TextModel(config)
        self.attention_layer_ids = [
            i for i, t in enumerate(config.layer_types) if t == FULL_ATTENTION
        ]
        self.metadata_layer_name = f"layers.{self.attention_layer_ids[0]}.self_attn"

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        debug_logits_enabled = (
            neuron_config is not None and neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            neuron_config is not None and neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "Qwen3_5ForCausalLM":
        return cls(Qwen3_5Config.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decode is not supported for this model. Remove "
                "the speculative config."
            )
        positions = positions.to(torch.int32)
        meta = attn_metadata[self.metadata_layer_name]
        max_query_len = meta["max_query_len"]
        is_prefill = max_query_len > meta["decode_token_threshold"]
        # A real token has a KV slot in a real block (block id >= 1). The
        # runner maps a pad token to the null block 0. The recurrent groups
        # have no KV slots, so read the slots of the attention group.
        valid = meta["slot_mapping"] > 0

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata,
            valid,
            is_prefill,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        if (
            not is_prefill
            and max_query_len == 1
            and sampling_positions is not None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    # ── KV cache and recurrent state ─────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        """Return a KV layer for each attention layer and a recurrent layer for each GDN layer."""
        layers = []
        for layer in self.model.layers:
            if layer.layer_type == FULL_ATTENTION:
                attn = layer.self_attn
                layers.append(
                    LayerSpec(
                        name=attn.layer_name,
                        num_kv_heads=attn.num_kv_heads_per_rank,
                        head_size=attn.head_dim,
                        dtype=attn.dtype,
                    )
                )
            else:
                layers.append(
                    gdn_recurrent_layer_spec(
                        layer.linear_attn.layer_name, self.config, self.world_size
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches of the attention layers and the state pages of the GDN layers."""
        for layer in self.model.layers:
            attention = layer.layer_type == FULL_ATTENTION
            mixer = layer.self_attn if attention else layer.linear_attn
            name = mixer.layer_name
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} is not initialized.")
            views = kv_caches[name]
            if attention:
                mixer.k_cache, mixer.v_cache = views[0], views[1]
                continue
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The cache of {name} has {len(views)} state views. Give "
                    f"{len(mixer.state_shapes)} views (conv, ssm)."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {name} has the shape "
                        f"{tuple(view.shape[1:])} {view.dtype}. Use {tuple(shape)} "
                        f"{dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # ── Weight loading ───────────────────────────────────────────────────

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Map each parameter name to its checkpoint key or keys."""
        src = CHECKPOINT_TEXT_PREFIX
        # <-- MODEL-SPECIFIC: The LM head shares the embedding weight when the
        # checkpoint ties them.
        lm_head = (
            f"{src}.embed_tokens.weight"
            if self.config.tie_word_embeddings
            else "lm_head.weight"
        )
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": f"{src}.embed_tokens.weight",
            "model.norm.weight": f"{src}.norm.weight",
            "lm_head.weight": lm_head,
        }
        for i, layer in enumerate(self.model.layers):
            dst, ckpt = f"model.layers.{i}", f"{src}.layers.{i}"
            mappings[f"{dst}.input_layernorm.weight"] = f"{ckpt}.input_layernorm.weight"
            mappings[f"{dst}.post_attention_layernorm.weight"] = (
                f"{ckpt}.post_attention_layernorm.weight"
            )
            if layer.layer_type == FULL_ATTENTION:
                a, c = f"{dst}.self_attn", f"{ckpt}.self_attn"
                mappings[f"{a}.qkvg_weight"] = [
                    f"{c}.q_proj.weight",
                    f"{c}.k_proj.weight",
                    f"{c}.v_proj.weight",
                ]
                mappings[f"{a}.o_proj_weight"] = f"{c}.o_proj.weight"
                mappings[f"{a}.q_norm.weight"] = f"{c}.q_norm.weight"
                mappings[f"{a}.k_norm.weight"] = f"{c}.k_norm.weight"
            else:
                a, c = f"{dst}.linear_attn", f"{ckpt}.linear_attn"
                mappings[f"{a}.in_proj_weight"] = [
                    f"{c}.in_proj_qkv.weight",
                    f"{c}.in_proj_z.weight",
                    f"{c}.in_proj_b.weight",
                    f"{c}.in_proj_a.weight",
                ]
                mappings[f"{a}.conv1d_weight"] = f"{c}.conv1d.weight"
                mappings[f"{a}.A_log"] = f"{c}.A_log"
                mappings[f"{a}.dt_bias"] = f"{c}.dt_bias"
                mappings[f"{a}.norm_weight"] = f"{c}.norm.weight"
                mappings[f"{a}.out_proj_weight"] = f"{c}.out_proj.weight"
            m, c = f"{dst}.mlp", f"{ckpt}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{m}.{proj}_weight"] = f"{c}.{proj}.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of each text-stack weight from the checkpoint.

        Each weight keeps the dtype of its parameter. A_log and dt_bias stay
        in fp32. The vision-tower and merger weights are not read.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        missing = [
            name
            for name, param in self.named_parameters()
            if name not in result.state_dict or param.is_meta
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters did not load, for example "
                f"{missing[:4]}. Make sure that the checkpoint is complete."
            )

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Index the checkpoint for the CPU compile path. Read no weights."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
