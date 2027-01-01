# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BAGEL-7B-MoT language model (BF16) for text generation on Neuron.

``BagelTextForCausalLM`` holds these parts:

- The Qwen2 language model of BAGEL: 28 layers, GQA with 28 Q heads and 4 KV
  heads of size 128, a bias on Q, K and V, no bias on the output projection,
  a per-head RMSNorm on Q and K before RoPE (``qk_norm``), and a SiLU-gated MLP.
- The untied LM head and the on-device sampler.

The checkpoint has two sets of weights in each text layer (mixture of
transformers): the understanding weights and the generation weights
(``*_moe_gen``). Text generation uses the understanding weights only, so the
loader reads those and skips the generation weights, the vision tower, the
connector, the VAE and the other image generation tensors.

Numerics. The residual stream stays in float32 through all layers. The norms
read the float32 residual and compute in float32. The attention output
projection, the MLP and the LM head return float32 sums, and the TP reductions
run in float32. The RoPE tables are float32. The kernels read bf16 activations
and bf16 weights, so each layer rounds its inputs to bf16 once, as the bf16
reference does, and adds no other rounding.

Kernels:

- Prefill: ``NF.qkv_proj`` (fused QKV, bias, QK norm and RoPE),
  ``NF.flash_attention`` (``NF.segmented_attention`` with segmented prefill),
  ``linear_f32_out`` for the output projection.
- Decode: ``NF.attention_decode`` (fused QKV, bias, QK norm, RoPE, cache write
  and attention), then ``linear_f32_out`` for the output projection.
- MLP: ``mlp_f32_out`` (the nkilib CTE kernel) in kernel-sized chunks of the
  intermediate dimension, in prefill and decode.
- LM head: ``linear_f32_out``.

Each kernel uses its torch fallback when the kernel cannot run, for example in
CPU mode without the NKI simulator.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import BagelTextConfig
from .linear_f32_out import linear_f32_out
from .mlp_f32 import mlp_f32_out
from .weight_loaders import head_sharded_qkv_bias_loader, intermediate_chunk_loader

# Checkpoint prefixes of the language model.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"

# The nkilib MLP prefill kernel accepts at most 8 PSUM banks of 512 columns.
# The text MLP therefore runs the intermediate dimension in chunks of at most
# 4096 columns. Each chunk is a whole number of 128-column tiles.
_MLP_TILE = 128
_MLP_MAX_CHUNK = 4096


def decode_rows_to_kt(rows: torch.Tensor, q_size: int) -> torch.Tensor:
    """Change the decode attention rows from [B * S, N * D] to [N * D, B * S].

    The decode kernel with an identity W_out returns row t = b * S + s. This is
    the token order of the decode input rows. The NKI kernel and the torch
    fallback give the same layout.

    Example:
        >>> decode_rows_to_kt(torch.zeros(4, 896), 896).shape
        torch.Size([896, 4])
    """
    if rows.shape[-1] != q_size:
        raise ValueError(
            f"The decode attention output has shape {tuple(rows.shape)}. The "
            f"last dimension must be the Q size ({q_size}). Give an identity "
            "W_out to the decode kernel."
        )
    return rows.reshape(-1, q_size).t()


def tp_head_layout(
    num_attention_heads: int, num_key_value_heads: int, tp: int
) -> tuple[int, int, int]:
    """Return the Q heads, the KV heads and the KV replicas of one TP rank.

    With ``tp`` at least the KV head count, each rank holds one KV head, and
    ``tp // num_key_value_heads`` ranks share it. Otherwise each rank holds
    ``num_key_value_heads // tp`` KV heads.

    Raises:
        ValueError: If ``tp`` does not divide the Q heads, or if ``tp`` and
            the KV head count do not divide one another.

    Example:
        >>> tp_head_layout(28, 4, 4)
        (7, 1, 1)
        >>> tp_head_layout(28, 4, 2)
        (14, 2, 1)
    """
    if num_attention_heads % tp != 0:
        raise ValueError(
            f"The text model has {num_attention_heads} attention heads. The TP "
            f"size is {tp}. Use a TP size that divides the head count."
        )
    if tp >= num_key_value_heads:
        if tp % num_key_value_heads != 0:
            raise ValueError(
                f"The TP size ({tp}) is not a multiple of the KV head count "
                f"({num_key_value_heads}). Use a TP size that divides the KV "
                "heads or is a multiple of them."
            )
        return num_attention_heads // tp, 1, tp // num_key_value_heads
    if num_key_value_heads % tp != 0:
        raise ValueError(
            f"The KV head count ({num_key_value_heads}) is not divisible by the "
            f"TP size ({tp})."
        )
    return num_attention_heads // tp, num_key_value_heads // tp, 1


def mlp_chunk_bounds(intermediate_size: int) -> list[tuple[int, int]]:
    """Split an intermediate size into nearly equal kernel-sized chunks.

    Each chunk has at most 4096 columns. Each chunk boundary is on a
    128-column tile. The last chunk holds the remainder.

    Example:
        >>> mlp_chunk_bounds(4736)
        [(0, 2432), (2432, 4736)]
        >>> mlp_chunk_bounds(2048)
        [(0, 2048)]
    """
    tiles = math.ceil(intermediate_size / _MLP_TILE)
    max_tiles = _MLP_MAX_CHUNK // _MLP_TILE
    num_chunks = math.ceil(tiles / max_tiles)
    base, extra = divmod(tiles, num_chunks)
    bounds = []
    start = 0
    for j in range(num_chunks):
        end = min(
            intermediate_size, start + (base + (1 if j < extra else 0)) * _MLP_TILE
        )
        bounds.append((start, end))
        start = end
    return bounds


# =============================================================================
# Language model
# =============================================================================


class BagelTextRMSNorm(nn.Module):
    """RMSNorm with the computation in float32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class BagelTextRotaryEmbedding(nn.Module):
    """Default RoPE with float32 tables that the CPU computes.

    The forward pass gathers the rows of the tables at the positions. It does
    not compute cos or sin on the device: device trigonometry at large angles
    (about 1000 rad at position 1000) gives tables that differ from the float32
    reference.
    """

    def __init__(self, config: BagelTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.max_positions = config.max_position_embeddings
        # The checkpoint has no tensor for the tables, so build_tables fills
        # them after the load.
        for name in ("cos_table", "sin_table"):
            self.register_buffer(
                name,
                torch.empty(self.max_positions, self.head_dim, dtype=torch.float32),
                persistent=False,
            )

    def build_tables(self, device: torch.device | str) -> None:
        """Compute the float32 cos and sin tables on the CPU, then copy them.

        The formula is the one of the HF ``Qwen2RotaryEmbedding`` in float32.
        Call this after the weight load.

        Example:
            >>> rotary.build_tables("cpu")  # doctest: +SKIP
            >>> rotary.cos_table.shape  # doctest: +SKIP
            torch.Size([32768, 128])
        """
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.int64).float()
                / self.head_dim
            )
        )
        positions = torch.arange(self.max_positions, dtype=torch.int64).float()
        freqs = (inv_freq[:, None] @ positions[None, :]).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_table = emb.cos().to(device)
        self.sin_table = emb.sin().to(device)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index = position_ids.reshape(-1).clamp(0, self.max_positions - 1)
        cos = torch.index_select(self.cos_table, 0, index)
        sin = torch.index_select(self.sin_table, 0, index)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


class BagelTextAttention(nn.Module):
    """GQA attention with a QKV bias and a per-head QK RMSNorm.

    - Both phases: float32 input RMSNorm on the float32 residual, then a
      rounding to bf16.
    - Prefill: all-gather from SP, fused QKV + bias + QK norm + RoPE, the KV
      cache write, flash attention, the output projection with float32 partial
      sums, and a float32 reduce-scatter to SP.
    - Decode: one fused decode kernel with the QKV bias, the QK norm and the
      cache update. Then the output projection with float32 partial sums, and
      a float32 all-reduce.
    """

    def __init__(self, config: BagelTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # Head sharding.
        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        ) = tp_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # The Qwen2 QKV bias.
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        # The W_out of the decode kernel. See forward_decode. The checkpoint has
        # no tensor for it, so build_decode_out_identity fills it after the load.
        self.register_buffer(
            "decode_out_identity",
            torch.empty(q_size, q_size, dtype=self.dtype),
            persistent=False,
        )

        self.input_layernorm = BagelTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )
        # The BAGEL per-head QK RMSNorm, before RoPE.
        self.q_norm = BagelTextRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = BagelTextRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None

        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            head_sharded_qkv_bias_loader(
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def build_decode_out_identity(self, device: torch.device | str) -> None:
        """Fill the identity W_out of the decode kernel on ``device``.

        Call this after the weight load. The model is built on the meta
        device, and the load replaces only the checkpoint tensors. The identity
        is built on the CPU and then copied, as the checkpoint loader does with
        its tensors.

        Example:
            >>> attn.build_decode_out_identity("cpu")  # doctest: +SKIP
            >>> attn.decode_out_identity.shape  # doctest: +SKIP
            torch.Size([896, 896])
        """
        self.decode_out_identity = torch.eye(self.q_size, dtype=self.dtype).to(device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to prefill or decode. This module owns ``input_layernorm``.

        The norm runs here in float32 on the float32 residual. The QKV kernels
        then receive the normalized bf16 activation and apply no norm. An
        in-kernel norm would read the residual after a bf16 rounding, which
        adds one rounding for each layer.
        """
        hidden_states = self.input_layernorm(hidden_states.float())
        hidden_states = hidden_states.to(self.dtype)
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # All-gather from SP.
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape
        cos, sin = position_embeddings

        # Fused QKV + bias + QK norm + RoPE. The input is already normalized
        # (see forward). The RoPE tables are float32 (see BagelTextModel).
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.NO_NORM,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # KV cache write. A padding slot (-1) writes the null block.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Output projection with float32 partial sums. The attention output is
        # [N, D, T], so the reshape gives the [K, T] input of the kernel.
        attn_output = linear_f32_out(
            attn_output.reshape(self.q_size, tokens), self.o_proj_weight
        )

        # Float32 reduce-scatter to the SP layout.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Run the fused decode kernel, then the float32 output projection.

        The kernel adds the QKV bias (``bias_qkv``) after the projection and
        before the QK norm, the same order as prefill.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"The decode token count ({tokens}) is not a multiple of the batch "
            f"size ({B})."
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

        # The kernel reads the RoPE tables in the dtype of the caller. The model
        # gives float32 tables (see BagelTextModel).
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        )
        sin_kernel = (
            sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        )

        assert positions is not None
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # Pass vLLM's shared KV mapping as is: the 2D block table and the slots
        # [B, S]. attention_decode builds the per-head mapping of the kernel
        # from them. Pass the bound 4D cache itself, not a view of it, because
        # the kernel writes the new K and V into it in place (update_cache).
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            # forward applies input_layernorm in float32.
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.view(1, -1),
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            # The in-kernel output projection has no float32 output, so W_out
            # is an identity. The kernel then returns the bf16 attention output
            # as [B * S, N * D] without a change of value.
            W_out=self.decode_out_identity,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # Output projection with float32 partial sums. Row t = b * S + s.
        output = linear_f32_out(
            decode_rows_to_kt(output, self.q_size), self.o_proj_weight
        )

        # Float32 TP all-reduce.
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class BagelTextMLP(nn.Module):
    """SiLU-gated MLP. The intermediate dimension runs in kernel-sized chunks.

    The intermediate dimension is sharded across the TP ranks. The shard of one
    rank (4736 at TP 4) is too wide for one call of the nkilib prefill kernel,
    so the module stores each chunk as its own contiguous parameter and calls
    the kernel one time for each chunk. Each call returns float32 partial sums.
    The module adds them, and the TP reduction runs in float32. The float32 sum
    then goes to the float32 residual stream without a bf16 rounding.

    - Prefill: norm on the SP shard, all-gather, chunks, reduce-scatter.
    - Decode: norm, chunks, all-reduce.

    Each chunk uses the CTE kernel, also in decode, because only CTE gives a
    float32 output with bf16 weights (see ``mlp_f32.py``).
    """

    def __init__(self, config: BagelTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The intermediate size ({config.intermediate_size}) is not "
                f"divisible by the TP size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.chunk_bounds = mlp_chunk_bounds(self.intermediate_size_per_rank)
        dtype = config.torch_dtype
        self.dtype = dtype

        self.post_attention_layernorm = BagelTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        self.gate_proj_chunks = nn.ParameterList()
        self.up_proj_chunks = nn.ParameterList()
        self.down_proj_chunks = nn.ParameterList()
        for start, end in self.chunk_bounds:
            size = end - start
            gate = nn.Parameter(torch.empty(self.hidden_size, size, dtype=dtype))
            up = nn.Parameter(torch.empty(self.hidden_size, size, dtype=dtype))
            down = nn.Parameter(torch.empty(size, self.hidden_size, dtype=dtype))
            column = intermediate_chunk_loader(
                self.intermediate_size_per_rank, start, end, row_parallel=False
            )
            set_weight_loader(gate, column)
            set_weight_loader(up, column)
            set_weight_loader(
                down,
                intermediate_chunk_loader(
                    self.intermediate_size_per_rank, start, end, row_parallel=True
                ),
            )
            self.gate_proj_chunks.append(gate)
            self.up_proj_chunks.append(up)
            self.down_proj_chunks.append(down)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """Return the float32 MLP output. The caller adds the residual.

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first.
        """
        # The norm reads the float32 residual. The kernel reads bf16.
        hidden_states = self.post_attention_layernorm(hidden_states).to(self.dtype)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = None
        for gate, up, down in zip(
            self.gate_proj_chunks, self.up_proj_chunks, self.down_proj_chunks
        ):
            part = mlp_f32_out(hidden_states, gate, up, down)
            output = part if output is None else output + part

        # Float32 TP reduction.
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


class BagelTextDecoderLayer(nn.Module):
    """One decoder layer: attention + residual, then MLP + residual."""

    def __init__(self, config: BagelTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = BagelTextAttention(config, layer_idx=layer_idx)
        self.mlp = BagelTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_prefill = (
            attn_metadata[layer_name]["max_query_len"]
            > attn_metadata[layer_name]["decode_token_threshold"]
        )
        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # The attention output and the MLP output are float32 TP sums. Add
        # them to the residual in float32, and keep the residual in float32.
        # A bf16 residual would round two times in each layer.
        hidden_states = residual.float() + hidden_states.float()
        mlp_out = self.mlp(hidden_states, is_prefill=is_prefill)
        return hidden_states + mlp_out.float()


class BagelTextModel(nn.Module):
    """The BAGEL Qwen2 language model.

    Prefill shards the residual on dim 0 (sequence parallelism). Decode uses
    TP only. SP needs a prompt bucket with ``T % world_size == 0`` and
    ``T > world_size``.
    """

    def __init__(self, config: BagelTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                BagelTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = BagelTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = BagelTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)
        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        # Keep the RoPE tables in float32, as the float32 reference does. A bf16
        # table would add one rounding to each rotated Q and K value in each
        # layer. The CPU computes the tables at the load, and this call gathers
        # the rows.
        position_embeddings = self.rotary_emb(positions, dtype=torch.float32)
        # Keep the residual stream in float32 through all layers.
        hidden_states = hidden_states.float()
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        # The final norm reads float32. The LM head reads bf16.
        hidden_states = self.norm(hidden_states).to(self.config.torch_dtype)

        # SP all-gather.
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Top model: language model + LM head + sampler
# =============================================================================


class BagelTextForCausalLM(nn.Module):
    """BAGEL for text generation: the language model and the LM head."""

    def __init__(self, config: BagelTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = BagelTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # Vocabulary-sharded LM head (column parallel). forward computes it
        # with linear_f32_out on the weight, so the module holds the weight
        # and the gather setting.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "BagelTextForCausalLM":
        """Build the model from a BAGEL config and a NeuronConfig."""
        return cls(BagelTextConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step."""
        positions = positions.to(torch.int32)
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        T = input_ids.shape[0]
        # Sequence parallelism splits the prefill tokens evenly over the ranks.
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill length {T} is not valid for sequence parallelism "
                f"(world_size={self.world_size}). Use a length that is larger "
                f"than {self.world_size} and a multiple of {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        # LM head with float32 PSUM accumulation and a float32 output, so that
        # no logit is rounded to bf16. The weight is [K, V / world_size]
        # ("in_out" layout).
        logits = linear_f32_out(hidden_states_for_logits.t(), self.lm_head.weight)
        # Vocabulary all-gather when the host samples.
        if self.lm_head.gather_output and self.world_size > 1:
            logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, num_mlp_chunks: int
    ) -> dict[str, str | list[str]]:
        """Map each parameter to its checkpoint key or keys.

        Each MLP chunk maps to the whole checkpoint weight. Its loader takes
        the chunk of the rank's shard.

        Example:
            >>> m = BagelTextForCausalLM.build_text_weight_mappings(28, 2)
            >>> m["lm_head.weight"]
            'language_model.lm_head.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{p}.embed_tokens.weight",
            "language_model.norm.weight": f"{p}.norm.weight",
            "lm_head.weight": HF_LM_HEAD_KEY,
        }
        for layer_id in range(num_hidden_layers):
            ours = f"language_model.layers.{layer_id}"
            hf = f"{p}.layers.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_proj_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.self_attn.q_norm.weight"] = (
                f"{hf}.self_attn.q_norm.weight"
            )
            mappings[f"{ours}.self_attn.k_norm.weight"] = (
                f"{hf}.self_attn.k_norm.weight"
            )
            mappings[f"{ours}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{ours}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            for j in range(num_mlp_chunks):
                mappings[f"{ours}.mlp.gate_proj_chunks.{j}"] = (
                    f"{hf}.mlp.gate_proj.weight"
                )
                mappings[f"{ours}.mlp.up_proj_chunks.{j}"] = f"{hf}.mlp.up_proj.weight"
                mappings[f"{ours}.mlp.down_proj_chunks.{j}"] = (
                    f"{hf}.mlp.down_proj.weight"
                )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the language model weights of this rank.

        No parameter maps to the generation weights (``*_moe_gen``), the vision
        tower, the connector, the VAE or the other image generation tensors,
        so the load skips them.

        Example:
            >>> model.load_weights("/path/to/BAGEL-7B-MoT", "cpu")  # doctest: +SKIP
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers),
            len(self.language_model.layers[0].mlp.chunk_bounds),
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        rank_sharded = result.state_dict
        missing = [name for name in mappings if name not in rank_sharded]
        if missing:
            raise KeyError(
                f"The checkpoint has no tensor for {missing[:4]}. Use the "
                "BAGEL-7B-MoT checkpoint."
            )
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.text_config.torch_dtype:
                rank_sharded[name] = tensor.to(self.text_config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
        for layer in self.language_model.layers:
            layer.self_attn.build_decode_out_identity(device)
        self.language_model.rotary_emb.build_tables(device)
