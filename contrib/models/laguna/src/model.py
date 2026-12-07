# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Laguna BF16 Implementation
==========================

Laguna (poolside/Laguna-M.1) for the native vLLM Neuron route.

The RMSNorm, the attention kernels and the paged KV cache writes follow the
Qwen3 model of vLLM Neuron 0.32.0.1.3.0 (``vllm_neuron/model/qwen3/model.py``):
the same per-head Q/K RMSNorm before the RoPE, the same prefill and decode
kernels. The expert-parallel MoE block follows the same release's MoE
building blocks (``NF.build_blockwise_mapping``, ``NF.moe_cte``,
``NF.moe_tkg``).

Reference model: poolside/Laguna-M.1 (70 layers, 64Q/8KV GQA, head_dim=128,
3 dense layers, then 67 MoE layers with 256 experts, top-16 and one shared
expert).

Differences from Qwen3:
  - YaRN RoPE. The cos/sin values include the YaRN attention factor.
  - A softplus output gate multiplies the attention output before o_proj,
    so the decode kernel returns the attention output without o_proj.
  - Sigmoid routing. A correction bias changes only the expert selection.
  - A shared expert adds to the routed experts. It has no gate.

Numerics: the model computes in the checkpoint dtype (BF16), as the
transformers model does in BF16: the residual stream, the projections, the
experts and the TP sums are BF16. The RMSNorm, the softplus of the gate and
the router scores are FP32 inside the op and give BF16, as in transformers.

>>> PARALLELISM <<<
- Attention: TP head sharding. KV heads are replicated when the TP size is
  larger than the KV head count (TP 64: 1 Q head and 1 KV head per rank).
- Dense MLP and shared expert: TP shards of the intermediate dim.
- Routed experts: expert parallelism over the TP group
  (``--enable-expert-parallel``). Each rank holds ``num_experts / TP``
  complete experts. Without EP, each rank holds all experts with a TP shard
  of the expert intermediate dim.
- Prefill: SP (the tokens are split over the ranks between the layers).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Laguna-specific.
"""

import functools
import logging
import math

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
)
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import LagunaConfig

logger = logging.getLogger(__name__)

# Tokens in one block of the blockwise MoE kernel.
MOE_BLOCK_SIZE = 256
# Minimum expert intermediate shard of the prefill MoE kernel.
_MOE_CTE_MIN_INTERMEDIATE = 128


@functools.lru_cache(maxsize=None)
def _warn_small_expert_shard(intermediate_size_per_rank: int) -> None:
    # Log one time, not one time for each layer.
    logger.warning(
        "The expert intermediate shard (%d) is smaller than the minimum of the "
        "prefill MoE kernel (%d), so the prefill experts use the PyTorch path. "
        "Enable --enable-expert-parallel.",
        intermediate_size_per_rank,
        _MOE_CTE_MIN_INTERMEDIATE,
    )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: transformers Laguna casts to the input dtype before the
#     weight multiply.
# =============================================================================


class LagunaRMSNorm(nn.Module):
    """RMS normalization in FP32, cast to the input dtype, then scaled.

    This is the order of the transformers ``LagunaRMSNorm``.
    """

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


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: YaRN (or default) RoPE. cos/sin are multiplied by the
#     attention factor, as in transformers.
# =============================================================================


def compute_rope_parameters(config: LagunaConfig) -> tuple[torch.Tensor, float]:
    """Return ``(inv_freq, attention_scaling)`` for the full-attention RoPE.

    This follows the transformers YaRN and default RoPE initialization.

    Example::

        >>> inv_freq, scale = compute_rope_parameters(LagunaConfig())
        >>> inv_freq.shape
        torch.Size([64])
    """
    base = config.rope_theta
    dim = int(config.head_dim * config.partial_rotary_factor)
    # Build the constants on the CPU. The runner builds the model inside a
    # meta device context, and a meta buffer has no data for model.to().
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
    if config.rope_type in (None, "default"):
        return 1.0 / pos_freqs, 1.0
    if config.rope_type != "yarn":
        raise ValueError(
            f"RoPE type {config.rope_type!r} is not supported for Laguna. "
            "Use 'default' or 'yarn'."
        )

    original_max = config.original_max_position_embeddings
    factor = config.factor
    if factor is None:
        factor = config.max_position_embeddings / original_max

    def get_mscale(scale, mscale=1):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = config.attention_factor
    if attention_factor is None:
        if config.mscale and config.mscale_all_dim:
            attention_factor = float(
                get_mscale(factor, config.mscale)
                / get_mscale(factor, config.mscale_all_dim)
            )
        else:
            attention_factor = get_mscale(factor)

    beta_fast = config.beta_fast or 32
    beta_slow = config.beta_slow or 1

    def find_correction_dim(num_rotations):
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low = find_correction_dim(beta_fast)
    high = find_correction_dim(beta_slow)
    if config.truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001

    ramp = torch.clamp(
        (torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low)
        / (high - low),
        0,
        1,
    )
    extrapolation_factor = 1 - ramp
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    inv_freq = (
        inv_freq_interpolation * (1 - extrapolation_factor)
        + inv_freq_extrapolation * extrapolation_factor
    )
    return inv_freq, float(attention_factor)


class LagunaRotaryEmbedding(nn.Module):
    """YaRN RoPE for Laguna. The output cos/sin include the attention factor."""

    def __init__(self, config: LagunaConfig):
        super().__init__()
        if config.partial_rotary_factor != 1.0:
            raise ValueError(
                f"Laguna partial_rotary_factor {config.partial_rotary_factor} "
                "is not supported. Use a checkpoint with a full rotary dimension."
            )
        self.head_dim = config.head_dim
        inv_freq, self.attention_scaling = compute_rope_parameters(config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` of shape ``[T, head_dim]`` in ``dtype``.

        The angles, cos and sin are FP32, as in transformers, then cast.
        """
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm before RoPE, softplus output gate)
# =============================================================================


class LagunaAttention(nn.Module):
    """Gated multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP <<<
    - Q heads and the g_proj gate are sharded across the TP ranks.
    - KV heads are replicated when there are fewer than TP ranks (GQA).
    - Prefill: all-gather -> QKV -> attn -> gate -> o_proj -> reduce-scatter
    - Decode: attention kernel without o_proj -> gate -> o_proj -> all-reduce

    <-- MODEL-SPECIFIC:
    - softplus(g_proj(x)) multiplies the attention output (per element or
      per head), as in transformers.
    """

    def __init__(self, config: LagunaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.gate_per_head = config.gate_per_head
        if config.attention_bias:
            raise ValueError(
                "Laguna with attention_bias=True is not supported. "
                "Use a checkpoint without attention bias."
            )

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not "
                f"divisible by the tensor-parallel size ({self.world_size})."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        # <-- MODEL-SPECIFIC: one gate per head or one gate per element.
        self.gate_size = (
            self.num_attention_heads_per_rank if self.gate_per_head else q_size
        )

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.g_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.gate_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim)
        self.q_norm = LagunaRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = LagunaRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the QKV, gate and O-proj weights. <<<"""
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.g_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.gate_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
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

    def _gate_and_project(
        self, attn_flat: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Return ``o_proj(attn_flat * softplus(g_proj(hidden_states)))`` of this rank.

        <-- MODEL-SPECIFIC: transformers computes g_proj in the model dtype,
        the softplus in FP32, and casts the gate to the model dtype.
        """
        gate = F.softplus(torch.matmul(hidden_states, self.g_proj_weight).float()).to(
            attn_flat.dtype
        )
        if self.gate_per_head:
            tokens = attn_flat.shape[0]
            attn_flat = (
                attn_flat.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
                * gate.unsqueeze(-1)
            ).view(tokens, -1)
        else:
            attn_flat = attn_flat * gate
        return torch.matmul(attn_flat, self.o_proj_weight)

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write ``k`` and ``v [Nkv, T, D]`` to the paged cache at ``slot_mapping``.

        ``paged_slot_indices`` sends the padding slots (-1) to the null block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = k.shape[0]
        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

    # -- Forward dispatch ---------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path -------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Step 2: Per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 3: Update the KV cache.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        layer_metadata = attn_metadata[layer_name]
        block_size = layer_metadata["block_size"]
        block_table = layer_metadata["block_table_tensor"]
        cached_seq_len = layer_metadata.get("cached_seq_len")
        kv_segment_size = layer_metadata.get("kv_segment_size")
        self._write_kv_cache(k, v, layer_metadata["slot_mapping"], block_size)

        # Step 4: Attention. Segmented prefill attends to the K/V of the earlier
        # chunks in the paged cache. The output layout is [Nh, T, Dh].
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
                tp_out=False,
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
                tp_out=False,
            )

        # Step 5: Output gate and output projection. [Nh, T, Dh] -> [T, Nh*Dh]
        attn_flat = attn_output.transpose(0, 1).reshape(tokens, self.q_size)
        attn_output = self._gate_and_project(attn_flat.to(self.dtype), hidden_states)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    # -- Decode path --------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Attention kernel without o_proj, gate, o_proj, all-reduce. <<<

        <-- MODEL-SPECIFIC: the output gate sits between the attention and
        o_proj, so the kernel gets no ``W_out``.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        layer_metadata = attn_metadata[layer_name]
        slot_mapping = layer_metadata["slot_mapping"]
        block_size = layer_metadata["block_size"]
        max_blocks_per_seq = layer_metadata["max_blocks_per_seq"]
        block_table = layer_metadata["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size ({B})."
        )
        assert positions is not None

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank
        X = hidden_states.view(B, S_decode, hidden)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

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

        # One KV head per rank squeezes the head axis for the kernel's 3D
        # [num_blocks, block_len, d_head] cache. More than one keeps the 4D
        # cache; attention_decode builds the per-head table from the 2D one.
        if nkh > 1:
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )

        # Output without W_out: [B, q_heads, d_head, S_decode]
        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            # The input RMSNorm runs in the decoder layer, not in the kernel.
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # Write the new K/V to the paged cache. K_new is [d_head, B * nkh, S]
        # (batch-major) and V_new is [B * nkh, S, d_head].
        k_new = (
            K_new.reshape(self.head_dim, B, nkh, S_decode)
            .permute(2, 1, 3, 0)
            .reshape(nkh, B * S_decode, self.head_dim)
        )
        v_new = (
            V_new.reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(nkh, B * S_decode, self.head_dim)
        )
        self._write_kv_cache(k_new, v_new, slot_mapping, block_size)

        # [B, Nh, Dh, S] -> [B*S, Nh*Dh]. Rows follow the X.view(B, S, H) order.
        attn_flat = (
            output.permute(0, 3, 1, 2).reshape(B * S_decode, self.q_size).to(self.dtype)
        )
        out = self._gate_and_project(attn_flat, hidden_states)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out


# =============================================================================
# Section 4: Dense MLP
# =============================================================================


class LagunaMLP(nn.Module):
    """Dense SiLU-gated MLP with a TP shard of the intermediate dim (layers 0-2).

    >>> PARALLELISM: SP all-gather/reduce-scatter in prefill, all-reduce in decode. <<<
    """

    def __init__(self, config: LagunaConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the tensor-parallel size ({self.world_size})."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        shape_in = (config.hidden_size, self.intermediate_size_per_rank)
        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(*shape_in, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(*shape_in, dtype=dtype))
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Sparse MoE
# Mixed: PARALLELISM (EP expert placement, TP shards, SP collectives) +
#        MODEL-SPECIFIC (sigmoid routing with a selection bias, shared expert)
# =============================================================================


def route_tokens(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the dense routing weights ``[T, E]`` and the expert ids ``[T, top_k]``.

    <-- MODEL-SPECIFIC: the transformers ``LagunaTopKRouter``. The logits
    are ``hidden_states @ router_weight.T`` in the model dtype, then FP32.
    The router selects the top-k experts by ``sigmoid(logits) +
    correction_bias``. The weights are the sigmoid scores of the selected
    experts without the bias, normalized to a sum of 1, then cast to the
    model dtype. The dense tensor is FP32 and holds those model-dtype values,
    with zeros for the experts that a token does not select.

    Example:
        >>> w, idx = route_tokens(torch.randn(2, 8), torch.randn(4, 8), torch.zeros(4), 2)
        >>> w.shape, idx.shape
        (torch.Size([2, 4]), torch.Size([2, 2]))
    """
    logits = F.linear(hidden_states, router_weight).float()
    if softcap > 0.0:
        logits = torch.tanh(logits / softcap) * softcap
    scores = torch.sigmoid(logits)
    selection = scores + correction_bias.to(scores.dtype)
    topk_idx = torch.topk(selection, top_k, dim=-1).indices
    weights = scores.gather(-1, topk_idx)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(hidden_states.dtype).to(torch.float32)
    dense = torch.zeros_like(scores).scatter(1, topk_idx, weights)
    return dense, topk_idx


def _shape(s) -> tuple:
    # A safetensors slice has get_shape(). A torch tensor has shape.
    return tuple(s.get_shape()) if hasattr(s, "get_shape") else tuple(s.shape)


def expert_gate_up_loader(tp_degree: int) -> SafetensorsWeightLoader:
    """Return a loader that fuses the per-expert gate and up weights.

    The loader gets ``[gate_0..gate_{E-1}, up_0..up_{E-1}]`` for the local
    experts. Each HF slice has the shape ``[I, H]``. The result has the shape
    ``[E, H, 2 * I / tp_degree]``, with the gate columns first.

    Example:
        >>> loader = expert_gate_up_loader(tp_degree=1)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) % 2 != 0:
            raise ValueError(
                f"expert_gate_up_loader expects gate and up slices for each "
                f"expert, got {len(slices)} slices."
            )
        n = len(slices) // 2
        shard = rank % tp_degree
        fused = []
        for i in range(n):
            size = _shape(slices[i])[0] // tp_degree
            rows = slice(shard * size, (shard + 1) * size)
            fused.append(
                torch.cat([slices[i][rows, :].T, slices[n + i][rows, :].T], -1)
            )
        return torch.stack(fused, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_loader(tp_degree: int) -> SafetensorsWeightLoader:
    """Return a loader that stacks the per-expert down weights.

    Each HF slice has the shape ``[H, I]``. The result has the shape
    ``[E, I / tp_degree, H]``.

    Example:
        >>> loader = expert_down_loader(tp_degree=1)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        shard = rank % tp_degree
        stacked = []
        for s in slices:
            size = _shape(s)[1] // tp_degree
            stacked.append(s[:, slice(shard * size, (shard + 1) * size)].T)
        return torch.stack(stacked, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _can_use_moe_tkg(hidden_states: torch.Tensor) -> bool:
    """Return True when the decode MoE kernel (``NF.moe_tkg``) can run.

    ``NF.moe_tkg`` has no PyTorch fallback, so CPU mode uses the PyTorch
    experts of ``LagunaSparseMoe._torch_experts``.
    """
    return can_run_kernel(hidden_states) and hidden_states.dtype == torch.bfloat16


class LagunaSparseMoe(nn.Module):
    """Sigmoid-routed MoE with a shared expert.

    >>> PARALLELISM: TP + EP <<<
    - With EP (``--enable-expert-parallel``, EP degree = TP size): rank k
      holds experts [k * E_L, (k + 1) * E_L) with the full intermediate size.
    - Without EP: each rank holds all experts with a TP shard of the
      intermediate dim.
    - The shared expert is sharded on the intermediate dim across the TP
      ranks. Its partial result adds to the routed partial result before the
      one TP sum.
    - Prefill: router on the SP shard -> all-gather -> blockwise MoE kernel
      -> reduce-scatter.
    - Decode: router on the replicated tokens -> MoE decode kernel ->
      all-reduce.

    <-- MODEL-SPECIFIC: sigmoid router with a selection bias, top-k
    renormalized, SiLU experts, shared expert without a gate.
    """

    def __init__(self, config: LagunaConfig):
        super().__init__()
        from vllm.config import get_current_vllm_config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.moe_group = self.tp_group

        parallel_config = get_current_vllm_config().parallel_config
        self.ep_enabled = bool(parallel_config.enable_expert_parallel)
        if getattr(parallel_config, "data_parallel_size", 1) > 1:
            raise ValueError(
                "Data parallelism is not supported for Laguna. "
                "Set --data-parallel-size to 1."
            )
        if self.ep_enabled:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            self.ep_degree = get_neuron_ep_degree()
            self.ep_rank = get_neuron_ep_rank()
            self.ep_tp_group = get_neuron_ep_tp_group()
            self.tp_degree = self.ep_tp_group.world_size
            if self.ep_degree != self.world_size:
                raise ValueError(
                    f"ep_degree ({self.ep_degree}) is not equal to the "
                    f"tensor-parallel size ({self.world_size}). Laguna supports "
                    "EP over the full TP group only. Remove ep_degree from "
                    "neuron_config."
                )
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.world_size

        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        self.router_softcap = config.moe_router_logit_softcapping or 0.0

        if self.num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) is not divisible by the "
                f"expert-parallel degree ({self.ep_degree})."
            )
        if config.moe_intermediate_size % self.tp_degree != 0:
            raise ValueError(
                f"moe_intermediate_size ({config.moe_intermediate_size}) is not "
                f"divisible by the expert TP degree ({self.tp_degree}). Enable "
                "--enable-expert-parallel, or use a different tensor-parallel size."
            )
        if config.shared_expert_intermediate_size % self.world_size != 0:
            raise ValueError(
                "shared_expert_intermediate_size "
                f"({config.shared_expert_intermediate_size}) is not divisible by "
                f"the tensor-parallel size ({self.world_size})."
            )

        self.num_local_experts = self.num_experts // self.ep_degree
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree
        if self.intermediate_size_per_rank < _MOE_CTE_MIN_INTERMEDIATE:
            _warn_small_expert_shard(self.intermediate_size_per_rank)
        self.shared_size_per_rank = (
            config.shared_expert_intermediate_size // self.world_size
        )

        # >>> PARALLELISM: Router replicated on all ranks (not EP-sharded) <<<
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=self.dtype)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=self.dtype)
        )
        # [E_L, H, 2 * I_r]: gate columns first, then up columns.
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        # [E_L, I_r, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )
        shape_in = (self.hidden_size, self.shared_size_per_rank)
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=self.dtype)
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(*shape_in, dtype=self.dtype)
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(self.shared_size_per_rank, self.hidden_size, dtype=self.dtype)
        )

        self._setup_weight_loaders()

    def local_expert_ids(self) -> list[int]:
        """Return the global ids of the experts on this rank."""
        start = self.ep_rank * self.num_local_experts
        return list(range(start, start + self.num_local_experts))

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: EP filters the experts, TP shards the intermediate dim. <<<"""

        def _maybe_ep_wrap(loader):
            if self.ep_degree > 1:
                return expert_parallel_grouped_loader(
                    self.local_expert_ids(), loader, self.num_experts
                )
            return loader

        set_weight_loader(
            self.gate_up_proj_weight,
            _maybe_ep_wrap(expert_gate_up_loader(self.tp_degree)),
        )
        set_weight_loader(
            self.down_proj_weight,
            _maybe_ep_wrap(expert_down_loader(self.tp_degree)),
        )
        shared_in = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.shared_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        shared_out = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.shared_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.shared_gate_proj_weight, shared_in)
        set_weight_loader(self.shared_up_proj_weight, shared_in)
        set_weight_loader(self.shared_down_proj_weight, shared_out)

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_local_experts,
            self.hidden_size,
            2,
            self.intermediate_size_per_rank,
        )

    def _ep_rank_tensor(self, device: torch.device) -> torch.Tensor:
        """Return the EP rank as a ``[1, 1]`` int32 runtime tensor.

        The rank comes from the stamped ``rank_in_group_tensor``, so all ranks
        trace one graph.
        """
        if self.ep_degree <= 1:
            return torch.zeros((1, 1), dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def _local_affinities(self, affinities: torch.Tensor) -> torch.Tensor:
        """Select the ``[T, E_L]`` affinities of the experts on this rank."""
        if self.ep_degree <= 1:
            return affinities
        local = (
            torch.arange(
                self.num_local_experts, device=affinities.device, dtype=torch.int32
            )
            + self._ep_rank_tensor(affinities.device).reshape(())
            * self.num_local_experts
        )
        return NF.get_local_expert_affinities(affinities, local)

    def _route(self, hidden_states: torch.Tensor):
        return route_tokens(
            hidden_states,
            self.router_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.router_softcap,
        )

    def _shared_expert(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return this rank's partial result of the shared expert (model dtype)."""
        gate = torch.matmul(hidden_states, self.shared_gate_proj_weight)
        up = torch.matmul(hidden_states, self.shared_up_proj_weight)
        return torch.matmul(F.silu(gate) * up, self.shared_down_proj_weight)

    def _torch_experts(
        self, hidden_states: torch.Tensor, local_affinities: torch.Tensor
    ) -> torch.Tensor:
        """PyTorch experts for CPU mode. On Neuron, decode uses NF.moe_tkg."""
        gate_up = self._gate_up_4d()
        gate = torch.einsum("th,ehi->eti", hidden_states, gate_up[:, :, 0, :])
        up = torch.einsum("th,ehi->eti", hidden_states, gate_up[:, :, 1, :])
        expert_out = torch.einsum(
            "eti,eih->eth", F.silu(gate) * up, self.down_proj_weight
        )
        weights = local_affinities.to(torch.float32).T.unsqueeze(-1)  # [E_L, T, 1]
        output = (expert_out.to(torch.float32) * weights).sum(dim=0)
        return output.to(hidden_states.dtype)

    def _combine(
        self, routed: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Scale the routed partial result and add the shared partial result."""
        routed = routed.to(hidden_states.dtype)
        if self.routed_scaling_factor != 1.0:
            routed = routed * self.routed_scaling_factor
        return routed + self._shared_expert(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill:
            return self.forward_prefill(hidden_states, positions)
        return self.forward_decode(hidden_states)

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: router -> local experts on all tokens -> all-reduce."""
        affinities, topk_idx = self._route(hidden_states)

        if _can_use_moe_tkg(hidden_states):
            # All-expert mode: each rank runs its E_L local experts on all
            # tokens. The kernel slices the [T, E] affinities with rank_id.
            routed = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self._gate_up_4d(),
                expert_down_weights=self.down_proj_weight,
                expert_affinities=affinities.to(hidden_states.dtype),
                expert_index=topk_idx.to(torch.int32),
                is_all_expert=True,
                rank_id=self._ep_rank_tensor(hidden_states.device),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            routed = self._torch_experts(
                hidden_states, self._local_affinities(affinities)
            )
        output = self._combine(routed, hidden_states)

        # >>> PARALLELISM: Sum the partial results of all ranks <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.all_reduce(output)
        return output

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: router on the SP shard -> all-gather -> blockwise MoE kernel."""
        affinities, _ = self._route(hidden_states)

        # >>> PARALLELISM: All-gather the full sequence <<<
        if self.world_size > 1:
            affinities = self.tp_group.all_gather(affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # True for a real token, False for a padding token. The runner pads a
        # prefill at the last real position.
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        # >>> PARALLELISM: With EP, keep the affinities of the local experts <<<
        local_affinities = self._local_affinities(affinities)

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=local_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.top_k,
            block_size=MOE_BLOCK_SIZE,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )
        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=MOE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        # Set the pad rows to zero. A pad token keeps its experts in the
        # blockwise mapping with the affinity 0, and 0 x inf is NaN. A select
        # does not multiply, so a pad row cannot carry NaN into the next layer.
        if padding_mask is not None:
            routed = torch.where(
                padding_mask.unsqueeze(1), routed, torch.zeros_like(routed)
            )
        output = self._combine(routed, hidden_states)

        # >>> PARALLELISM: Sum the partial results and return to the SP layout <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.reduce_scatter(output, dim=0)
        return output


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class LagunaDecoderLayer(nn.Module):
    """hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP/MoE -> residual"""

    def __init__(self, config: LagunaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = LagunaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = LagunaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = LagunaAttention(config, layer_idx=layer_idx)
        self.is_sparse = config.mlp_layer_types[layer_idx] == "sparse"
        self.mlp = LagunaSparseMoe(config) if self.is_sparse else LagunaMLP(config)

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, positions, is_prefill=not is_decode)
        return residual + hidden_states


# =============================================================================
# Section 7: Model Backbone
# >>> PARALLELISM: SP during prefill: embed -> scatter -> layers -> all-gather <<<
# =============================================================================


class LagunaModel(nn.Module):
    """Laguna transformer backbone."""

    def __init__(self, config: LagunaConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                LagunaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LagunaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LagunaRotaryEmbedding(config)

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
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the SP tokens itself <<<
        # Prefill scatters the tokens over the ranks. Decode keeps every token
        # on every rank.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP: all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# =============================================================================


def laguna_checkpoint_mappings(
    mlp_layer_types: list[str], num_experts: int
) -> dict[str, str | list[str]]:
    """Return the map from each model parameter to its HF checkpoint key(s).

    The map depends only on the layer types and the expert count, so a test
    can check it against the checkpoint index without a model instance. The
    EP loaders select the local experts from the full expert lists.

    Example:
        >>> m = laguna_checkpoint_mappings(["dense", "sparse"], 2)
        >>> m["model.layers.1.mlp.router_weight"]
        'model.layers.1.mlp.gate.weight'
    """
    mappings = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "model.norm.weight": "model.norm.weight",
    }
    for layer_id, mlp_type in enumerate(mlp_layer_types):
        prefix = f"model.layers.{layer_id}"
        attn = f"{prefix}.self_attn"
        mappings[f"{attn}.qkv_proj_weight"] = [
            f"{attn}.q_proj.weight",
            f"{attn}.k_proj.weight",
            f"{attn}.v_proj.weight",
        ]
        for name in ("g_proj", "o_proj"):
            mappings[f"{attn}.{name}_weight"] = f"{attn}.{name}.weight"
        for norm in ("q_norm", "k_norm"):
            mappings[f"{attn}.{norm}.weight"] = f"{attn}.{norm}.weight"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            mappings[f"{prefix}.{norm}.weight"] = f"{prefix}.{norm}.weight"

        mlp = f"{prefix}.mlp"
        if mlp_type != "sparse":
            for name in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{mlp}.{name}_weight"] = f"{mlp}.{name}.weight"
            continue
        experts = range(num_experts)
        mappings[f"{mlp}.router_weight"] = f"{mlp}.gate.weight"
        mappings[f"{mlp}.e_score_correction_bias"] = (
            f"{mlp}.experts.e_score_correction_bias"
        )
        mappings[f"{mlp}.gate_up_proj_weight"] = [
            f"{mlp}.experts.{e}.gate_proj.weight" for e in experts
        ] + [f"{mlp}.experts.{e}.up_proj.weight" for e in experts]
        mappings[f"{mlp}.down_proj_weight"] = [
            f"{mlp}.experts.{e}.down_proj.weight" for e in experts
        ]
        for name in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{mlp}.shared_{name}_weight"] = (
                f"{mlp}.shared_expert.{name}.weight"
            )
    return mappings


class LagunaForCausalLM(nn.Module):
    """Laguna model with a column-parallel LM head (no tied embeddings)."""

    def __init__(self, config: LagunaConfig):
        super().__init__()
        self.config = config
        self.model = LagunaModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the "
                f"tensor-parallel size ({self.world_size})."
            )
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
                is_storage_transposed=False,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Laguna does not support input embeddings. Give input_ids only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Laguna does not support speculative decoding. "
                "Remove the speculative config."
            )

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length ({T}) is not a multiple of the tensor-parallel "
                f"size ({self.world_size}) larger than it. SP needs this. Use a "
                "prefill bucket that divides by the tensor-parallel size."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = LagunaConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache -------------------------------------------------------------

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the bind."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each model parameter to its HF checkpoint key(s)."""
        return laguna_checkpoint_mappings(
            self.config.mlp_layer_types, self.config.num_experts
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the rank-local weights from the HF checkpoint.

        >>> PARALLELISM: The weight loaders apply the TP shards and the EP filter. <<<
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
