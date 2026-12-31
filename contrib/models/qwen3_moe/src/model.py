# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen3-MoE (Qwen3-30B-A3B) for the native vLLM Neuron route.

The RMSNorm, the RoPE and the attention (sections 1 to 3) are adapted from
the Qwen3 dense model of vLLM Neuron 0.32.0.1.3.0
(``vllm_neuron/model/qwen3/model.py``): the same per-head Q/K RMSNorm before
the RoPE, the same prefill and decode kernels, and the same paged KV cache
writes. This file adds the sparse MoE block, the decoder layer and the model
stack that use them.

>>> PARALLELISM <<<
- Attention: TP head sharding. KV heads are replicated when the TP size is
  larger than the KV head count.
- MoE: expert parallelism inside the TP group (``--enable-expert-parallel``).
  Each rank holds ``num_experts / ep_degree`` complete experts. Without EP,
  each rank holds all experts with a TP shard of the expert intermediate dim.
- EP is the declared topology. Without EP, a small expert shard (< 128)
  makes the prefill experts use the PyTorch path. The model logs a warning in
  that case.
- Prefill: router (``src/router.py``) on the SP shard -> all-gather ->
  NF.moe_cte -> reduce-scatter.
- Decode: NF.moe_block_tkg (RMSNorm + router + experts in one kernel)
  -> all-reduce.

<-- MODEL-SPECIFIC:
- Router: softmax over all experts in FP32 -> top-8 -> renormalize
  (``norm_topk_prob=True``). No router bias.
- Experts: ``down(silu(gate(x)) * up(x))``. No bias, no clamp.
- Each decoder layer has a sparse MoE block (``decoder_sparse_step=1``,
  ``mlp_only_layers=[]``). The factory rejects other layouts.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Qwen3-MoE-specific.
"""

import functools
import logging

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
    RouterActFnType,
)
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Qwen3MoeConfig
from .router import softmax_topk_renorm_router

logger = logging.getLogger(__name__)

# Minimum expert intermediate shard of NF.moe_cte (_can_use_moe_cte_kernel).
_MOE_CTE_MIN_INTERMEDIATE = 128


@functools.lru_cache(maxsize=None)
def _warn_small_expert_shard(intermediate_size_per_rank: int) -> None:
    # Log one time, not one time for each layer.
    logger.warning(
        "The expert intermediate shard (%d) is smaller than the minimum of the "
        "prefill MoE kernel (%d), so prefill experts use the PyTorch path. "
        "Enable --enable-expert-parallel.",
        intermediate_size_per_rank,
        _MOE_CTE_MIN_INTERMEDIATE,
    )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: standard RMSNorm (no hidden dim padding).
#     QK-norm (per-head, dim=head_dim) is handled inside Attention.
# =============================================================================


class Qwen3MoeRMSNorm(nn.Module):
    """RMS Normalization, computed in FP32 and returned in the input dtype."""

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


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half, no scaling), theta 1e6.
#     QK-norm is applied BEFORE RoPE inside Attention.
# =============================================================================


class Qwen3MoeRotaryEmbedding(nn.Module):
    """Standard RoPE (no Llama3-style piecewise scaling)."""

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm per head before RoPE, no bias, no sinks)
# =============================================================================


class Qwen3MoeAttention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather -> QKV -> norm -> RoPE -> attn -> O proj -> reduce-scatter
    - Decode: fused attention kernel -> all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 32 Q heads / 4 KV heads (Qwen3-30B-A3B)
    - Per-head QK-norm (head_dim RMSNorm) applied BEFORE RoPE
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim, not hidden_size)
        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: Separate Q, K, V (no bias). HF stores transposed.
        """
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
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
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
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Step 2: Reshape to per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 3: Update the KV cache. paged_slot_indices sends the padding
        # slots (-1) to the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # FP8 KV cache quantize-on-write. This path runs only under
        # kv_cache_dtype=fp8.
        if self.k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.v_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Step 4: Attention. Segmented prefill attends to the K/V of the earlier
        # chunks in the paged cache. No sinks, no sliding window.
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

            q_flash = q.transpose(1, 2)
            k_flash = k.transpose(1, 2)
            v_flash = v

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # Step 5: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path --------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused attention kernel with TP. <<<
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True.
        No sinks, no sliding window.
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
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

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

        # Positions are required to construct the causal attention mask.
        assert positions is not None
        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # More than one KV head per rank keeps the 4D cache and passes vLLM's
        # shared 2D block table as is. attention_decode builds the kernel's
        # per-head table from it. One KV head per rank squeezes the head axis
        # for the kernel's 3D [num_blocks, block_len, d_head] cache.
        if nkh > 1:
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
        active_blocks_table = block_table.to(torch.int32)

        # <-- MODEL-SPECIFIC: rmsnorm_QK_pre_rope_enabled=True for QK-norm, with
        # the learned gamma weights, so decode matches prefill.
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
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            # scatter_new_kv takes K_new as [d_head, B, kv_heads, S]. The
            # PyTorch fallback of attention_decode returns it with the batch
            # and head axes merged, [d_head, B * kv_heads, S] (batch-major).
            if K_new.dim() == 3:
                K_new = K_new.reshape(self.head_dim, B, nkh, S_decode)
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            # Write the new K/V to the paged cache. paged_slot_indices sends the
            # padding slots (-1) to the null block.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            num_tokens = slot_mapping.shape[0]

            k_new = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(nkh, B * S_decode, self.head_dim)
            )
            k_new_flat = k_new.reshape(-1, self.head_dim)
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)

            head_indices_for_put = torch.arange(
                nkh, dtype=torch.long, device=hidden_states.device
            ).repeat_interleave(num_tokens)
            block_indices_for_put = block_indices.repeat(nkh)
            position_indices_for_put = position_indices.repeat(nkh)

            self.k_cache.index_put_(
                (
                    block_indices_for_put,
                    head_indices_for_put,
                    position_indices_for_put,
                ),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (
                    block_indices_for_put,
                    head_indices_for_put,
                    position_indices_for_put,
                ),
                v_new_flat.to(self.v_cache.dtype),
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Sparse MoE block
# Mixed: PARALLELISM (EP/TP expert placement) + MODEL-SPECIFIC (routing, SiLU)
# =============================================================================


def _shape(s) -> tuple:
    # A safetensors slice has get_shape(). A torch tensor has shape.
    return tuple(s.get_shape()) if hasattr(s, "get_shape") else tuple(s.shape)


def expert_gate_up_loader(tp_degree: int) -> SafetensorsWeightLoader:
    """Return a loader that fuses per-expert gate and up weights.

    The loader receives ``[gate_0..gate_{E-1}, up_0..up_{E-1}]`` for the local
    experts. Each HF slice has the shape ``[I, H]``. The result has the shape
    ``[E, H, 2 * I / tp_degree]``, with the gate columns first.

    Args:
        tp_degree: The number of shards of the expert intermediate dim.

    Example:
        >>> loader = expert_gate_up_loader(tp_degree=1)
        >>> set_weight_loader(param, loader)  # doctest: +SKIP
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
            gate = slices[i][rows, :]
            up = slices[n + i][rows, :]
            fused.append(torch.cat([gate.T, up.T], dim=-1))
        return torch.stack(fused, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_loader(tp_degree: int) -> SafetensorsWeightLoader:
    """Return a loader that stacks per-expert down weights.

    Each HF slice has the shape ``[H, I]``. The result has the shape
    ``[E, I / tp_degree, H]``.

    Args:
        tp_degree: The number of shards of the expert intermediate dim.

    Example:
        >>> loader = expert_down_loader(tp_degree=1)
        >>> set_weight_loader(param, loader)  # doctest: +SKIP
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        shard = rank % tp_degree
        stacked = []
        for s in slices:
            size = _shape(s)[1] // tp_degree
            cols = slice(shard * size, (shard + 1) * size)
            stacked.append(s[:, cols].T)
        return torch.stack(stacked, dim=0)

    return SafetensorsWeightLoader(transform=transform)


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Sparse MoE block with top-k softmax routing and SiLU experts.

    >>> PARALLELISM: EP inside the TP group <<<
    - With EP, ``ep_degree`` must equal the TP world size. Each rank holds
      ``num_experts / ep_degree`` complete experts (linear placement).
    - Without EP, each rank holds all experts with a TP shard of the
      expert intermediate dim.
    - ``moe_group`` is the full TP group for each outer collective.

    <-- MODEL-SPECIFIC: router weight [E, H] replicated on all ranks.
    """

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        from vllm.config import get_current_vllm_config

        self.tp_group = get_tp_group()
        self.moe_group = self.tp_group

        parallel_config = get_current_vllm_config().parallel_config
        self.ep_enabled = bool(parallel_config.enable_expert_parallel)
        if getattr(parallel_config, "data_parallel_size", 1) > 1:
            raise ValueError(
                "Data parallelism is not supported for Qwen3-MoE. "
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
            if self.ep_degree != self.tp_group.world_size:
                raise ValueError(
                    f"ep_degree ({self.ep_degree}) is not equal to the "
                    f"tensor-parallel size ({self.tp_group.world_size}). "
                    "Qwen3-MoE supports EP over the full TP group only. "
                    "Remove ep_degree from neuron_config."
                )
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.tp_group.world_size

        self.total_num_experts = config.num_experts
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.total_num_experts}) is not divisible by "
                f"ep_degree ({self.ep_degree}). Use a different "
                "tensor-parallel size."
            )
        if config.moe_intermediate_size % self.tp_degree != 0:
            raise ValueError(
                f"moe_intermediate_size ({config.moe_intermediate_size}) is not "
                f"divisible by the expert TP degree ({self.tp_degree}). Enable "
                "--enable-expert-parallel, or use a different tensor-parallel size."
            )

        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        if not self.norm_topk_prob:
            raise ValueError(
                "Qwen3-MoE on Neuron supports norm_topk_prob=True only (the "
                "top-k routing weights are renormalized to sum to 1)."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree
        # EP is the declared topology. Without EP, the expert shard can be
        # smaller than the minimum of NF.moe_cte, and prefill experts then use
        # the PyTorch path.
        if self.intermediate_size_per_rank < _MOE_CTE_MIN_INTERMEDIATE:
            _warn_small_expert_shard(self.intermediate_size_per_rank)
        self.rms_norm_eps = config.rms_norm_eps
        self.block_size = 256

        # >>> PARALLELISM: Router replicated on all ranks (NOT EP-sharded) <<<
        # The HF router is a BF16 nn.Linear. Keep the checkpoint dtype. The
        # router computes the softmax, the top-k and the renorm in FP32.
        self.router_weight = nn.Parameter(
            torch.empty(
                self.total_num_experts, self.hidden_size, dtype=config.torch_dtype
            )
        )
        # [E_L, H, 2 * I_r]: gate columns first, then up columns.
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        # [E_L, I_r, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: EP filters the experts, TP shards the intermediate dim. <<<"""
        local_expert_indices = list(
            range(
                self.ep_rank * self.num_local_experts,
                (self.ep_rank + 1) * self.num_local_experts,
            )
        )

        def _maybe_ep_wrap(loader):
            if self.ep_degree > 1:
                return expert_parallel_grouped_loader(
                    local_expert_indices, loader, self.total_num_experts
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
        trace one graph. A Python-int rank makes one NEFF for each rank.
        """
        if self.ep_degree <= 1:
            return torch.zeros((1, 1), dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_decode: bool,
        gamma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the MoE block.

        Prefill gets the normalized SP shard ``[T / TP, H]`` and returns the SP
        shard. Decode gets the residual stream ``[B, H]`` and the RMSNorm
        weight ``gamma``. The decode kernel applies the RMSNorm.
        """
        if is_decode:
            return self.forward_decode(hidden_states, gamma)
        return self.forward_prefill(hidden_states, positions)

    def forward_decode(
        self, hidden_states: torch.Tensor, gamma: torch.Tensor
    ) -> torch.Tensor:
        """Decode: fused RMSNorm + router + experts kernel, then all-reduce."""
        # Without EP, read only the routed experts while the batch touches fewer
        # expert slots than there are local experts (as GPT-OSS does). EP keeps
        # the all-expert kernel, which needs rank_id to mask non-local experts.
        total_tokens = hidden_states.shape[0]
        use_all_experts = (
            self.ep_degree > 1
            or total_tokens * self.num_experts_per_token / self.num_local_experts >= 1.0
        )
        output = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=gamma.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self._gate_up_4d(),
            expert_down_weights=self.down_proj_weight,
            rank_id=(
                self._ep_rank_tensor(hidden_states.device) if use_all_experts else None
            ),
            top_k=self.num_experts_per_token,
            eps=self.rms_norm_eps,
            # <-- MODEL-SPECIFIC: softmax over all experts, then top-k, then renorm
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True,
            norm_topk_prob=self.norm_topk_prob,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )
        output = output.reshape(hidden_states.shape)

        # >>> PARALLELISM: Sum the local-expert partials over all ranks <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.all_reduce(output)
        return output

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: router -> all-gather -> blockwise MoE kernel -> reduce-scatter."""
        # Router on the SP shard: [T / TP, H] -> [T / TP, E] FP32 affinities.
        # <-- MODEL-SPECIFIC: softmax over all experts, then top-k, then renorm.
        expert_affinities = softmax_topk_renorm_router(
            hidden_states, self.router_weight.T, self.num_experts_per_token
        )

        # >>> PARALLELISM: All-gather the full sequence <<<
        if self.tp_group.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # True for a real token, False for a padding token. The runner pads a
        # prefill at the last real position.
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        # >>> PARALLELISM: With EP, keep the affinities of the local experts <<<
        if self.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_group,
            )

            ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
            local_expert_indices = (
                torch.arange(
                    self.num_local_experts,
                    device=hidden_states.device,
                    dtype=torch.int32,
                )
                + ep_rank * self.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            # <-- MODEL-SPECIFIC: SiLU gated experts, no bias, no clamp
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Sum the partials and return to the SP layout <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.reduce_scatter(output, dim=0)
        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: Qwen3 pre-norm layout with a sparse MoE block
# =============================================================================


class Qwen3MoeDecoderLayer(nn.Module):
    """Qwen3 decoder layer with a sparse MoE block in place of the dense MLP.

    Architecture: hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MoE
    -> residual. In decode, the MoE kernel applies the second RMSNorm.
    """

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen3MoeAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen3MoeSparseMoeBlock(config)
        self.layer_idx = layer_idx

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
        if is_decode:
            hidden_states = self.mlp(
                hidden_states,
                positions,
                is_decode=True,
                gamma=self.post_attention_layernorm.weight,
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states, positions, is_decode=False)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# >>> PARALLELISM: SP during prefill: embed -> chunk -> layers -> all-gather <<<
# =============================================================================


class Qwen3MoeModel(nn.Module):
    """Qwen3-MoE transformer backbone."""

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # <-- MODEL-SPECIFIC: 48 MoE decoder layers
        self.layers = nn.ModuleList(
            [
                Qwen3MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Qwen3MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen3MoeRotaryEmbedding(config)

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

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        # Prefill scatters the tokens over the ranks. Decode keeps every token
        # on every rank: the MoE decode block takes the full batch.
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
# Section 7: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


def _expert_keys(prefix: str, name: str, num_experts: int) -> list[str]:
    return [f"{prefix}.mlp.experts.{e}.{name}.weight" for e in range(num_experts)]


def qwen3_moe_checkpoint_mappings(
    num_layers: int, num_experts: int
) -> dict[str, str | list[str]]:
    """Return the map from each model parameter to its HF checkpoint key(s).

    The map depends only on the layer count and the expert count, so a test
    can check it against the checkpoint index without a model instance.

    Args:
        num_layers: Number of decoder layers.
        num_experts: Number of routed experts in each layer.

    Returns:
        Parameter name -> checkpoint key, or list of keys for a fused weight.

    Example:
        >>> m = qwen3_moe_checkpoint_mappings(1, 2)
        >>> m["model.layers.0.mlp.router_weight"]
        'model.layers.0.mlp.gate.weight'
    """
    mappings = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "model.norm.weight": "model.norm.weight",
    }
    for layer_id in range(num_layers):
        prefix = f"model.layers.{layer_id}"
        # <-- MODEL-SPECIFIC: Separate Q, K, V -> fused QKV
        mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
        ]
        mappings[f"{prefix}.self_attn.o_proj_weight"] = (
            f"{prefix}.self_attn.o_proj.weight"
        )
        # <-- MODEL-SPECIFIC: QK-norm weights (per head, not sharded)
        for norm in ("q_norm", "k_norm"):
            mappings[f"{prefix}.self_attn.{norm}.weight"] = (
                f"{prefix}.self_attn.{norm}.weight"
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            mappings[f"{prefix}.{norm}.weight"] = f"{prefix}.{norm}.weight"

        # <-- MODEL-SPECIFIC: router and per-expert weights
        mappings[f"{prefix}.mlp.router_weight"] = f"{prefix}.mlp.gate.weight"
        mappings[f"{prefix}.mlp.gate_up_proj_weight"] = _expert_keys(
            prefix, "gate_proj", num_experts
        ) + _expert_keys(prefix, "up_proj", num_experts)
        mappings[f"{prefix}.mlp.down_proj_weight"] = _expert_keys(
            prefix, "down_proj", num_experts
        )
    return mappings


class Qwen3MoeForCausalLM(nn.Module):
    """Qwen3-MoE model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: untied LM head (tie_word_embeddings=False).
    """

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.config = config
        self.model = Qwen3MoeModel(config)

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
                "Qwen3-MoE does not support input embeddings. Give input_ids only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Qwen3-MoE does not support speculative decoding. "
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
                f"Prompt length ({T}) is not a multiple of world_size "
                f"({self.world_size}) larger than world_size. SP needs this. "
                "Use a prefill bucket that divides by world_size."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # -- No on-device sampling: return logits directly --------------------
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Qwen3MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache -------------------------------------------------------------

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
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
                    "Allocate the KV cache before binding it."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each model parameter to its HF checkpoint key(s)."""
        return qwen3_moe_checkpoint_mappings(
            len(self.model.layers), self.config.num_experts
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from a Qwen3-MoE HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding and EP filtering. <<<
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile.

        Load only the KV cache scales. The softmax scale is a compile-time
        constant that depends on them.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # load_weights() indexes through load_sharded_pipelined. The lite path
        # skips that, so index here, or the scale lookups miss.
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import (
            QUANTIZED_KV_CACHE_DTYPES,
            warn_missing_kv_cache_scales,
        )

        vllm_config = get_current_vllm_config()

        missing_scale_keys = []
        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn

            if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue

            for scale_name in ("k_scale", "v_scale"):
                key = f"model.layers.{layer_id}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    missing_scale_keys.append(key)
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()

        warn_missing_kv_cache_scales(
            missing_scale_keys,
            len(self.model.layers),
            set(checkpoint._tensor_name_to_file),
        )
