# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen2-MoE BF16 Implementation
=============================

Annotated implementation of Qwen2-MoE for the Neuron backend.
The attention, backbone and LM head follow the Qwen3 model of vLLM Neuron
(``vllm_neuron/model/qwen3``), and the routed experts follow the GPT-OSS BF16
model (``vllm_neuron/model/gpt_oss``).

Supported parallelism: TP, SP (prefill).
Reference model: Qwen/Qwen1.5-MoE-A2.7B (16Q/16KV heads, head_dim=128,
60 routed experts with top-4, one gated shared expert).

Key differences from Qwen3:
  - Q, K and V projections have a bias. There is no QK-norm.
  - Each decoder layer has a sparse MoE block:
      out = sum_k(p_k * expert_k(x)) + sigmoid(shared_expert_gate(x)) * shared_expert(x)
    The router does a softmax over all experts, then a top-k. It does not
    normalize the top-k values.

Kernel paths (TP=8 on Trn2):
  Prefill: NF.qkv_proj (bias + RoPE) -> NF.flash_attention or
           NF.segmented_attention -> NF.o_proj -> act_topk_router in
           router.py (softmax top-4 router and sigmoid shared gate, on the SP
           shard) -> NF.build_blockwise_mapping -> NF.moe_cte (routed
           experts) + NF.mlp (shared expert).
  Decode:  NF.attention_decode (bias, RoPE, attention, O-proj) ->
           NF.moe_block_tkg (norm, router, routed experts) + act_topk_router
           (sigmoid shared gate) + NF.mlp (shared expert).
  The RMSNorm before the shared expert in decode stays in torch.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code shared with other models.
  # <-- MODEL-SPECIFIC: ...    Specific to Qwen2-MoE.
"""

import logging

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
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
    build_per_head_block_table,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Qwen2MoeConfig
from .router import act_topk_router
from .weight_loaders import (
    fused_qkv_bias_loader,
    stacked_expert_down_loader,
    stacked_expert_gate_up_loader,
)

logger = logging.getLogger(__name__)

# The decode MoE kernel loads all experts when the expected number of selected
# experts (T * top_k / E) is at least this value. It is the GPT-OSS value.
DEFAULT_SELECTIVE_LOADING_THRESHOLD = 1.0

# Tokens in one block of the blockwise prefill MoE kernel.
MOE_PREFILL_BLOCK_SIZE = 256


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: standard RMSNorm (no hidden dim padding).
# =============================================================================


class Qwen2MoeRMSNorm(nn.Module):
    """RMS Normalization — standard, no padding."""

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
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half), rope_theta = 1_000_000.
# =============================================================================


class Qwen2MoeRotaryEmbedding(nn.Module):
    """Standard RoPE for Qwen2-MoE (no rope scaling)."""

    def __init__(self, config: Qwen2MoeConfig):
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
#        MODEL-SPECIFIC (QKV bias, no QK-norm, no sinks)
# =============================================================================


class Qwen2MoeAttention(nn.Module):
    """Multi-head attention with TP head sharding and a fused QKV bias.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: all-gather → QKV (+bias, RoPE) → attn → O proj → reduce-scatter
    - Decode: fused megakernel → all-reduce

    <-- MODEL-SPECIFIC:
    - 16 Q heads / 16 KV heads for Qwen1.5-MoE-A2.7B
    - Bias on Q, K and V. The bias is added before RoPE (as in HF).
    - No QK-norm, no sinks, no sliding window
    """

    def __init__(self, config: Qwen2MoeConfig, layer_idx: int):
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
        # <-- MODEL-SPECIFIC: Fused Q/K/V bias, same column order as the weight
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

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
        <-- MODEL-SPECIFIC: Separate Q, K, V with bias. HF stores transposed.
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
            self.qkv_proj_bias,
            fused_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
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

    # ── Forward dispatch ──────────────────────────────────────────────────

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
        else:
            # >>> PARALLELISM: All-gather from SP <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata
            )

    # ── Prefill path ──────────────────────────────────────────────────────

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

        # Step 1: Fused QKV projection + bias + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.view(1, -1),
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        # FP8 KV cache quantize-on-write.
        # This path triggers only under kv_cache_dtype=fp8.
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

        # Step 3: Attention — no sinks, no sliding window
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

        # Step 4: Output projection (no bias)
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: bias_qkv is the fused Q/K/V bias. No QK-norm.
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
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Make sure that each sequence has the same query length."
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

        # Positions are necessary to build the causal attention mask.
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
        )

        # The 4D cache and a 3D per-head table give nkh > 1 the fused kernel.
        # nkh == 1 squeezes the head axis and uses a 2D table.
        if nkh > 1:
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )
            k_cache = self.k_cache
            v_cache = self.v_cache
        else:
            active_blocks_table = block_table.to(torch.int32)
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: Q/K/V bias, added before RoPE
            bias_qkv=self.qkv_proj_bias.view(1, -1),
            rmsnorm_QK_pre_rope_enabled=False,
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
            # Manual KV cache update for the squeezed one-head layout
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
                (block_indices_for_put, head_indices_for_put, position_indices_for_put),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (block_indices_for_put, head_indices_for_put, position_indices_for_put),
                v_new_flat.to(self.v_cache.dtype),
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Sparse MoE block
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (softmax top-4 router, gated shared expert)
# =============================================================================


class Qwen2MoeSparseMoeBlock(nn.Module):
    """Routed experts plus one gated shared expert.

    >>> PARALLELISM: TP <<<
    - Each rank holds all experts with the intermediate dimension sharded.
    - The router weight and the shared expert gate are replicated.
    - Prefill: router on the SP shard → all-gather → blockwise MoE kernel +
      shared MLP → one reduce-scatter.
    - Decode: fused MoE kernel + shared MLP → one all-reduce.

    <-- MODEL-SPECIFIC:
    - softmax over all experts, then top-k. No renormalization.
    - expert MLP is down(silu(gate(x)) * up(x)), no bias.
    - shared expert output is scaled by sigmoid(shared_expert_gate(x)).
    """

    def __init__(self, config: Qwen2MoeConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.rms_norm_eps = config.rms_norm_eps
        self.intermediate_size_per_rank = (
            config.moe_intermediate_size // self.world_size
        )
        self.shared_intermediate_size_per_rank = (
            config.shared_expert_intermediate_size // self.world_size
        )
        self.block_size = MOE_PREFILL_BLOCK_SIZE

        E, H = self.num_experts, self.hidden_size
        I_tp = self.intermediate_size_per_rank
        Is_tp = self.shared_intermediate_size_per_rank

        # <-- MODEL-SPECIFIC: Router [E, H] (HF layout), replicated
        self.router_weight = nn.Parameter(torch.empty(E, H, dtype=self.dtype))
        # Routed experts: fused gate/up [E, H, 2 * I_TP], down [E, I_TP, H]
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(E, H, 2 * I_tp, dtype=self.dtype)
        )
        self.down_proj_weight = nn.Parameter(torch.empty(E, I_tp, H, dtype=self.dtype))
        # Shared expert: [H, Is_TP], [H, Is_TP], [Is_TP, H]
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(H, Is_tp, dtype=self.dtype)
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(H, Is_tp, dtype=self.dtype)
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(Is_tp, H, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Shared expert gate [1, H] (HF layout), replicated
        self.shared_expert_gate_weight = nn.Parameter(
            torch.empty(1, H, dtype=self.dtype)
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the expert and shared weights. <<<"""
        set_weight_loader(
            self.gate_up_proj_weight,
            stacked_expert_gate_up_loader(
                self.num_experts, self.intermediate_size_per_rank
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            stacked_expert_down_loader(
                self.num_experts, self.intermediate_size_per_rank
            ),
        )
        shared_gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.shared_intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.shared_gate_proj_weight, shared_gate_up_loader)
        set_weight_loader(self.shared_up_proj_weight, shared_gate_up_loader)
        set_weight_loader(
            self.shared_down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.shared_intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Common parts ──────────────────────────────────────────────────────

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_experts, self.hidden_size, 2, self.intermediate_size_per_rank
        )

    def _shared_gate(self, normed: torch.Tensor) -> torch.Tensor:
        """Return sigmoid(shared_expert_gate(x)) [T, 1] in the model dtype.

        <-- MODEL-SPECIFIC: The gate is a projection from H to 1, then a
        sigmoid. The activation-first router with one expert and top-1
        computes the same value: the projection and the sigmoid on the only
        column. The router kernel needs 8 experts, so the kernel path pads the
        weight with zero columns and removes them from the result.
        """
        return act_topk_router(
            hidden_states=normed,
            router_weights=self.shared_expert_gate_weight.T,  # [H, 1]
            top_k=1,
            activation="sigmoid",
            computation_dtype=self.dtype,
            normalize_topk=False,
        )

    def _shared_expert(self, normed: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Return the gated shared expert output (a TP partial sum).

        ``gate`` is the output of :meth:`_shared_gate` for the same tokens.
        """
        shared = NF.mlp(
            normed,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
        )
        # The gate is replicated, so it scales the partial sum of each rank.
        return (gate.to(self.dtype) * shared).to(self.dtype)

    def _route(self, normed: torch.Tensor) -> torch.Tensor:
        """Return dense routing affinities [T, E] with zeros for the other experts.

        <-- MODEL-SPECIFIC: HF Qwen2MoeSparseMoeBlock. The router matmul has
        bf16 inputs. The softmax is fp32 over all experts, and then a top-k
        selects the experts. The values go to the model dtype once before they
        scale the expert outputs. act_topk_router in router.py gives this
        contract, with normalize_topk from the config (False for this
        checkpoint).
        """
        affinities = act_topk_router(
            hidden_states=normed,
            router_weights=self.router_weight.T,  # [H, E]
            top_k=self.top_k,
            activation="softmax",
            computation_dtype=self.dtype,
            normalize_topk=self.norm_topk_prob,
        )
        return affinities.to(torch.float32)

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self, normed: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: blockwise MoE kernel plus the shared expert.

        ``normed`` is the SP shard [T / TP, H] after post_attention_layernorm.
        """
        # The router and the shared gate run on the SP shard. One all-gather
        # then moves both: column E of the packed tensor is the shared gate.
        packed = torch.cat(
            [self._route(normed), self._shared_gate(normed).to(torch.float32)],
            dim=1,
        )

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            packed = self.tp_group.all_gather(packed, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)
        expert_affinities = packed[:, : self.num_experts]
        shared_gate = packed[:, self.num_experts :]

        # True marks a real token. Positions are not sharded.
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.top_k,
            block_size=self.block_size,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )

        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=normed,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            gate_and_up_proj_bias=None,
            down_proj_bias=None,
            # <-- MODEL-SPECIFIC: SiLU-gated expert MLP
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        output = routed.to(self.dtype) + self._shared_expert(normed, shared_gate)

        # >>> PARALLELISM: One reduce-scatter for the routed and shared partials <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self, hidden_states: torch.Tensor, norm: Qwen2MoeRMSNorm
    ) -> torch.Tensor:
        """Decode: fused MoE kernel plus the shared expert.

        ``hidden_states`` is the full [T, H] residual stream before the norm.
        The kernel applies post_attention_layernorm itself.
        """
        T, H = hidden_states.shape
        perc_experts_loaded = T * self.top_k / self.num_experts
        use_all_experts = perc_experts_loaded >= DEFAULT_SELECTIVE_LOADING_THRESHOLD
        rank_id = None
        if use_all_experts:
            # >>> PARALLELISM: No EP. All experts are local on each rank. <<<
            rank_id = torch.zeros(
                (1, 1), dtype=torch.int32, device=hidden_states.device
            )

        routed = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=norm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self._gate_up_4d(),
            expert_down_weights=self.down_proj_weight,
            rank_id=rank_id,
            top_k=self.top_k,
            eps=self.rms_norm_eps,
            # <-- MODEL-SPECIFIC: softmax before top-k, no renormalization
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True,
            norm_topk_prob=self.norm_topk_prob,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )
        routed = routed.reshape(T, H).to(self.dtype)

        normed = norm(hidden_states)
        output = routed + self._shared_expert(normed, self._shared_gate(normed))

        # >>> PARALLELISM: One all-reduce for the routed and shared partials <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual connections as in Qwen3
# =============================================================================


class Qwen2MoeDecoderLayer(nn.Module):
    """Single Qwen2-MoE transformer decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MoE → residual
    """

    def __init__(self, config: Qwen2MoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen2MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen2MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Qwen2MoeAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen2MoeSparseMoeBlock(config)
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
            hidden_states = self.mlp.forward_decode(
                hidden_states, self.post_attention_layernorm
            )
        else:
            hidden_states = self.mlp.forward_prefill(
                self.post_attention_layernorm(hidden_states), positions
            )
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class Qwen2MoeModel(nn.Module):
    """Qwen2-MoE transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
    """

    def __init__(self, config: Qwen2MoeConfig):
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

        # <-- MODEL-SPECIFIC: 24 decoder layers, each with a MoE block
        self.layers = nn.ModuleList(
            [
                Qwen2MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Qwen2MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen2MoeRotaryEmbedding(config)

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

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class Qwen2MoeForCausalLM(nn.Module):
    """Qwen2-MoE model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: Qwen2MoeConfig):
        super().__init__()
        self.config = config
        self.model = Qwen2MoeModel(config)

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
                "Qwen2-MoE does not support input embeddings. Give input_ids only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Qwen2-MoE does not support speculative decoding. "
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

        # ── No on-device sampling: return logits directly ─────────────────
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
        config = Qwen2MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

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

    # ── Weight Loading ────────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each model parameter to its HF checkpoint keys.

        <-- MODEL-SPECIFIC: Qwen2-MoE HF key → model parameter mappings.
        """
        num_experts = self.config.num_experts
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
        }

        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            attn = f"{prefix}.self_attn"
            mlp = f"{prefix}.mlp"

            # Separate Q, K, V (weight and bias) → fused QKV
            mappings[f"{attn}.qkv_proj_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{attn}.qkv_proj_bias"] = [
                f"{attn}.q_proj.bias",
                f"{attn}.k_proj.bias",
                f"{attn}.v_proj.bias",
            ]
            mappings[f"{attn}.o_proj_weight"] = f"{attn}.o_proj.weight"

            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            # Router and shared expert gate (replicated)
            mappings[f"{mlp}.router_weight"] = f"{mlp}.gate.weight"
            mappings[f"{mlp}.shared_expert_gate_weight"] = (
                f"{mlp}.shared_expert_gate.weight"
            )

            # Shared expert (TP-sharded on the intermediate dimension)
            mappings[f"{mlp}.shared_gate_proj_weight"] = (
                f"{mlp}.shared_expert.gate_proj.weight"
            )
            mappings[f"{mlp}.shared_up_proj_weight"] = (
                f"{mlp}.shared_expert.up_proj.weight"
            )
            mappings[f"{mlp}.shared_down_proj_weight"] = (
                f"{mlp}.shared_expert.down_proj.weight"
            )

            # Routed experts: gate then up for each expert, stacked
            mappings[f"{mlp}.gate_up_proj_weight"] = [
                f"{mlp}.experts.{e}.gate_proj.weight" for e in range(num_experts)
            ] + [f"{mlp}.experts.{e}.up_proj.weight" for e in range(num_experts)]
            mappings[f"{mlp}.down_proj_weight"] = [
                f"{mlp}.experts.{e}.down_proj.weight" for e in range(num_experts)
            ]

        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from a Qwen2-MoE HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        """
        mappings = self.get_weight_mappings()

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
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
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        vllm_config = get_current_vllm_config()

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
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()
