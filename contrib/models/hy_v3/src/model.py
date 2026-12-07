# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
HY-V3 BF16 implementation for the Neuron backend.

The structure follows the plugin's Qwen3 model (attention and backbone) and
the GPT-OSS BF16 model (expert parallelism).

Architecture:
  - GQA attention with per-head QK-norm before RoPE (as in Qwen3).
  - Layer 0 has a dense SiLU MLP.
  - Layers 1-79 have a MoE block: a sigmoid router with an expert bias that
    affects only the expert selection, 192 routed experts (top-8), and one
    shared expert.
  - The checkpoint also holds one multi-token prediction layer (layer 80).
    This implementation does not build it, and the weight mappings do not
    read it.

Parallelism in the code: TP with sequence parallelism in prefill, and EP over
the TP group. The EP path can also span data-parallel replicas.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    HY-V3-specific code.
"""

import nki.language as nl
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
)
from vllm_neuron.functional.moe import moe_tkg as _moe_tkg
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
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    expert_parallel_grouped_loader,
    fused_qkv_weight_loader,
    get_shard,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import HYV3Config
from .mlp_fallback import silu_mlp_torch

# Tokens per block for the blockwise MoE prefill kernel (same as GPT-OSS).
MOE_PREFILL_BLOCK_SIZE = 256


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HY-V3 casts the normalized value to the input dtype
#     BEFORE it multiplies by the weight. Qwen3 multiplies first.
# =============================================================================


class HYV3RMSNorm(nn.Module):
    """RMS normalization with the HY-V3 cast order."""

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
# <-- MODEL-SPECIFIC: Default RoPE (rotate_half). rope_theta = 11158840.
# =============================================================================


class HYV3RotaryEmbedding(nn.Module):
    """Default RoPE for HY-V3 (no rope scaling)."""

    def __init__(self, config: HYV3Config):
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
# Same structure as the plugin's Qwen3 attention.
# =============================================================================


class HYV3Attention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV → norm → RoPE → attn → O proj → reduce-scatter
    - Decode: fused megakernel

    <-- MODEL-SPECIFIC:
    - GQA: 64 Q heads / 8 KV heads, head_dim 128
    - Per-head QK-norm (head_dim RMSNorm) applied BEFORE RoPE
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: HYV3Config, layer_idx: int):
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
        self.q_norm = HYV3RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = HYV3RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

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

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        # Use the same predicate arguments as NF.qkv_proj for this call.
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

        # Step 4: Output projection
        # Both attention paths use tp_out=True and give [Nh, D, S]. After
        # unsqueeze, the tensor has the 4D BNdS layout [1, Nh, D, S]. NF.o_proj
        # gives a 4D input to its predicate unchanged, so the log uses the same
        # tensor.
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
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True.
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
        )

        if nkh > 1:
            # GQA with more than one KV head on each rank needs a per-head 3D
            # block table. A 2D table routes GQA to the torch fallback.
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )

            output, K_new, V_new = NF.attention_decode(
                X=X,
                X_hidden_dim_actual=self.hidden_size,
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
                K_cache=self.k_cache,
                V_cache=self.v_cache,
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

            if self.world_size > 1:
                self.tp_group.all_reduce(output)

            return output

        # nkh == 1 (TP >= num_kv_heads): squeeze the head axis for the kernel's
        # 3D [num_blocks, block_len, d_head] cache + 2D [B, num_blocks] table.
        k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
        v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache

        active_blocks_table = block_table.to(torch.int32)

        # <-- MODEL-SPECIFIC: rmsnorm_QK_pre_rope_enabled=True for QK-norm;
        # must pass learned gamma weights so decode matches prefill.
        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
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

        # Manual KV cache update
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
# Section 4: Dense MLP (layer 0 and the shared expert)
# >>> PARALLELISM: TP intermediate sharding, SP collectives <<<
# <-- MODEL-SPECIFIC: SiLU gate/up/down, no bias
# =============================================================================


class HYV3MLP(nn.Module):
    """Dense SiLU MLP with TP intermediate sharding.

    Layer 0 uses this module with ``intermediate_size`` (13312). Each MoE
    layer uses it for the shared expert with ``moe_intermediate_size`` (1536).

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce
    """

    def __init__(
        self,
        config: HYV3Config,
        intermediate_size: int,
        layer_idx: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The MLP intermediate size {intermediate_size} is not divisible "
                f"by the tensor-parallel size {self.world_size}. Use a "
                "tensor-parallel size that divides the intermediate size."
            )
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = intermediate_size // self.world_size

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
        if can_run_kernel(hidden_states):
            # On Neuron: the plugin MLP, which selects the NKI kernel.
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )
        else:
            # CPU mode has no NKI kernel. The torch path gives float32
            # partial sums under TP, so each rank does not round its partial
            # sum before the reduction. The output is cast back below.
            output = silu_mlp_torch(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                output_dtype=torch.float32 if self.world_size > 1 else None,
            )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output.to(hidden_states.dtype)


# =============================================================================
# Section 5: Routed experts
# >>> PARALLELISM: EP (can span DP replicas) × TP on the intermediate dim <<<
# <-- MODEL-SPECIFIC: SiLU experts with no bias
# =============================================================================


def _expert_gate_up_loader(shard_size: int, num_shards: int) -> SafetensorsWeightLoader:
    """Return a loader that builds the ``[E_L, H, 2, I_per_rank]`` gate/up weight.

    The loader receives ``[gate_0..gate_{L-1}, up_0..up_{L-1}]`` for the local
    experts. Each checkpoint tensor has the HF shape ``[I, H]``. The loader reads
    the TP shard on the intermediate dim and transposes it to ``[H, I_per_rank]``.

    Example:
        >>> loader = _expert_gate_up_loader(shard_size=768, num_shards=2)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        n = len(slices) // 2
        experts = []
        for gate_slice, up_slice in zip(slices[:n], slices[n:]):
            gate = get_shard(gate_slice, 0, shard_size, num_shards, rank).T
            up = get_shard(up_slice, 0, shard_size, num_shards, rank).T
            experts.append(torch.stack([gate, up], dim=1))  # [H, 2, I_r]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_loader(shard_size: int, num_shards: int) -> SafetensorsWeightLoader:
    """Return a loader that builds the ``[E_L, I_per_rank, H]`` down weight.

    Each checkpoint tensor has the HF shape ``[H, I]``. The loader reads the TP
    shard on the intermediate dim and transposes it to ``[I_per_rank, H]``.

    Example:
        >>> loader = _expert_down_loader(shard_size=768, num_shards=2)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        experts = [get_shard(s, 1, shard_size, num_shards, rank).T for s in slices]
        return torch.stack(experts, dim=0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _can_use_moe_tkg(hidden_input: torch.Tensor, down_weight: torch.Tensor) -> bool:
    """Return True when the moe_tkg NKI kernel can run.

    NF.moe_tkg has no torch fallback: it raises when its own check fails.
    This guard selects the torch path before the call.

    Example:
        >>> _can_use_moe_tkg(torch.zeros(4, 128), torch.zeros(1, 8, 128))
        False
    """
    if not can_run_kernel(hidden_input):
        return False
    return _moe_tkg._can_use_kernel(
        hidden_input=hidden_input, expert_down_weights=down_weight
    )


def _torch_local_experts(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    local_affinities: torch.Tensor,
) -> torch.Tensor:
    """Compute the weighted sum of the local experts in torch.

    This is the CPU path for decode. A token that does not select an expert
    has an affinity of zero for that expert.

    Args:
        hidden_states: [T, H]
        gate_up_weight: [E_L, H, 2, I_r]
        down_weight: [E_L, I_r, H]
        local_affinities: [T, E_L] in float32

    Example:
        >>> out = _torch_local_experts(h, gu, d, aff)  # [T, H]
    """
    output = torch.zeros(
        hidden_states.shape, dtype=torch.float32, device=hidden_states.device
    )
    for e in range(gate_up_weight.shape[0]):
        gate = hidden_states @ gate_up_weight[e, :, 0, :]
        up = hidden_states @ gate_up_weight[e, :, 1, :]
        expert_out = (nn.functional.silu(gate) * up) @ down_weight[e]
        output = output + expert_out.float() * local_affinities[:, e : e + 1]
    return output.to(hidden_states.dtype)


class HYV3Experts(nn.Module):
    """Routed experts with EP across the world and TP inside each EP partition.

    >>> PARALLELISM: EP <<<
    EP rank k owns experts [k*E_L, (k+1)*E_L). The EP-TP sub-group shards the
    expert intermediate dim. When EP spans the DP replicas, each layer gathers
    the tokens of all replicas, runs the local experts, all-reduces over the
    world and keeps the slice of its own replica (same as GPT-OSS BF16).

    Prefill: NF.build_blockwise_mapping → NF.moe_cte (shard_on_block).
    Decode:  NF.moe_tkg (all-expert mode).
    """

    def __init__(self, config: HYV3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.rank = self.tp_group.rank_in_group

        # NeuronConfig has no DP size. Read EP and DP from the vLLM parallel
        # config, as GPT-OSS BF16 does.
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        self.ep_enabled = vllm_config.parallel_config.enable_expert_parallel
        self.dp_size = vllm_config.parallel_config.data_parallel_size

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
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.tp_group.world_size
        self.moe_group = self.tp_group

        # >>> PARALLELISM: Cross-DP EP <<<
        self.cross_dp_ep = self.dp_size > 1 and self.ep_enabled
        if self.cross_dp_ep:
            from vllm.distributed.parallel_state import (
                get_dp_group,
                get_wide_ep_group,
            )

            self.dp_group = get_dp_group()
            self.wide_ep_group = get_wide_ep_group()

        self.total_num_experts = config.num_experts
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"The expert count {self.total_num_experts} is not divisible by "
                f"ep_degree {self.ep_degree}. Use an ep_degree that divides the "
                "expert count."
            )
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        if self.intermediate_size % self.tp_degree != 0:
            raise ValueError(
                f"moe_intermediate_size {self.intermediate_size} is not divisible "
                f"by the expert TP degree {self.tp_degree}. Change ep_degree so "
                "that the expert TP degree divides moe_intermediate_size."
            )
        self.intermediate_size_per_rank = self.intermediate_size // self.tp_degree

        # gate_up_proj: [E_L, H, 2, I_r] (the kernel layout)
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2,
                self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        # down_proj: [E_L, I_r, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: EP filter of experts, TP shard of the intermediate dim. <<<"""
        local_expert_indices = list(
            range(
                self.ep_rank * self.num_local_experts,
                (self.ep_rank + 1) * self.num_local_experts,
            )
        )

        def _wrap(loader):
            loader = expert_parallel_grouped_loader(
                local_expert_indices, loader, total_num_experts=self.total_num_experts
            )
            # The loader gets the TP rank. The expert shard uses the EP-TP rank.
            return with_rank_override(loader, rank=self.ep_tp_group.rank_in_group)

        set_weight_loader(
            self.gate_up_proj_weight,
            _wrap(
                _expert_gate_up_loader(
                    shard_size=self.intermediate_size_per_rank,
                    num_shards=self.tp_degree,
                )
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            _wrap(
                _expert_down_loader(
                    shard_size=self.intermediate_size_per_rank,
                    num_shards=self.tp_degree,
                )
            ),
        )

    def _ep_rank_tensor(self, device: torch.device) -> torch.Tensor:
        """Return the EP rank as a 1-D int32 runtime tensor.

        The rank must be a graph input. A Python int gives one graph for each
        rank (see GPT-OSS ``_ep_rank_id``).
        """
        if self.ep_degree <= 1:
            return torch.zeros((1,), dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)

    def _gather_decode_across_dp(self, x: torch.Tensor) -> torch.Tensor:
        """Gather a decode tensor of each DP replica with one wide_ep all-reduce.

        This gives the same result as ``dp_group.all_gather(x, dim=0)``, but it
        uses no DP-group collective. Each TP rank of a replica holds the same
        ``x``. TP rank 0 of each replica writes ``x`` into the slot of its
        replica, and each other rank writes zeros. The all-reduce adds only
        zeros to each value, so the values do not change.

        The DP rank and the TP rank come from the stamped rank tensors, so all
        ranks trace one graph.
        """
        dp_rank = self.dp_group.rank_in_group_tensor.to(torch.int64).reshape(())
        tp_rank = self.tp_group.rank_in_group_tensor.to(torch.int64).reshape(())
        slots = torch.arange(self.dp_size, device=x.device, dtype=torch.int64)
        owner = (slots == dp_rank) & (tp_rank == 0)
        owner = owner.reshape((self.dp_size,) + (1,) * x.dim())
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        slotted = torch.where(owner, x.unsqueeze(0), zero)
        slotted = self.wide_ep_group.all_reduce(slotted)
        return slotted.reshape((self.dp_size * x.shape[0],) + tuple(x.shape[1:]))

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_affinities: torch.Tensor,
        expert_index: torch.Tensor,
        positions: torch.Tensor | None,
        is_decode: bool,
    ) -> torch.Tensor:
        if is_decode:
            return self.forward_decode(hidden_states, expert_affinities, expert_index)
        return self.forward_prefill(hidden_states, expert_affinities, positions)

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        expert_affinities: torch.Tensor,
        expert_index: torch.Tensor,
    ) -> torch.Tensor:
        """Decode: all-expert moe_tkg kernel.

        Args:
            hidden_states: [T, H], the full decode batch of this replica.
            expert_affinities: [T, E] float32, zero for the experts that a
                token does not select.
            expert_index: [T, K] int32.
        """
        # >>> PARALLELISM: Cross-DP EP dispatch on the world group only <<<
        # The gather uses wide_ep_group and no DP-group collective. The expert
        # index goes through the float32 all-reduce. Float32 holds each expert
        # index exactly.
        if self.cross_dp_ep:
            num_experts = expert_affinities.shape[1]
            routing = torch.cat(
                [expert_affinities, expert_index.to(expert_affinities.dtype)], dim=1
            )
            hidden_states = self._gather_decode_across_dp(hidden_states)
            routing = self._gather_decode_across_dp(routing)
            expert_affinities = routing[:, :num_experts]
            expert_index = torch.round(routing[:, num_experts:]).to(torch.int32)

        ep_rank = self._ep_rank_tensor(hidden_states.device)
        use_nki = _can_use_moe_tkg(hidden_states, self.down_proj_weight)
        if use_nki:
            output = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self.gate_up_proj_weight,
                expert_down_weights=self.down_proj_weight,
                expert_affinities=expert_affinities,
                expert_index=expert_index,
                is_all_expert=True,
                rank_id=ep_rank.reshape(1, 1),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            local_expert_indices = (
                torch.arange(
                    self.num_local_experts,
                    device=hidden_states.device,
                    dtype=torch.int32,
                )
                + ep_rank * self.num_local_experts
            )
            local_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )
            output = _torch_local_experts(
                hidden_states,
                self.gate_up_proj_weight,
                self.down_proj_weight,
                local_affinities,
            )

        # >>> PARALLELISM: Cross-DP EP combine <<<
        if self.cross_dp_ep:
            output = self.wide_ep_group.all_reduce(output)
            output = shard_select(output, 0, self.dp_group, n_shards=self.dp_size)
        elif self.moe_group.world_size > 1:
            output = self.moe_group.all_reduce(output)

        return output

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        expert_affinities: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prefill: blockwise moe_cte kernel.

        Args:
            hidden_states: [T/TP, H], the SP shard.
            expert_affinities: [T/TP, E] float32, the SP shard.
            positions: [T], the positions of this replica.
        """
        # >>> PARALLELISM: All-gather from SP <<<
        # With cross-DP EP, one wide_ep all-gather of the SP shards replaces the
        # TP gather and the DP gather. The world rank is dp_rank * tp + tp_rank,
        # so the token order is the same. No DP-group collective is used.
        if self.cross_dp_ep:
            expert_affinities = self.wide_ep_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.wide_ep_group.all_gather(hidden_states, dim=0)
        elif self.tp_group.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # Compute the padding mask before the cross-DP gather. The positions of
        # different DP replicas do not increase monotonically after the gather.
        padding_mask = None
        if positions is not None:
            last_real_idx = torch.argmax(positions)
            token_indices = torch.arange(positions.shape[0], device=positions.device)
            padding_mask = token_indices <= last_real_idx

        # >>> PARALLELISM: Cross-DP EP gather of the padding mask <<<
        if self.cross_dp_ep and padding_mask is not None:
            padding_mask = shard_select(padding_mask, 0, self.tp_group)
            padding_mask = self.wide_ep_group.all_gather(padding_mask, dim=0)

        # >>> PARALLELISM: Map global affinities to the local experts <<<
        if self.ep_degree > 1:
            ep_rank = self._ep_rank_tensor(hidden_states.device)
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
            block_size=MOE_PREFILL_BLOCK_SIZE,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            # <-- MODEL-SPECIFIC: SiLU experts with no bias
            activation_function=ActFnType.SiLU,
            block_size=MOE_PREFILL_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Combine and return to the SP layout <<<
        if self.cross_dp_ep:
            output = self.wide_ep_group.all_reduce(output)
            output = shard_select(output, 0, self.dp_group, n_shards=self.dp_size)
            output = shard_select(output, 0, self.moe_group)
        elif self.moe_group.world_size > 1:
            output = self.moe_group.reduce_scatter(output, dim=0)

        return output


# =============================================================================
# Section 6: MoE block (router + routed experts + shared expert)
# <-- MODEL-SPECIFIC: sigmoid router; the expert bias affects only the selection
# =============================================================================


def hy_v3_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the HY-V3 routing in float32.

    The router computes ``sigmoid(h @ W.T)``. It selects the top-k experts by
    ``score + expert_bias``, but it uses the unbiased scores as weights. It
    normalizes the selected weights to a sum of 1 and multiplies them by
    ``scaling_factor``.

    Args:
        hidden_states: [T, H]
        router_weight: [E, H]
        expert_bias: [E] float32
        top_k: number of experts for each token
        scaling_factor: router_scaling_factor of the config

    Returns:
        A dense ``[T, E]`` float32 affinity tensor (zero for the experts that a
        token does not select) and the ``[T, K]`` int32 expert indices.

    Example:
        >>> aff, idx = hy_v3_route(h, w, b, top_k=8, scaling_factor=2.826)
    """
    logits = nn.functional.linear(hidden_states.float(), router_weight.float())
    scores = torch.sigmoid(logits)
    _, topk_idx = torch.topk(scores + expert_bias.float().unsqueeze(0), top_k, dim=-1)
    topk_weight = scores.gather(1, topk_idx)
    topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weight = topk_weight * scaling_factor
    affinities = torch.zeros_like(scores)
    affinities.scatter_(1, topk_idx, topk_weight)
    return affinities, topk_idx.to(torch.int32)


class HYV3MoE(nn.Module):
    """HY-V3 MoE block: torch router, routed experts (NKI) and a shared expert (NKI)."""

    def __init__(self, config: HYV3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.top_k = config.num_experts_per_tok
        self.scaling_factor = config.router_scaling_factor

        # >>> PARALLELISM: Router weights replicated on all ranks <<<
        self.router_weight = nn.Parameter(
            torch.empty(
                config.num_experts, config.hidden_size, dtype=config.torch_dtype
            )
        )
        # <-- MODEL-SPECIFIC: HF keeps the expert bias in float32.
        self.expert_bias = nn.Parameter(
            torch.zeros(config.num_experts, dtype=torch.float32)
        )

        self.experts = HYV3Experts(config, layer_idx)
        if config.num_shared_experts != 1:
            raise ValueError(
                f"num_shared_experts={config.num_shared_experts} is not supported. "
                "HY-V3 on Neuron supports exactly 1 shared expert."
            )
        self.shared_experts = HYV3MLP(
            config,
            intermediate_size=config.moe_intermediate_size,
            layer_idx=layer_idx,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_decode: bool,
    ) -> torch.Tensor:
        # The router uses the input of this rank: the SP shard in prefill, and
        # the full decode batch in decode.
        affinities, expert_index = hy_v3_route(
            hidden_states,
            self.router_weight,
            self.expert_bias,
            self.top_k,
            self.scaling_factor,
        )
        routed = self.experts(
            hidden_states, affinities, expert_index, positions, is_decode
        )
        shared = self.shared_experts(hidden_states, is_prefill=not is_decode)
        # HF can add the two outputs in float32 and round the sum to BF16
        # (enable_moe_fp32_combine). A PyTorch add of two BF16 tensors also
        # computes the sum in float32 and rounds it to BF16 once.
        return routed + shared


# =============================================================================
# Section 7: Decoder Layer
# =============================================================================


class HYV3DecoderLayer(nn.Module):
    """Single HY-V3 decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MLP/MoE → residual
    """

    def __init__(self, config: HYV3Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = HYV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = HYV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = HYV3Attention(config, layer_idx=layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = HYV3MoE(config, layer_idx)
        else:
            self.mlp = HYV3MLP(
                config,
                intermediate_size=config.intermediate_size,
                layer_idx=layer_idx,
            )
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
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.is_moe:
            hidden_states = self.mlp(hidden_states, positions, is_decode)
        else:
            hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 8: Model Backbone
# >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
# =============================================================================


class HYV3Model(nn.Module):
    """HY-V3 transformer backbone."""

    def __init__(self, config: HYV3Config):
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

        # <-- MODEL-SPECIFIC: 80 decoder layers (the MTP layer is not built)
        self.layers = nn.ModuleList(
            [
                HYV3DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = HYV3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = HYV3RotaryEmbedding(config)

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
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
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
# Section 9: LM Head + Weight Loading
# =============================================================================


class HYV3ForCausalLM(nn.Module):
    """HY-V3 model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: HYV3Config):
        super().__init__()
        self.config = config
        self.model = HYV3Model(config)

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

        if config.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported for HY-V3. Use a "
                "checkpoint with a separate lm_head weight."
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
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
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
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned by construction. Skip the gather.
        if (
            not is_prefill
            and max_query_len == 1
            and spec_decode_metadata is None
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
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        """Build the model from an HF config and a ``NeuronConfig``.

        Example:
            >>> model = HYV3ForCausalLM.from_configs(hf_config, neuron_config)
        """
        config = HYV3Config.from_configs(hf_config, neuron_config)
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
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def build_weight_mappings(self) -> dict:
        """Return the parameter-name to checkpoint-key mappings.

        The checkpoint layer ``num_hidden_layers`` (the MTP layer) has no
        parameter, so the mappings do not read it.

        Example:
            >>> mappings = model.build_weight_mappings()
        """
        mappings = {}
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["lm_head.weight"] = "lm_head.weight"
        mappings["model.norm.weight"] = "model.norm.weight"

        num_experts = self.config.num_experts
        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"

            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.self_attn.q_norm.weight"] = (
                f"{prefix}.self_attn.q_norm.weight"
            )
            mappings[f"{prefix}.self_attn.k_norm.weight"] = (
                f"{prefix}.self_attn.k_norm.weight"
            )
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            if layer.is_moe:
                # <-- MODEL-SPECIFIC: HY-V3 checkpoint names of the MoE block
                mappings[f"{prefix}.mlp.router_weight"] = (
                    f"{prefix}.mlp.router.gate.weight"
                )
                mappings[f"{prefix}.mlp.expert_bias"] = f"{prefix}.mlp.expert_bias"
                mappings[f"{prefix}.mlp.experts.gate_up_proj_weight"] = [
                    f"{prefix}.mlp.experts.{e}.gate_proj.weight"
                    for e in range(num_experts)
                ] + [
                    f"{prefix}.mlp.experts.{e}.up_proj.weight"
                    for e in range(num_experts)
                ]
                mappings[f"{prefix}.mlp.experts.down_proj_weight"] = [
                    f"{prefix}.mlp.experts.{e}.down_proj.weight"
                    for e in range(num_experts)
                ]
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    mappings[f"{prefix}.mlp.shared_experts.{proj}_weight"] = (
                        f"{prefix}.mlp.shared_mlp.{proj}.weight"
                    )
            else:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    mappings[f"{prefix}.mlp.{proj}_weight"] = (
                        f"{prefix}.mlp.{proj}.weight"
                    )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights from the HY-V3 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP and EP sharding. <<<
        """
        mappings = self.build_weight_mappings()

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # Keep the expert bias in float32, as in HF. Cast all other tensors to
        # the model dtype.
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            dtype = torch.float32 if name.endswith(".expert_bias") else target_dtype
            if tensor.dtype != dtype:
                rank_sharded[name] = tensor.to(dtype)

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load only the KV cache scales for the CPU compile.

        Example:
            >>> model.load_weights_lite(path, torch.device("cpu"), None)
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
        if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn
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
