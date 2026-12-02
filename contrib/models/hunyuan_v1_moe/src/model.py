# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
HunYuan-MoE-V1 BF16 Implementation
==================================

Annotated implementation of HunYuan-MoE-V1 for the Neuron native backend.
The attention is adapted from the plugin's Qwen3 model
(``vllm_neuron/model/qwen3/model.py``). The MoE block is adapted from the
plugin's BF16 GPT-OSS model (``vllm_neuron/model/gpt_oss/model_bf16.py``):
expert parallelism, the fused decode kernel and the blockwise prefill kernel.

Supported parallelism: TP and SP, with optional EP over the whole TP group
(ep_degree = TP). Without EP, every rank holds a TP slice of every expert.
Reference model: tencent/Hunyuan-A13B-Instruct (32 layers, 32Q/8KV GQA,
head_dim=128, 64 experts top-8, one shared MLP for each layer).

Key differences from Qwen3 and GPT-OSS:
  - Per-head QK-norm (query_layernorm / key_layernorm) applied AFTER RoPE.
  - Dynamic NTK-alpha RoPE base: rope_theta * alpha ** (Dh / (Dh - 2)).
  - RMSNorm casts to the input dtype BEFORE the weight multiply.
  - Softmax router with an FP32 weight. HF renormalizes the top-k values,
    which is equal to a softmax over the top-k logits.
  - One shared SwiGLU MLP. Its output is added to the routed expert output.
    The fused decode kernel has no shared-expert path that the torch fallback
    also supports, so the shared MLP runs as a separate TP-sharded MLP. Both
    partial sums go into one TP collective.
  - Tied embeddings. The vocabulary (128167) is not divisible by the TP
    degree, so the LM head pads each shard and masks the pad columns.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code shared with other models.
  # <-- MODEL-SPECIFIC: ...    HunYuan-specific code.
"""

import logging
import math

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
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import HunYuanMoEV1Config

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF HunYuan RMSNorm casts the normalized value to the
#     input dtype, then multiplies by the weight. Qwen3 multiplies first.
# =============================================================================


class HunYuanRMSNorm(nn.Module):
    """RMS Normalization with the HF HunYuan cast order."""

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
# <-- MODEL-SPECIFIC: Dynamic NTK-alpha RoPE. The alpha value changes the base
#     once. HF changes the frequencies again only above
#     max_position_embeddings (32768), and the factory rejects that length.
# =============================================================================


class HunYuanRotaryEmbedding(nn.Module):
    """RoPE with the HunYuan NTK-alpha base."""

    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()
        self.base = config.rope_base
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.base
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
# Section 2b: Paged KV cache write
# >>> PARALLELISM: per-rank KV heads <<<
# =============================================================================


def write_paged_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    num_heads: int,
) -> None:
    """Write new K/V rows into the paged caches ``[num_blocks, heads, block, d]``.

    ``k_flat`` and ``v_flat`` hold ``num_heads * num_tokens`` rows, head-major
    (all tokens of head 0, then all tokens of head 1, ...). ``slot_mapping`` has
    one flat slot id per token. The scheduler pads it with -1
    (``PAD_SLOT_ID``); ``paged_slot_indices`` sends those rows to the null
    block, so a pad token never overwrites the KV of a live sequence.

    Example:
        >>> k = torch.zeros(2, 1, 4, 2); v = torch.zeros(2, 1, 4, 2)
        >>> rows = torch.ones(2, 2)
        >>> write_paged_kv(k, v, rows, rows, torch.tensor([5, -1]), 4, 1)
        >>> k[1, 0, 1].tolist()
        [1.0, 1.0]
    """
    block_indices, position_indices = paged_slot_indices(
        slot_mapping, block_size, k_cache.shape[0]
    )
    head_indices = torch.arange(
        num_heads, dtype=torch.long, device=k_flat.device
    ).repeat_interleave(slot_mapping.shape[0])
    block_indices = block_indices.repeat(num_heads)
    position_indices = position_indices.repeat(num_heads)
    k_cache.index_put_((block_indices, head_indices, position_indices), k_flat)
    v_cache.index_put_((block_indices, head_indices, position_indices), v_flat)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm per head AFTER RoPE, no bias)
# =============================================================================


class HunYuanAttention(nn.Module):
    """Multi-head attention with TP head sharding and post-RoPE QK-norm.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV → RoPE → norm → attn → O proj → reduce-scatter
    - Decode: fused megakernel

    <-- MODEL-SPECIFIC:
    - GQA: 32 Q heads / 8 KV heads
    - Per-head QK-norm (head_dim RMSNorm) applied AFTER RoPE
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: HunYuanMoEV1Config, layer_idx: int):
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

        # <-- MODEL-SPECIFIC: Per-head QK-norm (HF names: query_layernorm and
        # key_layernorm), applied after RoPE.
        self.query_layernorm = HunYuanRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.key_layernorm = HunYuanRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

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

        # Step 1: Fused QKV projection + RoPE + post-RoPE QK-norm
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
            # <-- MODEL-SPECIFIC: QK-norm AFTER RoPE
            qk_norm_post_rope_q_norm=NormType.RMS_NORM,
            qk_norm_post_rope_k_norm=NormType.RMS_NORM,
            qk_norm_post_rope_eps=self.query_layernorm.variance_epsilon,
            qk_norm_post_rope_q_gamma=self.query_layernorm.weight.view(1, -1),
            qk_norm_post_rope_k_gamma=self.key_layernorm.weight.view(1, -1),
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

        write_paged_kv(
            self.k_cache,
            self.v_cache,
            k_flat,
            v_flat,
            slot_mapping,
            block_size,
            self.num_key_value_heads_per_rank,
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
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_post_rope_enabled=True.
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
        if nkh != 1:
            raise NotImplementedError(
                f"Decode needs one KV head on each rank, but this rank has {nkh}. "
                "Use a tensor-parallel degree of at least num_key_value_heads."
            )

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

        # nkh == 1 (TP >= num_kv_heads): squeeze the head axis for the kernel's
        # 3D [num_blocks, block_len, d_head] cache + 2D [B, num_blocks] table.
        k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
        v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache

        active_blocks_table = block_table.to(torch.int32)

        # <-- MODEL-SPECIFIC: post-RoPE QK-norm with the learned gamma weights,
        # so that decode matches prefill.
        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=True,
            rmsnorm_QK_post_rope_eps=self.query_layernorm.variance_epsilon,
            rmsnorm_QK_post_rope_W_Q=self.query_layernorm.weight.view(1, -1),
            rmsnorm_QK_post_rope_W_K=self.key_layernorm.weight.view(1, -1),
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
        k_new = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(nkh, B * S_decode, self.head_dim)
        )
        k_new_flat = k_new.reshape(-1, self.head_dim)
        v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)

        write_paged_kv(
            self.k_cache,
            self.v_cache,
            k_new_flat.to(self.k_cache.dtype),
            v_new_flat.to(self.v_cache.dtype),
            slot_mapping,
            block_size,
            nkh,
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Expert weight loaders
# <-- MODEL-SPECIFIC: The checkpoint stores each expert as separate
#     gate_proj / up_proj / down_proj tensors ([I, H], [I, H], [H, I]).
# >>> PARALLELISM: Each rank reads only the slices of its local experts. <<<
# =============================================================================


def expert_gate_up_loader(
    local_expert_indices: list[int],
    intermediate_start: int,
    intermediate_size: int,
) -> SafetensorsWeightLoader:
    """Return a loader that builds the fused [L, H, 2 * I] gate/up weight.

    The mapping gives the slices in the order
    ``[E0.gate, E0.up, E1.gate, E1.up, ...]`` for all global experts. Each local
    expert gives ``cat([gate.T, up.T], dim=-1)``. The result matches the
    ``reshape(L, H, 2, I)`` layout that the MoE kernels expect.

    Example::

        >>> loader = expert_gate_up_loader([4, 5, 6, 7], 0, 3072)
        >>> set_weight_loader(param, loader)  # param: [4, 4096, 6144]
    """
    i0 = intermediate_start
    i1 = intermediate_start + intermediate_size

    def transform(slices, _rank):
        per_expert = []
        for e in local_expert_indices:
            gate = slices[2 * e][i0:i1, :]  # [I, H]
            up = slices[2 * e + 1][i0:i1, :]  # [I, H]
            per_expert.append(torch.cat([gate.T, up.T], dim=-1))  # [H, 2I]
        return torch.stack(per_expert, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_loader(
    local_expert_indices: list[int],
    intermediate_start: int,
    intermediate_size: int,
) -> SafetensorsWeightLoader:
    """Return a loader that builds the [L, I, H] down weight.

    The mapping gives one ``down_proj.weight`` slice ([H, I]) for each global
    expert. Each local expert gives ``down[:, I-shard].T``.

    Example::

        >>> loader = expert_down_loader([4, 5, 6, 7], 0, 3072)
        >>> set_weight_loader(param, loader)  # param: [4, 3072, 4096]
    """
    i0 = intermediate_start
    i1 = intermediate_start + intermediate_size

    def transform(slices, _rank):
        return torch.stack([slices[e][:, i0:i1].T for e in local_expert_indices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 5: MoE block (routed experts + shared MLP)
# Mixed: PARALLELISM (EP / TP, SP collectives) +
#        MODEL-SPECIFIC (softmax top-8, SiLU SwiGLU, shared MLP, FP32 router)
# =============================================================================


class HunYuanMoE(nn.Module):
    """Routed experts plus one shared MLP.

    >>> PARALLELISM: TP + EP <<<
    - EP enabled (ep_degree = TP): each rank holds num_experts / TP experts
      with the full intermediate size (tp_degree = 1).
    - EP disabled: each rank holds all experts with the intermediate size
      sharded by TP.
    - The shared MLP is always TP-sharded on the intermediate dim.
    - Prefill: router on the SP shard → all-gather → blockwise MoE + shared
      MLP → one reduce-scatter.
    - Decode: fused MoE kernel + shared MLP → one all-reduce.

    <-- MODEL-SPECIFIC:
    - 64 experts, top-8, softmax router with an FP32 weight, renormalized
    - SiLU SwiGLU experts, no bias, no clamp
    - Shared MLP added to the routed output
    """

    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()

        # >>> PARALLELISM: TP + EP configuration (as in the BF16 GPT-OSS model) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        self.ep_enabled = vllm_config.parallel_config.enable_expert_parallel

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
            self.ep_tp_rank = self.ep_tp_group.rank_in_group
        else:
            self.ep_degree = 1
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
            self.tp_degree = self.world_size
            self.ep_tp_rank = self.rank

        self.total_num_experts = config.num_experts
        if self.total_num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.total_num_experts}) is not divisible by "
                f"ep_degree ({self.ep_degree}). Use an EP degree that divides "
                "the expert count."
            )
        # Linear placement: EP rank k owns experts [k*L .. (k+1)*L)
        self.num_local_experts = self.total_num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: Expert intermediate dim sharded across tp_degree <<<
        self.intermediate_size = config.moe_intermediate_size
        self.intermediate_size_per_rank = self.intermediate_size // self.tp_degree
        self.block_size = 256

        # >>> PARALLELISM: Shared MLP intermediate dim sharded across TP <<<
        shared_intermediate = config.intermediate_size * config.num_shared_expert
        self.shared_intermediate_per_rank = shared_intermediate // self.world_size

        # <-- MODEL-SPECIFIC: Router weight is FP32 in HF (mlp.gate.wg).
        # Replicated on all ranks (not EP-sharded).
        self.router_weight = nn.Parameter(
            torch.empty(self.total_num_experts, self.hidden_size, dtype=torch.float32)
        )

        # gate_up_proj: [L, H, 2 * I_per_rank] (gate block, then up block)
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                self.intermediate_size_per_rank * 2,
                dtype=self.dtype,
            )
        )
        # down_proj: [L, I_per_rank, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        # <-- MODEL-SPECIFIC: Shared MLP (HF: mlp.shared_mlp.*)
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.shared_intermediate_per_rank, dtype=self.dtype
            )
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.shared_intermediate_per_rank, dtype=self.dtype
            )
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(
                self.shared_intermediate_per_rank, self.hidden_size, dtype=self.dtype
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: EP filter on experts, TP shard on intermediate dims. <<<"""
        local_expert_indices = list(
            range(
                self.ep_rank * self.num_local_experts,
                (self.ep_rank + 1) * self.num_local_experts,
            )
        )
        intermediate_start = self.ep_tp_rank * self.intermediate_size_per_rank
        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_loader(
                local_expert_indices,
                intermediate_start,
                self.intermediate_size_per_rank,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_loader(
                local_expert_indices,
                intermediate_start,
                self.intermediate_size_per_rank,
            ),
        )

        shared_gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.shared_intermediate_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        shared_down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.shared_intermediate_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.shared_gate_proj_weight, shared_gate_up_loader)
        set_weight_loader(self.shared_up_proj_weight, shared_gate_up_loader)
        set_weight_loader(self.shared_down_proj_weight, shared_down_loader)

    def _ep_rank_id(self) -> torch.Tensor:
        """Return the ``[[ep_rank]]`` int32 kernel input as a runtime tensor.

        Read from the EP group's ``rank_in_group_tensor``, so that all ranks
        trace one graph, as ``_ep_rank_id`` of
        ``vllm_neuron/model/gpt_oss/model_bf16.py`` does.
        """
        if self.ep_degree <= 1:
            return torch.zeros(
                (1, 1), dtype=torch.int32, device=self.gate_up_proj_weight.device
            )
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def _shared_mlp(self, normed: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: SiLU SwiGLU shared MLP (partial sum on each rank)
        return NF.mlp(
            normed,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
        )

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        normed: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """Decode: fused MoE kernel (norm + router + experts) + shared MLP.

        ``hidden_states`` is the residual stream before the norm. The kernel
        applies the post-attention RMSNorm itself with ``gamma``. ``normed``
        is the same norm from the standalone module for the shared MLP.
        """
        tokens, hidden = hidden_states.shape
        routed = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=gamma.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                self.num_local_experts,
                self.hidden_size,
                2,
                self.intermediate_size_per_rank,
            ),
            expert_down_weights=self.down_proj_weight,
            rank_id=self._ep_rank_id(),
            top_k=self.num_experts_per_token,
            eps=self.rms_norm_eps,
            # <-- MODEL-SPECIFIC: top-k on the logits, then softmax over the
            # top-k values. This equals HF softmax → top-k → renormalize.
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=False,
            norm_topk_prob=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.float32,
            is_all_expert=True,
            skip_router_logits=True,
        )
        routed = routed.reshape(tokens, hidden)

        output = routed.to(self.dtype) + self._shared_mlp(normed).to(self.dtype)

        # >>> PARALLELISM: one all-reduce for the routed and shared partials <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    def forward_prefill(self, normed: torch.Tensor) -> torch.Tensor:
        """Prefill: blockwise MoE with the CTE kernel + shared MLP.

        >>> PARALLELISM: SP shard → all-gather → MoE → reduce-scatter to SP <<<
        """
        # Router: [T/TP, H] → [T/TP, E_total]
        expert_affinities = NF.router(
            hidden_states=normed,
            router_weights=self.router_weight.T,
            top_k=self.num_experts_per_token,
            router_bias=None,
            activation="softmax",
            computation_dtype=torch.float32,
        )

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)

        # >>> PARALLELISM: With EP, map global affinities to local experts <<<
        if self.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_group,
            )

            ep_rank = get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
            local_expert_indices = (
                torch.arange(
                    self.num_local_experts,
                    device=normed.device,
                    dtype=torch.int32,
                )
                + ep_rank * self.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )

        # No padding mask: a mask from argmax(positions) is not correct when
        # the prefill packs more than one prompt. Pad tokens only add compute.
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
            padding_mask=None,
        )

        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=normed,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight.reshape(
                self.num_local_experts,
                self.hidden_size,
                2,
                self.intermediate_size_per_rank,
            ),
            down_proj_weight=self.down_proj_weight,
            gate_and_up_proj_bias=None,
            down_proj_bias=None,
            # <-- MODEL-SPECIFIC: SiLU SwiGLU, no clamp
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        output = routed.to(self.dtype) + self._shared_mlp(normed).to(self.dtype)

        # >>> PARALLELISM: one reduce-scatter back to the SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output


# =============================================================================
# Section 6: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual connections identical to Llama
# =============================================================================


class HunYuanDecoderLayer(nn.Module):
    """One HunYuan decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MoE → residual
    """

    def __init__(self, config: HunYuanMoEV1Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = HunYuanRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = HunYuanRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = HunYuanAttention(config, layer_idx=layer_idx)
        self.mlp = HunYuanMoE(config)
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
        normed = self.post_attention_layernorm(hidden_states)
        if is_decode:
            hidden_states = self.mlp.forward_decode(
                hidden_states, normed, self.post_attention_layernorm.weight
            )
        else:
            hidden_states = self.mlp.forward_prefill(normed)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 7: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class HunYuanModel(nn.Module):
    """HunYuan transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → chunk → layers → all-gather. <<<
    """

    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding (pads the last shard) <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                HunYuanDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = HunYuanRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = HunYuanRotaryEmbedding(config)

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
        sp = is_prefill

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)

        if (
            sp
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
        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# Mixed: PARALLELISM (padded column-parallel LM head) +
#        MODEL-SPECIFIC (tied embeddings, weight mappings)
# =============================================================================


class HunYuanMoEV1ForCausalLM(nn.Module):
    """HunYuan-MoE-V1 model with a tied, padded LM head.

    >>> PARALLELISM: Column-parallel LM head. The vocabulary is padded up to a
    multiple of the TP degree. The pad columns get a large negative logit, and
    the returned logits are cut back to vocab_size. <<<
    <-- MODEL-SPECIFIC: tie_word_embeddings=True (lm_head = embed_tokens).
    """

    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()
        self.config = config
        self.model = HunYuanModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size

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

        # >>> PARALLELISM: Column-parallel LM head on the padded vocabulary <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    def _mask_pad_columns(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Give the pad vocabulary columns of a local shard a large negative logit."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if rank is None:
            rank_offset = self.rank * self.vocab_size_per_rank
        else:
            rank_offset = rank.reshape(-1)[0].to(torch.int64) * self.vocab_size_per_rank
        columns = (
            torch.arange(
                self.vocab_size_per_rank, device=logits.device, dtype=torch.int64
            )
            + rank_offset
        )
        is_pad = (columns >= self.vocab_size).unsqueeze(0)
        return torch.where(
            is_pad,
            torch.full_like(logits, torch.finfo(logits.dtype).min),
            logits,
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
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported for HunYuan-MoE-V1. "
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

        if (
            not is_prefill
            and max_query_len == 1
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: return the full-vocab logits directly ──
        if self.on_device_sampling_config is None:
            return logits[:, : self.vocab_size]

        logits = self._mask_pad_columns(logits, rank)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits
            gathered_logits = gathered_logits[:, : self.vocab_size]

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = HunYuanMoEV1Config.from_configs(hf_config, neuron_config)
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

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each model parameter to its checkpoint key(s)."""
        mappings: dict[str, str | list[str]] = {}

        # <-- MODEL-SPECIFIC: tied embeddings. The checkpoint has no
        # lm_head.weight, so the LM head reads the embedding.
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["lm_head.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"

        num_experts = self.config.num_experts
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"

            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.self_attn.query_layernorm.weight"] = (
                f"{prefix}.self_attn.query_layernorm.weight"
            )
            mappings[f"{prefix}.self_attn.key_layernorm.weight"] = (
                f"{prefix}.self_attn.key_layernorm.weight"
            )

            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            # <-- MODEL-SPECIFIC: FP32 router
            mappings[f"{prefix}.mlp.router_weight"] = f"{prefix}.mlp.gate.wg.weight"

            # <-- MODEL-SPECIFIC: per-expert tensors. The loaders read only the
            # local experts.
            gate_up_keys = []
            for e in range(num_experts):
                gate_up_keys.append(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                gate_up_keys.append(f"{prefix}.mlp.experts.{e}.up_proj.weight")
            mappings[f"{prefix}.mlp.gate_up_proj_weight"] = gate_up_keys
            mappings[f"{prefix}.mlp.down_proj_weight"] = [
                f"{prefix}.mlp.experts.{e}.down_proj.weight" for e in range(num_experts)
            ]

            mappings[f"{prefix}.mlp.shared_gate_proj_weight"] = (
                f"{prefix}.mlp.shared_mlp.gate_proj.weight"
            )
            mappings[f"{prefix}.mlp.shared_up_proj_weight"] = (
                f"{prefix}.mlp.shared_mlp.up_proj.weight"
            )
            mappings[f"{prefix}.mlp.shared_down_proj_weight"] = (
                f"{prefix}.mlp.shared_mlp.down_proj.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the HunYuan HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding and EP filtering. <<<
        The loader casts each tensor to the dtype of its parameter, so the
        router stays FP32 and all other weights become BF16.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        ).state_dict

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile.

        Only loads KV cache scales, so that the compile-time constant
        ``softmax_scale = self.scaling / self.k_scale_float`` is correct.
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
