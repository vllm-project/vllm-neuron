# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GraniteMoeShared BF16 implementation for the native Neuron backend
==================================================================

The attention and the backbone follow the structure of the BF16 Qwen3 model
in ``vllm_neuron/model/qwen3/model.py``. The routed experts follow the BF16
GPT-OSS model in ``vllm_neuron/model/gpt_oss/``.

Supported parallelism: TP, with sequence parallelism (SP) in prefill.
Reference model: ibm-research/moe-7b-1b-active-shared-experts
(40 layers, 12 Q / 4 KV heads, head_dim 128, 62 experts top-6, one shared
expert).

Differences from Llama:
  - The embedding output is multiplied by ``embedding_multiplier``.
  - The softmax scale is ``attention_multiplier``.
  - Each residual branch is multiplied by ``residual_multiplier``.
  - The feed-forward block adds a routed MoE and a dense shared expert.
    Both read the same post-attention RMSNorm output.
  - The logits are divided by ``logits_scaling``.
  - The LM head is tied to the embedding. The vocabulary (50257) does not
    divide by the TP degree, so the LM head pads each rank shard.

Annotation guide:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    GraniteMoeShared-specific code.
"""

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    OProjAttentionLayout,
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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GraniteMoeSharedConfig
from .router import topk_softmax_router

# Use all experts in the decode kernel when the routed token count covers the
# experts. This is the same threshold as the GPT-OSS model.
DEFAULT_SELECTIVE_LOADING_THRESHOLD = 1.0

# Token block size of the prefill MoE kernel (shard_on_block).
MOE_CTE_BLOCK_SIZE = 256


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Llama-style RMSNorm. The weight multiplies the normalized
#     value after the cast to the input dtype (same as HF GraniteMoeShared).
# =============================================================================


class GraniteMoeSharedRMSNorm(nn.Module):
    """RMS normalization without hidden dim padding."""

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
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half), rope_theta=10000, no scaling.
# =============================================================================


class GraniteMoeSharedRotaryEmbedding(nn.Module):
    """Standard RoPE for GraniteMoeShared."""

    def __init__(self, config: GraniteMoeSharedConfig):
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
#        MODEL-SPECIFIC (GQA, softmax scale = attention_multiplier, no bias)
# =============================================================================


class GraniteMoeSharedAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV+RoPE → attn → O proj → reduce-scatter
    - Decode: fused attention block kernel → all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 12 Q heads / 4 KV heads, head_dim 128
    - softmax scale = attention_multiplier (0.0078125)
    - No attention bias, no QK-norm, no sinks, no sliding window
    """

    def __init__(self, config: GraniteMoeSharedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # <-- MODEL-SPECIFIC: Granite softmax scale
        self.scaling = config.attention_multiplier

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide "
                f"by the TP degree ({self.world_size}). Use a TP degree that "
                f"divides {self.num_attention_heads}."
            )
        # Each rank holds whole KV heads, or one replicated KV head.
        if (
            self.num_key_value_heads % self.world_size != 0
            and self.world_size % self.num_key_value_heads != 0
        ):
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) and the TP "
                f"degree ({self.world_size}) must divide one another. Use a TP "
                f"degree that divides {self.num_key_value_heads} or is a "
                f"multiple of it."
            )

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

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None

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

        # Step 1: Fused QKV projection + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]
        hidden_3d = hidden_states.unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_3d,
            qkv_weights=self.qkv_proj_weight,
            bias=None,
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

        # Step 2: Update KV cache. paged_slot_indices sends a padding slot (-1)
        # to the null block.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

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

        # Step 3: Attention, with no sinks and no sliding window. Segmented
        # prefill reads the earlier tokens of the prompt from the paged cache.
        # Without it, the step attends to its own tokens only (the factory
        # refuses a configuration where a prompt can prefill in more than one
        # step without segmented prefill).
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

        # Step 4: Output projection. The attention output is [Nh, D, T], so the
        # unsqueeze gives the 4D BNdS layout [1, Nh, D, T].
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(
            attn_output,
            self.o_proj_weight,
            None,
            attention_layout=OProjAttentionLayout.BNdS,
        )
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
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused attention block kernel with TP. <<<
        <-- MODEL-SPECIFIC: no QK-norm, softmax scale = attention_multiplier.

        ``NF.attention_decode`` returns the new K/V (``update_cache=False``),
        and this method writes them into the paged cache after it. The KV
        mapping follows the BF16 Qwen3 decoder of the plugin:

        - One KV head per rank (TP 4 on the 4 KV heads): the head axis of the
          cache is squeezed to the 3D cache of the kernel, with vLLM's 2D
          block table.
        - More than one KV head per rank (TP 1 and TP 2): the 4D cache and
          vLLM's shared 2D block table. ``NF.attention_decode`` builds the
          per-head table of the kernel itself, and the mask is built for the
          folded KV-head layout of the kernel (``kv_heads``).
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

        if nkh > 1:
            # GQA with more than one KV head per rank: keep the 4D cache and
            # pass vLLM's shared 2D block table as is.
            k_cache = self.k_cache
            v_cache = self.v_cache
        else:
            # One KV head per rank: squeeze the head axis for the kernel's 3D
            # [num_blocks, block_len, d_head] cache and the 2D table.
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
        active_blocks_table = block_table.to(torch.int32)

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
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
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if nkh > 1:
            # The kernel gives K_new [d_head, B, kv_heads, S]. The PyTorch
            # fallback gives the same memory as [d_head, B * kv_heads, S].
            # scatter_new_kv takes the 4D form.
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
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            k_new_flat = (
                K_new.permute(1, 2, 0)
                .reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1)
                .reshape(-1, self.head_dim)
            )
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            head_indices = torch.zeros_like(block_indices)
            self.k_cache.index_put_(
                (block_indices, head_indices, position_indices),
                k_new_flat.to(self.k_cache.dtype),
            )
            self.v_cache.index_put_(
                (block_indices, head_indices, position_indices),
                v_new_flat.to(self.v_cache.dtype),
            )

        output = output.reshape(tokens, hidden)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Feed-forward block (routed MoE + shared expert)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (top-k then softmax routing, SiLU, no bias)
# =============================================================================


def expert_gate_up_weight_loader(
    intermediate_size: int, intermediate_size_per_rank: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Return a loader for the routed gate/up weight of one layer.

    The checkpoint stores ``input_linear.weight`` as [E, 2I, H], gate rows
    first. The loader takes this rank's gate rows and up rows and returns
    [E, H, 2 * I_rank], gate first. This is the [E, H, 2, I_rank] kernel layout.

    Example:
        >>> loader = expert_gate_up_weight_loader(512, 256, 2)
        >>> loader.load([torch.zeros(62, 1024, 1536)], 1).shape
        torch.Size([62, 1536, 512])
    """

    def transform(slices, rank: int) -> torch.Tensor:
        r = rank % num_shards
        start = r * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        gate = slices[0][:, start:end, :]
        up = slices[0][:, intermediate_size + start : intermediate_size + end, :]
        return torch.cat([gate, up], dim=1).permute(0, 2, 1)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_weight_loader(
    intermediate_size_per_rank: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Return a loader for the routed down weight of one layer.

    The checkpoint stores ``output_linear.weight`` as [E, H, I]. The loader
    returns this rank's [E, I_rank, H] shard.

    Example:
        >>> loader = expert_down_weight_loader(256, 2)
        >>> loader.load([torch.zeros(62, 1536, 512)], 0).shape
        torch.Size([62, 256, 1536])
    """

    def transform(slices, rank: int) -> torch.Tensor:
        r = rank % num_shards
        start = r * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        return slices[0][:, :, start:end].permute(0, 2, 1)

    return SafetensorsWeightLoader(transform=transform)


def shared_gate_or_up_weight_loader(
    intermediate_size: int,
    intermediate_size_per_rank: int,
    num_shards: int,
    is_up: bool,
) -> SafetensorsWeightLoader:
    """Return a loader for the shared expert gate weight or up weight.

    The checkpoint stores ``shared_mlp.input_linear.weight`` as [2I, H], gate
    rows first. The loader returns this rank's [H, I_rank] gate or up shard.

    Example:
        >>> loader = shared_gate_or_up_weight_loader(1024, 512, 2, is_up=True)
        >>> loader.load([torch.zeros(2048, 1536)], 1).shape
        torch.Size([1536, 512])
    """

    def transform(slices, rank: int) -> torch.Tensor:
        r = rank % num_shards
        base = intermediate_size if is_up else 0
        start = base + r * intermediate_size_per_rank
        end = start + intermediate_size_per_rank
        return slices[0][start:end, :].T

    return SafetensorsWeightLoader(transform=transform)


class GraniteMoeSharedMoE(nn.Module):
    """Routed experts and the shared expert of one decoder layer.

    >>> PARALLELISM: TP <<<
    - Experts are on all ranks. The expert intermediate dim is TP-sharded.
    - The shared expert intermediate dim is TP-sharded.
    - Router weights are replicated.
    - Prefill: router on the SP shard → all-gather → moe_cte + shared mlp
      → one reduce-scatter of the sum.
    - Decode: moe_block_tkg (fused RMSNorm + router + experts) + shared mlp
      → one all-reduce of the sum.

    <-- MODEL-SPECIFIC:
    - Routing: linear → top-k → softmax over the top-k (no renormalization).
    - Expert outputs are multiplied by the gates (POST_SCALE).
    - SiLU gated experts, gate first. No bias, no clamps.
    """

    def __init__(self, config: GraniteMoeSharedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_local_experts = config.num_local_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.intermediate_size = config.intermediate_size
        self.shared_intermediate_size = config.shared_intermediate_size
        self.rms_norm_eps = config.rms_norm_eps
        self.block_size = MOE_CTE_BLOCK_SIZE

        for name, size in (
            ("intermediate_size", self.intermediate_size),
            ("shared_intermediate_size", self.shared_intermediate_size),
        ):
            if size % self.world_size != 0:
                raise ValueError(
                    f"{name} ({size}) does not divide by the TP degree "
                    f"({self.world_size}). Use a TP degree that divides {size}."
                )

        # >>> PARALLELISM: Intermediate dims sharded across TP <<<
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size
        self.shared_intermediate_size_per_rank = (
            self.shared_intermediate_size // self.world_size
        )

        # >>> PARALLELISM: Router weights replicated on all ranks <<<
        self.router_weight = nn.Parameter(
            torch.empty(self.num_local_experts, self.hidden_size, dtype=self.dtype)
        )
        # gate_up: [E, H, 2 * I_rank], gate first
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        # down: [E, I_rank, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        # <-- MODEL-SPECIFIC: Shared expert (dense SiLU MLP)
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.shared_intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.shared_intermediate_size_per_rank,
                dtype=self.dtype,
            )
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(
                self.shared_intermediate_size_per_rank,
                self.hidden_size,
                dtype=self.dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of expert and shared expert weights. <<<"""
        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_weight_loader(
                self.intermediate_size,
                self.intermediate_size_per_rank,
                self.world_size,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_weight_loader(self.intermediate_size_per_rank, self.world_size),
        )
        set_weight_loader(
            self.shared_gate_proj_weight,
            shared_gate_or_up_weight_loader(
                self.shared_intermediate_size,
                self.shared_intermediate_size_per_rank,
                self.world_size,
                is_up=False,
            ),
        )
        set_weight_loader(
            self.shared_up_proj_weight,
            shared_gate_or_up_weight_loader(
                self.shared_intermediate_size,
                self.shared_intermediate_size_per_rank,
                self.world_size,
                is_up=True,
            ),
        )
        set_weight_loader(
            self.shared_down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.shared_intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_local_experts,
            self.hidden_size,
            2,
            self.intermediate_size_per_rank,
        )

    def _shared_expert(self, normed: torch.Tensor) -> torch.Tensor:
        """Run the shared expert on normalized hidden states [T, H]."""
        return NF.mlp(
            normed,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
        )

    def forward_prefill(
        self, normed: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Prefill: router + blockwise MoE kernel + shared expert.

        Args:
            normed: Post-attention RMSNorm output, SP shard [T/tp, H].
            positions: Positions of the full sequence [T].

        Returns:
            The SP shard [T/tp, H] of routed + shared output.
        """
        # Router: [T/tp, H] → [T/tp, E]. The order is linear, top-k on the
        # logits, then softmax over the top-k values: the HF GraniteMoeShared
        # router order. src/router.py runs the router_topk kernel when it can,
        # and the PyTorch path otherwise, both in float32.
        expert_affinities = topk_softmax_router(
            normed, self.router_weight.T, self.num_experts_per_token
        )

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)

        # True = real token, False = padding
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
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )

        gate_up_4d = self._gate_up_4d()
        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=normed,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_4d,
            down_proj_weight=self.down_proj_weight,
            # <-- MODEL-SPECIFIC: SiLU (not the GPT-OSS Swish variant)
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        shared = self._shared_expert(normed)
        output = (routed.to(self.dtype) + shared.to(self.dtype)).contiguous()

        # >>> PARALLELISM: Combine partial sums and return to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output

    def forward_decode(
        self, hidden_states: torch.Tensor, norm: GraniteMoeSharedRMSNorm
    ) -> torch.Tensor:
        """Decode: fused MoE block kernel + shared expert.

        Args:
            hidden_states: Residual stream before the post-attention norm [T, H].
            norm: The post-attention RMSNorm. The MoE kernel fuses it.

        Returns:
            The full [T, H] routed + shared output.
        """
        tokens = hidden_states.shape[0]
        perc_experts_loaded = (
            tokens * self.num_experts_per_token / self.num_local_experts
        )
        use_all_experts = perc_experts_loaded >= DEFAULT_SELECTIVE_LOADING_THRESHOLD
        rank_id = None
        if use_all_experts:
            # No EP: every rank holds every expert, so the EP rank is 0.
            rank_id = torch.zeros(
                (1, 1), dtype=torch.int32, device=hidden_states.device
            )

        inp = hidden_states.unsqueeze(0)
        routed = NF.moe_block_tkg(
            inp=inp,
            gamma=norm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self._gate_up_4d(),
            expert_down_weights=self.down_proj_weight,
            rank_id=rank_id,
            top_k=self.num_experts_per_token,
            eps=self.rms_norm_eps,
            router_act_fn=RouterActFnType.SOFTMAX,
            # <-- MODEL-SPECIFIC: top-k on the logits, then softmax
            router_pre_norm=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            hidden_actual=self.hidden_size,
            is_all_expert=use_all_experts,
            skip_router_logits=True,
        )

        shared = self._shared_expert(norm(hidden_states))
        output = routed.reshape(tokens, self.hidden_size).to(self.dtype) + shared.to(
            self.dtype
        )

        # >>> PARALLELISM: TP all-reduce of the partial sums <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm, residual branches scaled by residual_multiplier
# =============================================================================


class GraniteMoeSharedDecoderLayer(nn.Module):
    """Single GraniteMoeShared decoder layer.

    hidden → RMSNorm → Attention → ×m → residual
           → RMSNorm → (routed MoE + shared expert) → ×m → residual
    """

    def __init__(self, config: GraniteMoeSharedConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = GraniteMoeSharedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = GraniteMoeSharedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = GraniteMoeSharedAttention(config, layer_idx=layer_idx)
        self.moe = GraniteMoeSharedMoE(config, layer_idx=layer_idx)
        self.residual_multiplier = config.residual_multiplier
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
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        if is_decode:
            hidden_states = self.moe.forward_decode(
                hidden_states, self.post_attention_layernorm
            )
        else:
            hidden_states = self.moe.forward_prefill(
                self.post_attention_layernorm(hidden_states), positions
            )
        hidden_states = residual + hidden_states * self.residual_multiplier

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding) + MODEL-SPECIFIC (embedding multiplier)
# =============================================================================


class GraniteMoeSharedModel(nn.Module):
    """GraniteMoeShared transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → scatter → layers → all-gather. <<<
    """

    def __init__(self, config: GraniteMoeSharedConfig):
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

        self.layers = nn.ModuleList(
            [
                GraniteMoeSharedDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = GraniteMoeSharedRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = GraniteMoeSharedRotaryEmbedding(config)
        self.embedding_multiplier = config.embedding_multiplier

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

        # >>> PARALLELISM: scatter_tokens reduce-scatters to the SP layout <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        # <-- MODEL-SPECIFIC: embedding multiplier
        hidden_states = hidden_states * self.embedding_multiplier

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
# Mixed: PARALLELISM (padded column-parallel LM head) +
#        MODEL-SPECIFIC (tied embedding, logits scaling, weight mappings)
# =============================================================================


class GraniteMoeSharedForCausalLM(nn.Module):
    """GraniteMoeShared model with a tied, padded LM head.

    >>> PARALLELISM: Column-parallel LM head. Each rank holds
    ``ceil(vocab / tp)`` rows. The padded rows get the minimum logit. <<<
    <-- MODEL-SPECIFIC: logits are divided by ``logits_scaling``.
    """

    def __init__(self, config: GraniteMoeSharedConfig):
        super().__init__()
        self.config = config
        self.model = GraniteMoeSharedModel(config)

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

        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = self.model.embed_tokens.vocab_size_per_rank
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size
        self.logits_scaling = config.logits_scaling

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

    def _mask_padded_vocab(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Set the logits of the padded vocabulary rows to the minimum value.

        The column offset comes from the runtime rank tensor, so all ranks
        trace one graph.
        """
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if rank is None:
            rank = getattr(self.tp_group, "rank_in_group_tensor", None)
        columns = torch.arange(
            self.vocab_size_per_rank, device=logits.device, dtype=torch.int64
        )
        if rank is not None and self.world_size > 1:
            columns = (
                columns
                + rank.to(device=logits.device, dtype=torch.int64).reshape(())
                * self.vocab_size_per_rank
            )
        return logits.masked_fill(
            columns >= self.vocab_size, torch.finfo(logits.dtype).min
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                "GraniteMoeShared on Neuron supports token IDs only. "
                "Send a text prompt, not prompt embeddings."
            )
        if logit_mask is not None:
            raise NotImplementedError(
                "GraniteMoeShared on Neuron does not support structured outputs. "
                "Set enable_structured_outputs=false."
            )
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "GraniteMoeShared on Neuron does not support speculative decoding. "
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
                f"Prompt length ({T}) must be larger than and divide by the "
                f"TP degree ({self.world_size}) for SP. Use a prefill bucket "
                f"that divides by {self.world_size}."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        # One-token decode is row-aligned by construction. Skip the gather.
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

        # <-- MODEL-SPECIFIC: logits are divided by logits_scaling
        logits = self.lm_head(hidden_states_for_logits) / self.logits_scaling

        # ── No on-device sampling: return the full-vocab logits ───────────
        if self.on_device_sampling_config is None:
            return logits[:, : self.vocab_size]

        logits = self._mask_padded_vocab(logits, rank)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=None, tp_rank=rank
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
        config = GraniteMoeSharedConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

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
                raise KeyError(f"KV cache for layer {layer_name} is not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter name to checkpoint key(s)."""
        mappings: dict[str, str | list[str]] = {}

        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        # <-- MODEL-SPECIFIC: Tied embeddings — load lm_head from embed_tokens
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = "lm_head.weight"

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
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            # <-- MODEL-SPECIFIC: routed experts
            mappings[f"{prefix}.moe.router_weight"] = (
                f"{prefix}.block_sparse_moe.router.layer.weight"
            )
            mappings[f"{prefix}.moe.gate_up_proj_weight"] = (
                f"{prefix}.block_sparse_moe.input_linear.weight"
            )
            mappings[f"{prefix}.moe.down_proj_weight"] = (
                f"{prefix}.block_sparse_moe.output_linear.weight"
            )

            # <-- MODEL-SPECIFIC: shared expert (gate and up share one key)
            mappings[f"{prefix}.moe.shared_gate_proj_weight"] = (
                f"{prefix}.shared_mlp.input_linear.weight"
            )
            mappings[f"{prefix}.moe.shared_up_proj_weight"] = (
                f"{prefix}.shared_mlp.input_linear.weight"
            )
            mappings[f"{prefix}.moe.shared_down_proj_weight"] = (
                f"{prefix}.shared_mlp.output_linear.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the GraniteMoeShared HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        The checkpoint stores float32 weights. Cast them to the serving dtype.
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

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading used during CPU compile.

        This model has no scale-derived compile-time constants, so tracing
        needs no weights. Index the checkpoint only.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
