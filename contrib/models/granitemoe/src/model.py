# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GraniteMoe BF16 implementation for the native Neuron backend
============================================================

Implementation of GraniteMoe (for example ``ibm-granite/granite-3.0-1b-a400m-base``).
The attention and the backbone follow the structure of the BF16 Llama model
in ``vllm_neuron/model/llama3/model.py``. The MoE block follows the BF16
GPT-OSS model in ``vllm_neuron/model/gpt_oss/`` (TP-only experts, no biases),
with SiLU experts.

Supported parallelism: TP, with sequence parallelism (SP) in prefill. EP and DP
are not supported.

Differences from Llama:
  - The embedding output is multiplied by ``embedding_multiplier``.
  - The softmax scale is ``attention_multiplier``.
  - Each residual branch is multiplied by ``residual_multiplier``.
  - The feed-forward block is a sparse MoE: top-k on the router logits, then a
    softmax over the top-k values.
  - The logits are divided by ``logits_scaling``.
  - The LM head is tied to the embedding.

Annotation guide:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    GraniteMoe-specific code.

Parallelism sharding:
  Attention: Q/K/V heads sharded across TP ranks (KV replication when needed).
  MoE:       All experts on all ranks. The expert intermediate dim is sharded.
  Prefill:   SP layout between blocks (all-gather before, reduce-scatter after).
  Decode:    Replicated tokens, all-reduce after each block.

Kernel routing:
  Prefill attention: NF.qkv_proj -> NF.flash_attention / NF.segmented_attention
                     -> NF.o_proj
  Decode attention:  NF.attention_decode (fused QKV, RoPE, cache update, O proj)
  Prefill MoE:       src/router.py (router_topk kernel) -> NF.build_blockwise_mapping
                     -> NF.moe_cte
  Decode MoE:        GraniteMoeRMSNorm -> src/router.py (router_topk kernel)
                     -> NF.moe_tkg
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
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
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GraniteMoeConfig
from .router import topk_softmax_router
from .weight_loaders import expert_down_weight_loader, expert_gate_up_weight_loader

# Use all-expert mode in moe_tkg when T * top_k / E reaches this value. This is
# the same threshold as the GPT-OSS model.
DEFAULT_SELECTIVE_LOADING_THRESHOLD = 1.0

# Token block size of the blockwise prefill MoE mapping (moe_cte shard_on_block).
MOE_PREFILL_BLOCK_SIZE = 256


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: GraniteMoeRMSNorm is a standard RMSNorm (no bias)
# =============================================================================


class GraniteMoeRMSNorm(nn.Module):
    """RMS Normalization without bias."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: HF GraniteMoeRMSNorm order. Calculate the variance
        # in FP32, cast to the input dtype, then multiply by the weight.
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding (standard RoPE, no scaling)
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: rotate_half style RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q [Nh, T, Dh] and k [Nkv, T, Dh] with cos/sin [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class GraniteMoeRotaryEmbedding(nn.Module):
    """Standard RoPE. GraniteMoe uses ``rope_theta`` and no RoPE scaling."""

    def __init__(self, config: GraniteMoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, both with the shape [T, head_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        inv_freq_expanded = inv_freq[:, None].float()
        positions_expanded = position_ids[None, :].float()
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class GraniteMoeAttention(nn.Module):
    """GQA attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused attention_decode kernel, then TP all-reduce

    <-- MODEL-SPECIFIC:
    - The softmax scale is ``attention_multiplier`` (not ``head_dim ** -0.5``)
    - No attention bias, no sinks, no sliding window
    """

    def __init__(self, config: GraniteMoeConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding calculation <<<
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
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Fuse separate Q/K/V and shard the heads. <<<"""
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
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj -> RoPE -> KV cache write -> attention -> O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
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

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # paged_slot_indices sends a padding slot (-1) to the null block.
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

        # Segmented prefill reads the earlier tokens of the prompt from the
        # paged cache. Without it, the step attends to its own tokens only (the
        # factory refuses a configuration where a prompt can prefill in more
        # than one step without segmented prefill).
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
            )  # [Nh, Dh, T]
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dh, T]
                k.transpose(1, 2),  # [Nh, Dh, T]
                v,  # [Nh, T, Dh]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused attention_decode kernel with the in-kernel cache update.

        The KV mapping is the one of the BF16 Llama decoder of the plugin: the
        cache keeps its 4D ``[num_blocks, kv_heads, block_len, d_head]`` layout,
        and vLLM's shared 2D block table and ``[B, S]`` slots go to
        ``NF.attention_decode``, which builds the per-head forms of the kernel
        when a rank holds more than one KV head. The mask is built for the
        folded KV-head layout of the kernel (``kv_heads``). The kernel skips a
        padding slot (-1, out of range after the uint32 cast), and the PyTorch
        path sends it to an unused cache slot.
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
        X = hidden_states.view(B, S_decode, hidden)

        # Kernel RoPE format: [T, Hd] -> [Hd/2, B, S]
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
        output = NF.attention_decode(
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
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after the decode kernel <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Sparse MoE block
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (top-k then softmax routing, SiLU gated experts)
# =============================================================================


class GraniteMoeMoE(nn.Module):
    """Sparse MoE block with the pre-MoE RMSNorm.

    >>> PARALLELISM: TP-only experts <<<
    - All experts on all ranks. The expert intermediate dim is TP-sharded.
    - Router weights are replicated.
    - Prefill: router on the SP slice -> all-gather -> moe_cte -> reduce-scatter
    - Decode: router -> moe_tkg -> all-reduce

    <-- MODEL-SPECIFIC:
    - The router takes the top-k logits, then applies softmax to them.
      This is the HF ``GraniteMoeTopKGating`` order.
    - Expert MLP: ``silu(x @ W_gate) * (x @ W_up) @ W_down``. No biases.
    - Expert outputs are weighted by the affinities (POST_SCALE).
    """

    def __init__(self, config: GraniteMoeConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.num_experts = config.num_local_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.rms_norm_eps = config.rms_norm_eps
        self.block_size = MOE_PREFILL_BLOCK_SIZE

        if self.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) does not divide "
                f"by the TP degree ({self.world_size}). Use a TP degree that "
                f"divides {self.intermediate_size}."
            )

        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size

        # <-- MODEL-SPECIFIC: Pre-MoE RMSNorm, in torch for prefill and decode.
        self.post_attention_layernorm = GraniteMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # >>> PARALLELISM: Router weights replicated on all ranks <<<
        # <-- MODEL-SPECIFIC: Keep the router weight in FP32, the dtype of the
        # checkpoint. The top-8 of 32 experts has close logits, and BF16
        # rounding of the weight can select a different expert.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32)
        )

        # gate_up: [E, H, 2 * I_tp]. The first I_tp columns are the gate.
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        # down: [E, I_tp, H]
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_weight_loader(self.intermediate_size, self.world_size),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_weight_loader(self.intermediate_size, self.world_size),
        )

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_experts, self.hidden_size, 2, self.intermediate_size_per_rank
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_decode: bool,
    ) -> torch.Tensor:
        """Run the MoE block.

        In prefill, ``hidden_states`` is the SP slice before the RMSNorm. In
        decode, it is the full token set before the RMSNorm.
        """
        if is_decode:
            return self.forward_decode(hidden_states)
        return self.forward_prefill(hidden_states, positions)

    def _route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense affinities [T, E] (FP32) and the top-k indices [T, K].

        Prefill and decode use this same router (``src/router.py``): the
        router_topk NKI kernel when it can run, the PyTorch path otherwise. The
        router logits, the top-k and the softmax are in FP32. The kernel also
        writes the top-k indices, so no second top-k is needed.
        """
        return topk_softmax_router(
            hidden_states, self.router_weight.T, self.num_experts_per_token
        )

    def _experts_torch(
        self, hidden_states: torch.Tensor, expert_affinities: torch.Tensor
    ) -> torch.Tensor:
        """PyTorch decode experts of CPU mode, where moe_tkg cannot run.

        ``NF.moe_tkg`` has no PyTorch path. This function runs every expert on
        every token and weights the outputs with the dense affinities, which
        are zero for the experts that a token did not select. It accumulates
        in FP32, as the kernel does.
        """
        x = hidden_states.to(torch.float32)
        gate_up = torch.einsum(
            "th,ehj->etj", x, self.gate_up_proj_weight.to(torch.float32)
        )
        gate, up = gate_up.split(self.intermediate_size_per_rank, dim=-1)
        expert_out = torch.einsum(
            "eti,eih->eth", F.silu(gate) * up, self.down_proj_weight.to(torch.float32)
        )
        output = torch.einsum("te,eth->th", expert_affinities, expert_out)
        return output.to(hidden_states.dtype)

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: torch RMSNorm, the router, then the moe_tkg expert kernel."""
        hidden_states = self.post_attention_layernorm(hidden_states)
        expert_affinities, expert_index = self._route(hidden_states)

        if not can_run_kernel(hidden_states):
            output = self._experts_torch(hidden_states, expert_affinities)
        else:
            total_tokens = hidden_states.shape[0]
            perc_experts_loaded = (
                total_tokens * self.num_experts_per_token / self.num_experts
            )
            use_all_experts = perc_experts_loaded >= DEFAULT_SELECTIVE_LOADING_THRESHOLD
            rank_id = None
            if use_all_experts:
                # No EP: every rank holds expert block 0. The value is the same
                # on all ranks, so all ranks trace one graph.
                rank_id = torch.zeros(
                    (1, 1), dtype=torch.int32, device=self.gate_up_proj_weight.device
                )
            output = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self._gate_up_4d(),
                expert_down_weights=self.down_proj_weight,
                expert_affinities=expert_affinities,
                expert_index=expert_index,
                is_all_expert=use_all_experts,
                rank_id=rank_id,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                # <-- MODEL-SPECIFIC: silu(gate) * up
                activation_fn=ActFnType.SiLU,
                # Keep output_dtype=None. The kernel then uses the BF16 input
                # dtype.
            )

        # >>> PARALLELISM: Sum the partial expert outputs of the TP ranks <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)

        return output

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Prefill: router -> blockwise mapping -> moe_cte kernel."""
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Router on the SP slice: [T/ws, H] -> [T/ws, E]
        expert_affinities, _ = self._route(hidden_states)

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # Padding mask from positions (True = real token, False = padding).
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
            num_experts_per_token=self.num_experts_per_token,
            block_size=self.block_size,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=self._gate_up_4d(),
            down_proj_weight=self.down_proj_weight,
            gate_and_up_proj_bias=None,
            down_proj_bias=None,
            # <-- MODEL-SPECIFIC: silu(gate) * up
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Sum the partial outputs and return to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class GraniteMoeDecoderLayer(nn.Module):
    """Single GraniteMoe decoder layer.

    Architecture (MODEL-SPECIFIC):
        h = h + residual_multiplier * attn(input_layernorm(h))
        h = h + residual_multiplier * moe(post_attention_layernorm(h))

    The MoE block owns ``post_attention_layernorm``, so that both phases use
    the same checkpoint key map.
    """

    def __init__(self, config: GraniteMoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = GraniteMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = GraniteMoeAttention(config, layer_idx=layer_idx)
        self.mlp = GraniteMoeMoE(config)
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
        # <-- MODEL-SPECIFIC: scaled residual add
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.mlp(hidden_states, positions, is_decode=is_decode)
        hidden_states = residual + hidden_states * self.residual_multiplier

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class GraniteMoeModel(nn.Module):
    """GraniteMoe transformer backbone.

    >>> PARALLELISM: SP in prefill <<<
    The embedding scatters the tokens across the TP ranks. After the last
    layer, an all-gather gives the full sequence.
    """

    def __init__(self, config: GraniteMoeConfig):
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
        self.embedding_multiplier = config.embedding_multiplier

        self.layers = nn.ModuleList(
            [
                GraniteMoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GraniteMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = GraniteMoeRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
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

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        # <-- MODEL-SPECIFIC: scaled embedding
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

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class GraniteMoeForCausalLM(nn.Module):
    """GraniteMoe model with the language modeling head.

    <-- MODEL-SPECIFIC: tied embeddings, and the logits are divided by
    ``logits_scaling`` before sampling and before the logits gather.
    """

    def __init__(self, config: GraniteMoeConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.logits_scaling = config.logits_scaling

        # The LM head shards the vocabulary without padding.
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) does not divide by the TP "
                f"degree ({self.world_size}). Use a TP degree that divides "
                f"{config.vocab_size}."
            )

        self.model = GraniteMoeModel(config)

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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "GraniteMoe does not support inputs_embeds. Give input_ids."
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
                f"The prefill token count ({T}) must be larger than the TP "
                f"degree ({self.world_size}) and divide by it for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        # <-- MODEL-SPECIFIC: Granite logits scaling
        logits = self.lm_head(hidden_states_for_logits) / self.logits_scaling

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

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = GraniteMoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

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
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    f"Allocate the KV cache before the forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the model parameter -> HF checkpoint key mappings."""
        mappings: dict[str, str | list[str]] = {}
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
            # <-- MODEL-SPECIFIC: The MoE block owns the pre-MoE norm.
            mappings[f"{prefix}.mlp.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
            mappings[f"{prefix}.mlp.router_weight"] = (
                f"{prefix}.block_sparse_moe.router.layer.weight"
            )
            mappings[f"{prefix}.mlp.gate_up_proj_weight"] = (
                f"{prefix}.block_sparse_moe.input_linear.weight"
            )
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.block_sparse_moe.output_linear.weight"
            )

        mappings["model.norm.weight"] = "model.norm.weight"
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        # <-- MODEL-SPECIFIC: Tied embeddings. lm_head loads the embedding key.
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = "lm_head.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the weights. Cast each tensor to its parameter dtype."""
        mappings = self.get_weight_mappings()

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        rank_sharded = cast_to_param_dtypes(self, rank_sharded)
        self.load_state_dict(rank_sharded, strict=False, assign=True)


def cast_to_param_dtypes(
    module: nn.Module, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Cast each loaded tensor to the dtype of its parameter.

    The checkpoint is FP32. Most parameters are bfloat16, but the router
    weights stay FP32.

    Example:
        >>> m = nn.Linear(2, 2).to(torch.bfloat16)
        >>> cast_to_param_dtypes(m, {"weight": torch.zeros(2, 2)})["weight"].dtype
        torch.bfloat16
    """
    params = dict(module.named_parameters(remove_duplicate=False))
    return {
        name: tensor.to(params[name].dtype) if name in params else tensor
        for name, tensor in state_dict.items()
    }
