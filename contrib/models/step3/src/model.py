# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Step3 BF16 Implementation (text model)
======================================

The Step3 language model of ``stepfun-ai/step3`` for the Neuron backend.

Step3 has these differences from Llama:
  - Attention uses one KV head (MQA) and a factored query:
    ``q = wq(inter_norm(q_proj(x)))``. ``head_dim`` is 256.
  - Layers in ``moe_layers_enum`` use a softmax top-k MoE (no renormalization)
    plus a shared expert. The other layers use a dense SwiGLU MLP.
  - The vocabulary (128815) does not divide by the TP degree. The LM head is
    padded, and the pad columns are masked.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Step3-specific.

PARALLELISM SHARDING (world = TP degree):
  Attention: query heads sharded over the world. The TP degree must divide
             the head count (64 heads: TP 64 gives 1 head per rank).
             q_proj, inter_norm, k_proj and v_proj are replicated (1 KV head).
  Dense MLP and shared expert: intermediate dim sharded over the world.
  MoE:       with EP, experts are sharded over the EP group and the expert
             intermediate dim over the EP-TP group. Without EP, all experts
             are on each rank and the intermediate dim is sharded over the
             world. Each (ep_rank, ep_tp_rank) pair holds one unique slice, so
             one world reduction sums each expert slice one time.
  Prefill:   sequence parallel (SP). All-gather before a block and
             reduce-scatter after it.
  Decode:    all-reduce after each block.

The attention kernels support head_dim <= 128 only. Prefill uses the torch
fallback in NF.flash_attention / NF.segmented_attention. Decode uses a torch
attention over the paged KV cache.
"""

import math

import torch
import torch.nn.functional as F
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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Step3Config


def _replicated_transposed_loader(in_dim: int) -> SafetensorsWeightLoader:
    """Load a full [out, in] checkpoint weight as a replicated [in, out] parameter."""
    return sharding_weight_loader(
        shard_dim=0, shard_size=in_dim, num_shards=1, is_storage_transposed=True
    )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF Step3 normalizes in fp32, casts back, then applies
# the weight in the input dtype.
# =============================================================================


class Step3RMSNorm(nn.Module):
    """RMS normalization that matches ``Step3vRMSNorm``."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return x.to(hidden_states.dtype) * self.weight


# =============================================================================
# Section 2: Rotary Position Embedding (default RoPE, rotate_half)
# =============================================================================


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class Step3RotaryEmbedding(nn.Module):
    """Default RoPE. Compute in fp32, then cast to the hidden dtype."""

    def __init__(self, config: Step3Config):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, both with shape [T, head_dim]."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class Step3Attention(nn.Module):
    """Step3 MQA attention with a factored query projection.

    >>> PARALLELISM: TP <<<
    - Query heads are sharded over the world. The TP degree must divide the
      head count.
    - q_proj, inter_norm, k_proj and v_proj are replicated on each rank.
    - Prefill: all-gather -> attention -> o_proj -> reduce-scatter.
    - Decode: attention -> o_proj -> all-reduce.

    <-- MODEL-SPECIFIC:
    - q = wq(inter_norm(q_proj(x))), one KV head, head_dim 256, no bias.
    """

    def __init__(self, config: Step3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.share_q_dim = config.share_q_dim
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"The TP degree {self.world_size} does not divide the "
                f"{self.num_attention_heads} attention heads. Use a TP degree "
                f"that divides the head count."
            )
        self.num_heads_per_rank = self.num_attention_heads // self.world_size
        # The one KV head is replicated on every rank.
        self.num_key_value_heads_per_rank = self.num_key_value_heads
        q_out = self.num_heads_per_rank * self.head_dim

        # Weights are stored as [in, out].
        self.q_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.share_q_dim, dtype=self.dtype)
        )
        self.inter_norm = Step3RMSNorm(
            self.share_q_dim, config.rms_norm_eps, self.dtype
        )
        self.wq_weight = nn.Parameter(
            torch.empty(self.share_q_dim, q_out, dtype=self.dtype)
        )
        self.k_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.head_dim, dtype=self.dtype)
        )
        self.v_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.head_dim, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_out, self.hidden_size, dtype=self.dtype)
        )

        # KV caches are bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Shard wq and o_proj by head. Replicate the rest. <<<"""
        q_out = self.num_heads_per_rank * self.head_dim
        set_weight_loader(
            self.q_proj_weight, _replicated_transposed_loader(self.hidden_size)
        )
        set_weight_loader(
            self.k_proj_weight, _replicated_transposed_loader(self.hidden_size)
        )
        set_weight_loader(
            self.v_proj_weight, _replicated_transposed_loader(self.hidden_size)
        )
        set_weight_loader(
            self.wq_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=q_out,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=q_out,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q [T, Nh, D], k [T, 1, D] and v [T, 1, D] after RoPE."""
        tokens = hidden_states.shape[0]
        # <-- MODEL-SPECIFIC: factored query with an intermediate RMSNorm
        q = self.inter_norm(hidden_states @ self.q_proj_weight)
        q = (q @ self.wq_weight).view(tokens, self.num_heads_per_rank, self.head_dim)
        k = (hidden_states @ self.k_proj_weight).view(tokens, 1, self.head_dim)
        v = (hidden_states @ self.v_proj_weight).view(tokens, 1, self.head_dim)

        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)  # [T, 1, D]
        sin = sin.unsqueeze(1)
        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)
        return q, k, v

    def _write_cache(
        self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor, block_size
    ) -> None:
        """Write k and v [T, 1, D] into the paged cache [NB, 1, BS, D]."""
        # A pad token has slot -1. paged_slot_indices sends it to the null
        # block, so that the write cannot overwrite a block of a sequence.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping.to(torch.long), block_size, self.k_cache.shape[0]
        )
        head_indices = torch.zeros_like(block_indices)
        self.k_cache.index_put_(
            (block_indices, head_indices, position_indices),
            k[:, 0, :].to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices, head_indices, position_indices),
            v[:, 0, :].to(self.v_cache.dtype),
        )

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        meta = attn_metadata[self.layer_name]
        block_size = meta["block_size"]

        q, k, v = self._qkv(hidden_states, position_embeddings)
        self._write_cache(k, v, meta["slot_mapping"], block_size)

        q = q.transpose(0, 1)  # [Nh, T, D]
        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            block_table = torch.clamp(meta["block_table_tensor"], min=0)
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, D, T]
        else:
            k = k.transpose(0, 1).repeat_interleave(self.num_heads_per_rank, dim=0)
            v = v.transpose(0, 1).repeat_interleave(self.num_heads_per_rank, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, D, T]
                k.transpose(1, 2),  # [Nh, D, T]
                v,  # [Nh, T, D]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, D, T]

        attn_output = attn_output.permute(2, 0, 1).reshape(
            tokens, self.num_heads_per_rank * self.head_dim
        )
        output = attn_output.to(self.dtype) @ self.o_proj_weight

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Torch attention over the paged cache. head_dim 256 has no kernel."""
        hidden_states = hidden_states.to(self.dtype)
        meta = attn_metadata[self.layer_name]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = torch.clamp(meta["block_table_tensor"], min=0)

        batch = block_table.shape[0]
        tokens = hidden_states.shape[0]
        s_decode = tokens // batch
        s_ctx = max_blocks_per_seq * block_size

        q, k, v = self._qkv(hidden_states, position_embeddings)
        self._write_cache(k, v, meta["slot_mapping"], block_size)

        # Gather the context: [B, MB, 1, BS, D] -> [B, S_ctx, D].
        k_ctx = self.k_cache[block_table].reshape(batch, s_ctx, self.head_dim)
        v_ctx = self.v_cache[block_table].reshape(batch, s_ctx, self.head_dim)

        pos = positions.view(batch, s_decode).to(torch.long)
        key_idx = torch.arange(s_ctx, device=hidden_states.device, dtype=torch.long)
        masked = key_idx.view(1, 1, s_ctx) > pos.unsqueeze(-1)  # [B, S, S_ctx]
        # Unused cache slots can hold any value. Set them to zero, so that a
        # zero probability does not multiply a NaN.
        max_pos = pos.max(dim=1, keepdim=True).values  # [B, 1]
        valid_kv = (key_idx.view(1, s_ctx) <= max_pos).unsqueeze(-1)  # [B, S_ctx, 1]
        v_ctx = torch.where(valid_kv, v_ctx, torch.zeros_like(v_ctx))

        q = q.view(batch, s_decode, self.num_heads_per_rank, self.head_dim)
        scores = torch.einsum("bshd,bkd->bhsk", q.float(), k_ctx.float())
        scores = scores * self.scaling
        scores = scores.masked_fill(masked.unsqueeze(1), torch.finfo(torch.float32).min)
        probs = torch.softmax(scores, dim=-1).to(self.dtype)
        attn_output = torch.einsum("bhsk,bkd->bshd", probs, v_ctx.to(self.dtype))
        attn_output = attn_output.reshape(
            tokens, self.num_heads_per_rank * self.head_dim
        )
        output = attn_output @ self.o_proj_weight

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: Dense MLP and shared expert (SwiGLU)
# =============================================================================


class Step3MLP(nn.Module):
    """SwiGLU MLP with the intermediate dim sharded over the world.

    The forward returns a partial sum. The decoder layer reduces it.
    Step3 uses this class for the dense MLP and for the MoE shared expert.
    """

    def __init__(self, config: Step3Config, intermediate_size: int):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size {intermediate_size} does not divide by "
                f"the TP degree {self.world_size}. Use a TP degree that divides it."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        hidden = config.hidden_size
        dtype = config.torch_dtype

        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(hidden, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, hidden, dtype=dtype)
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = hidden_states @ self.gate_proj_weight
        up = hidden_states @ self.up_proj_weight
        return (F.silu(gate) * up) @ self.down_proj_weight


# =============================================================================
# Section 5: MoE (softmax top-k, no renormalization)
# =============================================================================


class Step3MoE(nn.Module):
    """Step3 routed experts.

    >>> PARALLELISM: EP + TP <<<
    - With EP: each EP rank holds ``E / ep_degree`` experts. The expert
      intermediate dim is sharded over the EP-TP group.
    - Without EP: each rank holds all experts. The intermediate dim is sharded
      over the world.
    - The forward returns a partial sum. The decoder layer reduces it.

    <-- MODEL-SPECIFIC:
    - router: softmax in fp32 over all experts, top-k, no renormalization,
      then a cast to the hidden dtype.
    - expert: down(silu(gate(x)) * up(x)) * routing_weight.
    """

    def __init__(self, config: Step3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.dtype = config.torch_dtype
        intermediate = config.moe_intermediate_size

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: EP setup <<<
        # EP is on when the engine runs with --enable-expert-parallel. Outside
        # of a vLLM engine no vLLM config is set, and EP is off.
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        ep_enabled = bool(
            vllm_config is not None
            and vllm_config.parallel_config.enable_expert_parallel
        )

        self.ep_degree = 1
        if ep_enabled:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
            )

            self.ep_degree = get_neuron_ep_degree()

        if self.ep_degree > 1:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            self.ep_rank = int(get_neuron_ep_rank())
            ep_tp_group = get_neuron_ep_tp_group()
            self.ep_tp_size = ep_tp_group.world_size
            self.ep_tp_rank = ep_tp_group.rank_in_group
        else:
            self.ep_rank = 0
            self.ep_tp_size = self.world_size
            self.ep_tp_rank = self.tp_group.rank_in_group

        if self.ep_degree * self.ep_tp_size != self.world_size:
            raise ValueError(
                f"EP degree {self.ep_degree} times EP-TP size {self.ep_tp_size} "
                f"is not equal to the TP degree {self.world_size}. Set ep_degree "
                f"to a divisor of the TP degree."
            )
        if self.num_experts % self.ep_degree != 0:
            raise ValueError(
                f"Expert count {self.num_experts} does not divide by the EP degree "
                f"{self.ep_degree}. Use an EP degree that divides it."
            )
        if intermediate % self.ep_tp_size != 0:
            raise ValueError(
                f"MoE intermediate size {intermediate} does not divide by the "
                f"EP-TP size {self.ep_tp_size}. Change ep_degree or the TP degree."
            )

        self.num_local_experts = self.num_experts // self.ep_degree
        self.intermediate_per_rank = intermediate // self.ep_tp_size
        n_local = self.num_local_experts
        hidden = self.hidden_size
        inter = self.intermediate_per_rank

        # Router weight is replicated and stored as [H, E].
        self.router_weight = nn.Parameter(
            torch.empty(hidden, self.num_experts, dtype=self.dtype)
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(n_local, hidden, inter, dtype=self.dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(n_local, hidden, inter, dtype=self.dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(n_local, inter, hidden, dtype=self.dtype)
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Select the local experts and intermediate slice. <<<

        The checkpoint stores MoELinear weights as [E, out, in]. The loaders
        use the EP rank and the EP-TP rank of this process, not the TP rank.
        """
        lo = self.ep_rank * self.num_local_experts
        hi = lo + self.num_local_experts
        i0 = self.ep_tp_rank * self.intermediate_per_rank
        i1 = i0 + self.intermediate_per_rank

        def gate_up_transform(slices, rank):
            # [E, I, H] -> [L, I_local, H] -> [L, H, I_local]
            return slices[0][lo:hi, i0:i1, :].transpose(1, 2)

        def down_transform(slices, rank):
            # [E, H, I] -> [L, H, I_local] -> [L, I_local, H]
            return slices[0][lo:hi, :, i0:i1].transpose(1, 2)

        set_weight_loader(
            self.router_weight, _replicated_transposed_loader(self.hidden_size)
        )
        set_weight_loader(
            self.gate_proj_weight, SafetensorsWeightLoader(transform=gate_up_transform)
        )
        set_weight_loader(
            self.up_proj_weight, SafetensorsWeightLoader(transform=gate_up_transform)
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_transform)
        )

    def route(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the dense routing weights [T, E] in the hidden dtype."""
        # <-- MODEL-SPECIFIC: Step3 router
        router_logits = hidden_states @ self.router_weight
        probs = torch.softmax(router_logits.float(), dim=-1)
        top_values, top_indices = torch.topk(probs, self.top_k, dim=-1)
        dense = torch.zeros_like(probs).scatter(1, top_indices, top_values)
        return dense.to(hidden_states.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dense = self.route(hidden_states)  # [T, E]

        # >>> PARALLELISM: Keep the local expert columns <<<
        if self.ep_degree > 1:
            # SPMD: take the expert offset from the stamped EP rank tensor, so
            # that all ranks trace one graph.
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
            weights = NF.get_local_expert_affinities(dense, local_expert_indices)
        else:
            weights = dense  # [T, L]

        # Dense expert compute over the local experts. A token that does not
        # select an expert has a zero weight for that expert.
        gate = torch.einsum("th,lhi->lti", hidden_states, self.gate_proj_weight)
        up = torch.einsum("th,lhi->lti", hidden_states, self.up_proj_weight)
        act = F.silu(gate) * up
        expert_out = torch.einsum("lti,lih->lth", act, self.down_proj_weight)
        out = (expert_out.float() * weights.t().float().unsqueeze(-1)).sum(0)
        return out.to(hidden_states.dtype)


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class Step3DecoderLayer(nn.Module):
    """Pre-norm decoder layer: attention, then a dense MLP or MoE + shared expert.

    >>> PARALLELISM: The feed-forward block does one all-gather (prefill) and
    one reduction for the sum of the routed experts and the shared expert. <<<
    """

    def __init__(self, config: Step3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.input_layernorm = Step3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Step3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Step3Attention(config, layer_idx)

        self.use_moe = config.is_moe_layer(layer_idx)
        if self.use_moe:
            self.moe = Step3MoE(config)
            self.share_expert = Step3MLP(config, config.share_expert_dim)
        else:
            self.mlp = Step3MLP(config, config.intermediate_size)

    def _feed_forward(self, hidden_states: torch.Tensor, is_prefill: bool):
        # >>> PARALLELISM: All-gather from SP <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        if self.use_moe:
            output = self.moe(hidden_states) + self.share_expert(hidden_states)
        else:
            output = self.mlp(hidden_states)

        # >>> PARALLELISM: Sum the partial results <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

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
        hidden_states = self._feed_forward(hidden_states, is_prefill)
        return residual + hidden_states


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class Step3Model(nn.Module):
    """Step3 text backbone with SP for prefill."""

    def __init__(self, config: Step3Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding. It pads the last shard. <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [Step3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Step3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Step3RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        # RoPE needs the positions of all tokens, because attention gathers
        # the full sequence.
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class Step3ForCausalLM(nn.Module):
    """Step3 text model with a padded, column-parallel LM head."""

    def __init__(self, config: Step3Config):
        super().__init__()
        self.config = config
        self.model = Step3Model(config)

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

        # <-- MODEL-SPECIFIC: 128815 does not divide by the TP degree. Pad the
        # LM head to a multiple of the TP degree. The pad rows load as zeros.
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size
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
        """Set the pad vocab columns of the local logit shard to the minimum value."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if rank is None:
            from vllm_neuron.parallel.neuron_parallel_state import (
                try_get_rank_in_group_tensor,
            )

            rank = try_get_rank_in_group_tensor(self.tp_group)
        if rank is None:
            rank = torch.tensor([self.rank], dtype=torch.int32, device=logits.device)
        cols = (
            torch.arange(
                self.vocab_size_per_rank, device=logits.device, dtype=torch.int64
            )
            + rank.to(torch.int64).view(-1)[:1] * self.vocab_size_per_rank
        )
        pad = (cols >= self.vocab_size).view(1, -1)
        return logits.masked_fill(pad, torch.finfo(logits.dtype).min)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Step3 on Neuron does not support inputs_embeds. Send token IDs."
            )

        positions = positions.to(torch.int32)
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} is not valid for sequence parallelism. It "
                f"must be larger than and divisible by the TP degree "
                f"{self.world_size}. Use prefill buckets that are multiples of "
                f"{self.world_size}."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            # gather_output=True gives the padded full vocab.
            return logits[:, : self.vocab_size]

        logits = self._mask_pad_columns(logits, rank)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)[
                :, : self.vocab_size
            ]

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Step3Config.from_configs(hf_config, neuron_config)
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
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

    def checkpoint_mappings(self) -> dict[str, str]:
        """Return the parameter name -> checkpoint key map for renamed parameters.

        A parameter that is not in the map uses its own name as the key.
        The map refers to text keys only, so the loader ignores the vision keys.
        """
        mappings: dict[str, str] = {}
        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "wq"):
                mappings[f"{prefix}.self_attn.{name}_weight"] = (
                    f"{prefix}.self_attn.{name}.weight"
                )
            if layer.use_moe:
                mappings[f"{prefix}.moe.router_weight"] = f"{prefix}.moe.gate.weight"
                for name in ("gate_proj", "up_proj", "down_proj"):
                    mappings[f"{prefix}.moe.{name}_weight"] = (
                        f"{prefix}.moe.{name}.weight"
                    )
                    mappings[f"{prefix}.share_expert.{name}_weight"] = (
                        f"{prefix}.share_expert.{name}.weight"
                    )
            else:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    mappings[f"{prefix}.mlp.{name}_weight"] = (
                        f"{prefix}.mlp.{name}.weight"
                    )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text weights from the checkpoint. Each loader shards its tensor."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
