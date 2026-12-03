# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ERNIE 4.5 VL MoE text decoder (BF16) for the Neuron native route.

This module is the language model of ``Ernie4_5_VLMoeForConditionalGeneration``
(for example ``baidu/ERNIE-4.5-VL-28B-A3B-Thinking``: 28 layers, GQA with 20 Q
heads and 4 KV heads, head dim 128, layer 0 dense, layers 1-27 MoE with 64 text
and 64 vision experts, top-6 routing, two shared experts, tied embeddings). The
vision encoder and the resampler are not in this module. Each MoE layer still
loads its vision experts and its vision router, and a token with the id
``im_patch_id`` goes to the vision experts, as in the HF model. A text prompt
has no such token.

Tensor-parallel layout (one TP group of ``world_size`` ranks):

- Attention is replicated. Each rank computes all 20 Q heads and keeps all 4
  KV heads in its KV cache, so attention needs no collective.
- The dense MLP and the shared experts shard the intermediate dim.
- The routed experts are split between the ranks. When ``world_size`` divides
  the expert count, each rank holds ``num_experts / world_size`` whole experts
  of each modality. When ``world_size`` is a multiple of the expert count,
  ``world_size / num_experts`` ranks share one expert, and each holds a slice
  of its intermediate dim. Each rank runs its local experts on all tokens and
  scales the result by the routing weight of that expert, which is zero for a
  token that did not select it.
- The dense, shared and routed partial sums of a layer add in one all-reduce.
- The embedding and the LM head (tied) shard the vocabulary.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler

import vllm_neuron.nn as neuron_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

from .config import Ernie4_5_VLMoeConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: RMS Normalization
# RMSNorm without bias or mean subtraction.
# =============================================================================


class Ernie4_5_VLMoeRMSNorm(nn.Module):
    """RMS Normalization."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states, self.weight.shape, self.weight, self.variance_epsilon
        )


# =============================================================================
# Section 2: Rotary Position Embedding
# ERNIE rotates interleaved pairs (2i, 2i+1). The weight loader permutes the Q
# and K rows of each head to [0, 2, ..., 1, 3, ...]. After the permutation, the
# pair (2i, 2i+1) is at (i, i + head_dim/2), so the rotate-half kernels give the
# same result. The permutation is the same for Q and K, so the attention scores
# do not change.
#
# ERNIE uses 3D RoPE (mrope_section [22, 22, 20]) for multimodal positions. For
# a text token the t, h and w positions are equal, and 3D RoPE is then equal to
# 1D RoPE with the same frequencies in the same order.
# =============================================================================


def interleaved_to_half_permutation(head_dim: int) -> torch.Tensor:
    """Return the row order that changes interleaved RoPE pairs to halves.

    Example:
        >>> interleaved_to_half_permutation(4).tolist()
        [0, 2, 1, 3]
    """
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)]).to(
        torch.long
    )


def permute_rope_rows(weight: torch.Tensor, num_heads: int, head_dim: int):
    """Permute the output rows of a [num_heads * head_dim, H] Q or K weight."""
    perm = interleaved_to_half_permutation(head_dim)
    w = weight.reshape(num_heads, head_dim, -1)
    return w[:, perm, :].reshape(num_heads * head_dim, -1)


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """rotate_half RoPE on the permuted head layout."""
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
    """Apply RoPE. q: [Nh, T, Dh], k: [Nkv, T, Dh], cos/sin: [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class Ernie4_5_VLMoeRotaryEmbedding(nn.Module):
    """RoPE without scaling. Returns cos/sin of shape [T, head_dim]."""

    def __init__(self, config: Ernie4_5_VLMoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
# Section 3: Attention (replicated on each TP rank)
# =============================================================================


def replicated_qkv_loader(
    num_heads: int, num_kv_heads: int, head_dim: int
) -> SafetensorsWeightLoader:
    """Fuse full Q, K, V into a [H, (Nh + 2 * Nkv) * Dh] weight.

    The Q and K rows of each head are permuted for the interleaved RoPE.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "replicated_qkv_loader needs the q, k and v keys"
        q = permute_rope_rows(slices[0][:], num_heads, head_dim)
        k = permute_rope_rows(slices[1][:], num_kv_heads, head_dim)
        v = slices[2][:]
        return torch.cat([q, k, v], dim=0).transpose(0, 1)

    return SafetensorsWeightLoader(transform=transform)


def transposed_loader() -> SafetensorsWeightLoader:
    """Load a full 2D checkpoint weight and transpose it."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].transpose(0, 1)
    )


class Ernie4_5_VLMoeAttention(nn.Module):
    """GQA attention, replicated on each TP rank.

    - Each rank holds all Q/K/V/O weights and all KV heads.
    - Each rank gets all tokens (no sequence parallelism).
    - The output is complete on each rank, so attention has no collective.
    - No bias, no QK norm, no attention sinks, no sliding window.
    """

    def __init__(self, config: Ernie4_5_VLMoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # Each rank holds all heads.
        self.num_attention_heads_per_rank = self.num_attention_heads
        self.num_key_value_heads_per_rank = self.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        q_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        set_weight_loader(
            self.qkv_proj_weight,
            replicated_qkv_loader(
                self.num_attention_heads, self.num_key_value_heads, self.head_dim
            ),
        )
        set_weight_loader(self.o_proj_weight, transposed_loader())

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # -- Prefill path ---------------------------------------------------------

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
        tokens, _ = hidden_states.shape

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_key_value_heads, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_key_value_heads, self.head_dim).transpose(0, 1)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # -- KV cache update --------------------------------------------------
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

        nkh = self.num_key_value_heads
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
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

        # -- Attention --------------------------------------------------------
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
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        return attn_output.squeeze(0).contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """Decode with the fused attention block kernel.

        The rank holds all KV heads (GQA). ``NF.attention_decode`` takes the
        shared 2D block table: on the kernel path it builds the per-head
        table of the 4D cache itself, and the torch fallback reads the 2D
        table. The kernel does not write the cache (``update_cache=False``);
        ``scatter_new_kv`` writes the new K and V of all heads.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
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

        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )

        nkh = self.num_key_value_heads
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
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        if K_new.dim() == 3:
            # The torch fallback gives K_new [d_head, B * kv_heads, S], with
            # the batch as the outer axis. scatter_new_kv needs the kernel
            # layout [d_head, B, kv_heads, S].
            K_new = K_new.view(self.head_dim, B, nkh, S_decode)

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
        # Replicated attention: the output is complete, no all-reduce.
        return output.reshape(tokens, hidden)


# =============================================================================
# Section 4: Dense MLP / shared experts (TP intermediate sharding)
# =============================================================================


class Ernie4_5_VLMoeMLP(nn.Module):
    """SwiGLU MLP with the intermediate dim sharded across TP.

    ``forward`` returns the PARTIAL sum of this rank. The caller adds the
    partial sums with one all-reduce.
    """

    def __init__(self, config: Ernie4_5_VLMoeConfig, intermediate_size: int):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size {intermediate_size} does not divide by "
                f"TP degree {self.world_size}. Use a TP degree that divides it."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        dtype = config.torch_dtype
        H = config.hidden_size
        inter = self.intermediate_size_per_rank

        self.gate_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, H, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=inter,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )


# =============================================================================
# Section 5: Routed experts (rank-local expert slices)
# =============================================================================


def expert_layout(num_experts: int, intermediate_size: int, world_size: int):
    """Return (experts_per_rank, ranks_per_expert, local_intermediate).

    Example:
        >>> expert_layout(64, 1536, 4)
        (16, 1, 1536)
        >>> expert_layout(64, 1536, 128)
        (1, 2, 768)
    """
    if world_size >= num_experts:
        if world_size % num_experts != 0:
            raise ValueError(
                f"TP degree {world_size} is not a multiple of the expert count "
                f"{num_experts}. Use a TP degree that is a multiple of it."
            )
        ranks_per_expert = world_size // num_experts
        if intermediate_size % ranks_per_expert != 0:
            raise ValueError(
                f"Expert intermediate size {intermediate_size} does not divide "
                f"by {ranks_per_expert} ranks for each expert. Use a smaller "
                f"TP degree."
            )
        return 1, ranks_per_expert, intermediate_size // ranks_per_expert
    if num_experts % world_size != 0:
        raise ValueError(
            f"Expert count {num_experts} does not divide by TP degree "
            f"{world_size}. Use a TP degree that divides it."
        )
    return num_experts // world_size, 1, intermediate_size


def local_expert_ids(rank: int, experts_per_rank: int, ranks_per_expert: int):
    """Return the expert ids (inside one modality) that ``rank`` holds.

    Example:
        >>> local_expert_ids(5, 1, 2)
        [2]
        >>> local_expert_ids(1, 2, 1)
        [2, 3]
    """
    if ranks_per_expert > 1:
        return [rank // ranks_per_expert]
    return [rank * experts_per_rank + j for j in range(experts_per_rank)]


def expert_slice_loader(
    shard_dim: int, local_intermediate: int, ranks_per_expert: int
) -> SafetensorsWeightLoader:
    """Load the intermediate slice of one expert that this rank holds.

    The checkpoint stores gate/up as [I, H] and down as [H, I]. The parameter
    stores gate/up as [H, I_local] and down as [I_local, H].
    ``shard_dim`` is the intermediate dim in the CHECKPOINT layout.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        s = slices[0]
        part = rank % ranks_per_expert
        lo, hi = part * local_intermediate, (part + 1) * local_intermediate
        w = s[lo:hi, :] if shard_dim == 0 else s[:, lo:hi]
        return w.transpose(0, 1)

    return SafetensorsWeightLoader(transform=transform)


class Ernie4_5_VLMoeLocalExperts(nn.Module):
    """The rank-local experts of one modality (text or vision).

    Weights are stacked as gate/up [E_local, H, I_local], down [E_local, I_local, H].
    """

    def __init__(
        self,
        config: Ernie4_5_VLMoeConfig,
        num_experts: int,
        intermediate_size: int,
        ckpt_expert_offset: int,
    ):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.num_experts = num_experts
        self.ckpt_expert_offset = ckpt_expert_offset
        (
            self.experts_per_rank,
            self.ranks_per_expert,
            self.local_intermediate,
        ) = expert_layout(num_experts, intermediate_size, self.world_size)

        dtype = config.torch_dtype
        H = config.hidden_size
        self.gate_proj = nn.ParameterList()
        self.up_proj = nn.ParameterList()
        self.down_proj = nn.ParameterList()
        for _ in range(self.experts_per_rank):
            g = nn.Parameter(torch.empty(H, self.local_intermediate, dtype=dtype))
            u = nn.Parameter(torch.empty(H, self.local_intermediate, dtype=dtype))
            d = nn.Parameter(torch.empty(self.local_intermediate, H, dtype=dtype))
            gate_up_loader = expert_slice_loader(
                0, self.local_intermediate, self.ranks_per_expert
            )
            set_weight_loader(g, gate_up_loader)
            set_weight_loader(u, gate_up_loader)
            set_weight_loader(
                d,
                expert_slice_loader(1, self.local_intermediate, self.ranks_per_expert),
            )
            self.gate_proj.append(g)
            self.up_proj.append(u)
            self.down_proj.append(d)

    def checkpoint_expert_ids(self) -> list[int]:
        """Checkpoint expert indices of the local experts of this rank."""
        return [
            self.ckpt_expert_offset + e
            for e in local_expert_ids(
                self.rank, self.experts_per_rank, self.ranks_per_expert
            )
        ]

    def local_expert_id_tensor(self, rank: torch.Tensor) -> torch.Tensor:
        """Local expert ids as a tensor that comes from the rank tensor.

        The ids come from the rank tensor and not from a Python int, so all
        ranks trace the same graph.
        """
        rank = rank.to(torch.int64).reshape(1)
        if self.ranks_per_expert > 1:
            return torch.div(rank, self.ranks_per_expert, rounding_mode="floor")
        offsets = torch.arange(
            self.experts_per_rank, dtype=torch.int64, device=rank.device
        )
        return rank * self.experts_per_rank + offsets

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        """Return the partial routed output of the local experts.

        Args:
            hidden_states: [T, H]
            topk_ids: [T, K] selected expert ids of each token.
            topk_weights: [T, K] normalized routing weights (hidden dtype).
                A weight is zero for a token that this modality does not own.
            rank: [1] TP rank tensor.
        """
        expert_ids = self.local_expert_id_tensor(rank.to(hidden_states.device))
        output = None
        for j in range(self.experts_per_rank):
            # [T, K] -> [T, 1]: routing weight of local expert j.
            hit = (topk_ids == expert_ids[j]).to(topk_weights.dtype)
            weight = (hit * topk_weights).sum(dim=-1, keepdim=True)
            expert_out = NF.mlp(
                hidden_states,
                self.gate_proj[j],
                self.up_proj[j],
                self.down_proj[j],
            )
            expert_out = expert_out * weight.to(expert_out.dtype)
            output = expert_out if output is None else output + expert_out
        return output


# =============================================================================
# Section 6: MoE block (router + routed experts + shared experts)
# =============================================================================


class Ernie4_5_VLMoeRouter(nn.Module):
    """Top-k router with the aux-free correction bias.

    The math of the HF router:
      probs = softmax(x @ W) in fp32
      ids = topk(probs + bias, k)
      w = probs[ids] / clamp(sum(probs[ids]), min=norm_min)
    """

    def __init__(self, config: Ernie4_5_VLMoeConfig, num_experts: int):
        super().__init__()
        self.top_k = config.moe_k
        self.norm_min = config.moe_norm_min
        self.use_bias = config.moe_use_aux_free
        # Checkpoint layout is [H, E]. Keep fp32, as in HF.
        self.weight = nn.Parameter(
            torch.empty(config.hidden_size, num_experts, dtype=torch.float32)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: torch.Tensor):
        logits = hidden_states.float() @ self.weight.float()
        probs = torch.softmax(logits, dim=-1)
        scores = probs + self.e_score_correction_bias if self.use_bias else probs
        _, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        topk_weights = torch.gather(probs, dim=-1, index=topk_ids)
        topk_weights = topk_weights / torch.clamp(
            topk_weights.sum(dim=-1, keepdim=True), min=self.norm_min
        )
        return topk_ids, topk_weights.to(hidden_states.dtype)


def correction_bias_row_loader(row: int) -> SafetensorsWeightLoader:
    """Load row ``row`` of the [2, E] e_score_correction_bias tensor."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][row : row + 1, :].reshape(-1)
    )


class Ernie4_5_VLMoeMoE(nn.Module):
    """Modality-isolated MoE with shared experts.

    ``forward`` returns the PARTIAL sum of this rank (shared + text + vision).
    """

    def __init__(self, config: Ernie4_5_VLMoeConfig):
        super().__init__()
        self.im_patch_id = config.im_patch_id
        n_text, n_vision = config.moe_num_experts
        i_text, i_vision = config.moe_intermediate_size

        self.text_router = Ernie4_5_VLMoeRouter(config, n_text)
        self.vision_router = Ernie4_5_VLMoeRouter(config, n_vision)
        set_weight_loader(
            self.text_router.e_score_correction_bias, correction_bias_row_loader(0)
        )
        set_weight_loader(
            self.vision_router.e_score_correction_bias, correction_bias_row_loader(1)
        )

        # Checkpoint experts 0..n_text-1 are text, n_text.. are vision.
        self.text_experts = Ernie4_5_VLMoeLocalExperts(config, n_text, i_text, 0)
        self.vision_experts = Ernie4_5_VLMoeLocalExperts(
            config, n_vision, i_vision, n_text
        )
        self.shared_experts = (
            Ernie4_5_VLMoeMLP(config, config.shared_intermediate_size)
            if config.moe_num_shared_experts > 0
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        rank: torch.Tensor,
    ) -> torch.Tensor:
        # An image patch token uses the vision router and experts.
        is_vision = (input_ids == self.im_patch_id).unsqueeze(-1)  # [T, 1]
        zero = torch.zeros((), dtype=hidden_states.dtype, device=hidden_states.device)

        text_ids, text_w = self.text_router(hidden_states)
        text_w = torch.where(is_vision, zero, text_w)
        output = self.text_experts(hidden_states, text_ids, text_w, rank)

        vision_ids, vision_w = self.vision_router(hidden_states)
        vision_w = torch.where(is_vision, vision_w, zero)
        output = output + self.vision_experts(hidden_states, vision_ids, vision_w, rank)

        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)
        return output


# =============================================================================
# Section 7: Decoder layer
# =============================================================================


class Ernie4_5_VLMoeDecoderLayer(nn.Module):
    """norm -> attention -> residual -> norm -> MLP/MoE -> all-reduce -> residual."""

    def __init__(self, config: Ernie4_5_VLMoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.input_layernorm = Ernie4_5_VLMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Ernie4_5_VLMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Ernie4_5_VLMoeAttention(config, layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = Ernie4_5_VLMoeMoE(config)
        else:
            self.mlp = Ernie4_5_VLMoeMLP(config, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None,
        rank: torch.Tensor,
    ) -> torch.Tensor:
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
            hidden_states = self.mlp(hidden_states, input_ids, rank)
        else:
            hidden_states = self.mlp(hidden_states)

        # One all-reduce adds the partial MLP or MoE sums of all ranks.
        if self.world_size > 1:
            self.tp_group.all_reduce(hidden_states)
        return residual + hidden_states


# =============================================================================
# Section 8: Backbone
# =============================================================================


class Ernie4_5_VLMoeModel(nn.Module):
    """ERNIE text backbone. All ranks process all tokens (no SP)."""

    def __init__(self, config: Ernie4_5_VLMoeConfig):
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
                Ernie4_5_VLMoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Ernie4_5_VLMoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Ernie4_5_VLMoeRotaryEmbedding(config)

    def _rank_tensor(self, rank: torch.Tensor | None, device) -> torch.Tensor:
        if rank is not None:
            return rank
        stamped = getattr(self.tp_group, "rank_in_group_tensor", None)
        if stamped is not None:
            return stamped
        return torch.tensor([self.rank], dtype=torch.int32, device=device)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank_t = self._rank_tensor(rank, input_ids.device)
        # The vocab-sharded embedding all-reduces. Each rank gets all tokens.
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                input_ids=input_ids,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
                rank=rank_t,
            )
        return self.norm(hidden_states)


# =============================================================================
# Section 9: Language model head
# =============================================================================


class Ernie4_5_VLMoeForCausalLM(nn.Module):
    """ERNIE 4.5 VL MoE text model with the tied LM head."""

    def __init__(self, config: Ernie4_5_VLMoeConfig):
        super().__init__()
        self.config = config
        self.model = Ernie4_5_VLMoeModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Vocab size {config.vocab_size} does not divide by TP degree "
                f"{self.world_size}. Use a TP degree that divides it."
            )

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
                "ERNIE 4.5 VL MoE on Neuron does not support inputs_embeds. "
                "Send token ids."
            )

        positions = positions.to(torch.int32)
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

        gathered_logits = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Ernie4_5_VLMoeConfig.from_configs(hf_config, neuron_config)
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

    def checkpoint_mappings(self) -> dict:
        """Return the parameter name -> checkpoint key(s) map of this rank.

        The routed expert keys depend on the TP rank, because each rank holds
        different experts.
        """
        mappings = {}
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
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )

            if not layer.is_moe:
                for proj in ("gate", "up", "down"):
                    mappings[f"{prefix}.mlp.{proj}_proj_weight"] = (
                        f"{prefix}.mlp.{proj}_proj.weight"
                    )
                continue

            moe = layer.mlp
            mappings[f"{prefix}.mlp.text_router.weight"] = f"{prefix}.mlp.gate.weight"
            mappings[f"{prefix}.mlp.vision_router.weight"] = (
                f"{prefix}.mlp.gate.weight_1"
            )
            bias_key = f"{prefix}.mlp.moe_statics.e_score_correction_bias"
            mappings[f"{prefix}.mlp.text_router.e_score_correction_bias"] = bias_key
            mappings[f"{prefix}.mlp.vision_router.e_score_correction_bias"] = bias_key

            for set_name in ("text_experts", "vision_experts"):
                experts = getattr(moe, set_name)
                for j, e in enumerate(experts.checkpoint_expert_ids()):
                    for proj in ("gate", "up", "down"):
                        mappings[f"{prefix}.mlp.{set_name}.{proj}_proj.{j}"] = (
                            f"{prefix}.mlp.experts.{e}.{proj}_proj.weight"
                        )

            if moe.shared_experts is not None:
                for proj in ("gate", "up", "down"):
                    mappings[f"{prefix}.mlp.shared_experts.{proj}_proj_weight"] = (
                        f"{prefix}.mlp.shared_experts.{proj}_proj.weight"
                    )

        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        # Tied embeddings: load lm_head from the embedding key.
        mappings["lm_head.weight"] = (
            "model.embed_tokens.weight"
            if self.config.tie_word_embeddings
            else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the rank-local weights. Keep the router weights in fp32."""
        mappings = self.checkpoint_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        param_dtypes = {name: p.dtype for name, p in self.named_parameters()}
        for name, tensor in rank_sharded.items():
            target_dtype = param_dtypes.get(name, self.config.torch_dtype)
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        missing = set(param_dtypes) - set(rank_sharded)
        if missing:
            raise RuntimeError(
                f"Checkpoint load did not fill {len(missing)} parameters, for "
                f"example {sorted(missing)[:4]}. Check the checkpoint keys."
            )
        self.load_state_dict(rank_sharded, strict=False, assign=True)
