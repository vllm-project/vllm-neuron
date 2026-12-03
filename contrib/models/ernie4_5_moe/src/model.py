# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ERNIE 4.5 MoE BF16 Implementation
=================================

Implementation of ERNIE 4.5 MoE (for example ``baidu/ERNIE-4.5-21B-A3B-PT``)
for the native Neuron route.

The attention, dense MLP, embedding and LM head follow the Llama3 model of
vLLM Neuron. The MoE block follows the GPT-OSS BF16 model: the expert MLPs use
``NF.moe_cte`` in prefill and ``NF.moe_tkg`` in decode. The router uses the
NKI kernel ``ernie45_router_topk`` (``kernels/ernie45_router_topk.py``)
through ``selection_bias_router`` (``selection_bias_router.py``). No router
kernel of vLLM Neuron adds the correction bias to the selection only.

Supported parallelism: TP, SP. Expert parallelism is not supported. Each rank
holds all experts with the intermediate dimension sharded across TP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    ERNIE 4.5 MoE code.

MODEL-SPECIFIC DIFFERENCES FROM LLAMA:
  - Interleaved RoPE. The loader permutes the Q and K output channels in each
    head (even channels first, then odd channels). This gives the half-split
    layout that the fused RoPE of ``NF.qkv_proj`` and ``NF.attention_decode``
    use. The Q.K product does not change, because Q and K use the same
    permutation. V and the output projection do not change.
  - Layer 0 has a dense MLP. Layers 1 to 27 have a sparse MoE block.
  - The MoE block adds the output of a shared-expert MLP to the routed output.
  - The router computes softmax in FP32, selects the top-k experts with
    ``probs + e_score_correction_bias``, and renormalizes the unbiased
    probabilities of the selected experts.
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
)

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.moe.moe_tkg import (
    _can_use_kernel as _can_use_moe_tkg_kernel,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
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

from transformers import PretrainedConfig

from .config import Ernie45MoeConfig
from .selection_bias_router import selection_bias_router, split_router_weight_parts

# Threshold for the all-expert decode algorithm of moe_tkg. The GPT-OSS BF16
# model uses the same value (DEFAULT_SELECTIVE_LOADING_THRESHOLD).
DEFAULT_SELECTIVE_LOADING_THRESHOLD = 1.0

# Block size of the blockwise prefill MoE (same as GPT-OSS BF16).
MOE_PREFILL_BLOCK_SIZE = 256


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF Ernie4_5_MoeRMSNorm computes in FP32 and multiplies
# the weight after the cast back to the input dtype.
# =============================================================================


class Ernie45RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        variance = hs.pow(2).mean(-1, keepdim=True)
        hs = hs * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hs.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Default RoPE. The cos/sin tables use the half-split
# layout, because the loader permutes Q and K into that layout.
# =============================================================================


def half_split_permutation(head_dim: int) -> torch.Tensor:
    """Return the channel order that converts interleaved RoPE to half-split RoPE.

    Interleaved RoPE rotates the channel pairs (2i, 2i+1). Half-split RoPE
    rotates the channel pairs (i, i + head_dim/2). Channel j of the permuted
    head is channel perm[j] of the original head.

    Example:
        >>> half_split_permutation(4).tolist()
        [0, 2, 1, 3]
    """
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)]).to(
        torch.long
    )


def permute_qk_columns(
    qkv: torch.Tensor, q_size: int, kv_size: int, head_dim: int
) -> torch.Tensor:
    """Permute the Q and K columns of a fused ``[H, q|k|v]`` weight in each head.

    Example:
        >>> w = torch.arange(12.0).view(1, 12)  # q=4, k=4, v=4, head_dim=4
        >>> permute_qk_columns(w, 4, 4, 4).tolist()[0][:8]
        [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]
    """
    perm = half_split_permutation(head_dim)
    hidden = qkv.shape[0]
    q = qkv[:, :q_size].reshape(hidden, q_size // head_dim, head_dim)[:, :, perm]
    k = qkv[:, q_size : q_size + kv_size].reshape(
        hidden, kv_size // head_dim, head_dim
    )[:, :, perm]
    v = qkv[:, q_size + kv_size :]
    return torch.cat([q.reshape(hidden, q_size), k.reshape(hidden, kv_size), v], dim=1)


class Ernie45RotaryEmbedding(nn.Module):
    def __init__(self, config: Ernie45MoeConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos, sin of shape [T, head_dim] in the half-split layout."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(
            0, 1
        )  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class Ernie45Attention(nn.Module):
    """GQA attention with TP head sharding and fused RoPE.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather input -> QKV proj (fused RoPE) -> attention -> O proj
      -> reduce-scatter
    - Decode: fused megakernel, then TP all-reduce
    """

    def __init__(self, config: Ernie45MoeConfig, layer_idx: int):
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

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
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
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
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
        """<-- MODEL-SPECIFIC: Fuse Q, K, V and permute Q, K to half-split RoPE."""
        base_loader = fused_qkv_weight_loader(
            q_size=self.q_size,
            kv_size=self.kv_size,
            shard_dim=1,
            num_shards=self.world_size,
            is_storage_transposed=True,
            num_kv_replicas=self.num_kv_replicas,
        )
        q_size, kv_size, head_dim = self.q_size, self.kv_size, self.head_dim

        def transform(slices, rank):
            fused = base_loader.load(slices, rank)
            return permute_qk_columns(fused, q_size, kv_size, head_dim)

        set_weight_loader(
            self.qkv_proj_weight, SafetensorsWeightLoader(transform=transform)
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

    # -- Prefill path ---------------------------------------------------------

    def _write_kv_cache(self, k, v, slot_mapping, block_size):
        """Write K/V [Nkv, T, Dh] to the paged cache with the slot mapping.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block, so
        a padded token does not write into the block of a live sequence.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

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

        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)
        sin_cache = sin.unsqueeze(0)

        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        hidden_3d = hidden_states.unsqueeze(0)

        # -- Step 1: QKV projection with fused RoPE ---------------------------
        if kv_segment_size:
            # Segmented prefill folds the post-RoPE K/V cache write into the
            # qkv kernel (same as Llama3). paged_slot_indices sends a padding
            # slot (-1) to the null block.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            slot_mapping_clamped = (block_indices * block_size + position_indices).to(
                torch.int32
            )
            q_hbm, _, _ = NF.qkv_proj(
                hidden=hidden_3d,
                qkv_weights=self.qkv_proj_weight,
                bias=None,
                d_head=self.head_dim,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                num_q_heads=self.num_attention_heads_per_rank,
                num_kv_heads=self.num_key_value_heads_per_rank,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                use_block_kv=True,
                block_size=block_size,
                slot_mapping=slot_mapping_clamped.unsqueeze(0),
            )
            q = (
                q_hbm.squeeze(0)
                .view(tokens, self.num_attention_heads_per_rank, self.head_dim)
                .transpose(0, 1)
            )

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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]
        else:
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
            q = q.view(
                tokens, self.num_attention_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            k = k.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            v = v.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)

            # -- Step 2: KV cache update --------------------------------------
            self._write_kv_cache(k, v, slot_mapping, block_size)

            # -- Step 3: Flash attention --------------------------------------
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dh, T]
                k.transpose(1, 2),  # [Nh, Dh, T]
                v,  # [Nh, T, Dh]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
                allow_vector_exp=False,
            )  # [Nh, Dh, T]

        # -- Step 4: Output projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None).squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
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

        # RoPE for the megakernel: [T, Hd] -> [Hd/2, B, S]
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

        pos_ids = positions.view(1, B * S_decode).to(torch.float32)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        # In-kernel KV cache update, same as the Llama3 decode path. With one
        # KV head per rank the kernel takes the slots as [B, S]. It skips a
        # padding slot (-1, out of range as uint32).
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
            active_blocks_table=block_table,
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

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Dense / shared-expert MLP
# =============================================================================


class Ernie45MLP(nn.Module):
    """SwiGLU MLP with the intermediate dimension sharded across TP.

    ``reduce_output=True`` (dense layer): the MLP does the SP all-gather and
    the reduce-scatter (prefill) or all-reduce (decode) itself.
    ``reduce_output=False`` (shared experts): the caller gives the gathered
    input and reduces the sum of the shared and routed outputs one time.
    """

    def __init__(
        self,
        config: Ernie45MoeConfig,
        intermediate_size: int,
        layer_idx: int,
        component: str,
        reduce_output: bool,
    ):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.layer_idx = layer_idx
        self.component = component
        self.reduce_output = reduce_output

        if intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size ({intermediate_size}) is not divisible by "
                f"the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = intermediate_size // self.world_size

        dtype = config.torch_dtype
        hidden, inter = config.hidden_size, self.intermediate_size_per_rank
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))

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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if self.reduce_output and is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        if self.reduce_output and self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: Sparse MoE block
# =============================================================================


def pack_expert_gate_up(
    slices: list, rank: int, world_size: int, num_experts: int, i_per_rank: int
) -> torch.Tensor:
    """Pack the per-expert gate and up weights of one TP rank into ``[E, H, 2 * I]``.

    ``slices`` holds ``num_experts`` gate weights, then ``num_experts`` up
    weights. Each weight has the HF layout ``[I_full, H]``. The rank keeps the
    rows ``[r * I, (r + 1) * I)``. The gate columns come first, then the up
    columns, as ``NF.moe_cte`` and ``NF.moe_tkg`` expect after the reshape to
    ``[E, H, 2, I]``.

    Example:
        >>> g = [torch.randn(8, 4) for _ in range(2)]
        >>> u = [torch.randn(8, 4) for _ in range(2)]
        >>> pack_expert_gate_up(g + u, rank=1, world_size=2, num_experts=2, i_per_rank=4).shape
        torch.Size([2, 4, 8])
    """
    r = rank % world_size
    rows = slice(r * i_per_rank, (r + 1) * i_per_rank)
    per_expert = []
    for e in range(num_experts):
        gate = slices[e][rows, :]
        up = slices[num_experts + e][rows, :]
        per_expert.append(torch.cat([gate.T, up.T], dim=1))
    return torch.stack(per_expert, dim=0)


def pack_expert_down(
    slices: list, rank: int, world_size: int, i_per_rank: int
) -> torch.Tensor:
    """Pack the per-expert down weights of one TP rank into ``[E, I, H]``.

    Each weight has the HF layout ``[H, I_full]``. The rank keeps the columns
    ``[r * I, (r + 1) * I)``.

    Example:
        >>> d = [torch.randn(4, 8) for _ in range(2)]
        >>> pack_expert_down(d, rank=0, world_size=2, i_per_rank=4).shape
        torch.Size([2, 4, 4])
    """
    r = rank % world_size
    cols = slice(r * i_per_rank, (r + 1) * i_per_rank)
    return torch.stack([s[:, cols].T for s in slices], dim=0)


def load_correction_bias(slices: list, rank: int) -> torch.Tensor:
    """Flatten the HF ``e_score_correction_bias`` ``[1, E]`` to ``[E]``.

    Example:
        >>> load_correction_bias([torch.zeros(1, 64)], rank=0).shape
        torch.Size([64])
    """
    return slices[0][:].reshape(-1)


ROUTER_WEIGHT_PARTS = 3


def split_router_weight_kernel(slices: list, rank: int) -> torch.Tensor:
    """Load the FP32 router weight in the layout of the router kernel.

    The split runs on the host at load time, so the compiled graph holds no
    BF16 cast that the compiler can remove. Part 0 is the BF16 rounding of the
    weight, and each next part is the BF16 rounding of the remaining error.
    Each rank holds the full router.

    Returns:
        [H, ROUTER_WEIGHT_PARTS * E] BF16. Column ``p * E + e`` holds part
        ``p`` of expert ``e``. The sum of the parts is the checkpoint weight.

    Example:
        >>> w = torch.randn(16, 128)
        >>> k = split_router_weight_kernel([w], rank=0)
        >>> k.shape
        torch.Size([128, 48])
        >>> torch.equal(k.double().reshape(128, 3, 16).sum(1).t(), w.double())
        True
    """
    return split_router_weight_parts(
        slices[0][:].to(torch.float32), ROUTER_WEIGHT_PARTS
    )


def torch_routed_experts(
    hidden_states: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    affinities: torch.Tensor,
) -> torch.Tensor:
    """Torch reference of the routed experts: sum_e w_e * down(silu(gate) * up).

    This is the decode fallback for a configuration that the moe_tkg
    predicate refuses (for example CPU mode without the NKI simulator). It is
    also a reference for the CPU unit tests.

    Args:
        hidden_states: [T, H]
        gate_up_proj_weight: [E, H, 2 * I] (gate columns first, then up)
        down_proj_weight: [E, I, H]
        affinities: [T, E] dense weights

    Example:
        >>> out = torch_routed_experts(torch.randn(2, 8), torch.randn(4, 8, 6),
        ...                            torch.randn(4, 3, 8), torch.rand(2, 4))
        >>> out.shape
        torch.Size([2, 8])
    """
    dtype = hidden_states.dtype
    gate_up = torch.einsum("th,ehi->eti", hidden_states, gate_up_proj_weight)
    gate, up = gate_up.chunk(2, dim=-1)
    act = F.silu(gate) * up
    expert_out = torch.einsum("eti,eih->eth", act.to(dtype), down_proj_weight)
    out = torch.einsum("eth,te->th", expert_out.float(), affinities.float())
    return out.to(dtype)


class Ernie45SparseMoeBlock(nn.Module):
    """Routed experts + shared experts.

    >>> PARALLELISM: TP (no EP) <<<
    Each rank holds all experts with the intermediate dimension sharded.
    - Prefill: router on the SP shard -> all-gather affinities and hidden ->
      blockwise mapping -> moe_cte -> add shared MLP -> reduce-scatter
    - Decode: router -> moe_tkg -> add shared MLP -> all-reduce
    """

    def __init__(self, config: Ernie45MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_k
        self.norm_min = config.moe_norm_min
        self.dtype = config.torch_dtype

        if config.moe_intermediate_size % self.world_size != 0:
            raise ValueError(
                f"moe_intermediate_size ({config.moe_intermediate_size}) is not "
                f"divisible by the TP size ({self.world_size}). "
                "Use a TP size that divides it."
            )
        self.intermediate_size_per_rank = (
            config.moe_intermediate_size // self.world_size
        )
        E, H, inter = (
            self.num_experts,
            self.hidden_size,
            self.intermediate_size_per_rank,
        )

        # <-- MODEL-SPECIFIC: The router keeps the FP32 precision of HF. The
        # router weight holds the BF16-exact parts of the FP32 weight, in the
        # [H, P * E] layout of the router kernel (split_router_weight_kernel).
        # The correction bias stays in FP32.
        self.router_weight = nn.Parameter(
            torch.empty(H, ROUTER_WEIGHT_PARTS * E, dtype=torch.bfloat16)
        )
        self.e_score_correction_bias = nn.Parameter(torch.empty(E, dtype=torch.float32))
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(E, H, 2 * inter, dtype=self.dtype)
        )
        self.down_proj_weight = nn.Parameter(torch.empty(E, inter, H, dtype=self.dtype))

        self.shared_experts = None
        if config.moe_num_shared_experts > 0:
            self.shared_experts = Ernie45MLP(
                config,
                config.shared_intermediate_size,
                layer_idx,
                component="shared_mlp",
                reduce_output=False,
            )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        E, inter = self.num_experts, self.intermediate_size_per_rank
        world = self.world_size
        set_weight_loader(
            self.gate_up_proj_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: pack_expert_gate_up(
                    slices, rank, world, E, inter
                )
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: pack_expert_down(
                    slices, rank, world, inter
                )
            ),
        )
        set_weight_loader(
            self.e_score_correction_bias,
            SafetensorsWeightLoader(transform=load_correction_bias),
        )
        set_weight_loader(
            self.router_weight,
            SafetensorsWeightLoader(transform=split_router_weight_kernel),
        )

    def _route(self, hidden_states: torch.Tensor):
        # NF.router adds its bias to the logits. The ERNIE bias changes only
        # the selection, so use the kernel ernie45_router_topk of this folder.
        # When the kernel check fails (CPU mode), selection_bias_router runs
        # the torch reference of the kernel.
        # Keep the affinities in FP32, as the GPT-OSS NF.router output. The
        # selective moe_tkg kernel accepts FP32 affinities only.
        return selection_bias_router(
            hidden_states,
            self.router_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.norm_min,
            ROUTER_WEIGHT_PARTS,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill:
            return self.forward_prefill(hidden_states, positions)
        return self.forward_decode(hidden_states)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        # Router on the SP shard: [T/world, H] -> [T/world, E]
        affinities, _ = self._route(hidden_states)

        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if self.world_size > 1:
            affinities = self.tp_group.all_gather(affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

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
            expert_affinities=affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.top_k,
            block_size=MOE_PREFILL_BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
            padding_mask=padding_mask,
        )

        gate_up = self.gate_up_proj_weight.reshape(
            self.num_experts, self.hidden_size, 2, self.intermediate_size_per_rank
        )
        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=MOE_PREFILL_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states, is_prefill=True)

        # >>> PARALLELISM: Combine TP partial sums and return to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        affinities, expert_index = self._route(hidden_states)

        if _can_use_moe_tkg_kernel(hidden_states, self.down_proj_weight):
            total_tokens = hidden_states.shape[0]
            use_all_experts = (
                total_tokens * self.top_k / self.num_experts
                >= DEFAULT_SELECTIVE_LOADING_THRESHOLD
            )
            rank_id = None
            if use_all_experts:
                rank_id = torch.zeros(
                    (1, 1), dtype=torch.int32, device=self.down_proj_weight.device
                )
            output = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                    self.num_experts,
                    self.hidden_size,
                    2,
                    self.intermediate_size_per_rank,
                ),
                expert_down_weights=self.down_proj_weight,
                expert_affinities=affinities,
                expert_index=expert_index,
                is_all_expert=use_all_experts,
                rank_id=rank_id,
                mask_unselected_experts=False,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            # Fallback when the moe_tkg predicate refuses (CPU mode without
            # the NKI simulator). NF.moe_tkg has no torch path.
            output = torch_routed_experts(
                hidden_states,
                self.gate_up_proj_weight,
                self.down_proj_weight,
                affinities,
            )

        # Add the partial sums of this rank and all-reduce them in FP32. Then
        # round to BF16 one time. The kernels round each TP partial sum to
        # BF16, and a BF16 add and a BF16 all-reduce round the sum again. The
        # HF block has no TP split, so it does not have these roundings.
        output = output.to(torch.float32)
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states, is_prefill=False).to(
                torch.float32
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output.to(self.dtype)


# =============================================================================
# Section 6: Decoder layer
# =============================================================================


class Ernie45DecoderLayer(nn.Module):
    def __init__(self, config: Ernie45MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Ernie45RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Ernie45RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Ernie45Attention(config, layer_idx=layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = Ernie45SparseMoeBlock(config, layer_idx)
        else:
            self.mlp = Ernie45MLP(
                config,
                config.intermediate_size,
                layer_idx,
                component="dense_mlp",
                reduce_output=True,
            )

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
        is_prefill = not self._is_decode(attn_metadata)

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
            hidden_states = self.mlp(hidden_states, positions, is_prefill=is_prefill)
        else:
            hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        hidden_states = residual + hidden_states
        return hidden_states


# =============================================================================
# Section 7: Model backbone
# =============================================================================


class Ernie45MoeModel(nn.Module):
    """>>> PARALLELISM: SP in prefill (chunk after embedding, gather at end). <<<"""

    def __init__(self, config: Ernie45MoeConfig):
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
            [Ernie45DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Ernie45RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Ernie45RotaryEmbedding(config)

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

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Language model head
# =============================================================================


def ernie45_weight_mappings(config: Ernie45MoeConfig) -> dict:
    """Return the map from parameter names to HF checkpoint keys.

    The map uses the config only, so a test can check it against the
    checkpoint index without a TP group. A parameter that is not in the map
    loads from the key with its own name (the norms and the embedding). The
    ``mtp_*`` keys (multi-token prediction head) are not used.

    Example:
        >>> m = ernie45_weight_mappings(Ernie45MoeConfig(num_hidden_layers=2))
        >>> m["model.layers.1.mlp.router_weight"]
        'model.layers.1.mlp.gate.weight'
    """
    mappings: dict = {}
    for layer_id in range(config.num_hidden_layers):
        p = f"model.layers.{layer_id}"
        mappings[f"{p}.self_attn.qkv_proj_weight"] = [
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
        ]
        mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.o_proj.weight"

        if config.is_moe_layer(layer_id):
            E = config.moe_num_experts
            mappings[f"{p}.mlp.router_weight"] = f"{p}.mlp.gate.weight"
            mappings[f"{p}.mlp.e_score_correction_bias"] = (
                f"{p}.mlp.moe_statics.e_score_correction_bias"
            )
            mappings[f"{p}.mlp.gate_up_proj_weight"] = [
                f"{p}.mlp.experts.{e}.gate_proj.weight" for e in range(E)
            ] + [f"{p}.mlp.experts.{e}.up_proj.weight" for e in range(E)]
            mappings[f"{p}.mlp.down_proj_weight"] = [
                f"{p}.mlp.experts.{e}.down_proj.weight" for e in range(E)
            ]
            if config.moe_num_shared_experts > 0:
                s = f"{p}.mlp.shared_experts"
                mappings[f"{s}.gate_proj_weight"] = f"{s}.gate_proj.weight"
                mappings[f"{s}.up_proj_weight"] = f"{s}.up_proj.weight"
                mappings[f"{s}.down_proj_weight"] = f"{s}.down_proj.weight"
        else:
            mappings[f"{p}.mlp.gate_proj_weight"] = f"{p}.mlp.gate_proj.weight"
            mappings[f"{p}.mlp.up_proj_weight"] = f"{p}.mlp.up_proj.weight"
            mappings[f"{p}.mlp.down_proj_weight"] = f"{p}.mlp.down_proj.weight"

    if config.tie_word_embeddings:
        mappings["lm_head.weight"] = "model.embed_tokens.weight"
    return mappings


class Ernie4_5_MoeForCausalLM(nn.Module):
    """ERNIE 4.5 MoE with a column-parallel LM head (tied embeddings)."""

    def __init__(self, config: Ernie45MoeConfig):
        super().__init__()
        self.config = config
        self.model = Ernie45MoeModel(config)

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
            raise ValueError("Input embeddings are not supported. Pass input_ids.")

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than and divisible by "
                f"world_size ({self.world_size}) for SP. Use a larger prefill bucket."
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
        config = Ernie45MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache management --------------------------------------------------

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
                    "Call bind_kv_cache with a cache for each layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight loading -------------------------------------------------------

    def get_weight_mappings(self) -> dict:
        """Return the map from parameter names to HF checkpoint keys."""
        return ernie45_weight_mappings(self.config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the checkpoint.

        The loader casts each tensor to the dtype of its parameter, so the
        correction bias stays in FP32. The router weight loads as BF16-exact
        parts of the FP32 weight, so its load is also exact.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.get_weight_mappings(), device
        ).state_dict
        self.load_state_dict(rank_sharded, strict=False, assign=True)
