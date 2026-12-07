# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-OCR text decoder (BF16) for the native vLLM Neuron route.

The text decoder of DeepSeek-OCR is a DeepseekV2 decoder without multi-head
latent attention:

- Multi-head attention: 10 Q heads and 10 KV heads, head_dim 128, rotate_half
  RoPE (theta 10000), no QK norm, no bias.
- Layer 0 is a dense SiLU MLP (intermediate 6848).
- Layers 1-11 are a mixture of experts: 64 routed experts (intermediate 896),
  top-6 over a float32 softmax of all router logits, no top-k normalization,
  a scale of 1.0, plus 2 shared experts (one SiLU MLP of intermediate 1792).
- RMSNorm eps 1e-6, a separate lm_head.

The vision encoder of the checkpoint is not implemented. The weight mappings
read the text decoder and the LM head, and the load skips the vision tensors.
"""

from __future__ import annotations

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
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    paged_slot_indices,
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
    sharding_weight_loader_with_padding,
)

from .config import DeepseekOCRTextConfig

# HF checkpoint prefixes of the text decoder.
HF_TEXT_PREFIX = "model"
HF_LM_HEAD_KEY = "lm_head.weight"

# The shard_on_block prefill MoE kernel reads the hidden dim in tiles of this size.
MOE_PREFILL_H_TILE = 512


def check_tp(config: DeepseekOCRTextConfig, world_size: int) -> None:
    """Reject a TP degree that does not divide the heads and the MLP shards.

    Raises:
        ValueError: If the TP degree does not divide the attention heads, the
            dense and expert intermediate sizes, or the vocabulary.

    Example:
        >>> check_tp(DeepseekOCRTextConfig(), 2)
    """
    checks = {
        "num_attention_heads": config.num_attention_heads,
        "intermediate_size": config.intermediate_size,
        "moe_intermediate_size": config.moe_intermediate_size,
        "the shared expert intermediate size": config.shared_intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in checks.items():
        if value % world_size != 0:
            raise ValueError(
                f"{name} ({value}) is not divisible by the tensor parallel size "
                f"({world_size}). The DeepSeek-OCR checkpoint fits tensor "
                "parallel sizes 1 and 2."
            )
    kv = config.num_key_value_heads
    if kv % world_size != 0 and world_size % kv != 0:
        raise ValueError(
            f"num_key_value_heads ({kv}) and the tensor parallel size "
            f"({world_size}) do not divide one another."
        )


# =============================================================================
# Text decoder
# =============================================================================


class DeepseekOCRTextRMSNorm(nn.Module):
    """RMSNorm with the variance in float32, cast back before the weight."""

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


class DeepseekOCRTextRotaryEmbedding(nn.Module):
    """Default RoPE (rotate_half layout, no scaling)."""

    def __init__(self, config: DeepseekOCRTextConfig):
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


class DeepseekOCRTextAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    - Q, K and V heads shard across the TP ranks. With fewer KV heads than
      ranks, a group of ranks holds the same KV head.
    - Prefill: the input RMSNorm on the sequence-parallel shard, all-gather,
      the fused QKV projection and RoPE, the KV cache write, attention, the O
      projection and a reduce-scatter back to sequence parallelism.
    - Decode: the fused attention block kernel (input RMSNorm, QKV, RoPE, the
      in-place KV cache write and the O projection), then an all-reduce.
    """

    def __init__(self, config: DeepseekOCRTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        check_tp(config, self.world_size)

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

        # The pre-attention RMSNorm. Prefill applies it in torch, decode folds
        # it into the attention block kernel.
        self.input_layernorm = DeepseekOCRTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # The KV caches, bound by bind_kv_cache.
        self.k_cache = None
        self.v_cache = None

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
                shard_size=o_proj_in_features,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Dispatch to prefill or decode on the metadata of this layer.

        This module owns ``input_layernorm``, so the caller must not normalize
        ``hidden_states`` first.
        """
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # The input RMSNorm on the SP shard (variance in float32, as the
        # upstream DeepseekV2RMSNorm), then all-gather the full sequence.
        hidden_states = self.input_layernorm(hidden_states.to(self.dtype))
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """QKV and RoPE, the KV cache write, attention and the O projection.

        ``hidden_states`` is the normalized input of the whole sequence.
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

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
            norm_type=NormType.NO_NORM,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # [T, heads, Dh] -> [heads, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

        # KV cache write. paged_slot_indices sends a padding slot (-1) to the
        # null block.
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            # Segmented prefill: attend to the cached context of the earlier
            # chunks and to this chunk, all read from the paged cache.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )
        else:
            # One-step prefill: the step holds the whole prompt (the factory
            # rejects a chunked prefill without segmented prefill).
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        attn_output = NF.o_proj(
            attn_output.unsqueeze(0), self.o_proj_weight, None
        ).squeeze(0)

        # Reduce-scatter back to the SP layout.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """The fused attention block kernel with the input norm and RoPE, then all-reduce.

        The model passes vLLM's shared KV mapping as it is: the 2D block table
        and the ``[B, S]`` write slots. ``NF.attention_decode`` builds the
        per-head mapping of the kernel when a rank holds more than one KV head.
        The model passes the bound 4D cache ``[num_blocks, nkh, block_size,
        head_dim]`` itself and not a view of it, because the kernel writes the
        new K and V into it in place (``update_cache=True``). A padding slot
        (-1) becomes an out-of-range uint32 slot, which the kernel skips.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"The decode token count ({tokens}) is not a multiple of the batch "
            f"size ({B})."
        )

        # The kernel takes cos and sin of the first half of head_dim, as
        # [head_dim // 2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = cos[:, :half_d].reshape(B, S_decode, half_d).permute(2, 0, 1)
        sin_kernel = sin[:, :half_d].reshape(B, S_decode, half_d).permute(2, 0, 1)

        output = NF.attention_decode(
            X=hidden_states.to(self.dtype).view(B, S_decode, hidden),
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel.contiguous().to(self.dtype),
            sin=sin_kernel.contiguous().to(self.dtype),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(B, S_decode).to(torch.float32),
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


class DeepseekOCRTextMLP(nn.Module):
    """Dense SiLU MLP of layer 0 with TP intermediate sharding.

    - Prefill: the post-attention norm on the SP shard, all-gather, the MLP,
      then a reduce-scatter back to sequence parallelism.
    - Decode: the post-attention norm, the MLP, then an all-reduce.
    """

    def __init__(self, config: DeepseekOCRTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        check_tp(config, self.world_size)

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        ipr = self.intermediate_size_per_rank
        dtype = config.torch_dtype

        self.post_attention_layernorm = DeepseekOCRTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, ipr, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, ipr, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(ipr, config.hidden_size, dtype=dtype)
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=ipr,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=ipr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """Run the MLP. This module owns ``post_attention_layernorm``.

        The norm runs in torch with the variance in float32, as the upstream
        DeepseekV2RMSNorm computes it, on the SP shard in prefill.
        """
        hidden_states = self.post_attention_layernorm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            column_tiling=False,
            eps=self.post_attention_layernorm.variance_epsilon,
            ln_w=None,
            norm_type=NormType.NO_NORM,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output


def expert_gate_up_stack_loader(
    shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Stack the gate and up weights of the experts into ``[E, H, 2 * I_shard]``.

    ``slices`` is ``[gate_0..gate_{E-1}, up_0..up_{E-1}]``. Each HF weight is
    ``[I, H]``. The loader shards the intermediate dim with ``rank % num_shards``
    and puts gate before up on the last dim (the layout of the MoE kernels).

    Example::

        >>> loader = expert_gate_up_stack_loader(shard_size=448, num_shards=2)
        >>> # loader.load([gate_0, gate_1, up_0, up_1], rank=0).shape == (2, H, 896)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) % 2 != 0:
            raise ValueError(
                f"The gate-up expert loader received {len(slices)} slices. It "
                "needs one gate and one up weight for each expert."
            )
        n = len(slices) // 2
        lo = (rank % num_shards) * shard_size
        hi = lo + shard_size
        experts = []
        for g, u in zip(slices[:n], slices[n:]):
            gate = torch.as_tensor(g[lo:hi, :])
            up = torch.as_tensor(u[lo:hi, :])
            experts.append(torch.cat([gate.T, up.T], dim=1))
        return torch.stack(experts, dim=0)

    return SafetensorsWeightLoader(transform=transform)


def expert_down_stack_loader(
    shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Stack the down weights of the experts into ``[E, I_shard, H]``.

    ``slices`` is ``[down_0..down_{E-1}]``. Each HF weight is ``[H, I]``.

    Example::

        >>> loader = expert_down_stack_loader(shard_size=448, num_shards=2)
        >>> # loader.load([down_0, down_1], rank=0).shape == (2, 448, H)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        lo = (rank % num_shards) * shard_size
        hi = lo + shard_size
        return torch.stack([torch.as_tensor(d[:, lo:hi]).T for d in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


class DeepseekOCRTextMoE(nn.Module):
    """Routed experts plus shared experts (layers 1-11).

    - All experts are on every rank. Their intermediate dim shards across the
      TP group, and so does the intermediate dim of the shared experts.
    - Prefill: the router on the SP shard, all-gather, the blockwise MoE and
      the shared MLP, then one reduce-scatter.
    - Decode: the fused MoE block (norm, router and experts) and the shared
      MLP, then one all-reduce.
    - The router is a float32 softmax over all experts, then top-k, with no
      renormalization, as the upstream ``MoEGate`` computes it.
    """

    def __init__(self, config: DeepseekOCRTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        check_tp(config, self.world_size)

        self.num_experts = config.n_routed_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = (
            config.moe_intermediate_size // self.world_size
        )
        self.shared_intermediate_size_per_rank = (
            config.shared_intermediate_size // self.world_size
        )
        self.rms_norm_eps = config.rms_norm_eps
        # Token block size of the blockwise prefill mapping.
        self.block_size = 256
        # The shard_on_block prefill kernel reads H in tiles of 512 and has no
        # bounds check. Pad H to a multiple of 512 for the prefill path only.
        self.prefill_hidden_size = (
            math.ceil(self.hidden_size / MOE_PREFILL_H_TILE) * MOE_PREFILL_H_TILE
        )
        dtype = config.torch_dtype

        self.post_attention_layernorm = DeepseekOCRTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        # The router weight [E, H], replicated on every rank.
        self.router_weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, dtype=dtype)
        )
        # gate_up: [E, H, 2 * I_rank] (gate then up). down: [E, I_rank, H].
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_size,
                2 * self.intermediate_size_per_rank,
                dtype=dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=dtype,
            )
        )
        # The shared experts: one SiLU MLP, intermediate TP-sharded.
        sipr = self.shared_intermediate_size_per_rank
        self.shared_gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, sipr, dtype=dtype)
        )
        self.shared_up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, sipr, dtype=dtype)
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(sipr, self.hidden_size, dtype=dtype)
        )

        set_weight_loader(
            self.gate_up_proj_weight,
            expert_gate_up_stack_loader(
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            expert_down_stack_loader(
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
            ),
        )
        shared_gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=sipr,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.shared_gate_proj_weight, shared_gate_up_loader)
        set_weight_loader(self.shared_up_proj_weight, shared_gate_up_loader)
        set_weight_loader(
            self.shared_down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=sipr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, is_prefill: bool
    ):
        """Run the MoE. This module owns ``post_attention_layernorm``."""
        hidden_states = hidden_states.to(self.post_attention_layernorm.weight.dtype)
        if is_prefill:
            return self.forward_prefill(hidden_states, positions)
        return self.forward_decode(hidden_states)

    def _gate_up_4d(self) -> torch.Tensor:
        return self.gate_up_proj_weight.reshape(
            self.num_experts, self.hidden_size, 2, self.intermediate_size_per_rank
        )

    def route(self, normed: torch.Tensor) -> torch.Tensor:
        """Return the dense float32 top-k affinities ``[T, E]`` (zero for the other experts).

        Float32 logits, a softmax over all experts, then top-k with no
        renormalization and a scale of 1.0. This is the upstream ``MoEGate``
        with ``scoring_func="softmax"`` and ``topk_method="greedy"``. The
        affinities stay in float32, the router output dtype that
        ``NF.router`` gives the blockwise MoE path, and the dtype in which the
        upstream ``moe_infer`` weights the expert outputs.
        """
        logits = torch.nn.functional.linear(
            normed.to(torch.float32), self.router_weight.to(torch.float32)
        )
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        top_values, top_indices = torch.topk(scores, self.num_experts_per_token, dim=-1)
        return torch.zeros_like(scores).scatter(-1, top_indices, top_values)

    def _shared_mlp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return NF.mlp(
            hidden_states,
            self.shared_gate_proj_weight,
            self.shared_up_proj_weight,
            self.shared_down_proj_weight,
            column_tiling=False,
            eps=self.rms_norm_eps,
            ln_w=None,
            norm_type=NormType.NO_NORM,
        )

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Decode: the fused MoE block (norm, router, experts) plus the shared MLP."""
        routed = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0),
            gamma=self.post_attention_layernorm.weight.unsqueeze(0).to(torch.float32),
            router_weights=self.router_weight.T,
            expert_gate_up_weights=self._gate_up_4d(),
            expert_down_weights=self.down_proj_weight,
            rank_id=torch.zeros(
                (1, 1), dtype=torch.int32, device=self.gate_up_proj_weight.device
            ),
            top_k=self.num_experts_per_token,
            eps=self.rms_norm_eps,
            # A softmax over all experts before top-k, no renormalization.
            router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True,
            norm_topk_prob=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16,
            is_all_expert=True,
            skip_router_logits=True,
        )
        if isinstance(routed, (tuple, list)):
            routed = routed[0]
        # Normalize in float32 here, as in prefill. The fused RMSNorm of the
        # MLP fallback computes the variance in BF16, which gives a per-token
        # scale error on the shared expert output.
        normed = self.post_attention_layernorm(hidden_states)
        shared = self._shared_mlp(normed)
        output = routed.view_as(shared) + shared

        # One all-reduce for the routed and the shared output.
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Prefill: the blockwise MoE and the shared MLP on the gathered tokens."""
        normed = self.post_attention_layernorm(hidden_states)
        expert_affinities = self.route(normed)

        # All-gather from SP for the full sequence.
        if self.world_size > 1:
            expert_affinities = self.tp_group.all_gather(expert_affinities, dim=0)
            normed = self.tp_group.all_gather(normed, dim=0)

        # True for a real token, False for padding after the last position.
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

        # H (1280) is not a multiple of 512. Add zero columns to the activation
        # and to the expert weights on H. The zero columns add nothing to the
        # routed result, so remove them after the MoE.
        h_pad = self.prefill_hidden_size - self.hidden_size
        moe_input = normed
        gate_up = self._gate_up_4d()
        down = self.down_proj_weight
        if h_pad > 0:
            moe_input = torch.nn.functional.pad(normed, (0, h_pad))
            gate_up = torch.nn.functional.pad(gate_up, (0, 0, 0, 0, 0, h_pad))
            down = torch.nn.functional.pad(down, (0, h_pad))

        routed = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=moe_input,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up,
            down_proj_weight=down,
            activation_function=ActFnType.SiLU,
            block_size=self.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        routed = routed.reshape(normed.shape[0], self.prefill_hidden_size)
        if h_pad > 0:
            routed = routed[:, : self.hidden_size]
        shared = self._shared_mlp(normed)
        output = routed.to(shared.dtype) + shared

        # One reduce-scatter back to the SP layout.
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output


class DeepseekOCRTextDecoderLayer(nn.Module):
    """One decoder layer: attention, then the dense MLP (layer 0) or the MoE.

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one.
    """

    def __init__(self, config: DeepseekOCRTextConfig, layer_idx: int):
        super().__init__()
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.self_attn = DeepseekOCRTextAttention(config, layer_idx=layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = DeepseekOCRTextMoE(config)
        else:
            self.mlp = DeepseekOCRTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        if self.is_moe:
            hidden_states = self.mlp(hidden_states, positions, is_prefill=not is_decode)
        else:
            hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        return residual + hidden_states


class DeepseekOCRTextModel(nn.Module):
    """The decoder stack, with sequence parallelism on the prefill residual."""

    def __init__(self, config: DeepseekOCRTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                DeepseekOCRTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekOCRTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = DeepseekOCRTextRotaryEmbedding(config)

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
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        # The embedding scatters the prefill tokens to the SP shards.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)

        # All-gather the SP shards into the full sequence.
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


def build_text_weight_mappings(
    config: DeepseekOCRTextConfig,
) -> dict[str, str | list[str]]:
    """Return the model parameter name -> checkpoint key(s) of the text decoder.

    The vision encoder (``model.sam_model.*``, ``model.vision_model.*``,
    ``model.projector.*`` and the image separator tensors) is not mapped, so
    the load skips it.
    """
    mappings: dict[str, str | list[str]] = {
        "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
        "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
        "lm_head.weight": HF_LM_HEAD_KEY,
    }
    for layer_id in range(config.num_hidden_layers):
        ours = f"language_model.layers.{layer_id}"
        hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        # The two layer norms live in the modules that fold them in.
        mappings[f"{ours}.self_attn.input_layernorm.weight"] = (
            f"{hf}.input_layernorm.weight"
        )
        mappings[f"{ours}.mlp.post_attention_layernorm.weight"] = (
            f"{hf}.post_attention_layernorm.weight"
        )
        if config.is_moe_layer(layer_id):
            n = config.n_routed_experts
            mappings[f"{ours}.mlp.router_weight"] = f"{hf}.mlp.gate.weight"
            mappings[f"{ours}.mlp.gate_up_proj_weight"] = [
                f"{hf}.mlp.experts.{e}.gate_proj.weight" for e in range(n)
            ] + [f"{hf}.mlp.experts.{e}.up_proj.weight" for e in range(n)]
            mappings[f"{ours}.mlp.down_proj_weight"] = [
                f"{hf}.mlp.experts.{e}.down_proj.weight" for e in range(n)
            ]
            for proj in ("gate", "up", "down"):
                mappings[f"{ours}.mlp.shared_{proj}_proj_weight"] = (
                    f"{hf}.mlp.shared_experts.{proj}_proj.weight"
                )
        else:
            for proj in ("gate", "up", "down"):
                mappings[f"{ours}.mlp.{proj}_proj_weight"] = (
                    f"{hf}.mlp.{proj}_proj.weight"
                )
    return mappings


class DeepseekOCRTextForCausalLM(nn.Module):
    """DeepSeek-OCR text decoder with the LM head and the on-device sampler."""

    def __init__(self, config: DeepseekOCRTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp(config, self.world_size)

        self.language_model = DeepseekOCRTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # Column-parallel LM head, sharded on the vocabulary.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> DeepseekOCRTextForCausalLM:
        """Build the model from the HF config and the NeuronConfig."""
        return cls(DeepseekOCRTextConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        adapter_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not implemented for DeepSeek-OCR. Remove "
                "the speculative config."
            )
        if inputs_embeds is not None:
            raise NotImplementedError(
                "Prompt embeddings are not implemented for DeepSeek-OCR. Remove "
                "--enable-prompt-embeds."
            )
        if adapter_ids is not None:
            raise NotImplementedError(
                "LoRA is not implemented for DeepSeek-OCR. Remove --enable-lora."
            )
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        T = input_ids.shape[0]
        # Sequence parallelism splits the prefill tokens evenly over the ranks.
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill step has {T} tokens, which sequence parallelism "
                f"cannot split over {self.world_size} ranks. Use a token count "
                f"that is larger than {self.world_size} and divisible by it."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        # Gather the vocab shards for the logprobs.
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache of layer {layer_name} is not initialized. Bind "
                    "a cache for every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(
        self,
        checkpoint_path: str,
        device: torch.device,
        cache_dir: str | None = None,
    ) -> None:
        """Load the text decoder and LM head weights of this rank.

        The checkpoint also holds the vision encoder. The mappings do not name
        it, so the load skips it.
        """
        mappings = build_text_weight_mappings(self.config)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint does not have {len(result.missing_keys)} mapped "
                f"tensors, for example {result.missing_keys[:4]}. Use the "
                "deepseek-ai/DeepSeek-OCR checkpoint with the model.layers.*, "
                "model.embed_tokens, model.norm and lm_head tensors."
            )
        state_dict = result.state_dict
        missing = [
            name for name, _ in self.named_parameters() if name not in state_dict
        ]
        if missing:
            raise RuntimeError(
                f"No checkpoint tensor was loaded for {len(missing)} parameters, "
                f"for example {missing[:4]}."
            )
        for name, tensor in state_dict.items():
            if tensor.dtype != self.config.torch_dtype:
                state_dict[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(state_dict, strict=False, assign=True)
