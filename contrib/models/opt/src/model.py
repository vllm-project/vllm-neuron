# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
OPT BF16 Implementation
=======================

Annotated implementation of OPT (facebook/opt-*) for the Neuron backend, on
the plugin's shared functional API (``vllm_neuron.functional``).

OPT is different from Llama in these items:
  - Learned absolute position embeddings at row ``position + 2``. No RoPE.
  - LayerNorm with bias in place of RMSNorm.
  - Bias on the Q/K/V/O projections and on fc1/fc2.
  - A non-gated MLP: fc1 -> ReLU -> fc2.
  - Multi-head attention (one KV head for each query head).

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code shared with the dense models.
  # <-- MODEL-SPECIFIC: ...    OPT-specific code.

PARALLELISM SHARDING:
  TP-only:  Attention heads sharded, MLP intermediate sharded.
  Row-parallel biases (out_proj, fc2) are divided by the TP size, because each
  rank adds its copy before the TP reduction.
"""

import logging

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType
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

# The .bin checkpoint reader and the ReLU MLP of this folder. See each module.
from .checkpoints import TorchBinCheckpoint, has_safetensors_files
from .config import OPT_POSITION_OFFSET, OPTConfig
from .mlp import mlp as opt_mlp

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: Layer Normalization
# <-- MODEL-SPECIFIC: OPT uses full LayerNorm with bias (mean subtraction).
# =============================================================================


class OPTLayerNorm(nn.Module):
    """LayerNorm with weight and bias. Compute in float32, like HF OPT."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            hidden_states.to(torch.float32),
            self.weight.shape,
            self.weight.to(torch.float32),
            self.bias.to(torch.float32),
            self.eps,
        )
        return out.to(hidden_states.dtype)


# =============================================================================
# Section 2: Weight loaders
# <-- MODEL-SPECIFIC: OPT stores separate Q, K, V biases.
# =============================================================================


def _mha_qkv_bias_loader(
    q_size: int, kv_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Fuse the separate Q, K, V biases and take the rank shard of each.

    OPT is multi-head attention, so the K and V shards follow the Q shard.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, "Expected [Q, K, V] bias slices"
        q_slice, k_slice, v_slice = slices
        r = rank % num_shards
        return torch.cat(
            [
                q_slice[r * q_size : (r + 1) * q_size],
                k_slice[r * kv_size : (r + 1) * kv_size],
                v_slice[r * kv_size : (r + 1) * kv_size],
            ],
            dim=0,
        )

    return SafetensorsWeightLoader(transform=transform)


def _row_parallel_bias_loader(num_shards: int) -> SafetensorsWeightLoader:
    """Divide a row-parallel bias by the TP size in float32.

    The checkpoint is float16. A division in float16 rounds a small bias value
    to a float16 subnormal, and the cast to bfloat16 then rounds a second time.
    The division in float32 is exact, so the parameter gets one rounding only.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "Expected one bias slice"
        return slices[0][:].to(torch.float32) / num_shards

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, biased projections, no RoPE)
# =============================================================================


class OPTAttention(nn.Module):
    """Multi-head attention with TP head sharding and biased projections.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused megakernel with TP all-reduce

    <-- MODEL-SPECIFIC:
    - MHA: num_key_value_heads == num_attention_heads
    - Bias on Q/K/V and out_proj
    - No RoPE (the position information comes from the learned embedding)
    """

    def __init__(self, config: OPTConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        # HF OPT multiplies Q by head_dim**-0.5 after the bias add. This is the
        # same as a softmax scale of head_dim**-0.5 on Q @ K^T.
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding calculation (MHA: no KV replication) <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size
        self.num_kv_replicas = 1

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = q_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )
        self.o_proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach weight loaders for checkpoint -> parameter transformation."""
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
            _mha_qkv_bias_loader(self.q_size, self.kv_size, self.world_size),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        # >>> PARALLELISM: Row-parallel bias. Each rank adds bias / TP, so the
        # TP reduction adds the full bias one time. <<<
        set_weight_loader(self.o_proj_bias, _row_parallel_bias_loader(self.world_size))

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill path or the decode path from the metadata."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(hidden_states, positions, attn_metadata)

        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, positions, attn_metadata)

    # -- Prefill path ---------------------------------------------------------

    def write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the K/V of the prefill tokens into the paged cache.

        The cache of a rank is ``[num_blocks, kv_heads, block_size, head_dim]``.
        ``paged_slot_indices`` sends a padding slot (``-1``) to the null block
        0, so a padding token never writes over the KV of a live sequence. A
        plain ``slot_mapping // block_size`` would give block -1, the last
        block of the cache.

        Args:
            k: ``[kv_heads, T, head_dim]`` keys.
            v: ``[kv_heads, T, head_dim]`` values.
            slot_mapping: ``[T]`` flat cache slots, ``-1`` for padding.
            block_size: Tokens per cache block.
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        # Row i of the flattened K/V is head i // T and token i % T.
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: full-sequence attention with flash attention.

        Pipeline:
        1. QKV projection with bias   >>> PARALLELISM: TP sharded heads <<<
        2. KV cache update            >>> PARALLELISM: per-rank cache <<<
        3. Flash attention (causal)
        4. Output projection with bias, then reduce-scatter
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection -------------------------------------------
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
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

        # -- Step 2: Update KV Cache -----------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self.write_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 3: Attention ------------------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend over KV cache segments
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
            q_flash = q.transpose(1, 2)  # [Nh, Dh, T]
            k_flash = k.transpose(1, 2)  # [Nh, Dh, T]
            v_flash = v  # [Nh, T, Dh]

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        # -- Step 4: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(
            attn_output, self.o_proj_weight, self.o_proj_bias.unsqueeze(0)
        )  # [1, T, H]
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object,
    ):
        """Decode: fused megakernel for single-token generation.

        >>> PARALLELISM: The megakernel handles TP internally. <<<

        <-- MODEL-SPECIFIC: cos=None and sin=None skip RoPE in the kernel. The
        kernel adds the QKV bias and the out_proj bias.

        The call passes vLLM's shared 2D block table. ``NF.attention_decode``
        converts it to the per-head table of the kernel when the KV head count
        per rank is larger than 1, and its torch fallback reads the 4D cache
        with the 2D table.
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
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            # The mask layout follows the KV head count of the cache that the
            # decode kernel reads.
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )

        active_blocks_table = block_table.to(torch.int32)

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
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
            bias_out=self.o_proj_bias.unsqueeze(0),
            transposed_out=False,
            out_in_sb=False,
        )

        # The kernel returns K_new as [d_head, B, kv_heads, S]. The torch
        # fallback merges the batch axis and the head axis into
        # [d_head, B * kv_heads, S]. Restore the 4D layout that scatter_new_kv
        # reads.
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

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense, non-gated)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (fc1 -> ReLU -> fc2 with bias)
# =============================================================================


class OPTMLP(nn.Module):
    """Non-gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - fc1: hidden -> ffn_dim/TP per rank (column parallel)
    - fc2: ffn_dim/TP -> hidden per rank (row parallel, bias / TP)

    <-- MODEL-SPECIFIC: ``opt_mlp`` (``src/mlp.py``) with ``skip_gate=True``
    computes ``relu(x @ fc1 + b1) @ fc2 + b2``. It runs the plugin's
    ``NF.mlp`` kernel path when the kernel can run, and a PyTorch path with
    ReLU otherwise. The call gives fc1 and b1 in the gate slots as well as in
    the up slots.
    """

    def __init__(self, config: OPTConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.ffn_dim // self.world_size
        dtype = config.torch_dtype

        self.fc1_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        self.fc2_bias = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights and biases. <<<"""
        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(self.fc2_bias, _row_parallel_bias_loader(self.world_size))

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # fc1 and fc1_bias go in both the gate slots and the up slots, so the
        # MLP computes relu(x @ fc1 + b1) @ fc2 + b2 whichever of the two slots
        # a kernel path reads with skip_gate=True.
        fc1_bias = self.fc1_bias.unsqueeze(0)
        output = opt_mlp(
            hidden_states,
            self.fc1_weight,
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.ReLU,
            gate_b=fc1_bias,
            up_b=fc1_bias,
            down_b=self.fc2_bias.unsqueeze(0),
        )

        # >>> PARALLELISM: Combine TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-LayerNorm (do_layer_norm_before=True)
# =============================================================================


class OPTDecoderLayer(nn.Module):
    """Single OPT decoder layer.

    Architecture (MODEL-SPECIFIC):
        x -> LayerNorm -> Attention -> residual -> LayerNorm -> MLP -> residual
    """

    def __init__(self, config: OPTConfig, layer_idx: int):
        super().__init__()
        self.self_attn_layer_norm = OPTLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.self_attn = OPTAttention(config, layer_idx=layer_idx)
        self.final_layer_norm = OPTLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.mlp = OPTMLP(config)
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
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP chunking / gathering) +
#        MODEL-SPECIFIC (learned position embedding, final LayerNorm)
# =============================================================================


class OPTModel(nn.Module):
    """OPT decoder backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill, the token embedding returns the local T/TP slice of this
    rank. The position embedding uses the same slice of ``positions``.
    During decode, each rank processes all tokens.
    """

    def __init__(self, config: OPTConfig):
        super().__init__()
        self.config = config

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
            ),
        )

        # <-- MODEL-SPECIFIC: Learned position embedding, replicated on each rank.
        self.max_positions = config.max_position_embeddings
        self.embed_positions_weight = nn.Parameter(
            torch.empty(
                config.max_position_embeddings + OPT_POSITION_OFFSET,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self.layers = nn.ModuleList(
            [OPTDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.final_layer_norm = OPTLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )

    def _local_positions(
        self, positions: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the SP slice of ``positions`` that matches the token slice."""
        if self.world_size == 1:
            return positions
        chunks = positions.view(self.world_size, -1)
        if rank is None:
            return chunks[self.rank]
        return torch.index_select(chunks, 0, rank.view(-1).to(torch.int64)).view(-1)

    def embed_positions(self, positions: torch.Tensor) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: HF OPT reads row ``position + 2``. Clamp the
        # position so that a padded slot cannot read out of range.
        pos = positions.to(torch.int64).clamp(min=0, max=self.max_positions - 1)
        return F.embedding(pos + OPT_POSITION_OFFSET, self.embed_positions_weight)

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
        local_positions = (
            self._local_positions(positions, rank) if is_prefill else positions
        )
        hidden_states = hidden_states + self.embed_positions(local_positions).to(
            hidden_states.dtype
        )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.final_layer_norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


def validate_tp_size(config: OPTConfig, tp: int) -> None:
    """Raise a ValueError when the TP size cannot shard the model.

    The implementation supports an even head count per rank only, and the MLP
    and the vocabulary must divide by the TP size. For facebook/opt-125m (12
    heads, vocab 50272), TP 1 and TP 2 are legal.

    Example:
        >>> validate_tp_size(OPTConfig(), 2)
    """
    heads = config.num_attention_heads
    if heads % tp != 0 or (heads // tp) % 2 != 0:
        raise ValueError(
            f"OPT num_attention_heads ({heads}) gives an odd or fractional head "
            f"count for each rank at TP={tp}. This implementation supports only "
            "an even head count per rank. Use a different TP size."
        )
    if config.ffn_dim % tp != 0 or config.vocab_size % tp != 0:
        raise ValueError(
            f"OPT ffn_dim ({config.ffn_dim}) or vocab_size ({config.vocab_size}) "
            f"does not divide by TP={tp}. Use a different TP size."
        )


class OPTForCausalLM(nn.Module):
    """OPT model with a language modeling head.

    >>> PARALLELISM: Column-parallel linear for LM head <<<

    <-- MODEL-SPECIFIC: OPT ties lm_head to embed_tokens. The lm_head is a
    separate vocab-sharded parameter that loads the embed_tokens tensor.
    """

    def __init__(self, config: OPTConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size)

        self.model = OPTModel(config)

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
                "OPT does not support inputs_embeds. Give input_ids instead."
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
                f"({self.world_size}) larger than world_size. Use a prefill "
                "bucket that SP can split."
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
        config = OPTConfig.from_configs(hf_config, neuron_config)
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
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def _open_checkpoint(checkpoint_path: str, cache_dir: str | None):
        """Open the checkpoint. Use the ``.bin`` reader when no safetensors exist."""
        if has_safetensors_files(checkpoint_path, cache_dir):
            return SafetensorsCheckpoint(checkpoint_path, cache_dir)
        logger.info(
            "No safetensors files found for %s. Load the pytorch_model*.bin files.",
            checkpoint_path,
        )
        return TorchBinCheckpoint(checkpoint_path, cache_dir)

    @staticmethod
    def _checkpoint_prefix(tensor_names: set[str]) -> str:
        """Return the checkpoint key prefix of the decoder tensors."""
        for prefix in ("model.decoder.", "decoder."):
            if f"{prefix}embed_tokens.weight" in tensor_names:
                return prefix
        raise RuntimeError(
            "OPT checkpoint has no decoder.embed_tokens.weight tensor. "
            "Make sure that the checkpoint is an OPTForCausalLM checkpoint."
        )

    def build_weight_mappings(self, prefix: str) -> dict[str, str | list[str]]:
        """Map each model parameter name to its checkpoint key(s)."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": f"{prefix}embed_tokens.weight",
            "model.embed_positions_weight": f"{prefix}embed_positions.weight",
            "model.final_layer_norm.weight": f"{prefix}final_layer_norm.weight",
            "model.final_layer_norm.bias": f"{prefix}final_layer_norm.bias",
            # Tied embeddings: load lm_head from the embed_tokens tensor.
            "lm_head.weight": f"{prefix}embed_tokens.weight",
        }
        for layer_id in range(len(self.model.layers)):
            dst = f"model.layers.{layer_id}"
            src = f"{prefix}layers.{layer_id}"
            attn = f"{src}.self_attn"
            mappings[f"{dst}.self_attn.qkv_proj_weight"] = [
                f"{attn}.q_proj.weight",
                f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight",
            ]
            mappings[f"{dst}.self_attn.qkv_proj_bias"] = [
                f"{attn}.q_proj.bias",
                f"{attn}.k_proj.bias",
                f"{attn}.v_proj.bias",
            ]
            mappings[f"{dst}.self_attn.o_proj_weight"] = f"{attn}.out_proj.weight"
            mappings[f"{dst}.self_attn.o_proj_bias"] = f"{attn}.out_proj.bias"
            for norm in ("self_attn_layer_norm", "final_layer_norm"):
                mappings[f"{dst}.{norm}.weight"] = f"{src}.{norm}.weight"
                mappings[f"{dst}.{norm}.bias"] = f"{src}.{norm}.bias"
            mappings[f"{dst}.mlp.fc1_weight"] = f"{src}.fc1.weight"
            mappings[f"{dst}.mlp.fc1_bias"] = f"{src}.fc1.bias"
            mappings[f"{dst}.mlp.fc2_weight"] = f"{src}.fc2.weight"
            mappings[f"{dst}.mlp.fc2_bias"] = f"{src}.fc2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP shard of each parameter from the checkpoint.

        The facebook/opt checkpoints are float16. The loader casts each tensor
        to the bfloat16 parameter dtype. A missing tensor raises an error.
        """
        checkpoint = self._open_checkpoint(checkpoint_path, cache_dir)
        prefix = self._checkpoint_prefix(checkpoint.get_tensor_names())
        mappings = self.build_weight_mappings(prefix)

        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        rank_sharded = result.state_dict

        # lm_head.weight is a tied copy of embed_tokens.weight. Any other
        # unused tensor is a mapping error.
        unexpected = [k for k in result.unexpected_keys if k not in ("lm_head.weight",)]
        if unexpected:
            raise RuntimeError(
                f"OPT checkpoint has tensors with no parameter: {unexpected[:8]}. "
                "Update build_weight_mappings."
            )

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
