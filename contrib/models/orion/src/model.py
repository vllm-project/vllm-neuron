# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Orion BF16 Implementation
=========================

Implementation of Orion (``OrionForCausalLM``, for example Orion-14B-Base)
for the native Neuron backend. The layer structure, the parallelism and the
kernel calls follow the BF16 dense decoders of vLLM Neuron 0.32.0.1.3.0
(``vllm_neuron/model/llama3/model.py``, and the decode path with more than
one KV head per rank of ``vllm_neuron/model/qwen3/model.py``).

Differences from the Llama decoder (HF ``modeling_orion.py``):

- Each norm (input, post-attention and final) is ``nn.LayerNorm`` with a
  weight and a bias, not RMSNorm. The decode megakernel fuses only RMSNorm, so
  the decoder layer applies the input norm before the kernel.
- Multi-head attention: 40 query heads and 40 KV heads. Every TP degree that
  this model accepts keeps 2 or more KV heads on each rank, so decode uses the
  4D paged KV cache with a per-head kernel mapping.
- The default rotate-half RoPE with ``rope_theta`` 10000. No scaling.
- No projection biases, a SiLU gated MLP and an untied LM head.

Supported parallelism: TP, with sequence parallelism (SP) in prefill.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code, the same as in the dense
                                decoders of the plugin.
  # <-- MODEL-SPECIFIC: ...    Orion-specific code.

PARALLELISM SHARDING:
  Attention heads sharded (query and KV heads together), MLP intermediate
  sharded, vocabulary sharded for the embedding and the LM head.

KERNELS (main compute path):
  Prefill attention:  NF.qkv_proj (fused RoPE) -> NF.flash_attention, or
                      NF.segmented_attention for a chunked prefill -> NF.o_proj
  Decode attention:   NF.gen_attention_decode_mask, then NF.attention_decode
                      (fused QKV, RoPE, attention and output projection), then
                      scatter_new_kv for the KV cache write
  Prefill/decode MLP: NF.mlp
"""

import logging

import torch
import torch.nn.functional as F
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
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .bin_checkpoint import TorchBinCheckpoint, resolve_checkpoint_dir
from .config import OrionConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: Layer Normalization
# <-- MODEL-SPECIFIC: Orion uses LayerNorm (mean subtraction and a bias).
# =============================================================================


class OrionLayerNorm(nn.Module):
    """LayerNorm with a weight and a bias, as the ``nn.LayerNorm`` of HF Orion.

    The statistics, the scale and the bias are computed in FP32, and the
    result is cast back to the input dtype, as the PyTorch CPU kernel does
    for a BF16 input.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        out = F.layer_norm(
            hidden_states.to(torch.float32),
            self.weight.shape,
            self.weight.to(torch.float32),
            self.bias.to(torch.float32),
            self.variance_epsilon,
        )
        return out.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: default RoPE (rotate_half), rope_theta 10000, no scaling.
# =============================================================================


class OrionRotaryEmbedding(nn.Module):
    """Rotary Position Embedding with the default frequencies.

    The frequencies and the angles are computed in FP32, then cast to the
    activation dtype, as in the HF model. The forward pass makes the
    frequency tensor on the target device, so that torch.compile does not
    capture a CPU constant.
    """

    def __init__(self, config: OrionConfig):
        super().__init__()
        self.rope_theta = float(config.rope_theta)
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
        """Compute the cos/sin embeddings for the given positions.

        Returns:
            cos, sin: both of shape [T, head_dim]
        """
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, no bias, no sinks, no sliding window)
# =============================================================================


def attention_head_split(
    num_attention_heads: int, num_key_value_heads: int, world_size: int
) -> tuple[int, int]:
    """Return the per-rank (query heads, KV heads) of a TP degree.

    >>> PARALLELISM: Each rank holds ``num_attention_heads / world_size``
    query heads and ``num_key_value_heads / world_size`` KV heads. <<<

    <-- MODEL-SPECIFIC: Orion has one KV head per query head. The decode path
    writes the KV cache through ``scatter_new_kv``, which needs 2 or more KV
    heads on each rank, so the TP degree must leave at least 2.

    Raises:
        ValueError: The TP degree does not divide the query or the KV heads,
            or it leaves fewer than 2 KV heads on a rank.

    Example:
        >>> attention_head_split(40, 40, 8)  # Orion-14B-Base at TP 8
        (5, 5)
    """
    if num_attention_heads % world_size != 0:
        raise ValueError(
            f"num_attention_heads ({num_attention_heads}) is not divisible by "
            f"the TP size ({world_size}). Use a TP size that divides it."
        )
    if num_key_value_heads % world_size != 0:
        raise ValueError(
            f"num_key_value_heads ({num_key_value_heads}) is not divisible by "
            f"the TP size ({world_size}). Use a TP size that divides it."
        )
    kv_per_rank = num_key_value_heads // world_size
    if kv_per_rank < 2:
        raise ValueError(
            f"The TP size {world_size} leaves {kv_per_rank} KV head on each "
            f"rank. Orion on Neuron needs 2 or more. Use a TP size of at most "
            f"{num_key_value_heads // 2}."
        )
    return num_attention_heads // world_size, kv_per_rank


class OrionAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - Prefill: all-gather input -> QKV proj with fused RoPE -> attention
      -> O proj -> reduce-scatter
    - Decode: fused megakernel, KV cache scatter, TP all-reduce

    <-- MODEL-SPECIFIC:
    - MHA: Orion-14B-Base has 40 query heads and 40 KV heads of size 128
    - No attention bias, no sinks, no sliding window
    - Default RoPE (rotate_half style)
    """

    def __init__(self, config: OrionConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding calculation <<<
        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
        ) = attention_head_split(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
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
        """Attach weight loaders for checkpoint -> parameter transformation.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        <-- MODEL-SPECIFIC: Orion stores separate Q, K, V weights (no bias).
        """
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=1,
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

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Send the call to the prefill path or the decode path.

        >>> PARALLELISM: Dispatch logic <<<
        - Prefill: all-gather for SP before attention, reduce-scatter after
        - Decode: fused megakernel, all-reduce after
        """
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

    def _write_paged_kv_cache(self, k, v, slot_mapping, block_size):
        """Write K/V ([Nkv, T, Dh]) to the paged cache at ``slot_mapping``.

        A padding token has the slot PAD_SLOT_ID (-1). ``paged_slot_indices``
        sends it, and any slot past the cache, to the null block, so the write
        cannot reach the KV of a live sequence or leave the cache.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_slots = slot_mapping.shape[0]
        nkh = self.num_key_value_heads_per_rank

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        # K/V rows are head-major: row i is head i // T and token i % T.
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(num_slots)
        index = (
            block_indices.repeat(nkh),
            head_indices,
            position_indices.repeat(nkh),
        )
        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: attention over the prompt tokens of this step.

        Pipeline:
        1. QKV projection with fused RoPE  >>> PARALLELISM: TP sharded heads <<<
        2. KV cache update                 >>> PARALLELISM: per-rank cache <<<
        3. Flash attention, or segmented attention over the cached context
        4. Output projection               >>> PARALLELISM: reduce-scatter <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # <-- MODEL-SPECIFIC: The RoPE tables go into the qkv_proj kernel. The
        # kernel applies the rotate_half RoPE to Q and K.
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
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

        if kv_segment_size:
            # Segmented prefill: this chunk attends to the earlier chunks
            # through the paged KV cache, and to itself causally.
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
            # Single-step prefill: causal attention over the tokens of this
            # step. The factory refuses a chunked prefill without segments.
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dh, T]
                k.transpose(1, 2),  # [Nh, Dh, T]
                v,  # [Nh, T, Dh]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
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
        """Decode: fused megakernel for token generation.

        >>> PARALLELISM: The megakernel computes the per-rank heads; the
        O-proj partials are summed across TP. <<<

        <-- MODEL-SPECIFIC: No sink tokens, no sliding window, no attention
        bias, no input RMSNorm in the kernel (Orion uses LayerNorm).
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
            f"decode token count ({tokens}) must be a multiple of the batch size ({B})"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        # Prepare RoPE for megakernel format: [T, Hd] -> [Hd/2, B, S]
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

        # Standard causal mask, no sliding window. The kernel folds the KV
        # heads of the 4D cache into the batch, so the mask is built for the
        # KV head count of the cache.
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

        # >>> PARALLELISM: Fused megakernel with TP-sharded weights <<<
        # The 4D cache keeps nkh >= 2 KV heads per rank. attention_decode
        # builds the per-head kernel block table from vLLM's shared 2D table.
        # It returns the new K/V (update_cache=False), and scatter_new_kv
        # writes them; it maps a padding slot (-1) to the null block.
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
            active_blocks_table=block_table.to(torch.int32),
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

        # The NKI kernel returns K_new as [d_head, B, nkh, S]. The torch
        # fallback returns [d_head, B * nkh, S], the same values in the same
        # order, so a reshape gives scatter_new_kv its 4D layout.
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

        # >>> PARALLELISM: Sum the O-proj partials across TP <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SiLU gate/up/down, no bias)
# =============================================================================


class OrionMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather -> compute -> reduce-scatter (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC: down(silu(gate) * up), no bias.
    """

    def __init__(self, config: OrionConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not "
                f"divisible by the TP size ({self.world_size}). Use a TP size "
                f"that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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
        """>>> PARALLELISM: SP all-gather/reduce-scatter in prefill, all-reduce in decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm LayerNorm, residual connections as in Llama
# =============================================================================


class OrionDecoderLayer(nn.Module):
    """Single Orion transformer decoder layer.

    hidden -> LayerNorm -> Attention -> residual -> LayerNorm -> MLP -> residual
    """

    def __init__(self, config: OrionConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = OrionLayerNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = OrionLayerNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = OrionAttention(config, layer_idx=layer_idx)
        self.mlp = OrionMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_decode = (
            attn_metadata[layer_name]["max_query_len"]
            <= attn_metadata[layer_name]["decode_token_threshold"]
        )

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
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class OrionModel(nn.Module):
    """Orion transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - After embedding: chunk sequence across TP ranks (each gets T/world_size)
    - After all layers: all-gather to reconstruct full sequence
    During decode:
    - No SP; all ranks process all tokens
    """

    def __init__(self, config: OrionConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding. Its own weight loader
        # shards the checkpoint rows on the vocabulary dim. <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                OrionDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final LayerNorm (weight and bias)
        self.norm = OrionLayerNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = OrionRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        # Pass ``rank`` so the vocab-shard offsets stay runtime tensor ops, and
        # every rank traces the same graph. The runner always gives it; None
        # is for CPU tests that drive this forward directly.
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

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head and Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class OrionForCausalLM(nn.Module):
    """Orion model with language modeling head.

    >>> PARALLELISM: Column-parallel linear for LM head <<<

    <-- MODEL-SPECIFIC: Orion-14B-Base has an untied lm_head with 84608 rows.
    The factory refuses a tied config.
    """

    def __init__(self, config: OrionConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: The LM head and the embedding shard the vocabulary
        # into equal parts. <<<
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"size ({self.world_size}). Use a TP size that divides it."
            )

        self.model = OrionModel(config)

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        # Gather logits if max_logprobs != 0 OR if debug logits is enabled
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
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Orion on Neuron does not support prompt embeddings "
                "(inputs_embeds). Send token ids."
            )

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        is_prefill = (
            attn_metadata[first_layer_name]["max_query_len"]
            > attn_metadata[first_layer_name]["decode_token_threshold"]
        )

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not a multiple of world_size "
                f"({self.world_size}) larger than world_size. SP needs this length."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # -- No on-device sampling: return the gathered logits directly -------
        if self.on_device_sampling_config is None:
            return logits

        # -- On-device sampling -----------------------------------------------
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = OrionConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self) -> KVSpec:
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
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != v_cache.dim():
                # A packed FP8 K cache has one more dim than V.
                raise NotImplementedError(
                    f"{layer_name}: a packed FP8 K cache was allocated, and "
                    f"Orion on Neuron keeps the KV cache in bfloat16. Unset "
                    f"fp8_packed_kv."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter names to HF checkpoint keys.

        <-- MODEL-SPECIFIC: Parameters that are not in this map load from the
        checkpoint key with the same name: ``model.embed_tokens.weight``,
        ``model.norm.{weight,bias}``, ``lm_head.weight`` and the LayerNorm
        ``weight`` and ``bias`` of each layer.
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            # Separate Q, K, V -> fused QKV
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_proj.weight"
            )
            mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights of this rank from the HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<

        <-- MODEL-SPECIFIC: Orion checkpoints ship PyTorch ``.bin`` shards,
        which ``TorchBinCheckpoint`` (``bin_checkpoint.py``) reads. For a Hub
        model id the files come from the revision of the engine config
        (``--revision``).
        """
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        model_config = getattr(vllm_config, "model_config", None)
        revision = getattr(model_config, "revision", None)
        checkpoint_dir = resolve_checkpoint_dir(checkpoint_path, cache_dir, revision)

        result = TorchBinCheckpoint(checkpoint_dir).load_sharded(
            self.rank, self, self.checkpoint_mappings(), device
        )
        state_dict = result.state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in state_dict.items():
            if tensor.dtype != target_dtype:
                state_dict[name] = tensor.to(target_dtype)

        # The only checkpoint tensors without a parameter are the RoPE
        # inv_freq buffers, which the model computes.
        unused = [
            k for k in result.unexpected_keys if not k.endswith("rotary_emb.inv_freq")
        ]
        if unused:
            raise RuntimeError(
                f"The checkpoint has {len(unused)} tensors that no Orion "
                f"parameter uses, for example {unused[:4]}. Check that the "
                f"checkpoint is an Orion checkpoint."
            )

        self.load_state_dict(state_dict, strict=False, assign=True)
