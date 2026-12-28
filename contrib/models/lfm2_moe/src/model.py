# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
LFM2-MoE BF16 Implementation
============================

Implementation of LFM2-MoE (LiquidAI/LFM2-8B-A1B) for vLLM on Neuron.

Supported parallelism: TP and SP, with EP for the routed experts.
Reference model: LiquidAI/LFM2-8B-A1B. 24 layers. 18 layers use a gated short
convolution (ShortConv) mixer and 6 layers use GQA attention with per-head
QK-norm. Layers 0 and 1 have a dense SwiGLU FFN. The other layers have 32
routed experts with sigmoid top-4 routing.

Target topology: TP=16 on one trn2.48xlarge with ``--enable-expert-parallel``
(EP=16, 2 local experts for each rank, full expert intermediate size 1792).
Without EP the expert intermediate shard is 112, and the MoE prefill kernel
needs 128 or more.

ShortConv state:
  The conv layer keeps the ``B * x`` value of each token in a paged cache
  entry. The layer registers a normal ``LayerSpec`` with one head of
  ``C / 2`` channels. The K half holds channels ``0 .. C/2`` and the V half
  holds channels ``C/2 .. C``. Prefill and decode read the ``K - 1`` previous
  positions through the block table, so a later prefill chunk resumes from
  the cache. The ``B * x`` value of a token depends only on that token and
  the layers below it, the same as K and V, so a cached block holds the conv
  state of its tokens.

  At TP 16, ``C / 2`` is 64, the head size of the attention layers, so every
  layer has the same KV page.

Engine side: this class does not declare vLLM's ``IsHybrid`` interface.
vLLM treats the model as an attention model, and the scheduler manages the
conv state as normal KV blocks.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    LFM2-MoE-specific.
"""

import logging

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
from vllm_neuron.functional.moe.moe_tkg import (
    _can_use_kernel as _can_use_moe_tkg_kernel,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

from .config import Lfm2MoeConfig
from .short_conv import short_conv_decode, short_conv_prefill

logger = logging.getLogger(__name__)

# Token block size of the blockwise MoE prefill kernel (same as GPT-OSS).
_MOE_CTE_BLOCK_SIZE = 256


def layer_cache_name(config: Lfm2MoeConfig, layer_idx: int) -> str:
    """Return the KV-cache layer name of layer ``layer_idx``.

    An attention layer uses ``layers.{i}.self_attn``. A conv layer uses
    ``layers.{i}.conv``. The runner keys ``attn_metadata`` by this name.
    """
    if config.is_attention_layer(layer_idx):
        return f"layers.{layer_idx}.self_attn"
    return f"layers.{layer_idx}.conv"


def _phase(attn_metadata: dict, layer_name: str) -> str:
    md = attn_metadata[layer_name]
    if md["max_query_len"] <= md["decode_token_threshold"]:
        return "decode"
    return "prefill"


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: LFM2 casts the normalized value to the input dtype
#     before the multiply by the weight (Lfm2MoeRMSNorm).
# =============================================================================


class Lfm2MoeRMSNorm(nn.Module):
    """RMSNorm with the HF LFM2 cast order: ``w * norm(x.float()).to(x.dtype)``."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Standard RoPE (rotate_half), rope_theta = 1_000_000.
# =============================================================================


class Lfm2MoeRotaryEmbedding(nn.Module):
    """Standard RoPE. LFM2-8B-A1B has no rope_scaling."""

    def __init__(self, config: Lfm2MoeConfig):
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
        freqs = (inv_freq[:, None] @ position_ids[None, :].float()).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Same structure as Qwen3Attention: per-head QK-norm before RoPE, no bias.
# Prefill: NF.qkv_proj -> NF.flash_attention / NF.segmented_attention ->
#          NF.o_proj. Decode: NF.qkv_proj -> NF.attention_decode megakernel
#          with a 0/1 selection W_qkv (nkh == 1).
# =============================================================================

_DECODE_P_MAX = 128


def pad_decode_block_table(
    block_table: torch.Tensor, block_size: int, num_heads: int, s_active: int
) -> torch.Tensor:
    """Pad the decode block table to a shape that the decode kernels accept.

    The decode mask kernel and the attention kernel shard s_prior across the
    logical cores when they cannot shard the batch. Then s_prior must be a
    multiple of ``lnc * 128``. The runner aligns the block row to 128 tokens
    only, for example 1088 tokens give 1152. This function adds ``-1`` sentinel
    blocks until s_prior is a valid multiple. The mask hides the added slots,
    because their positions are after each active position.

    Args:
        block_table: Decode block table ``[B, num_blocks]``.
        block_size: Number of tokens in each KV block.
        num_heads: Number of query heads on this rank.
        s_active: Number of active decode tokens in each sequence.

    Returns:
        The int32 block table, with ``-1`` columns added where necessary.

    Example:
        >>> table = torch.zeros(1, 36, dtype=torch.int32)
        >>> pad_decode_block_table(table, 32, 2, 1).shape  # at LNC2
        torch.Size([1, 40])
    """
    block_table = block_table.to(torch.int32)
    bs, num_blocks = block_table.shape
    s_prior = num_blocks * block_size
    lnc = get_logical_nc_config()
    shard_tokens = lnc * _DECODE_P_MAX
    # Mirror the sharding choice of gen_mask_tkg_hbm (see _resize_block_len).
    batch_sharded = bs % lnc == 0 and (
        bs * num_heads * s_active >= _DECODE_P_MAX or s_prior <= shard_tokens
    )
    if batch_sharded or s_prior < shard_tokens or s_prior % shard_tokens == 0:
        return block_table
    if shard_tokens % block_size != 0:
        return block_table
    padded_tokens = -(-s_prior // shard_tokens) * shard_tokens
    extra = (padded_tokens - s_prior) // block_size
    pad = torch.full((bs, extra), -1, dtype=torch.int32, device=block_table.device)
    return torch.cat([block_table, pad], dim=1)


class Lfm2MoeAttention(nn.Module):
    """GQA attention with TP head sharding and per-head QK-norm."""

    def __init__(self, config: Lfm2MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = layer_cache_name(config, layer_idx)
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not divide "
                f"by the tensor-parallel size ({self.world_size}). Use a "
                f"tensor-parallel size that divides the head count."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        # The decode path supports one KV head for each rank. A TP degree of at
        # least the KV-head count gives that, with each KV head replicated
        # TP / num_key_value_heads times.
        if (
            self.world_size < self.num_key_value_heads
            or self.world_size % self.num_key_value_heads != 0
        ):
            raise ValueError(
                f"LFM2-MoE decode supports 1 KV head for each rank. Use a "
                f"tensor-parallel size that is a multiple of num_key_value_heads "
                f"({self.num_key_value_heads}), not {self.world_size}."
            )
        self.num_key_value_heads_per_rank = 1
        self.num_kv_replicas = self.world_size // self.num_key_value_heads
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_size = q_size + 2 * kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]
        # The decode megakernel takes ``[q, k, v]`` as its input X, and X
        # needs a width that is a multiple of 128 (forward_decode).
        self.decode_kernel_width = -(-self.qkv_size // _DECODE_P_MAX) * _DECODE_P_MAX

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # <-- MODEL-SPECIFIC: per-head QK-norm (HF names q_layernorm/k_layernorm)
        self.q_layernorm = Lfm2MoeRMSNorm(self.head_dim, config.norm_eps, self.dtype)
        self.k_layernorm = Lfm2MoeRMSNorm(self.head_dim, config.norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None

        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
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
                shard_size=q_size,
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
        if _phase(attn_metadata, self.layer_name) == "decode":
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def qkv_norm_rope(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Project Q, K and V, normalize Q and K per head, then apply RoPE.

        Prefill and decode both call this, so the K that decode writes to the
        cache comes from the same computation as the K that prefill writes.

        Args:
            hidden_states: ``[T, hidden]`` in the model dtype.
            position_embeddings: ``(cos, sin)``, each ``[T, head_dim]``.

        Returns:
            ``[T, qkv_size]``: the ``q`` heads, the ``k`` head, then the ``v``
            head of this rank.
        """
        cos, sin = position_embeddings
        return NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_layernorm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_layernorm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_layernorm.weight.view(1, -1),
        ).squeeze(0)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        qkv = self.qkv_norm_rope(hidden_states, position_embeddings)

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

        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        cached_seq_len = md.get("cached_seq_len")
        kv_segment_size = md.get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_idx = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        blk_idx = block_indices.repeat(nkh)
        pos_idx = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (blk_idx, head_idx, pos_idx),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (blk_idx, head_idx, pos_idx),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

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
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None).squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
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
        """Decode: QKV with QK-norm and RoPE, then the decode megakernel.

        <-- MODEL-SPECIFIC: The pre-RoPE Q/K RMSNorm of the megakernel needs a
        head size of 128, and LFM2-MoE has a head size of 64. This path calls
        :meth:`qkv_norm_rope`, the QKV projection with the per-head QK-norm and
        RoPE that prefill uses. It puts ``[q, k, v]`` into the megakernel input
        X. The megakernel W_qkv is a 0/1 selection matrix, so its projection
        gives ``[q, k, v]`` again without a numerical change, and the
        megakernel runs with its QK-norm and RoPE off. The megakernel does the
        paged attention and the output projection.

        >>> PARALLELISM: TP all-reduce after the megakernel. <<<
        """
        md = attn_metadata[self.layer_name]
        slot_mapping = md["slot_mapping"]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]

        B = block_table.shape[0]
        tokens, _ = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count {tokens} is not a multiple of the batch size {B}."
        )
        # The mask and the attention kernel must see the same padded s_prior.
        active_blocks_table = pad_decode_block_table(
            block_table, block_size, self.num_attention_heads_per_rank, S_decode
        )
        max_blocks_per_seq = active_blocks_table.shape[1]
        nkh = self.num_key_value_heads_per_rank

        hidden_states = hidden_states.to(self.dtype)
        qkv = self.qkv_norm_rope(hidden_states, position_embeddings)
        width = self.decode_kernel_width
        if width > self.qkv_size:
            pad = torch.zeros(
                tokens,
                width - self.qkv_size,
                dtype=qkv.dtype,
                device=qkv.device,
            )
            qkv = torch.cat([qkv, pad], dim=-1)
        X = qkv.view(B, S_decode, width)
        # Row i of the selection matrix selects column i of X. The rows for
        # the zero padding are zero.
        W_select = torch.eye(
            width, self.qkv_size, dtype=self.dtype, device=hidden_states.device
        )

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=max_blocks_per_seq * block_size,
            start_pos=None,
            block_len=block_size,
        )

        k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
        v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=width,
            rmsnorm_X_enabled=False,
            W_qkv=W_select,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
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
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # Manual KV cache update (same layout as Qwen3, nkh == 1).
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_tokens = slot_mapping.shape[0]
        k_new = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(-1, self.head_dim)
        )
        v_new = V_new.transpose(0, 1).reshape(-1, self.head_dim)
        head_idx = torch.zeros(num_tokens, dtype=torch.long, device=X.device)
        self.k_cache.index_put_(
            (block_indices, head_idx, position_indices), k_new.to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (block_indices, head_idx, position_indices), v_new.to(self.v_cache.dtype)
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: ShortConv mixer
# <-- MODEL-SPECIFIC: in_proj -> (B, C, x) -> y = C * causal_conv(B * x) ->
#     out_proj. Channels shard over TP. The FIR state is the B * x value of
#     the K - 1 previous positions, in the paged cache.
# =============================================================================


def gather_conv_prior_prefill(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_position: torch.Tensor,
    num_prior: int,
    block_size: int,
) -> torch.Tensor:
    """Read the ``B * x`` values of the positions before a prefill chunk.

    Args:
        k_cache: ``[num_blocks, 1, block_size, C/2]``. Channels ``0 .. C/2``.
        v_cache: ``[num_blocks, 1, block_size, C/2]``. Channels ``C/2 .. C``.
        block_table_row: ``[max_blocks]`` block ids of the sequence.
        start_position: 0-d or 1-element position of the first chunk token.
        num_prior: ``K - 1``.
        block_size: Tokens in each cache block.

    Returns:
        ``[K - 1, C]``. Row ``j`` holds position ``start - (K - 1) + j``. A
        position before 0 gives zeros.
    """
    device = k_cache.device
    offsets = torch.arange(-num_prior, 0, dtype=torch.long, device=device)
    q = start_position.reshape(1).to(torch.long) + offsets  # [K-1]
    valid = q >= 0
    qc = q.clamp(min=0)
    col = (qc // block_size).clamp(max=block_table_row.shape[0] - 1)
    blk = block_table_row.to(torch.long).index_select(0, col)
    blk = blk.clamp(min=0, max=k_cache.shape[0] - 1)
    off = qc % block_size
    k_part = k_cache[blk, 0, off]  # [K-1, C/2]
    v_part = v_cache[blk, 0, off]
    prior = torch.cat([k_part, v_part], dim=-1)
    return torch.where(valid[:, None], prior, torch.zeros_like(prior))


def gather_conv_prior_decode(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    num_prior: int,
    block_size: int,
) -> torch.Tensor:
    """Read the ``B * x`` values of the ``K - 1`` positions before each decode token.

    Args:
        k_cache: ``[num_blocks, 1, block_size, C/2]``.
        v_cache: ``[num_blocks, 1, block_size, C/2]``.
        block_table: ``[N, max_blocks]``. A pad row can hold -1.
        positions: ``[N]`` position of the decode token of each sequence.
        num_prior: ``K - 1``.
        block_size: Tokens in each cache block.

    Returns:
        ``[K - 1, N, C]``. ``prior[j, n]`` holds position ``p_n - (K - 1) + j``.
        A position before 0 gives zeros.
    """
    device = k_cache.device
    offsets = torch.arange(-num_prior, 0, dtype=torch.long, device=device)
    q = positions.reshape(-1, 1).to(torch.long) + offsets[None, :]  # [N, K-1]
    valid = q >= 0
    qc = q.clamp(min=0)
    col = (qc // block_size).clamp(max=block_table.shape[1] - 1)
    blk = torch.gather(block_table.to(torch.long), 1, col)
    blk = blk.clamp(min=0, max=k_cache.shape[0] - 1)
    off = qc % block_size
    k_part = k_cache[blk, 0, off]  # [N, K-1, C/2]
    v_part = v_cache[blk, 0, off]
    prior = torch.cat([k_part, v_part], dim=-1)
    prior = torch.where(valid[:, :, None], prior, torch.zeros_like(prior))
    return prior.permute(1, 0, 2).contiguous()


def write_conv_state(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    bx: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
) -> None:
    """Write the ``B * x`` value of each token to its cache slot.

    A pad slot (-1) goes to the null block 0 through ``paged_slot_indices``.
    """
    half = k_cache.shape[-1]
    block_indices, position_indices = paged_slot_indices(
        slot_mapping, block_size, k_cache.shape[0]
    )
    head_idx = torch.zeros_like(block_indices)
    k_cache.index_put_(
        (block_indices, head_idx, position_indices), bx[:, :half].to(k_cache.dtype)
    )
    v_cache.index_put_(
        (block_indices, head_idx, position_indices), bx[:, half:].to(v_cache.dtype)
    )


class Lfm2MoeShortConv(nn.Module):
    """Gated short convolution mixer with TP channel sharding.

    >>> PARALLELISM: TP <<<
    - in_proj: hidden -> 3 * C per rank (B, C and x blocks of this rank)
    - conv weight: C channels per rank
    - out_proj: C per rank -> hidden, then reduce-scatter (prefill) or
      all-reduce (decode)
    """

    def __init__(self, config: Lfm2MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = layer_cache_name(config, layer_idx)
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.taps = config.conv_L_cache
        if config.conv_bias:
            raise ValueError(
                "LFM2-MoE ShortConv with conv_bias=True is not supported. "
                "Use a checkpoint with conv_bias=False."
            )

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.hidden_size % self.world_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) does not divide by the "
                f"tensor-parallel size ({self.world_size})."
            )
        self.channels = self.hidden_size // self.world_size
        if self.channels % 2 != 0:
            raise ValueError(
                f"ShortConv channel shard {self.channels} is odd. The cache "
                f"splits the shard into two equal halves."
            )
        self.cache_head_size = self.channels // 2

        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * self.channels, dtype=self.dtype)
        )
        self.conv_weight = nn.Parameter(
            torch.empty(self.channels, self.taps, dtype=self.dtype)
        )
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.channels, self.hidden_size, dtype=self.dtype)
        )

        self.k_cache = None
        self.v_cache = None

        channels = self.channels
        hidden = self.hidden_size

        def _in_proj_transform(slices, rank):
            # Checkpoint [3 * hidden, hidden] in the order B | C | x. Take the
            # channel rows of this rank from each block.
            w = slices[0]
            rows = [
                w[blk * hidden + rank * channels : blk * hidden + (rank + 1) * channels]
                for blk in range(3)
            ]
            return torch.cat(rows, dim=0).t()

        def _conv_transform(slices, rank):
            # Checkpoint [hidden, 1, K] -> [C, K] for this rank.
            w = slices[0][rank * channels : (rank + 1) * channels]
            return w.reshape(channels, -1)

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=_in_proj_transform)
        )
        set_weight_loader(
            self.conv_weight, SafetensorsWeightLoader(transform=_conv_transform)
        )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=channels,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _in_proj(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden3d = hidden_states.to(self.dtype).unsqueeze(0)
        return NF.qkv_proj(
            hidden=hidden3d,
            qkv_weights=self.in_proj_weight,
            bias=None,
            d_head=None,
        ).squeeze(0)

    def _out_proj(self, y_cm: torch.Tensor) -> torch.Tensor:
        # y_cm is channel-major [C, T]: the BNdS layout with N = 1, d = C.
        active = y_cm.reshape(1, 1, self.channels, -1)
        return NF.o_proj(active, self.out_proj_weight, None).squeeze(0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        md = attn_metadata[self.layer_name]
        block_size = md["block_size"]
        block_table = md["block_table_tensor"]
        slot_mapping = md["slot_mapping"]

        if _phase(attn_metadata, self.layer_name) == "decode":
            num_seqs = block_table.shape[0]
            if hidden_states.shape[0] != num_seqs:
                raise ValueError(
                    f"ShortConv decode got {hidden_states.shape[0]} tokens for "
                    f"{num_seqs} sequences. ShortConv decode supports one token "
                    f"for each sequence. Turn off speculative decoding."
                )
            bcx = self._in_proj(hidden_states)
            prior = gather_conv_prior_decode(
                self.k_cache,
                self.v_cache,
                block_table,
                positions,
                self.taps - 1,
                block_size,
            )
            y, bx = short_conv_decode(bcx, prior, self.conv_weight)
            write_conv_state(self.k_cache, self.v_cache, bx, slot_mapping, block_size)
            output = self._out_proj(y.t().contiguous())
            # >>> PARALLELISM: TP all-reduce <<<
            if self.world_size > 1:
                self.tp_group.all_reduce(output)
            return output

        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        bcx = self._in_proj(hidden_states)
        # Prefill holds one sequence. Pad tokens are at the tail, so
        # positions[0] is the first real position of the chunk.
        prior = gather_conv_prior_prefill(
            self.k_cache,
            self.v_cache,
            block_table[0],
            positions[0],
            self.taps - 1,
            block_size,
        )
        y_cm, bx = short_conv_prefill(bcx, prior, self.conv_weight)
        write_conv_state(self.k_cache, self.v_cache, bx, slot_mapping, block_size)
        output = self._out_proj(y_cm)
        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()


# =============================================================================
# Section 5: Dense MLP (layers 0 .. num_dense_layers - 1)
# <-- MODEL-SPECIFIC: w1 = gate, w3 = up, w2 = down, SiLU, no bias.
# =============================================================================


class Lfm2MoeDenseMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding (NF.mlp)."""

    def __init__(self, config: Lfm2MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        h = config.hidden_size
        i = self.intermediate_size_per_rank
        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(i, h, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=i,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=i,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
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
# Section 6: Sparse MoE
# <-- MODEL-SPECIFIC: sigmoid router, routing-only expert bias, top-4 with
#     renormalization, SiLU experts, post-scale by the routing weight.
# >>> PARALLELISM: GPT-OSS EP pattern. Prefill: NF.moe_cte (blockwise).
#     Decode: NF.moe_tkg in all-expert mode with the EP rank as rank_id. <<<
# =============================================================================


def lfm2_moe_route(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    expert_bias: torch.Tensor | None,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the LFM2-MoE routing (HF ``route_tokens_to_experts``).

    Args:
        hidden_states: ``[T, H]``.
        gate_weight: ``[E, H]`` router weight.
        expert_bias: ``[E]`` fp32 bias for the selection only, or None.
        top_k: Experts for each token.
        norm_topk_prob: Divide the top-k weights by their sum.
        routed_scaling_factor: Scale of the routing weights.

    Returns:
        ``(weights, indices)``, both ``[T, top_k]``. ``weights`` has the
        dtype of the router logits.
    """
    logits = torch.nn.functional.linear(hidden_states, gate_weight)
    scores = logits.sigmoid()
    selection = scores + expert_bias if expert_bias is not None else scores
    _, indices = torch.topk(selection, k=top_k, dim=-1)
    weights = torch.gather(scores, dim=1, index=indices).type_as(logits)
    if norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
    weights = weights * routed_scaling_factor
    return weights, indices


def dense_affinities(
    weights: torch.Tensor, indices: torch.Tensor, num_experts: int, dtype: torch.dtype
) -> torch.Tensor:
    """Scatter the top-k routing weights into a dense ``[T, E]`` tensor of zeros."""
    out = torch.zeros(weights.shape[0], num_experts, dtype=dtype, device=weights.device)
    return out.scatter(1, indices.to(torch.long), weights.to(dtype))


def local_experts_torch(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    local_affinities: torch.Tensor,
) -> torch.Tensor:
    """Torch fallback: run each local expert on every token and post-scale.

    Args:
        hidden_states: ``[T, H]``.
        gate_up_weight: ``[E_L, H, 2, I]``.
        down_weight: ``[E_L, I, H]``.
        local_affinities: ``[T, E_L]``. Zero for an expert the token did not select.

    Returns:
        ``[T, H]`` partial sum over the local experts.
    """
    out = torch.zeros(
        hidden_states.shape, dtype=torch.float32, device=hidden_states.device
    )
    for e in range(gate_up_weight.shape[0]):
        gate = hidden_states @ gate_up_weight[e, :, 0, :]
        up = hidden_states @ gate_up_weight[e, :, 1, :]
        expert_out = (torch.nn.functional.silu(gate) * up) @ down_weight[e]
        out = out + expert_out.float() * local_affinities[:, e : e + 1].float()
    return out.to(hidden_states.dtype)


class Lfm2MoeSparseMoe(nn.Module):
    """Routed experts with EP (or TP intermediate sharding without EP)."""

    def __init__(self, config: Lfm2MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        from vllm.config import get_current_vllm_config

        self.ep_enabled = (
            get_current_vllm_config().parallel_config.enable_expert_parallel
        )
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
            self.tp_degree = self.world_size
        if self.tp_degree not in (1, self.world_size) or (
            self.ep_degree * self.tp_degree != self.world_size
        ):
            raise ValueError(
                f"LFM2-MoE supports pure EP (EP = TP = {self.world_size}) or no EP. "
                f"Got EP {self.ep_degree} with expert TP {self.tp_degree}. "
                f"Set --enable-expert-parallel, or remove it."
            )
        if self.num_experts % self.ep_degree != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) does not divide by the EP "
                f"degree ({self.ep_degree})."
            )
        self.moe_group = self.tp_group
        self.num_local_experts = self.num_experts // self.ep_degree
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree

        h = self.hidden_size
        i = self.intermediate_size_per_rank
        e_l = self.num_local_experts
        self.gate_weight = nn.Parameter(
            torch.empty(self.num_experts, h, dtype=self.dtype)
        )
        # The expert bias stays fp32, the same as the HF buffer.
        self.expert_bias = (
            nn.Parameter(
                torch.zeros(self.num_experts, dtype=torch.float32),
                requires_grad=False,
            )
            if config.use_expert_bias
            else None
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(e_l, h, 2, i, dtype=self.dtype)
        )
        self.down_proj_weight = nn.Parameter(torch.empty(e_l, i, h, dtype=self.dtype))

        tp_degree = self.tp_degree

        def _gate_up_transform(slices, rank):
            # slices: w1 of each local expert, then w3 of each local expert.
            # Each HF slice is [I_full, H].
            if tp_degree == 1:
                rows = slice(None)
            else:
                rows = slice(rank * i, (rank + 1) * i)
            gates = torch.stack([s[rows].t() for s in slices[:e_l]], dim=0)
            ups = torch.stack([s[rows].t() for s in slices[e_l:]], dim=0)
            return torch.stack([gates, ups], dim=2)  # [E_L, H, 2, I]

        def _down_transform(slices, rank):
            # Each HF w2 slice is [H, I_full].
            if tp_degree == 1:
                cols = slice(None)
            else:
                cols = slice(rank * i, (rank + 1) * i)
            return torch.stack([s[:, cols].t() for s in slices], dim=0)

        set_weight_loader(
            self.gate_up_proj_weight,
            SafetensorsWeightLoader(transform=_gate_up_transform),
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=_down_transform)
        )

    def local_expert_ids(self) -> list[int]:
        """Return the global ids of the experts of this EP rank (for the loader)."""
        base = self.ep_rank * self.num_local_experts
        return list(range(base, base + self.num_local_experts))

    def _ep_rank_tensor(self, device: torch.device) -> torch.Tensor:
        # SPMD: read the EP rank from the stamped group tensor, not a Python int.
        if self.ep_degree <= 1:
            return torch.zeros(1, dtype=torch.int32, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.reshape(1).to(torch.int32)

    def _local_affinities(self, dense: torch.Tensor) -> torch.Tensor:
        if self.ep_degree <= 1:
            return dense
        local_ids = (
            torch.arange(self.num_local_experts, dtype=torch.int32, device=dense.device)
            + self._ep_rank_tensor(dense.device) * self.num_local_experts
        )
        return NF.get_local_expert_affinities(dense, local_ids)

    def _route(self, hidden_states: torch.Tensor):
        return lfm2_moe_route(
            hidden_states,
            self.gate_weight,
            self.expert_bias,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        if is_prefill:
            return self.forward_prefill(hidden_states, positions)
        return self.forward_decode(hidden_states)

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        # Router on the SP shard.
        weights, indices = self._route(hidden_states)
        affinities = dense_affinities(weights, indices, self.num_experts, torch.float32)

        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            affinities = self.tp_group.all_gather(affinities, dim=0)
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # True for a real token. Pad tokens are at the tail.
        last_real_idx = torch.argmax(positions)
        padding_mask = (
            torch.arange(positions.shape[0], device=positions.device) <= last_real_idx
        )

        affinities = self._local_affinities(affinities)
        (
            affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=affinities,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.top_k,
            block_size=_MOE_CTE_BLOCK_SIZE,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=_MOE_CTE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

        # >>> PARALLELISM: Combine expert results and return to SP layout <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.reduce_scatter(output, dim=0)
        return output

    def forward_decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        weights, indices = self._route(hidden_states)
        affinities = dense_affinities(weights, indices, self.num_experts, self.dtype)

        use_kernel = _can_use_moe_tkg_kernel(
            hidden_input=hidden_states, expert_down_weights=self.down_proj_weight
        )
        if use_kernel:
            output = NF.moe_tkg(
                hidden_input=hidden_states,
                expert_gate_up_weights=self.gate_up_proj_weight,
                expert_down_weights=self.down_proj_weight,
                expert_affinities=affinities,
                expert_index=indices.to(torch.int32),
                is_all_expert=True,
                rank_id=self._ep_rank_tensor(hidden_states.device).reshape(1, 1),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
            )
        else:
            # CPU or a kernel-ineligible dtype. moe_tkg has no torch fallback.
            output = local_experts_torch(
                hidden_states,
                self.gate_up_proj_weight,
                self.down_proj_weight,
                self._local_affinities(affinities),
            )

        # >>> PARALLELISM: Sum the partial outputs of all ranks <<<
        if self.moe_group.world_size > 1:
            output = self.moe_group.all_reduce(output)
        return output


# =============================================================================
# Section 7: Decoder Layer
# <-- MODEL-SPECIFIC: h = x + mixer(operator_norm(x)); h + ffn(ffn_norm(h))
# =============================================================================


class Lfm2MoeDecoderLayer(nn.Module):
    def __init__(self, config: Lfm2MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = layer_cache_name(config, layer_idx)
        self.is_attention_layer = config.is_attention_layer(layer_idx)
        if self.is_attention_layer:
            self.self_attn = Lfm2MoeAttention(config, layer_idx)
        else:
            self.conv = Lfm2MoeShortConv(config, layer_idx)
        if config.is_moe_layer(layer_idx):
            self.feed_forward = Lfm2MoeSparseMoe(config, layer_idx)
        else:
            self.feed_forward = Lfm2MoeDenseMLP(config, layer_idx)
        self.operator_norm = Lfm2MoeRMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.ffn_norm = Lfm2MoeRMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )

    @property
    def mixer(self) -> nn.Module:
        return self.self_attn if self.is_attention_layer else self.conv

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        is_prefill = _phase(attn_metadata, self.layer_name) == "prefill"
        residual = hidden_states
        hidden_states = self.mixer(
            self.operator_norm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.feed_forward(
            self.ffn_norm(hidden_states), positions, is_prefill
        )
        return residual + hidden_states


# =============================================================================
# Section 8: Model Backbone
# >>> PARALLELISM: SP during prefill: embed -> shard -> layers -> all-gather <<<
# =============================================================================


class Lfm2MoeModel(nn.Module):
    def __init__(self, config: Lfm2MoeConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.first_layer_name = layer_cache_name(config, 0)

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [Lfm2MoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        # <-- MODEL-SPECIFIC: the final norm is model.embedding_norm
        self.embedding_norm = Lfm2MoeRMSNorm(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.rotary_emb = Lfm2MoeRotaryEmbedding(config)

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
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sp = _phase(attn_metadata, self.first_layer_name) == "prefill"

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
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.embedding_norm(hidden_states)

        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 9: LM Head + Weight Loading
# <-- MODEL-SPECIFIC: tied embeddings. lm_head loads model.embed_tokens.weight.
# =============================================================================


def build_checkpoint_mappings(
    config: Lfm2MoeConfig, local_expert_ids: list[int]
) -> dict[str, str | list[str]]:
    """Map each model parameter name to its checkpoint key or keys.

    A parameter that is not in the result uses its own name as the key.

    Args:
        config: The model config.
        local_expert_ids: Global ids of the experts on this rank.

    Returns:
        The ``mappings`` argument of ``load_sharded_pipelined``.
    """
    mappings: dict[str, str | list[str]] = {}
    if config.tie_word_embeddings:
        mappings["lm_head.weight"] = "model.embed_tokens.weight"
    for layer_idx in range(config.num_hidden_layers):
        p = f"model.layers.{layer_idx}"
        if config.is_attention_layer(layer_idx):
            mappings[f"{p}.self_attn.qkv_proj_weight"] = [
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
            ]
            mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.out_proj.weight"
        else:
            mappings[f"{p}.conv.in_proj_weight"] = f"{p}.conv.in_proj.weight"
            mappings[f"{p}.conv.conv_weight"] = f"{p}.conv.conv.weight"
            mappings[f"{p}.conv.out_proj_weight"] = f"{p}.conv.out_proj.weight"
        ff = f"{p}.feed_forward"
        if config.is_moe_layer(layer_idx):
            mappings[f"{ff}.gate_weight"] = f"{ff}.gate.weight"
            mappings[f"{ff}.gate_up_proj_weight"] = [
                f"{ff}.experts.{e}.w1.weight" for e in local_expert_ids
            ] + [f"{ff}.experts.{e}.w3.weight" for e in local_expert_ids]
            mappings[f"{ff}.down_proj_weight"] = [
                f"{ff}.experts.{e}.w2.weight" for e in local_expert_ids
            ]
        else:
            mappings[f"{ff}.gate_proj_weight"] = f"{ff}.w1.weight"
            mappings[f"{ff}.up_proj_weight"] = f"{ff}.w3.weight"
            mappings[f"{ff}.down_proj_weight"] = f"{ff}.w2.weight"
    return mappings


@async_speculative_decoding
class Lfm2MoeForCausalLM(nn.Module):
    """LFM2-MoE with a column-parallel tied LM head."""

    def __init__(self, config: Lfm2MoeConfig):
        super().__init__()
        self.config = config
        self.model = Lfm2MoeModel(config)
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

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) does not divide by the "
                f"tensor-parallel size ({self.world_size})."
            )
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
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,  # @async_speculative_decoding injects async-spec args
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        positions = positions.to(torch.int32)
        first = self.model.first_layer_name
        max_query_len = attn_metadata[first]["max_query_len"]
        is_prefill = _phase(attn_metadata, first) == "prefill"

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
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Lfm2MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            if layer.is_attention_layer:
                num_heads = layer.self_attn.num_key_value_heads_per_rank
                head_size = layer.self_attn.head_dim
            else:
                # Conv state: B * x of each token, split over the K/V halves.
                num_heads = 1
                head_size = layer.conv.cache_head_size
            layers.append(
                LayerSpec(
                    name=layer.layer_name,
                    num_kv_heads=num_heads,
                    head_size=head_size,
                    dtype=self.config.torch_dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.model.layers:
            if layer.layer_name not in kv_caches:
                raise KeyError(f"KV cache for layer {layer.layer_name} not initialized")
            mixer = layer.mixer
            mixer.k_cache = kv_caches[layer.layer_name][0]
            mixer.v_cache = kv_caches[layer.layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def _local_expert_ids(self) -> list[int]:
        for layer in self.model.layers:
            if isinstance(layer.feed_forward, Lfm2MoeSparseMoe):
                return layer.feed_forward.local_expert_ids()
        return []

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the LFM2-MoE HF checkpoint. The weight loaders do the TP/EP sharding."""
        mappings = build_checkpoint_mappings(self.config, self._local_expert_ids())
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            # The expert bias stays fp32.
            if name.endswith("feed_forward.expert_bias"):
                rank_sharded[name] = tensor.to(torch.float32)
            elif tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight load for CPU compile. Tracing needs no weight values.

        The checkpoint has no KV-cache scales, so this only indexes the files.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
