# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OpenCUA text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of OpenCUA: the Qwen2 text
decoder and the LM head. The Qwen2.5-VL vision tower is not implemented.

The text decoder is a dense Qwen2 stack: GQA with a bias on Q, K and V, no
bias on O and on the MLP, no QK norm, a SiLU gated MLP, RMSNorm and 1D RoPE
(``rope_theta`` 1e6). OpenCUA uses 1D positions in the text decoder, so there
is no M-RoPE.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.

Row-parallel precision: the O projection and the MLP of one rank give a
partial sum over that rank's heads or intermediate columns, and the MLP adds
the outputs of its chunks. HF computes each of these projections as one
matmul with an FP32 accumulator and rounds the result to BF16 once. This
module adds the partial sums (the chunks and the TP ranks) in FP32 and then
rounds to BF16 once, so the rounding points are the ones of the HF model.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    OpenCUA-specific.
"""

from __future__ import annotations

import torch
import torch.nn as nn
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
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import OpenCUATextConfig
from .weight_loaders import (
    chunked_column_loader,
    chunked_row_loader,
    fused_qkv_bias_loader,
    mlp_chunk_bounds,
)

# <-- MODEL-SPECIFIC: the checkpoint keys of the text decoder and the LM head.
# The vision tower tensors (``vision_tower.*``) are not mapped.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"

# Largest per-rank MLP intermediate chunk. The prefill MLP kernel tiles the
# intermediate dimension into PSUM banks: ceil(I / 512) <= 8 at LNC 1 (see
# ``_can_use_kernel`` in ``vllm_neuron/functional/mlp.py``).
MLP_MAX_CHUNK = 4096


# ---------------------------------------------------------------------------
# Section 1: TP layout
# ---------------------------------------------------------------------------


def tp_head_layout(
    num_attention_heads: int, num_key_value_heads: int, tp_size: int
) -> tuple[int, int, int]:
    """Return the per-rank head layout at a TP degree, or raise.

    Each rank holds ``num_attention_heads / tp_size`` Q heads. With fewer KV
    heads than ranks, each rank holds one KV head and a group of
    ``tp_size / num_key_value_heads`` ranks shares it.

    Returns:
        ``(q_heads_per_rank, kv_heads_per_rank, num_kv_replicas)``.

    Raises:
        ValueError: If the TP degree does not divide the Q heads, or does not
            divide (or is not a multiple of) the KV heads.

    Example:
        >>> tp_head_layout(28, 4, 4)
        (7, 1, 1)
        >>> tp_head_layout(28, 4, 2)
        (14, 2, 1)
    """
    if num_attention_heads % tp_size != 0:
        raise ValueError(
            f"Attention head count {num_attention_heads} does not divide by the "
            f"TP degree {tp_size}. Use a TP degree that divides "
            f"{num_attention_heads}."
        )
    if tp_size >= num_key_value_heads:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(
                f"TP degree {tp_size} is not a multiple of the KV head count "
                f"{num_key_value_heads}. Use a TP degree that the KV heads divide, "
                "or one that divides the KV heads."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"KV head count {num_key_value_heads} does not divide by the TP "
            f"degree {tp_size}. Use a TP degree that divides {num_key_value_heads}."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def _is_prefill(attn_metadata) -> bool:
    meta = attn_metadata["layers.0.self_attn"]
    return meta["max_query_len"] > meta["decode_token_threshold"]


# ---------------------------------------------------------------------------
# Section 2: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class OpenCUATextRMSNorm(nn.Module):
    """RMSNorm of the Qwen2 text decoder.

    The same as HF ``Qwen2RMSNorm``: normalize in float32, cast to the input
    dtype, then multiply by the weight.
    """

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


class OpenCUATextRotaryEmbedding(nn.Module):
    """1D RoPE of the Qwen2 text decoder.

    The forward returns ``(cos, sin)``, each ``[T, head_dim]`` in the HF
    ``cat(freqs, freqs)`` layout.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: OpenCUATextConfig):
        super().__init__()
        dim = config.head_dim
        # Create the buffer on the CPU. The runner builds the model under
        # torch.device("meta"), and load_weights does not fill a buffer.
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        positions: torch.Tensor,
        device: torch.device = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``cos`` and ``sin`` from ``[T]`` position IDs."""
        freqs = positions.reshape(-1, 1).float() * self.inv_freq.float()[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------
# GQA with a bias on Q, K and V. No QK norm. Prefill uses the fused QKV + RoPE
# kernel and flash attention (or segmented attention for a chunked prefill).
# Decode uses the fused attention block kernel with bias_qkv.


class OpenCUATextAttention(nn.Module):
    """Multi-head attention with GQA and a QKV bias.

    Parallelism:
    - Q, K and V heads sharded across the TP ranks.
    - KV heads replicated when there are fewer than the TP degree.
    - Prefill: SP all-gather, compute, reduce-scatter.
    - Decode: fused kernel, then TP all-reduce.
    """

    def __init__(self, config: OpenCUATextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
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
        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        ) = tp_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Qwen2 has a bias on Q, K and V (not on O).
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the attention weights and the bias. <<<"""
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
            fused_qkv_bias_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                num_shards=self.world_size,
                num_kv_replicas=self.num_kv_replicas,
            ),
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill path or the decode path."""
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

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV projection with bias and RoPE, attention, O projection."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: fused QKV projection + bias + RoPE.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias.unsqueeze(0),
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

        # Step 2: write the new K and V into the paged KV cache. A padding slot
        # (-1) goes to the null block through paged_slot_indices.
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        cached_seq_len = meta.get("cached_seq_len")
        kv_segment_size = meta.get("kv_segment_size")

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

        # Step 3: attention. With segmented prefill, a chunk attends to the
        # cached context of the earlier chunks and to itself. Without it, the
        # prompt prefills in one step (the factory rejects a chunked prefill
        # without segmented prefill), so the step is the whole context.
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

        # Step 4: output projection (no bias).
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to the SP layout. The
        # partial sums of the ranks add in FP32 and round to BF16 once. <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output.float(), dim=0)
            attn_output = attn_output.to(self.dtype)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: the fused attention block kernel with the QKV bias and RoPE.

        The kernel takes vLLM's shared KV mapping (the 2D block table and the
        ``[B, S]`` write slots) and the bound 4D cache itself, not a view of
        it, because it writes the new K and V into the cache in place
        (``update_cache=True``). ``NF.attention_decode`` builds the per-head
        mapping of the kernel when a rank holds more than one KV head. A
        padding slot (-1) becomes an out-of-range uint32 slot, which the
        kernel skips.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count {tokens} is not a multiple of the batch size {B}."
            )

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # [T, head_dim] in the cat(freqs, freqs) layout -> the kernel layout
        # [head_dim / 2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .reshape(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: QKV bias, no QK norm.
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after the kernel. The partial sums of
        # the ranks add in FP32 and round to BF16 once. <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output.float()).to(self.dtype)
        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class OpenCUATextMLP(nn.Module):
    """Dense SiLU gated MLP without bias, sharded on the intermediate dimension.

    <-- MODEL-SPECIFIC: the intermediate size is 18944, 4736 per rank at TP 4.
    The prefill MLP kernel takes at most ``MLP_MAX_CHUNK`` (4096) intermediate
    columns, so the module splits the per-rank intermediate dimension into
    chunks of at most 4096 and adds the chunk outputs before the collective.
    The down projection is linear in the intermediate dimension, so the sum
    is the full MLP output. Decode uses the same chunks. The chunk outputs and
    the TP partial sums add in FP32, and the result rounds to BF16 once.
    """

    def __init__(self, config: OpenCUATextConfig):
        super().__init__()
        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Intermediate size {config.intermediate_size} does not divide by "
                f"the TP degree {self.world_size}. Use a TP degree that divides "
                f"{config.intermediate_size}."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.chunk_bounds = mlp_chunk_bounds(
            self.intermediate_size_per_rank, MLP_MAX_CHUNK
        )
        hidden = config.hidden_size
        dtype = config.torch_dtype

        self.gate_proj_chunks = nn.ParameterList(
            [
                nn.Parameter(torch.empty(hidden, e - s, dtype=dtype))
                for s, e in self.chunk_bounds
            ]
        )
        self.up_proj_chunks = nn.ParameterList(
            [
                nn.Parameter(torch.empty(hidden, e - s, dtype=dtype))
                for s, e in self.chunk_bounds
            ]
        )
        self.down_proj_chunks = nn.ParameterList(
            [
                nn.Parameter(torch.empty(e - s, hidden, dtype=dtype))
                for s, e in self.chunk_bounds
            ]
        )
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the MLP weights, one loader per chunk. <<<"""
        shard = self.intermediate_size_per_rank
        for i, (s, e) in enumerate(self.chunk_bounds):
            set_weight_loader(
                self.gate_proj_chunks[i], chunked_column_loader(shard, s, e)
            )
            set_weight_loader(
                self.up_proj_chunks[i], chunked_column_loader(shard, s, e)
            )
            set_weight_loader(self.down_proj_chunks[i], chunked_row_loader(shard, s, e))

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with the SP and TP collectives."""
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = None
        for i in range(len(self.chunk_bounds)):
            part = NF.mlp(
                hidden_states,
                self.gate_proj_chunks[i],
                self.up_proj_chunks[i],
                self.down_proj_chunks[i],
            ).float()
            output = part if output is None else output + part

        # >>> PARALLELISM: Combine the TP shards in FP32 <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output.to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# Section 5: Decoder layer and backbone
# ---------------------------------------------------------------------------


class OpenCUATextDecoderLayer(nn.Module):
    """Pre-norm decoder layer: norm, attention, residual, norm, MLP, residual."""

    def __init__(self, config: OpenCUATextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = OpenCUATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = OpenCUATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = OpenCUATextAttention(config, layer_idx=layer_idx)
        self.mlp = OpenCUATextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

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
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


class OpenCUATextModel(nn.Module):
    """OpenCUA text backbone (Qwen2).

    The prefill residual stream is sequence parallel: it needs
    ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: OpenCUATextConfig):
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
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [
                OpenCUATextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = OpenCUATextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = OpenCUATextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the prefill
        # tokens to the SP shards <<<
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

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Weight mappings
# ---------------------------------------------------------------------------


def build_text_weight_mappings(
    num_layers: int, num_mlp_chunks: int, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each text parameter name to its checkpoint key or keys.

    Each MLP chunk maps to the whole checkpoint weight, and its loader cuts
    the chunk out. The vision tower tensors (``vision_tower.*``) are not
    mapped, so the load skips them.

    Example:
        >>> m = build_text_weight_mappings(1, 2, False)
        >>> m["lm_head.weight"]
        'language_model.lm_head.weight'
        >>> m["language_model.layers.0.mlp.up_proj_chunks.1"]
        'language_model.model.layers.0.mlp.up_proj.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for layer_id in range(num_layers):
        hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
        ours = f"language_model.layers.{layer_id}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.qkv_proj_bias"] = [
            f"{hf}.self_attn.q_proj.bias",
            f"{hf}.self_attn.k_proj.bias",
            f"{hf}.self_attn.v_proj.bias",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{hf}.post_attention_layernorm.weight"
        )
        for c in range(num_mlp_chunks):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{ours}.mlp.{proj}_chunks.{c}"] = f"{hf}.mlp.{proj}.weight"
    mappings["language_model.embed_tokens.weight"] = (
        f"{HF_TEXT_PREFIX}.embed_tokens.weight"
    )
    mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
    mappings["lm_head.weight"] = (
        f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        if tie_word_embeddings
        else HF_LM_HEAD_KEY
    )
    return mappings


# ---------------------------------------------------------------------------
# Section 7: Top-level model (text decoder, LM head and sampler)
# ---------------------------------------------------------------------------


class OpenCUATextForCausalLM(nn.Module):
    """OpenCUA text generation: the text decoder, the LM head and the sampler."""

    def __init__(self, config: OpenCUATextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = OpenCUATextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Vocabulary size {config.vocab_size} does not divide by the TP "
                f"degree {self.world_size}. Use a TP degree that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head, sharded on the vocab <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=0,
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
    ) -> "OpenCUATextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(OpenCUATextConfig.from_configs(hf_config, neuron_config))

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
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step."""
        positions = positions.to(torch.int32)
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} must be larger than and divisible by the TP "
                f"degree {self.world_size} for sequence parallelism."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head counts <<<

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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. Call "
                    "bind_kv_cache() with every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the TP-sharded text weights of this rank.

        Every text parameter must map to a checkpoint key. The vision tower
        tensors of the checkpoint are not mapped, so the load skips them.
        """
        mappings = build_text_weight_mappings(
            len(self.language_model.layers),
            len(self.language_model.layers[0].mlp.chunk_bounds),
            self.config.tie_word_embeddings,
        )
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
                f"The checkpoint has no tensor for {len(result.missing_keys)} text "
                f"parameters, for example {result.missing_keys[:4]}. Make sure that "
                "the checkpoint is a complete OpenCUA checkpoint."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
