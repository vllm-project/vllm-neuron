# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiniCPM-o 2.6 text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of MiniCPM-o 2.6: the Qwen2
text decoder (``llm.model.*``) and its ``lm_head`` (``llm.lm_head.weight``).
The SigLIP vision tower, the resampler, the Whisper audio tower and the TTS
head are not implemented. For a text-only prompt the HF model embeds the
tokens with ``llm.model.embed_tokens`` and runs its Qwen2 decoder on them,
which is what this module computes.

The decoder is Qwen2-7B: GQA (28 Q heads, 4 KV heads, head_dim 128), a bias on
Q, K and V, no bias on O and on the MLP, a SiLU gated MLP, RMSNorm and 1D RoPE
with theta 1e6. The ``lm_head`` is a separate tensor.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    MiniCPM-o-specific code.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import MiniCPMOTextConfig
from .weight_loaders import (
    chunked_mlp_down_loader,
    chunked_mlp_up_loader,
    fused_qkv_bias_loader,
)

# <-- MODEL-SPECIFIC: HF checkpoint prefixes. The text decoder is under
# `llm.model.*` and its head is `llm.lm_head.weight`.
HF_TEXT_PREFIX = "llm.model"
HF_LM_HEAD_KEY = "llm.lm_head.weight"

# Pad the MLP intermediate size of one rank to a multiple of this value, then
# split it into equal chunks. The prefill MLP kernel takes at most 8 PSUM banks
# of 512 intermediate columns, and a chunk of 3200 or fewer columns stays within
# that limit.
MLP_CHUNK_ALIGN = 128
MLP_MAX_CHUNK = 3200


def mlp_chunking(intermediate_size_per_rank: int) -> tuple[int, int]:
    """Return (padded intermediate size, chunk count) for one TP rank.

    Example:
        >>> mlp_chunking(4736)  # 18944 / 4: two chunks of 2432 columns
        (4864, 2)
        >>> mlp_chunking(9472)  # 18944 / 2: three chunks of 3200 columns
        (9600, 3)
    """
    num_chunks = math.ceil(intermediate_size_per_rank / MLP_MAX_CHUNK)
    chunk = (
        math.ceil(intermediate_size_per_rank / num_chunks / MLP_CHUNK_ALIGN)
        * MLP_CHUNK_ALIGN
    )
    return chunk * num_chunks, num_chunks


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
            f"num_attention_heads ({num_attention_heads}) is not divisible by the "
            f"TP size ({tp_size}). Use a TP size that divides it."
        )
    if tp_size >= num_key_value_heads:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(
                f"The TP size ({tp_size}) is not a multiple of num_key_value_heads "
                f"({num_key_value_heads}), so the KV heads cannot be replicated "
                "evenly. Use a TP size that divides the KV heads or is a multiple "
                "of them."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads ({num_key_value_heads}) is not divisible by the "
            f"TP size ({tp_size}). Use a TP size that divides it."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def decode_qkv_bias(qkv_bias: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return the ``[1, I]`` QKV bias to pass to ``NF.attention_decode``.

    The decode QKV kernel seeds its BF16 output buffer with a bias of the
    activation dtype and then adds the partial products of the projection to
    that buffer one at a time. The K bias of MiniCPM-o 2.6 reaches 164, where
    one BF16 step is 1.0, so each of these adds can move K by up to 0.5. With a
    bias of another dtype the kernel adds the bias once, after the projection,
    which rounds ``x @ W + b`` once, as the HF BF16 linear does. The checkpoint
    values are BF16, so the FP32 copy holds the same numbers.

    The torch fallback (CPU mode without the NKI simulator) adds the bias as it
    is given, so it gets the BF16 bias and stays in BF16.

    Args:
        qkv_bias: The fused ``[I]`` QKV bias of the rank.
        x: The kernel input, which decides between the kernel and the torch
            fallback.
    """
    bias = qkv_bias.view(1, -1)
    return bias.float() if can_run_kernel(x) else bias


# =============================================================================
# Text decoder
# =============================================================================


class MiniCPMOTextRMSNorm(nn.Module):
    """RMS normalization, as the HF Qwen2 RMSNorm computes it."""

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


class MiniCPMOTextRotaryEmbedding(nn.Module):
    """1D RoPE (rotate_half layout).

    <-- MODEL-SPECIFIC: rope_theta 1e6, no RoPE scaling.
    """

    def __init__(self, config: MiniCPMOTextConfig):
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


class MiniCPMOTextAttention(nn.Module):
    """GQA attention with TP head sharding and a QKV bias.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks; KV heads replicated when the TP
      size is larger than the KV head count.
    - Prefill: all-gather from SP, fused input norm + QKV + bias + RoPE
      kernel, KV cache write, flash attention (or segmented attention over the
      cached context when segmented prefill is on), O projection,
      reduce-scatter to SP.
    - Decode: fused attention block kernel (input norm, QKV, bias, RoPE, cache
      write, attention, O projection), then all-reduce.

    <-- MODEL-SPECIFIC: a bias on Q, K and V, added before RoPE as in HF. No
    bias on O, no QK norm, no attention sinks, no sliding window.
    """

    def __init__(self, config: MiniCPMOTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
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

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: fused Q, K and V bias.
        self.qkv_bias = nn.Parameter(torch.empty(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # Pre-attention input RMSNorm. The QKV kernels fold it in.
        self.input_layernorm = MiniCPMOTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # The KV caches are bound by bind_kv_cache.
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the QKV weight, its bias and O. <<<"""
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
            self.qkv_bias,
            fused_qkv_bias_loader(
                self.q_size,
                self.kv_size,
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
        """Dispatch to prefill or decode.

        This module owns ``input_layernorm`` and folds it into the QKV kernel
        on each path, so the caller must not normalize ``hidden_states`` first.
        """
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        # RMSNorm is per token, so normalizing after the gather gives the same
        # result as normalizing the local shard.
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: fused input RMSNorm + QKV projection + bias + RoPE.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_bias.view(1, -1),
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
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
        # prompt prefills in one step (see factory.check_prefill_chunking), so
        # the chunk is the whole context.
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
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Fused attention block kernel with TP, then all-reduce.

        The kernel takes vLLM's shared KV mapping (the 2D block table and the
        ``[B, S]`` write slots) and the bound 4D cache itself, not a view of it,
        because it writes the new K and V into the cache in place
        (``update_cache=True``). ``attention_decode`` builds the per-head
        mapping of the kernel when a rank holds more than one KV head. A
        padding slot (-1) becomes an out-of-range uint32 slot, which the
        kernel skips. The QKV bias goes through ``decode_qkv_bias``.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) is not a multiple of the batch size ({B})"
        )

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

        assert positions is not None, "decode needs the token positions for the mask"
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
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            # <-- MODEL-SPECIFIC: QKV bias, added once before RoPE.
            bias_qkv=decode_qkv_bias(self.qkv_bias, X),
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
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


class MiniCPMOTextMLP(nn.Module):
    """Dense SiLU gated MLP with TP intermediate sharding and equal chunks.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: norm on the SP shard, all-gather, one MLP kernel for each
      chunk, sum of the chunk outputs, reduce-scatter to SP.
    - Decode: one MLP kernel for each chunk with the norm folded in, sum of the
      chunk outputs, all-reduce. The first chunk also folds in the residual
      add.

    <-- MODEL-SPECIFIC: the intermediate size of one rank (4736 at TP 4) is
    larger than the prefill MLP kernel takes. The loaders pad it with zeros to
    a multiple of 128 and split it into equal chunks (2 x 2432 at TP 4). A
    zero gate and up column give a zero activation and the matching down rows
    are zero, so the sum of the chunks is the full MLP output.
    """

    def __init__(self, config: MiniCPMOTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.padded_intermediate_size, self.num_chunks = mlp_chunking(
            self.intermediate_size_per_rank
        )
        chunk = self.padded_intermediate_size // self.num_chunks

        self.post_attention_layernorm = MiniCPMOTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, self.hidden_size, chunk, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, self.hidden_size, chunk, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, chunk, self.hidden_size, dtype=dtype)
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the MLP weights, then pad and chunk. <<<"""
        kwargs = dict(
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            padded_size=self.padded_intermediate_size,
            num_chunks=self.num_chunks,
        )
        set_weight_loader(self.gate_proj_weight, chunked_mlp_up_loader(**kwargs))
        set_weight_loader(self.up_proj_weight, chunked_mlp_up_loader(**kwargs))
        set_weight_loader(self.down_proj_weight, chunked_mlp_down_loader(**kwargs))

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the MLP. SP gather and reduce-scatter on prefill, all-reduce on decode.

        This module owns ``post_attention_layernorm``. The caller must not
        normalize first. On decode, ``fused_add_tensor`` gives the attention
        residual. The return is then ``(output, sum)``, and the layer uses the
        sum as its next residual.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path does not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        eps = self.post_attention_layernorm.variance_epsilon
        fused_add_result = None
        output = None
        if is_prefill:
            # Normalize on the SP shard before the gather, then tell the kernel
            # that the activation is already normalized.
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            for c in range(self.num_chunks):
                part = NF.mlp(
                    hidden_states,
                    self.gate_proj_weight[c],
                    self.up_proj_weight[c],
                    self.down_proj_weight[c],
                    # Turn off the column tiling, which adds a transpose of the
                    # gate-up product before the down projection.
                    column_tiling=False,
                    eps=eps,
                    ln_w=None,
                    norm_type=NormType.NO_NORM,
                ).float()
                output = part if output is None else output + part
        else:
            ln_w = self.post_attention_layernorm.weight.view(1, -1)
            mlp_input = hidden_states
            for c in range(self.num_chunks):
                fuse = c == 0 and fused_add_tensor is not None
                result = NF.mlp(
                    mlp_input,
                    self.gate_proj_weight[c],
                    self.up_proj_weight[c],
                    self.down_proj_weight[c],
                    column_tiling=False,
                    eps=eps,
                    ln_w=ln_w,
                    norm_type=NormType.RMS_NORM,
                    fused_add_tensor=fused_add_tensor if fuse else None,
                    store_fused_add_result=fuse,
                )
                if fuse:
                    part, fused_add_result = result
                    # The next chunks normalize the same residual sum.
                    mlp_input = fused_add_result
                else:
                    part = result
                part = part.float()
                output = part if output is None else output + part
        # Sum the partial down projections in FP32, then round one time.
        output = output.to(hidden_states.dtype)

        # >>> PARALLELISM: reduce-scatter (prefill) or all-reduce (decode) <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class MiniCPMOTextDecoderLayer(nn.Module):
    """One Qwen2 decoder layer.

    hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual.
    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one.
    """

    def __init__(self, config: MiniCPMOTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MiniCPMOTextAttention(config, layer_idx=layer_idx)
        self.mlp = MiniCPMOTextMLP(config)
        self.layer_idx = layer_idx

    def _is_decode(self, attn_metadata) -> bool:
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        return meta["max_query_len"] <= meta["decode_token_threshold"]

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        if is_decode:
            # The first MLP chunk kernel adds the residual and returns the sum.
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        return residual + hidden_states


class MiniCPMOTextModel(nn.Module):
    """MiniCPM-o text decoder backbone (Qwen2).

    >>> PARALLELISM: TP + SP on the prefill residual <<<
    The prefill residual stream is sequence parallel: it needs
    ``T % world_size == 0`` and ``T > world_size``. Decode is TP only.
    """

    def __init__(self, config: MiniCPMOTextConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                MiniCPMOTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = MiniCPMOTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MiniCPMOTextRotaryEmbedding(config)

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
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        # VocabDimShardedEmbedding scatters the prefill tokens to the SP shards.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        if (
            is_prefill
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

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather into the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Top model: text decoder + lm_head + sampler
# =============================================================================


class MiniCPMOTextForCausalLM(nn.Module):
    """MiniCPM-o 2.6 text decoder and ``lm_head`` for text generation."""

    def __init__(self, config: MiniCPMOTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = MiniCPMOTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
            )

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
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
    ) -> "MiniCPMOTextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(MiniCPMOTextConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step of the text decoder."""
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is too short or not aligned for sequence "
                f"parallelism (world_size={self.world_size}). Use a length that is "
                f"larger than {self.world_size} and divisible by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache wiring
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int
    ) -> dict[str, str | list[str]]:
        """Map each model parameter name to its HF checkpoint key or keys.

        The map names only `llm.*` tensors, so the load skips the vision
        tower, the resampler, the audio tower and the TTS head.
        """
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
            # <-- MODEL-SPECIFIC: the lm_head is a separate tensor.
            "lm_head.weight": HF_LM_HEAD_KEY,
        }

        for layer_id in range(num_hidden_layers):
            ours = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"

            # A list value selects the fused loader of the parameter.
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_bias"] = [
                f"{hf}.self_attn.q_proj.bias",
                f"{hf}.self_attn.k_proj.bias",
                f"{hf}.self_attn.v_proj.bias",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )

            # The two norms live in the modules that fold them in.
            mappings[f"{ours}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{ours}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )

            mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"

        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text decoder and lm_head weights of this rank."""
        mappings = self.build_text_weight_mappings(len(self.language_model.layers))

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
                f"keys, for example {result.missing_keys[:4]}. Use a MiniCPM-o "
                "checkpoint with the llm.model.* and llm.lm_head.weight tensors."
            )
        rank_sharded = result.state_dict

        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
