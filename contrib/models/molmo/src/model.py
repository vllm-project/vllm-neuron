# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Molmo text decoder (BF16)
=========================

The text decoder and the LM head of a Molmo checkpoint
(``allenai/Molmo-7B-D-0924``), for text generation. The vision backbone (the
ViT, the 2x2 attention pooling and the projector) is not implemented, and the
model takes text input only.

Text decoder (Qwen2-style, the ``model.transformer.*`` tensors):
- GQA with a QKV bias (28 Q heads and 4 KV heads of dimension 128), no output
  bias and no QK-norm. ``att_proj`` fuses Q, K and V in one tensor.
- 1-D RoPE (rotate_half layout), unscaled, theta 1e6.
- SwiGLU MLP without bias: ``ff_proj`` holds the up branch and then the gate
  branch, 18944 columns each. RMSNorm (``attn_norm``, ``ff_norm``, ``ln_f``).
- An LM head (``ff_out``) with its own weight, 152,064 logits.

The checkpoint also has 128 extra embedding rows (``wte.new_embedding``, ids
152,064 to 152,191) that hold the image tokens. The model does not load them:
the vLLM Neuron model runner raises an error for a token id at or above
``vocab_size``.

Parallel layout: tensor parallelism with sequence parallelism in prefill. The
decode attention needs one KV head on each rank, so TP 4 is the only TP degree
of the checkpoint (see ``check_tp_degree``).

Kernel paths:
- Prefill: ``NF.qkv_proj`` (RMSNorm, bias and RoPE fused),
  ``NF.flash_attention`` or ``NF.segmented_attention``, ``NF.o_proj``.
- Decode: ``NF.qkv_proj`` (the same projection as prefill),
  ``decode_attention.attention_decode_qkv_in`` on the block KV cache, and
  ``decode_attention.o_proj_fp32``. The FP32 partial sum goes through the TP
  all-reduce, and one cast to BF16 follows.
- MLP: ``NF.mlp``. At TP 4 the rank shard of the intermediate size (4736) is
  wider than the 4096 columns that the prefill MLP kernel accepts, so the
  shard is split into 2 chunks (4096 and 640). The chunk results and the TP
  reduction are added in FP32.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Molmo-specific code.
"""

from __future__ import annotations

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
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
)

from .config import MolmoTextConfig
from .decode_attention import attention_decode_qkv_in, o_proj_fp32
from .weight_loaders import (
    text_ff_out_loader,
    text_ff_proj_loader,
    text_qkv_bias_loader,
    text_qkv_weight_loader,
)

# HF checkpoint prefix of the text decoder.
HF_TEXT_PREFIX = "model.transformer"
# The prefix of the vision backbone tensors, which the model does not load.
HF_VISION_PREFIX = "model.vision_backbone."

# The prefill MLP kernel holds at most 8 PSUM banks of 512 columns of the
# intermediate dimension (``_can_use_kernel`` of ``vllm_neuron/functional/mlp.py``
# at LNC 1, and at LNC 2 for this hidden size). A wider rank shard needs more
# than one kernel call.
MLP_KERNEL_MAX_INTERMEDIATE = 4096


def mlp_chunks(shard_size: int, max_chunk: int = MLP_KERNEL_MAX_INTERMEDIATE):
    """Split a rank shard of the MLP intermediate dimension into kernel chunks.

    Example:
        >>> mlp_chunks(4736)
        [(0, 4096), (4096, 640)]
    """
    chunks = []
    start = 0
    while start < shard_size:
        size = min(max_chunk, shard_size - start)
        chunks.append((start, size))
        start += size
    return chunks


def check_tp_degree(config: MolmoTextConfig, tp_size: int) -> None:
    """Reject a TP degree that the model cannot shard.

    The Q heads, the vocabulary and one SwiGLU branch must divide by the TP
    size. The decode attention kernel takes one KV head on each rank, so the
    TP size must be a multiple of the KV heads (each KV head is then
    replicated on ``tp_size // num_key_value_heads`` ranks).

    Raises:
        ValueError: If ``tp_size`` does not shard the model.

    Example:
        >>> check_tp_degree(MolmoTextConfig(), 4)
    """
    problems = []
    if config.num_attention_heads % tp_size != 0:
        problems.append(
            f"num_attention_heads ({config.num_attention_heads}) is not a "
            f"multiple of the TP size"
        )
    if tp_size % config.num_key_value_heads != 0:
        problems.append(
            f"the TP size is not a multiple of num_key_value_heads "
            f"({config.num_key_value_heads}); the decode attention needs one KV "
            "head on each rank"
        )
    if config.mlp_branch_size % tp_size != 0:
        problems.append(
            f"the MLP branch size ({config.mlp_branch_size}) is not a multiple "
            "of the TP size"
        )
    if config.vocab_size % tp_size != 0:
        problems.append(
            f"vocab_size ({config.vocab_size}) is not a multiple of the TP size"
        )
    if problems:
        raise ValueError(
            f"TP size {tp_size} is not supported for this Molmo checkpoint: "
            + "; ".join(problems)
            + "."
        )


def _is_prefill(attn_metadata) -> bool:
    entry = attn_metadata["layers.0.self_attn"]
    return entry["max_query_len"] > entry["decode_token_threshold"]


# =============================================================================
# Norm and RoPE
# =============================================================================


class MolmoTextRMSNorm(nn.Module):
    """RMS normalization. HF Molmo ``RMSLayerNorm`` normalizes in FP32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states.to(input_dtype)).to(input_dtype)


class MolmoTextRotaryEmbedding(nn.Module):
    """Unscaled RoPE in the rotate_half layout. <-- MODEL-SPECIFIC: theta 1e6."""

    def __init__(self, config: MolmoTextConfig):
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
# Attention
# =============================================================================


class MolmoTextAttention(nn.Module):
    """GQA attention with a QKV bias and TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: all-gather from SP -> QKV (input norm fused) + RoPE -> KV cache
      write -> attention -> O proj -> reduce-scatter to SP.
    - Decode: QKV (input norm fused) + RoPE -> decode attention -> KV cache
      write -> O proj (FP32 partial sum) -> all-reduce in FP32.

    <-- MODEL-SPECIFIC: QKV bias (HF ``att_proj.bias``), no output bias, no
    QK-norm.
    """

    def __init__(self, config: MolmoTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding. check_tp_degree guarantees one KV
        # head on each rank. <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = 1
        self.num_kv_replicas = self.world_size // self.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads_per_rank

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: QKV bias
        self.qkv_bias = nn.Parameter(
            torch.empty(q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        # HF ``attn_norm``. The QKV kernel applies it.
        self.input_layernorm = MolmoTextRMSNorm(
            self.hidden_size, config.layer_norm_eps, self.dtype
        )

        # KV caches, bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None
        # 3D views [num_blocks, block_size, head_dim] of the one-head caches,
        # for the decode attention.
        self.k_cache_3d = None
        self.v_cache_3d = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the fused QKV and O-proj weights. <<<"""
        args = dict(
            hidden_size=self.hidden_size,
            num_q_heads_per_rank=self.num_attention_heads_per_rank,
            num_kv_heads_per_rank=self.num_key_value_heads_per_rank,
            num_kv_heads=self.num_key_value_heads,
            num_kv_replicas=self.num_kv_replicas,
            head_dim=self.head_dim,
        )
        set_weight_loader(self.qkv_proj_weight, text_qkv_weight_loader(**args))
        set_weight_loader(self.qkv_bias, text_qkv_bias_loader(**args))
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
        attn_metadata: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<

        This module applies ``input_layernorm``. The caller must not normalize
        ``hidden_states`` first. Returns the attention output without the
        residual.
        """
        if not _is_prefill(attn_metadata):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write ``[1, tokens, d_head]`` K and V into the paged caches.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        head_indices = torch.zeros_like(block_indices)
        self.k_cache.index_put_(
            (block_indices, head_indices, position_indices),
            k.reshape(-1, self.head_dim).to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices, head_indices, position_indices),
            v.reshape(-1, self.head_dim).to(self.v_cache.dtype),
        )

    def _qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Fused input RMSNorm + QKV projection + bias + RoPE.

        Args:
            hidden_states: ``[B, S, hidden]``.

        Returns:
            ``[B, S, (q_heads + 2) * head_dim]`` for this rank.
        """
        B, S, _ = hidden_states.shape
        cos, sin = position_embeddings
        return NF.qkv_proj(
            hidden=hidden_states,
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_bias.view(1, -1),
            d_head=self.head_dim,
            cos_cache=cos.view(B, S, self.head_dim),
            sin_cache=sin.view(B, S, self.head_dim),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused input RMSNorm + QKV projection + bias + RoPE
        qkv = self._qkv(hidden_states.unsqueeze(0), position_embeddings).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, 1, self.head_dim).transpose(0, 1)
        v = v.view(tokens, 1, self.head_dim).transpose(0, 1)

        # Step 2: Update the KV cache
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        self._write_kv_cache(k, v, meta["slot_mapping"], meta["block_size"])

        # Step 3: Causal attention. Segmented prefill attends to the cached
        # context of the earlier chunks; otherwise the step holds the whole
        # prompt (the factory rejects a chunked prefill without it).
        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=meta["block_size"],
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

        # Step 4: Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to the SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: QKV kernel, decode attention, FP32 TP all-reduce. <<<

        ``NF.attention_decode`` would compute the QKV projection with
        ``qkv_tkg`` at this batch size, which rounds each array-tiled partial
        sum to BF16. Decode computes the QKV with ``NF.qkv_proj`` instead, the
        same projection as prefill, and runs the attention on the precomputed
        Q, K and V.
        """
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size ({B})"
        )
        nqh = self.num_attention_heads_per_rank
        hidden_states = hidden_states.to(self.dtype)
        S_ctx = meta["max_blocks_per_seq"] * block_size

        # Step 1: Fused input RMSNorm + QKV projection + bias + RoPE
        qkv = self._qkv(hidden_states.view(B, S_decode, hidden), position_embeddings)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [B, S, H * d] -> [B, H, S, d]
        q = q.reshape(B, S_decode, nqh, self.head_dim).transpose(1, 2)
        k = k.reshape(B, S_decode, 1, self.head_dim).transpose(1, 2)
        v = v.reshape(B, S_decode, 1, self.head_dim).transpose(1, 2)

        # Step 2: Decode attention on the block KV cache
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=nqh,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )
        k_cache = self.k_cache_3d if self.k_cache_3d is not None else self.k_cache
        v_cache = self.v_cache_3d if self.v_cache_3d is not None else self.v_cache
        output = attention_decode_qkv_in(
            q,
            k,
            v,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            active_blocks_table=block_table.to(torch.int32),
            softmax_scale=self.scaling,
        )

        # Step 3: Write the new K and V into the cache after the attention
        # reads it. The attention puts the active K and V in the tail of the
        # window. [B, 1, S, d] -> [1, B * S, d], the token order of slot_mapping.
        self._write_kv_cache(
            k.transpose(0, 1).reshape(1, tokens, self.head_dim),
            v.transpose(0, 1).reshape(1, tokens, self.head_dim),
            slot_mapping,
            block_size,
        )

        # Step 4: Output projection [B, q_heads, d_head, S] -> [B, S, hidden],
        # with the partial sum in FP32 through the reduction.
        output = o_proj_fp32(output, self.o_proj_weight).reshape(tokens, hidden)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output.to(self.dtype)


# =============================================================================
# MLP
# =============================================================================


class MolmoTextMLP(nn.Module):
    """SwiGLU MLP with TP intermediate sharding, in kernel-sized chunks.

    HF Molmo computes ``x, gate = ff_proj(h).chunk(2)`` and then
    ``ff_out(silu(gate) * x)``. The weights of each rank are stored as
    contiguous chunks of the rank shard (``mlp_chunks``), and each chunk is one
    ``NF.mlp`` call. The MLP kernel rounds each chunk result to BF16. The sum
    of the chunks and the TP reduction stay in FP32, and one cast to BF16
    follows the reduction.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: norm on the SP shard -> all-gather -> chunks -> reduce-scatter.
    - Decode: chunks (norm fused) -> all-reduce.
    """

    def __init__(self, config: MolmoTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        branch = config.mlp_branch_size
        self.intermediate_size_per_rank = branch // self.world_size
        self.chunks = mlp_chunks(self.intermediate_size_per_rank)

        # HF ``ff_norm``.
        self.post_attention_layernorm = MolmoTextRMSNorm(
            self.hidden_size, config.layer_norm_eps, self.dtype
        )

        def _params(shape_fn):
            return nn.ParameterList(
                [
                    nn.Parameter(torch.empty(*shape_fn(size), dtype=self.dtype))
                    for _, size in self.chunks
                ]
            )

        self.gate_proj_weights = _params(lambda n: (self.hidden_size, n))
        self.up_proj_weights = _params(lambda n: (self.hidden_size, n))
        self.down_proj_weights = _params(lambda n: (n, self.hidden_size))

        # >>> PARALLELISM: TP sharding of the MLP weights <<<
        shard = self.intermediate_size_per_rank
        for i, (start, size) in enumerate(self.chunks):
            set_weight_loader(
                self.gate_proj_weights[i],
                text_ff_proj_loader("gate", branch, shard, start, size),
            )
            set_weight_loader(
                self.up_proj_weights[i],
                text_ff_proj_loader("up", branch, shard, start, size),
            )
            set_weight_loader(
                self.down_proj_weights[i], text_ff_out_loader(shard, start, size)
            )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: reduce-scatter for prefill, all-reduce for decode. <<<

        This module applies ``post_attention_layernorm``. The caller must not
        normalize first. Returns the MLP output without the residual.
        """
        if is_prefill:
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)
        hidden_states = hidden_states.to(self.dtype)

        output = None
        for gate_w, up_w, down_w in zip(
            self.gate_proj_weights, self.up_proj_weights, self.down_proj_weights
        ):
            # The kernel stores a BF16 output for a BF16 input, so cast each
            # chunk result to FP32 here, before the sum and the TP reduction.
            part = NF.mlp(
                hidden_states,
                gate_w,
                up_w,
                down_w,
                column_tiling=False,
                eps=self.post_attention_layernorm.variance_epsilon,
                ln_w=ln_w,
                norm_type=norm_type,
            ).float()
            output = part if output is None else output + part

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output.to(self.dtype)


# =============================================================================
# Decoder
# =============================================================================


class MolmoTextDecoderLayer(nn.Module):
    """One pre-norm decoder block: x + attn(norm(x)); x + mlp(norm(x))."""

    def __init__(self, config: MolmoTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MolmoTextAttention(config, layer_idx=layer_idx)
        self.mlp = MolmoTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        return hidden_states + self.mlp(hidden_states, is_prefill=is_prefill)


class MolmoTextModel(nn.Module):
    """Molmo text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    SP needs ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: MolmoTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # <-- MODEL-SPECIFIC: HF ``wte.embedding`` (the vocab_size base rows).
        # The embedding sets its own vocabulary-sharded weight loader.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                MolmoTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        # HF ``ln_f``.
        self.norm = MolmoTextRMSNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MolmoTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the prefill tokens
        # to the SP layout. <<<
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
                is_prefill=is_prefill,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


class MolmoTextForCausalLM(nn.Module):
    """Molmo BF16 text decoder with its LM head and sampler."""

    def __init__(self, config: MolmoTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_degree(config, self.world_size)

        self.language_model = MolmoTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: vocabulary-sharded (column-parallel) LM head <<<
        # <-- MODEL-SPECIFIC: HF ``model.transformer.ff_out``, untied.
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
        else:
            self.sampler = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "MolmoTextForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(MolmoTextConfig.from_configs(hf_config, neuron_config))

    # ── Compiler arguments ─────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Return the neuronx-cc arguments of one graph.

        The decode graph compiles at ``-O3``. The other graphs keep the base
        arguments. An explicit ``--optimization-level`` of the caller wins:
        the model runner then does not call this method.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])  # doctest: +SKIP
            ['-O3']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

    # ── Forward ────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step of the text decoder."""
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "The Molmo text decoder does not support speculative decoding. "
                "Remove the speculative config."
            )
        if inputs_embeds is not None:
            raise NotImplementedError(
                "The Molmo text decoder does not support prompt embeddings. "
                "Unset --enable-prompt-embeds."
            )
        positions = positions.to(torch.int32)

        T = input_ids.shape[0]
        # >>> PARALLELISM: sequence parallelism splits the prefill tokens evenly <<<
        if _is_prefill(attn_metadata) and (
            (T <= self.world_size) or (T % self.world_size != 0)
        ):
            raise ValueError(
                f"Prompt length {T} is not valid for SP with TP size "
                f"{self.world_size}. Use a prefill bucket that is larger than and "
                "divisible by the TP size."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: gather the vocabulary-sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── KV cache ───────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head count (1) <<<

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
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. Allocate "
                    "the KV cache before binding."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != 4 or v_cache.dim() != 4 or k_cache.shape[1] != 1:
                raise NotImplementedError(
                    f"{layer_name}: this model needs the BF16 paged KV cache "
                    "[num_blocks, 1, block_size, head_dim] (one KV head on each "
                    f"rank), got {tuple(k_cache.shape)}. A packed FP8 K cache is "
                    "not supported. Unset fp8_packed_kv."
                )
            attn = layer.self_attn
            attn.k_cache = k_cache
            attn.v_cache = v_cache
            # The decode attention takes a 3D cache. Make the views one time.
            attn.k_cache_3d = k_cache.squeeze(1)
            attn.v_cache_3d = v_cache.squeeze(1)

    # ── Weight loading ─────────────────────────────────────────────────

    @staticmethod
    def build_weight_mappings(
        num_hidden_layers: int, num_mlp_chunks: int
    ) -> dict[str, str]:
        """Map the parameter names of this model to the checkpoint keys.

        The vision backbone keys (``model.vision_backbone.*``) and the extra
        embedding rows (``model.transformer.wte.new_embedding``) are not
        mapped, so the load skips them.

        Example:
            >>> m = MolmoTextForCausalLM.build_weight_mappings(28, 2)
            >>> m["lm_head.weight"]
            'model.transformer.ff_out.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str] = {
            "language_model.embed_tokens.weight": f"{p}.wte.embedding",
            "language_model.norm.weight": f"{p}.ln_f.weight",
            "lm_head.weight": f"{p}.ff_out.weight",
        }
        for layer_id in range(num_hidden_layers):
            ours = f"language_model.layers.{layer_id}"
            hf = f"{p}.blocks.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = f"{hf}.att_proj.weight"
            mappings[f"{ours}.self_attn.qkv_bias"] = f"{hf}.att_proj.bias"
            mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.attn_out.weight"
            mappings[f"{ours}.self_attn.input_layernorm.weight"] = (
                f"{hf}.attn_norm.weight"
            )
            mappings[f"{ours}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.ff_norm.weight"
            )
            for c in range(num_mlp_chunks):
                mappings[f"{ours}.mlp.gate_proj_weights.{c}"] = f"{hf}.ff_proj.weight"
                mappings[f"{ours}.mlp.up_proj_weights.{c}"] = f"{hf}.ff_proj.weight"
                mappings[f"{ours}.mlp.down_proj_weights.{c}"] = f"{hf}.ff_out.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and LM head weights of this TP rank.

        Every parameter must have its checkpoint tensor (``strict=True``). The
        checkpoint stores FP32, and each tensor is cast to BF16.
        """
        mappings = self.build_weight_mappings(
            self.config.num_hidden_layers,
            len(self.language_model.layers[0].mlp.chunks),
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state_dict = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        ).state_dict
        target_dtype = self.config.torch_dtype
        for name, tensor in state_dict.items():
            if tensor.dtype != target_dtype:
                state_dict[name] = tensor.to(target_dtype)
        self.load_state_dict(state_dict, strict=False, assign=True)


__all__ = [
    "HF_TEXT_PREFIX",
    "HF_VISION_PREFIX",
    "MolmoTextForCausalLM",
    "check_tp_degree",
    "mlp_chunks",
]
