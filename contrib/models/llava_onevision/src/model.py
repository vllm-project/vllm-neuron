# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-OneVision language model (BF16): the Qwen2 text decoder and its LM head.

The decoder of ``llava-hf/llava-onevision-qwen2-7b-ov-hf`` is a Qwen2 decoder:
grouped-query attention (28 Q heads, 4 KV heads, head_dim 128) with a bias on
Q, K and V and no QK-norm, a SiLU gated MLP, RMSNorm and 1D RoPE (theta 1e6).
The LM head is not tied to the embedding.

Parallelism: tensor parallelism over the heads, the MLP columns and the
vocabulary, with sequence parallelism on the prefill residual stream (each rank
holds ``T / tp`` of the prefill tokens between the layers).

The model takes token ids only. The vision tower and the projector of the
checkpoint are not built, and their weights are not loaded.
"""

from __future__ import annotations

import logging

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    build_per_head_block_table,
    build_per_head_slot_mapping,
    paged_slot_indices,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import LlavaOnevisionTextConfig
from .weight_loaders import (
    chunked_in_proj_loader,
    chunked_out_proj_loader,
    mlp_chunk_layout,
    qkv_bias_loader,
)

logger = logging.getLogger(__name__)

#: Checkpoint prefix of the text decoder.
HF_TEXT_PREFIX = "language_model.model"
#: Checkpoint key of the LM head.
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def _is_decode_step(attn_metadata, layer_idx: int = 0) -> bool:
    """Return True when the attention metadata describes a decode-shape step."""
    meta = attn_metadata[f"layers.{layer_idx}.self_attn"]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


class LlavaOnevisionTextRMSNorm(nn.Module):
    """RMSNorm. The forward computes in FP32 and returns the input dtype."""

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


class LlavaOnevisionTextRotaryEmbedding(nn.Module):
    """1D RoPE (``rotate_half`` layout) with the default frequencies."""

    def __init__(self, config: LlavaOnevisionTextConfig):
        super().__init__()
        if config.rope_type != "default":
            raise ValueError(
                f"RoPE type {config.rope_type!r} is not supported for "
                "LLaVA-OneVision. Use a checkpoint with the default RoPE type."
            )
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
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class LlavaOnevisionTextAttention(nn.Module):
    """Qwen2 GQA attention with TP head sharding and a QKV bias.

    - Prefill: all-gather from the SP layout, the fused RMSNorm + QKV + bias +
      RoPE kernel, the KV cache write, flash attention (or segmented attention
      over the cached context when segmented prefill is on), the O
      projection, then a reduce-scatter back to the SP layout.
    - Decode: the fused attention kernel (RMSNorm, QKV + bias, RoPE, cache
      update, attention, O projection), then an all-reduce.

    This module owns ``input_layernorm`` and folds it into the QKV kernel on
    both paths, so the caller must not normalize ``hidden_states`` first.
    """

    def __init__(self, config: LlavaOnevisionTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"Attention head count {self.num_attention_heads} does not divide "
                f"by tensor_parallel_size {self.world_size}. Use a "
                "tensor_parallel_size that divides it."
            )

        # Head sharding. At TP >= the KV head count each rank holds one KV
        # head, and TP // num_kv_heads ranks hold copies of the same head.
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"tensor_parallel_size {self.world_size} is not a multiple of "
                    f"the KV head count {self.num_key_value_heads}. Use a "
                    "tensor_parallel_size that divides the KV head count or is "
                    "a multiple of it."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"KV head count {self.num_key_value_heads} does not divide by "
                    f"tensor_parallel_size {self.world_size}. Use a "
                    "tensor_parallel_size that divides the KV head count or is "
                    "a multiple of it."
                )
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
        # Qwen2 has a bias on Q, K and V, and none on O.
        self.qkv_proj_bias = nn.Parameter(torch.zeros(qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.input_layernorm = LlavaOnevisionTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # The KV caches are bound by bind_kv_cache().
        self.k_cache = None
        self.v_cache = None
        # 3D views of the caches for the decode kernel at one KV head per rank.
        # bind_kv_cache makes them, so that the decode graph does not.
        self.k_cache_3d = None
        self.v_cache_3d = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """TP sharding of the QKV weight, the QKV bias and the O projection."""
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
            qkv_bias_loader(self.q_size, self.kv_size, self.num_kv_replicas),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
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
        """Run the prefill path or the decode path of one step."""
        if _is_decode_step(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # All-gather the sequence-parallel shards of the prefill tokens.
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
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Fused input RMSNorm + QKV projection + bias + RoPE.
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
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        # [T, heads, head_dim] -> [heads, T, head_dim]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Write K and V into the paged cache. paged_slot_indices sends the
        # padding slots (slot id -1) to the null block.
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

        # Causal attention, no sinks, no sliding window. With segmented prefill
        # the chunk attends to the cached context of the earlier chunks too.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # Reduce-scatter back to the sequence-parallel layout.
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
        """Run the fused decode attention kernel, then the TP all-reduce.

        ``bias_qkv`` carries the Qwen2 QKV bias. ``rmsnorm_QK_pre_rope_enabled``
        is False, because Qwen2 has no QK-norm.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        batch = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        s_decode = tokens // batch
        assert tokens == batch * s_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({batch}); got s_decode={s_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        s_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank
        x = hidden_states.view(batch, s_decode, hidden)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(batch, s_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(batch, s_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        assert positions is not None
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, batch * s_decode).to(torch.float32),
            bs=batch,
            q_head=self.num_attention_heads_per_rank,
            s_active=s_decode,
            s_prior=s_ctx,
            start_pos=None,
            block_len=block_size,
        )

        # The kernel writes the new K and V into the paged cache.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, batch
        )

        if nkh > 1:
            # More than one KV head per rank: a per-head 3D block table and
            # the 4D cache.
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )
            k_cache, v_cache = self.k_cache, self.v_cache
        else:
            # One KV head per rank: the 3D cache and the 2D block table.
            active_blocks_table = block_table.to(torch.int32)
            k_cache = self.k_cache_3d if self.k_cache_3d is not None else self.k_cache
            v_cache = self.v_cache_3d if self.v_cache_3d is not None else self.v_cache

        output = NF.attention_decode(
            X=x,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias.unsqueeze(0),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


class LlavaOnevisionTextMLP(nn.Module):
    """Qwen2 SiLU gated MLP with TP sharding of the intermediate dimension.

    - Prefill: RMSNorm on the SP shard, all-gather, MLP, reduce-scatter.
    - Decode: MLP with the residual add and the RMSNorm fused into the
      kernel, then an all-reduce.

    The intermediate size of a rank (4736 for the 7B model at TP 4) is larger
    than one NKI prefill call takes (4096 columns), so the weights hold equal,
    zero-padded chunks (2 x 2432 at TP 4, ``weight_loaders.py``). Each chunk is
    one ``NF.mlp`` call. Each call writes its output in BF16, and the chunk
    outputs are added in FP32 and rounded to BF16 once, before the TP
    reduction.
    """

    def __init__(self, config: LlavaOnevisionTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Intermediate size {config.intermediate_size} does not divide by "
                f"tensor_parallel_size {self.world_size}. Use a "
                "tensor_parallel_size that divides it."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.num_chunks, self.chunk = mlp_chunk_layout(self.intermediate_size_per_rank)
        dtype = config.torch_dtype

        self.post_attention_layernorm = LlavaOnevisionTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, self.hidden_size, self.chunk, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, self.hidden_size, self.chunk, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.num_chunks, self.chunk, self.hidden_size, dtype=dtype)
        )

        args = (self.intermediate_size_per_rank, self.num_chunks, self.chunk)
        set_weight_loader(self.gate_proj_weight, chunked_in_proj_loader(*args))
        set_weight_loader(self.up_proj_weight, chunked_in_proj_loader(*args))
        set_weight_loader(self.down_proj_weight, chunked_out_proj_loader(*args))

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the MLP. This module owns ``post_attention_layernorm``.

        Decode folds the norm into the kernel. ``fused_add_tensor`` also folds
        the attention residual into the first chunk call; the return is then
        ``(output, residual_sum)``, and the layer uses the sum as its next
        residual. Prefill normalizes on the SP shard before the all-gather and
        takes no fused add.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path must not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        eps = self.post_attention_layernorm.variance_epsilon
        fused_add_result = None
        if is_prefill:
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        mlp_input = hidden_states
        # Each chunk call writes its output in the model dtype, and the sum of
        # the chunks is in FP32. Do not set output_dtype to FP32: the decode
        # kernel then keeps the normalized input in FP32, and its matmul does
        # not take a BF16 weight with an FP32 input.
        out = None
        for c in range(self.num_chunks):
            fuse = fused_add_tensor is not None and c == 0
            result = NF.mlp(
                mlp_input,
                self.gate_proj_weight[c],
                self.up_proj_weight[c],
                self.down_proj_weight[c],
                # Column tiling adds a transpose of the gate-up product before
                # the down projection; keep it off.
                column_tiling=False,
                eps=eps,
                ln_w=ln_w,
                norm_type=norm_type,
                fused_add_tensor=fused_add_tensor if fuse else None,
                store_fused_add_result=fuse,
            )
            if fuse:
                part, fused_add_result = result
                # Keep the residual sum in the model dtype, as the HF BF16
                # residual add does.
                fused_add_result = fused_add_result.to(hidden_states.dtype)
                # The later chunks read the residual sum and normalize it again.
                mlp_input = fused_add_result
            else:
                part = result
            part = part.to(torch.float32)
            out = part if out is None else out + part
        output = out.to(hidden_states.dtype)

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class LlavaOnevisionTextDecoderLayer(nn.Module):
    """One Qwen2 decoder layer: ``x + attn(norm(x))``, then ``x + mlp(norm(x))``."""

    def __init__(self, config: LlavaOnevisionTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = LlavaOnevisionTextAttention(config, layer_idx=layer_idx)
        self.mlp = LlavaOnevisionTextMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = _is_decode_step(attn_metadata, self.layer_idx)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        if is_decode:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        return residual + hidden_states


class LlavaOnevisionTextModel(nn.Module):
    """Qwen2 text decoder backbone.

    Sequence parallelism on the prefill residual needs ``T % tp == 0`` and
    ``T > tp`` for the padded prefill length ``T``.
    """

    def __init__(self, config: LlavaOnevisionTextConfig):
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
                LlavaOnevisionTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlavaOnevisionTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlavaOnevisionTextRotaryEmbedding(config)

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
        is_prefill = not _is_decode_step(attn_metadata)

        # VocabDimShardedEmbedding scatters the prefill tokens to the SP layout.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Prompt embeddings (vLLM's prompt-embeds input) replace the token
        # embeddings at the positions where is_token_ids is False.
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

        # All-gather the SP shards to rebuild the full prefill sequence.
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


class LlavaOnevisionForCausalLM(nn.Module):
    """The LLaVA-OneVision language model: Qwen2 decoder, LM head and sampler."""

    def __init__(self, config: LlavaOnevisionTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config
        self.language_model = LlavaOnevisionTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # The LM head is sharded over the vocabulary (column parallel).
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Vocabulary size {config.vocab_size} does not divide by "
                f"tensor_parallel_size {self.world_size}. Use a "
                "tensor_parallel_size that divides it."
            )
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

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        The decode graph compiles at ``-O3``; the prefill graph keeps the base
        arguments.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])  # doctest: +SKIP
            ['-O3']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "LlavaOnevisionForCausalLM":
        """Build the model from the HF config and the text NeuronConfig."""
        return cls(LlavaOnevisionTextConfig.from_configs(hf_config, neuron_config))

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
        """Run one prefill or decode step: decoder, LM head, then the sampler."""
        positions = positions.to(torch.int32)
        is_prefill = not _is_decode_step(attn_metadata)

        num_tokens = input_ids.shape[0]
        if is_prefill and (
            num_tokens <= self.world_size or num_tokens % self.world_size != 0
        ):
            raise ValueError(
                f"Prefill length {num_tokens} does not fit sequence parallelism "
                f"(world_size={self.world_size}). The padded prefill length must "
                f"be larger than {self.world_size} and divisible by it."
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

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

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
            k_cache = kv_caches[layer_name][0]
            v_cache = kv_caches[layer_name][1]
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache
            # The decode kernel at one KV head per rank takes a 3D cache.
            # Make the view one time here.
            if k_cache.dim() == 4 and k_cache.shape[1] == 1:
                layer.self_attn.k_cache_3d = k_cache.squeeze(1)
                layer.self_attn.v_cache_3d = v_cache.squeeze(1)

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the model parameter name -> checkpoint key(s) of the decoder.

        Example:
            >>> m = LlavaOnevisionForCausalLM.build_text_weight_mappings(1, False)
            >>> m["lm_head.weight"]
            'language_model.lm_head.weight'
        """
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
            "lm_head.weight": (
                f"{HF_TEXT_PREFIX}.embed_tokens.weight"
                if tie_word_embeddings
                else HF_LM_HEAD_KEY
            ),
        }
        for layer_id in range(num_hidden_layers):
            ours = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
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
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            # The two layer norms live in the modules that fold them in.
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
        """Load the decoder and LM head weights of this rank, cast to BF16.

        The vision tower, the projector and ``image_newline`` are not read.
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
