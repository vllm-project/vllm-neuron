# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-3-Vision composed model (BF16).

Top-level ``Phi3VForCausalLM``: image encoder (CLIP + HD transform + projector)
and a Phi-3-mini text decoder.

The text decoder is dense: 32 layers, 32 Q heads and 32 KV heads, head_dim 96,
fused ``qkv_proj`` and ``gate_up_proj`` checkpoint tensors, SiLU gated MLP,
RMSNorm, and LongRoPE ("su") position scaling. There is no bias.

Reference: ``modeling_phi3_v.py`` and ``image_embedding_phi3_v.py`` of
microsoft/Phi-3-vision-128k-instruct@ed2772fabe9dc9acd0caad54b62761d92520cc44.

Comment markers: ``>>> PARALLELISM: ... <<<`` marks the tensor-parallel
structure, ``<-- MODEL-SPECIFIC: ...`` marks what is specific to Phi-3-Vision.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import (
    CROP_SIZE,
    Phi3VConfig,
    Phi3VTextConfig,
    num_gather_rows,
)
from .vision_encoder import Phi3VImageEncoder, build_hd_gather_plan
from .weight_loaders import (
    pad_head_dim,
    text_gate_up_weight_loader,
    text_o_proj_weight_loader,
    text_qkv_weight_loader,
)

HF_TEXT_PREFIX = "model"
HF_LM_HEAD_KEY = "lm_head.weight"


# =============================================================================
# Text decoder
# =============================================================================


class Phi3VRMSNorm(nn.Module):
    """RMSNorm in FP32, as the reference ``Phi3RMSNorm``."""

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


class Phi3VLongRoPE(nn.Module):
    """LongRoPE ("su") rotary embedding.

    <-- MODEL-SPECIFIC: The reference ``Phi3SuScaledRotaryEmbedding`` divides
    each inverse frequency by a per-dimension factor. It uses ``long_factor``
    when ``max(position_ids) + 1 > original_max_position_embeddings``, else
    ``short_factor``. Both cos and sin are multiplied by the attention factor.

    The graph computes both tables and selects one with ``torch.where``. The
    condition is ``any(positions >= original_max_position_embeddings)`` over
    the step. Thus one step uses one factor set for all its sequences.
    ``use_long_rope`` forces one set.
    """

    def __init__(self, config: Phi3VTextConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.original_max = config.original_max_position_embeddings
        self.use_long_rope = config.use_long_rope
        self.attention_factor = config.rope_attention_factor()
        scaling = config.rope_scaling
        half = self.head_dim // 2
        if scaling is None:
            short = long = [1.0] * half
        else:
            short, long = scaling["short_factor"], scaling["long_factor"]
        # Constant buffers. Make them on CPU, because the model is built on meta.
        with torch.device("cpu"):
            base = self.rope_theta ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
            )
            self.register_buffer(
                "inv_freq_short",
                1.0 / (torch.tensor(short, dtype=torch.float32) * base),
                persistent=False,
            )
            self.register_buffer(
                "inv_freq_long",
                1.0 / (torch.tensor(long, dtype=torch.float32) * base),
                persistent=False,
            )

    def _tables(
        self, inv_freq: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float()[:, None] * inv_freq.to(positions.device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        cos = emb.cos() * self.attention_factor
        sin = emb.sin() * self.attention_factor
        return cos.to(dtype), sin.to(dtype)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_long_rope is not None:
            inv = self.inv_freq_long if self.use_long_rope else self.inv_freq_short
            return self._tables(inv, positions, dtype)
        cos_s, sin_s = self._tables(self.inv_freq_short, positions, dtype)
        cos_l, sin_l = self._tables(self.inv_freq_long, positions, dtype)
        use_long = torch.any(positions >= self.original_max)
        return torch.where(use_long, cos_l, cos_s), torch.where(use_long, sin_l, sin_s)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# The nkilib decode RoPE accepts d_head 64 or 128 only. The attention keeps
# each head in a padded layout of this width.
PADDED_HEAD_DIM = 128


class Phi3VTextAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks. 32 KV heads give 2 KV heads on
      each of 16 ranks, so no KV head is replicated.
    - Prefill: all-gather from SP -> fused RMSNorm + QKV kernel -> RoPE ->
      flash attention -> O projection -> reduce-scatter to SP.
    - Decode: fused attention megakernel (norm, QKV, RoPE, cache update,
      attention, O projection) -> all-reduce.

    <-- MODEL-SPECIFIC: padded head layout.
    - The head dimension is 96. The fused RoPE of the decode kernel accepts
      only 64 or 128. Thus each head has the padded layout
      ``[d0..d47, 0 x 16, d48..d95, 0 x 16]`` of width 128.
    - RoPE on 128 pairs element i with element i + 64. This is the same pair
      as element i with element i + 48 in the 96 layout, so the result is
      exact. The pad elements stay 0, so the dot products do not change.
    - The QKV weight has zero columns in the pad slots. The O weight has zero
      rows in the pad slots. The KV cache stores 128 elements for each head.
    - The softmax scale stays ``96 ** -0.5``.
    - Prefill RoPE runs in torch after the QKV kernel, on the padded layout.
    """

    def __init__(self, config: Phi3VTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.cache_head_dim = PADDED_HEAD_DIM
        if self.head_dim % 2 != 0 or self.head_dim > self.cache_head_dim:
            raise ValueError(
                f"head_dim {self.head_dim} is not even or is larger than "
                f"{self.cache_head_dim}. The padded head layout cannot hold it."
            )
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads {self.num_attention_heads} does not divide "
                f"by the TP size {self.world_size}."
            )

        # >>> PARALLELISM: Head sharding <<<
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

        q_size = self.num_attention_heads_per_rank * self.cache_head_dim
        kv_size = self.num_key_value_heads_per_rank * self.cache_head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        self.input_layernorm = Phi3VRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        self.k_cache = None
        self.v_cache = None

        # <-- MODEL-SPECIFIC: the checkpoint fuses Q, K and V in one tensor
        set_weight_loader(
            self.qkv_proj_weight,
            text_qkv_weight_loader(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                self.num_kv_replicas,
                padded_head_dim=self.cache_head_dim,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            text_o_proj_weight_loader(
                self.num_attention_heads_per_rank,
                self.head_dim,
                padded_head_dim=self.cache_head_dim,
            ),
        )

    def _padded_rope(
        self, position_embeddings: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad the ``[T, head_dim]`` cos and sin tables to the padded head layout.

        The pad elements of Q and K are 0, so the pad value of the tables has
        no effect. The function uses 0.
        """
        cos, sin = position_embeddings
        return (
            pad_head_dim(cos, 1, self.head_dim, self.cache_head_dim),
            pad_head_dim(sin, 1, self.head_dim, self.cache_head_dim),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Dispatch to prefill or decode. This module owns ``input_layernorm``."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]

        # Step 1: Fused input RMSNorm + QKV projection (NKI). No fused RoPE.
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # [T, Nh, Dh] -> [Nh, T, Dh]
        hd = self.cache_head_dim
        q = q.view(tokens, self.num_attention_heads_per_rank, hd).transpose(0, 1)
        k = k.view(tokens, self.num_key_value_heads_per_rank, hd).transpose(0, 1)
        v = v.view(tokens, self.num_key_value_heads_per_rank, hd).transpose(0, 1)

        # Step 2: RoPE in torch on the padded layout (see the class docstring).
        # The reference applies it in the activation dtype, with cos and sin in
        # that dtype.
        cos, sin = self._padded_rope(position_embeddings)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # Step 3: Update the KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkv = self.num_key_value_heads_per_rank
        k_flat = k.reshape(-1, hd).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, hd).to(self.v_cache.dtype)
        head_indices_for_put = torch.arange(
            nkv, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkv)
        position_indices_for_put = position_indices.repeat(nkv)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Step 4: Causal attention (NKI)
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

        # Step 5: O projection (NKI)
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused decode megakernel with TP. <<<"""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count {tokens} is not a multiple of batch size {B}."
        )
        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

        # The kernel takes the first half of the padded tables: [64, B, S].
        cos, sin = self._padded_rope(position_embeddings)
        half_d = self.cache_head_dim // 2
        cos_kernel = (
            cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)

        # The kernel folds the KV heads of the cache into the batch. At TP 16
        # each rank holds 2 KV heads, so the mask is built for that folded
        # layout (``kv_heads``). attention_decode converts the shared block
        # table and write slots to the per-head form of the kernel.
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

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=self.input_layernorm.variance_epsilon,
            rmsnorm_X_gamma=self.input_layernorm.weight.view(1, -1),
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


class Phi3VTextMLP(nn.Module):
    """SiLU gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP + SP <<<
    - Prefill: norm on the SP shard -> all-gather -> NKI MLP -> reduce-scatter.
    - Decode: NKI MLP with fused residual add and RMSNorm -> all-reduce.

    <-- MODEL-SPECIFIC: the checkpoint fuses gate and up as ``[gate | up]``.
    """

    def __init__(self, config: Phi3VTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size {config.intermediate_size} does not divide "
                f"by the TP size {self.world_size}."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        isr = self.intermediate_size_per_rank
        dtype = config.torch_dtype

        self.post_attention_layernorm = Phi3VRMSNorm(
            self.hidden_size, config.rms_norm_eps, dtype
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, isr, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, isr, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(isr, self.hidden_size, dtype=dtype)
        )

        set_weight_loader(
            self.gate_proj_weight,
            text_gate_up_weight_loader(config.intermediate_size, isr, part=0),
        )
        set_weight_loader(
            self.up_proj_weight,
            text_gate_up_weight_loader(config.intermediate_size, isr, part=1),
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=isr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the MLP. This module owns ``post_attention_layernorm``.

        With ``fused_add_tensor`` (decode only) the return is ``(output, sum)``.
        """
        if is_prefill and fused_add_tensor is not None:
            raise ValueError(
                "The prefill path does not fuse the residual add. Give "
                "fused_add_tensor on decode only."
            )
        if is_prefill:
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        # <-- MODEL-SPECIFIC: silu(gate) * up
        result = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            column_tiling=False,
            eps=self.post_attention_layernorm.variance_epsilon,
            ln_w=ln_w,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=fused_add_tensor is not None,
        )
        if fused_add_tensor is not None:
            output, fused_add_result = result
        else:
            output, fused_add_result = result, None

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        if fused_add_result is not None:
            return output, fused_add_result
        return output


class Phi3VTextDecoderLayer(nn.Module):
    """Pre-norm decoder layer. The sub-modules own the norms."""

    def __init__(self, config: Phi3VTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Phi3VTextAttention(config, layer_idx=layer_idx)
        self.mlp = Phi3VTextMLP(config)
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
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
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


class Phi3VTextModel(nn.Module):
    """Phi-3-Vision text decoder backbone.

    >>> PARALLELISM: TP + SP on the prefill residual. Decode is TP-only. <<<
    """

    def __init__(self, config: Phi3VTextConfig):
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
            [Phi3VTextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Phi3VRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Phi3VLongRoPE(config)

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
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Image merge (prefill only). The merge maps the SP coordinates itself.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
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

        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(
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
# Composed model
# =============================================================================


def plan_image_groups(
    num_crops: list[int], buckets: list[int]
) -> list[tuple[list[int], int]]:
    """Group images in order into encoder calls. Each group fits one crop bucket.

    Args:
        num_crops: The crop count of each image (``1 + h_crop * w_crop``).
        buckets: The configured crop buckets.

    Returns:
        A list of ``(image indices, bucket)``. The bucket is the smallest
        bucket that holds the crops of the group.

    Example:
        >>> plan_image_groups([17, 5, 2], [20])
        [([0], 20), ([1, 2], 20)]
    """
    if not buckets:
        raise ValueError(
            "num_encoder_input_buckets is empty. Set at least one crop bucket."
        )
    buckets = sorted(buckets)
    largest = buckets[-1]
    groups: list[list[int]] = []
    total = 0
    for i, crops in enumerate(num_crops):
        if crops > largest:
            raise ValueError(
                f"Image {i} has {crops} crops. The largest encoder bucket holds "
                f"{largest} crops. Add a larger bucket to num_encoder_input_buckets."
            )
        if not groups or total + crops > largest:
            groups.append([])
            total = 0
        groups[-1].append(i)
        total += crops
    result = []
    for group in groups:
        crops = sum(num_crops[i] for i in group)
        result.append((group, next(b for b in buckets if b >= crops)))
    return result


class Phi3VForCausalLM(nn.Module, SupportsEncoderWarmup):
    """Composed Phi-3-Vision model: image encoder + text decoder.

    ``SupportsEncoderWarmup`` lets the shared encoder warmup compile the image
    encoder for each crop bucket before the first request.
    """

    def __init__(self, config: Phi3VConfig):
        super().__init__()
        vision_nc = config.vision_config.neuron_config if config.vision_config else None
        self.mm_encoder_only = bool(vision_nc and vision_nc.mm_encoder_only)
        self.mm_language_model_only = bool(
            vision_nc and vision_nc.mm_language_model_only
        )

        self.config = config
        self.text_config = config.text_config

        # The V1 runner compiles the encoder through the ``visual`` attribute.
        if config.vision_config is not None and not self.mm_language_model_only:
            self.visual = Phi3VImageEncoder(config.vision_config)
        else:
            self.visual = None
        self.language_model = (
            None if self.mm_encoder_only else Phi3VTextModel(config.text_config)
        )

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
            tc = config.text_config
            if tc.vocab_size % self.world_size != 0:
                raise ValueError(
                    f"vocab_size {tc.vocab_size} does not divide by the TP size "
                    f"{self.world_size}."
                )
            # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                tc.hidden_size,
                tc.vocab_size,
                bias=False,
                dtype=tc.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            transposed = self.lm_head.weight_layout == "in_out"
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1 if transposed else 0,
                    shard_size=tc.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=transposed,
                    pad_dim=0 if transposed else 1,
                    padded_size=tc.hidden_size,
                    unpadded_size=tc.hidden_size,
                ),
            )
            self.sampler = (
                Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )
                if self.on_device_sampling_config is not None
                else None
            )
        else:
            self.lm_head = None
            self.sampler = None

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the image encoder. None on a language-only pool."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only encoder inputs for one crop bucket.

        The shapes match ``embed_multimodal``: ``bucket`` crops and
        ``num_gather_rows(bucket)`` gather and write rows.
        """
        vc = self.config.vision_config
        rows = num_gather_rows(bucket)
        gather_indices, _ = build_hd_gather_plan([], bucket)
        return {
            "pixel_values": torch.zeros(
                bucket, 3, CROP_SIZE, CROP_SIZE, dtype=vc.torch_dtype, device=device
            ),
            "gather_indices": gather_indices.to(device),
            "write_indices": torch.zeros(rows, dtype=torch.int64, device=device),
        }

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ) -> "Phi3VForCausalLM":
        """Build the composed model from a HF config and the neuron configs."""
        config = Phi3VConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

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
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step."""
        positions = positions.to(torch.int32)
        first = attn_metadata["layers.0.self_attn"]
        is_prefill = first["max_query_len"] > first["decode_token_threshold"]

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is too short for sequence parallelism "
                f"(world_size={self.world_size}). Use a length larger than "
                f"{self.world_size} that divides by {self.world_size}."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        if self.on_device_sampling_config is None:
            return logits
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.cache_head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        if self.language_model is None:
            return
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
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the text parameter name -> checkpoint key map."""
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{p}.embed_tokens.weight",
            "language_model.norm.weight": f"{p}.norm.weight",
            "lm_head.weight": (
                f"{p}.embed_tokens.weight" if tie_word_embeddings else HF_LM_HEAD_KEY
            ),
        }
        for i in range(num_hidden_layers):
            ours = f"language_model.layers.{i}"
            hf = f"{p}.layers.{i}"
            mappings.update(
                {
                    f"{ours}.self_attn.qkv_proj_weight": f"{hf}.self_attn.qkv_proj.weight",
                    f"{ours}.self_attn.o_proj_weight": f"{hf}.self_attn.o_proj.weight",
                    f"{ours}.self_attn.input_layernorm.weight": f"{hf}.input_layernorm.weight",
                    f"{ours}.mlp.post_attention_layernorm.weight": (
                        f"{hf}.post_attention_layernorm.weight"
                    ),
                    f"{ours}.mlp.gate_proj_weight": f"{hf}.mlp.gate_up_proj.weight",
                    f"{ours}.mlp.up_proj_weight": f"{hf}.mlp.gate_up_proj.weight",
                    f"{ours}.mlp.down_proj_weight": f"{hf}.mlp.down_proj.weight",
                }
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text shard of this rank, then the image encoder shard."""
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers), self.text_config.tie_word_embeddings
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            rank_sharded = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device, strict=False
            ).state_dict
            for name, tensor in rank_sharded.items():
                if tensor.dtype != self.text_config.torch_dtype:
                    rank_sharded[name] = tensor.to(self.text_config.torch_dtype)
            self.load_state_dict(rank_sharded, strict=False, assign=True)

        if self.visual is not None:
            self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)

    # ------------------------------------------------------------------
    # Image path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_sizes: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode images and write the image tokens to the on-device cache.

        Args:
            pixel_values: ``[N, P, 3, 336, 336]`` or a list of ``[P_i, 3, 336,
                336]``. Crop 0 is the global crop. The processor pads the
                crops to ``P``. The encoder reads ``1 + h_crop * w_crop`` crops.
            image_sizes: ``[N, 2]`` HD image ``(height, width)`` in pixels.
            image_embeds: Not supported.
            encoder_cache: The ``EncoderCacheBlocks`` of the worker.
            mm_hashes: One identifier for each image.
        """
        if image_embeds is not None:
            raise NotImplementedError(
                "Phi-3-Vision image_embeds input is not supported. Give pixel values."
            )
        if pixel_values is None or image_sizes is None:
            raise ValueError("embed_multimodal needs pixel_values and image_sizes.")
        cache = encoder_cache
        vc = self.config.vision_config

        sizes = [
            tuple(int(v) for v in s) for s in torch.as_tensor(image_sizes).tolist()
        ]
        grids = [(h // CROP_SIZE, w // CROP_SIZE) for h, w in sizes]
        num_images = len(grids)
        if mm_hashes is None or len(mm_hashes) != num_images:
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"hashes for {num_images} images. Give one mm_hash for each image."
            )
        crops_per_image = [1 + h * w for h, w in grids]
        images = [pixel_values[i][: crops_per_image[i]] for i in range(num_images)]

        groups = plan_image_groups(
            crops_per_image, vc.neuron_config.num_encoder_input_buckets
        )
        device = next(self.visual.parameters()).device
        bs = cache.block_size
        scratch_base = cache.scratch_block_id * bs

        for image_ids, bucket in groups:
            gather_indices, counts = build_hd_gather_plan(
                [grids[i] for i in image_ids], bucket
            )
            rows = gather_indices.shape[0]
            write = [scratch_base + (k % bs) for k in range(rows)]
            offset = 0
            for i, count in zip(image_ids, counts):
                block_ids = cache.allocate(
                    mm_hashes[i], cache.dense_tokens_per_block(count, bs)
                )
                for j in range(count):
                    write[offset + j] = block_ids[j // bs] * bs + j % bs
                offset += count

            crops = torch.cat([images[i] for i in image_ids], dim=0)
            if crops.shape[0] < bucket:
                pad = crops.new_zeros(bucket - crops.shape[0], *crops.shape[1:])
                crops = torch.cat([crops, pad], dim=0)

            self.visual(
                pixel_values=crops.to(dtype=vc.torch_dtype, device=device),
                gather_indices=gather_indices.to(device),
                write_indices=torch.tensor(write, dtype=torch.int64).to(device),
                encoder_cache_buffer=cache.buffer,
            )
