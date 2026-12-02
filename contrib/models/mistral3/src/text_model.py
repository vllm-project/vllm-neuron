# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mistral text decoder layers, adapted from ``vllm_neuron/model/llama3/model.py``.

The Mistral decoder of Mistral-Small-3.1 has the layer structure of Llama, so
these classes are adapted from ``LlamaRMSNorm``, ``LlamaRotaryEmbedding``,
``LlamaAttention``, ``LlamaMLP`` and ``LlamaDecoderLayer`` of
``vllm_neuron/model/llama3/model.py`` at vLLM Neuron 0.32.0.1.3.0. A contrib
folder must not import another model package, so the pieces are here, cut
down to the BF16 path with tensor parallelism (TP) and sequence parallelism
(SP) and a prefill in one step.

Left out from the source module: quantization, LoRA, attention DP, MLP DP,
embedding DP, decode context parallelism, the FP8 KV cache, segmented prefill,
the ``llama3`` RoPE scaling and the speculative-decoding hooks. The prefill KV
write maps the padding slots (-1) to the null block through
``paged_slot_indices`` of ``vllm_neuron.model.kv_cache``.

Compute paths (the shared kernels of ``vllm_neuron.functional``):

- Prefill: ``NF.qkv_proj`` (fused QKV projection with RoPE),
  ``NF.flash_attention`` over the tokens of the step, ``NF.o_proj`` and
  ``NF.mlp``.
- Decode: ``NF.attention_decode`` (QKV projection, RoPE, the in-place KV cache
  write, attention over the paged KV cache and the O projection in one
  kernel) and ``NF.mlp``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Mistral-specific.
"""

from __future__ import annotations

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Mistral3TextConfig

# The decode mask depends only on the positions and the cache geometry, which
# every layer shares. The first layer builds it, and the other layers read it
# from the attention metadata under this key.
_DECODE_MASK_CACHE_KEY = "_cached_decode_mask"


def wait_collective(tensor: torch.Tensor) -> torch.Tensor:
    """Return a plain tensor for the output of a functional collective.

    In CPU mode a collective returns a lazy ``AsyncCollectiveTensor``, and the
    NKI kernel call of the NKI simulator has no rule for that subclass. Wait for
    the value before a kernel call. On a Neuron device the collective returns a
    plain tensor, and this function returns it unchanged.
    """
    if isinstance(tensor, AsyncCollectiveTensor):
        tensor = tensor.wait()
    return tensor


def is_prefill_step(attn_metadata: dict, layer_idx: int = 0) -> bool:
    """Return True when the step is a prefill (more than one query token).

    Example:
        >>> meta = {"layers.0.self_attn": {"max_query_len": 7,
        ...                                 "decode_token_threshold": 1}}
        >>> is_prefill_step(meta)
        True
    """
    entry = attn_metadata[f"layers.{layer_idx}.self_attn"]
    return entry["max_query_len"] > entry["decode_token_threshold"]


# =============================================================================
# Norm and RoPE
# =============================================================================


class Mistral3RMSNorm(nn.Module):
    """RMS normalization, computed in FP32 and cast back to the input dtype.

    The same computation as ``MistralRMSNorm`` of transformers.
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
        return (self.weight * hidden_states).to(input_dtype)


class Mistral3RotaryEmbedding(nn.Module):
    """Default rotary position embedding (no frequency scaling).

    <-- MODEL-SPECIFIC: Mistral-Small-3.1 uses ``rope_theta`` 1e9.
    """

    def __init__(self, config: Mistral3TextConfig):
        super().__init__()
        self.rope_theta = float(config.rope_parameters["rope_theta"])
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
        """Return ``cos`` and ``sin``, each ``[T, head_dim]``, for the positions."""
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(
            0, 1
        )  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Attention
# =============================================================================


def tp_kv_layout(num_kv_heads: int, tp_size: int) -> tuple[int, int]:
    """Return ``(kv_heads_per_rank, kv_replicas)`` for a TP degree.

    When the TP degree is at least the KV head count, each rank holds one KV
    head and ``tp_size / num_kv_heads`` ranks share it.

    Raises:
        ValueError: If neither count divides the other.

    Example:
        >>> tp_kv_layout(8, 16)
        (1, 2)
        >>> tp_kv_layout(8, 4)
        (2, 1)
    """
    if tp_size >= num_kv_heads:
        if tp_size % num_kv_heads != 0:
            raise ValueError(
                f"The TP size ({tp_size}) is not a multiple of num_key_value_heads "
                f"({num_kv_heads}). Use a tensor_parallel_size that divides or is "
                "a multiple of the KV head count."
            )
        return 1, tp_size // num_kv_heads
    if num_kv_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads ({num_kv_heads}) is not a multiple of the TP "
            f"size ({tp_size})."
        )
    return num_kv_heads // tp_size, 1


class Mistral3Attention(nn.Module):
    """GQA attention with TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - The Q heads are sharded across the TP ranks (see ``tp_kv_layout`` for
      the KV heads).
    - Prefill: all-gather from SP, QKV projection with the fused RoPE,
      attention, O projection, reduce-scatter back to SP.
    - Decode: the fused attention block kernel, then an all-reduce.

    <-- MODEL-SPECIFIC: no bias, no sinks, no sliding window, ``head_dim``
    from the config.
    """

    def __init__(self, config: Mistral3TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group and head sharding <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of the TP size ({self.world_size}). Use a "
                "tensor_parallel_size that divides the head count."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank, self.num_kv_replicas = tp_kv_layout(
            self.num_key_value_heads, self.world_size
        )
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )

        # The model binds the KV caches through bind_kv_cache().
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
        positions: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        if not is_prefill_step(attn_metadata, self.layer_idx):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: all-gather from SP <<<
        if self.world_size > 1:
            hidden_states = wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def _write_paged_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the new K/V of the step into the paged cache.

        ``paged_slot_indices`` sends each padding slot (-1) to the null block,
        so a padding token never writes into the block of a live sequence.

        Args:
            k: ``[kv_heads_per_rank, T, head_dim]`` keys after RoPE.
            v: ``[kv_heads_per_rank, T, head_dim]`` values.
            slot_mapping: ``[T]`` flat cache slots, -1 for a padding token.
            block_size: Tokens per KV cache block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(nkh, dtype=torch.long, device=k.device)
        head_indices = head_indices.repeat_interleave(slot_mapping.shape[0])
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
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        """Prefill attention over the tokens of the step.

        The factory refuses the settings under which a prompt prefills in more
        than one step (segmented prefill, a step budget below the model length,
        prefix caching). So the step holds the whole prompt, and causal
        ``NF.flash_attention`` over its tokens sees the whole context.

        Raises:
            ValueError: If the metadata selects segmented prefill.
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        layer_name = f"layers.{self.layer_idx}.self_attn"
        if attn_metadata[layer_name].get("kv_segment_size"):
            raise ValueError(
                "Segmented prefill is not supported. Remove "
                "kv_segment_size_buckets from neuron_config, and set "
                "--max-num-batched-tokens to --max-model-len."
            )
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape
        cos, sin = position_embeddings

        # <-- MODEL-SPECIFIC: RoPE is fused into the QKV kernel.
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
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: reduce-scatter back to SP <<<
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
        """Decode with the fused attention block kernel.

        >>> PARALLELISM: each rank runs its heads, then the TP all-reduce. <<<
        The kernel writes the new K/V into the cache in place
        (``update_cache=True``).
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count ({tokens}) is not a multiple of the batch "
                f"size ({B}). Give the same token count for each sequence."
            )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

        # RoPE in the kernel layout: [T, Hd] -> [Hd/2, B, S].
        cos, sin = position_embeddings
        half_d = self.head_dim // 2

        def _rope_kernel_layout(t: torch.Tensor) -> torch.Tensor:
            return (
                t[:, :half_d]
                .view(B, S_decode, half_d)
                .permute(2, 0, 1)
                .contiguous()
                .to(self.dtype)
            )

        attention_mask = attn_metadata.get(_DECODE_MASK_CACHE_KEY)
        if attention_mask is None:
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
            attn_metadata[_DECODE_MASK_CACHE_KEY] = attention_mask

        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=_rope_kernel_layout(cos),
            sin=_rope_kernel_layout(sin),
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

        # >>> PARALLELISM: TP all-reduce of the O projection partial sums <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# MLP
# =============================================================================


class Mistral3MLP(nn.Module):
    """SwiGLU MLP with the intermediate dimension sharded across the TP ranks.

    >>> PARALLELISM: prefill all-gathers from SP and reduce-scatters back;
    decode all-reduces. <<<

    <-- MODEL-SPECIFIC: ``down(silu(gate(x)) * up(x))``, no bias.
    """

    def __init__(self, config: Mistral3TextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not a "
                f"multiple of the TP size ({self.world_size}). Use a "
                "tensor_parallel_size that divides the intermediate size."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype
        h = config.hidden_size
        i = self.intermediate_size_per_rank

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

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # >>> PARALLELISM: all-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            norm_type=NormType.NO_NORM,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Decoder layer
# =============================================================================


class Mistral3DecoderLayer(nn.Module):
    """Pre-norm layer: RMSNorm, attention, residual, RMSNorm, MLP, residual.

    During prefill the input and the output are in the SP layout
    (``T / TP`` tokens on each rank).
    """

    def __init__(self, config: Mistral3TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = Mistral3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Mistral3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Mistral3Attention(config, layer_idx=layer_idx)
        self.mlp = Mistral3MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        is_prefill = is_prefill_step(attn_metadata, self.layer_idx)

        residual = hidden_states
        hidden_states = self.input_layernorm(wait_collective(hidden_states))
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
