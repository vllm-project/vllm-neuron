# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Llama 3 text decoder pieces, adapted from ``vllm_neuron/model/llama3``.

Adapted from ``vllm_neuron/model/llama3/config.py`` and
``vllm_neuron/model/llama3/model.py`` of vLLM Neuron 0.32.0.1.3.0, cut down to
the BF16 path with tensor parallelism (TP) and sequence parallelism (SP). The
Idefics3 text decoder is a Llama 3 decoder, and a contrib folder must not
import another model package, so the pieces the model needs are here:
``LlamaTextConfig``, ``LlamaRMSNorm``, ``LlamaRotaryEmbedding`` (with the
``llama3`` frequency scaling), ``LlamaAttention``, ``LlamaMLP`` and
``LlamaDecoderLayer``.

Left out from the source modules: quantization, LoRA, attention DP, MLP DP,
decode context parallelism, the FP8 KV cache and the speculative-decoding
hooks. The prefill KV write maps the padding slots (-1) to the null block
through ``paged_slot_indices`` of ``vllm_neuron.model.kv_cache``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Llama-specific.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

# The decode mask depends only on the positions and the cache geometry, which
# every layer shares. The first layer builds it, and the other layers read it
# from the attention metadata under this key.
_DECODE_MASK_CACHE_KEY = "_cached_decode_mask"

#: The RoPE types that ``LlamaRotaryEmbedding`` implements.
SUPPORTED_ROPE_TYPES = ("default", "llama3")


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


# =============================================================================
# Config
# =============================================================================


@dataclass
class LlamaTextConfig:
    """The fields of a Llama text config that the decoder reads.

    ``from_configs`` takes the ``text_config`` of the HF checkpoint config (a
    ``PretrainedConfig``, a dict or a path to a JSON file) and rejects the
    features that the decoder does not implement.
    """

    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 500000.0}
    )
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "LlamaTextConfig":
        """Build the config from a Llama text config.

        Raises:
            ValueError: For a feature that the decoder does not implement.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        if filtered.get("head_dim") is None:
            filtered.pop("head_dim", None)

        # transformers 5 folds rope_theta and rope_scaling into
        # rope_parameters. A raw config.json keeps them at the top level.
        if not isinstance(filtered.get("rope_parameters"), dict):
            rope_scaling = config_dict.get("rope_scaling")
            rope_parameters = dict(rope_scaling) if rope_scaling else {}
            rope_theta = config_dict.get("rope_theta")
            if rope_theta is not None:
                rope_parameters.setdefault("rope_theta", rope_theta)
            rope_parameters.setdefault("rope_type", "default")
            filtered["rope_parameters"] = rope_parameters

        dtype = filtered.get("torch_dtype") or config_dict.get("dtype")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        filtered["torch_dtype"] = dtype or torch.bfloat16

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        config = cls(**filtered)
        config.validate()
        return config

    def validate(self) -> None:
        """Reject the text features that the decoder does not implement."""
        rope_type = self.rope_parameters.get(
            "rope_type", self.rope_parameters.get("type", "default")
        )
        if rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"rope_type {rope_type!r} is not supported for the text decoder. "
                f"Use one of {SUPPORTED_ROPE_TYPES}."
            )
        if "rope_theta" not in self.rope_parameters:
            raise ValueError(
                "The text config has no rope_theta. Supply a Llama text config "
                "with rope_theta."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the text "
                "decoder. The MLP implements SiLU only."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "Attention or MLP bias is not supported for the text decoder. "
                "Use a checkpoint with attention_bias and mlp_bias set to false."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )


# =============================================================================
# Norm and RoPE
# =============================================================================


class LlamaRMSNorm(nn.Module):
    """RMS normalization, computed in FP32 and cast back to the input dtype."""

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


class LlamaRotaryEmbedding(nn.Module):
    """Rotary position embedding with the optional ``llama3`` frequency scaling.

    <-- MODEL-SPECIFIC: the ``llama3`` scaling blends the original and the
    scaled frequencies piecewise, as Llama 3.1 and later define it.
    """

    def __init__(self, config: LlamaTextConfig):
        super().__init__()
        self.rope_parameters = dict(config.rope_parameters)
        self.rope_theta = self.rope_parameters["rope_theta"]
        self.head_dim = config.head_dim
        self.rope_type = self.rope_parameters.get(
            "rope_type", self.rope_parameters.get("type", "default")
        )
        if self.rope_type == "llama3":
            self.scaling_factor = self.rope_parameters.get("factor", 1.0)
            self.low_freq_factor = self.rope_parameters.get("low_freq_factor", 1.0)
            self.high_freq_factor = self.rope_parameters.get("high_freq_factor", 1.0)
            self.orig_max_position = self.rope_parameters.get(
                "original_max_position_embeddings", 8192
            )
        elif self.rope_type != "default":
            raise ValueError(
                f"rope_type {self.rope_type!r} is not supported. Use one of "
                f"{SUPPORTED_ROPE_TYPES}."
            )

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        if self.rope_type == "llama3":
            inv_freq = self._apply_llama3_scaling(inv_freq)
        return inv_freq

    def _apply_llama3_scaling(self, inv_freq: torch.Tensor) -> torch.Tensor:
        """<-- MODEL-SPECIFIC: the Llama 3 piecewise frequency scaling."""
        low_freq_wavelen = self.orig_max_position / self.low_freq_factor
        high_freq_wavelen = self.orig_max_position / self.high_freq_factor
        wave_len = 2 * math.pi / inv_freq

        if self.low_freq_factor != self.high_freq_factor:
            smooth = (self.orig_max_position / wave_len - self.low_freq_factor) / (
                self.high_freq_factor - self.low_freq_factor
            )
        else:
            smooth = torch.zeros_like(wave_len)

        return torch.where(
            wave_len < high_freq_wavelen,
            inv_freq,
            torch.where(
                wave_len > low_freq_wavelen,
                inv_freq / self.scaling_factor,
                (1 - smooth) * inv_freq / self.scaling_factor + smooth * inv_freq,
            ),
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


class LlamaAttention(nn.Module):
    """GQA attention with TP head sharding.

    >>> PARALLELISM: TP + SP <<<
    - The Q heads are sharded across the TP ranks. When the TP degree is at
      least the KV head count, each rank holds one KV head, and
      ``TP / num_kv_heads`` ranks share each KV head.
    - Prefill: all-gather from SP, QKV projection with the fused RoPE,
      attention, O projection, reduce-scatter back to SP.
    - Decode: the fused attention block kernel, then an all-reduce.
    """

    def __init__(self, config: LlamaTextConfig, layer_idx: int):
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
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"The TP size ({self.world_size}) is not a multiple of "
                    f"num_key_value_heads ({self.num_key_value_heads}). Use a "
                    "tensor_parallel_size that divides or is a multiple of the "
                    "KV head count."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.num_key_value_heads}) is not a "
                    f"multiple of the TP size ({self.world_size})."
                )
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1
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
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        if max_query_len <= decode_token_threshold:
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
        """Prefill attention over the full sequence of the step.

        Two branches, picked by the ``kv_segment_size`` of the metadata:

        - Full prefill (``kv_segment_size`` 0): write the new K/V to the cache,
          then ``NF.flash_attention`` over the tokens of the step.
        - Segmented prefill (``kv_segment_size`` > 0): the QKV kernel writes the
          new K/V to the cache, and ``NF.segmented_attention`` reads the earlier
          and the new K/V back through the block table.
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)
        sin_cache = sin.unsqueeze(0)

        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        if kv_segment_size:
            # The kernel writes the post-RoPE K/V into the cache at the flat
            # slots. Rebuild each slot from paged_slot_indices, so that a
            # padding slot points to the null block.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.k_cache.shape[0]
            )
            safe_slots = (block_indices * block_size + position_indices).to(torch.int32)
            q_hbm, _, _ = NF.qkv_proj(
                hidden=hidden_states.unsqueeze(0),
                qkv_weights=self.qkv_proj_weight,
                bias=None,
                d_head=self.head_dim,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                num_q_heads=self.num_attention_heads_per_rank,
                num_kv_heads=self.num_key_value_heads_per_rank,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                use_block_kv=True,
                block_size=block_size,
                slot_mapping=safe_slots.unsqueeze(0),
            )
            q = (
                q_hbm.squeeze(0)
                .view(tokens, self.num_attention_heads_per_rank, self.head_dim)
                .transpose(0, 1)
            )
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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]
        else:
            # <-- MODEL-SPECIFIC: RoPE is fused into the QKV kernel.
            qkv = NF.qkv_proj(
                hidden=hidden_states.unsqueeze(0),
                qkv_weights=self.qkv_proj_weight,
                bias=None,
                d_head=self.head_dim,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                num_q_heads=self.num_attention_heads_per_rank,
                num_kv_heads=self.num_key_value_heads_per_rank,
            ).squeeze(0)

            q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
            q = q.view(
                tokens, self.num_attention_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            k = k.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            v = v.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)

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


class LlamaMLP(nn.Module):
    """SwiGLU MLP with the intermediate dimension sharded across the TP ranks.

    >>> PARALLELISM: prefill all-gathers from SP and reduce-scatters back;
    decode all-reduces. <<<
    """

    def __init__(self, config: LlamaTextConfig):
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


class LlamaDecoderLayer(nn.Module):
    """Pre-norm Llama layer: RMSNorm, attention, residual, RMSNorm, MLP, residual.

    During prefill the input and the output are in the SP layout
    (``T / TP`` tokens on each rank).
    """

    def __init__(self, config: LlamaTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = LlamaAttention(config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict | None = None,
    ) -> torch.Tensor:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        is_prefill = (
            attn_metadata[layer_name]["max_query_len"]
            > attn_metadata[layer_name]["decode_token_threshold"]
        )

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
