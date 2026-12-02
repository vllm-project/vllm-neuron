# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Apertus BF16 Implementation
===========================

Implementation of Apertus for the Neuron backend.
Dense, GQA, per-head QK-norm, xIELU MLP without a gate projection, Llama3 RoPE.

Supported parallelism: TP, SP (prefill).
Reference model: swiss-ai/Apertus-8B-Instruct-2509 (32Q/8KV GQA, head_dim=128).

Differences from Qwen3:
  - The MLP is down(xielu(up(x))). It has no gate projection.
  - xIELU has four learned scalars in each layer (alpha_p, alpha_n, beta, eps).
  - The layer norms have the names attention_layernorm and feedforward_layernorm.
  - The RMSNorm casts to the input dtype before the weight multiply.
  - RoPE uses Llama3 frequency scaling.

The attention math is the same as Qwen3 (QK-norm before RoPE, no bias, no
sinks, no sliding window). ``ApertusAttention`` is adapted from
``Qwen3Attention`` in ``vllm_neuron/model/qwen3/model.py``. Prefill uses
``NF.qkv_proj``, ``NF.flash_attention`` (or ``NF.segmented_attention`` with
segmented prefill) and ``NF.o_proj``. The TP reduce-scatter after o_proj adds
the partial sums in FP32.

Decode uses ``NF.attention_decode`` without its output projection, then
``o_proj_fp32_out``. That NKI kernel returns the FP32 partial sum of the
rank. The all-reduce stays in FP32, and the decoder layer casts to BF16 after
the residual add.

The MLP uses ``xielu_mlp``. That NKI kernel computes the up projection,
xIELU and the down projection on chip, and it returns an FP32 partial sum.
The TP reduction of the MLP also adds in FP32.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    Apertus-specific. Change when porting.
"""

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
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ApertusConfig
from .o_proj_fp32_out import o_proj_fp32_out
from .xielu_mlp import xielu_mlp

# <-- MODEL-SPECIFIC: Checkpoint names of the xIELU scalars in each layer.
XIELU_SCALAR_NAMES = ("alpha_p", "alpha_n", "beta", "eps")


def validate_tp_size(config: ApertusConfig, world_size: int) -> None:
    """Refuse a tensor-parallel size that the head and weight split cannot use.

    Args:
        config: The model config.
        world_size: The tensor-parallel size.

    Raises:
        ValueError: ``world_size`` does not divide the query heads, the MLP
            columns or the vocabulary, or it is neither a divisor nor a
            multiple of the KV heads.

    Example::

        >>> validate_tp_size(ApertusConfig(), 8)
    """
    kv_heads = config.num_key_value_heads
    checks = (
        ("num_attention_heads", config.num_attention_heads % world_size == 0),
        ("intermediate_size", config.intermediate_size % world_size == 0),
        ("vocab_size", config.vocab_size % world_size == 0),
        (
            "num_key_value_heads",
            kv_heads % world_size == 0 or world_size % kv_heads == 0,
        ),
    )
    for name, ok in checks:
        if not ok:
            raise ValueError(
                f"Apertus on Neuron cannot split {name}={getattr(config, name)} "
                f"over a tensor-parallel size of {world_size}. Use a "
                f"tensor-parallel size that divides the query heads, the MLP "
                f"columns and the vocabulary, and that divides or is a multiple "
                f"of the KV heads."
            )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Apertus casts to the input dtype BEFORE the weight
#     multiply (HF ApertusRMSNorm). Qwen3 multiplies in FP32.
# =============================================================================


class ApertusRMSNorm(nn.Module):
    """RMS Normalization in the HF Apertus operation order."""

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


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: Llama3 scaling (factor 8, low 1, high 4, original 8192),
#     rope_theta = 12_000_000.
# =============================================================================


class ApertusRotaryEmbedding(nn.Module):
    """Rotary position embedding with Llama3 frequency scaling.

    Adapted from ``LlamaRotaryEmbedding`` in ``vllm_neuron/model/llama3/model.py``.
    It reads ``ApertusConfig.rope_parameters``.
    """

    def __init__(self, config: ApertusConfig):
        super().__init__()
        self.rope_parameters = config.rope_parameters
        self.rope_theta = self.rope_parameters["rope_theta"]
        self.head_dim = config.head_dim

        rope_type = self.rope_parameters.get("rope_type")
        if rope_type == "llama3":
            self.scaling_factor = self.rope_parameters.get("factor", 1.0)
            self.low_freq_factor = self.rope_parameters.get("low_freq_factor", 1.0)
            self.high_freq_factor = self.rope_parameters.get("high_freq_factor", 1.0)
            self.orig_max_position = self.rope_parameters.get(
                "original_max_position_embeddings", 8192
            )
        elif rope_type not in (None, "default"):
            raise NotImplementedError(
                f"rope_type {rope_type!r} is not supported. Use 'default' or 'llama3'."
            )

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )
        if self.rope_parameters.get("rope_type") == "llama3":
            inv_freq = self._apply_llama3_scaling(inv_freq)
        return inv_freq

    def _apply_llama3_scaling(self, inv_freq: torch.Tensor) -> torch.Tensor:
        """<-- MODEL-SPECIFIC: Llama3 piecewise frequency scaling."""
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
        """Compute the cos and sin tables of the given positions.

        Returns:
            cos, sin: both of shape [T, head_dim].
        """
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: xIELU activation
# <-- MODEL-SPECIFIC: xIELU (https://arxiv.org/abs/2411.13010) with learned
#     scalars from the checkpoint. The scalars are the same on all TP ranks.
# =============================================================================


class ApertusXIELU(nn.Module):
    """Holder of the xIELU scalars from the checkpoint.

    The checkpoint holds the raw parameters. ``xielu_mlp`` applies the same
    transforms as HF ``XIELUActivation._xielu_python``:
      alpha_p = softplus(alpha_p_raw)
      alpha_n = beta + softplus(alpha_n_raw)
      y = alpha_p * x * x + beta * x                         for x > 0
      y = (expm1(min(x, eps)) - x) * alpha_n + beta * x      for x <= 0

    The scalars are buffers with shape [1]. ``ApertusForCausalLM.load_weights``
    reads them from the checkpoint. The defaults are the HF init values.
    """

    def __init__(
        self,
        dtype: torch.dtype,
        alpha_p_init: float = 0.8,
        alpha_n_init: float = 0.8,
        beta: float = 0.5,
        eps: float = -1e-6,
    ):
        super().__init__()
        alpha_p_raw = torch.log(torch.expm1(torch.tensor(alpha_p_init)))
        alpha_n_raw = torch.log(torch.expm1(torch.tensor(alpha_n_init - beta)))
        self.register_buffer("alpha_p", alpha_p_raw.reshape(1).to(dtype))
        self.register_buffer("alpha_n", alpha_n_raw.reshape(1).to(dtype))
        self.register_buffer("beta", torch.tensor([beta], dtype=dtype))
        self.register_buffer("eps", torch.tensor([eps], dtype=dtype))


# =============================================================================
# Section 3b: FP32 reduction of the TP partial sums
# <-- MODEL-SPECIFIC: Each rank holds a partial sum over its slice of the
#     contraction dimension. The HF BF16 model rounds each output one time. A
#     BF16 reduction rounds the running sum again at each step. Reduce in FP32,
#     then cast to BF16 one time.
# =============================================================================


def all_reduce_fp32(group, tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce ``tensor`` in FP32. Return the result in the dtype of ``tensor``.

    Example::

        >>> # out = all_reduce_fp32(get_tp_group(), partial)
    """
    acc = tensor.float()
    result = group.all_reduce(acc)
    if result is None:
        result = acc
    return result.to(tensor.dtype)


def reduce_scatter_fp32(group, tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """Reduce-scatter ``tensor`` in FP32. Return the result in the dtype of ``tensor``.

    Example::

        >>> # out = reduce_scatter_fp32(get_tp_group(), partial, dim=0)
    """
    return group.reduce_scatter(tensor.float(), dim=dim).to(tensor.dtype)


# =============================================================================
# Section 4: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA, QK-norm before RoPE, no bias, no sinks)
# =============================================================================


class ApertusAttention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    Adapted from ``Qwen3Attention`` in ``vllm_neuron/model/qwen3/model.py``.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather -> QKV -> norm -> RoPE -> attn -> O proj -> reduce-scatter
    - Decode: fused megakernel without its O proj -> FP32 O proj -> all-reduce

    <-- MODEL-SPECIFIC:
    - GQA: 32 Q heads / 8 KV heads (Apertus-8B)
    - Per-head QK-norm (head_dim RMSNorm) applied BEFORE RoPE
    - No attention bias, no sinks, no sliding window
    - The TP reductions add the partial sums in FP32 (Section 3b)
    """

    def __init__(self, config: ApertusConfig, layer_idx: int):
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

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim, not hidden_size).
        # The kernels read the weight and the epsilon of these modules.
        self.q_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: Separate Q, K, V (no bias). HF stores transposed.
        """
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
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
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
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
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

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill attention. Return the BF16 SP shard of the rank.

        The KV write goes through ``paged_slot_indices``, so a padding slot
        (-1) writes to the null block.
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] -> [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update the KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self._write_paged_kv_cache(k, v, slot_mapping, block_size)

        # Step 3: Attention. No sinks, no sliding window. With segmented
        # prefill, attend to the cached context of the earlier steps too.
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

        # Step 4: Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout, added in FP32 <<<
        if self.world_size > 1:
            attn_output = reduce_scatter_fp32(self.tp_group, attn_output, dim=0)

        return attn_output.contiguous()

    def _write_paged_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the new K/V tokens of a prefill step into the paged KV cache.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block, so
        a padding token never overwrites the K/V of a sequence.

        Args:
            k: ``[kv_heads, T, head_dim]`` new keys of this rank.
            v: ``[kv_heads, T, head_dim]`` new values of this rank.
            slot_mapping: ``[T]`` cache slot of each token (-1 for padding).
            block_size: Tokens per cache block.
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices = torch.arange(
            nkh, dtype=torch.long, device=slot_mapping.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))

        self.k_cache.index_put_(index, k_flat)
        self.v_cache.index_put_(index, v_flat)

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused megakernel with TP, FP32 output projection. <<<
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True.
        No sinks, no sliding window.

        The kernel makes the prior mask on chip from ``positions`` and writes
        the new K/V into the paged cache (``update_cache=True``). The model
        passes vLLM's shared 2D block table and slots, and
        ``NF.attention_decode`` builds the per-head mapping of the kernel from
        them. A padding slot (-1) becomes an out-of-range uint32 slot, which
        the kernel skips. The output projection is ``o_proj_fp32_out``.

        Args:
            hidden_states: BF16 ``[B * S_decode, hidden]`` decode input.
            positions: ``[B * S_decode]`` absolute position of each token.
            position_embeddings: ``(cos, sin)``, each ``[B * S_decode, head_dim]``.
            attn_metadata: Per-layer metadata with ``slot_mapping``,
                ``block_size`` and ``block_table_tensor``.

        Returns:
            FP32 ``[B * S_decode, hidden]`` output after the TP reduction.
        """
        assert positions is not None, "Decode needs positions for the kernel mask."

        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )
        assert self.k_cache.dim() == 4 and self.v_cache.dim() == 4, (
            f"Decode needs the 4D paged cache [num_blocks, kv_heads, block_size, "
            f"head_dim]. The cache has {self.k_cache.dim()} dimensions."
        )

        X = hidden_states.to(self.dtype).view(B, S_decode, hidden)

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

        # <-- MODEL-SPECIFIC: the kernel makes the prior mask (iota < pos_id)
        # on chip, in the same tile order as the cache read.
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # >>> PARALLELISM: vLLM's shared KV mapping as is. Pass the bound 4D
        # cache itself, because the kernel writes the new K/V into it. <<<
        active_blocks_table = block_table.to(torch.int32)
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        # <-- MODEL-SPECIFIC: W_out=None. The kernel returns the attention
        # output [B, q_heads, d_head, S_decode] in BF16. o_proj_fp32_out
        # projects it below and keeps FP32.
        attn_out = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(self.head_dim, 1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(self.head_dim, 1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=None,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # <-- MODEL-SPECIFIC: FP32 partial sum of this rank (Section 3b).
        output = o_proj_fp32_out(attn_out, self.o_proj_weight)

        # >>> PARALLELISM: TP all-reduce in FP32. Do not cast to BF16 here. <<<
        if self.world_size > 1:
            output = all_reduce_fp32(self.tp_group, output)

        return output


# =============================================================================
# Section 5: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (up -> xIELU -> down, no gate, no bias)
# =============================================================================


class ApertusMLP(nn.Module):
    """Dense MLP without a gate projection, with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - up_proj: hidden -> intermediate/TP for each rank
    - down_proj: intermediate/TP -> hidden for each rank
    - Prefill: all-gather -> compute -> reduce-scatter (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC: down(xielu(up(x))). xIELU is elementwise, so it is
    correct on an intermediate shard.
    """

    def __init__(self, config: ApertusConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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
        self.act_fn = ApertusXIELU(config.torch_dtype)

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: up -> xIELU -> down in one NKI kernel. The kernel
        # returns the FP32 partial sum of this rank, so the TP reduction below
        # stays in FP32. Cast to BF16 one time at the end. See Section 3b.
        dtype = self.up_proj_weight.dtype
        output = xielu_mlp(
            hidden_states.to(dtype),
            self.up_proj_weight,
            self.down_proj_weight,
            self.act_fn.alpha_p,
            self.act_fn.alpha_n,
            self.act_fn.beta,
            self.act_fn.eps,
        )

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = all_reduce_fp32(self.tp_group, output)

        return output.to(dtype)


# =============================================================================
# Section 6: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm with attention_layernorm / feedforward_layernorm
# =============================================================================


class ApertusDecoderLayer(nn.Module):
    """Single Apertus transformer decoder layer.

    Architecture: hidden -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual
    """

    def __init__(self, config: ApertusConfig, layer_idx: int):
        super().__init__()
        self.attention_layernorm = ApertusRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.feedforward_layernorm = ApertusRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = ApertusAttention(config, layer_idx=layer_idx)
        self.mlp = ApertusMLP(config)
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
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.attention_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # Decode attention returns FP32 (see ApertusAttention). Add the residual,
        # then cast to the model dtype one time. Prefill attention returns BF16,
        # so the cast has no effect there.
        hidden_states = (residual + hidden_states).to(residual.dtype)

        residual = hidden_states
        hidden_states = self.feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 7: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (layer stack, norm)
# =============================================================================


class ApertusModel(nn.Module):
    """Apertus transformer backbone.

    >>> PARALLELISM: SP during prefill - embed -> chunk -> layers -> all-gather. <<<
    """

    def __init__(self, config: ApertusConfig):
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

        # <-- MODEL-SPECIFIC: 32 decoder layers for Apertus-8B
        self.layers = nn.ModuleList(
            [
                ApertusDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = ApertusRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = ApertusRotaryEmbedding(config)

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
# Section 8: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


def get_apertus_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
    """Return the map from model parameter names to Apertus checkpoint keys.

    The xIELU scalars are buffers. ``load_xielu_scalars`` loads them, so they
    are not in this map.

    Example::

        >>> m = get_apertus_weight_mappings(1)
        >>> m["model.layers.0.mlp.up_proj_weight"]
        'model.layers.0.mlp.up_proj.weight'
    """
    mappings: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "model.norm.weight": "model.norm.weight",
    }
    for layer_id in range(num_layers):
        prefix = f"model.layers.{layer_id}"

        # <-- MODEL-SPECIFIC: Separate Q, K, V -> fused QKV
        mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
        ]
        mappings[f"{prefix}.self_attn.o_proj_weight"] = (
            f"{prefix}.self_attn.o_proj.weight"
        )
        mappings[f"{prefix}.self_attn.q_norm.weight"] = (
            f"{prefix}.self_attn.q_norm.weight"
        )
        mappings[f"{prefix}.self_attn.k_norm.weight"] = (
            f"{prefix}.self_attn.k_norm.weight"
        )

        # <-- MODEL-SPECIFIC: Apertus layer norm names
        mappings[f"{prefix}.attention_layernorm.weight"] = (
            f"{prefix}.attention_layernorm.weight"
        )
        mappings[f"{prefix}.feedforward_layernorm.weight"] = (
            f"{prefix}.feedforward_layernorm.weight"
        )

        # <-- MODEL-SPECIFIC: MLP without a gate projection
        mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
        mappings[f"{prefix}.mlp.down_proj_weight"] = f"{prefix}.mlp.down_proj.weight"
    return mappings


def load_xielu_scalars(
    checkpoint: SafetensorsCheckpoint,
    layer_ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
    module_prefix: str = "model.layers.{layer_id}.mlp.act_fn",
    checkpoint_prefix: str = "model.layers.{layer_id}.mlp.act_fn",
) -> dict[str, torch.Tensor]:
    """Read the xIELU scalars of the given layers from the checkpoint.

    The sharded loader reads parameters only, and some scalars have rank 0.
    This function reads each full tensor and gives it the shape [1].

    Example::

        >>> sd = load_xielu_scalars(ckpt, [0], "cpu", torch.bfloat16)  # doctest: +SKIP
        >>> sd["model.layers.0.mlp.act_fn.beta"].shape  # doctest: +SKIP
        torch.Size([1])
    """
    checkpoint._ensure_indexed()
    state_dict: dict[str, torch.Tensor] = {}
    for layer_id in layer_ids:
        src = checkpoint_prefix.format(layer_id=layer_id)
        dst = module_prefix.format(layer_id=layer_id)
        for name in XIELU_SCALAR_NAMES:
            key = f"{src}.{name}"
            if key not in checkpoint._tensor_name_to_file:
                raise KeyError(
                    f"Checkpoint key {key} is missing. Use an Apertus checkpoint "
                    f"that has the xIELU parameters."
                )
            handle = checkpoint._open_safetensor_files[
                checkpoint._tensor_name_to_file[key]
            ]
            tensor = handle.get_tensor(key).reshape(1).to(dtype=dtype, device=device)
            state_dict[f"{dst}.{name}"] = tensor
    return state_dict


class ApertusForCausalLM(nn.Module):
    """Apertus model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: ApertusConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size)

        self.model = ApertusModel(config)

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
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Apertus on Neuron does not accept prompt embeddings "
                "(inputs_embeds). Send token IDs."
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
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # -- No on-device sampling: return logits directly --------------------
        if self.on_device_sampling_config is None:
            return logits

        # -- On-device sampling -----------------------------------------------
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

        # -- Speculative decoding: rejection sampling -------------------------
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = ApertusConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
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
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the Apertus HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        <-- MODEL-SPECIFIC: Apertus HF key -> model parameter mappings, and the
        xIELU scalar buffers.
        """
        num_layers = len(self.model.layers)
        mappings = get_apertus_weight_mappings(num_layers)

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        rank_sharded.update(
            load_xielu_scalars(
                checkpoint, list(range(num_layers)), device, target_dtype
            )
        )

        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load only the small tensors. The CPU compile step uses this path.

        The xIELU scalars are small, so this path loads them. A trace then
        never sees the init values.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        scalars = load_xielu_scalars(
            checkpoint,
            list(range(len(self.model.layers))),
            device,
            self.config.torch_dtype,
        )
        self.load_state_dict(scalars, strict=False, assign=True)
