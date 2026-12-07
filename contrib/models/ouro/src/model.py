# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Ouro BF16 Implementation
========================

Implementation of Ouro (a looped "universal transformer") for the Neuron
backend. It follows the structure of the Qwen3 dense model in
``vllm_neuron/model/qwen3``. Dense, MHA, SiLU, standard RoPE, no QK-norm.

Supported parallelism: TP, SP.
Reference model: ByteDance/Ouro-1.4B (24 layers, 16 Q / 16 KV heads, head_dim=128).

Differences from Qwen3:
  - The model runs the 24-layer stack ``total_ut_steps`` (4) times. The final
    RMSNorm runs after each step, and its output is the input of the next step.
  - Each step writes its own KV cache. The KV cache of step ``ut`` and layer
    ``i`` has the name ``layers.{ut * num_hidden_layers + i}.self_attn``.
  - Each decoder layer has a sandwich norm: an RMSNorm before and after the
    attention, and an RMSNorm before and after the MLP.
  - An early-exit gate (a linear layer with one output) gives an exit
    probability for each step. The model selects the hidden state of the
    first step where the cumulative probability reaches the threshold.
  - The RMSNorm casts the normalized value to the input dtype before the
    multiplication by the weight.
  - The residual stream is FP32. HF keeps it in BF16. The stack has 96
    layers, so the BF16 rounding of each residual add accumulates. The FP32
    stream decreases this error. Each kernel input and output stays in BF16,
    and the step outputs round to BF16 before the early-exit selection.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code that other dense models share.
  # <-- MODEL-SPECIFIC: ...    Ouro-specific code.
"""

import logging

import torch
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
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import OuroConfig

logger = logging.getLogger(__name__)


def kv_layer_name(ut_step: int, layer_idx: int, num_layers: int) -> str:
    """Return the KV cache name of one (step, layer) pair.

    Each recurrent step has its own KV cache, so the model declares
    ``total_ut_steps * num_hidden_layers`` attention layers to the framework.
    The name order matches the HF cache index ``ut_step * num_layers + layer_idx``.

    Example:
        >>> kv_layer_name(1, 2, 24)
        'layers.26.self_attn'
    """
    return f"layers.{ut_step * num_layers + layer_idx}.self_attn"


def decode_k_new_to_4d(
    K_new: torch.Tensor, batch_size: int, num_kv_heads: int, seq_len: int
) -> torch.Tensor:
    """Return the decode ``K_new`` in the 4D layout of ``scatter_new_kv``.

    ``NF.attention_decode`` with ``update_cache=False`` returns ``K_new`` as
    ``[d_head, B * kv_heads, S]``. The NKI kernel and the torch fallback both
    flatten the batch axis first. ``scatter_new_kv`` needs
    ``[d_head, B, kv_heads, S]``. A 4D input is returned unchanged.

    Example:
        >>> import torch
        >>> decode_k_new_to_4d(torch.zeros(128, 4, 1), 2, 2, 1).shape
        torch.Size([128, 2, 2, 1])
    """
    if K_new.dim() == 4:
        return K_new
    return K_new.reshape(K_new.shape[0], batch_size, num_kv_heads, seq_len)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Ouro casts to the input dtype BEFORE the weight multiply.
# =============================================================================


class OuroRMSNorm(nn.Module):
    """RMS normalization with the Ouro operation order.

    HF ``OuroRMSNorm`` computes ``weight * normalized.to(input_dtype)``. Qwen3
    computes ``(weight * normalized).to(input_dtype)``. In BF16 the two orders
    give different rounding, so keep the Ouro order.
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

    def forward_fp32(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize ``hidden_states`` and return the result in FP32.

        This path does not round the normalized value to the input dtype.
        The model uses it for each norm whose output goes into the FP32
        residual stream, or into a cast to the kernel dtype.

        Example:
            >>> import torch
            >>> norm = OuroRMSNorm(4, 1e-6, torch.bfloat16)
            >>> norm.forward_fp32(torch.ones(2, 4, dtype=torch.bfloat16)).dtype
            torch.float32
        """
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight.to(torch.float32) * hidden_states


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: standard RoPE (rotate_half), rope_theta = 1_000_000.
# =============================================================================


class OuroRotaryEmbedding(nn.Module):
    """Standard RoPE for Ouro (no rope scaling)."""

    def __init__(self, config: OuroConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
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
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (one KV cache per recurrent step, no bias, no QK-norm)
# =============================================================================


class OuroKVCacheSlot(nn.Module):
    """Hold the KV cache of one recurrent step of one attention layer.

    The runner binds the caches through ``bind_kv_cache``. The forward adapter
    finds each module that has ``k_cache`` and ``v_cache`` and orders the KV
    writes first in the graph, so each step keeps its cache in its own slot.
    """

    def __init__(self):
        super().__init__()
        self.k_cache = None
        self.v_cache = None


class OuroAttention(nn.Module):
    """Multi-head attention with TP head sharding and one KV cache per step.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - Prefill: all-gather -> QKV + RoPE -> attention -> O proj -> reduce-scatter
    - Decode: fused attention_decode kernel -> all-reduce

    <-- MODEL-SPECIFIC:
    - MHA: 16 Q heads / 16 KV heads. At TP8 each rank has 2 Q and 2 KV heads.
    - No attention bias, no sinks, no sliding window, no QK-norm.
    - The same weights serve every recurrent step. Each step has its own cache.
    """

    def __init__(self, config: OuroConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_layers = config.num_hidden_layers
        self.num_ut_steps = config.total_ut_steps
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
        if self.num_attention_heads % self.world_size != 0 or (
            self.num_key_value_heads % self.world_size != 0
            and self.world_size % self.num_key_value_heads != 0
        ):
            raise ValueError(
                f"The TP degree ({self.world_size}) does not divide the "
                f"{self.num_attention_heads} attention heads and the "
                f"{self.num_key_value_heads} KV heads. Use a TP degree that "
                "divides the number of attention heads."
            )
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

        # <-- MODEL-SPECIFIC: one KV cache slot for each recurrent step.
        self.kv_slots = nn.ModuleList(
            [OuroKVCacheSlot() for _ in range(self.num_ut_steps)]
        )
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def kv_layer_name(self, ut_step: int) -> str:
        """Return the KV cache name of this layer at ``ut_step``."""
        return kv_layer_name(ut_step, self.layer_idx, self.num_layers)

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

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None,
        ut_step: int,
        is_prefill: bool,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        slot = self.kv_slots[ut_step]
        layer_metadata = attn_metadata[self.kv_layer_name(ut_step)]

        if not is_prefill:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                layer_metadata,
                slot.k_cache,
                slot.v_cache,
            )

        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states,
            position_embeddings,
            layer_metadata,
            slot.k_cache,
            slot.v_cache,
        )

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layer_metadata: dict,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Step 1: Fused QKV projection + RoPE (no QK-norm)
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),  # [1, T, Dh]
            sin_cache=sin.unsqueeze(0),  # [1, T, Dh]
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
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

        # Step 2: Write the KV cache of this step
        slot_mapping = layer_metadata["slot_mapping"]
        block_size = layer_metadata["block_size"]
        block_table = layer_metadata["block_table_tensor"]
        cached_seq_len = layer_metadata.get("cached_seq_len")
        kv_segment_size = layer_metadata.get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, k_cache.shape[0]
        )

        # FP8 KV cache quantize-on-write. Only kv_cache_dtype=fp8 uses it.
        if k_cache.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(v_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(v_cache.dtype)

        nkh = self.num_key_value_heads_per_rank
        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)

        k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Step 3: Attention — causal, no sinks, no sliding window
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=k_cache,
                v_cache=v_cache,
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

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layer_metadata: dict,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused attention_decode kernel with TP. <<<

        The kernel computes QKV, RoPE, attention and the O projection. It also
        returns the new K and V of the active tokens. This function writes
        those K/V values to the step cache. It does not compute K/V again.
        """
        slot_mapping = layer_metadata["slot_mapping"]
        block_size = layer_metadata["block_size"]
        max_blocks_per_seq = layer_metadata["max_blocks_per_seq"]
        block_table = layer_metadata["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size "
            f"({B}). Use a decode batch with the same token count per sequence."
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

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

        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B * S_decode).to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(v_cache),
        )

        # nkh == 1 (TP >= num_kv_heads): the kernel takes a 3D
        # [num_blocks, block_len, d_head] cache. nkh > 1 (TP8 for Ouro-1.4B)
        # keeps the 4D cache with the shared 2D block table.
        if nkh == 1:
            kernel_k_cache = k_cache.squeeze(1) if k_cache.dim() == 4 else k_cache
            kernel_v_cache = v_cache.squeeze(1) if v_cache.dim() == 4 else v_cache
        else:
            kernel_k_cache = k_cache
            kernel_v_cache = v_cache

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
            K_cache=kernel_k_cache,
            V_cache=kernel_v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # Write the kernel K_new / V_new to the step cache. Do not compute
        # K/V again.
        if nkh > 1:
            K_new = decode_k_new_to_4d(K_new, B, nkh, S_decode)
            scatter_new_kv(
                k_cache,
                v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            self._write_single_head_kv(
                k_cache, v_cache, K_new, V_new, slot_mapping, block_size, B, S_decode
            )

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output

    def _write_single_head_kv(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        K_new: torch.Tensor,
        V_new: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
        B: int,
        S_decode: int,
    ) -> None:
        """Write the kernel K/V to a cache with one KV head on each rank.

        This path applies when TP >= num_key_value_heads. It uses the same
        layout conversion as the Qwen3 one-head decode path.
        """
        nkh = 1
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, k_cache.shape[0]
        )
        num_tokens = slot_mapping.shape[0]
        k_new_flat = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(-1, self.head_dim)
        )
        v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
        head_indices = torch.zeros(num_tokens, dtype=torch.long, device=k_cache.device)
        k_cache.index_put_(
            (block_indices, head_indices, position_indices),
            k_new_flat.to(k_cache.dtype),
        )
        v_cache.index_put_(
            (block_indices, head_indices, position_indices),
            v_new_flat.to(v_cache.dtype),
        )


# =============================================================================
# Section 4: Dense MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (SiLU gate/up/down, no bias)
# =============================================================================


class OuroMLP(nn.Module):
    """Dense SiLU-gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather -> compute -> reduce-scatter (SP)
    - Decode: compute -> all-reduce
    """

    def __init__(self, config: OuroConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"The TP degree ({self.world_size}) does not divide the MLP "
                f"intermediate size ({config.intermediate_size})."
            )
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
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
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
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
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: sandwich norm (4 RMSNorms per layer)
# =============================================================================


class OuroDecoderLayer(nn.Module):
    """Single Ouro decoder layer.

    Architecture:
        h = h + norm_2(attn(norm(h)))
        h = h + post_norm_2(mlp(post_norm(h)))

    The residual ``h`` is FP32. The attention and the MLP get their input in
    the model dtype and return their output in the model dtype.
    """

    def __init__(self, config: OuroConfig, layer_idx: int):
        super().__init__()
        eps = config.rms_norm_eps
        dtype = config.torch_dtype
        self.input_layernorm = OuroRMSNorm(config.hidden_size, eps, dtype)
        self.input_layernorm_2 = OuroRMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = OuroRMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm_2 = OuroRMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = OuroAttention(config, layer_idx=layer_idx)
        self.mlp = OuroMLP(config)
        self.layer_idx = layer_idx
        self.compute_dtype = dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        ut_step: int,
        is_prefill: bool,
    ) -> torch.Tensor:
        # <-- MODEL-SPECIFIC: FP32 residual stream, model-dtype kernel inputs.
        residual = hidden_states
        hidden_states = self.input_layernorm.forward_fp32(hidden_states)
        hidden_states = self.self_attn(
            hidden_states.to(self.compute_dtype),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            ut_step=ut_step,
            is_prefill=is_prefill,
        )
        hidden_states = self.input_layernorm_2.forward_fp32(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm.forward_fp32(hidden_states)
        hidden_states = self.mlp(
            hidden_states.to(self.compute_dtype), is_prefill=is_prefill
        )
        hidden_states = self.post_attention_layernorm_2.forward_fp32(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Early exit
# <-- MODEL-SPECIFIC: per-token exit-step selection
# =============================================================================


def select_exit_hidden_states(
    step_hidden_states: list[torch.Tensor],
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    threshold: float | None,
    exit_step: int | None = None,
) -> torch.Tensor:
    """Select the hidden state of the exit step for each token.

    This function follows the inference path of HF ``OuroForCausalLM``:
    ``lambda_t = sigmoid(gate(h_t))``, ``p_t = lambda_t * prod(1 - lambda_s)``
    for ``s < t``, and the last step takes the remaining probability. The exit
    step of a token is the first step where ``cumsum(p) >= threshold``. If no
    step reaches the threshold, the token uses the last step.

    HF computes these values in the model dtype. With the default threshold
    of 1.0, the dtype rounding controls the exit step. For example, a BF16
    cumulative value of 0.999 rounds to 1.0, so the token exits early. Thus
    this function computes each operation in FP32 and then rounds the result
    to the dtype of the hidden states, in the same operation order as HF. The
    cumulative sum uses the accumulator type of the PyTorch CPU ``cumsum`` and
    rounds each output. That type is FP32 for a BF16 or FP16 input and FP64
    for an FP32 input. An FP32 accumulator for an FP32 input can stay below
    1.0 where HF reaches 1.0, so the token exits at a later step. The explicit
    casts keep this rounding when the compiler fuses the operations. The
    function is row-wise, so a caller can run it on a sequence-parallel shard.

    Args:
        step_hidden_states: One ``[T, H]`` tensor for each step, after the
            final norm.
        gate_weight: ``[1, H]`` early-exit gate weight.
        gate_bias: ``[1]`` early-exit gate bias.
        threshold: Cumulative probability threshold. ``None`` selects the last step.
        exit_step: Fixed exit step. When set, it overrides ``threshold``.

    Returns:
        ``[T, H]`` hidden states of the selected steps.

    Example:
        >>> import torch
        >>> h = [torch.full((2, 4), float(i)) for i in range(4)]
        >>> w = torch.zeros(1, 4)
        >>> b = torch.full((1,), 20.0)  # sigmoid = 1.0 in FP32: exit at step 0
        >>> select_exit_hidden_states(h, w, b, 1.0)[:, 0]
        tensor([0., 0.])
    """
    num_steps = len(step_hidden_states)
    last_step = num_steps - 1
    if exit_step is not None and 0 <= exit_step < num_steps:
        return step_hidden_states[exit_step]
    if threshold is None or num_steps == 1:
        return step_hidden_states[last_step]

    round_dtype = step_hidden_states[0].dtype
    # The accumulator type of the PyTorch CPU cumsum. The BF16 serving path
    # uses FP32.
    acc_dtype = torch.float64 if round_dtype == torch.float32 else torch.float32

    def _round(t: torch.Tensor) -> torch.Tensor:
        # Round to the model dtype, then continue in FP32.
        return t.to(round_dtype).to(torch.float32)

    weight = gate_weight.to(torch.float32)
    bias = gate_bias.to(torch.float32)

    remaining = None
    accumulator = None
    hits = []
    for idx, hidden in enumerate(step_hidden_states):
        gate = _round((hidden.to(torch.float32) @ weight.t()).squeeze(-1) + bias)  # [T]
        lam = _round(torch.sigmoid(gate))
        if remaining is None:
            remaining = torch.ones_like(lam)
        if idx < last_step:
            p = _round(lam * remaining)
            remaining = _round(remaining * _round(1.0 - lam))
        else:
            p = remaining
        p_acc = p.to(acc_dtype)
        accumulator = p_acc if accumulator is None else accumulator + p_acc
        hits.append(_round(accumulator) >= threshold)

    # Take the first step that reaches the threshold. Walk from the last step
    # to the first step, so an earlier hit replaces a later one.
    selected = step_hidden_states[last_step]
    for idx in range(last_step - 1, -1, -1):
        selected = torch.where(
            hits[idx].unsqueeze(-1), step_hidden_states[idx], selected
        )
    return selected


# =============================================================================
# Section 7: Model Backbone
# Mixed: PARALLELISM (SP embedding/chunking) + MODEL-SPECIFIC (looped stack)
# =============================================================================


class OuroModel(nn.Module):
    """Ouro looped transformer backbone.

    >>> PARALLELISM: SP during prefill — embed -> shard -> layers -> all-gather. <<<
    <-- MODEL-SPECIFIC: ``total_ut_steps`` passes over the layer stack, a final
    norm after each pass, and early-exit selection on the step outputs.
    """

    def __init__(self, config: OuroConfig):
        super().__init__()
        self.config = config
        self.num_ut_steps = config.total_ut_steps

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

        self.layers = nn.ModuleList(
            [
                OuroDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = OuroRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        # <-- MODEL-SPECIFIC: replicated early-exit gate (hidden -> 1)
        self.early_exit_gate = nn.Linear(
            config.hidden_size, 1, bias=True, dtype=config.torch_dtype
        )
        self.rotary_emb = OuroRotaryEmbedding(config)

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
        first_layer_name = kv_layer_name(0, 0, self.config.num_hidden_layers)
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold
        # Prefill works on a token shard. Decode keeps the full batch.
        sp = is_prefill

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)

        # merge_prompt_embeds has no shape check: an unsharded operand would broadcast.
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

        # <-- MODEL-SPECIFIC: looped layer stack. The normalized output of a
        # step is the input of the next step. The residual stream is FP32.
        # Each step output rounds to the model dtype for the early-exit
        # selection and the LM head, as in HF.
        hidden_states = hidden_states.to(torch.float32)
        step_hidden_states = []
        for ut_step in range(self.num_ut_steps):
            for decoder_layer in self.layers:
                hidden_states = decoder_layer(
                    hidden_states,
                    positions=positions,
                    position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata,
                    ut_step=ut_step,
                    is_prefill=is_prefill,
                )
            hidden_states = self.norm.forward_fp32(hidden_states)
            step_hidden_states.append(hidden_states.to(self.config.torch_dtype))

        hidden_states = select_exit_hidden_states(
            step_hidden_states,
            self.early_exit_gate.weight,
            self.early_exit_gate.bias,
            self.config.early_exit_threshold,
            self.config.early_exit_step,
        )

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 8: LM Head + Weight Loading
# Mixed: PARALLELISM (column-parallel LM head) + MODEL-SPECIFIC (weight mappings)
# =============================================================================


class OuroForCausalLM(nn.Module):
    """Ouro model with LM head.

    >>> PARALLELISM: Column-parallel LM head. <<<
    <-- MODEL-SPECIFIC: No tied embeddings (tie_word_embeddings=False).
    """

    def __init__(self, config: OuroConfig):
        super().__init__()
        self.config = config
        self.model = OuroModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        )

        # >>> PARALLELISM: Column-parallel LM head <<<
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The TP degree ({self.world_size}) does not divide the "
                f"vocabulary size ({config.vocab_size})."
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
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise ValueError(
                "Ouro does not support speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)

        first_layer_name = kv_layer_name(0, 0, self.config.num_hidden_layers)
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill token count ({T}) is not a multiple of world_size "
                f"({self.world_size}) larger than world_size. Use a prefill "
                "bucket that divides by the tensor-parallel size."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned by construction, so skip the gather.
        if (
            not is_prefill
            and max_query_len == 1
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

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig
    ) -> "OuroForCausalLM":
        config = OuroConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

    def kv_layer_names(self) -> list[str]:
        """Return the KV cache names in HF cache-index order."""
        num_layers = len(self.model.layers)
        return [
            kv_layer_name(ut_step, layer_idx, num_layers)
            for ut_step in range(self.config.total_ut_steps)
            for layer_idx in range(num_layers)
        ]

    def get_kv_spec(self) -> KVSpec:
        """Declare one KV cache for each (step, layer) pair."""
        layers = []
        for ut_step in range(self.config.total_ut_steps):
            for layer in self.model.layers:
                attn = layer.self_attn
                layers.append(
                    LayerSpec(
                        name=attn.kv_layer_name(ut_step),
                        num_kv_heads=attn.num_key_value_heads_per_rank,
                        head_size=attn.head_dim,
                        dtype=attn.dtype,
                        sliding_window_size=None,
                        chunk_size=None,
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(
        self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]
    ) -> None:
        """Bind the runner KV caches to the step slots of each attention layer."""
        for layer in self.model.layers:
            attn = layer.self_attn
            for ut_step, slot in enumerate(attn.kv_slots):
                layer_name = attn.kv_layer_name(ut_step)
                if layer_name not in kv_caches:
                    raise KeyError(
                        f"KV cache for layer {layer_name} is not initialized. "
                        "Make sure that the runner uses the names from get_kv_spec."
                    )
                slot.k_cache = kv_caches[layer_name][0]
                slot.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the model parameter name to HF checkpoint key mappings."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "lm_head.weight": "lm_head.weight",
            "model.norm.weight": "model.norm.weight",
            # <-- MODEL-SPECIFIC: early-exit gate (replicated)
            "model.early_exit_gate.weight": "model.early_exit_gate.weight",
            "model.early_exit_gate.bias": "model.early_exit_gate.bias",
        }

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

            # <-- MODEL-SPECIFIC: sandwich norm weights
            for norm_name in (
                "input_layernorm",
                "input_layernorm_2",
                "post_attention_layernorm",
                "post_attention_layernorm_2",
            ):
                mappings[f"{prefix}.{norm_name}.weight"] = (
                    f"{prefix}.{norm_name}.weight"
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
        """Load weights from the Ouro HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self._load_kv_cache_scales(checkpoint, device)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load only the KV cache scales. The CPU compile uses this path.

        The scales set the compile-time constant ``softmax_scale``. Full
        weights are not necessary for tracing.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # load_weights() indexes through load_sharded_pipelined. This path
        # skips it, so index here. Otherwise the scale lookups miss.
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ) -> None:
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import (
            QUANTIZED_KV_CACHE_DTYPES,
            warn_missing_kv_cache_scales,
        )

        vllm_config = get_current_vllm_config()
        if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
            return

        missing_scale_keys = []
        for layer_id, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            for scale_name in ("k_scale", "v_scale"):
                key = f"model.layers.{layer_id}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    missing_scale_keys.append(key)
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()

        warn_missing_kv_cache_scales(
            missing_scale_keys,
            len(self.model.layers),
            set(checkpoint._tensor_name_to_file),
        )
