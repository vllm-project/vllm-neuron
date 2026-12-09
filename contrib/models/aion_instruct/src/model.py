# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Aion Instruct (BF16)
====================

The Neuron implementation of ``AionInstructForCausalLM``, the HuggingFace
decoder of ``microsoft/Aion-1.0-Instruct-2.3B``:

- Pre-norm decoder layers: ``h = h + attn(norm(h))``, then
  ``h = h + mlp(norm(h))``.
- GQA attention with a per-head RMSNorm on Q and K before RoPE, no bias.
- Hybrid attention by ``layer_types``: a ``sliding_attention`` layer attends to
  the last ``sliding_window`` keys, a ``full_attention`` layer to every earlier
  key.
- One RoPE for each layer type: YaRN on the full-attention layers, the default
  RoPE on the sliding-window layers.
- SwiGLU MLP without bias.
- An LM head tied to the input embedding.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code: TP sharding and collectives.
  # <-- MODEL-SPECIFIC: ...    Aion Instruct specific code.

PARALLELISM SHARDING:
  TP: Q/K/V heads, the O-proj input and the MLP intermediate dimension are
      sharded. The embedding and the LM head are sharded on the vocabulary,
      which is padded to a multiple of the TP degree.
  SP: Prefill keeps the hidden states sharded on the sequence between layers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from nkilib.core.utils.common_types import NormType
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
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import AionInstructConfig
from .hf_config import FULL_ATTENTION, SLIDING_ATTENTION


# ---------------------------------------------------------------------------
# Section 1: RMSNorm
# ---------------------------------------------------------------------------


class AionInstructRMSNorm(nn.Module):
    """RMSNorm with the HF cast order.

    <-- MODEL-SPECIFIC: HF computes the statistics in fp32, casts the
    normalized value to the input dtype, then multiplies by the weight.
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


# ---------------------------------------------------------------------------
# Section 2: RoPE (one table for each layer type)
# ---------------------------------------------------------------------------


def yarn_parameters(
    rope_parameters: dict, head_dim: int, max_position_embeddings: int
) -> tuple[float, float, float, float]:
    """Return the YaRN factor, the ramp limits (low, high) and the attention factor.

    This follows ``_compute_yarn_parameters`` of transformers 5.17. The
    function returns Python floats, so no tensor goes into the graph as a
    constant.

    Example:
        >>> yarn_parameters({"rope_theta": 32000.0, "factor": 16.0,
        ...     "original_max_position_embeddings": 2048}, 128, 32768)[3]
        1.2772588722239782
    """
    base = float(rope_parameters["rope_theta"])
    factor = rope_parameters.get("factor")
    original_max = rope_parameters.get(
        "original_max_position_embeddings", max_position_embeddings
    )
    if factor is None:
        factor = max_position_embeddings / original_max

    def get_mscale(scale: float, mscale: float = 1.0) -> float:
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = rope_parameters.get("attention_factor")
    mscale = rope_parameters.get("mscale")
    mscale_all_dim = rope_parameters.get("mscale_all_dim")
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = get_mscale(factor, mscale) / get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_factor = get_mscale(factor)

    beta_fast = rope_parameters.get("beta_fast") or 32
    beta_slow = rope_parameters.get("beta_slow") or 1
    # transformers reads ``truncate`` from the top level of a per-layer-type
    # ``rope_parameters`` dict, where it is never set, so it is always True
    # for this config layout.
    truncate = True

    def find_correction_dim(num_rotations: float) -> float:
        return (head_dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low = find_correction_dim(beta_fast)
    high = find_correction_dim(beta_slow)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    if low == high:
        high += 0.001
    return float(factor), float(low), float(high), float(attention_factor)


class AionInstructRotaryEmbedding(nn.Module):
    """RoPE of one layer type, as cos and sin tables.

    <-- MODEL-SPECIFIC: the full-attention layers use YaRN (when the config
    says so), and the sliding-window layers use the default RoPE. The
    attention factor of YaRN multiplies cos and sin, as in HF.

    The module computes the tables one time on the CPU in fp32, with the HF
    math, for every position up to ``max_position_embeddings``. The forward
    pass gathers the rows of the positions and casts them to the model dtype,
    as HF casts cos and sin to the dtype of the hidden states. The device runs
    no ``pow``, ``cos`` or ``sin``. The tables are non-persistent buffers on
    the CPU, so the meta default device of the model runner does not touch
    them; the runner moves them to the device with the model.
    """

    def __init__(self, config: AionInstructConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.head_dim = config.head_dim
        self.max_positions = int(config.max_position_embeddings)
        params = config.rope_parameters[layer_type]
        self.rope_theta = float(params["rope_theta"])
        self.rope_type = params.get("rope_type", "default")
        self.yarn = None
        self.attention_scaling = 1.0
        if self.rope_type == "yarn":
            factor, low, high, self.attention_scaling = yarn_parameters(
                params, self.head_dim, self.max_positions
            )
            self.yarn = (factor, low, high)
        elif self.rope_type != "default":
            raise ValueError(
                f"rope_type {self.rope_type!r} is not supported. Use 'default' "
                "or 'yarn'."
            )
        cos, sin = self._build_tables(torch.device("cpu"))
        self.register_buffer("cos_half", cos, persistent=False)
        self.register_buffer("sin_half", sin, persistent=False)

    def compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        """Return the ``head_dim // 2`` inverse frequencies, fp32."""
        dim = self.head_dim
        exponents = torch.arange(0, dim, 2, dtype=torch.int64, device=device).to(
            torch.float32
        )
        pos_freqs = self.rope_theta ** (exponents / dim)
        inv_freq = 1.0 / pos_freqs
        if self.yarn is None:
            return inv_freq
        factor, low, high = self.yarn
        ramp = torch.clamp(
            (torch.arange(dim // 2, dtype=torch.float32, device=device) - low)
            / (high - low),
            0,
            1,
        )
        extrapolation_factor = 1 - ramp
        inv_freq_interpolation = 1.0 / (factor * pos_freqs)
        return (
            inv_freq_interpolation * (1 - extrapolation_factor)
            + inv_freq * extrapolation_factor
        )

    def _build_tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the cos and sin tables, ``[max_positions, head_dim // 2]``, fp32."""
        inv_freq = self.compute_inv_freq(device)[:, None]  # [Hd/2, 1]
        positions = torch.arange(
            self.max_positions, dtype=torch.float32, device=device
        )[None, :]  # [1, P]
        freqs = (inv_freq @ positions).transpose(0, 1)  # [P, Hd/2]
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling
        return cos.contiguous(), sin.contiguous()

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, ``[T, head_dim // 2]``, for the flat positions."""
        index = position_ids.reshape(-1).to(torch.int32)
        index = torch.clamp(index, 0, self.max_positions - 1)
        cos = torch.index_select(self.cos_half, 0, index)
        sin = torch.index_select(self.sin_half, 0, index)
        return cos.to(dtype), sin.to(dtype)


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------


class AionInstructAttention(nn.Module):
    """GQA attention with per-head QK RMSNorm and hybrid sliding/full layers.

    The decoder layer gives the normalized hidden states (the input norm runs
    in the decoder layer, in the HF cast order).

    Parallelism:
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size
    - Prefill: SP all-gather, compute, fp32 reduce-scatter
    - Decode: fused attention kernel, fp32 TP all-reduce
    """

    def __init__(self, config: AionInstructConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # <-- MODEL-SPECIFIC: None on a full-attention layer.
        self.sliding_window = (
            config.sliding_window if config.is_sliding_layer(layer_idx) else None
        )

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding calculation <<<
        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            if self.world_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"The TP size ({self.world_size}) is not a multiple of "
                    f"num_key_value_heads ({self.num_key_value_heads}). Use a TP "
                    "size that divides the KV heads or is a multiple of them."
                )
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            if self.num_key_value_heads % self.world_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.num_key_value_heads}) is not "
                    f"divisible by the TP size ({self.world_size}). Use a TP "
                    "size that divides the KV heads or is a multiple of them."
                )
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1
        if self.num_attention_heads_per_rank % self.num_key_value_heads_per_rank != 0:
            raise ValueError(
                f"The TP size ({self.world_size}) gives "
                f"{self.num_attention_heads_per_rank} Q heads and "
                f"{self.num_key_value_heads_per_rank} KV heads on a rank. Use a TP "
                "size that keeps whole groups of Q heads on each rank."
            )

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        # Per-head QK RMSNorm before RoPE.
        self.q_norm = AionInstructRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_norm = AionInstructRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: Weight loaders handle TP sharding. No bias. <<<"""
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
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Forward dispatch ─────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """Dispatch to the prefill path or the decode path."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    # ── Prefill path ─────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj, QK norm, RoPE, KV write, attention, O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused QKV projection, QK RMSNorm and RoPE
        cos, sin = position_embeddings
        cos_cache = torch.cat((cos, cos), dim=-1).unsqueeze(0)
        sin_cache = torch.cat((sin, sin), dim=-1).unsqueeze(0)

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.rms_norm_eps,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.unsqueeze(0),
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

        # Step 2: Write the K/V of the step into the paged cache. A padding
        # slot (-1) goes to the null block through paged_slot_indices.
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim)
        v_flat = v.reshape(-1, self.head_dim)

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

        # Step 3: Attention. A segmented prefill reads the earlier K/V from the
        # paged cache. A one-step prefill uses flash attention on the tokens
        # of the step.
        # <-- MODEL-SPECIFIC: sliding_window is None on a full-attention layer.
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
                sliding_window=self.sliding_window,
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
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )

        # Step 4: Output projection
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout (fp32) <<<
        # A bf16 ring reduce-scatter rounds the partial sum at each hop. Add
        # the partial sums in fp32 and round one time, as the unsharded
        # projection does.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output.float(), dim=0).to(
                self.dtype
            )

        return attn_output.contiguous()

    # ── Decode path ──────────────────────────────────────────────────────

    def _decode_cos_sin(
        self,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        B: int,
        S_decode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshape ``[T, head_dim // 2]`` cos/sin into the ``[half_d, B, S]``
        kernel layout."""
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = cos.view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        sin_kernel = sin.view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        return cos_kernel.to(self.dtype), sin_kernel.to(self.dtype)

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused kernel with QK norm, RoPE, the window and the KV write."""
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        cos_kernel, sin_kernel = self._decode_cos_sin(position_embeddings, B, S_decode)

        # <-- MODEL-SPECIFIC: sliding-window decode positions. The runner trims
        # block_table to the window blocks of a sliding layer, and it gives
        # swa_kv_pos_offset = start_block * block_size for each sequence. Move
        # pos_ids into the trimmed frame. Clamp a pad row to 0, because a
        # negative position marks the whole window as valid.
        pos_ids = positions.view(1, B * S_decode)
        start_pos = None
        if self.sliding_window is not None:
            swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")
            if swa_kv_pos_offset is not None:
                pos_ids = pos_ids - swa_kv_pos_offset.view(B, 1).expand(
                    B, S_decode
                ).reshape(1, B * S_decode)
                pos_ids = torch.clamp(pos_ids, min=0)
            start_pos = torch.clamp(pos_ids - self.sliding_window + 1, min=0)

        pos_ids_kernel = pos_ids.view(B, S_decode).to(torch.float32)
        swa_start_pos_ids_kernel = (
            start_pos.view(B, S_decode).to(torch.float32)
            if start_pos is not None
            else None
        )

        # Pass the 4D cache [num_blocks, nkh, block_size, d_head] and a per-head
        # 3D block table [B, nkh, num_blocks]. The kernel folds the cache into a
        # [num_blocks * nkh] pool, and the per-head table indexes that pool.
        active_blocks_table = build_per_head_block_table(block_table, nkh)

        # The kernel writes the new K/V into the cache. The slots use the
        # numbering of the per-head table, base_block * nkh + h.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        )

        output = NF.attention_decode(
            X=X,
            W_qkv=self.qkv_proj_weight,
            # The decoder layer applies the input norm, so the kernel's norm of
            # X stays off.
            rmsnorm_X_enabled=False,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.rms_norm_eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(self.head_dim, 1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(self.head_dim, 1),
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=swa_start_pos_ids_kernel,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce of the O-proj partial sums (fp32) <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output.float()).to(self.dtype)

        return output


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------

# The prefill MLP kernel gives one PSUM bank to each 512-column intermediate
# tile, and the core has 8 banks. See ``_can_use_kernel`` in
# ``vllm_neuron/functional/mlp.py``.
_MLP_MAX_CHUNK = 8 * 512


def mlp_chunk_layout(intermediate_size_per_rank: int) -> tuple[int, int]:
    """Return the chunk count and the chunk size of the MLP intermediate shard.

    The function uses the smallest chunk count that divides the shard into
    equal chunks of a maximum of ``_MLP_MAX_CHUNK`` columns.

    Example:
        >>> mlp_chunk_layout(8192)
        (2, 4096)
    """
    n = math.ceil(intermediate_size_per_rank / _MLP_MAX_CHUNK)
    while intermediate_size_per_rank % n != 0:
        n += 1
    return n, intermediate_size_per_rank // n


class AionInstructMLP(nn.Module):
    """Dense SwiGLU MLP without bias: ``down(silu(gate(x)) * up(x))``.

    Parallelism:
    - gate/up/down projections sharded on the intermediate dimension
    - Prefill: SP all-gather, compute, fp32 reduce-scatter
    - Decode: compute, fp32 all-reduce

    The prefill MLP kernel takes at most ``_MLP_MAX_CHUNK`` intermediate
    columns in one call, so the module keeps its shard as equal chunks. Each
    chunk is one ``NF.mlp`` call, and the module adds the partial outputs in
    fp32. At TP 8 the 1024-column shard is one chunk.
    """

    def __init__(self, config: AionInstructConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        self.num_chunks, self.chunk_size = mlp_chunk_layout(
            self.intermediate_size_per_rank
        )

        # Chunk i holds the intermediate columns [i * c, (i + 1) * c) of the shard.
        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                config.hidden_size,
                self.chunk_size,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                config.hidden_size,
                self.chunk_size,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_chunks,
                self.chunk_size,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the MLP weights. <<<"""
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
        n, c, h = self.num_chunks, self.chunk_size, self.hidden_size

        def gate_up_chunks(slices, rank):
            # [H, n * c] -> [n, H, c]
            return gate_up_loader.load(slices, rank).view(h, n, c).permute(1, 0, 2)

        def down_chunks(slices, rank):
            # [n * c, H] -> [n, c, H]
            return down_loader.load(slices, rank).view(n, c, h)

        set_weight_loader(
            self.gate_proj_weight, SafetensorsWeightLoader(transform=gate_up_chunks)
        )
        set_weight_loader(
            self.up_proj_weight, SafetensorsWeightLoader(transform=gate_up_chunks)
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_chunks)
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """SwiGLU forward with SP/TP collectives."""
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # One kernel call for each intermediate chunk. Add the partial
        # outputs in fp32, then round one time.
        output = None
        for i in range(self.num_chunks):
            partial = NF.mlp(
                hidden_states,
                self.gate_proj_weight[i],
                self.up_proj_weight[i],
                self.down_proj_weight[i],
            )
            output = partial.float() if output is None else output + partial.float()

        # >>> PARALLELISM: Combine the TP partial sums in fp32 <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output.to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# Section 5: Decoder Layer
# ---------------------------------------------------------------------------
# <-- MODEL-SPECIFIC: pre-norm residual architecture:
#   h = h + attn(input_layernorm(h))
#   h = h + mlp(post_attention_layernorm(h))


class AionInstructDecoderLayer(nn.Module):
    """One pre-norm decoder layer of Aion Instruct."""

    def __init__(self, config: AionInstructConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = AionInstructAttention(config, layer_idx=layer_idx)
        self.mlp = AionInstructMLP(config)
        self.input_layernorm = AionInstructRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = AionInstructRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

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
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Backbone
# ---------------------------------------------------------------------------


class AionInstructModel(nn.Module):
    """Aion Instruct backbone: embedding, decoder layers and final norm."""

    def __init__(self, config: AionInstructConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding (pads the last shard) <<<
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
                pad_shard=True,
            ),
        )
        self.layers = nn.ModuleList(
            [
                AionInstructDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = AionInstructRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        # <-- MODEL-SPECIFIC: one RoPE table for each layer type in use.
        self.rotary_emb = nn.ModuleDict(
            {
                layer_type: AionInstructRotaryEmbedding(config, layer_type)
                for layer_type in (FULL_ATTENTION, SLIDING_ATTENTION)
                if layer_type in config.layer_types
            }
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the backbone.

        Args:
            input_ids: Token IDs.
            positions: 1-D position IDs.
            attn_metadata: Attention metadata dict.
            rank: TP rank tensor.
        """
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

        position_embeddings = {
            layer_type: rotary(positions, dtype=hidden_states.dtype)
            for layer_type, rotary in self.rotary_emb.items()
        }

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings[decoder_layer.layer_type],
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to get the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# ---------------------------------------------------------------------------
# Section 7: Causal LM (LM head, sampler, KV spec, weight loading)
# ---------------------------------------------------------------------------


def aion_instruct_weight_mappings(
    num_layers: int, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each model parameter name to its checkpoint key or keys.

    Example:
        >>> m = aion_instruct_weight_mappings(1, True)
        >>> m["lm_head.weight"]
        'model.embed_tokens.weight'
    """
    mappings: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.norm.weight": "model.norm.weight",
        # <-- MODEL-SPECIFIC: a tied checkpoint has no lm_head.weight.
        "lm_head.weight": (
            "model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        ),
    }
    for layer_id in range(num_layers):
        prefix = f"model.layers.{layer_id}"
        # The separate Q, K and V go into one fused QKV weight.
        mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
        ]
        mappings[f"{prefix}.self_attn.o_proj_weight"] = (
            f"{prefix}.self_attn.o_proj.weight"
        )
        for name in (
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ):
            mappings[f"{prefix}.{name}"] = f"{prefix}.{name}"
        for proj in ("gate", "up", "down"):
            mappings[f"{prefix}.mlp.{proj}_proj_weight"] = (
                f"{prefix}.mlp.{proj}_proj.weight"
            )
    return mappings


class AionInstructForCausalLM(nn.Module):
    """Aion Instruct text generation: the backbone, the LM head and the sampler.

    >>> PARALLELISM: Column-parallel LM head, sharded on the vocabulary. <<<
    The vocabulary pads up to a multiple of the TP degree. The pad rows of the
    LM head weight are zero. The forward pass sets the pad logits to the
    lowest value before sampling and removes them from the returned logits.
    """

    def __init__(self, config: AionInstructConfig):
        super().__init__()
        self.config = config
        self.model = AionInstructModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Pad the vocabulary to a multiple of the TP degree <<<
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size

        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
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
    ) -> "AionInstructForCausalLM":
        """Build the model from the checkpoint config and a NeuronConfig."""
        return cls(AionInstructConfig.from_configs(hf_config, neuron_config))

    def _mask_local_pad_logits(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Set the pad columns of a vocab-sharded logits tensor to the lowest value."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        local_idx = torch.arange(
            self.vocab_size_per_rank, device=logits.device, dtype=torch.int64
        )
        if rank is None:
            offset = self.rank * self.vocab_size_per_rank
        else:
            offset = rank.to(torch.int64).reshape(-1)[0] * self.vocab_size_per_rank
        is_pad = (local_idx + offset) >= self.vocab_size
        return logits.masked_fill(is_pad.unsqueeze(0), torch.finfo(logits.dtype).min)

    def _pad_logit_mask(self, logit_mask: torch.Tensor | None) -> torch.Tensor | None:
        """Pad a full-vocabulary structured-output mask to the padded vocabulary."""
        if logit_mask is None or logit_mask.shape[-1] == self.padded_vocab_size:
            return logit_mask
        pad = self.padded_vocab_size - logit_mask.shape[-1]
        return torch.nn.functional.pad(logit_mask, (0, pad), value=0)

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
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} must be larger than and divisible by the TP "
                f"size {self.world_size} for sequence parallelism."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: logits are full (padded) vocabulary ────
        if self.on_device_sampling_config is None:
            return logits[..., : self.vocab_size]

        # ── On-device sampling: logits are vocab-sharded ──────────────────
        logits = self._mask_local_pad_logits(logits, rank)
        sampled_tokens = self.sampler(
            logits,
            sampling_params,
            logit_mask=self._pad_logit_mask(logit_mask),
            tp_rank=rank,
        )

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits
            gathered_logits = gathered_logits[..., : self.vocab_size]

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head counts <<<

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    # <-- MODEL-SPECIFIC: None on a full-attention layer.
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() with every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter names to checkpoint keys."""
        return aion_instruct_weight_mappings(
            len(self.model.layers), self.config.tie_word_embeddings
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the TP-sharded weights of this rank.

        >>> PARALLELISM: the weight loaders shard the tensors for TP and pad
        the vocabulary. <<<

        Every parameter must map to a checkpoint tensor. A tied checkpoint
        gives the LM head from the embedding.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self.get_weight_mappings(),
            device,
            strict=False,
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(result.missing_keys)} "
                f"parameters, for example {result.missing_keys[:4]}. Use a complete "
                "AionInstructForCausalLM checkpoint."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
