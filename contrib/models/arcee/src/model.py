# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Arcee BF16 Implementation
=========================

Implementation of Arcee (for example AFM-4.5B) for the native Neuron backend.
Adapted from the BF16 Llama model in ``vllm_neuron/model/llama3/model.py``
(dense, not MoE).

Arcee is a Llama-style decoder with two differences:

- The MLP has no gate projection: ``down(relu(up(x)) ** 2)``.
- RoPE uses YaRN scaling. The cos/sin tables include the YaRN attention factor.

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code, the same as in the Llama model.
  # <-- MODEL-SPECIFIC: ...    Arcee-specific code.

PARALLELISM SHARDING:
  TP-only:  Attention heads sharded, MLP intermediate sharded
"""

import logging
import math

import torch
from nkilib.core.utils.common_types import ActFnType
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
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ArceeConfig
from .mlp import mlp as gated_mlp

logger = logging.getLogger(__name__)

# The nkilib prefill MLP kernel tiles the intermediate dim into 512-column tiles
# and holds a maximum of 8 tiles in PSUM. The plugin's MLP function sends a
# larger intermediate dim to its torch fallback, which has no ReLU. See
# ``_can_use_kernel`` in ``vllm_neuron/functional/mlp.py``.
MLP_MAX_INTERMEDIATE_CHUNK = 512 * 8


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Arcee uses standard RMSNorm (no hidden dim padding)
# =============================================================================


class ArceeRMSNorm(nn.Module):
    """RMS Normalization (no mean subtraction, no bias), computed in FP32.

    The input is cast to FP32 for the mean of squares, the scaling and the
    weight multiply, and the result is cast back once, the same as the RMSNorm
    of the plugin's decoders (llama3, qwen3, qwen3_vl). ``F.rms_norm`` on a BF16
    tensor would instead lower to the compiler's fused RMSNorm call on the BF16
    tensors, whose precision this folder does not control.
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


# =============================================================================
# Section 2: Rotary Position Embedding (YaRN)
# <-- MODEL-SPECIFIC: Arcee uses YaRN RoPE scaling
# =============================================================================


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_correction_dim(
    num_rotations: float, dim: int, base: float, max_position_embeddings: int
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


class ArceeRotaryEmbedding(nn.Module):
    """Rotary Position Embedding with optional YaRN scaling.

    <-- MODEL-SPECIFIC: This follows ``_compute_yarn_parameters`` in the HF
    ``modeling_rope_utils``. The cos/sin tables are multiplied by the YaRN
    attention factor, the same as the HF rotary embedding.

    All scalar values come from the config at construction. The forward pass
    makes the frequency tensors on the target device, so that torch.compile
    does not capture a CPU constant.
    """

    def __init__(self, config: ArceeConfig):
        super().__init__()
        self.rope_theta = float(config.rope_theta)
        self.head_dim = config.head_dim
        self.rope_type = config.rope_type
        self.attention_factor = 1.0

        if self.rope_type == "yarn":
            scaling = config.rope_scaling
            dim = self.head_dim
            factor = scaling.get("factor")
            original_max = scaling.get(
                "original_max_position_embeddings", config.max_position_embeddings
            )
            if factor is None:
                factor = config.max_position_embeddings / original_max
            self.factor = float(factor)

            attention_factor = scaling.get("attention_factor")
            mscale = scaling.get("mscale")
            mscale_all_dim = scaling.get("mscale_all_dim")
            if attention_factor is None:
                if mscale and mscale_all_dim:
                    attention_factor = _yarn_get_mscale(
                        self.factor, mscale
                    ) / _yarn_get_mscale(self.factor, mscale_all_dim)
                else:
                    attention_factor = _yarn_get_mscale(self.factor)
            self.attention_factor = float(attention_factor)

            beta_fast = scaling.get("beta_fast") or 32
            beta_slow = scaling.get("beta_slow") or 1
            truncate = scaling.get("truncate", True)
            low = _yarn_correction_dim(beta_fast, dim, self.rope_theta, original_max)
            high = _yarn_correction_dim(beta_slow, dim, self.rope_theta, original_max)
            if truncate:
                low = math.floor(low)
                high = math.ceil(high)
            low = max(low, 0)
            high = min(high, dim - 1)
            if low == high:
                # Prevent a division by zero in the ramp.
                high += 0.001
            self.ramp_low = float(low)
            self.ramp_high = float(high)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        pos_freqs = self.rope_theta ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
            / self.head_dim
        )
        inv_freq_extrapolation = 1.0 / pos_freqs
        if self.rope_type != "yarn":
            return inv_freq_extrapolation

        inv_freq_interpolation = 1.0 / (self.factor * pos_freqs)
        ramp = (
            torch.arange(self.head_dim // 2, dtype=torch.float32, device=device)
            - self.ramp_low
        ) / (self.ramp_high - self.ramp_low)
        ramp = torch.clamp(ramp, 0, 1)
        extrapolation_factor = 1 - ramp
        return (
            inv_freq_interpolation * (1 - extrapolation_factor)
            + inv_freq_extrapolation * extrapolation_factor
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the cos/sin embeddings for the given positions.

        Returns:
            cos, sin: both of shape [T, head_dim]
        """
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        cos = emb.cos() * self.attention_factor
        sin = emb.sin() * self.attention_factor
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (GQA config, no bias, no sinks, no sliding window)
# =============================================================================


class ArceeAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - KV heads are replicated when there are fewer KV heads than TP ranks (GQA)
    - Prefill: all-gather input -> QKV proj with fused RoPE -> flash attention
      -> O proj -> reduce-scatter
    - Decode: fused megakernel with TP all-reduce

    <-- MODEL-SPECIFIC:
    - GQA with separate Q and KV head counts
    - No attention bias, no sinks, no sliding window
    - YaRN RoPE (rotate_half style). The tables contain the attention factor.
    """

    def __init__(self, config: ArceeConfig, layer_idx: int):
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

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        larger = max(self.world_size, self.num_key_value_heads)
        if larger % min(self.world_size, self.num_key_value_heads) != 0:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) and the TP size "
                f"({self.world_size}) do not divide one another. Use a TP size "
                f"that divides the KV heads or is a multiple of them."
            )

        # >>> PARALLELISM: Head sharding calculation <<<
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

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach weight loaders for checkpoint -> parameter transformation.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        <-- MODEL-SPECIFIC: Arcee stores separate Q, K, V weights (no bias).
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
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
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
        """Send the call to the prefill path or the decode path.

        >>> PARALLELISM: Dispatch logic <<<
        - Prefill: all-gather for SP before attention, reduce-scatter after
        - Decode: fused megakernel handles TP internally
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
            )
        else:
            # >>> PARALLELISM: All-gather from SP before attention <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

            return self.forward_prefill(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
            )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: full-sequence attention with flash attention.

        Pipeline:
        1. QKV projection with fused RoPE  >>> PARALLELISM: TP sharded heads <<<
        2. KV cache update                 >>> PARALLELISM: per-rank cache <<<
        3. Flash attention                 <-- MODEL-SPECIFIC: no sinks
        4. Output projection               >>> PARALLELISM: reduce-scatter <<<
        """
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection with fused RoPE ---------------------------
        # <-- MODEL-SPECIFIC: The YaRN tables go into the qkv_proj kernel. The
        # kernel applies the rotate_half RoPE to Q and K.
        cos, sin = position_embeddings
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

        # -- Step 2: Update KV Cache -----------------------------------------
        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # A padding token has the slot PAD_SLOT_ID (-1). paged_slot_indices
        # sends it, and any slot past the cache, to the null block, so the
        # write cannot reach the KV of a live sequence or leave the cache.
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

        # -- Step 3: Attention ------------------------------------------------
        # <-- MODEL-SPECIFIC: No sinks, no sliding window (standard causal attention)
        if kv_segment_size:
            # Segmented prefill: attend over KV cache segments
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
            # Full prefill: standard flash attention
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            q_flash = q.transpose(1, 2)  # [Nh, Dh, T]
            k_flash = k.transpose(1, 2)  # [Nh, Dh, T]
            v_flash = v  # [Nh, T, Dh]

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
                allow_vector_exp=False,
            )  # [Nh, Dh, T]

        # -- Step 4: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)  # [1, T, H]
        attn_output = attn_output.squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused megakernel for single-token generation.

        >>> PARALLELISM: The megakernel handles TP internally. <<<

        <-- MODEL-SPECIFIC: No sink tokens, no sliding window, no attention bias.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)

        # Prepare RoPE for megakernel format: [T, Hd] -> [Hd/2, B, S]
        # <-- MODEL-SPECIFIC: The YaRN attention factor is already in cos/sin.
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

        # <-- MODEL-SPECIFIC: Standard causal mask, no sliding window.
        # The kernel makes the causal mask on chip from the positions
        # (``pos_ids``). The torch fallback builds the same mask from them.
        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # >>> PARALLELISM: GQA block table and KV cache write <<<
        # The kernel gets vLLM's shared 2D block table at every KV head count.
        # ``NF.attention_decode`` builds the per-head table of the kernel from it
        # when a rank holds more than 1 KV head.
        #
        # At 1 KV head per rank (TP 4), the kernel writes the new K/V into the
        # cache itself (update_cache=True) at the shared slots, as the llama3
        # decoder does. The slots go to the kernel as uint32. A padding slot
        # (-1) is then out of range, and neither the kernel nor the torch
        # fallback of ``NF.attention_decode`` writes it to a live slot.
        #
        # At more than 1 KV head per rank (TP 2 and TP 1), the kernel returns
        # the new K/V tokens (update_cache=False), and ``scatter_new_kv``
        # writes them into the paged cache after the kernel, as the qwen3
        # decoder does at more than 1 KV head per rank. The write then runs
        # after the kernel has read the cache. The torch fallback (CPU mode)
        # returns K in another layout, so it writes the cache itself.
        nkh = self.num_key_value_heads_per_rank
        scatter_after_kernel = nkh > 1 and can_run_kernel(X)

        # >>> PARALLELISM: Fused megakernel with TP-sharded weights <<<
        # With update_cache=True the kernel writes the new K/V tokens into the
        # cache in place, and the FX aliasing pass gives the write back to the
        # cache of the caller.
        result = NF.attention_decode(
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
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=not scatter_after_kernel,
            kv_cache_update_idx=(
                None
                if scatter_after_kernel
                else slot_mapping.view(B, S_decode).to(torch.uint32)
            ),
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        if scatter_after_kernel:
            # K_new [d_head, B, nkh, S], V_new [B, nkh, S, d_head].
            output, K_new, V_new = result
            scatter_new_kv(
                self.k_cache,
                self.v_cache,
                K_new,
                V_new,
                slot_mapping,
                block_size,
                nkh,
                self.head_dim,
            )
        else:
            output = result

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense, no gate, squared ReLU)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (ReLU^2 activation, up/down structure)
# =============================================================================


def _chunked_sharding_weight_loader(
    shard_dim: int, chunk_size: int, num_chunks: int, chunk_idx: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Load chunk ``chunk_idx`` of the TP shard of the current rank.

    The TP shard of rank r is the slice [r * I_r, (r + 1) * I_r) of the
    intermediate dim. Chunk c of that shard is the global shard
    ``r * num_chunks + c`` of size ``chunk_size``.
    """
    base = sharding_weight_loader(
        shard_dim=shard_dim,
        shard_size=chunk_size,
        num_shards=num_shards * num_chunks,
        is_storage_transposed=True,
    )
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: base.load(
            slices, (rank % num_shards) * num_chunks + chunk_idx
        )
    )


class ArceeMLP(nn.Module):
    """Dense MLP without a gate, with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC:
    - HF: ``down(relu(up(x)) ** 2)``. No bias.
    - The nkilib MLP kernel does not support a squared ReLU. It supports the
      gated form ``act(x @ gate) * (x @ up)``. With gate = up and act = ReLU,
      the kernel computes ``relu(u) * u``, which is equal to ``relu(u) ** 2``.
      ``src/mlp.py`` sends the call to the kernel, or in CPU mode to a torch
      implementation that accepts ReLU (the plugin's torch fallback does not).
    - The intermediate dim of each rank is split into equal chunks of a maximum
      of MLP_MAX_INTERMEDIATE_CHUNK columns. Each chunk is in the range of the
      prefill kernel. The partial outputs are added in fp32.
    """

    def __init__(self, config: ArceeConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )

        self.hidden_size = config.hidden_size
        self.dtype = config.torch_dtype
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # <-- MODEL-SPECIFIC: Chunk the intermediate dim for the prefill kernel.
        num_chunks = math.ceil(
            self.intermediate_size_per_rank / MLP_MAX_INTERMEDIATE_CHUNK
        )
        while self.intermediate_size_per_rank % num_chunks != 0:
            num_chunks += 1
        self.num_chunks = num_chunks
        self.chunk_size = self.intermediate_size_per_rank // num_chunks

        for c in range(self.num_chunks):
            up = nn.Parameter(
                torch.empty(config.hidden_size, self.chunk_size, dtype=self.dtype)
            )
            down = nn.Parameter(
                torch.empty(self.chunk_size, config.hidden_size, dtype=self.dtype)
            )
            set_weight_loader(
                up,
                _chunked_sharding_weight_loader(
                    1, self.chunk_size, self.num_chunks, c, self.world_size
                ),
            )
            set_weight_loader(
                down,
                _chunked_sharding_weight_loader(
                    0, self.chunk_size, self.num_chunks, c, self.world_size
                ),
            )
            self.register_parameter(f"up_proj_weight_{c}", up)
            self.register_parameter(f"down_proj_weight_{c}", down)

    def chunk_param_names(self) -> list[tuple[str, str]]:
        return [
            (f"up_proj_weight_{c}", f"down_proj_weight_{c}")
            for c in range(self.num_chunks)
        ]

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """
        >>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode <<<
        """
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: relu(u) * u == relu(u) ** 2 on each chunk.
        output = None
        for up_name, down_name in self.chunk_param_names():
            up_w = getattr(self, up_name)
            down_w = getattr(self, down_name)
            partial = gated_mlp(
                hidden_states,
                up_w,
                up_w,
                down_w,
                act_fn=ActFnType.ReLU,
            )
            partial = partial.float()
            output = partial if output is None else output + partial

        # >>> PARALLELISM: Combine TP shards <<<
        # <-- MODEL-SPECIFIC: Add the TP partial sums in fp32 and cast one time.
        # The HF reference rounds the down projection one time. A bf16
        # collective adds a rounding for each rank and for each partial sum.
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)

        return output.to(self.dtype)


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class ArceeDecoderLayer(nn.Module):
    """Single transformer decoder layer.

    Architecture (MODEL-SPECIFIC):
        hidden_states -> RMSNorm -> Attention -> residual -> RMSNorm -> MLP -> residual

    Parallelism (TP + SP):
        - Input arrives in SP layout (T/world_size tokens per rank) during prefill
        - Attention and MLP all-gather before and reduce-scatter after
        - Residual connection operates on SP-local slice
    """

    def __init__(self, config: ArceeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = ArceeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = ArceeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = ArceeAttention(config, layer_idx=layer_idx)
        self.mlp = ArceeMLP(config)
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


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class ArceeModel(nn.Module):
    """Arcee transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - After embedding: chunk sequence across TP ranks (each gets T/world_size)
    - After all layers: all-gather to reconstruct full sequence
    During decode:
    - No SP; all ranks process all tokens
    """

    def __init__(self, config: ArceeConfig):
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

        self.layers = nn.ModuleList(
            [
                ArceeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = ArceeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = ArceeRotaryEmbedding(config)

        # Weight loaders: shard embedding on vocab dim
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
# Section 7: Language Model Head
# =============================================================================


class ArceeForCausalLM(nn.Module):
    """Arcee model with language modeling head.

    >>> PARALLELISM: Column-parallel linear for LM head <<<

    <-- MODEL-SPECIFIC: AFM-4.5B has an untied lm_head. A tied config loads
    lm_head.weight from the embedding key.
    """

    def __init__(self, config: ArceeConfig):
        super().__init__()
        self.config = config
        self.model = ArceeModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Pad the vocab to a multiple of the TP size <<<
        # AFM-4.5B has 128005 tokens, so TP 4 needs 3 padding rows on the last
        # rank. The loader fills the padding rows with zeros. The forward
        # masks the padding columns and removes them from the output logits.
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = math.ceil(config.vocab_size / self.world_size)
        self.padded_vocab_size = self.vocab_size_per_rank * self.world_size

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        # Gather logits if max_logprobs != 0 OR if debug logits is enabled
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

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

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Arcee on Neuron does not support inputs_embeds. Send input_ids."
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
                f"Prompt length ({T}) is not a multiple of world_size "
                f"({self.world_size}) larger than world_size. SP needs this length."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            # The output is gathered. Remove the padding columns.
            return logits[:, : self.vocab_size]

        logits = self._mask_vocab_padding(logits, rank)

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
            gathered_logits = gathered_logits[:, : self.vocab_size]

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            rejection_sampled_tokens = rejection_sampler(
                spec_decode_metadata, sampled_tokens
            )
            return rejection_sampled_tokens

        return sampled_tokens, gathered_logits

    def _mask_vocab_padding(
        self, logits: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Set the padding columns of the local vocab shard to -inf.

        The sampler then cannot select a padding token. Use the rank tensor
        when it is available, so that the traced graph is the same on each rank.
        """
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if rank is None:
            rank = torch.tensor(self.rank, device=logits.device)
        token_ids = (
            torch.arange(self.vocab_size_per_rank, device=logits.device)
            + rank.reshape(-1)[:1].to(torch.int64) * self.vocab_size_per_rank
        )
        return logits.masked_fill(token_ids >= self.vocab_size, float("-inf"))

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = ArceeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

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
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    f"Allocate the KV cache before the forward pass."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from model parameter names to HF checkpoint keys.

        <-- MODEL-SPECIFIC: Parameters that are not in this map load from the
        checkpoint key with the same name (embed_tokens, norm, lm_head).
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{layer_id}"

            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
            # Each MLP chunk reads a slice of the same checkpoint tensor.
            for up_name, down_name in layer.mlp.chunk_param_names():
                mappings[f"{prefix}.mlp.{up_name}"] = f"{prefix}.mlp.up_proj.weight"
                mappings[f"{prefix}.mlp.{down_name}"] = f"{prefix}.mlp.down_proj.weight"

        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
        """
        mappings = self.weight_mappings()

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
