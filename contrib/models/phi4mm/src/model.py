# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi-4-multimodal BF16 Implementation (text decoder)
===================================================

Implementation of the Phi-4-multimodal text decoder for the Neuron backend.
Adapted from the Llama3 BF16 dense model in ``vllm_neuron/model/llama3/model.py``.

Differences from Llama3:
  - The checkpoint stores fused ``qkv_proj`` and fused ``gate_up_proj``
    weights under a ``base_layer`` prefix (LoRA wrapper). The loaders split
    these fused tensors per TP rank. The vision and speech LoRA adapters are
    not loaded. The HF model also runs text input with the base weights only
    (``InputMode.LANGUAGE`` unsets the LoRA adapter).
  - Partial rotary embedding: RoPE rotates only the first ``rotary_dim``
    (96 of 128) head dims. The other dims pass through.
  - LongRoPE scaling: per-frequency short or long factors and an attention
    factor (mscale) that multiplies cos and sin.
  - The MLP returns float32 partial sums at TP > 1, and the TP reduction adds
    them in float32 (see ``Phi4MMMLP``).

Partial rotary in the kernels:
  The decode megakernel rotates pairs (j, j + head_dim/2) for all head dims
  (``rope_contiguous_layout=True``). HF rotates pairs (j, j + rotary_dim/2)
  for j < rotary_dim/2. The weight loader permutes the Q and K output columns
  of each head so that kernel pair (j, j + 64) is HF pair (j, j + 48) for
  j < 48, and so that the pass-through dims go to kernel slots 48..63 and
  112..127. These slots get cos=1 and sin=0. The dot product q.k does not
  change under a permutation that Q and K share, and V and o_proj do not
  change. Prefill uses the same layout and the same tables.

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Phi-4-multimodal specific.
"""

import logging

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Phi4MMConfig
from .mlp_fp32_out import mlp_fp32_out

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: Phi4MMRMSNorm computes in fp32, then multiplies by weight.
# =============================================================================


class Phi4MMRMSNorm(nn.Module):
    """RMSNorm with the same operation order as the HF Phi-4-multimodal norm.

    The norm computes the variance and the scale in fp32. It casts the result
    to the input dtype, and then it multiplies by the weight. The explicit ops
    keep the fp32 variance on each device path, the same as LlamaRMSNorm.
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


# =============================================================================
# Section 2: Partial-rotary LongRoPE in the kernel head layout
# <-- MODEL-SPECIFIC
# =============================================================================


def rope_head_permutation(head_dim: int, rotary_dim: int) -> list[int]:
    """Return the HF head-dim index for each kernel head-dim slot.

    Kernel slot ``j`` holds HF dim ``perm[j]``. The kernel rotates the pair
    (j, j + head_dim/2). The permutation puts HF pair (i, i + rotary_dim/2)
    at kernel pair (i, i + head_dim/2), and it puts the pass-through dims in
    the remaining slots of each half.
    """
    half = head_dim // 2
    rot_half = rotary_dim // 2
    n_pass = head_dim - rotary_dim
    if rotary_dim % 2 or n_pass % 2 or rot_half > half:
        raise ValueError(
            f"Partial rotary layout is not supported: head_dim={head_dim}, "
            f"rotary_dim={rotary_dim}. Use an even rotary_dim and an even "
            f"number of pass-through dims."
        )
    pass_half = n_pass // 2
    first = list(range(rot_half)) + [rotary_dim + i for i in range(pass_half)]
    second = [rot_half + i for i in range(rot_half)] + [
        rotary_dim + pass_half + i for i in range(pass_half)
    ]
    return first + second


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate first half against second half over the full head dim."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class Phi4MMRotaryEmbedding(nn.Module):
    """LongRoPE tables in the kernel head layout.

    <-- MODEL-SPECIFIC: inv_freq = 1 / (factor_i * theta^(2i / rotary_dim)).
    cos and sin get the attention factor (mscale) on the rotary slots. The
    pass-through slots get cos=1 and sin=0. The forward returns the half
    tables [T, head_dim/2]. The caller duplicates them for prefill.

    The LongRoPE factors are 48 arbitrary values, so an arange cannot make
    them. The model runner builds the model under ``torch.device("meta")``
    and loads parameters only, so the traced graph reads no tensor data that
    is not a parameter: no buffer and no tensor constant. The forward builds
    the table from factory ops, with the fp32 ``inv_freq`` values held as
    Python floats. The ``inv_freq`` buffer is the host copy for the checks;
    the forward does not read it.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Phi4MMConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.factors = config.rope_factors
        self.mscale = config.rope_mscale if self.factors is not None else 1.0
        cpu_inv_freq = self._compute_inv_freq(torch.device("cpu"))
        # Each float holds an exact fp32 value, so torch.full gives the same bits.
        self.inv_freq_values = [float(v) for v in cpu_inv_freq.tolist()]
        self.register_buffer("inv_freq", cpu_inv_freq, persistent=False)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        exponent = (
            torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
            / self.rotary_dim
        )
        inv_freq = 1.0 / (self.rope_theta**exponent)
        if self.factors is not None:
            factors = torch.tensor(self.factors, dtype=torch.float, device=device)
            inv_freq = inv_freq / factors
        return inv_freq

    def materialize_inv_freq(self, device: torch.device) -> None:
        """Write the real ``inv_freq`` values into the buffer on ``device``.

        Compute the values on CPU in fp32, then move them to ``device``. Call
        this after a build on meta.

        Example:
            >>> rope = Phi4MMRotaryEmbedding(config)
            >>> rope.materialize_inv_freq(torch.device("cpu"))
        """
        cpu = torch.device("cpu")
        with cpu:
            inv_freq = self._compute_inv_freq(cpu)
        if not torch.isfinite(inv_freq).all():
            raise ValueError(
                "The LongRoPE inv_freq table has a value that is not finite. "
                "Check rope_theta and the rope_scaling factors in the config."
            )
        self.inv_freq = inv_freq.to(device)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Build the table from factory ops. Do not read a buffer or a list constant.
        inv_freq = torch.stack(
            [
                torch.full((), value, dtype=torch.float, device=device)
                for value in self.inv_freq_values
            ]
        )  # [rd/2]
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, rd/2]
        cos = freqs.cos() * self.mscale
        sin = freqs.sin() * self.mscale
        n_pass_half = self.head_dim // 2 - self.rotary_dim // 2
        if n_pass_half:
            ones = torch.ones(
                freqs.shape[0], n_pass_half, dtype=torch.float, device=device
            )
            cos = torch.cat((cos, ones), dim=-1)
            sin = torch.cat((sin, torch.zeros_like(ones)), dim=-1)
        # HF casts cos and sin to the activation dtype before it applies them.
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Weight loaders for the fused base_layer checkpoint tensors
# <-- MODEL-SPECIFIC
# =============================================================================


def fused_qkv_permuted_loader(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    num_shards: int,
) -> SafetensorsWeightLoader:
    """Load one TP shard of a fused [Q | K | V] checkpoint weight.

    The checkpoint weight has shape [(Nh + 2 * Nkv) * Dh, H]. The result has
    shape [H, (Nh/tp + 2 * Nkv_rank) * Dh]. Q and K head dims are permuted to
    the kernel partial-rotary layout. V is not permuted.
    """
    heads_per_rank = num_heads // num_shards
    if num_shards >= num_kv_heads:
        kv_heads_per_rank = 1
        num_kv_replicas = num_shards // num_kv_heads
    else:
        kv_heads_per_rank = num_kv_heads // num_shards
        num_kv_replicas = 1
    # Keep the permutation as a Python list. The runner builds the model under
    # torch.device("meta"), so a tensor made here is a meta tensor. A meta
    # index makes a QKV weight with no data, and the device copy is NaN.
    perm_list = rope_head_permutation(head_dim, rotary_dim)
    q_total = num_heads * head_dim
    kv_total = num_kv_heads * head_dim

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "fused_qkv_permuted_loader expects one slice"
        sl = slices[0]
        perm = torch.tensor(perm_list, dtype=torch.long, device="cpu")
        local_rank = rank % num_shards
        kv_rank = local_rank // num_kv_replicas
        q_rows = heads_per_rank * head_dim
        kv_rows = kv_heads_per_rank * head_dim
        q = sl[local_rank * q_rows : (local_rank + 1) * q_rows, :]
        k_start = q_total + kv_rank * kv_rows
        k = sl[k_start : k_start + kv_rows, :]
        v_start = q_total + kv_total + kv_rank * kv_rows
        v = sl[v_start : v_start + kv_rows, :]
        hidden = q.shape[-1]
        q = q.reshape(heads_per_rank, head_dim, hidden)[:, perm, :]
        k = k.reshape(kv_heads_per_rank, head_dim, hidden)[:, perm, :]
        fused = torch.cat(
            (
                q.reshape(q_rows, hidden),
                k.reshape(kv_rows, hidden),
                v.reshape(kv_rows, hidden),
            ),
            dim=0,
        )
        return fused.T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fused_gate_up_loader(
    intermediate_size: int, num_shards: int, part: int
) -> SafetensorsWeightLoader:
    """Load one TP shard of the gate (part 0) or up (part 1) projection.

    The checkpoint weight has shape [2 * I, H] with gate rows first. The
    result has shape [H, I / tp].
    """
    shard = intermediate_size // num_shards

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "fused_gate_up_loader expects one slice"
        start = part * intermediate_size + (rank % num_shards) * shard
        return slices[0][start : start + shard, :].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 4: Attention
# =============================================================================


class Phi4MMAttention(nn.Module):
    """GQA attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused megakernel, then TP all-reduce

    <-- MODEL-SPECIFIC: no bias, partial-rotary LongRoPE in the kernel layout.
    The sliding_window value of the checkpoint (262144) is larger than
    max_position_embeddings (131072), so it has no effect. This implementation
    uses full causal attention, and the factory rejects a smaller window.
    """

    def __init__(self, config: Phi4MMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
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
        # Each rank holds whole KV heads (TP <= KV heads) or one replica of a
        # KV head (TP > KV heads). Any other TP size drops or mixes KV heads.
        kv_heads, tp = self.num_key_value_heads, self.world_size
        if (tp <= kv_heads and kv_heads % tp) or (tp > kv_heads and tp % kv_heads):
            raise ValueError(
                f"num_key_value_heads ({kv_heads}) and the TP size ({tp}) do not "
                f"divide: one must be a multiple of the other. Use a TP size that "
                f"divides the KV heads, or a multiple of them."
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

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = q_size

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

        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_permuted_loader(
                num_heads=self.num_attention_heads,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
                num_shards=self.world_size,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=o_proj_in_features,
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

        # >>> PARALLELISM: Each rank computes only its sharded Q/K/V heads <<<
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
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

        # <-- MODEL-SPECIFIC: Partial-rotary LongRoPE in the kernel layout
        cos_half, sin_half = position_embeddings
        cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(0)  # [1, T, Dh]
        sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(0)
        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)

        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # Redirect a pad slot or an out-of-range slot to the null block.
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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]
        else:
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

        attn_output = NF.o_proj(
            attn_output.unsqueeze(0), self.o_proj_weight, None
        ).squeeze(0)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        X = hidden_states.view(B, S_decode, hidden)

        # Megakernel RoPE format: [T, Dh/2] -> [Dh/2, B, S]
        cos_half, sin_half = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos_half.view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin_half.view(B, S_decode, half_d).permute(2, 0, 1).contiguous()
        ).to(self.dtype)

        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )

        # >>> PARALLELISM: Fused megakernel with TP-sharded weights <<<
        # The kernel writes the new K/V tokens into the cache in place.
        output = NF.attention_decode(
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

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 5: MLP (Dense, fused gate_up in the checkpoint)
# =============================================================================


class Phi4MMMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding.

    <-- MODEL-SPECIFIC: HF computes down(up * silu(gate)), where gate is the
    first half of gate_up_proj. The kernel computes down(act(gate) * up).

    >>> PARALLELISM: fp32 TP reduction <<<
    Each rank holds a partial sum of the down projection. The weights and the
    activations stay bf16. The kernel accumulates the matmul in fp32 and, at
    TP > 1, writes the fp32 partial sum instead of rounding it to bf16. The TP
    reduction adds the fp32 partial sums, and the result is cast to the
    activation dtype once, as the unsharded bf16 matmul rounds once. A bf16
    partial sum would add one rounding step on each rank.

    At TP > 1 the call goes to ``mlp_fp32_out`` (``mlp_fp32_out.py``), which
    runs the nkilib CTE kernel also at a decode token count: the TKG kernel
    cannot write an fp32 output from bf16 weights. At TP 1 there is no
    reduction, and the call goes to ``NF.mlp`` with a bf16 output.
    """

    def __init__(self, config: Phi4MMConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) is not divisible "
                f"by the TP size ({self.world_size}). Use a TP size that divides it."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        def _param(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(rows, cols, dtype=config.torch_dtype))

        self.gate_proj_weight = _param(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.up_proj_weight = _param(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.down_proj_weight = _param(
            self.intermediate_size_per_rank, config.hidden_size
        )

        set_weight_loader(
            self.gate_proj_weight,
            fused_gate_up_loader(config.intermediate_size, self.world_size, part=0),
        )
        set_weight_loader(
            self.up_proj_weight,
            fused_gate_up_loader(config.intermediate_size, self.world_size, part=1),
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
        # >>> PARALLELISM: All-gather from SP for full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        input_dtype = hidden_states.dtype
        if self.world_size == 1:
            return NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )

        output = mlp_fp32_out(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # >>> PARALLELISM: Combine TP shards in fp32 <<<
        if is_prefill:
            output = self.tp_group.reduce_scatter(output, dim=0)
        else:
            output = self.tp_group.all_reduce(output)
        return output.to(input_dtype)


# =============================================================================
# Section 6: Decoder Layer and Backbone
# =============================================================================


def _is_prefill(attn_metadata, layer_idx: int = 0) -> bool:
    layer_name = f"layers.{layer_idx}.self_attn"
    return (
        attn_metadata[layer_name]["max_query_len"]
        > attn_metadata[layer_name]["decode_token_threshold"]
    )


class Phi4MMDecoderLayer(nn.Module):
    """Pre-norm decoder layer: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: Phi4MMConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Phi4MMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Phi4MMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Phi4MMAttention(config, layer_idx=layer_idx)
        self.mlp = Phi4MMMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata, self.layer_idx)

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
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + hidden_states


class Phi4MMModel(nn.Module):
    """Phi-4-multimodal text backbone.

    >>> PARALLELISM: SP during prefill (chunk after embedding, gather at end) <<<
    """

    def __init__(self, config: Phi4MMConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [Phi4MMDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Phi4MMRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Phi4MMRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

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


class Phi4MMForCausalLM(nn.Module):
    """Phi-4-multimodal text decoder with a tied, column-parallel LM head."""

    def __init__(self, config: Phi4MMConfig):
        super().__init__()
        self.config = config
        self.model = Phi4MMModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP size "
                f"({self.world_size}). Use a TP size that divides it."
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
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Phi-4-multimodal on Neuron does not support inputs_embeds. "
                "Send token IDs or a text prompt."
            )

        positions = positions.to(torch.int32)
        is_prefill = _is_prefill(attn_metadata)
        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill token count ({T}) must be larger than the TP size "
                f"({self.world_size}) and a multiple of it, because prefill shards "
                f"the tokens across the ranks (sequence parallelism). Use prefill "
                f"buckets (num_batched_tokens_buckets) that are multiples of the "
                f"TP size."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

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

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig,
        use_long_rope: bool = False,
    ):
        config = Phi4MMConfig.from_configs(
            hf_config, neuron_config, use_long_rope=use_long_rope
        )
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def weight_mappings(self) -> dict[str, str]:
        """Return the parameter name -> checkpoint key map.

        The LoRA adapter keys (``lora_A`` and ``lora_B``) and the multimodal
        encoder keys (``model.embed_tokens_extend.*``) are not mapped.
        """
        mappings = {}
        for layer_id in range(len(self.model.layers)):
            prefix = f"model.layers.{layer_id}"
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = (
                f"{prefix}.self_attn.qkv_proj.base_layer.weight"
            )
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.base_layer.weight"
            )
            mappings[f"{prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_up_proj.base_layer.weight"
            )
            mappings[f"{prefix}.mlp.up_proj_weight"] = (
                f"{prefix}.mlp.gate_up_proj.base_layer.weight"
            )
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.base_layer.weight"
            )
            mappings[f"{prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        # <-- MODEL-SPECIFIC: Tied embeddings. The checkpoint has no lm_head key.
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # <-- MODEL-SPECIFIC: The pipelined load sets parameters only. Write the
        # RoPE buffer here, because the meta build leaves it without values.
        self.model.rotary_emb.materialize_inv_freq(device)
