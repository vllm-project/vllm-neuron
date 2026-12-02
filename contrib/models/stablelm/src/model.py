# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
StableLM BF16 Implementation
============================

Implementation of StableLM (``StableLmForCausalLM``) for the Neuron backend.
The structure follows the plugin's dense BF16 models
(``vllm_neuron/model/llama3`` and ``vllm_neuron/model/qwen3``): TP sharding of
the heads and of the MLP, and sequence parallelism (SP) in prefill.

Supported parallelism: TP, SP.
Reference checkpoint: stablelm-3b-4e1t (dense, MHA 32Q/32KV, head_dim 80,
SiLU, LayerNorm with bias, partial rotary 0.25, untied lm_head).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    StableLM-specific. Change when porting.

PARTIAL ROTARY LAYOUT:
  HF StableLM rotates the first ``rotary_dim`` (20) channels of each head and
  pairs channel ``i`` with channel ``i + rotary_dim // 2``. The decode kernel
  pairs channel ``c`` with channel ``c + rotary_half``, where ``rotary_half`` is
  ``cos.shape[0]``. The model permutes the Q and K channels of each head at
  load time, so that each HF rotary pair lands on a kernel pair with a
  32-aligned ``rotary_half`` (``kernel_rotary_dim`` 64). The kernel channels
  that do not carry an HF rotary channel get ``cos = 1`` and ``sin = 0``.
  The same permutation applies to Q and K, so ``q . k`` does not change. V and
  o_proj keep the HF layout.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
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
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import StableLmConfig
from .decode_attention import torch_attention_decode

# The kernel RoPE uses a partition start of rotary_half for the second half.
# A multiple of 32 keeps that start aligned.
_KERNEL_ROTARY_HALF_ALIGN = 32

# Per-call limits of the prefill projection kernels. A rank with a larger
# shape (TP 1) calls the kernel on equal chunks:
# - qkv_cte: the QKV kernel takes a fused QKV width of at most 4096.
# - output_projection_cte: the O proj kernel takes at most 17 heads. 16
#   divides 32.
# - mlp CTE: ceil(I / 512) <= 8 PSUM banks, so I <= 4096 for each call.
_QKV_KERNEL_MAX_WIDTH = 4096
_O_PROJ_KERNEL_MAX_HEADS = 16
_MLP_KERNEL_MAX_INTERMEDIATE = 4096
# Keep each column chunk a multiple of the partition size.
_CHUNK_ALIGN = 128


def split_sizes(total: int, max_size: int, align: int = 1) -> list[int]:
    """Split ``total`` into the fewest equal chunks of at most ``max_size``.

    Each chunk is a multiple of ``align``. If no equal split agrees with
    ``align``, the function uses more chunks.

    Example::

        >>> split_sizes(7680, 4096, 128)
        [3840, 3840]
        >>> split_sizes(32, 16)
        [16, 16]
        >>> split_sizes(432, 4096, 128)
        [432]
    """
    if total <= max_size:
        return [total]
    n = -(-total // max_size)
    while n < total and (total % n != 0 or (total // n) % align != 0):
        n += 1
    return [total // n] * n


# =============================================================================
# Section 1: LayerNorm (with bias)
# <-- MODEL-SPECIFIC: StableLM uses nn.LayerNorm (mean subtraction + bias)
# =============================================================================


class StableLmLayerNorm(nn.Module):
    """LayerNorm with a weight and a bias, as HF ``nn.LayerNorm``.

    The norm computes in fp32, as ``LlamaRMSNorm`` does. HF ``nn.LayerNorm``
    on CPU also accumulates a bf16 input in fp32. The residual stream of the
    real model holds large values, and a bf16 mean and variance can lose the
    variance or make it negative. ``test_layer_norm_matches_torch`` checks the
    norm at such values.

    The input can be the fp32 residual stream. The output always has the
    parameter dtype, because the kernels after the norm take bf16.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps
        self.out_dtype = dtype

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(torch.float32)
        mean = hidden_states.mean(-1, keepdim=True)
        centered = hidden_states - mean
        # Two-pass variance. E[x^2] - E[x]^2 cancels for large values.
        variance = centered.pow(2).mean(-1, keepdim=True)
        hidden_states = centered * torch.rsqrt(variance + self.eps)
        hidden_states = hidden_states * self.weight.to(torch.float32) + self.bias.to(
            torch.float32
        )
        return hidden_states.to(self.out_dtype)


# =============================================================================
# Section 2: Partial Rotary Position Embedding
# <-- MODEL-SPECIFIC: partial rotary with a load-time channel permutation
# =============================================================================


def kernel_rotary_dim_for(head_dim: int, rotary_dim: int) -> int:
    """Return the rotary width that the kernels use for one head.

    Full rotary keeps ``head_dim``. Partial rotary uses the smallest width with
    a 32-aligned half that holds ``rotary_dim``. If no such width fits in
    ``head_dim``, the function returns ``head_dim``.

    Example::

        >>> kernel_rotary_dim_for(80, 20)
        64
        >>> kernel_rotary_dim_for(128, 128)
        128
    """
    if rotary_dim >= head_dim:
        return head_dim
    align = 2 * _KERNEL_ROTARY_HALF_ALIGN
    width = -(-rotary_dim // align) * align
    return width if width <= head_dim else head_dim


def rotary_channel_permutation(
    head_dim: int, rotary_dim: int, kernel_rotary_dim: int
) -> torch.Tensor:
    """Return the per-head channel permutation for the kernel RoPE layout.

    ``new[i] = old[perm[i]]``. HF channel ``j`` and ``j + rotary_dim // 2``
    (``j < rotary_dim // 2``) go to kernel channel ``j`` and
    ``j + kernel_rotary_dim // 2``. The non-rotary HF channels fill the other
    positions in their original order.

    Example::

        >>> rotary_channel_permutation(8, 4, 8).tolist()
        [0, 1, 4, 5, 2, 3, 6, 7]
        >>> rotary_channel_permutation(4, 4, 4).tolist()
        [0, 1, 2, 3]
    """
    if rotary_dim % 2 or kernel_rotary_dim % 2:
        raise ValueError(
            f"Rotary dimensions must be even, but rotary_dim={rotary_dim} and "
            f"kernel_rotary_dim={kernel_rotary_dim}."
        )
    if not (rotary_dim <= kernel_rotary_dim <= head_dim):
        raise ValueError(
            f"kernel_rotary_dim={kernel_rotary_dim} must be between "
            f"rotary_dim={rotary_dim} and head_dim={head_dim}."
        )
    r_half = rotary_dim // 2
    k_half = kernel_rotary_dim // 2
    perm = [-1] * head_dim
    for j in range(r_half):
        perm[j] = j
        perm[k_half + j] = r_half + j
    passthrough = iter(range(rotary_dim, head_dim))
    for i in range(head_dim):
        if perm[i] == -1:
            perm[i] = next(passthrough)
    # Set the device explicitly. The runner builds the model under
    # torch.device("meta"), and a meta index on a CPU weight gives
    # uninitialized values with no error.
    return torch.tensor(perm, dtype=torch.long, device="cpu")


def permuted_qk_weight_loader(
    base_loader: SafetensorsWeightLoader,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    perm: torch.Tensor,
) -> SafetensorsWeightLoader:
    """Wrap a fused QKV loader and permute the Q and K channels of each head.

    The base loader returns ``[hidden, (nq + 2 * nkv) * head_dim]``. The V
    columns do not change.

    Example::

        >>> loader = permuted_qk_weight_loader(base, 2, 2, 80, perm)
    """
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if perm.is_meta:
        raise ValueError(
            "The rotary channel permutation is on the meta device. Make the "
            "permutation on the CPU, because a meta index gives wrong weights."
        )

    def transform(slices, rank: int) -> torch.Tensor:
        w = base_loader.load(slices, rank)
        if w.is_meta:
            raise RuntimeError(
                "The base QKV loader gave a meta tensor. Load the checkpoint "
                "tensors on a real device before the permutation."
            )
        perm_w = perm.to(w.device)
        hidden = w.shape[0]
        q = w[:, :q_size].reshape(hidden, num_q_heads, head_dim)[:, :, perm_w]
        k = w[:, q_size : q_size + kv_size].reshape(hidden, num_kv_heads, head_dim)[
            :, :, perm_w
        ]
        v = w[:, q_size + kv_size :]
        return torch.cat(
            [q.reshape(hidden, q_size), k.reshape(hidden, kv_size), v], dim=1
        )

    return SafetensorsWeightLoader(transform=transform)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to the first ``2 * cos.shape[-1]`` channels of q and k.

    The tensors use the permuted kernel layout. This is the same operation as
    the decode kernel RoPE with ``rope_contiguous_layout=True``.

    Args:
        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        cos, sin: [T, kernel_rotary_dim // 2]

    Example::

        >>> q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)
    """
    rot = 2 * cos.shape[-1]
    cos_full = torch.cat((cos, cos), dim=-1).unsqueeze(0)  # [1, T, rot]
    sin_full = torch.cat((sin, sin), dim=-1).unsqueeze(0)

    def _apply(x):
        x_rot, x_pass = x[..., :rot], x[..., rot:]
        x_rot = x_rot * cos_full + _rotate_half(x_rot) * sin_full
        return torch.cat((x_rot, x_pass), dim=-1)

    return _apply(q), _apply(k)


class StableLmRotaryEmbedding(nn.Module):
    """Partial RoPE (default type) in the kernel layout.

    <-- MODEL-SPECIFIC: inv_freq covers ``rotary_dim`` channels, as in HF
    ``compute_default_rope_parameters`` with ``partial_rotary_factor``.
    """

    def __init__(self, config: StableLmConfig, kernel_rotary_dim: int):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.rotary_dim = config.rotary_dim
        self.kernel_rotary_dim = kernel_rotary_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin for the given positions.

        Returns:
            cos, sin: both of shape [T, kernel_rotary_dim // 2]. The columns
            after ``rotary_dim // 2`` hold cos = 1 and sin = 0.
        """
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
                / self.rotary_dim
            )
        )  # [rotary_dim / 2]
        freqs = position_ids[:, None].float() * inv_freq[None, :]  # [T, r/2]
        cos = freqs.cos()
        sin = freqs.sin()
        pad = self.kernel_rotary_dim // 2 - cos.shape[-1]
        if pad > 0:
            cos = F.pad(cos, (0, pad), value=1.0)
            sin = F.pad(sin, (0, pad), value=0.0)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


def tp_partial_sum(tp_group, partial: torch.Tensor, is_prefill: bool) -> torch.Tensor:
    """Sum the TP partial outputs of a row-parallel projection in fp32.

    Each rank holds a bf16 partial sum. A bf16 collective rounds after each
    addition, and that rounding grows with the TP size. This function sums in
    fp32 and keeps the fp32 result. The decoder layer adds it to the fp32
    residual stream with no bf16 rounding. At TP 1 no collective runs.

    >>> PARALLELISM: Prefill reduce-scatters to the SP layout. Decode
    all-reduces. <<<

    Args:
        tp_group: The TP group coordinator.
        partial: The partial output of this rank, ``[T, H]``.
        is_prefill: True for a reduce-scatter on dim 0, False for an all-reduce.

    Returns:
        The summed output in fp32.

    Example:
        >>> out = tp_partial_sum(get_tp_group(), partial, is_prefill=False)
    """
    summed = partial.to(torch.float32)
    if is_prefill:
        summed = tp_group.reduce_scatter(summed, dim=0)
    else:
        tp_group.all_reduce(summed)
    return summed


# =============================================================================
# Section 3: Attention
# =============================================================================


class StableLmAttention(nn.Module):
    """Multi-head attention with TP head sharding and partial rotary.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused decode kernel (QKV, RoPE, attention, O proj) with TP
      all-reduce. A rank can hold more than one KV head (32 at TP 1). The model
      passes the shared 2D block table, and ``NF.attention_decode`` builds the
      per-head table of the kernel from it, as for the plugin's Qwen3 model.

    <-- MODEL-SPECIFIC:
    - No QKV bias, no o_proj bias, no QK norm, no sinks, no sliding window
    - Partial rotary in the permuted kernel layout (see the module docstring)

    Prefill calls the QKV kernel on column chunks of at most 4096, and the
    o_proj kernel on groups of at most 16 heads. TP 1 uses 2 calls of each.
    Segmented prefill uses NF.flash_attention with a prior from the paged
    cache.
    """

    def __init__(self, config: StableLmConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.rotary_dim = config.rotary_dim
        self.kernel_rotary_dim = kernel_rotary_dim_for(self.head_dim, self.rotary_dim)

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not "
                f"divisible by the TP size ({self.world_size}). Use a TP size "
                f"that divides the head count."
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

        # Prefill kernel chunks. TP 1 gives 2 QKV column chunks of 3840 and
        # 2 O-proj head groups of 16. TP 2 and above give one chunk of each.
        self.qkv_chunk_sizes = split_sizes(
            qkv_size, _QKV_KERNEL_MAX_WIDTH, _CHUNK_ALIGN
        )
        self.o_proj_head_chunks = split_sizes(
            self.num_attention_heads_per_rank, _O_PROJ_KERNEL_MAX_HEADS
        )

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the weight loaders.

        >>> PARALLELISM: Weight loaders handle TP sharding of checkpoint tensors.
        <-- MODEL-SPECIFIC: Separate Q, K, V weights (no bias). The Q and K
        channels get the rotary permutation.
        """
        base_qkv_loader = fused_qkv_weight_loader(
            q_size=self.q_size,
            kv_size=self.kv_size,
            shard_dim=1,
            num_shards=self.world_size,
            is_storage_transposed=True,
            num_kv_replicas=self.num_kv_replicas,
        )
        perm = rotary_channel_permutation(
            self.head_dim, self.rotary_dim, self.kernel_rotary_dim
        )
        set_weight_loader(
            self.qkv_proj_weight,
            permuted_qk_weight_loader(
                base_qkv_loader,
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                perm,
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
        """Send the call to the prefill path or the decode path."""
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

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: QKV proj -> partial RoPE -> cache write -> attention -> O proj."""
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection (NKI qkv_proj, column chunks) -------------
        qkv = self._qkv_proj_prefill(hidden_states)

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

        # -- Step 2: Partial RoPE (kernel layout) ------------------------------
        cos, sin = position_embeddings
        q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

        # -- Step 3: Update KV Cache -----------------------------------------
        # >>> PARALLELISM: Cache is per-rank (TP sharded KV heads) <<<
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

        # -- Step 4: Attention (NKI attention_cte) -----------------------------
        # Segmented prefill (chunked prefill metadata) reads the earlier tokens
        # of the sequence from the paged cache as a prefix prior, and passes it
        # to NF.flash_attention. The model does not call NF.segmented_attention,
        # whose NKI kernel no test of this folder runs at head_dim 80.
        prior = None
        if kv_segment_size:
            prior = self._gather_prior_kv(block_table, cached_seq_len, block_size)

        k = k.repeat_interleave(self.num_key_value_groups, dim=0)
        v = v.repeat_interleave(self.num_key_value_groups, dim=0)
        k_prior, v_prior, prior_used_len = prior if prior is not None else (None,) * 3

        attn_output = NF.flash_attention(
            q.transpose(1, 2),  # [Nh, Dh, T]
            k.transpose(1, 2),  # [Nh, Dh, T]
            v,  # [Nh, T, Dh]
            scale=self.scaling,
            k_prior=k_prior,  # [Nh, Dh, S_prior]
            v_prior=v_prior,  # [Nh, S_prior, Dh]
            prior_used_len=prior_used_len,
            tp_q=False,
            tp_out=True,
        )  # [Nh, Dh, T]

        # -- Step 5: Output Projection (NKI o_proj, head chunks) --------------
        attn_output = self._o_proj_prefill(attn_output)  # [T, H]

        # >>> PARALLELISM: Reduce-scatter (fp32) to return to SP layout <<<
        if self.world_size > 1:
            attn_output = tp_partial_sum(self.tp_group, attn_output, is_prefill=True)

        return attn_output.contiguous()

    def _qkv_proj_prefill(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``[T, H]`` to ``[T, q + 2 * kv]`` with NF.qkv_proj on column chunks.

        Each output column depends on one weight column only, so the
        concatenation of the chunks is exact.
        """
        hidden = hidden_states.unsqueeze(0)  # [1, T, H]
        weights = [
            chunk.contiguous()
            for chunk in torch.split(self.qkv_proj_weight, self.qkv_chunk_sizes, dim=1)
        ]
        outputs = [
            NF.qkv_proj(hidden=hidden, qkv_weights=w, bias=None) for w in weights
        ]
        qkv = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return qkv.squeeze(0)

    def _gather_prior_kv(
        self,
        block_table: torch.Tensor,
        cached_seq_len: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the prefix prior of one sequence from the paged cache.

        The prior holds each block of the block table, in sequence order. The
        flash kernel attends to the first ``cached_seq_len`` prior positions
        only. The function sets the other positions to zero, because an unused
        cache block can hold any value (0 * NaN = NaN).

        Returns:
            (k_prior [Nh, Dh, S_prior], v_prior [Nh, S_prior, Dh],
            prior_used_len [1] fp32), with ``S_prior = num_blocks * block_size``.
        """
        if block_table.shape[0] != 1:
            raise ValueError(
                f"Segmented prefill got a block table for {block_table.shape[0]} "
                f"sequences. StableLM prefill supports one sequence in each step. "
                f"Set --max-num-seqs 1 or disable chunked prefill."
            )
        nkh = self.num_key_value_heads_per_rank
        # The runner gives -1 for each unused entry. Read block 0 there; the
        # mask below removes it.
        blocks = block_table[0].clamp(min=0).to(torch.long)
        s_prior = blocks.shape[0] * block_size

        # [num_blocks, nkh, block_size, Dh] -> [nkh, S_prior, Dh]
        k_prior = (
            self.k_cache[blocks].transpose(0, 1).reshape(nkh, s_prior, self.head_dim)
        )
        v_prior = (
            self.v_cache[blocks].transpose(0, 1).reshape(nkh, s_prior, self.head_dim)
        )

        used_len = cached_seq_len.reshape(1).to(torch.int32)
        unused = (
            torch.arange(s_prior, dtype=torch.int32, device=k_prior.device) >= used_len
        ).view(1, s_prior, 1)
        k_prior = k_prior.masked_fill(unused, 0.0)
        v_prior = v_prior.masked_fill(unused, 0.0)

        k_prior = k_prior.repeat_interleave(self.num_key_value_groups, dim=0)
        v_prior = v_prior.repeat_interleave(self.num_key_value_groups, dim=0)
        # attention_cte loads prior_used_len into an fp32 tile.
        return (
            k_prior.transpose(1, 2).to(self.dtype),
            v_prior.to(self.dtype),
            used_len.to(torch.float32),
        )

    def _o_proj_prefill(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Project ``[Nh, Dh, T]`` to ``[T, H]`` with NF.o_proj on head chunks.

        Head chunk ``[h0, h1)`` uses the weight rows ``[h0 * Dh, h1 * Dh)``.
        The function sums the partial outputs in fp32.
        """
        active = attn_output.unsqueeze(0)  # [1, Nh, Dh, T]
        actives = torch.split(active, self.o_proj_head_chunks, dim=1)
        weights = torch.split(
            self.o_proj_weight,
            [n * self.head_dim for n in self.o_proj_head_chunks],
            dim=0,
        )
        if len(weights) == 1:
            return NF.o_proj(active, self.o_proj_weight, None).squeeze(0)
        output = None
        for a, w in zip(actives, weights):
            part = NF.o_proj(a.contiguous(), w, None).squeeze(0).to(torch.float32)
            output = part if output is None else output + part
        return output

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
    ):
        """Decode: fused decode kernel (QKV + partial RoPE + attention + O proj).

        When the NKI kernel cannot run (CPU mode, or NKI kernels disabled), the
        same inputs go to ``torch_attention_decode`` (``decode_attention.py``),
        because the torch fallback of ``NF.attention_decode`` does not take the
        partial-rotary ``cos``/``sin`` of this model.

        >>> PARALLELISM: The kernel uses the TP-sharded weights. <<<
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
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        # [T, kernel_rotary_dim / 2] -> [rotary_half, B, S]. The kernel rotates
        # the first 2 * rotary_half channels only (partial rotary).
        cos, sin = position_embeddings
        rotary_half = cos.shape[-1]
        cos_kernel = (
            cos.view(B, S_decode, rotary_half).permute(2, 0, 1).contiguous()
        ).to(self.dtype)
        sin_kernel = (
            sin.view(B, S_decode, rotary_half).permute(2, 0, 1).contiguous()
        ).to(self.dtype)

        # The GQA decode pattern of the plugin's Qwen3 model: an explicit prior
        # mask, no in-kernel cache update, and a scatter of the new K/V after
        # the kernel. The mask is built for the KV heads of the cache, because
        # the kernel folds them into the batch.
        S_ctx = block_table.shape[-1] * block_size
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

        # The 4D cache [num_blocks, nkh, block_size, d_head] with vLLM's shared
        # 2D block table. NF.attention_decode builds the per-head table of the
        # kernel from it. The kernel reads -1 as an inactive block only in an
        # int32 table.
        active_blocks_table = block_table.to(torch.int32)

        if _can_use_attention_block_kernel(X, self.v_cache, active_blocks_table):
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
                active_blocks_table=active_blocks_table,
                K_cache=self.k_cache,
                V_cache=self.v_cache,
                attention_mask=attention_mask,
                softmax_scale=self.scaling,
                sink=None,
                update_cache=False,
                W_out=self.o_proj_weight,
                bias_out=None,
                transposed_out=False,
                out_in_sb=False,
            )
        else:
            output, K_new, V_new = torch_attention_decode(
                X=X,
                W_qkv=self.qkv_proj_weight,
                cos=cos_kernel,
                sin=sin_kernel,
                active_blocks_table=active_blocks_table,
                K_cache=self.k_cache,
                V_cache=self.v_cache,
                attention_mask=attention_mask,
                softmax_scale=self.scaling,
                W_out=self.o_proj_weight,
            )

        # The kernel gives K_new as [d_head, B, nkh, S]. The torch path gives
        # [d_head, B * nkh, S] in the same order. scatter_new_kv needs the 4D
        # form, and it maps padding slots (-1) to the null block.
        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            K_new.reshape(self.head_dim, B, nkh, S_decode),
            V_new.reshape(B, nkh, S_decode, self.head_dim),
            slot_mapping,
            block_size,
            nkh,
            self.head_dim,
        )

        # >>> PARALLELISM: TP all-reduce (fp32) after the decode kernel <<<
        if self.world_size > 1:
            output = tp_partial_sum(self.tp_group, output, is_prefill=False)

        return output


# =============================================================================
# Section 4: MLP (Dense SwiGLU)
# =============================================================================


class StableLmMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather before, reduce-scatter after (SP)
    - Decode: all-reduce after

    <-- MODEL-SPECIFIC: down(silu(gate(x)) * up(x)), no bias.

    Prefill splits the intermediate dimension into chunks that the CTE kernel
    accepts (TP 1: 2 chunks of 3456). SiLU and the gate product act on each
    intermediate channel, so each chunk gives an exact partial of the down
    projection. The partials sum in fp32. Decode uses one TKG call, because
    TKG tiles the intermediate dimension itself.
    """

    def __init__(self, config: StableLmConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx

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
        self.intermediate_chunk_sizes = split_sizes(
            self.intermediate_size_per_rank, _MLP_KERNEL_MAX_INTERMEDIATE, _CHUNK_ALIGN
        )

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
        # >>> PARALLELISM: All-gather from SP for the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        chunks = (
            self.intermediate_chunk_sizes
            if is_prefill
            else [self.intermediate_size_per_rank]
        )
        gates = torch.split(self.gate_proj_weight, chunks, dim=1)
        ups = torch.split(self.up_proj_weight, chunks, dim=1)
        downs = torch.split(self.down_proj_weight, chunks, dim=0)
        if len(chunks) > 1:
            gates = [g.contiguous() for g in gates]
            ups = [u.contiguous() for u in ups]
        if len(chunks) == 1:
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
            )
        else:
            output = None
            for g, u, d in zip(gates, ups, downs):
                part = NF.mlp(hidden_states, g, u, d).to(torch.float32)
                output = part if output is None else output + part

        # >>> PARALLELISM: Combine TP shards in fp32 <<<
        if self.world_size > 1:
            output = tp_partial_sum(self.tp_group, output, is_prefill)

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class StableLmDecoderLayer(nn.Module):
    """Single transformer decoder layer (sequential residual).

    hidden -> LayerNorm -> Attention -> residual -> LayerNorm -> MLP -> residual
    """

    def __init__(self, config: StableLmConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = StableLmLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = StableLmLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.self_attn = StableLmAttention(config, layer_idx=layer_idx)
        self.mlp = StableLmMLP(config, layer_idx=layer_idx)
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

        # Keep the residual stream in fp32. HF bf16 rounds the stream after
        # each addition; this implementation adds the fp32 sum of the
        # projection outputs instead (see tp_partial_sum). The norms give bf16
        # to the kernels.
        residual = hidden_states.to(torch.float32)
        hidden_states = self.input_layernorm(residual)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        residual = residual + hidden_states.to(torch.float32)

        hidden_states = self.post_attention_layernorm(residual)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states.to(torch.float32)

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class StableLmModel(nn.Module):
    """StableLM transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) during prefill <<<
    """

    def __init__(self, config: StableLmConfig):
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
            [
                StableLmDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = StableLmLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.rotary_emb = StableLmRotaryEmbedding(
            config, kernel_rotary_dim_for(config.head_dim, config.rotary_dim)
        )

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

        # >>> PARALLELISM: SP - all-gather to reconstruct the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class StableLmForCausalLM(nn.Module):
    """StableLM model with an untied, column-parallel LM head."""

    def __init__(self, config: StableLmConfig):
        super().__init__()
        self.config = config
        self.model = StableLmModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by the TP "
                f"size ({self.world_size}). Use a TP size that divides it."
            )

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
                "StableLM on Neuron does not support inputs_embeds. Give input_ids."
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
                f"Prefill length ({T}) is not valid for SP with world_size "
                f"({self.world_size}). Use a prefill bucket that is larger than "
                f"world_size and divisible by it."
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

        # >>> PARALLELISM: Gather sharded logits for logprobs <<<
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
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = StableLmConfig.from_configs(hf_config, neuron_config)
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
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. Call "
                    f"bind_kv_cache with a cache for each layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Return the parameter -> HF checkpoint key mappings.

        A parameter that is not in the result loads from the key with its own
        name (for example ``model.layers.0.input_layernorm.bias``).

        Example::

            >>> StableLmForCausalLM.checkpoint_mappings(1)[
            ...     "model.layers.0.mlp.up_proj_weight"]
            'model.layers.0.mlp.up_proj.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            prefix = f"model.layers.{layer_id}"
            mappings[f"{prefix}.self_attn.qkv_proj_weight"] = [
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"{prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{prefix}.mlp.{proj}_weight"] = f"{prefix}.mlp.{proj}.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights from the checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
        """
        mappings = self.checkpoint_mappings(len(self.model.layers))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        result = self.load_state_dict(rank_sharded, strict=False, assign=True)
        param_names = {name for name, _ in self.named_parameters()}
        missing = [name for name in result.missing_keys if name in param_names]
        if missing:
            raise RuntimeError(
                f"The checkpoint does not supply {len(missing)} parameters, for "
                f"example {missing[:4]}. Use a complete StableLM checkpoint."
            )
