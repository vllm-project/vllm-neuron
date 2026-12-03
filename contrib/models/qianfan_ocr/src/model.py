# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qianfan-OCR text decoder (BF16) for vLLM Neuron.

This module implements the text generation path of Qianfan-OCR: the Qwen3
text decoder and the LM head. The InternViT vision tower and the
pixel-shuffle projector of the checkpoint are not implemented, so the model
serves text prompts only.

The text decoder is a dense Qwen3 stack: GQA without bias, a per-head RMSNorm
on Q and K before RoPE, a SiLU gated MLP, RMSNorm and the default 1D RoPE
(``rope_theta`` 5e6). The LM head is separate from the embedding.

The RMSNorm, the RoPE, the attention, the MLP, the decoder layer and the
backbone are adapted from ``vllm_neuron/model/qwen3/model.py`` at vLLM Neuron
0.32.0.1.3.0. The differences are the checkpoint prefix
(``language_model.model``), the BF16 KV cache only (no FP8 K/V scales), no
Eagle3 and no prompt embeddings, and the LM head: the vocabulary (153,678 ids)
does not divide by the TP degree, so each rank holds the same padded number of
vocabulary columns, and the forward masks the pad columns.

Compute paths (the shared kernels of ``vllm_neuron.functional``):

- Prefill: ``NF.qkv_proj`` (fused QKV projection with the QK RMSNorm and RoPE),
  ``NF.flash_attention`` (or ``NF.segmented_attention`` for a segmented
  prefill), ``NF.o_proj`` and ``NF.mlp``.
- Decode: ``NF.attention_decode`` (QKV projection, QK RMSNorm, RoPE,
  attention over the paged KV cache and the O projection in one kernel), the
  KV cache write, and ``NF.mlp``.

Parallelism: tensor parallelism (TP) over the heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism (SP) of the prefill
residual stream.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Qianfan-OCR-specific.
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
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import QianfanOCRTextConfig

# <-- MODEL-SPECIFIC: the checkpoint prefixes of the text decoder and the LM head.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
# The checkpoint tensors that this model does not read: the InternViT tower
# and the projector.
HF_VISION_PREFIXES = ("vision_model.", "mlp1.")


# ---------------------------------------------------------------------------
# Section 1: TP layout
# ---------------------------------------------------------------------------


def tp_head_layout(
    num_attention_heads: int, num_key_value_heads: int, tp_size: int
) -> tuple[int, int, int]:
    """Return the per-rank head layout at a TP degree, or raise.

    Each rank holds ``num_attention_heads / tp_size`` Q heads. With fewer KV
    heads than ranks, each rank holds one KV head and a group of
    ``tp_size / num_key_value_heads`` ranks shares it.

    Returns:
        ``(q_heads_per_rank, kv_heads_per_rank, num_kv_replicas)``.

    Raises:
        ValueError: If the TP degree does not divide the Q heads, or does not
            divide (or is not a multiple of) the KV heads.

    Example:
        >>> tp_head_layout(32, 8, 8)
        (4, 1, 1)
        >>> tp_head_layout(32, 8, 16)
        (2, 1, 2)
    """
    if num_attention_heads % tp_size != 0:
        raise ValueError(
            f"Attention head count {num_attention_heads} does not divide by the "
            f"TP degree {tp_size}. Use a TP degree that divides "
            f"{num_attention_heads}."
        )
    if tp_size >= num_key_value_heads:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(
                f"TP degree {tp_size} is not a multiple of the KV head count "
                f"{num_key_value_heads}. Use a TP degree that divides "
                f"{num_key_value_heads} or is a multiple of it."
            )
        return num_attention_heads // tp_size, 1, tp_size // num_key_value_heads
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"KV head count {num_key_value_heads} does not divide by the TP "
            f"degree {tp_size}. Use a TP degree that divides {num_key_value_heads}."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size, 1


def padded_vocab_layout(vocab_size: int, tp_size: int) -> tuple[int, int]:
    """Return ``(vocab_per_rank, padded_vocab_size)`` of the LM head.

    Each rank holds ``ceil(vocab_size / tp_size)`` vocabulary columns. The
    columns past ``vocab_size`` on the last rank are padding.

    Example:
        >>> padded_vocab_layout(153678, 8)
        (19210, 153680)
    """
    per_rank = math.ceil(vocab_size / tp_size)
    return per_rank, per_rank * tp_size


def _is_prefill(attn_metadata) -> bool:
    first_layer_name = "layers.0.self_attn"
    max_query_len = attn_metadata[first_layer_name]["max_query_len"]
    decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
    return max_query_len > decode_token_threshold


# ---------------------------------------------------------------------------
# Section 2: RMSNorm and RoPE
# ---------------------------------------------------------------------------


class QianfanOCRRMSNorm(nn.Module):
    """RMSNorm of the Qwen3 text decoder.

    HF ``Qwen3RMSNorm`` normalizes in FP32, casts the result to the input
    dtype, then multiplies by the weight.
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


class QianfanOCRRotaryEmbedding(nn.Module):
    """The default 1D RoPE (``rotate_half``) with ``rope_theta``.

    The forward returns ``(cos, sin)``, each ``[T, head_dim]`` in the HF
    ``cat(freqs, freqs)`` layout.
    """

    def __init__(self, config: QianfanOCRTextConfig):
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


# ---------------------------------------------------------------------------
# Section 3: Attention
# ---------------------------------------------------------------------------
# GQA with a per-head RMSNorm on Q and K before RoPE. 32 Q heads and 8 KV
# heads. No attention bias, no sinks, no sliding window.


class QianfanOCRAttention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    Adapted from ``Qwen3Attention`` in ``vllm_neuron/model/qwen3/model.py``.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather → QKV → norm → RoPE → attn → O proj → reduce-scatter
    - Decode: fused decode kernel → all-reduce
    """

    def __init__(self, config: QianfanOCRTextConfig, layer_idx: int):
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

        # >>> PARALLELISM: Head sharding <<<
        (
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        ) = tp_head_layout(
            self.num_attention_heads, self.num_key_value_heads, self.world_size
        )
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

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim, not hidden_size)
        self.q_norm = QianfanOCRRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = QianfanOCRRMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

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

    # ── Forward dispatch ──────────────────────────────────────────────────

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

    # ── Prefill path ──────────────────────────────────────────────────────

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

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 2: Update the KV cache. paged_slot_indices sends a padding slot
        # (-1) to the null block, so a padding token cannot overwrite a block.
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

        # Step 3: Attention. A segmented prefill (kv_segment_size set) reads
        # the earlier segments of the prompt from the paged cache. A one-step
        # prefill attends over the current tokens only; the factory rejects a
        # chunked prefill without segmented prefill.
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
        attn_metadata: object,
    ):
        """>>> PARALLELISM: Fused decode kernel with TP. <<<
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True.
        No sinks, no sliding window.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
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

        decode_kwargs = dict(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            # The input RMSNorm runs in the decoder layer, not in the kernel.
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            # vLLM's shared 2D block table. For nkh > 1, attention_decode
            # builds the kernel's per-head table from it.
            active_blocks_table=block_table.to(torch.int32),
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # GQA (nkh > 1, a TP degree below the 8 KV heads) keeps the 4D cache.
        if nkh > 1:
            output, K_new, V_new = NF.attention_decode(
                K_cache=self.k_cache, V_cache=self.v_cache, **decode_kwargs
            )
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
            # nkh == 1 (TP >= the KV heads): squeeze the head axis for the
            # kernel's 3D [num_blocks, block_len, d_head] cache.
            k_cache = (
                self.k_cache.squeeze(1) if self.k_cache.dim() == 4 else self.k_cache
            )
            v_cache = (
                self.v_cache.squeeze(1) if self.v_cache.dim() == 4 else self.v_cache
            )
            output, K_new, V_new = NF.attention_decode(
                K_cache=k_cache, V_cache=v_cache, **decode_kwargs
            )
            self._write_decode_kv(K_new, V_new, slot_mapping, block_size, B, S_decode)

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output

    def _write_decode_kv(
        self,
        K_new: torch.Tensor,
        V_new: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
        B: int,
        S_decode: int,
    ) -> None:
        """Write the new K/V of a decode step (one KV head per rank) to the cache.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block.
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        num_tokens = slot_mapping.shape[0]

        k_new = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S_decode, self.head_dim)
            .transpose(0, 1)
            .reshape(nkh, B * S_decode, self.head_dim)
        )
        k_new_flat = k_new.reshape(-1, self.head_dim)
        v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)

        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=slot_mapping.device
        ).repeat_interleave(num_tokens)
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_new_flat.to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_new_flat.to(self.v_cache.dtype),
        )


# ---------------------------------------------------------------------------
# Section 4: MLP
# ---------------------------------------------------------------------------


class QianfanOCRMLP(nn.Module):
    """Dense SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with TP sharding.

    Adapted from ``Qwen3MLP`` in ``vllm_neuron/model/qwen3/model.py``.

    >>> PARALLELISM: TP <<<
    - gate_proj, up_proj: hidden → intermediate/TP per rank
    - down_proj: intermediate/TP → hidden per rank
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce
    """

    def __init__(self, config: QianfanOCRTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"MLP intermediate size {config.intermediate_size} does not divide "
                f"by the TP degree {self.world_size}. Use a TP degree that divides it."
            )
        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        def weight(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(rows, cols, dtype=config.torch_dtype))

        self.gate_proj_weight = weight(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.up_proj_weight = weight(
            config.hidden_size, self.intermediate_size_per_rank
        )
        self.down_proj_weight = weight(
            self.intermediate_size_per_rank, config.hidden_size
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
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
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


# ---------------------------------------------------------------------------
# Section 5: Decoder layer and backbone
# ---------------------------------------------------------------------------


class QianfanOCRDecoderLayer(nn.Module):
    """Pre-norm decoder layer: RMSNorm → attention → residual → RMSNorm → MLP → residual."""

    def __init__(self, config: QianfanOCRTextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = QianfanOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = QianfanOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = QianfanOCRAttention(config, layer_idx=layer_idx)
        self.mlp = QianfanOCRMLP(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), is_prefill=is_prefill
        )
        return residual + hidden_states


class QianfanOCRTextModel(nn.Module):
    """Qianfan-OCR text backbone: vocab-sharded embedding, decoder layers, final norm.

    Adapted from ``Qwen3Model`` in ``vllm_neuron/model/qwen3/model.py``. The
    prefill residual stream is sequence parallel: it needs
    ``T % world_size == 0`` and ``T > world_size``. Decode keeps every token
    on every rank.
    """

    def __init__(self, config: QianfanOCRTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding. The vocabulary does not
        # divide by the TP degree, so the loader zero-pads the last shard. <<<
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
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        self.layers = nn.ModuleList(
            [
                QianfanOCRDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = QianfanOCRRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = QianfanOCRRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters the prefill
        # tokens to the SP shards <<<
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

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ---------------------------------------------------------------------------
# Section 6: Weight mappings
# ---------------------------------------------------------------------------


def build_text_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
    """Map each text parameter name to its checkpoint key or keys.

    The vision tower (``vision_model.*``) and projector (``mlp1.*``) tensors
    of the checkpoint are not mapped, so the load skips them.

    Example:
        >>> m = build_text_weight_mappings(1)
        >>> m["language_model.layers.0.self_attn.q_norm.weight"]
        'language_model.model.layers.0.self_attn.q_norm.weight'
    """
    hf = HF_TEXT_PREFIX
    mappings: dict[str, str | list[str]] = {
        "language_model.embed_tokens.weight": f"{hf}.embed_tokens.weight",
        "language_model.norm.weight": f"{hf}.norm.weight",
        "lm_head.weight": HF_LM_HEAD_KEY,
    }
    for layer_id in range(num_layers):
        ours = f"language_model.layers.{layer_id}"
        ckpt = f"{hf}.layers.{layer_id}"
        # <-- MODEL-SPECIFIC: Separate Q, K, V → fused QKV
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{ckpt}.self_attn.q_proj.weight",
            f"{ckpt}.self_attn.k_proj.weight",
            f"{ckpt}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{ckpt}.self_attn.o_proj.weight"
        mappings[f"{ours}.self_attn.q_norm.weight"] = f"{ckpt}.self_attn.q_norm.weight"
        mappings[f"{ours}.self_attn.k_norm.weight"] = f"{ckpt}.self_attn.k_norm.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{ckpt}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{ckpt}.post_attention_layernorm.weight"
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{ours}.mlp.{proj}_weight"] = f"{ckpt}.mlp.{proj}.weight"
    return mappings


# ---------------------------------------------------------------------------
# Section 7: Top-level model (text decoder, LM head and sampler)
# ---------------------------------------------------------------------------


class QianfanOCRForCausalLM(nn.Module):
    """Qianfan-OCR text generation: the text decoder, the LM head and the sampler."""

    def __init__(self, config: QianfanOCRTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.language_model = QianfanOCRTextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Padded column-parallel LM head <<<
        # The vocabulary does not divide by the TP degree. Give each rank the
        # same width; the loader zero-pads the last shard, and the forward
        # masks the pad columns.
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank, self.padded_vocab_size = padded_vocab_layout(
            config.vocab_size, self.world_size
        )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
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
    ) -> "QianfanOCRForCausalLM":
        """Build the model from an HF config and a NeuronConfig."""
        return cls(QianfanOCRTextConfig.from_configs(hf_config, neuron_config))

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Compile the decode graph at ``-O3``; keep the base args otherwise.

        The runner calls this policy only when the caller does not set an
        optimization level.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

    def _mask_vocab_padding(self, logits: torch.Tensor) -> torch.Tensor:
        """Set the logits of the pad vocabulary columns to -inf.

        The rank offset comes from the on-device rank tensor, so all ranks
        trace one graph.
        """
        if self.padded_vocab_size == self.vocab_size:
            return logits
        if logits.shape[-1] == self.padded_vocab_size:
            global_col = torch.arange(
                self.padded_vocab_size, device=logits.device, dtype=torch.int32
            )
        else:
            # Sharded logits: [tokens, vocab_size_per_rank] on each rank.
            global_col = (
                torch.arange(
                    self.vocab_size_per_rank, device=logits.device, dtype=torch.int32
                )
                + self.tp_group.rank_in_group_tensor.to(torch.int32)
                * self.vocab_size_per_rank
            )
        return logits.masked_fill(global_col >= self.vocab_size, float("-inf"))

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
        is_prefill = _is_prefill(attn_metadata)

        # >>> PARALLELISM: SP splits the prefill tokens evenly over the ranks <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prefill length {T} must be larger than and divisible by the TP "
                f"degree {self.world_size} for sequence parallelism."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self._mask_vocab_padding(self.lm_head(hidden_states_for_logits))

        if self.on_device_sampling_config is None:
            return logits[:, : self.vocab_size]

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)[
                :, : self.vocab_size
            ]

        if logit_mask is not None and logit_mask.shape[-1] == self.vocab_size:
            logit_mask = torch.nn.functional.pad(
                logit_mask, (0, self.padded_vocab_size - self.vocab_size), value=False
            )
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank head counts <<<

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
                    f"KV cache for layer {layer_name} is not initialized. Call "
                    "bind_kv_cache() with every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ───────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the TP-sharded text weights of this rank.

        Every text parameter must map to a checkpoint key. The shared loader
        skips a missing key, so without this check a wrong prefix would leave
        weights uninitialized. The vision tensors of the checkpoint are not
        mapped, so the load skips them.
        """
        mappings = build_text_weight_mappings(len(self.language_model.layers))
        unmapped = [n for n, _ in self.named_parameters() if n not in mappings]
        if unmapped:
            raise RuntimeError(
                f"Parameters {unmapped[:4]} have no checkpoint mapping. Add them "
                "to build_text_weight_mappings."
            )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=False
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint has no tensor for {len(result.missing_keys)} text "
                f"parameters, for example {result.missing_keys[:4]}. Supply the "
                "baidu/Qianfan-OCR checkpoint."
            )
        rank_sharded = result.state_dict
        for name, tensor in rank_sharded.items():
            if tensor.dtype != self.config.torch_dtype:
                rank_sharded[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)
