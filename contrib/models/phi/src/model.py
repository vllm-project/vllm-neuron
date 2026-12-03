# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi BF16 Implementation
=======================

Implementation of Phi (for example microsoft/phi-2) for the Neuron backend.
The structure follows the plugin's dense BF16 model
(``vllm_neuron/model/llama3``): TP sharding of the heads and of the MLP, and
sequence parallelism (SP) in prefill.

Phi differs from Llama in these items:

- Parallel residual with one LayerNorm (with bias) in each layer:
  ``h = x + attn(ln(x)) + mlp(ln(x))``.
- Partial RoPE: RoPE rotates the first ``rotary_dim`` channels of each head.
  The loaders permute the Q/K head channels (see ``weight_loaders.py``), so
  that the kernels can use the standard rotate-half pairing over the RoPE
  span (64 channels for phi-2). The decode kernel accepts a RoPE width of 64
  or 128 only, so the span cannot be the full head_dim of 80.
- MHA (32 Q heads, 32 KV heads), head_dim 80.
- Bias on q/k/v, dense, fc1, fc2 and lm_head.
- MLP is not gated: ``fc2(gelu_tanh(fc1(x)))``.

Supported parallelism: TP and SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Phi-specific code.

KERNEL ROUTING (on a Neuron device, not in CPU mode):
  Prefill: NF.qkv_proj -> torch RoPE -> NF.flash_attention or
           NF.segmented_attention -> NF.o_proj; NF.mlp (skip_gate, GELU tanh).
  Decode:  NF.attention_decode (fused QKV, RoPE, attention, output projection,
           in-kernel KV cache update); NF.mlp (skip_gate, GELU tanh).
  When the decode kernel cannot run (CPU mode), decode attention runs in torch
  in ``PhiAttention._forward_decode_torch``.
"""

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import ActFnType, NormType
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from transformers import PretrainedConfig
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import PhiConfig
from .lm_head import BiasShardedColumnParallelLinear
from .weight_loaders import (
    phi_fused_qkv_bias_loader,
    phi_fused_qkv_weight_loader,
    phi_rope_span,
    replicated_row_bias_loader,
    sharded_row_bias_loader,
)


def _is_decode(attn_metadata: dict, layer_idx: int = 0) -> bool:
    layer_name = f"layers.{layer_idx}.self_attn"
    max_query_len = attn_metadata[layer_name]["max_query_len"]
    decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
    return max_query_len <= decode_token_threshold


# =============================================================================
# Section 1: Layer Normalization
# <-- MODEL-SPECIFIC: Phi uses a full LayerNorm with bias (not RMSNorm)
# =============================================================================


class PhiLayerNorm(nn.Module):
    """LayerNorm with bias. The statistics are computed in float32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            hidden_states.float(),
            self.weight.shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        )
        return out.to(hidden_states.dtype)


# =============================================================================
# Section 2: Partial Rotary Position Embedding
# <-- MODEL-SPECIFIC: RoPE on the first rotary_dim channels, in the permuted
# head-channel layout that the weight loaders make
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotate-half RoPE to the first ``cos.shape[-1]`` (permuted) channels.

    The other channels pass through, as in the decode kernel.
    """
    span = cos.shape[-1]
    x_rope, x_pass = x[..., :span], x[..., span:]
    x1 = x_rope[..., : span // 2]
    x2 = x_rope[..., span // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.cat((x_rope * cos + rotated * sin, x_pass), dim=-1)


class PhiPartialRotaryEmbedding(nn.Module):
    """Make cos/sin for partial RoPE in the permuted head-channel layout.

    The tables cover the RoPE span ``S`` (see ``phi_rope_span``). Half-index
    ``j < rotary_dim / 2`` holds the HF frequency ``j``. The other half-indices
    hold frequency 0, which gives ``cos = 1`` and ``sin = 0``, so the
    pass-through channels inside the span do not rotate.
    """

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_span = phi_rope_span(config.head_dim, config.rotary_dim)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, both with the shape [T, S], S = the RoPE span."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
                / self.rotary_dim
            )
        )  # [R/2]
        freqs = position_ids.float()[:, None] * inv_freq[None, :]  # [T, R/2]
        pad = torch.zeros(
            freqs.shape[0],
            (self.rope_span - self.rotary_dim) // 2,
            dtype=freqs.dtype,
            device=device,
        )
        half = torch.cat((freqs, pad), dim=-1)  # [T, S/2]
        emb = torch.cat((half, half), dim=-1)  # [T, S]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class PhiAttention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks.
    - The caller does the TP reduction. The attention returns the partial
      output projection of this rank, without the dense bias, so that the
      parallel residual can combine it with the MLP output in one collective.

    <-- MODEL-SPECIFIC:
    - MHA, bias on q/k/v. The dense bias is added once after the reduction.
    - Partial RoPE in the permuted head-channel layout.
    """

    def __init__(self, config: PhiConfig, layer_idx: int):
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

        if (
            self.num_attention_heads % self.world_size != 0
            or self.num_key_value_heads % self.world_size != 0
        ):
            raise ValueError(
                f"Phi head counts ({self.num_attention_heads} Q, "
                f"{self.num_key_value_heads} KV) do not divide by "
                f"tensor_parallel_size ({self.world_size}). Use a "
                f"tensor_parallel_size that divides the head counts."
            )
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_key_value_heads // self.world_size
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes for TP <<<
        self.q_size = self.num_attention_heads_per_rank * self.head_dim
        self.kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = self.q_size + 2 * self.kv_size
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(1, qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        # <-- MODEL-SPECIFIC: Replicated dense bias. The decoder layer adds it
        # one time after the TP reduction.
        self.o_proj_bias = nn.Parameter(
            torch.empty(1, self.hidden_size, dtype=self.dtype)
        )

        # KV caches bound externally via bind_kv_cache(), each
        # [num_blocks, kv_heads_per_rank, block_size, head_dim].
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the loaders that shard and permute the checkpoint tensors."""
        set_weight_loader(
            self.qkv_proj_weight,
            phi_fused_qkv_weight_loader(
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                self.rotary_dim,
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            phi_fused_qkv_bias_loader(
                self.num_attention_heads_per_rank,
                self.num_key_value_heads_per_rank,
                self.head_dim,
                self.rotary_dim,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(self.o_proj_bias, replicated_row_bias_loader())

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write K and V, each ``[kv_heads_per_rank, T, head_dim]``, into the cache.

        ``paged_slot_indices`` sends a padding slot (-1) to the null block.
        """
        block_indices, position_indices = paged_slot_indices(
            slot_mapping.reshape(-1), block_size, self.k_cache.shape[0]
        )
        nkh, tokens = k.shape[0], k.shape[1]
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(tokens)
        index = (
            block_indices.repeat(nkh),
            head_indices,
            position_indices.repeat(nkh),
        )
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Prefill attention on the full (all-gathered) sequence.

        Return the partial output projection of this rank, [T, H], without
        the dense bias and without the TP reduction.
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # -- Step 1: QKV projection (with bias) -------------------------------
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias,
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

        # -- Step 2: Partial RoPE (permuted layout) ---------------------------
        cos, sin = position_embeddings
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)

        # -- Step 3: Update KV cache ------------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self._write_kv_cache(k, v, slot_mapping, block_size)

        # -- Step 4: Attention ------------------------------------------------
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
            )  # [Nh, Dh, T]

        # -- Step 5: Output projection (bias added after the reduction) -------
        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None)
        return attn_output.squeeze(0)  # [T, H]

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        normed_hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Decode attention with the fused decode kernel.

        The kernel has an RMSNorm stage only. Phi uses a LayerNorm with bias,
        so the decoder layer applies the LayerNorm before this call, and this
        call sets ``rmsnorm_X_enabled=False``.

        When the kernel cannot run (CPU mode), the step runs in torch in
        ``_forward_decode_torch``. The torch fallback inside
        ``NF.attention_decode`` takes ``cos``/``sin`` with ``head_dim / 2``
        rows only, and this model gives ``span / 2`` rows (partial RoPE).

        Return the partial output projection of this rank, [T, H], without
        the dense bias and without the TP reduction.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = normed_hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"Decode token count ({tokens}) is not a multiple of the batch size ({B})."
        )

        S_ctx = max_blocks_per_seq * block_size
        X = normed_hidden_states.to(self.dtype).view(B, S_decode, hidden)
        # The kernel reads -1 as an inactive block only in an int32 table.
        # NF.attention_decode builds the per-head table of the kernel from
        # this shared 2D table.
        active_blocks_table = block_table.to(torch.int32)

        if not _can_use_attention_block_kernel(X, self.v_cache, active_blocks_table):
            return self._forward_decode_torch(
                X, positions, position_embeddings, block_table, slot_mapping, block_size
            )

        # Kernel RoPE format: [T, span] -> [span/2, B, S]. The first half is
        # enough, because the second half is a copy (see
        # PhiPartialRotaryEmbedding). The kernel gets rotary_dim = span (64 for
        # phi-2) and passes the channels after the span through.
        cos, sin = position_embeddings
        half_d = cos.shape[-1] // 2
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

        # The mask is built for the KV heads of the cache, because the kernel
        # folds them into the batch.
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
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias,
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
            # In-kernel KV cache update. The kernel skips an out-of-range
            # (padding) slot.
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            # The dense bias is added one time after the TP reduction.
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )
        return output.reshape(tokens, hidden)

    def _forward_decode_torch(
        self,
        X: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Run one decode attention step in torch, for when the kernel cannot run.

        The step follows ``_torch_attention_decode_impl`` in
        ``vllm_neuron/functional/attention/attention_decode.py``: QKV with
        bias, RoPE, a KV cache write, attention over the paged context with
        FP32 scores, and the output projection without bias. RoPE is the
        partial RoPE of the prefill path (``_apply_rotary_emb``). A query at
        position ``p`` attends to the context positions ``0 .. p``.

        Args:
            X: ``[B, S, H]`` LayerNorm output.
            positions: ``[B * S]`` positions of the new tokens.
            position_embeddings: cos and sin, each ``[B * S, span]``.
            block_table: ``[B, num_blocks]`` block table. -1 marks an unused
                entry.
            slot_mapping: ``[B * S]`` cache slots. -1 marks a padding token.
            block_size: Tokens in one cache block.

        Returns:
            ``[B * S, H]``, the partial output projection of this rank.
        """
        B, S, hidden = X.shape
        tokens = B * S
        nh = self.num_attention_heads_per_rank
        nkh = self.num_key_value_heads_per_rank

        qkv = X.reshape(tokens, hidden) @ self.qkv_proj_weight + self.qkv_proj_bias
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.reshape(tokens, nh, self.head_dim).transpose(0, 1)  # [nh, T, Dh]
        k = k.reshape(tokens, nkh, self.head_dim).transpose(0, 1)  # [nkh, T, Dh]
        v = v.reshape(tokens, nkh, self.head_dim).transpose(0, 1)

        cos, sin = position_embeddings
        q = _apply_rotary_emb(q, cos.unsqueeze(0), sin.unsqueeze(0))
        k = _apply_rotary_emb(k, cos.unsqueeze(0), sin.unsqueeze(0))

        self._write_kv_cache(k, v, slot_mapping, block_size)

        # Context of each request, [B, nkh, S_ctx, Dh]. An unused table entry
        # (-1) reads block 0; the mask removes it.
        blocks = block_table.clamp(min=0).to(torch.long)
        num_blocks = blocks.shape[1]
        S_ctx = num_blocks * block_size

        def gather(cache: torch.Tensor) -> torch.Tensor:
            ctx = cache[blocks.reshape(-1)].to(X.dtype)
            ctx = ctx.view(B, num_blocks, nkh, block_size, self.head_dim)
            ctx = ctx.permute(0, 2, 1, 3, 4).reshape(B, nkh, S_ctx, self.head_dim)
            return ctx.repeat_interleave(self.num_key_value_groups, dim=1)

        k_ctx = gather(self.k_cache)
        v_ctx = gather(self.v_cache)

        q = q.reshape(nh, B, S, self.head_dim).transpose(0, 1)  # [B, nh, S, Dh]
        scores = torch.matmul(q.float(), k_ctx.float().transpose(-1, -2))
        scores = scores * self.scaling  # [B, nh, S, S_ctx]
        ctx_pos = torch.arange(S_ctx, device=X.device)
        query_pos = positions.reshape(B, S).to(torch.long)
        visible = ctx_pos[None, None, :] <= query_pos[:, :, None]  # [B, S, S_ctx]
        scores = scores.masked_fill(~visible[:, None], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(X.dtype)
        attn = torch.matmul(probs, v_ctx)  # [B, nh, S, Dh]

        attn = attn.transpose(1, 2).reshape(tokens, nh * self.head_dim)
        return attn @ self.o_proj_weight


# =============================================================================
# Section 4: MLP (not gated)
# =============================================================================


class PhiMLP(nn.Module):
    """Dense MLP ``fc2(gelu_tanh(fc1(x) + b1))`` with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - fc1: hidden -> intermediate/TP on each rank (bias sharded)
    - fc2: intermediate/TP -> hidden on each rank
    - The caller does the TP reduction and adds the fc2 bias one time.

    <-- MODEL-SPECIFIC: NF.mlp with skip_gate=True and GELU (tanh
    approximation), which is gelu_new of HF.
    """

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Phi intermediate_size ({config.intermediate_size}) does not "
                f"divide by tensor_parallel_size ({self.world_size})."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

        self.fc1_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(1, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        # <-- MODEL-SPECIFIC: Replicated fc2 bias. The decoder layer adds it
        # one time after the TP reduction.
        self.fc2_bias = nn.Parameter(torch.empty(1, config.hidden_size, dtype=dtype))

        set_weight_loader(
            self.fc1_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.fc1_bias, sharded_row_bias_loader(self.intermediate_size_per_rank)
        )
        set_weight_loader(
            self.fc2_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(self.fc2_bias, replicated_row_bias_loader())

    def forward(self, normed_hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the partial MLP output of this rank, [T, H], without the
        fc2 bias and without the TP reduction."""
        # skip_gate=True: neither the kernel nor the torch path applies the
        # gate projection or the gate bias. Pass fc1_weight as gate_w so that
        # each shape check sees a valid tensor. Pass fc1_bias as gate_b too:
        # the decode kernel reads the dtype of the gate bias to allocate its
        # bias tile, and a missing gate bias fails the trace when only the up
        # bias exists.
        return NF.mlp(
            normed_hidden_states,
            self.fc1_weight,
            self.fc1_weight,
            self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,
            gate_b=self.fc1_bias,
            up_b=self.fc1_bias,
            norm_type=NormType.NO_NORM,
        )


# =============================================================================
# Section 5: Decoder Layer (parallel residual)
# =============================================================================


class PhiDecoderLayer(nn.Module):
    """One Phi decoder layer.

    Architecture (MODEL-SPECIFIC):
        ln = LayerNorm(x)
        h  = x + (attn(ln) + dense_b) + (mlp(ln) + fc2_b)

    Parallelism (TP + SP):
        - Prefill: the input is in SP layout (T/TP tokens on each rank). One
          all-gather of ln(x) feeds both the attention and the MLP. One
          reduce-scatter of the summed partial outputs returns to SP layout.
        - Decode: one all-reduce of the summed partial outputs.
        - The dense and fc2 biases are added one time, to the reduced sum,
          before the residual: ``h = x + ((sum + dense_b) + fc2_b)``.
    """

    def __init__(self, config: PhiConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = PhiLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.self_attn = PhiAttention(config, layer_idx=layer_idx)
        self.mlp = PhiMLP(config)
        self.tp_group = self.self_attn.tp_group
        self.world_size = self.self_attn.world_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        if _is_decode(attn_metadata, self.layer_idx):
            attn_partial = self.self_attn.forward_decode(
                normed, positions, position_embeddings, attn_metadata
            )
            mlp_partial = self.mlp(normed)
            partial = attn_partial + mlp_partial
            # >>> PARALLELISM: TP all-reduce <<<
            # Use the returned tensor. The vLLM all-reduce is out of place.
            if self.world_size > 1:
                partial = self.tp_group.all_reduce(partial)
        else:
            # >>> PARALLELISM: All-gather from SP before attention and MLP <<<
            if self.world_size > 1:
                normed = self.tp_group.all_gather(normed, dim=0)
            attn_partial = self.self_attn.forward_prefill(
                normed, position_embeddings, attn_metadata
            )
            mlp_partial = self.mlp(normed)
            partial = attn_partial + mlp_partial
            # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
            if self.world_size > 1:
                partial = self.tp_group.reduce_scatter(partial, dim=0)

        # <-- MODEL-SPECIFIC: Add the two biases to the reduced branch sum
        # first and the residual last, as HF does (``attn_out + mlp_out +
        # residual``, each branch with its bias). In BF16 this rounds one sum
        # at the magnitude of the residual stream in each layer;
        # ``residual + partial + bias + bias`` would round three.
        branch = (partial + self.self_attn.o_proj_bias) + self.mlp.fc2_bias
        return residual + branch


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class PhiModel(nn.Module):
    """Phi transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - The embedding scatters the sequence across TP ranks (T/TP on each rank).
    - After the final LayerNorm: all-gather the full sequence.
    During decode:
    - No SP. All ranks process all tokens.
    """

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.config = config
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
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self.layers = nn.ModuleList(
            [PhiDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        # <-- MODEL-SPECIFIC: Final LayerNorm with bias
        self.final_layernorm = PhiLayerNorm(
            config.hidden_size, config.layer_norm_eps, config.torch_dtype
        )
        self.rotary_emb = PhiPartialRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = not _is_decode(attn_metadata)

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

        hidden_states = self.final_layernorm(hidden_states)

        # >>> PARALLELISM: SP - all-gather the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class PhiForCausalLM(nn.Module):
    """Phi model with a language modeling head.

    >>> PARALLELISM: Column-parallel LM head (vocab-sharded weight and bias) <<<

    <-- MODEL-SPECIFIC: The lm_head is not tied and has a bias.
    """

    def __init__(self, config: PhiConfig):
        super().__init__()
        self.config = config
        self.model = PhiModel(config)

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

        # ColumnParallelLinear attaches the vocab-sharding loaders for the
        # weight and the bias. BiasShardedColumnParallelLinear keeps the
        # pre-sharded bias that those loaders give (see lm_head.py).
        self.lm_head = BiasShardedColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=True,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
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
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Phi does not support inputs_embeds. Give input_ids (text only)."
            )

        positions = positions.to(torch.int32)
        is_prefill = not _is_decode(attn_metadata)
        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than and a multiple of "
                f"world_size ({self.world_size}) for SP. Use a prefill bucket "
                f"that is a multiple of world_size."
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
        config = PhiConfig.from_configs(hf_config, neuron_config)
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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() with a cache for each layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def build_weight_mappings(num_hidden_layers: int) -> dict[str, str | list[str]]:
        """Return the map from each parameter name to its checkpoint key(s).

        Example::

            >>> m = PhiForCausalLM.build_weight_mappings(1)
            >>> m["model.layers.0.mlp.fc1_bias"]
            'model.layers.0.mlp.fc1.bias'
        """
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.final_layernorm.weight": "model.final_layernorm.weight",
            "model.final_layernorm.bias": "model.final_layernorm.bias",
            "lm_head.weight": "lm_head.weight",
            "lm_head.bias": "lm_head.bias",
        }
        for layer_id in range(num_hidden_layers):
            p = f"model.layers.{layer_id}"
            mappings[f"{p}.self_attn.qkv_proj_weight"] = [
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
            ]
            mappings[f"{p}.self_attn.qkv_proj_bias"] = [
                f"{p}.self_attn.q_proj.bias",
                f"{p}.self_attn.k_proj.bias",
                f"{p}.self_attn.v_proj.bias",
            ]
            mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.dense.weight"
            mappings[f"{p}.self_attn.o_proj_bias"] = f"{p}.self_attn.dense.bias"
            mappings[f"{p}.input_layernorm.weight"] = f"{p}.input_layernorm.weight"
            mappings[f"{p}.input_layernorm.bias"] = f"{p}.input_layernorm.bias"
            mappings[f"{p}.mlp.fc1_weight"] = f"{p}.mlp.fc1.weight"
            mappings[f"{p}.mlp.fc1_bias"] = f"{p}.mlp.fc1.bias"
            mappings[f"{p}.mlp.fc2_weight"] = f"{p}.mlp.fc2.weight"
            mappings[f"{p}.mlp.fc2_bias"] = f"{p}.mlp.fc2.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the weights of this rank from the checkpoint.

        The checkpoint is float16. Each tensor is cast to bfloat16 (see
        PHI_COMPUTE_DTYPE). Every parameter must get a checkpoint tensor.
        """
        mappings = self.build_weight_mappings(len(self.model.layers))
        param_names = {name for name, _ in self.named_parameters()}
        unmapped = sorted(param_names - set(mappings))
        if unmapped:
            raise RuntimeError(
                f"Phi parameters have no checkpoint mapping: {unmapped[:8]}. "
                "Add each parameter to build_weight_mappings()."
            )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        )
        rank_sharded = result.state_dict

        missing = sorted(param_names - set(rank_sharded))
        if missing:
            raise RuntimeError(
                f"Phi checkpoint load did not give these parameters: "
                f"{missing[:8]}. Check the checkpoint keys."
            )

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
