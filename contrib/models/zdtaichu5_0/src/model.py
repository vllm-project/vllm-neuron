# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ZDTaichu5.0 BF16 Implementation (text decoder)
==============================================

Implementation of the ZDTaichu5.0 text decoder for the Neuron backend. The
decoder is a Qwen3.5 hybrid:

  - 3 of 4 layers are gated delta net (GDN) linear attention. A GDN layer
    keeps a convolution state and a recurrent state for each request. The
    layer declares them in a ``RecurrentLayerSpec``. Model Runner V2 keeps one
    state page for each request and gives the read page, the write page and
    the cold flag of each request row in the layer metadata.
  - Each fourth layer is full attention with a sigmoid output gate, a
    per-head zero-centered QK norm and RoPE on the first 64 of the 256 head
    dims. It uses the paged KV cache.
  - Every RMSNorm except the GDN gated norm is zero-centered:
    ``norm(x) * (1 + w)``.

Supported parallelism: TP, with sequence parallelism (SP) in prefill.
Reference checkpoint: TaichuAI/ZDTaichu5.0-9B. The vision tower and the
projector are not part of this implementation.

Kernel routing. Each call uses the NKI kernel when the kernel accepts the
shapes (on Neuron, or on CPU with the NKI simulator) and the torch path
otherwise:

  - Projections: ``NF.qkv_proj`` (no norm) for the input projections,
    ``NF.o_proj`` for the output projections, ``NF.mlp`` for the MLP.
  - Attention prefill: ``NF.flash_attention``, which takes its torch path at
    head width 256. The QK norm and the partial RoPE run in torch before it.
  - Attention decode: ``NF.attention_decode`` (nkilib ``attention_block_tkg``)
    with the QKV projection, the QK norm and the partial RoPE in the kernel.
    The torch path of ``NF.attention_decode`` rotates the whole head, so the
    torch decode path is in this file (``_torch_decode_attention``).
  - GDN: ``gdn_conv1d``, ``gdn_prefill`` (nkilib ``gdn_cte``) and
    ``gdn_decode`` (nkilib ``gdn_tkg``, which also applies the gated norm)
    from ``vllm_neuron.functional.gated_delta_net``. The torch paths are the
    reference functions of that module and the convolution in this file.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    ZDTaichu5.0-specific. Change when porting.
"""

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.functional.gated_delta_net as GDN
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.model.kv_cache import (
    KVSpec,
    LayerSpec,
    RecurrentLayerSpec,
    paged_slot_indices,
    scatter_new_kv,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ZDTaichu5_0Config, check_tp_size, gdn_state_layout

logger = logging.getLogger(__name__)

# <-- MODEL-SPECIFIC: checkpoint prefix of the text decoder in the VLM checkpoint.
CHECKPOINT_PREFIX = "language_model."

# The decode attention mask and kernel split the context across the logical
# cores of the launch grid: each core takes a multiple of 128 tokens.
_DECODE_CTX_MULTIPLE = 128
# The fused GDN input projection pads its output columns to this multiple.
_PROJ_COLUMN_MULTIPLE = 128
# Chunk length of the torch chunked delta rule (the HF reference uses 64).
_TORCH_GDN_CHUNK = 64


def _is_decode(meta: dict) -> bool:
    return meta["max_query_len"] <= meta["decode_token_threshold"]


def _valid_tokens(meta: dict) -> torch.Tensor:
    """Return the ``[T]`` mask of the real tokens of a step.

    A real token has a KV slot outside the null block 0. The runner gives a
    padding token slot 0 (or -1).
    """
    return meta["slot_mapping"] >= meta["block_size"]


def _projection(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``hidden_states @ weight`` through ``NF.qkv_proj`` (no norm, no RoPE).

    ``hidden_states`` is ``[T, H]`` and ``weight`` is ``[H, F]``.
    """
    out = NF.qkv_proj(hidden=hidden_states.unsqueeze(0), qkv_weights=weight, bias=None)
    return out.squeeze(0)


def _out_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``x @ weight`` through ``NF.o_proj``. ``x`` is ``[T, N * D]``."""
    return NF.o_proj(x.unsqueeze(0), weight, None).squeeze(0)


def _pad_block_table(block_table: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pad the block table for the decode kernel.

    The decode kernel can split the context across the cores of the logical
    NeuronCore (``NEURON_LOGICAL_NC_CONFIG``). Each core then takes whole
    blocks and a multiple of 128 context tokens, so the padded table has a
    multiple of LNC blocks and a context of a multiple of 128 * LNC tokens.
    The pad uses block 0. The decode mask removes the pad slots, because each
    of them is after every position. At LNC 2, a table of one 512-token block
    or of three 128-token blocks gets one pad block.
    """
    lnc = get_logical_nc_config()
    multiple = _DECODE_CTX_MULTIPLE * lnc
    step = math.lcm(multiple // math.gcd(multiple, block_size), lnc)
    pad = -block_table.shape[-1] % step
    if pad == 0:
        return block_table
    return F.pad(block_table, (0, pad), value=0)


def _check_decode_block_size(block_size: int) -> None:
    """Refuse a KV block size that the decode attention kernel cannot split.

    ``attention_block_tkg`` splits each KV block so that every core reads a
    multiple of 128 blocks, and the split block length must be at most 8 or a
    multiple of 8. A power-of-two block size always meets this rule. The
    hybrid block that vLLM picks so that one attention page holds one GDN
    state page (288 tokens at TP 8) does not.

    Raises:
        ValueError: ``block_size`` is not a power of two.

    Example:
        >>> _check_decode_block_size(512)
    """
    if block_size & (block_size - 1):
        fix = 1 << block_size.bit_length()
        raise ValueError(
            f"ZDTaichu5.0 on Neuron needs a power-of-two KV block size for its "
            f"decode attention kernel. The KV cache has {block_size}-token "
            f"blocks. Pass --block-size {fix} (block_size={fix})."
        )


# =============================================================================
# Section 1: Normalization
# <-- MODEL-SPECIFIC: zero-centered RMSNorm and the GDN gated RMSNorm.
# =============================================================================


class ZDTaichuRMSNorm(nn.Module):
    """Zero-centered RMSNorm: ``norm(x) * (1 + w)``, computed in FP32."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (x * (1.0 + self.weight.float())).to(hidden_states.dtype)


class ZDTaichuRMSNormGated(nn.Module):
    """RMSNorm with a SiLU output gate: ``w * norm(x) * silu(z)``."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = self.weight * x.to(input_dtype)
        x = x * F.silu(gate.float())
        return x.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# <-- MODEL-SPECIFIC: partial RoPE (rotary_dim = head_dim * 0.25). The
#     checkpoint uses interleaved mRoPE. For text tokens the three position
#     components are equal, so mRoPE equals standard RoPE.
# =============================================================================


class ZDTaichuRotaryEmbedding(nn.Module):
    def __init__(self, config: ZDTaichu5_0Config):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.rotary_dim = config.rotary_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``cos`` and ``sin`` of shape ``[T, rotary_dim]``."""
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
                / self.rotary_dim
            )
        )
        freqs = position_ids.float()[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotate-half RoPE to the first ``cos.shape[-1]`` dims of ``x``.

    ``x`` is ``[T, heads, head_dim]``. ``cos`` and ``sin`` are ``[T, rd]``.
    """
    rd = cos.shape[-1]
    x_rot, x_pass = x[..., :rd], x[..., rd:]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    half = rd // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    x_rot = x_rot * cos + rotated * sin
    return torch.cat((x_rot, x_pass), dim=-1)


# =============================================================================
# Section 3: Gated full attention
# Mixed: PARALLELISM (TP head sharding, SP) + MODEL-SPECIFIC (output gate,
#        per-head QK norm, partial RoPE, head_dim 256)
# =============================================================================


class ZDTaichuAttention(nn.Module):
    """Full attention with an output gate over the paged KV cache.

    >>> PARALLELISM: TP <<<
    - Q heads are sharded across TP ranks. Each Q head has a ``[q | gate]``
      pair of rows in the checkpoint ``q_proj``.
    - KV heads are sharded, or each rank keeps a copy of one KV head when the
      TP size is a multiple of the KV head count.
    - Prefill: all-gather -> attention -> O proj -> reduce-scatter.
    - Decode: attention -> O proj -> all-reduce.
    """

    def __init__(self, config: ZDTaichu5_0Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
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
        self.num_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_kv_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_kv_heads_per_rank = self.num_key_value_heads // self.world_size
            self.num_kv_replicas = 1

        nh, nkh, d = self.num_heads_per_rank, self.num_kv_heads_per_rank, self.head_dim
        # [q | k | v] of this rank, and the gate of each Q head.
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, (nh + 2 * nkh) * d, dtype=self.dtype)
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, nh * d, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(nh * d, self.hidden_size, dtype=self.dtype)
        )

        # <-- MODEL-SPECIFIC: per-head zero-centered QK norm
        self.q_norm = ZDTaichuRMSNorm(d, config.rms_norm_eps, self.dtype)
        self.k_norm = ZDTaichuRMSNorm(d, config.rms_norm_eps, self.dtype)

        # KV caches bound by bind_kv_cache: [num_blocks, nkh, block_size, d].
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def kv_head_start(self, rank: int) -> int:
        """Return the first global KV head that ``rank`` holds."""
        if self.num_kv_replicas > 1:
            return rank // self.num_kv_replicas
        return rank * self.num_kv_heads_per_rank

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the attention weights. <<<

        ``q_proj`` has ``2 * head_dim`` output rows for each Q head:
        ``[q | gate]``. The loader takes the rows of this rank's heads and
        splits them into the Q part (fused with K and V) and the gate part.
        """
        nh, nkh, d = self.num_heads_per_rank, self.num_kv_heads_per_rank, self.head_dim

        def q_and_gate(slices, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
            rows = slices[0][rank * nh * 2 * d : (rank + 1) * nh * 2 * d]
            rows = rows.reshape(nh, 2, d, -1)
            return rows[:, 0].reshape(nh * d, -1), rows[:, 1].reshape(nh * d, -1)

        def kv_rows(s, rank: int) -> torch.Tensor:
            start = self.kv_head_start(rank) * d
            return s[start : start + nkh * d]

        def qkv_transform(slices, rank: int) -> torch.Tensor:
            q, _ = q_and_gate(slices, rank)
            k = kv_rows(slices[1], rank)
            v = kv_rows(slices[2], rank)
            return torch.cat([q, k, v], dim=0).T  # [out, H] -> [H, out]

        def gate_transform(slices, rank: int) -> torch.Tensor:
            _, gate = q_and_gate(slices, rank)
            return gate.T

        set_weight_loader(
            self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv_transform)
        )
        set_weight_loader(
            self.gate_proj_weight, SafetensorsWeightLoader(transform=gate_transform)
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=nh * d,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _qkv(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the normed and rotated ``q``, ``k`` and ``v`` of ``[T, H]``."""
        T = hidden_states.shape[0]
        nh, nkh, d = self.num_heads_per_rank, self.num_kv_heads_per_rank, self.head_dim
        qkv = _projection(hidden_states, self.qkv_proj_weight)
        q, k, v = torch.split(qkv, [nh * d, nkh * d, nkh * d], dim=-1)
        q = apply_partial_rope(self.q_norm(q.reshape(T, nh, d)), cos, sin)
        k = apply_partial_rope(self.k_norm(k.reshape(T, nkh, d)), cos, sin)
        return q, k, v.reshape(T, nkh, d)

    def _write_kv(self, k: torch.Tensor, v: torch.Tensor, meta: dict) -> None:
        """Write ``[T, nkh, d]`` K and V at the slots of ``meta``."""
        slot_mapping = meta["slot_mapping"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, meta["block_size"], self.k_cache.shape[0]
        )
        nkh = self.num_kv_heads_per_rank
        n = slot_mapping.shape[0]
        head_idx = torch.arange(nkh, dtype=torch.long, device=k.device)
        index = (
            block_indices.repeat(nkh),
            head_idx.repeat_interleave(n),
            position_indices.repeat(nkh),
        )
        # [T, nkh, d] -> [nkh * T, d] in head-major order
        k_flat = k.transpose(0, 1).reshape(-1, self.head_dim)
        v_flat = v.transpose(0, 1).reshape(-1, self.head_dim)
        self.k_cache.index_put_(index, k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_(index, v_flat.to(self.v_cache.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        if self.k_cache is None:
            raise RuntimeError(
                f"The KV cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.layer_name]
        if _is_decode(meta):
            return self._forward_decode(
                hidden_states, positions, position_embeddings, meta
            )
        if self.world_size > 1:
            # >>> PARALLELISM: All-gather from SP <<<
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        hidden_states = hidden_states.to(self.dtype)
        T = hidden_states.shape[0]
        cos, sin = position_embeddings
        nh, d = self.num_heads_per_rank, self.head_dim

        q, k, v = self._qkv(hidden_states, cos, sin)
        gate = _projection(hidden_states, self.gate_proj_weight)
        self._write_kv(k, v, meta)

        # One prefill step holds the whole prompt (the factory refuses chunked
        # and segmented prefill), so the attention covers the new tokens only.
        # Padding tokens come after the real tokens, so the causal mask keeps
        # them out of the real rows.
        out = NF.flash_attention(
            q.transpose(0, 1),  # [nh, T, d]
            k.permute(1, 2, 0),  # [nkh, d, T]
            v.transpose(0, 1),  # [nkh, T, d]
            scale=self.scaling,
            causal_mask=True,
            tp_q=True,
            tp_k=False,
            tp_out=False,
        )  # [nh, T, d]
        out = out.transpose(0, 1).reshape(T, nh * d)

        # <-- MODEL-SPECIFIC: sigmoid output gate
        out = out.to(self.dtype) * torch.sigmoid(gate)
        out = _out_projection(out, self.o_proj_weight)

        if self.world_size > 1:
            # >>> PARALLELISM: Reduce-scatter to SP layout <<<
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def _forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """>>> PARALLELISM: decode attention with TP. <<<"""
        block_table = meta["block_table_tensor"]
        B = block_table.shape[0]
        hidden_states = hidden_states.to(self.dtype)
        T = hidden_states.shape[0]
        if T != B:
            raise ValueError(
                f"Decode has {T} tokens for {B} rows. This model supports "
                "one decode token for each row."
            )
        X = hidden_states.view(B, 1, self.hidden_size)
        if self.num_kv_heads_per_rank == 1:
            v_cache_view = self.v_cache.squeeze(1)
        else:
            v_cache_view = self.v_cache
        if _can_use_attention_block_kernel(X, v_cache_view, block_table):
            out = self._kernel_decode_attention(X, positions, position_embeddings, meta)
        else:
            out = self._torch_decode_attention(
                hidden_states, positions, position_embeddings, meta
            )

        # <-- MODEL-SPECIFIC: sigmoid output gate
        gate = _projection(hidden_states, self.gate_proj_weight)
        out = out.to(self.dtype) * torch.sigmoid(gate)
        out = _out_projection(out, self.o_proj_weight)

        if self.world_size > 1:
            # >>> PARALLELISM: TP all-reduce <<<
            self.tp_group.all_reduce(out)
        return out.contiguous()

    def _kernel_decode_attention(
        self,
        X: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """Run the fused decode kernel and write the new K and V.

        <-- MODEL-SPECIFIC: the kernel runs the QKV projection, the
        zero-centered QK norm (gamma ``1 + w``), the partial RoPE and the
        attention. The output projection stays outside the kernel
        (``W_out=None``), because the sigmoid gate comes between the
        attention and ``o_proj``. ``scatter_new_kv`` writes the new K and V
        (``update_cache=False``). Returns ``[B, nh * d]``.
        """
        B = X.shape[0]
        nh, nkh, d = self.num_heads_per_rank, self.num_kv_heads_per_rank, self.head_dim
        block_size = meta["block_size"]

        # Partial RoPE: the kernel rotates the first 2 * half dims.
        cos, sin = position_embeddings
        half = cos.shape[-1] // 2
        cos_kernel = cos[:, :half].view(B, 1, half).permute(2, 0, 1).contiguous()
        sin_kernel = sin[:, :half].view(B, 1, half).permute(2, 0, 1).contiguous()

        block_table = _pad_block_table(meta["block_table_tensor"], block_size)
        s_ctx = block_table.shape[-1] * block_size
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, B).to(torch.float32),
            bs=B,
            q_head=nh,
            s_active=1,
            s_prior=s_ctx,
            start_pos=None,
            block_len=block_size,
        )
        if nkh == 1:
            k_cache, v_cache = self.k_cache.squeeze(1), self.v_cache.squeeze(1)
        else:
            k_cache, v_cache = self.k_cache, self.v_cache

        # Keep the gammas in FP32, as the prefill norm does. The kernel loads
        # the gamma into an FP32 tile.
        q_gamma = (1.0 + self.q_norm.weight.float()).view(1, -1)
        k_gamma = (1.0 + self.k_norm.weight.float()).view(1, -1)
        out, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=q_gamma,
            rmsnorm_QK_pre_rope_W_K=k_gamma,
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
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
        if K_new.dim() == 3:
            # [d, B * kv_heads, S] -> [d, B, kv_heads, S]
            K_new = K_new.reshape(d, B, nkh, 1)
        V_new = V_new.reshape(B, nkh, 1, d)
        scatter_new_kv(
            self.k_cache,
            self.v_cache,
            K_new,
            V_new,
            meta["slot_mapping"],
            block_size,
            nkh,
            d,
        )
        # [B, heads, d, S] -> [B * S, heads * d]
        return out.permute(0, 3, 1, 2).reshape(B, nh * d)

    def _torch_decode_attention(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        meta: dict,
    ) -> torch.Tensor:
        """Decode attention in torch over the paged cache. Returns ``[B, nh * d]``."""
        B = hidden_states.shape[0]
        nh, nkh, d = self.num_heads_per_rank, self.num_kv_heads_per_rank, self.head_dim
        block_size = meta["block_size"]
        cos, sin = position_embeddings
        q, k, v = self._qkv(hidden_states, cos, sin)
        self._write_kv(k, v, meta)

        # The block table marks unused entries with -1. Read block 0 there:
        # those slots are after the position, and the mask removes them.
        blocks = meta["block_table_tensor"].clamp(min=0).to(torch.long)  # [B, W]
        width = blocks.shape[1]
        keys = self.k_cache[blocks].permute(0, 2, 1, 3, 4)  # [B, nkh, W, bs, d]
        values = self.v_cache[blocks].permute(0, 2, 1, 3, 4)
        keys = keys.reshape(B, nkh, width * block_size, d)
        values = values.reshape(B, nkh, width * block_size, d)
        groups = nh // nkh
        keys = keys.repeat_interleave(groups, dim=1)  # [B, nh, L, d]
        values = values.repeat_interleave(groups, dim=1)

        scores = torch.matmul(q.unsqueeze(2), keys.transpose(-1, -2)).float()
        scores = scores * self.scaling  # [B, nh, 1, L]
        key_pos = torch.arange(width * block_size, device=scores.device)
        masked = key_pos[None, :] > positions.to(torch.long)[:, None]  # [B, L]
        scores = scores.masked_fill(masked[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(values.dtype)
        out = torch.matmul(weights, values)  # [B, nh, 1, d]
        return out.reshape(B, nh * d)


# =============================================================================
# Section 4: Gated delta net linear attention (stateful)
# Mixed: PARALLELISM (TP head sharding, SP) + MODEL-SPECIFIC (GDN mixer)
# =============================================================================


def _torch_causal_conv(
    mixed: torch.Tensor, weight: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    """Depthwise causal convolution and SiLU over ``[state | mixed]``.

    ``mixed`` is ``[B, C, T]``, ``weight`` is ``[C, K]`` and ``state`` is
    ``[B, C, K - 1]``. Returns ``[B, C, T]`` in the dtype of ``mixed``.
    """
    seq = mixed.shape[-1]
    taps = weight.shape[-1]
    x = torch.cat([state.to(mixed.dtype), mixed], dim=-1).float()
    w = weight.float()
    out = x[:, :, 0:seq] * w[None, :, 0:1]
    for j in range(1, taps):
        out = out + x[:, :, j : j + seq] * w[None, :, j : j + 1]
    return F.silu(out).to(mixed.dtype)


class ZDTaichuGatedDeltaNet(nn.Module):
    """GDN linear-attention mixer with a recurrent state page for each request.

    >>> PARALLELISM: TP <<<
    - Key heads and value heads are sharded across TP ranks. Rank ``r`` holds
      key heads ``[r * Hk, (r + 1) * Hk)`` and the value heads that use them.
    - The convolution channels follow the ``[q | k | v]`` split of each rank.
    - Prefill: all-gather -> mixer -> out proj -> reduce-scatter.
    - Decode: mixer -> out proj -> all-reduce.

    The state of one request is ``[conv, ssm]``: the conv state
    ``[conv_dim / tp, kernel - 1]`` in the model dtype and the recurrent
    state ``[value_heads / tp, key_head_dim, value_head_dim]`` in FP32 (see
    ``gdn_state_layout``).
    """

    def __init__(self, config: ZDTaichu5_0Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.linear_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.kernel_size = config.linear_conv_kernel_dim
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.norm_eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.num_k_heads_per_rank = self.num_k_heads // self.world_size
        self.num_v_heads_per_rank = self.num_v_heads // self.world_size
        self.key_dim_per_rank = self.num_k_heads_per_rank * self.head_k_dim
        self.value_dim_per_rank = self.num_v_heads_per_rank * self.head_v_dim
        self.conv_dim_per_rank = 2 * self.key_dim_per_rank + self.value_dim_per_rank

        # Fused input projection [qkv | z | b | a | zero pad] of this rank. The
        # zero columns make the width a multiple of 128.
        nv = self.num_v_heads_per_rank
        self.in_proj_width = self.conv_dim_per_rank + self.value_dim_per_rank + 2 * nv
        padded_width = -(-self.in_proj_width // _PROJ_COLUMN_MULTIPLE) * (
            _PROJ_COLUMN_MULTIPLE
        )
        H, dt = self.hidden_size, self.dtype
        self.in_proj_weight = nn.Parameter(torch.empty(H, padded_width, dtype=dt))
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, self.kernel_size, dtype=dt)
        )
        # <-- MODEL-SPECIFIC: keep the decay parameters in FP32.
        self.A_log = nn.Parameter(torch.empty(nv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(nv, dtype=torch.float32))
        self.norm = ZDTaichuRMSNormGated(self.head_v_dim, config.rms_norm_eps, dt)
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.value_dim_per_rank, H, dtype=dt)
        )

        # The constant mask pack of the gdn_cte prefill kernel. The pack is a
        # buffer, so it moves to the device with the module and enters the
        # compiled graph as a device input. It is built on the host, so it
        # holds real values also when a meta device context builds the model.
        self.register_buffer(
            "cte_mask_pack", GDN.build_gdn_mask_pack(), persistent=False
        )

        state_shapes, state_dtypes = gdn_state_layout(config, self.world_size)
        self.state_shapes = state_shapes
        self.state_dtypes = state_dtypes
        # Bound by bind_kv_cache. The runner forward adapter finds the module
        # by ``state_cache_bases``.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

        self._setup_weight_loaders()

    def recurrent_layer_spec(self) -> RecurrentLayerSpec:
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

        return RecurrentLayerSpec(
            name=self.layer_name,
            state_shapes=self.state_shapes,
            state_dtypes=self.state_dtypes,
            state_names=("conv", "ssm"),
            state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
        )

    def conv_channel_index(self, rank: int) -> torch.Tensor:
        """Return the global ``[q | k | v]`` channels that ``rank`` holds."""
        key_dim = self.num_k_heads * self.head_k_dim
        kd, vd = self.key_dim_per_rank, self.value_dim_per_rank
        q = torch.arange(rank * kd, (rank + 1) * kd)
        k = key_dim + q
        v = 2 * key_dim + torch.arange(rank * vd, (rank + 1) * vd)
        return torch.cat([q, k, v])

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of the GDN weights. <<<"""
        kd, vd = self.key_dim_per_rank, self.value_dim_per_rank
        key_dim = self.num_k_heads * self.head_k_dim
        nv = self.num_v_heads_per_rank
        pad = self.in_proj_weight.shape[1] - self.in_proj_width

        def qkv_rows(s, rank: int) -> torch.Tensor:
            q = s[rank * kd : (rank + 1) * kd]
            k = s[key_dim + rank * kd : key_dim + (rank + 1) * kd]
            v = s[2 * key_dim + rank * vd : 2 * key_dim + (rank + 1) * vd]
            return torch.cat([q, k, v], dim=0)

        def in_proj_transform(slices, rank: int) -> torch.Tensor:
            qkv = qkv_rows(slices[0], rank)
            z = slices[1][rank * vd : (rank + 1) * vd]
            b = slices[2][rank * nv : (rank + 1) * nv]
            a = slices[3][rank * nv : (rank + 1) * nv]
            rows = torch.cat([qkv, z, b, a], dim=0)  # [out, H]
            if pad:
                rows = torch.cat([rows, rows.new_zeros(pad, rows.shape[1])], dim=0)
            return rows.T  # [H, out]

        def conv_transform(slices, rank: int) -> torch.Tensor:
            w = qkv_rows(slices[0], rank)  # [C, 1, K]
            return w.reshape(w.shape[0], -1)

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform)
        )
        set_weight_loader(
            self.conv1d_weight, SafetensorsWeightLoader(transform=conv_transform)
        )
        for param in (self.A_log, self.dt_bias):
            set_weight_loader(param, sharding_weight_loader(0, nv, self.world_size))
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(0, vd, self.world_size, is_storage_transposed=True),
        )

    def _split_projection(self, proj: torch.Tensor):
        """Split ``[T, padded]`` into ``mixed [T, C]``, ``z``, ``b`` and ``a``."""
        c, vd, nv = (
            self.conv_dim_per_rank,
            self.value_dim_per_rank,
            self.num_v_heads_per_rank,
        )
        mixed, z, b, a, _ = torch.tensor_split(
            proj, (c, c + vd, c + vd + nv, c + vd + 2 * nv), dim=-1
        )
        return mixed, z, b, a

    def _split_qkv(self, conv_out: torch.Tensor):
        """Split ``[B, T, C]`` into ``q``, ``k`` ``[B, T, Hk, Dk]`` and ``v``."""
        B, T, _ = conv_out.shape
        kd = self.key_dim_per_rank
        q, k, v = torch.split(conv_out, [kd, kd, self.value_dim_per_rank], dim=-1)
        q = q.reshape(B, T, self.num_k_heads_per_rank, self.head_k_dim)
        k = k.reshape(B, T, self.num_k_heads_per_rank, self.head_k_dim)
        v = v.reshape(B, T, self.num_v_heads_per_rank, self.head_v_dim)
        return q, k, v

    def _gating(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the FP32 log decay ``g`` and the update gate ``beta``."""
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta = torch.sigmoid(b.float())
        return g, beta

    def _conv(self, mixed: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
        """Run the causal convolution and SiLU on ``[B, C, T]``."""
        conv_state = conv_state.to(mixed.dtype)
        if GDN.gdn_conv1d_reject_reason(mixed, conv_state, self.kernel_size) is None:
            return GDN.gdn_conv1d(mixed, self.conv1d_weight, conv_state)
        return _torch_causal_conv(mixed, self.conv1d_weight, conv_state)

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        """Run the mixer for each request row of the step.

        Args:
            hidden_states: ``[T, H]`` (the SP shard in prefill).
            valid: ``[T]`` mask of the real tokens. In prefill the step holds
                one request, and its real tokens come first.
            attn_metadata: The step metadata, with the recurrent pages of this
                layer.
            is_decode: Whether the step is a decode step (one token per row).
        """
        from vllm_neuron.functional.recurrent_state import (
            read_mamba_state_pages,
            write_mamba_state_pages,
        )

        if not self.state_cache_bases:
            raise RuntimeError(
                f"The state cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.layer_name]
        if not is_decode and self.world_size > 1:
            # >>> PARALLELISM: All-gather from SP <<<
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        hidden_states = hidden_states.to(self.dtype)
        T = hidden_states.shape[0]

        read_pages = meta["recurrent_state_read_page_ids"]
        rows = read_pages.shape[0]
        # A cold row (a new request) and an invalid page read zeros.
        conv_state, ssm_state = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            read_pages,
            cold=meta["recurrent_state_cold"],
        )

        proj = _projection(hidden_states, self.in_proj_weight)
        mixed, z, b, a = self._split_projection(proj)

        if is_decode:
            if rows != T:
                raise ValueError(
                    f"Decode has {T} tokens and {rows} state rows. This model "
                    "supports one decode token for each row."
                )
            out, conv_new, ssm_new = self._decode(
                mixed, z, b, a, conv_state, ssm_state, valid
            )
        else:
            if rows != 1:
                raise ValueError(
                    f"A prefill step has {rows} state rows. This model prefills "
                    "one request in each step."
                )
            out, conv_new, ssm_new = self._prefill(
                mixed, z, b, a, conv_state, ssm_state, valid
            )

        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"],
            [conv_new, ssm_new],
        )

        out = _out_projection(out.to(self.dtype), self.out_proj_weight)
        if self.world_size > 1:
            if is_decode:
                # >>> PARALLELISM: TP all-reduce <<<
                self.tp_group.all_reduce(out)
            else:
                # >>> PARALLELISM: Reduce-scatter to SP layout <<<
                out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def _prefill(self, mixed, z, b, a, conv_state, ssm_state, valid):
        """Run the GDN over one right-padded prompt.

        A padding token gets the gates ``g = 0`` and ``beta = 0``, so it keeps
        the recurrent state. The conv state is the last ``kernel - 1`` inputs
        up to the last real token. Returns ``[T, value_dim]`` (gated norm
        applied), the new conv state and the new recurrent state.
        """
        T = mixed.shape[0]
        window = self.kernel_size - 1
        x = mixed.transpose(0, 1).unsqueeze(0).contiguous()  # [1, C, T]
        conv_out = self._conv(x, conv_state)  # [1, C, T]

        # The conv state after the last real token: inputs n .. n + K - 2 of
        # [state | mixed], with n real tokens.
        num_valid = valid.to(torch.int64).sum()
        history = torch.cat([conv_state.to(x.dtype), x], dim=-1)  # [1, C, K-1+T]
        index = num_valid + torch.arange(window, device=x.device)
        conv_new = torch.index_select(history, 2, index)  # [1, C, K-1]

        q, k, v = self._split_qkv(conv_out.transpose(1, 2))  # [1, T, H, D]
        g, beta = self._gating(a.unsqueeze(0), b.unsqueeze(0))  # [1, T, Hv]
        keep = valid.view(1, T, 1)
        g = torch.where(keep, g, torch.zeros_like(g))
        beta = torch.where(keep, beta, torch.zeros_like(beta))

        if GDN.gdn_prefill_reject_reason(q, v) is None:
            core, ssm_new = GDN.gdn_prefill(
                q, k, v, g, beta, ssm_state, self.cte_mask_pack
            )
        else:
            q, k = GDN.repeat_gdn_key_heads(q, k, self.num_v_heads_per_rank)
            core, ssm_new = GDN.chunked_gated_delta_rule(
                q, k, v, g, beta, initial_state=ssm_state, chunk_size=_TORCH_GDN_CHUNK
            )

        # <-- MODEL-SPECIFIC: gated RMSNorm on each value head
        core = core.to(self.dtype).reshape(-1, self.head_v_dim)
        out = self.norm(core, z.reshape(-1, self.head_v_dim))
        return out.reshape(T, self.value_dim_per_rank), conv_new, ssm_new

    def _decode(self, mixed, z, b, a, conv_state, ssm_state, valid):
        """Run one GDN step for each row. Returns ``[B, value_dim]`` and the states."""
        B = mixed.shape[0]
        x = mixed.unsqueeze(-1).contiguous()  # [B, C, 1]
        conv_out = self._conv(x, conv_state)  # [B, C, 1]
        conv_new = torch.cat([conv_state.to(x.dtype), x], dim=-1)[:, :, 1:]

        q, k, v = self._split_qkv(conv_out.transpose(1, 2))  # [B, 1, H, D]
        nv, dv = self.num_v_heads_per_rank, self.head_v_dim
        a = a.reshape(B, 1, nv)
        b = b.reshape(B, 1, nv)
        z = z.reshape(B, 1, nv, dv)
        if GDN.gdn_decode_reject_reason(q, v, self.norm_eps) is None:
            # The kernel also runs the gating and the gated norm.
            out, ssm_new = GDN.gdn_decode(
                q,
                k,
                v,
                a,
                b,
                z,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                ssm_state,
                token_valid_mask=valid,
            )
            return out.reshape(B, nv * dv), conv_new, ssm_new

        g, beta = self._gating(a, b)
        keep = valid.view(B, 1, 1)
        g = torch.where(keep, g, torch.zeros_like(g))
        beta = torch.where(keep, beta, torch.zeros_like(beta))
        q, k = GDN.repeat_gdn_key_heads(q, k, nv)
        core, ssm_new = GDN.recurrent_gated_delta_rule(
            q, k, v, g, beta, initial_state=ssm_state
        )
        # <-- MODEL-SPECIFIC: gated RMSNorm on each value head
        core = core.to(self.dtype).reshape(-1, dv)
        out = self.norm(core, z.reshape(-1, dv))
        return out.reshape(B, nv * dv), conv_new, ssm_new


# =============================================================================
# Section 5: Dense MLP
# =============================================================================


class ZDTaichuMLP(nn.Module):
    """Dense SiLU-gated MLP with TP intermediate sharding."""

    def __init__(self, config: ZDTaichu5_0Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        inter = config.intermediate_size // self.world_size
        H, dt = config.hidden_size, config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dt))
        self.up_proj_weight = nn.Parameter(torch.empty(H, inter, dtype=dt))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, H, dtype=dt))

        gate_up_loader = sharding_weight_loader(
            1, inter, self.world_size, is_storage_transposed=True
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                0, inter, self.world_size, is_storage_transposed=True
            ),
        )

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
# Section 6: Decoder layer and backbone
# =============================================================================


class ZDTaichuDecoderLayer(nn.Module):
    """hidden -> norm -> mixer -> residual -> norm -> MLP -> residual."""

    def __init__(self, config: ZDTaichu5_0Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        eps, dt = config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = ZDTaichuRMSNorm(config.hidden_size, eps, dt)
        self.post_attention_layernorm = ZDTaichuRMSNorm(config.hidden_size, eps, dt)
        if self.layer_type == "full_attention":
            self.self_attn = ZDTaichuAttention(config, layer_idx)
        else:
            self.linear_attn = ZDTaichuGatedDeltaNet(config, layer_idx)
        self.mlp = ZDTaichuMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        valid: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        else:
            hidden_states = self.linear_attn(
                hidden_states, valid, attn_metadata, is_decode
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        return residual + hidden_states


class ZDTaichuModel(nn.Module):
    """>>> PARALLELISM: SP during prefill: embed -> shard -> layers -> all-gather. <<<"""

    def __init__(self, config: ZDTaichu5_0Config):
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
            [ZDTaichuDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ZDTaichuRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = ZDTaichuRotaryEmbedding(config)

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
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        valid: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sp = not is_decode
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)

        # Positions are not sharded. Attention gathers the full sequence.
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                valid,
                attn_metadata,
                is_decode,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to the full sequence <<<
        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 7: LM head, cache declaration and weight loading
# =============================================================================


def checkpoint_mappings(config: ZDTaichu5_0Config) -> dict[str, str | list[str]]:
    """Return the parameter name -> checkpoint key(s) mapping of the model.

    A list of keys gives a fused parameter: its loader receives one slice for
    each key, in the list order.
    """
    p = CHECKPOINT_PREFIX
    m: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": f"{p}model.embed_tokens.weight",
        "lm_head.weight": f"{p}lm_head.weight",
        "model.norm.weight": f"{p}model.norm.weight",
    }
    for i, layer_type in enumerate(config.layer_types):
        src = f"{p}model.layers.{i}"
        dst = f"model.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            m[f"{dst}.{norm}.weight"] = f"{src}.{norm}.weight"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            m[f"{dst}.mlp.{proj}_weight"] = f"{src}.mlp.{proj}.weight"
        if layer_type == "full_attention":
            a = f"{src}.self_attn"
            qkv = [f"{a}.q_proj.weight", f"{a}.k_proj.weight", f"{a}.v_proj.weight"]
            m[f"{dst}.self_attn.qkv_proj_weight"] = qkv
            m[f"{dst}.self_attn.gate_proj_weight"] = [f"{a}.q_proj.weight"]
            m[f"{dst}.self_attn.o_proj_weight"] = f"{a}.o_proj.weight"
            for norm in ("q_norm", "k_norm"):
                m[f"{dst}.self_attn.{norm}.weight"] = f"{a}.{norm}.weight"
        else:
            g = f"{src}.linear_attn"
            m[f"{dst}.linear_attn.in_proj_weight"] = [
                f"{g}.in_proj_qkv.weight",
                f"{g}.in_proj_z.weight",
                f"{g}.in_proj_b.weight",
                f"{g}.in_proj_a.weight",
            ]
            m[f"{dst}.linear_attn.conv1d_weight"] = f"{g}.conv1d.weight"
            m[f"{dst}.linear_attn.out_proj_weight"] = f"{g}.out_proj.weight"
            for name in ("A_log", "dt_bias", "norm.weight"):
                m[f"{dst}.linear_attn.{name}"] = f"{g}.{name}"
    return m


class ZDTaichu5_0ForCausalLM(nn.Module):
    """ZDTaichu5.0 text decoder with a column-parallel LM head.

    ``get_kv_spec`` declares a K/V cache for each full-attention layer and a
    recurrent state page for each GDN layer. Model Runner V2 allocates both
    and ``bind_kv_cache`` binds them.
    """

    def __init__(self, config: ZDTaichu5_0Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)

        self.model = ZDTaichuModel(config)
        self.full_attention_layers = config.full_attention_layers
        self.linear_attention_layers = config.linear_attention_layers
        self.first_attention_layer = f"layers.{self.full_attention_layers[0]}.self_attn"

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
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
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata: Any = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                "ZDTaichu5.0 on Neuron does not support prompt embeddings. "
                "Give input_ids."
            )
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported for ZDTaichu5.0. "
                "Disable speculative decoding."
            )
        positions = positions.to(torch.int32)
        attn_meta = attn_metadata[self.first_attention_layer]
        is_decode = _is_decode(attn_meta)
        valid = _valid_tokens(attn_meta)

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if not is_decode and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than and a multiple of "
                f"world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids,
            positions,
            valid,
            attn_metadata=attn_metadata,
            is_decode=is_decode,
            rank=rank,
        )
        if sampling_positions is None:
            hidden_for_logits = hidden_states
        else:
            hidden_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_for_logits)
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
    def from_configs(cls, hf_config: Any, neuron_config: NeuronConfig):
        config = ZDTaichu5_0Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV cache and recurrent state ------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare one cache entry for each decoder layer, in layer order."""
        layers: list = []
        for layer in self.model.layers:
            if layer.layer_type == "full_attention":
                attn = layer.self_attn
                layers.append(
                    LayerSpec(
                        name=attn.layer_name,
                        num_kv_heads=attn.num_kv_heads_per_rank,
                        head_size=attn.head_dim,
                        dtype=attn.dtype,
                    )
                )
            else:
                layers.append(layer.linear_attn.recurrent_layer_spec())
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K/V caches of the attention layers and the GDN state views.

        Raises:
            ValueError: The KV block size is not a power of two (see
                ``_check_decode_block_size``), or a state view does not have
                the shape or the dtype of ``gdn_state_layout``.
        """
        from vllm_neuron.functional.recurrent_state import (
            prepare_mamba_state_cache_access,
        )

        for layer in self.model.layers:
            if layer.layer_type == "full_attention":
                attn = layer.self_attn
                views = kv_caches.get(attn.layer_name)
                if views is None:
                    raise KeyError(
                        f"KV cache for layer {attn.layer_name} not initialized"
                    )
                if len(views) != 2:
                    raise ValueError(
                        f"Layer {attn.layer_name} needs a K and a V cache, but "
                        f"got {len(views)} tensors."
                    )
                if views[0].dtype != attn.dtype:
                    raise NotImplementedError(
                        f"KV cache dtype {views[0].dtype} is not supported for "
                        f"ZDTaichu5.0. Use kv_cache_dtype='auto' ({attn.dtype})."
                    )
                # [num_blocks, nkh, block_size, d]
                _check_decode_block_size(views[0].shape[2])
                attn.k_cache, attn.v_cache = views[0], views[1]
                continue

            gdn = layer.linear_attn
            views = kv_caches.get(gdn.layer_name)
            if views is None:
                raise KeyError(
                    f"State cache for layer {gdn.layer_name} not initialized"
                )
            if len(views) != len(gdn.state_shapes):
                raise ValueError(
                    f"The state cache of {gdn.layer_name} has {len(views)} views. "
                    f"It needs {len(gdn.state_shapes)}."
                )
            for view, shape, dtype in zip(
                views, gdn.state_shapes, gdn.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {gdn.layer_name} has the shape "
                        f"{tuple(view.shape[1:])} and the dtype {view.dtype}. "
                        f"It needs {tuple(shape)} and {dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            gdn.state_cache_bases = tuple(bases)
            gdn.state_cache_layout = layout

    # -- Weight loading --------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the parameter name -> checkpoint key(s) mapping."""
        return checkpoint_mappings(self.config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder weights from the ZDTaichu5.0 checkpoint.

        The loader reads the ``language_model.*`` tensors only and casts each
        tensor to the dtype of its parameter. The GDN decay parameters stay
        FP32.
        """
        mappings = self.checkpoint_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        self.move_constants(device)

    def move_constants(self, device: torch.device) -> None:
        """Put the GDN kernel constants on the device of the weights."""
        for i in self.linear_attention_layers:
            gdn = self.model.layers[i].linear_attn
            gdn.cte_mask_pack = GDN.build_gdn_mask_pack().to(device)

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Do nothing during CPU compile. Tracing does not need the weights."""
        return None
