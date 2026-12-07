# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Limite BF16 Implementation
==========================

Implementation of Limite for the native Neuron backend. The structure follows
the BF16 Llama model in ``vllm_neuron/model/llama3/model.py``.

Limite is a dense GQA decoder (10 Q heads, 2 KV heads, head_dim 128) with
these model-specific parts:

- Gain-free RMS norms. The epsilon is the float32 machine epsilon, because
  ``F.rms_norm`` with ``eps=None`` uses the epsilon of its float32 compute
  type, also for BF16 input.
- Local layers use a sliding window and interleaved partial RoPE. Global
  layers use no position encoding (NoPE).
- Value embeddings (VE): a second token lookup that is added to V with a
  sigmoid gate.
- Exclusive self attention (XSA): the attention output loses a learned part
  of its projection on the current value direction.
- A per-head sigmoid gate on the attention output.
- Four learned residual scales in each decoder layer.
- MUDD dense connections: some layers mix earlier hidden states into the
  attention input and the residual base.
- A sigmoid soft cap on the final logits: ``a * sigmoid((x + b) / c)``.

The fused attention megakernels cannot express VE, XSA or the output gate
between the attention core and the output projection. Thus, this file
calculates Q, K and V in torch, and it sends only the attention core to the
NKI kernels:

- Prefill: ``NF.flash_attention`` (``attention_cte``), once per sequence.
  Chunked prefill and prefix caching use ``NF.segmented_attention``.
- Decode: ``paged_decode_attention`` of ``paged_decode_kernel.py`` in this
  folder (``attention_tkg`` with a block KV cache).
- MLP: ``NF.mlp``.

Each of these functions has a torch fallback with the same mask rules. A local layer
sees 1025 keys (``0 <= q - k <= 1024``), so it passes ``window + 1`` to the
NF functions. The segmented kernel needs a window that divides by the block
size, so a local layer uses the torch fallback of ``NF.segmented_attention``.

Supported parallelism: TP (with SP in prefill).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep it in another model.
  # <-- MODEL-SPECIFIC: ...    Limite-specific. Change it for another model.

PARALLELISM SHARDING:
  Attention: Q heads and KV heads are sharded. num_key_value_heads must
             divide by the TP degree.
  MLP:       The intermediate dimension is sharded.
  VE:        The value embedding table is sharded by KV head (columns).
  MUDD:      Replicated. MUDD operates per token on the SP chunk.
"""

import logging
import struct
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig

from .config import LimiteConfig
from .paged_decode_kernel import paged_decode_attention

logger = logging.getLogger(__name__)

# <-- MODEL-SPECIFIC: F.rms_norm(x, (D,)) with eps=None uses the epsilon of
# the float32 compute type, also for BF16 input.
_RMS_EPS = torch.finfo(torch.float32).eps


# =============================================================================
# Section 1: Weight loaders
# <-- MODEL-SPECIFIC: Limite folds scalar scales into the projections and
# keeps its small parameters in float32.
# =============================================================================


def scaled_fused_qkv_loader(
    q_size: int, kv_size: int, num_shards: int, num_kv_replicas: int = 1
) -> SafetensorsWeightLoader:
    """Fuse Q/K/V, shard them by head, and fold ``qkv_scale`` into the result.

    The mapping must give four keys: q, k, v and the 0-dim ``qkv_scale``.
    The fold uses the HF eval expression
    ``(scale.float().view(()) * weight).to(bfloat16)`` on the BF16 weight.

    Example:
        >>> loader = scaled_fused_qkv_loader(640, 128, num_shards=2)
        >>> # set_weight_loader(attn.qkv_proj_weight, loader)
    """
    fused = fused_qkv_weight_loader(
        q_size=q_size,
        kv_size=kv_size,
        shard_dim=1,
        num_shards=num_shards,
        is_storage_transposed=True,
        num_kv_replicas=num_kv_replicas,
    )

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 4:
            raise ValueError(
                f"The QKV loader received {len(slices)} slices. "
                "Map q_proj, k_proj, v_proj and qkv_scale to this parameter."
            )
        weight = fused.load(slices[:3], rank).to(torch.bfloat16)
        scale = slices[3][...]
        return (scale.to(torch.float32).view(()) * weight).to(torch.bfloat16)

    return SafetensorsWeightLoader(transform=transform)


def scaled_row_parallel_loader(
    shard_size: int, num_shards: int
) -> SafetensorsWeightLoader:
    """Shard ``o_proj`` on its input dimension and fold ``o_scale`` into it.

    The mapping must give two keys: ``o_proj.weight`` and the 0-dim
    ``o_scale``. The result has the shape ``[in / num_shards, out]``.

    Example:
        >>> loader = scaled_row_parallel_loader(640, num_shards=2)
    """
    shard = sharding_weight_loader(
        shard_dim=0,
        shard_size=shard_size,
        num_shards=num_shards,
        is_storage_transposed=True,
    )

    def transform(slices: list, rank: int) -> torch.Tensor:
        if len(slices) != 2:
            raise ValueError(
                f"The O loader received {len(slices)} slices. "
                "Map o_proj and o_scale to this parameter."
            )
        weight = shard.load(slices[:1], rank).to(torch.bfloat16)
        scale = slices[1][...]
        return (scale.to(torch.float32).view(()) * weight).to(torch.bfloat16)

    return SafetensorsWeightLoader(transform=transform)


def row_block_loader(
    rows_per_rank: int, dtype: torch.dtype = torch.float32
) -> SafetensorsWeightLoader:
    """Load the rows ``[rank * rows_per_rank, (rank + 1) * rows_per_rank)``.

    Use this loader for per-head parameters such as ``xsa_alpha``,
    ``attn_gate`` and ``ve_gate``.

    Example:
        >>> loader = row_block_loader(5)  # 5 heads on each rank
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        start = rank * rows_per_rank
        return slices[0][start : start + rows_per_rank].to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def column_block_loader(
    cols_per_rank: int, dtype: torch.dtype = torch.bfloat16
) -> SafetensorsWeightLoader:
    """Load the columns ``[rank * cols_per_rank, (rank + 1) * cols_per_rank)``.

    Use this loader for the value embedding table, which is sharded by KV head.

    Example:
        >>> loader = column_block_loader(128)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        start = rank * cols_per_rank
        return slices[0][:, start : start + cols_per_rank].to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def replicated_loader(dtype: torch.dtype = torch.float32) -> SafetensorsWeightLoader:
    """Load the full tensor on each rank and cast it to ``dtype``.

    Example:
        >>> loader = replicated_loader(torch.float32)
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return slices[0][...].to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def stacked_scalar_loader(
    dtype: torch.dtype = torch.float32,
) -> SafetensorsWeightLoader:
    """Stack 0-dim checkpoint tensors into one 1-D parameter.

    Example:
        >>> loader = stacked_scalar_loader()  # 4 residual scales -> shape [4]
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        return torch.stack([s[...].to(dtype).reshape(()) for s in slices])

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 2: Norm and RoPE
# <-- MODEL-SPECIFIC
# =============================================================================


def limite_rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Gain-free RMS norm in float32 with the float32 epsilon.

    Example:
        >>> y = limite_rms_norm(torch.randn(4, 1280, dtype=torch.bfloat16))
    """
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + _RMS_EPS)).to(x.dtype)


class LimiteRope(NamedTuple):
    """The RoPE settings as Python scalars. The graph builds each tensor."""

    base: float
    n_pairs: int
    head_dim: int
    # The linspace step, rounded to float32 as torch.linspace does.
    step: float


def limite_rope_frequency(config: LimiteConfig) -> LimiteRope:
    """Return the RoPE settings of ``config``.

    Example:
        >>> rope = limite_rope_frequency(LimiteConfig())
    """
    n_pairs = int(config.rope_n_pairs)
    step = 0.0
    if n_pairs > 1:
        # Round with struct and not with a tensor. The loader can build the
        # model under a meta device context, and a meta tensor has no value.
        step = struct.unpack("f", struct.pack("f", 1.0 / (n_pairs - 1)))[0]
    return LimiteRope(
        base=float(config.rope_base_local),
        n_pairs=n_pairs,
        head_dim=int(config.head_dim),
        step=step,
    )


def limite_rope_lane_frequency(rope: LimiteRope, device: torch.device) -> torch.Tensor:
    """Compute the float32 RoPE frequency of each lane, with the shape ``[head_dim]``.

    The values are ``(1 / base) ** linspace(0, 1, n_pairs)``, with each value
    repeated for the two lanes of a pair. The lanes after ``2 * n_pairs`` have
    frequency 0, so they do not rotate. The function builds the values from
    ``arange``, as llama3 does, and puts no tensor constant into the graph.
    The server traces the graph in forked lanes and restores it from a
    package, and a tensor constant is not safe on that path. The exponent uses
    the two-sided formula of ``torch.linspace`` in float32.

    Example:
        >>> freq = limite_rope_lane_frequency(limite_rope_frequency(LimiteConfig()), "cpu")
    """
    lane = torch.arange(rope.head_dim, dtype=torch.int32, device=device)
    pair = torch.div(lane, 2, rounding_mode="floor").to(torch.float32)
    if rope.n_pairs > 1:
        low = pair * rope.step
        high = 1.0 - (float(rope.n_pairs - 1) - pair) * rope.step
        exponent = torch.where(pair < float(rope.n_pairs // 2), low, high)
    else:
        exponent = torch.zeros_like(pair)
    frequency = torch.pow(1.0 / rope.base, exponent)
    return torch.where(lane < 2 * rope.n_pairs, frequency, torch.zeros_like(frequency))


def limite_rope_cos_sin(
    positions: torch.Tensor, rope: LimiteRope, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the RoPE factors with the shape ``[T, head_dim]``.

    The odd lanes of the sine have a negative sign, so that
    ``cos * x + sin * swap_pairs(x)`` gives the interleaved rotation.

    Example:
        >>> rope = limite_rope_frequency(LimiteConfig())
        >>> cos, sin = limite_rope_cos_sin(torch.arange(8), rope, torch.bfloat16)
    """
    freq = limite_rope_lane_frequency(rope, positions.device)
    theta = positions.to(torch.float32).unsqueeze(-1) * freq
    # The sign is +1 on the even lanes and -1 on the odd lanes.
    lane = torch.arange(rope.head_dim, dtype=torch.int32, device=positions.device)
    sign = (1 - 2 * torch.remainder(lane, 2)).to(dtype)
    return theta.cos().to(dtype), theta.sin().to(dtype) * sign


def _swap_pairs(x: torch.Tensor) -> torch.Tensor:
    """Return ``y`` with ``y[2i] = x[2i + 1]`` and ``y[2i + 1] = x[2i]``."""
    return torch.stack((x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)


def limite_apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply the interleaved rotation. ``cos`` and ``sin`` broadcast to ``x``.

    Example:
        >>> q = limite_apply_rotary(q, cos[:, None, :], sin[:, None, :])
    """
    return cos * x + sin * _swap_pairs(x)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP collectives) +
#        MODEL-SPECIFIC (VE, QK norm, RoPE/NoPE, window, XSA, output gate)
# =============================================================================


class LimiteAttention(nn.Module):
    """GQA attention with VE, XSA and an output gate on a paged KV cache.

    >>> PARALLELISM: TP <<<
    - Q heads and KV heads are sharded across TP ranks.
    - Prefill: all-gather input -> attention -> O proj -> reduce-scatter.
    - Decode: attention -> O proj -> all-reduce.
    """

    def __init__(self, config: LimiteConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.scaling = float(config.attention_softmax_scale)

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.num_key_value_heads % self.world_size != 0:
            raise ValueError(
                f"num_key_value_heads ({config.num_key_value_heads}) does not "
                f"divide by the TP degree ({self.world_size}). Use a TP degree "
                "that divides num_key_value_heads."
            )
        self.num_heads_per_rank = config.num_attention_heads // self.world_size
        self.num_kv_heads_per_rank = config.num_key_value_heads // self.world_size
        self.num_kv_groups = self.num_heads_per_rank // self.num_kv_heads_per_rank

        # <-- MODEL-SPECIFIC: Layer kind
        is_global = config.is_global_layer(layer_idx)
        self.window = None if is_global else int(config.sliding_window)
        self.applies_rope = not (is_global and config.global_nope)
        self.has_ve = layer_idx in set(config.ve_layers)
        self.has_xsa = bool(config.xsa) and layer_idx in set(config.xsa_layers)
        self.xsa_eps = float(config.xsa_normalize_eps)
        self.attn_gate_channels = int(config.attn_gate_channels)
        self.attn_gate_scale = float(config.attn_gate_scale)
        self.ve_gate_channels = int(config.ve_gate_channels)
        self.ve_gate_scale = float(config.ve_gate_scale)

        # >>> PARALLELISM: QKV and O weight shapes for TP <<<
        self.q_size = self.num_heads_per_rank * self.head_dim
        self.kv_size = self.num_kv_heads_per_rank * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        set_weight_loader(
            self.qkv_proj_weight,
            scaled_fused_qkv_loader(self.q_size, self.kv_size, self.world_size),
        )
        set_weight_loader(
            self.o_proj_weight,
            scaled_row_parallel_loader(self.q_size, self.world_size),
        )

        # <-- MODEL-SPECIFIC: Small float32 parameters, sharded by head
        if self.has_xsa:
            self.xsa_alpha = nn.Parameter(
                torch.empty(self.num_heads_per_rank, dtype=torch.float32)
            )
            set_weight_loader(self.xsa_alpha, row_block_loader(self.num_heads_per_rank))
        if self.attn_gate_channels:
            self.attn_gate = nn.Parameter(
                torch.empty(
                    self.num_heads_per_rank,
                    self.attn_gate_channels,
                    dtype=torch.float32,
                )
            )
            set_weight_loader(self.attn_gate, row_block_loader(self.num_heads_per_rank))
        if self.has_ve:
            # The checkpoint stores ve_stored_heads rows. HF uses the first
            # num_key_value_heads rows, and this rank uses its own KV heads.
            self.ve_gate = nn.Parameter(
                torch.empty(
                    self.num_kv_heads_per_rank,
                    self.ve_gate_channels,
                    dtype=torch.float32,
                )
            )
            set_weight_loader(
                self.ve_gate, row_block_loader(self.num_kv_heads_per_rank)
            )

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        value_embeds: torch.Tensor | None,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        """Run attention. ``hidden_states`` is the SP chunk in prefill.

        ``position_embeddings``, ``value_embeds`` and ``positions`` always
        cover all tokens of the step.
        """
        # >>> PARALLELISM: All-gather from SP before attention <<<
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = self._attend(
            hidden_states.to(self.dtype),
            position_embeddings,
            value_embeds,
            positions,
            attn_metadata[self.layer_name],
            is_decode,
        )

        # >>> PARALLELISM: Combine the TP partial sums <<<
        if self.world_size > 1:
            if is_decode:
                self.tp_group.all_reduce(output)
            else:
                output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    def _write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write K/V with the shape ``[T, kv_heads, D]`` into the paged cache.

        A padding token has the slot -1 (``PAD_SLOT_ID``). ``paged_slot_indices``
        sends it, and any slot outside the cache, to the null block 0.
        """
        tokens = k.shape[0]
        blocks, offsets = paged_slot_indices(
            slot_mapping.to(torch.long), block_size, self.k_cache.shape[0]
        )
        block_indices = blocks.repeat(self.num_kv_heads_per_rank)
        position_indices = offsets.repeat(self.num_kv_heads_per_rank)
        head_indices = torch.arange(
            self.num_kv_heads_per_rank, dtype=torch.long, device=k.device
        ).repeat_interleave(tokens)

        k_flat = k.transpose(0, 1).reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.transpose(0, 1).reshape(-1, self.head_dim).to(self.v_cache.dtype)
        self.k_cache.index_put_((block_indices, head_indices, position_indices), k_flat)
        self.v_cache.index_put_((block_indices, head_indices, position_indices), v_flat)

    def _attend_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_seqs: int,
        window_keys: int | None,
    ) -> torch.Tensor:
        """Run ``NF.flash_attention`` once per sequence. Return ``[T, Hq, D]``.

        The kernel uses index positions. Each padding token comes after the
        real tokens of its sequence, so no real query sees a padding key.
        """
        tokens = q.shape[0]
        q_per_seq = tokens // num_seqs
        outputs = []
        for seq in range(num_seqs):
            rows = slice(seq * q_per_seq, (seq + 1) * q_per_seq)
            # Q [Hq, D, S], K [kvh, D, S], V [kvh, S, D]. The kernel maps Q head
            # i to KV head i // g (native GQA).
            out = NF.flash_attention(
                q[rows].permute(1, 2, 0),
                k[rows].permute(1, 2, 0),
                v[rows].permute(1, 0, 2),
                scale=self.scaling,
                causal_mask=True,
                sliding_window=window_keys,
                tp_q=False,
                tp_out=True,
            )  # [Hq, D, S]
            outputs.append(out.permute(2, 0, 1))
        return outputs[0] if num_seqs == 1 else torch.cat(outputs, dim=0)

    def _attend_segmented_prefill(
        self,
        q: torch.Tensor,
        block_table: torch.Tensor,
        layer_metadata: dict,
        window_keys: int | None,
    ) -> torch.Tensor:
        """Run ``NF.segmented_attention`` over the cache. Return ``[T, Hq, D]``.

        Step 4 wrote the K/V of this chunk into the cache, so the kernel reads
        the prior tokens and the chunk from the cache.
        """
        out = NF.segmented_attention(
            q.transpose(0, 1),  # [Hq, S, D]
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            block_tables=block_table,
            prior_tokens=layer_metadata["cached_seq_len"],
            block_size=layer_metadata["block_size"],
            kv_segment_size=layer_metadata["kv_segment_size"],
            scale=self.scaling,
            tp_q=True,
            tp_out=True,
            sliding_window=window_keys,
        )  # [Hq, D, S]
        return out.permute(2, 0, 1)

    def _attend_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        window_keys: int | None,
    ) -> torch.Tensor:
        """Run ``paged_decode_attention``. Return ``[T, Hq, D]``.

        The kernel reads the cache keys before ``positions[b, 0]`` and the K/V
        of this step. The mask removes the slot that Step 4 wrote, so the
        order of the cache write and the cache read has no effect. A padding
        row sees its own key only, and the model runner discards its output.
        """
        tokens, num_heads, d = q.shape
        num_seqs = block_table.shape[0]
        q_per_seq = tokens // num_seqs
        kvh = self.num_kv_heads_per_rank
        out = paged_decode_attention(
            q.reshape(num_seqs, q_per_seq, num_heads, d),
            k.reshape(num_seqs, q_per_seq, kvh, d),
            v.reshape(num_seqs, q_per_seq, kvh, d),
            self.k_cache,
            self.v_cache,
            block_table,
            positions.reshape(num_seqs, q_per_seq),
            scale=self.scaling,
            sliding_window=window_keys,
        )  # [B, S, Hq, D]
        return out.reshape(tokens, num_heads, d)

    def _attend(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        value_embeds: torch.Tensor | None,
        positions: torch.Tensor,
        layer_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        kvh, g, d = self.num_kv_heads_per_rank, self.num_kv_groups, self.head_dim

        # -- Step 1: QKV projection (qkv_scale is folded into the weight) ----
        qkv = torch.matmul(hidden_states, self.qkv_proj_weight)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.reshape(tokens, self.num_heads_per_rank, d)
        k = k.reshape(tokens, kvh, d)
        v = v.reshape(tokens, kvh, d)

        # -- Step 2: Value embeddings -----------------------------------------
        # <-- MODEL-SPECIFIC: v += scale * sigmoid(h[:, :C] @ ve_gate^T) * ve
        if self.has_ve and value_embeds is not None:
            gate_logits = torch.matmul(
                hidden_states[:, : self.ve_gate_channels],
                self.ve_gate.to(self.dtype).transpose(0, 1),
            )
            gate = self.ve_gate_scale * torch.sigmoid(gate_logits)
            v = v + gate.unsqueeze(-1) * value_embeds.to(v.dtype)
        current_v = v

        # -- Step 3: QK norm and RoPE (local layers only) ---------------------
        q = limite_rms_norm(q)
        k = limite_rms_norm(k)
        if self.applies_rope:
            cos, sin = position_embeddings
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            q = limite_apply_rotary(q, cos, sin)
            k = limite_apply_rotary(k, cos, sin)

        # -- Step 4: Update the paged KV cache --------------------------------
        block_size = layer_metadata["block_size"]
        self._write_kv_cache(k, v, layer_metadata["slot_mapping"], block_size)

        # -- Step 5: Attention core (NKI kernels) -----------------------------
        block_table = layer_metadata["block_table_tensor"]
        if block_table.dim() == 1:
            block_table = block_table.unsqueeze(0)
        # <-- MODEL-SPECIFIC: A local query sees 0 <= q - k <= window, thus
        # window + 1 keys. The NF functions count the query in the window.
        window_keys = None if self.window is None else self.window + 1
        if is_decode:
            attn = self._attend_decode(q, k, v, positions, block_table, window_keys)
        elif layer_metadata.get("kv_segment_size"):
            attn = self._attend_segmented_prefill(
                q, block_table, layer_metadata, window_keys
            )
        else:
            attn = self._attend_prefill(q, k, v, block_table.shape[0], window_keys)
        # [T, Hq, D] -> [T, kvh, g, D]
        attn = attn.reshape(tokens, kvh, g, d)

        # -- Step 6: Exclusive self attention ---------------------------------
        # <-- MODEL-SPECIFIC: out -= tanh(alpha) * <out, v_hat> * v_hat
        if self.has_xsa:
            v_dir = F.normalize(current_v.float(), dim=-1, eps=self.xsa_eps).unsqueeze(
                2
            )
            projection = (attn.float() * v_dir).sum(-1, keepdim=True)
            alpha = torch.tanh(self.xsa_alpha.float()).reshape(1, kvh, g, 1)
            attn = attn - (alpha * projection * v_dir).to(attn.dtype)
        attn = attn.reshape(tokens, self.num_heads_per_rank, d)

        # -- Step 7: Per-head output gate -------------------------------------
        if self.attn_gate_channels:
            gate_logits = torch.matmul(
                hidden_states[:, : self.attn_gate_channels],
                self.attn_gate.to(self.dtype).transpose(0, 1),
            )
            gate = self.attn_gate_scale * torch.sigmoid(gate_logits)
            attn = attn * gate.to(attn.dtype).unsqueeze(-1)

        # -- Step 8: Output projection (o_scale is folded into the weight) ---
        return torch.matmul(attn.reshape(tokens, self.q_size), self.o_proj_weight)


# =============================================================================
# Section 4: MLP (Dense)
# =============================================================================


class LimiteMLP(nn.Module):
    """SwiGLU MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP).
    - Decode: compute -> all-reduce.
    """

    def __init__(self, config: LimiteConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) does not divide "
                f"by the TP degree ({self.world_size}). Use a smaller TP degree."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        h, i, dtype = (
            config.hidden_size,
            self.intermediate_size_per_rank,
            config.torch_dtype,
        )
        self.gate_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(i, h, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=i,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=i,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: silu(gate) * up, then down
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
# Section 5: MUDD dense connections
# <-- MODEL-SPECIFIC: Replicated and per token, so it runs on the SP chunk.
# =============================================================================


class LimiteMudd(nn.Module):
    """Mix earlier hidden states into the attention input and residual base."""

    def __init__(self, config: LimiteConfig):
        super().__init__()
        self.dtype = config.torch_dtype
        layers, taps, inter = (
            config.num_hidden_layers,
            config.mudd_taps,
            config.mudd_inter,
        )
        self.dense1 = nn.Parameter(
            torch.empty(inter, config.hidden_size, dtype=torch.float32)
        )
        self.dense2 = nn.Parameter(
            torch.empty(layers, taps, inter, dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.empty(layers, taps, dtype=torch.float32))
        self.dense2_mlp = nn.Parameter(
            torch.empty(layers, taps, inter, dtype=torch.float32)
        )
        self.bias_mlp = nn.Parameter(torch.empty(layers, taps, dtype=torch.float32))
        for param in self.parameters():
            set_weight_loader(param, replicated_loader(torch.float32))

    def _mix(
        self,
        taps: list[torch.Tensor],
        inner: torch.Tensor,
        dense2: torch.Tensor,
        bias: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        count = len(taps)
        weights = torch.matmul(
            inner, dense2[layer_idx, :count].to(self.dtype).transpose(0, 1)
        )
        weights = weights + bias[layer_idx, :count].to(self.dtype)
        output = weights[..., 0:1] * taps[0]
        for index in range(1, count):
            output = output + weights[..., index : index + 1] * taps[index]
        return output

    def forward(
        self, taps: list[torch.Tensor], current: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(attention_mix, residual_base)`` for one MUDD layer."""
        inner = F.gelu(
            torch.matmul(
                limite_rms_norm(current), self.dense1.to(self.dtype).transpose(0, 1)
            )
        )
        return (
            self._mix(taps, inner, self.dense2, self.bias, layer_idx),
            self._mix(taps, inner, self.dense2_mlp, self.bias_mlp, layer_idx),
        )


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class LimiteDecoderLayer(nn.Module):
    """One decoder layer with learned residual scales.

    mixed  = r0 * residual_base + r1 * attn(attention_input)
    output = r2 * mixed + r3 * mlp(rms(mixed))
    """

    def __init__(self, config: LimiteConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.self_attn = LimiteAttention(config, layer_idx)
        self.mlp = LimiteMLP(config)
        # Order: resid_lambda_attn, post_lambda_attn, resid_lambda_mlp,
        # post_lambda_mlp.
        self.residual_lambdas = nn.Parameter(torch.empty(4, dtype=torch.float32))
        set_weight_loader(self.residual_lambdas, stacked_scalar_loader())

    def forward(
        self,
        attention_input: torch.Tensor,
        residual_base: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        value_embeds: torch.Tensor | None,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_decode: bool,
    ) -> torch.Tensor:
        attn_output = self.self_attn(
            attention_input,
            position_embeddings,
            value_embeds,
            positions,
            attn_metadata,
            is_decode,
        )
        scales = self.residual_lambdas.to(self.dtype)
        mixed = scales[0] * residual_base + scales[1] * attn_output
        mlp_output = self.mlp(limite_rms_norm(mixed), is_prefill=not is_decode)
        return scales[2] * mixed + scales[3] * mlp_output


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class LimiteModel(nn.Module):
    """Limite transformer backbone.

    >>> PARALLELISM: SP <<<
    Prefill: the embedding gives the SP chunk of this rank. The norms, MUDD
    and the residual scales operate per token on that chunk. The final
    all-gather gives the full sequence.
    """

    def __init__(self, config: LimiteConfig):
        super().__init__()
        self.config = config
        self.dtype = config.torch_dtype

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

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

        # <-- MODEL-SPECIFIC: Value embedding table, sharded by KV head.
        self.num_kv_heads_per_rank = config.num_key_value_heads // self.world_size
        self.ve_dim = int(config.ve_dim)
        self.has_ve = bool(config.ve_layers)
        if self.has_ve:
            if config.ve_stored_heads < config.num_key_value_heads:
                raise ValueError(
                    f"ve_stored_heads ({config.ve_stored_heads}) is smaller than "
                    f"num_key_value_heads ({config.num_key_value_heads}). "
                    "This checkpoint layout is not supported."
                )
            if self.ve_dim > config.head_dim:
                raise ValueError(
                    f"ve_dim ({self.ve_dim}) is larger than head_dim "
                    f"({config.head_dim}). This checkpoint layout is not supported."
                )
            self.value_embeds_weight = nn.Parameter(
                torch.empty(
                    config.vocab_size,
                    self.num_kv_heads_per_rank * self.ve_dim,
                    dtype=config.torch_dtype,
                )
            )
            set_weight_loader(
                self.value_embeds_weight,
                column_block_loader(self.num_kv_heads_per_rank * self.ve_dim),
            )

        self.layers = nn.ModuleList(
            [LimiteDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.mudd = LimiteMudd(config) if config.mudd and config.mudd_tap_idx else None
        self.retained_taps = set(config.retained_taps())
        self.rope = limite_rope_frequency(config)

    def _value_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        if not self.has_ve:
            return None
        tokens = input_ids.shape[0]
        embeds = F.embedding(input_ids, self.value_embeds_weight).reshape(
            tokens, self.num_kv_heads_per_rank, self.ve_dim
        )
        if self.ve_dim < self.config.head_dim:
            embeds = F.pad(embeds, (0, self.config.head_dim - self.ve_dim))
        return embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer_metadata = attn_metadata["layers.0.self_attn"]
        is_decode = (
            layer_metadata["max_query_len"] <= layer_metadata["decode_token_threshold"]
        )
        is_prefill = not is_decode

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        hidden_states = limite_rms_norm(hidden_states)

        # The VE lookup and RoPE cover all tokens. Attention uses them after
        # its all-gather.
        value_embeds = self._value_embeddings(input_ids)
        position_embeddings = limite_rope_cos_sin(positions, self.rope, self.dtype)

        history = {0: hidden_states} if 0 in self.retained_taps else {}
        for layer_idx, layer in enumerate(self.layers):
            taps = self.config.tap_indices(layer_idx)
            if taps is not None and self.mudd is not None:
                tap_values = [
                    history[tap] if tap != layer_idx else hidden_states for tap in taps
                ]
                attention_mix, residual_base = self.mudd(
                    tap_values, hidden_states, layer_idx
                )
                attention_input = limite_rms_norm(attention_mix)
            else:
                attention_input = limite_rms_norm(hidden_states)
                residual_base = hidden_states

            hidden_states = layer(
                attention_input,
                residual_base,
                position_embeddings,
                value_embeds,
                positions,
                attn_metadata,
                is_decode,
            )
            if layer_idx + 1 in self.retained_taps:
                history[layer_idx + 1] = hidden_states

        hidden_states = limite_rms_norm(hidden_states)

        # >>> PARALLELISM: SP - all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


class LimiteForCausalLM(nn.Module):
    """Limite model with a tied LM head and a sigmoid soft cap on the logits."""

    def __init__(self, config: LimiteConfig):
        super().__init__()
        self.config = config
        self.model = LimiteModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        softcap = dict(config.softcap_logits)
        self.softcap_a = float(softcap["a"])
        self.softcap_b = float(softcap["b"])
        self.softcap_c = float(softcap["c"])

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
                f"vocab_size ({config.vocab_size}) does not divide by the TP "
                f"degree ({self.world_size}). Use a TP degree that divides it."
            )
        # <-- MODEL-SPECIFIC: Tied LM head. load_weights maps it to the
        # embedding key.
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

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the BF16 LM head, then the float32 sigmoid soft cap."""
        logits = self.lm_head(hidden_states).float()
        return self.softcap_a * torch.sigmoid(
            (logits + self.softcap_b) / self.softcap_c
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
                "Limite does not accept inputs_embeds. The value embeddings "
                "need input_ids. Send token IDs."
            )

        positions = positions.to(torch.int32)

        layer_metadata = attn_metadata["layers.0.self_attn"]
        is_prefill = (
            layer_metadata["max_query_len"] > layer_metadata["decode_token_threshold"]
        )
        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) must be larger than world_size "
                f"({self.world_size}) and divide by it for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.compute_logits(hidden_states_for_logits)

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
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = LimiteConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        # The model applies the window mask itself, so each layer keeps a full
        # cache. sliding_window_size stays None.
        layers = []
        for i, layer in enumerate(self.model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_kv_heads_per_rank,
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
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the map from each parameter name to its checkpoint key(s)."""
        return limite_weight_mappings(self.config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the checkpoint. Each loader gives the final dtype."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        ).state_dict
        self.load_state_dict(rank_sharded, strict=False, assign=True)
        assert_no_meta_parameters(self)


def limite_weight_mappings(config: LimiteConfig) -> dict[str, str | list[str]]:
    """Return the map from each LimiteForCausalLM parameter to checkpoint keys.

    Example:
        >>> mappings = limite_weight_mappings(LimiteConfig(num_hidden_layers=2))
    """
    mappings: dict[str, str | list[str]] = {}
    ve_layers = set(config.ve_layers)
    xsa_layers = set(config.xsa_layers) if config.xsa else set()
    for i in range(config.num_hidden_layers):
        prefix = f"model.layers.{i}"
        attn = f"{prefix}.self_attn"
        mappings[f"{attn}.qkv_proj_weight"] = [
            f"{attn}.q_proj.weight",
            f"{attn}.k_proj.weight",
            f"{attn}.v_proj.weight",
            f"{attn}.qkv_scale",
        ]
        mappings[f"{attn}.o_proj_weight"] = [f"{attn}.o_proj.weight", f"{attn}.o_scale"]
        if i in xsa_layers:
            mappings[f"{attn}.xsa_alpha"] = f"{attn}.xsa_alpha"
        if config.attn_gate_channels:
            mappings[f"{attn}.attn_gate"] = f"{attn}.attn_gate"
        if i in ve_layers:
            mappings[f"{attn}.ve_gate"] = f"{attn}.ve_gate"
        mappings[f"{prefix}.mlp.gate_proj_weight"] = f"{prefix}.mlp.gate_proj.weight"
        mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
        mappings[f"{prefix}.mlp.down_proj_weight"] = f"{prefix}.mlp.down_proj.weight"
        mappings[f"{prefix}.residual_lambdas"] = [
            f"{prefix}.resid_lambda_attn",
            f"{prefix}.post_lambda_attn",
            f"{prefix}.resid_lambda_mlp",
            f"{prefix}.post_lambda_mlp",
        ]
    if config.ve_layers:
        mappings["model.value_embeds_weight"] = "model.value_embeds.weight"
    if config.mudd and config.mudd_tap_idx:
        for name in ("dense1", "dense2", "bias", "dense2_mlp", "bias_mlp"):
            mappings[f"model.mudd.{name}"] = f"model.mudd.{name}"
    mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
    # <-- MODEL-SPECIFIC: Tied embeddings. The checkpoint has no lm_head key.
    mappings["lm_head.weight"] = (
        "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
    )
    return mappings


def assert_no_meta_parameters(module: nn.Module) -> None:
    """Raise if a parameter of ``module`` is still on the meta device.

    Example:
        >>> assert_no_meta_parameters(model)
    """
    missing = [name for name, p in module.named_parameters() if p.is_meta]
    if missing:
        raise RuntimeError(
            f"{len(missing)} parameters did not load, for example {missing[:5]}. "
            "Check the checkpoint keys against limite_weight_mappings()."
        )
