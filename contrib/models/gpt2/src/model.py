# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GPT-2 BF16 Implementation
=========================

Implementation of GPT-2 (``GPT2LMHeadModel``) for the Neuron native backend.
The structure follows the dense models of the plugin (TP + SP).

Supported parallelism: TP, SP (prefill).
Reference model: openai-community/gpt2 (12 layers, 12 heads, MHA, head_dim 64).

GPT-2 differs from those models in these items:
  - Learned absolute position embeddings (``wpe``). There is no RoPE.
  - LayerNorm with bias (``ln_1``, ``ln_2``, ``ln_f``), eps 1e-5.
  - Fused ``c_attn`` (Q|K|V) with bias. Conv1D weights are stored [in, out].
    The KV cache holds V without the V bias. The attention adds
    ``b_v @ W_o`` after the output projection.
  - Non-gated MLP: ``c_proj(gelu_tanh(c_fc(x)))``, both with bias.
  - Tied LM head (``lm_head = wte``). The LM head is replicated, because the
    vocabulary (50257) does not divide by the TP degree.

Precision. The weights are BF16, and every kernel gets BF16 inputs. The
residual stream between the blocks is FP32, and each sublayer output is cast
to FP32 for the TP reduction and the residual add. The TP reduction adds the
bias of each row-parallel projection (``attn.c_proj``, ``mlp.c_proj``) one
time: the attention adds bias / TP degree on each rank inside the projection,
and the MLP adds the full bias after the reduction. Each LayerNorm computes in
FP32 and gives its output in BF16. Two products take BF16 values in FP32
arithmetic: the LM head, which gives FP32 logits, and the V-bias term
``b_v @ W_o``.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    GPT-2-specific code.
"""

import torch
import torch.nn.functional as F
from nkilib.core.mlp.mlp_parameters import TKG_BS_SEQLEN_THRESHOLD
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
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import GPT2Config

# =============================================================================
# Section 1: Weight loaders
# <-- MODEL-SPECIFIC: GPT-2 Conv1D layout ([in, out]) and fused Q|K|V columns.
# =============================================================================


def gpt2_c_attn_loader(
    hidden_size: int, q_size_per_rank: int, num_shards: int, is_bias: bool
) -> SafetensorsWeightLoader:
    """Shard the fused GPT-2 ``c_attn`` weight or bias by attention head.

    The checkpoint stores ``c_attn.weight`` as ``[H, 3H]`` with the columns in
    Q|K|V order, and ``c_attn.bias`` as ``[3H]``. Rank ``r`` takes the columns
    of its heads from each of the Q, K and V blocks, and concatenates them in
    Q|K|V order. The bias gets a leading unit dimension (``[1, 3 * q]``).
    """

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "gpt2_c_attn_loader() supports only one tensor"
        src = slices[0]
        r = rank % num_shards
        parts = []
        for block in range(3):
            start = block * hidden_size + r * q_size_per_rank
            end = start + q_size_per_rank
            if is_bias:
                parts.append(src[start:end])
            else:
                parts.append(src[(slice(None), slice(start, end))])
        out = torch.cat(parts, dim=-1)
        return out.unsqueeze(0) if is_bias else out

    return SafetensorsWeightLoader(transform=transform)


def gpt2_bias_shard_loader(shard_size: int, num_shards: int) -> SafetensorsWeightLoader:
    """Shard a 1D bias and return it as ``[1, shard_size]``."""

    def transform(slices, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "gpt2_bias_shard_loader() supports only one tensor"
        start = (rank % num_shards) * shard_size
        return slices[0][start : start + shard_size].unsqueeze(0)

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 2: LayerNorm
# <-- MODEL-SPECIFIC: Full LayerNorm with bias (mean subtraction), FP32 compute.
# =============================================================================


class GPT2LayerNorm(nn.Module):
    """LayerNorm with weight and bias. Computes in FP32.

    The output has the dtype of the weight (BF16). The input can be the FP32
    residual stream.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps
        self.hidden_size = hidden_size

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            hidden_states.to(torch.float32),
            (self.hidden_size,),
            self.weight.to(torch.float32),
            self.bias.to(torch.float32),
            self.eps,
        )
        return out.to(self.weight.dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, QKV bias, no RoPE, output bias split across ranks)
# =============================================================================


class GPT2Attention(nn.Module):
    """Multi-head attention with TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads sharded across TP ranks (MHA: KV heads equal Q heads)
    - Prefill: all-gather → QKV kernel → KV write → flash attention → O proj
      (+ bias / TP) → FP32 reduce-scatter
    - Decode: fused decode attention kernel (+ bias / TP) → KV scatter → FP32
      all-reduce

    <-- MODEL-SPECIFIC:
    - No RoPE. Position information comes from ``wpe`` in the backbone.
    - QKV bias is fused into the QKV kernel and the decode kernel.
    - Each rank adds bias / TP inside the output projection. The output is
      cast to FP32 for the TP reduction and the residual add.
    """

    def __init__(self, config: GPT2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Head sharding (MHA, no KV replication) <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_attention_heads_per_rank

        q_size = self.num_attention_heads_per_rank * self.head_dim
        self.q_size = q_size
        self.kv_size = q_size
        self.qkv_split_indices = [q_size, 2 * q_size]

        self.c_attn_weight = nn.Parameter(
            torch.empty(self.hidden_size, 3 * q_size, dtype=self.dtype)
        )
        self.c_attn_bias = nn.Parameter(torch.empty(1, 3 * q_size, dtype=self.dtype))
        self.c_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        # Replicated. Each rank adds 1 / world_size of it.
        self.c_proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of c_attn and c_proj. <<<
        <-- MODEL-SPECIFIC: Conv1D stores [in, out], so no transpose.
        """
        set_weight_loader(
            self.c_attn_weight,
            gpt2_c_attn_loader(
                self.hidden_size, self.q_size, self.world_size, is_bias=False
            ),
        )
        set_weight_loader(
            self.c_attn_bias,
            gpt2_c_attn_loader(
                self.hidden_size, self.q_size, self.world_size, is_bias=True
            ),
        )
        set_weight_loader(
            self.c_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

    def qkv_bias_without_v(self) -> torch.Tensor:
        """Return the fused Q|K|V bias with zeros in the V block.

        <-- MODEL-SPECIFIC: The softmax weights of a query add up to 1, so the
        V bias adds ``b_v`` to each attention row. ``v_bias_out`` adds this
        term after the output projection. The BF16 KV cache rounds V with an
        error that is relative to the magnitude of V. Without the V bias, the
        cache holds a smaller V. The K bias stays, because it changes the
        scores.
        """
        b = self.c_attn_bias
        q, kv = self.q_size, self.kv_size
        return torch.cat([b[:, : q + kv], torch.zeros_like(b[:, q + kv :])], dim=-1)

    def v_bias_out(self) -> torch.Tensor:
        """Return ``b_v @ W_o`` of this rank in FP32, with shape ``[1, H]``.

        The TP reduction adds the term of each rank, so the sum is the full
        output of the V bias that ``qkv_bias_without_v`` removes.
        """
        b_v = self.c_attn_bias[:, self.q_size + self.kv_size :]
        return b_v.float() @ self.c_proj_weight.float()

    def _output_bias(self) -> torch.Tensor:
        """Return the ``[1, H]`` output bias share of this rank (bias / TP)."""
        return (self.c_proj_bias / self.world_size).unsqueeze(0)

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<"""
        max_query_len = attn_metadata[self.layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[self.layer_name][
            "decode_token_threshold"
        ]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(hidden_states, positions, attn_metadata)

        # >>> PARALLELISM: All-gather from SP <<<
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, attn_metadata)

    # ── Prefill path ──────────────────────────────────────────────────────

    def write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the K/V of the prefill tokens into the paged cache.

        The cache of a rank is ``[num_blocks, nkh, block_size, head_dim]``.
        ``paged_slot_indices`` sends a padding slot (``-1``) to the null block,
        so a padding token never writes over the KV of a live sequence.

        Args:
            k: ``[nkh, T, head_dim]`` keys.
            v: ``[nkh, T, head_dim]`` values (without the V bias).
            slot_mapping: ``[T]`` flat cache slots, ``-1`` for padding.
            block_size: Tokens per cache block.
        """
        nkh = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        # Row i of the flattened K/V is head i // T and token i % T.
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill attention on the full sequence.

        Return the FP32 output of this rank, reduce-scattered to the SP layout.
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape
        nkh = self.num_key_value_heads_per_rank

        # Step 1: Fused QKV projection with bias. No RoPE (no cos/sin caches).
        # The bias has no V block (see qkv_bias_without_v).
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.c_attn_weight,
            bias=self.qkv_bias_without_v(),
            d_head=self.head_dim,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=nkh,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, nkh, self.head_dim).transpose(0, 1)
        v = v.view(tokens, nkh, self.head_dim).transpose(0, 1)

        # Step 2: Update the KV cache
        meta = attn_metadata[self.layer_name]
        block_size = meta["block_size"]
        self.write_kv_cache(k, v, meta["slot_mapping"], block_size)

        # Step 3: Causal attention
        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            # Segmented prefill: attend over the KV cache segments, which hold
            # the tokens of the earlier prefill steps.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=meta["block_table_tensor"],
                prior_tokens=meta.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, Dh, T]
        else:
            attn_output = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dh, T]

        # Step 4: Output projection with bias. Each rank adds bias / world_size,
        # so the TP reduction gives the full bias one time. This agrees with
        # the decode path.
        attn_output = NF.o_proj(
            attn_output.unsqueeze(0), self.c_proj_weight, self._output_bias()
        ).squeeze(0)
        # Add the V bias term in FP32 (see v_bias_out).
        attn_output = attn_output.float() + self.v_bias_out()

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        # Reduce in FP32. GPT2Block adds the result to the FP32 residual.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor | None,
        attn_metadata: object,
    ) -> torch.Tensor:
        """>>> PARALLELISM: Fused decode attention kernel with TP. <<<
        <-- MODEL-SPECIFIC: cos=None and sin=None skip RoPE. QKV bias is fused.

        The call passes vLLM's shared 2D block table. A rank holds more than
        one KV head (6 at TP 2), and ``NF.attention_decode`` builds the
        per-head block table of the kernel from the shared one. The torch
        fallback reads the shared table.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]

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

        assert positions is not None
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

        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.c_attn_weight,
            # Use the same bias as the prefill path, so that each V in the
            # cache has no V bias.
            bias_qkv=self.qkv_bias_without_v(),
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=self.c_proj_weight,
            # Each rank adds 1/world_size of the output bias inside the
            # projection, so the all-reduce gives the full bias once.
            bias_out=self._output_bias(),
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )

        # The kernel returns K_new as [d_head, B, kv_heads, S]. The torch
        # fallback returns [d_head, B * kv_heads, S] in batch-major order.
        # Split the merged axis, because scatter_new_kv reads the 4D layout.
        if K_new.dim() == 3:
            K_new = K_new.view(self.head_dim, B, nkh, S_decode)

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

        # Add the V bias term in FP32 (see v_bias_out).
        output = output.float() + self.v_bias_out()

        # >>> PARALLELISM: TP all-reduce <<<
        # Sum the partial outputs in FP32. GPT2Block adds the result to the
        # FP32 residual.
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (non-gated, gelu tanh, biases)
# =============================================================================


class GPT2MLP(nn.Module):
    """Non-gated MLP with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - c_fc: hidden → intermediate/TP per rank (bias sharded with it)
    - c_proj: intermediate/TP → hidden per rank (bias added after reduction)
    - Prefill: all-gather → compute → reduce-scatter (SP)
    - Decode: compute → all-reduce

    <-- MODEL-SPECIFIC: ``c_proj(gelu_tanh(c_fc(x) + b_fc)) + b_proj``.
    """

    def __init__(self, config: GPT2Config):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        dtype = config.torch_dtype

        self.c_fc_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.c_fc_bias = nn.Parameter(
            torch.empty(1, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.c_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        # Replicated. Added once after the TP reduction.
        self.c_proj_bias = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<
        <-- MODEL-SPECIFIC: Conv1D stores [in, out], so no transpose.
        """
        set_weight_loader(
            self.c_fc_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        set_weight_loader(
            self.c_fc_bias,
            gpt2_bias_shard_loader(self.intermediate_size_per_rank, self.world_size),
        )
        set_weight_loader(
            self.c_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<"""
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # <-- MODEL-SPECIFIC: Non-gated MLP. skip_gate=True ignores gate_w, so
        # pass c_fc for both gate_w and up_w.
        #
        # The kernel routes a call with at most TKG_BS_SEQLEN_THRESHOLD tokens
        # to its decode (TKG) path and a larger call to its prefill (CTE)
        # path. The TKG path reads the dtype of the gate bias to allocate its
        # bias tile, also when it skips the gate projection. Give it the up
        # bias there; with skip_gate the kernel adds no gate bias, so the
        # result does not change. The TKG down projection gives the activation
        # dtype (BF16). The CTE path gets no gate bias and gives an FP32
        # result, which keeps the FP32 accumulation through the TP reduction.
        # The output dtype is a dtype name, as in the plugin's MXFP8 Llama3
        # and Qwen3 MLP calls.
        is_tkg = hidden_states.shape[0] <= TKG_BS_SEQLEN_THRESHOLD
        output = NF.mlp(
            hidden_states,
            self.c_fc_weight,
            self.c_fc_weight,
            self.c_proj_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,
            gate_b=self.c_fc_bias if is_tkg else None,
            up_b=self.c_fc_bias,
            output_dtype=None if is_tkg else "float32",
        ).float()

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        # GPT2Block adds the result to the FP32 residual.
        return output + self.c_proj_bias.float()


# =============================================================================
# Section 5: Decoder Layer
# <-- MODEL-SPECIFIC: pre-norm LayerNorm blocks, sequential residual
# =============================================================================


class GPT2Block(nn.Module):
    """Single GPT-2 block: x + attn(ln_1(x)), then x + mlp(ln_2(x))."""

    def __init__(self, config: GPT2Config, layer_idx: int):
        super().__init__()
        self.ln_1 = GPT2LayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.self_attn = GPT2Attention(config, layer_idx=layer_idx)
        self.ln_2 = GPT2LayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.mlp = GPT2MLP(config)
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
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            attn_metadata=attn_metadata,
        )
        # The residual stream, the attention output and the MLP output are
        # FP32. Add them in FP32.
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Mixed: PARALLELISM (SP embedding) + MODEL-SPECIFIC (wpe, layer stack, ln_f)
# =============================================================================


class GPT2Model(nn.Module):
    """GPT-2 transformer backbone.

    >>> PARALLELISM: SP during prefill — embed → shard → layers → all-gather. <<<
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded token embedding (padded last shard) <<<
        self.wte = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.wte.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.wte.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        # <-- MODEL-SPECIFIC: Learned absolute position embedding, replicated.
        self.wpe = nn.Parameter(
            torch.empty(
                config.max_position_embeddings,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self.layers = nn.ModuleList(
            [
                GPT2Block(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.ln_f = GPT2LayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        # Prefill always uses SP. Decode keeps the full token set.
        sp = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding reduce-scatters for SP <<<
        hidden_states = self.wte(input_ids, scatter_tokens=sp, rank=rank)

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

        # <-- MODEL-SPECIFIC: Add the learned position embedding. A padded
        # token can carry a position outside the table, so clamp the index.
        pos_ids = positions.clamp(0, self.config.max_position_embeddings - 1)
        position_embeds = torch.index_select(self.wpe, 0, pos_ids)
        # >>> PARALLELISM: Use the runtime rank input, as wte does. Then the
        # token shard and the position shard come from one graph input. <<<
        if sp and self.world_size > 1:
            position_embeds = shard_select(position_embeds, 0, self.tp_group, rank=rank)
        # Start the FP32 residual stream. Add the two embeddings in FP32.
        hidden_states = hidden_states.float() + position_embeds.float()

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions=positions, attn_metadata=attn_metadata
            )

        hidden_states = self.ln_f(hidden_states)

        # >>> PARALLELISM: SP — all-gather to the full sequence <<<
        if sp and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: LM Head + Weight Loading
# Mixed: PARALLELISM (replicated LM head) + MODEL-SPECIFIC (tied wte, key map)
# =============================================================================


def checkpoint_prefix(tensor_names: set[str]) -> str:
    """Return the key prefix of a GPT-2 checkpoint (``""`` or ``"transformer."``).

    Example:
        >>> checkpoint_prefix({"wte.weight", "wpe.weight"})
        ''
        >>> checkpoint_prefix({"transformer.wte.weight", "lm_head.weight"})
        'transformer.'
    """
    if "wte.weight" in tensor_names:
        return ""
    if "transformer.wte.weight" in tensor_names:
        return "transformer."
    raise KeyError(
        "GPT-2 checkpoint has no 'wte.weight' or 'transformer.wte.weight'. "
        "Use a GPT2LMHeadModel safetensors checkpoint."
    )


def weight_mappings(num_layers: int, prefix: str) -> dict[str, str]:
    """Map each model parameter name to its GPT-2 checkpoint key.

    The checkpoint attention buffers (``h.N.attn.bias``, ``masked_bias``)
    are causal masks, not weights. No parameter maps to them.
    """
    p = prefix
    mappings = {
        "model.wte.weight": f"{p}wte.weight",
        "model.wpe": f"{p}wpe.weight",
        "model.ln_f.weight": f"{p}ln_f.weight",
        "model.ln_f.bias": f"{p}ln_f.bias",
        # <-- MODEL-SPECIFIC: Tied LM head.
        "lm_head.weight": f"{p}wte.weight",
    }
    for i in range(num_layers):
        src = f"{p}h.{i}"
        dst = f"model.layers.{i}"
        mappings[f"{dst}.ln_1.weight"] = f"{src}.ln_1.weight"
        mappings[f"{dst}.ln_1.bias"] = f"{src}.ln_1.bias"
        mappings[f"{dst}.ln_2.weight"] = f"{src}.ln_2.weight"
        mappings[f"{dst}.ln_2.bias"] = f"{src}.ln_2.bias"
        mappings[f"{dst}.self_attn.c_attn_weight"] = f"{src}.attn.c_attn.weight"
        mappings[f"{dst}.self_attn.c_attn_bias"] = f"{src}.attn.c_attn.bias"
        mappings[f"{dst}.self_attn.c_proj_weight"] = f"{src}.attn.c_proj.weight"
        mappings[f"{dst}.self_attn.c_proj_bias"] = f"{src}.attn.c_proj.bias"
        mappings[f"{dst}.mlp.c_fc_weight"] = f"{src}.mlp.c_fc.weight"
        mappings[f"{dst}.mlp.c_fc_bias"] = f"{src}.mlp.c_fc.bias"
        mappings[f"{dst}.mlp.c_proj_weight"] = f"{src}.mlp.c_proj.weight"
        mappings[f"{dst}.mlp.c_proj_bias"] = f"{src}.mlp.c_proj.bias"
    return mappings


class GPT2LMHeadModel(nn.Module):
    """GPT-2 model with a tied LM head.

    >>> PARALLELISM: Replicated LM head. <<<
    The vocabulary (50257) does not divide by the TP degree. Each rank holds
    the full tied ``wte`` matrix as the LM head and computes the full logits,
    so the sampler needs no collective.
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.model = GPT2Model(config)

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

        # <-- MODEL-SPECIFIC: Tied embeddings. lm_head loads wte.weight in full.
        # The vocabulary (50257) is an odd width. Pad the output width to a
        # multiple of 128 with zero rows. The forward keeps this width on
        # device and sets the padding columns to -inf.
        self.padded_vocab_size = ((config.vocab_size + 127) // 128) * 128
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            tp_size=1,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.padded_vocab_size,
                num_shards=1,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        if self.on_device_sampling_config is not None:
            # The logits are full on each rank, so the sampler has no group.
            self.sampler = Sampler(self.on_device_sampling_config, process_group=None)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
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
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned by construction. Skip the gather.
        if (
            not is_prefill
            and max_query_len == 1
            and spec_decode_metadata is None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        # Give the logits in FP32. The inputs and the weight are BF16, and FP32
        # holds each product exactly. GPT-2 logits are near -100, where the
        # BF16 step is 0.5. A BF16 logit can then tie or swap two top tokens.
        # The sampler has no process group, so it reads FP32 logits with
        # torch.topk and torch.argmax.
        logits = F.linear(hidden_states_for_logits.float(), self.lm_head.weight.float())

        if self.on_device_sampling_config is None:
            # Remove the zero padding columns. A caller without the sampler
            # then gets the true vocabulary only.
            return logits[:, : self.config.vocab_size]

        # Keep the padded width in the graph, and set the padding columns to
        # -inf, so that the sampler and the log-probabilities never select
        # them.
        vocab_cols = torch.arange(
            self.padded_vocab_size, device=logits.device, dtype=torch.int32
        )
        logits = logits.masked_fill(vocab_cols >= self.config.vocab_size, float("-inf"))
        if logit_mask is not None and logit_mask.shape[-1] != logits.shape[-1]:
            # Disallow the padding columns in the structured-output mask.
            mask_pad = torch.zeros(
                logit_mask.shape[0],
                logits.shape[-1] - logit_mask.shape[-1],
                dtype=logit_mask.dtype,
                device=logit_mask.device,
            )
            logit_mask = torch.cat([logit_mask, mask_pad], dim=-1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # The logits are already full on each rank.
        gathered_logits = logits if self._gather_logits else None

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = GPT2Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # ── KV Cache ──────────────────────────────────────────────────────────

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
                raise KeyError(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight Loading ────────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from a GPT-2 HF checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding. <<<
        <-- MODEL-SPECIFIC: GPT-2 HF key → model parameter mappings.
        """
        # Index the keys with a separate reader. The pipelined loader fills its
        # own index while it reads the files.
        prefix = checkpoint_prefix(
            set(SafetensorsCheckpoint(checkpoint_path, cache_dir).get_tensor_names())
        )
        mappings = weight_mappings(len(self.model.layers), prefix)

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # The checkpoint stores FP32 weights. Cast each one to the model dtype.
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
