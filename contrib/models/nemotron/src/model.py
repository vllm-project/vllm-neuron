# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Nemotron BF16 Implementation
============================

Implementation of Nemotron (for example nvidia/Minitron-8B-Base) for the
native route of vLLM Neuron. The structure follows the dense BF16 models of
the plugin.

Nemotron differs from Llama in four items:

1. LayerNorm1P: F.layer_norm(x, weight + 1, bias). The loader adds 1 to the
   weight one time, so the forward pass runs a standard LayerNorm.
2. Partial RoPE: RoPE applies to the first ``rotary_dim`` dimensions of each
   head. The loader permutes the Q and K output columns of each head, so a
   full-head rotate_half with cos=1 and sin=0 on the pass-through dimensions
   gives the same result. The prefill path and the decode megakernel then use
   the standard RoPE layout. The permutation does not change q.k, because Q
   and K get the same permutation. V and o_proj do not change.
3. A non-gated squared-ReLU MLP: down(relu(up(x)) ** 2). ``src/mlp.py`` runs
   it on the gated NKI MLP kernel as relu(up(x)) * up(x).
4. An untied LM head.

The checkpoint has one ``pytorch_model.bin`` file and no safetensors file.
``src/checkpoints.py`` loads it with the per-parameter weight loaders below.

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Nemotron-specific code.
"""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler

import vllm_neuron.nn as neuron_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

from .checkpoints import open_checkpoint
from .config import NemotronConfig
from .mlp import squared_relu_mlp


# =============================================================================
# Section 1: LayerNorm1P
# <-- MODEL-SPECIFIC: LayerNorm with bias and a (1 + weight) scale
# =============================================================================


def _layernorm1p_weight_loader() -> SafetensorsWeightLoader:
    """Add 1 to the LayerNorm1P weight at load time.

    HF NemotronLayerNorm1P computes ``self.weight + 1.0`` in the parameter
    dtype (bfloat16). Cast to bfloat16 first, then add 1, to get the same
    rounding.
    """
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].to(torch.bfloat16) + 1.0
    )


class NemotronLayerNorm1P(nn.Module):
    """LayerNorm1P with the (1 + weight) scale folded into ``weight``.

    <-- MODEL-SPECIFIC: The norm runs as a torch LayerNorm, not as an NKI
    kernel. It is a per-token operation.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps
        set_weight_loader(self.weight, _layernorm1p_weight_loader())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            hidden_states, self.weight.shape, self.weight, self.bias, self.eps
        )


# =============================================================================
# Section 2: Partial Rotary Position Embedding
# <-- MODEL-SPECIFIC: RoPE on the first rotary_dim dimensions of each head
# =============================================================================


def partial_rope_head_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Return the per-head dimension order for the full-head RoPE layout.

    HF rotates the pairs (i, i + rotary_dim / 2) for i < rotary_dim / 2, and it
    keeps the dimensions from rotary_dim to head_dim. The returned order puts
    the first rotary half and the first pass-through half in the first half of
    the head. It puts the second halves in the second half of the head. A
    full-head rotate_half then pairs i with i + head_dim / 2.

    Example: head_dim=128 and rotary_dim=64 give [0..31, 64..95, 32..63, 96..127].

    The result is always on the CPU. The model runner constructs the model in a
    ``torch.device("meta")`` context. A meta index tensor gives uninitialized
    values when it indexes a CPU weight, and it gives no error.
    """
    half_rot = rotary_dim // 2
    pass_dim = head_dim - rotary_dim
    half_pass = pass_dim // 2
    cpu = torch.device("cpu")
    return torch.cat(
        (
            torch.arange(0, half_rot, device=cpu),
            rotary_dim + torch.arange(0, half_pass, device=cpu),
            torch.arange(half_rot, rotary_dim, device=cpu),
            rotary_dim + half_pass + torch.arange(0, half_pass, device=cpu),
        )
    )


def _qkv_column_permutation(
    num_q_heads: int, num_kv_heads: int, head_dim: int, rotary_dim: int
) -> torch.Tensor:
    """Return the column order of a fused per-rank [H, (Nq + 2 Nkv) * D] weight.

    Permute the Q heads and the K heads. Keep the V heads in their order. The
    result is always on the CPU (see partial_rope_head_permutation).
    """
    head_perm = partial_rope_head_permutation(head_dim, rotary_dim)
    columns = []
    for head in range(num_q_heads + num_kv_heads):
        columns.append(head * head_dim + head_perm)
    v_start = (num_q_heads + num_kv_heads) * head_dim
    columns.append(
        torch.arange(
            v_start, v_start + num_kv_heads * head_dim, device=torch.device("cpu")
        )
    )
    return torch.cat(columns)


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: Full-head rotate_half on the permuted layout."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q [Nh, T, Dh] and k [Nkv, T, Dh] with cos/sin [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class NemotronRotaryEmbedding(nn.Module):
    """Partial RoPE in the full-head layout.

    <-- MODEL-SPECIFIC: The frequencies are the HF frequencies for
    dim=rotary_dim. Each half of the returned head has rotary_dim / 2 rotary
    entries and (head_dim - rotary_dim) / 2 identity entries (cos=1, sin=0).
    """

    def __init__(self, config: NemotronConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
                / self.rotary_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin, each with the shape [T, head_dim]."""
        inv_freq = self._compute_inv_freq(device)  # [rotary_dim / 2]
        positions = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq[:, None].float() @ positions).transpose(0, 1)
        half_pass = (self.head_dim - self.rotary_dim) // 2
        tokens = freqs.shape[0]
        ones = torch.ones(tokens, half_pass, dtype=torch.float, device=device)
        zeros = torch.zeros(tokens, half_pass, dtype=torch.float, device=device)
        half_cos = torch.cat((freqs.cos(), ones), dim=-1)  # [T, Dh / 2]
        half_sin = torch.cat((freqs.sin(), zeros), dim=-1)  # [T, Dh / 2]
        cos = torch.cat((half_cos, half_cos), dim=-1)
        sin = torch.cat((half_sin, half_sin), dim=-1)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class NemotronAttention(nn.Module):
    """GQA attention with TP head sharding and partial RoPE.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - KV heads are replicated when there are fewer KV heads than TP ranks
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused megakernel with TP all-reduce

    <-- MODEL-SPECIFIC: No attention bias, no sinks, no sliding window. The
    loader permutes Q and K for partial RoPE.
    """

    def __init__(self, config: NemotronConfig, layer_idx: int):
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
        """Attach the checkpoint-to-parameter loaders.

        <-- MODEL-SPECIFIC: Fuse Q, K, V. Then permute the Q and K columns of
        each head for the full-head partial-RoPE layout.
        """
        fused = fused_qkv_weight_loader(
            q_size=self.q_size,
            kv_size=self.kv_size,
            shard_dim=1,
            num_shards=self.world_size,
            is_storage_transposed=True,
            num_kv_replicas=self.num_kv_replicas,
        )
        column_perm = _qkv_column_permutation(
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.head_dim,
            self.rotary_dim,
        )

        def permuted_qkv(slices, rank):
            fused_weight = fused.load(slices, rank)  # [H, qkv_size]
            # Index on the device of the weight. Never index with a meta tensor.
            return fused_weight[:, column_perm.to(fused_weight.device)]

        set_weight_loader(
            self.qkv_proj_weight, SafetensorsWeightLoader(transform=permuted_qkv)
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

    # -- KV cache write -------------------------------------------------------

    def write_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the K/V of the prefill tokens into the paged cache.

        The cache of a rank is ``[num_blocks, kv_heads, block_size, head_dim]``.
        ``paged_slot_indices`` sends a padding slot (``-1``) to the null block,
        so a padding token never writes over the KV of a live sequence.

        Args:
            k: ``[kv_heads, T, head_dim]`` keys after RoPE.
            v: ``[kv_heads, T, head_dim]`` values.
            slot_mapping: ``[T]`` flat cache slots, ``-1`` for padding.
            block_size: Tokens per cache block.
        """
        num_kv_heads = self.num_key_value_heads_per_rank
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        # Row i of the flattened K/V is head i // T and token i % T.
        head_indices = torch.arange(
            num_kv_heads, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (
            block_indices.repeat(num_kv_heads),
            head_indices,
            position_indices.repeat(num_kv_heads),
        )
        self.k_cache.index_put_(
            index, k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            index, v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        )

    # -- Forward dispatch -----------------------------------------------------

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
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # -- Step 1: QKV Projection -------------------------------------------
        hidden_3d = hidden_states.unsqueeze(0)
        qkv = NF.qkv_proj(
            hidden=hidden_3d,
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

        # -- Step 2: Partial RoPE (full-head layout) --------------------------
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # -- Step 3: Update KV Cache -----------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self.write_kv_cache(k, v, slot_mapping, block_size)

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
                allow_vector_exp=False,
            )  # [Nh, Dh, T]
        else:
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

        # -- Step 5: Output Projection ----------------------------------------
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
        """Decode: fused megakernel (QKV, RoPE, attention, O proj).

        >>> PARALLELISM: The megakernel uses the TP-sharded weights. <<<
        """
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

        # Megakernel RoPE format: [T, Hd] -> [Hd/2, B, S]. The first half of
        # the full-head cos/sin already holds the identity entries.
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

        pos_ids = positions.view(1, B * S_decode).to(torch.float32)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
            start_pos=None,
            block_len=block_size,
        )

        active_blocks_table = block_table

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
            active_blocks_table=active_blocks_table,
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
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (non-gated squared ReLU)
# =============================================================================


class NemotronMLP(nn.Module):
    """Non-gated MLP: down(relu(up(x)) ** 2), with TP intermediate sharding.

    >>> PARALLELISM: TP <<<
    - up_proj: hidden -> intermediate/TP per rank
    - down_proj: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce
    - The reduce-scatter and the all-reduce add the partial outputs in float32

    <-- MODEL-SPECIFIC: ``squared_relu_mlp`` (``src/mlp.py``) runs it on the
    gated NKI MLP kernel as relu(up(x)) * up(x), or on a torch path with FP32
    projections when the kernel cannot run.
    """

    def __init__(self, config: NemotronConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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

        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.intermediate_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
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

        output = squared_relu_mlp(
            hidden_states, self.up_proj_weight, self.down_proj_weight
        )

        # >>> PARALLELISM: Combine TP shards <<<
        # Add the partial outputs in float32, then cast once. The relu2 partial
        # outputs of the ranks are correlated, so each bfloat16 rounding of the
        # running sum adds to the error. HF accumulates the full intermediate
        # dimension in float32 and rounds once.
        if self.world_size > 1:
            out_dtype = output.dtype
            output = output.to(torch.float32)
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
            output = output.to(out_dtype)

        return output


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class NemotronDecoderLayer(nn.Module):
    """hidden -> LayerNorm1P -> Attention -> residual -> LayerNorm1P -> MLP -> residual"""

    def __init__(self, config: NemotronConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = NemotronLayerNorm1P(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = NemotronLayerNorm1P(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.self_attn = NemotronAttention(config, layer_idx=layer_idx)
        self.mlp = NemotronMLP(config, layer_idx=layer_idx)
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


class NemotronModel(nn.Module):
    """Nemotron transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill, the embedding scatters the tokens across TP ranks, and the
    last step all-gathers them. Decode does not use SP.
    """

    def __init__(self, config: NemotronConfig):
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
            NemotronDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )

        self.norm = NemotronLayerNorm1P(
            config.hidden_size, config.norm_eps, config.torch_dtype
        )
        self.rotary_emb = NemotronRotaryEmbedding(config)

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

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class NemotronForCausalLM(nn.Module):
    """Nemotron model with an untied, column-parallel LM head."""

    def __init__(self, config: NemotronConfig):
        super().__init__()
        self.config = config
        self.model = NemotronModel(config)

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
                "Nemotron does not support inputs_embeds. Supply input_ids."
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
                f"Prompt length ({T}) must be larger than world_size "
                f"({self.world_size}) and divisible by it for SP."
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
        config = NemotronConfig.from_configs(hf_config, neuron_config)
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
                    f"The KV cache for layer {layer_name} is not initialized."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def checkpoint_mappings(num_layers: int) -> dict[str, str | list[str]]:
        """Map each parameter name to its HF checkpoint key(s)."""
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
            mappings[f"{prefix}.mlp.up_proj_weight"] = f"{prefix}.mlp.up_proj.weight"
            mappings[f"{prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )
        # The norm, embedding and lm_head parameter names are the same as the
        # checkpoint keys.
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the weights from a safetensors or a pytorch_model*.bin checkpoint."""
        mappings = self.checkpoint_mappings(len(self.model.layers))
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"

        checkpoint = open_checkpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        rank_sharded = result.state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
