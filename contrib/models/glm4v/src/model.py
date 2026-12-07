# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.6V text decoder, BF16
===========================

The text decoder and LM head of ``Glm4vForConditionalGeneration`` (for example
``zai-org/GLM-4.6V-Flash``) for the Neuron native backend. The structure
follows the dense Llama3 BF16 model of vLLM Neuron (``vllm_neuron/model/llama3``).
The vision tower is not implemented: the model takes text input only.

Supported parallelism: TP, with sequence parallelism (SP) in prefill.
Target checkpoint: GLM-4.6V-Flash (dense, GQA 32 Q heads / 2 KV heads, SiLU,
QKV bias, sandwich norms, partial interleaved M-RoPE, untied lm_head).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Parallelism code shared with other dense models.
  # <-- MODEL-SPECIFIC: ...    GLM-4.6V-specific code.

PARALLELISM SHARDING:
  TP-only:  Attention heads sharded, MLP intermediate sharded, vocab sharded.

SANDWICH NORMS:
  Each decoder layer has four RMSNorms, as HF ``Glm4vTextDecoderLayer``:
  ``h = h + post_self_attn_layernorm(attn(input_layernorm(h)))`` and
  ``h = h + post_mlp_layernorm(mlp(post_attention_layernorm(h)))``.

RoPE LAYOUT:
  HF GLM-4.6V applies M-RoPE: ``mrope_section`` takes the frequencies of each
  section from one of three position axes (temporal, height, width). For text
  input the three axes hold the same position, so M-RoPE is the 1D RoPE. This
  model takes 1D positions: it does not implement ``SupportsMRoPE``, and the
  model runner then sends 1D positions.

  HF rotates interleaved pairs of the first ``rotary_dim`` head dimensions.
  The loader permutes the Q/K rows at load time (see ``weight_loaders.py``),
  so this model uses the contiguous layout over the full head and zero
  frequencies for the pass-through positions. The prefill path and the decode
  kernel (``rope_contiguous_layout=True``) then use the same layout.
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
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Glm4vTextConfig
from .weight_loaders import (
    glm4v_fused_qkv_loader,
    glm4v_gate_up_loader,
    glm4v_kernel_inv_freq,
)

logger = logging.getLogger(__name__)

# vLLM reserves block 0 as the null block. Padded tokens write to it.
_NULL_BLOCK_ID = 0

#: HF checkpoint prefix of the text decoder weights.
HF_TEXT_PREFIX = "model.language_model"


def _segmented_prefill_block_table(block_table: torch.Tensor) -> torch.Tensor:
    """Point each unused block column of a prefill block table at the row's first block.

    The runner marks an unused column with PAD_SLOT_ID (-1). The segmented
    prefill kernel then skips the DMA for that column, but it does not zero the
    SBUF tile first. The tile keeps stale data, which can be NaN. A short prompt
    in a padded bucket reads such a tile in its active segment. A masked weight
    of 0 times a NaN value gives NaN in a real row.

    The null block is not a safe replacement. Each pad token and the warm-up
    input of the server write to it, so its data comes from other requests.
    The first block of the row holds K/V that this request wrote. The kernel
    masks each unused column, so the column only needs finite data. A row
    without a block (a pad row) uses the null block.

    Example:
        >>> import torch
        >>> _segmented_prefill_block_table(torch.tensor([[3, 5, -1], [-1, -1, -1]]))
        tensor([[3, 5, 3],
                [0, 0, 0]])
    """
    first_block = block_table[:, :1]
    fill = torch.where(
        first_block < 0, torch.full_like(first_block, _NULL_BLOCK_ID), first_block
    )
    return torch.where(block_table < 0, fill.expand_as(block_table), block_table)


def check_tensor_parallel_size(config: Glm4vTextConfig, world_size: int) -> None:
    """Stop with a clear error when ``world_size`` cannot shard this model.

    The model splits the query heads, the MLP intermediate dimension and the
    vocabulary evenly over the TP ranks. A rank holds one KV head when the TP
    size is at least the KV head count, so the KV heads must then divide the
    TP size. Otherwise each rank holds an equal share of the KV heads.

    Example:
        >>> check_tensor_parallel_size(Glm4vTextConfig(), 8)
        >>> check_tensor_parallel_size(Glm4vTextConfig(), 64)
        Traceback (most recent call last):
            ...
        ValueError: GLM-4.6V on Neuron cannot run at tensor parallel size 64: 32 query heads do not divide evenly.
    """
    problems = []
    if config.num_attention_heads % world_size:
        problems.append(
            f"{config.num_attention_heads} query heads do not divide evenly"
        )
    kv_heads = config.num_key_value_heads
    if world_size >= kv_heads and world_size % kv_heads:
        problems.append(f"{kv_heads} KV heads do not divide the TP size")
    if world_size < kv_heads and kv_heads % world_size:
        problems.append(f"{kv_heads} KV heads do not divide evenly")
    if config.intermediate_size % world_size:
        problems.append(
            f"the MLP size {config.intermediate_size} does not divide evenly"
        )
    if config.vocab_size % world_size:
        problems.append(f"the vocabulary of {config.vocab_size} does not divide evenly")
    if problems:
        raise ValueError(
            f"GLM-4.6V on Neuron cannot run at tensor parallel size {world_size}: "
            + "; ".join(problems)
            + "."
        )


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF Glm4vRMSNorm (FP32 variance, no offset, no bias)
# =============================================================================


class Glm4vRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Calculate the variance in FP32 and return the input dtype, as HF
        # Glm4vRMSNorm does.
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding (partial RoPE, contiguous layout)
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Contiguous (rotate_half) RoPE over the full head dimension.

    NF.qkv_proj (prefill) and NF.attention_decode (decode) apply the same
    rotation. The CPU tests use this function as the reference for the
    load-time permutation.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class Glm4vRotaryEmbedding(nn.Module):
    """RoPE cos/sin for the permuted (contiguous) head layout, 1D positions.

    <-- MODEL-SPECIFIC: Only ``rotary_dim // 2`` frequencies are nonzero. The
    other ``(head_dim - rotary_dim) // 2`` frequencies are zero, so cos = 1 and
    sin = 0 at those positions.
    """

    def __init__(self, config: Glm4vTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos, sin, both with shape [T, head_dim]."""
        inv_freq = glm4v_kernel_inv_freq(
            self.head_dim, self.rotary_dim, self.rope_theta, device=device
        )  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 3: Attention
# =============================================================================


class Glm4vAttention(nn.Module):
    """Multi-head attention with TP head sharding and QKV bias.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks
    - KV heads are replicated when fewer than TP size (GQA)
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused attention kernel, then TP all-reduce

    <-- MODEL-SPECIFIC:
    - Q, K and V bias (no output bias). HF ``Glm4vTextAttention`` always has it.
    - Partial RoPE, mapped to the contiguous layout at load time
    """

    def __init__(self, config: Glm4vTextConfig, layer_idx: int):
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
        # <-- MODEL-SPECIFIC: Fused QKV bias, stored as [1, qkv_size] for
        # NF.qkv_proj (prefill) and NF.attention_decode (decode).
        self.qkv_proj_bias = nn.Parameter(torch.zeros(1, qkv_size, dtype=self.dtype))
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
        """<-- MODEL-SPECIFIC: Separate Q, K, V weights and biases with the RoPE row permutation."""
        loader_args = dict(
            q_size=self.q_size,
            kv_size=self.kv_size,
            num_shards=self.world_size,
            num_kv_replicas=self.num_kv_replicas,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
        )
        set_weight_loader(
            self.qkv_proj_weight, glm4v_fused_qkv_loader(is_bias=False, **loader_args)
        )
        set_weight_loader(
            self.qkv_proj_bias, glm4v_fused_qkv_loader(is_bias=True, **loader_args)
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

    def _write_prefill_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
    ) -> None:
        """Write the prefill K/V ([kv_heads, T, Dh]) into the paged KV cache."""
        # A padded prefill token has the slot PAD_SLOT_ID (-1). Send it to the
        # null block. A raw "-1 // block_size" writes outside the KV cache on
        # Neuron.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=slot_mapping.device,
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

        # -- Step 1: QKV projection with bias and fused RoPE -------------------
        # The kernel adds the bias before RoPE, as HF does. The zero
        # frequencies keep the pass-through dimensions unchanged.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=self.qkv_proj_bias,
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

        # -- Step 2: KV cache update ------------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        self._write_prefill_kv(k, v, slot_mapping, block_size)

        # -- Step 3: Attention ------------------------------------------------
        if kv_segment_size:
            # Segmented prefill: attend to the cached context of the earlier
            # chunks of the prompt and to this chunk.
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=_segmented_prefill_block_table(block_table),
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, Dh, T]
        else:
            # Full prefill. This path attends only to the tokens of this step,
            # not to K/V that is already in the cache. The factory rejects a
            # configuration in which a prompt prefills in more than one step
            # without segmented prefill (``check_prefill_chunking``).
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

        # -- Step 4: Output projection (no bias) ------------------------------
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
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        if tokens != B * S_decode:
            raise ValueError(
                f"Decode token count {tokens} does not divide by the batch size {B}."
            )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size

        X = hidden_states.view(B, S_decode, hidden)

        # Kernel RoPE format: [T, Hd] -> [Hd/2, B, S]. The zero-frequency half
        # gives cos = 1 and sin = 0, so the pass-through dims do not change.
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

        # >>> PARALLELISM: Fused attention kernel with TP-sharded weights <<<
        # The kernel writes the new K/V tokens into the cache
        # (update_cache=True), as the Llama3 decode path does. A padding slot
        # (-1) is out of range as uint32, and the kernel skips an out-of-range
        # slot.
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

        # >>> PARALLELISM: TP all-reduce after the kernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense SwiGLU)
# =============================================================================


class Glm4vMLP(nn.Module):
    """Dense SwiGLU MLP with TP intermediate sharding.

    <-- MODEL-SPECIFIC: The checkpoint fuses gate and up (``gate_up_proj``).
    The loaders split it into separate parameters for ``NF.mlp``. HF computes
    ``down(up * silu(gate))``, which is the ``NF.mlp`` contract.
    """

    def __init__(self, config: Glm4vTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        for param, is_up in (
            (self.gate_proj_weight, False),
            (self.up_proj_weight, True),
        ):
            set_weight_loader(
                param,
                glm4v_gate_up_loader(
                    self.intermediate_size,
                    self.intermediate_size_per_rank,
                    self.world_size,
                    is_up=is_up,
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

        output = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

        # >>> PARALLELISM: Combine TP shards <<<
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 5: Decoder Layer (sandwich norms)
# =============================================================================


class Glm4vDecoderLayer(nn.Module):
    """GLM-4.6V decoder layer.

    <-- MODEL-SPECIFIC:
        r = h; h = post_self_attn_layernorm(attn(input_layernorm(h))); h = r + h
        r = h; h = post_mlp_layernorm(mlp(post_attention_layernorm(h))); h = r + h
    """

    def __init__(self, config: Glm4vTextConfig, layer_idx: int):
        super().__init__()
        eps = config.rms_norm_eps
        dtype = config.torch_dtype
        hidden = config.hidden_size
        self.input_layernorm = Glm4vRMSNorm(hidden, eps, dtype)
        self.post_self_attn_layernorm = Glm4vRMSNorm(hidden, eps, dtype)
        self.post_attention_layernorm = Glm4vRMSNorm(hidden, eps, dtype)
        self.post_mlp_layernorm = Glm4vRMSNorm(hidden, eps, dtype)
        self.self_attn = Glm4vAttention(config, layer_idx=layer_idx)
        self.mlp = Glm4vMLP(config)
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
        hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        hidden_states = self.post_mlp_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class Glm4vTextModel(nn.Module):
    def __init__(self, config: Glm4vTextConfig):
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
            [Glm4vDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Glm4vRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Glm4vRotaryEmbedding(config)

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

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class Glm4vTextForCausalLM(nn.Module):
    """The GLM-4.6V text decoder with a column-parallel (vocab-sharded) LM head.

    <-- MODEL-SPECIFIC: GLM-4.6V-Flash has an untied ``lm_head.weight``.
    """

    def __init__(self, config: Glm4vTextConfig):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tensor_parallel_size(config, self.world_size)

        self.model = Glm4vTextModel(config)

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
                "The GLM-4.6V text decoder does not support inputs_embeds. "
                "Give input_ids instead."
            )
        if positions.dim() != 1:
            raise ValueError(
                f"The GLM-4.6V text decoder takes 1D positions, got shape "
                f"{tuple(positions.shape)}. M-RoPE positions are not supported."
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
                f"Prefill token count ({T}) is not compatible with sequence "
                f"parallelism at world_size {self.world_size}. Use a prefill "
                f"bucket that is larger than world_size and a multiple of it."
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
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Glm4vTextConfig.from_configs(hf_config, neuron_config)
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
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before you bind it."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    @staticmethod
    def get_weight_mappings(
        num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the parameter name -> HF checkpoint key(s) mapping.

        The checkpoint keeps the text decoder under ``model.language_model``.
        Every parameter of this model has an entry. The vision tensors of the
        checkpoint (``model.visual.*``) have none and are not read.

        Example::

            mappings = Glm4vTextForCausalLM.get_weight_mappings(40, False)
            mappings["model.norm.weight"]  # "model.language_model.norm.weight"
        """
        hf = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": f"{hf}.embed_tokens.weight",
            "model.norm.weight": f"{hf}.norm.weight",
            "lm_head.weight": (
                f"{hf}.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
            ),
        }
        for layer_id in range(num_hidden_layers):
            ours = f"model.layers.{layer_id}"
            theirs = f"{hf}.layers.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{theirs}.self_attn.q_proj.weight",
                f"{theirs}.self_attn.k_proj.weight",
                f"{theirs}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.qkv_proj_bias"] = [
                f"{theirs}.self_attn.q_proj.bias",
                f"{theirs}.self_attn.k_proj.bias",
                f"{theirs}.self_attn.v_proj.bias",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{theirs}.self_attn.o_proj.weight"
            )
            for norm in (
                "input_layernorm",
                "post_self_attn_layernorm",
                "post_attention_layernorm",
                "post_mlp_layernorm",
            ):
                mappings[f"{ours}.{norm}.weight"] = f"{theirs}.{norm}.weight"
            # <-- MODEL-SPECIFIC: gate and up come from one fused tensor.
            mappings[f"{ours}.mlp.gate_proj_weight"] = (
                f"{theirs}.mlp.gate_up_proj.weight"
            )
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{theirs}.mlp.gate_up_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{theirs}.mlp.down_proj.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        mappings = self.get_weight_mappings(
            len(self.model.layers), self.config.tie_word_embeddings
        )
        unmapped = [name for name, _ in self.named_parameters() if name not in mappings]
        if unmapped:
            raise RuntimeError(
                f"{len(unmapped)} parameters have no checkpoint mapping, for "
                f"example {unmapped[:3]}."
            )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
