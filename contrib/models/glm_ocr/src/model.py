# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GLM-OCR text decoder on Neuron.

The text decoder of ``zai-org/GLM-OCR``: a dense decoder with GQA attention
(16 Q heads, 8 KV heads, head_dim 128), a SwiGLU MLP whose gate and up
projections the checkpoint stores as one ``gate_up_proj`` tensor, four
RMSNorms in each layer (sandwich norms) and RoPE. The model takes text input
and gives text output. The vision encoder of the checkpoint is not built and
its weights are not loaded.

Differences from a Llama-style decoder, all taken from the HF
``GlmOcrTextModel``:

- Each layer has two more RMSNorms. ``post_self_attn_layernorm`` normalizes
  the attention output and ``post_mlp_layernorm`` the MLP output, each before
  its residual add.
- The RMSNorm casts the normalized value to the input dtype before it
  multiplies by the weight.
- HF applies RoPE to interleaved pairs (``x[0::2]``, ``x[1::2]``). The NKI
  kernels apply RoPE to split halves. The QKV weight loader permutes the Q and
  K head columns, so the kernels can use split halves (``weight_loaders.py``).
- HF uses M-RoPE with the frequency sections ``mrope_section``. For text
  tokens the three section positions are equal, so the rotation is the 1-D
  RoPE of the token position (``GlmOcrTextRotaryEmbedding``).
- The checkpoint holds one multi-token prediction layer (layer index
  ``num_hidden_layers``). HF does not load it, and neither does this model.

Parallelism: tensor parallelism over the Q and KV heads, the MLP intermediate
dimension and the vocabulary, with sequence parallelism of the prefill
residual stream.
"""

from __future__ import annotations

import torch
import torch.nn as nn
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
    sharding_weight_loader_with_padding,
)

from .config import GlmOcrTextConfig
from .weight_loaders import (
    gate_up_split_weight_loader,
    permuted_fused_qkv_weight_loader,
)

#: The checkpoint key prefix of the text decoder.
HF_TEXT_PREFIX = "model.language_model"
#: The checkpoint key of the LM head.
HF_LM_HEAD_KEY = "lm_head.weight"


def _check_tp(config: GlmOcrTextConfig, world_size: int) -> None:
    """Reject a TP degree that does not fit the heads, the MLP or the vocabulary."""
    if config.num_attention_heads % world_size != 0:
        raise ValueError(
            f"num_attention_heads ({config.num_attention_heads}) is not divisible "
            f"by the TP degree ({world_size}). Use a TP degree that divides it."
        )
    kv = config.num_key_value_heads
    if (world_size >= kv and world_size % kv != 0) or (
        world_size < kv and kv % world_size != 0
    ):
        raise ValueError(
            f"The TP degree ({world_size}) must divide num_key_value_heads ({kv}) "
            "or be a multiple of it."
        )
    if config.intermediate_size % world_size != 0:
        raise ValueError(
            f"intermediate_size ({config.intermediate_size}) is not divisible by "
            f"the TP degree ({world_size}). Use a TP degree that divides it."
        )
    if config.vocab_size % world_size != 0:
        raise ValueError(
            f"vocab_size ({config.vocab_size}) is not divisible by the TP degree "
            f"({world_size}). Use a TP degree that divides it."
        )


# =============================================================================
# Norm and RoPE
# =============================================================================


class GlmOcrRMSNorm(nn.Module):
    """RMSNorm with the GLM-OCR cast order.

    The normalized value is cast to the input dtype before the multiply by the
    weight, as in HF ``GlmOcrRMSNorm``.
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


class GlmOcrTextRotaryEmbedding(nn.Module):
    """RoPE of the GLM-OCR text decoder for text positions.

    HF GLM-OCR uses M-RoPE: frequency ``i`` takes the temporal, height or width
    position of the token, by the section of ``mrope_section`` that it falls
    in. A text token has the same position in all three, so each frequency
    takes the token position, which is 1-D RoPE. The model does not implement
    vLLM Neuron's ``SupportsMRoPE``, so the model runner gives it standard
    positions.

    The values are computed in FP32 and then cast, as in HF.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: GlmOcrTextConfig):
        super().__init__()
        dim = config.head_dim
        # Build the buffer on the CPU. The model runner builds the model in a
        # ``torch.device("meta")`` context, and the weight load does not fill a
        # non-persistent buffer.
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)``, each ``[T, head_dim / 2]``, for ``positions`` ``[T]``.

        The kernels take each frequency once: the prefill kernel takes
        ``cat(cos, cos)`` (split halves) and the decode kernel the half itself.
        """
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


# =============================================================================
# Attention
# =============================================================================


class GlmOcrTextAttention(nn.Module):
    """GQA attention with TP head sharding. No bias, no QK norm, full attention.

    - Prefill: all-gather from SP, fused QKV projection + RoPE kernel, KV cache
      write, attention, O projection, reduce-scatter to SP. Attention is
      ``NF.segmented_attention`` over the cached context when segmented
      prefill is on (``kv_segment_size`` in the metadata), and
      ``NF.flash_attention`` over the tokens of the step otherwise.
    - Decode: the fused attention block kernel (QKV, RoPE, in-place KV cache
      write, attention, O projection), then all-reduce.

    With fewer KV heads than ranks, a group of ranks holds the same KV head.
    """

    def __init__(self, config: GlmOcrTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        _check_tp(config, self.world_size)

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

        self.q_size = self.num_attention_heads_per_rank * self.head_dim
        self.kv_size = self.num_key_value_heads_per_rank * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )

        self.k_cache = None
        self.v_cache = None

        # The QKV loader fuses Q, K and V and permutes the Q and K head columns
        # from the interleaved RoPE layout to the split-half layout.
        set_weight_loader(
            self.qkv_proj_weight,
            permuted_fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                head_dim=self.head_dim,
                num_shards=self.world_size,
                num_kv_replicas=self.num_kv_replicas,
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Dispatch to prefill or decode on the metadata of this layer."""
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # All-gather the SP shards into the full sequence.
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, position_embeddings, attn_metadata)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """QKV projection with RoPE, KV cache write, attention and O projection."""
        hidden_states = hidden_states.to(self.dtype)
        tokens, _ = hidden_states.shape

        # Fused QKV projection and RoPE. The kernel takes cos and sin of the
        # full head_dim in the split-half layout.
        cos, sin = position_embeddings
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            cos_cache=torch.cat((cos, cos), dim=-1).unsqueeze(0),
            sin_cache=torch.cat((sin, sin), dim=-1).unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            d_head=self.head_dim,
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

        # KV cache write. paged_slot_indices sends a padding slot (-1) to the
        # null block.
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        nkh = self.num_key_value_heads_per_rank
        head_indices = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        index = (block_indices.repeat(nkh), head_indices, position_indices.repeat(nkh))
        self.k_cache.index_put_(index, k.reshape(-1, self.head_dim))
        self.v_cache.index_put_(index, v.reshape(-1, self.head_dim))

        kv_segment_size = meta.get("kv_segment_size")
        if kv_segment_size:
            # Segmented prefill: attend to the cached context of the earlier
            # chunks and to this chunk, all read from the paged cache.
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
            )
        else:
            # One-step prefill: the step holds the whole prompt.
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

        attn_output = NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight).squeeze(0)

        # Reduce-scatter back to the SP layout.
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        """The fused attention block kernel with RoPE and no QK norm, then all-reduce.

        The model passes vLLM's shared KV mapping as it is: the 2D block table
        and the ``[B, S]`` write slots. ``NF.attention_decode`` builds the
        per-head mapping of the kernel when a rank holds more than one KV head.
        The model passes the bound 4D cache ``[num_blocks, nkh, block_size,
        head_dim]`` itself and not a view of it, because the kernel writes the
        new K and V into it in place (``update_cache=True``). A padding slot
        (-1) becomes an out-of-range uint32 slot, which the kernel skips.
        """
        meta = attn_metadata[self.layer_name]
        slot_mapping = meta["slot_mapping"]
        block_table = meta["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"The decode token count ({tokens}) is not a multiple of the batch "
            f"size ({B})."
        )

        cos, sin = position_embeddings
        cos_kernel = cos.view(B, S_decode, -1).permute(2, 0, 1).contiguous()
        sin_kernel = sin.view(B, S_decode, -1).permute(2, 0, 1).contiguous()

        output = NF.attention_decode(
            X=hidden_states.to(self.dtype).view(B, S_decode, hidden),
            W_qkv=self.qkv_proj_weight,
            rmsnorm_QK_pre_rope_enabled=False,
            cos=cos_kernel.to(self.dtype),
            sin=sin_kernel.to(self.dtype),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=positions.view(B, S_decode).to(torch.float32),
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight,
            transposed_out=False,
            out_in_sb=False,
        )

        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# MLP and decoder layer
# =============================================================================


class GlmOcrTextMLP(nn.Module):
    """SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with TP intermediate sharding.

    The checkpoint stores gate and up as one ``gate_up_proj`` tensor
    ``[2 * I, H]``. Prefill: all-gather from SP, then reduce-scatter. Decode:
    all-reduce.
    """

    def __init__(self, config: GlmOcrTextConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        _check_tp(config, self.world_size)

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size
        ipr = self.intermediate_size_per_rank
        dtype = config.torch_dtype

        self.gate_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, ipr, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, ipr, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(ipr, config.hidden_size, dtype=dtype)
        )

        set_weight_loader(
            self.gate_proj_weight,
            gate_up_split_weight_loader(self.intermediate_size, ipr, "gate"),
        )
        set_weight_loader(
            self.up_proj_weight,
            gate_up_split_weight_loader(self.intermediate_size, ipr, "up"),
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=ipr,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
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


class GlmOcrTextDecoderLayer(nn.Module):
    """One decoder layer with sandwich norms.

    ``h = x + post_self_attn_ln(attn(input_ln(x)))``, then
    ``h = h + post_mlp_ln(mlp(post_attention_ln(h)))``.
    """

    def __init__(self, config: GlmOcrTextConfig, layer_idx: int):
        super().__init__()
        dtype = config.torch_dtype
        eps = config.rms_norm_eps
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.input_layernorm = GlmOcrRMSNorm(config.hidden_size, eps, dtype)
        self.post_self_attn_layernorm = GlmOcrRMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = GlmOcrRMSNorm(config.hidden_size, eps, dtype)
        self.post_mlp_layernorm = GlmOcrRMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = GlmOcrTextAttention(config, layer_idx)
        self.mlp = GlmOcrTextMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        meta = attn_metadata[self.layer_name]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = residual + self.post_self_attn_layernorm(hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=is_prefill)
        return residual + self.post_mlp_layernorm(hidden_states)


# =============================================================================
# Backbone and top model
# =============================================================================


class GlmOcrTextModel(nn.Module):
    """Vocab-sharded embedding, decoder layers and the final RMSNorm.

    The prefill residual stream is sequence parallel: a prefill step needs
    ``T % world_size == 0`` and ``T > world_size``.
    """

    def __init__(self, config: GlmOcrTextConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                GlmOcrTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GlmOcrRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = GlmOcrTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        # The embedding scatters the prefill tokens to the SP shards.
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(positions, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)

        # All-gather the SP shards into the full sequence.
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


def build_text_weight_mappings(num_hidden_layers: int) -> dict[str, str | list[str]]:
    """Return the model parameter name -> checkpoint key(s) of the text decoder.

    The vision encoder (``model.visual.*``) and the multi-token prediction
    layer (layer index ``num_hidden_layers``) are not mapped, so the load
    skips them.
    """
    mappings: dict[str, str | list[str]] = {
        "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
        "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
        "lm_head.weight": HF_LM_HEAD_KEY,
    }
    for layer_id in range(num_hidden_layers):
        hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
        ours = f"language_model.layers.{layer_id}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        for norm in (
            "input_layernorm",
            "post_self_attn_layernorm",
            "post_attention_layernorm",
            "post_mlp_layernorm",
        ):
            mappings[f"{ours}.{norm}.weight"] = f"{hf}.{norm}.weight"
        mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_up_proj.weight"
        mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.gate_up_proj.weight"
        mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
    return mappings


class GlmOcrTextForCausalLM(nn.Module):
    """GLM-OCR text decoder with the LM head and the on-device sampler."""

    def __init__(self, config: GlmOcrTextConfig):
        super().__init__()
        self.config = config
        self.text_config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        _check_tp(config, self.world_size)

        self.language_model = GlmOcrTextModel(config)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # Column-parallel LM head, sharded on the vocabulary.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        transposed = self.lm_head.weight_layout == "in_out"
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1 if transposed else 0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=transposed,
                pad_dim=0 if transposed else 1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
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
    ) -> GlmOcrTextForCausalLM:
        """Build the model from the HF config and the NeuronConfig."""
        return cls(GlmOcrTextConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        adapter_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not implemented for GLM-OCR. Remove the "
                "speculative config."
            )
        if inputs_embeds is not None:
            raise NotImplementedError(
                "Prompt embeddings are not implemented for GLM-OCR. Remove "
                "--enable-prompt-embeds."
            )
        if adapter_ids is not None:
            raise NotImplementedError(
                "LoRA is not implemented for GLM-OCR. Remove --enable-lora."
            )
        positions = positions.to(torch.int32)

        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        T = input_ids.shape[0]
        # Sequence parallelism splits the prefill tokens evenly over the ranks.
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill step has {T} tokens, which sequence parallelism "
                f"cannot split over {self.world_size} ranks. Use a token count "
                f"that is larger than {self.world_size} and divisible by it."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            return logits

        # Gather the vocab shards for the logprobs.
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # KV cache
    # ------------------------------------------------------------------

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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache of layer {layer_name} is not initialized. Bind "
                    "a cache for every layer of get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(
        self,
        checkpoint_path: str,
        device: torch.device,
        cache_dir: str | None = None,
    ) -> None:
        """Load the text decoder and LM head weights of this rank.

        The checkpoint also holds the vision encoder and the multi-token
        prediction layer. The mappings do not name them, so the load skips
        them.
        """
        mappings = build_text_weight_mappings(len(self.language_model.layers))
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        if result.missing_keys:
            raise RuntimeError(
                f"The checkpoint does not have {len(result.missing_keys)} mapped "
                f"tensors, for example {result.missing_keys[:4]}. Use a GLM-OCR "
                "checkpoint with the model.language_model.* and lm_head.weight "
                "tensors."
            )
        state_dict = result.state_dict
        for name, tensor in state_dict.items():
            if tensor.dtype != self.config.torch_dtype:
                state_dict[name] = tensor.to(self.config.torch_dtype)
        self.load_state_dict(state_dict, strict=False, assign=True)
