# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M2 BF16 implementation
==============================

Text decoder for MiniMax-M2 and MiniMax-M2.5 on the Neuron backend.
Reference checkpoint: MiniMaxAI/MiniMax-M2.5 (FP8 block-quantized weights).

Parallelism: tensor parallelism with padded Q heads (see :mod:`.config`).
The experts split across the same group (one EP shard on each TP rank). The
code supports TP 8, 16, 32 and 64 for MiniMax-M2.5. All 62 layers and all 256
experts load.

The FP8 weights become bfloat16 at load time. See :mod:`.weight_loaders`.
The multi-token prediction (MTP) modules of the checkpoint are not used.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    MiniMax-M2-specific code.
"""

import logging

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .attention import MiniMaxM2Attention
from .config import MiniMaxM2Config, rank_experts, validate_tp_size
from .layers import MiniMaxM2MoE, MiniMaxM2RMSNorm, MiniMaxM2RotaryEmbedding
from .weight_loaders import expert_keys, gate_up_expert_keys

logger = logging.getLogger(__name__)


class MiniMaxM2DecoderLayer(nn.Module):
    """Pre-norm decoder layer: attention, then the sparse MoE block."""

    def __init__(self, config: MiniMaxM2Config, layer_idx: int, tp_group):
        super().__init__()
        tp_size = tp_group.world_size
        rank = tp_group.rank_in_group
        eps, dt = config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = MiniMaxM2RMSNorm(config.hidden_size, eps, dt)
        self.post_attention_layernorm = MiniMaxM2RMSNorm(config.hidden_size, eps, dt)
        self.self_attn = MiniMaxM2Attention(config, layer_idx, tp_size, rank, tp_group)
        self.block_sparse_moe = MiniMaxM2MoE(config, tp_size, rank, tp_group)

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        md = attn_metadata[self.self_attn.layer_name]
        is_decode = md["max_query_len"] <= md["decode_token_threshold"]
        hidden_states = self.block_sparse_moe(hidden_states, is_decode=is_decode)
        return residual + hidden_states


class MiniMaxM2Model(nn.Module):
    """MiniMax-M2 transformer backbone with a replicated hidden state."""

    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        validate_tp_size(config, self.world_size)

        # >>> PARALLELISM: vocab-sharded embedding with an all-reduce <<<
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
                MiniMaxM2DecoderLayer(config, i, self.tp_group)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = MiniMaxM2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MiniMaxM2RotaryEmbedding(config)

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        return self.norm(hidden_states)


class MiniMaxM2ForCausalLM(nn.Module):
    """MiniMax-M2 model with a column-parallel LM head.

    Example::

        >>> model = MiniMaxM2ForCausalLM.from_configs(hf_config, neuron_config)
    """

    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        self.config = config
        self.model = MiniMaxM2Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or debug_logits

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
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None or spec_decode_metadata is not None:
            raise NotImplementedError(
                "MiniMax-M2 supports text token input only. Remove the prompt "
                "embeddings and the speculative decoding configuration."
            )
        positions = positions.to(torch.int32)
        hidden_states = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)
        if self.on_device_sampling_config is None:
            return logits

        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = None
        if self._gather_logits:
            gathered = self.tp_group.all_gather(logits, dim=1)
        return sampled, gathered

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig
    ) -> "MiniMaxM2ForCausalLM":
        """Build the model from a HF config and a Neuron config."""
        return cls(MiniMaxM2Config.from_configs(hf_config, neuron_config))

    # ── KV cache ──────────────────────────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        """Return one KV head of head_dim 128 for each layer on each rank."""
        layers = [
            LayerSpec(
                name=f"layers.{i}.self_attn",
                num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                head_size=layer.self_attn.head_dim,
                dtype=layer.self_attn.dtype,
                sliding_window_size=None,
                chunk_size=None,
            )
            for i, layer in enumerate(self.model.layers)
        ]
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Attach the allocated K and V caches to each attention layer."""
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} is not allocated.")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # ── Weight loading ────────────────────────────────────────────────────

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the parameter name to checkpoint key map for this rank."""
        return build_weight_mappings(self.config, self.world_size, self.rank)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and dequantize the weights of this rank from the checkpoint."""
        mappings = self.weight_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict
        self.load_state_dict(state, strict=False, assign=True)
        logger.info(
            "MiniMax-M2 rank %d/%d loaded %d tensors for %d layers and experts %s.",
            self.rank,
            self.world_size,
            len(state),
            len(self.model.layers),
            _span(rank_experts(self.config, self.world_size, self.rank)),
        )

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Index the checkpoint only. The CPU compile does not need weights."""
        SafetensorsCheckpoint(checkpoint_path, cache_dir)._ensure_indexed()


def _span(experts: list[int]) -> str:
    return f"{experts[0]}..{experts[-1]}"


def build_weight_mappings(
    config: MiniMaxM2Config, tp_size: int, rank: int
) -> dict[str, str | list[str]]:
    """Return the parameter to checkpoint key map for ``rank``.

    The map covers every layer and the local experts of the rank.

    Example::

        >>> m = build_weight_mappings(MiniMaxM2Config(), 64, 0)
        >>> m["model.layers.0.self_attn.qkv_weight"][2]
        'model.layers.0.self_attn.k_proj.weight'
    """
    m: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.norm.weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    experts = rank_experts(config, tp_size, rank)
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        att = f"{p}.self_attn"
        # The fused QKV weight reads q_proj, k_proj and v_proj, in that order.
        m[f"{att}.qkv_weight"] = [
            f"{att}.{proj}_proj.{suffix}"
            for proj in ("q", "k", "v")
            for suffix in ("weight", "weight_scale_inv")
        ]
        o = f"{att}.o_proj"
        m[f"{att}.o_weight"] = [f"{o}.weight", f"{o}.weight_scale_inv"]
        m[f"{att}.q_norm.weight"] = f"{att}.q_norm.weight"
        m[f"{att}.k_norm.weight"] = f"{att}.k_norm.weight"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            m[f"{p}.{norm}.weight"] = f"{p}.{norm}.weight"
        moe = f"{p}.block_sparse_moe"
        m[f"{moe}.gate_weight"] = f"{moe}.gate.weight"
        m[f"{moe}.e_score_correction_bias"] = f"{moe}.e_score_correction_bias"
        m[f"{moe}.gate_up_weight"] = gate_up_expert_keys(moe, experts)
        m[f"{moe}.down_weight"] = expert_keys(moe, "w2", experts)
    return m
