# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open BF16 Implementation
==============================

Solar-Open (``SolarOpenForCausalLM``) for the Neuron native backend.

Architecture (MODEL-SPECIFIC):
    embed -> 48 x [RMSNorm -> GQA attention (YaRN) -> residual ->
                   RMSNorm -> MoE (128 routed experts top-8 + 1 shared) ->
                   residual] -> RMSNorm -> untied lm_head

Parallelism: TP for attention, EP (= TP size) for the routed experts, SP
during prefill.
"""

import logging

import torch
import torch.nn.functional as F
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

from .attention import SolarOpenAttention
from .config import SolarOpenConfig
from .moe import SolarOpenMoE
from .rope import SolarOpenRotaryEmbedding
from .weight_loaders import local_expert_keys

logger = logging.getLogger(__name__)


class SolarOpenRMSNorm(nn.Module):
    """RMSNorm. HF computes the variance in float32, as F.rms_norm does."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        x = F.rms_norm(x, self.weight.shape, None, self.variance_epsilon)
        return self.weight * x.to(input_dtype)


def is_decode_step(attn_metadata: dict) -> bool:
    """Return True when the metadata describes a decode step."""
    meta = attn_metadata["layers.0.self_attn"]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


class SolarOpenDecoderLayer(nn.Module):
    """One decoder layer: pre-norm attention and pre-norm MoE."""

    def __init__(self, config: SolarOpenConfig, layer_idx: int):
        super().__init__()
        eps, dtype = config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = SolarOpenRMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = SolarOpenRMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = SolarOpenAttention(config, layer_idx)
        self.mlp = SolarOpenMoE(config)
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
    ) -> torch.Tensor:
        is_decode = is_decode_step(attn_metadata)
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states), positions, is_decode
        )
        return residual + hidden_states


class SolarOpenModel(nn.Module):
    """Solar-Open backbone with SP during prefill."""

    def __init__(self, config: SolarOpenConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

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
            SolarOpenDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = SolarOpenRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = SolarOpenRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_prefill = not is_decode_step(attn_metadata)
        # >>> PARALLELISM: The embedding scatters tokens for SP in prefill <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = self.norm(hidden_states)
        # >>> PARALLELISM: All-gather the SP slices <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


class SolarOpenForCausalLM(nn.Module):
    """Solar-Open with a column-parallel lm_head and on-device sampling."""

    def __init__(self, config: SolarOpenConfig):
        super().__init__()
        self.config = config
        self.model = SolarOpenModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        self._gather_logits = neuron_config is not None and (
            neuron_config.max_logprobs != 0
            or neuron_config.debug_logits_dir is not None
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
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Solar-Open does not support inputs_embeds. Give input_ids."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Solar-Open does not support speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        tokens = input_ids.shape[0]
        if not is_decode_step(attn_metadata) and (
            tokens <= self.world_size or tokens % self.world_size != 0
        ):
            raise ValueError(
                f"Prefill length ({tokens}) is not a multiple of the world size "
                f"({self.world_size}) larger than it. Check the prefill buckets."
            )
        hidden_states = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)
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
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "SolarOpenForCausalLM":
        return cls(SolarOpenConfig.from_configs(hf_config, neuron_config))

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for {name} is missing. Allocate the KV cache "
                    "for each layer in get_kv_spec()."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """Return the parameter name -> checkpoint key(s) map of this rank.

        A parameter that is not in the map uses its own name as the key
        (embedding, final norm, lm_head).
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id, layer in enumerate(self.model.layers):
            mappings.update(_layer_mappings(layer_id, layer))
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the BF16 checkpoint. Only local experts load."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        self.load_state_dict(state, strict=False, assign=True)


def _layer_mappings(
    layer_id: int, layer: SolarOpenDecoderLayer
) -> dict[str, str | list[str]]:
    """Return the checkpoint key map of one decoder layer."""
    prefix = f"model.layers.{layer_id}"
    attn = f"{prefix}.self_attn"
    mlp = f"{prefix}.mlp"
    mappings: dict[str, str | list[str]] = {
        f"{attn}.qkv_proj_weight": [
            f"{attn}.q_proj.weight",
            f"{attn}.k_proj.weight",
            f"{attn}.v_proj.weight",
        ],
        f"{attn}.o_proj_weight": f"{attn}.o_proj.weight",
        f"{mlp}.router_weight": f"{mlp}.gate.weight",
        f"{mlp}.e_score_correction_bias": f"{mlp}.gate.e_score_correction_bias",
    }
    for proj in ("gate", "up", "down"):
        mappings[f"{mlp}.shared_{proj}_proj_weight"] = (
            f"{mlp}.shared_experts.{proj}_proj.weight"
        )
    for name, keys in local_expert_keys(prefix, layer.mlp.local_expert_range).items():
        mappings[f"{mlp}.{name}"] = keys
    return mappings
