# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash text model for the native backend.

Scope: the 45 text decoder layers, the embedding, the final norm and the
LM head. The checkpoint also holds 3 MTP layers (45-47), the vision tower and
the vision projector. The model does not load them.

>>> PARALLELISM <<<
The hidden state is replicated on each rank (no sequence parallelism). Each
decoder layer does one all-reduce after attention and one after the MLP or
MoE block. See ``layers.py`` for the parallel layout.
"""

import logging

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .attention import Step3p7Attention
from .config import Step3p7Config
from .layers import (
    ParallelLayout,
    Step3p7MLP,
    Step3p7RMSNorm,
    all_rope_tables,
    make_layout,
)
from .moe import Step3p7MoE

logger = logging.getLogger(__name__)

FIRST_LAYER = "layers.0.self_attn"


def is_prefill_step(attn_metadata: dict) -> bool:
    """Return True for a step whose query length is above the decode limit."""
    meta = attn_metadata[FIRST_LAYER]
    return meta["max_query_len"] > meta["decode_token_threshold"]


class Step3p7DecoderLayer(nn.Module):
    def __init__(self, config: Step3p7Config, layout: ParallelLayout, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.tp_group = get_tp_group()
        self.world_size = layout.world
        self.input_layernorm = Step3p7RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Step3p7RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = Step3p7Attention(config, layout, layer_idx)
        # <-- MODEL-SPECIFIC: a dense layer clamps with swiglu_limits_shared,
        # as the checkpoint's modeling code does.
        if config.is_moe(layer_idx):
            self.mlp = Step3p7MoE(config, layout, layer_idx)
        else:
            self.mlp = Step3p7MLP(
                config,
                layout,
                config.intermediate_size,
                config.swiglu_limits_shared[layer_idx],
                fp32_partial=True,
            )

    def forward(self, hidden, positions, rope_tables, attn_metadata, is_prefill):
        rope = rope_tables[self.layer_type]
        residual = hidden
        hidden = self.input_layernorm(hidden)
        if is_prefill:
            hidden = self.self_attn.forward_prefill(hidden, rope, attn_metadata)
        else:
            hidden = self.self_attn.forward_decode(
                hidden, positions, rope, attn_metadata
            )
        hidden = residual + hidden

        residual = hidden
        hidden = self.mlp(self.post_attention_layernorm(hidden))
        if self.world_size > 1:
            hidden = self.tp_group.all_reduce(hidden)
        # The dense MLP gives an fp32 sum. Cast it to the residual dtype.
        return residual + hidden.to(residual.dtype)


class Step3p7TextModel(nn.Module):
    def __init__(self, config: Step3p7Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.layout = make_layout(config, self.world_size, self.rank)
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
            ),
        )
        self.layers = nn.ModuleList(
            Step3p7DecoderLayer(config, self.layout, i)
            for i in range(config.num_hidden_layers)
        )
        self.norm = Step3p7RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids, positions, attn_metadata, is_prefill, rank=None):
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        rope_tables = all_rope_tables(self.config, positions, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, positions, rope_tables, attn_metadata, is_prefill)
        return self.norm(hidden)


class Step3p7ForCausalLM(nn.Module):
    """Step-3.7-Flash text model with the LM head and the on-device sampler."""

    def __init__(self, config: Step3p7Config):
        super().__init__()
        self.config = config
        self.model = Step3p7TextModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        layout = self.model.layout
        logger.info(
            "Step-3.7-Flash layout: world=%d tp_sub=%d ep_degree=%d local_experts=%d",
            layout.world,
            layout.tp_sub,
            layout.ep_degree,
            config.n_routed_experts // layout.ep_degree,
        )
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or debug_logits
        if config.vocab_size % self.world_size:
            raise ValueError(
                f"Vocab size {config.vocab_size} does not divide by the TP size "
                f"{self.world_size}. Use a TP size that divides the vocab size."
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
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "Step-3.7-Flash on Neuron does not accept inputs_embeds. "
                "Send token IDs."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Step-3.7-Flash on Neuron does not support speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        is_prefill = is_prefill_step(attn_metadata)
        hidden = self.model(input_ids, positions, attn_metadata, is_prefill, rank=rank)
        hidden = torch.index_select(hidden, dim=0, index=sampling_positions)
        logits = self.lm_head(hidden)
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
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None):
        return cls(Step3p7Config.from_configs(hf_config, neuron_config))

    # -- KV cache -----------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Return one KV spec for each layer.

        A sliding layer declares its window, so the runner keeps the blocks of
        the last 512 tokens and gives the layer a trimmed block table.
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_kv_heads,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict) -> None:
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {name} is not initialized. "
                    "Check that get_kv_spec lists each decoder layer."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # -- Weight loading -----------------------------------------------------

    def weight_mappings(self) -> dict:
        return checkpoint_mappings(self.config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(), device
        )
        state = result.state_dict
        params = dict(self.named_parameters())
        for name, tensor in state.items():
            if tensor.dtype != params[name].dtype:
                state[name] = tensor.to(params[name].dtype)
        missing = sorted(set(params) - set(state))
        if missing:
            raise RuntimeError(
                f"Checkpoint load gave no value for {len(missing)} parameters, "
                f"for example {missing[:3]}. Check the checkpoint key mappings."
            )
        logger.info(
            "Step-3.7-Flash rank %d/%d: loaded %d tensors; %d checkpoint keys "
            "not used (MTP layers and vision tower).",
            self.rank,
            self.world_size,
            len(state),
            len(result.unexpected_keys),
        )
        self.load_state_dict(state, strict=False, assign=True)


def checkpoint_mappings(config: Step3p7Config) -> dict:
    """Map each model parameter name to its checkpoint key or keys.

    A parameter with the same name as its checkpoint key needs no entry.

    Example:
        >>> checkpoint_mappings(cfg)["model.layers.3.mlp.router_bias"]
        'model.layers.3.moe.router_bias'
    """
    m = {}
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        m[f"{p}.self_attn.qkv_proj_weight"] = [
            f"{p}.self_attn.{proj}_proj.weight" for proj in ("q", "k", "v")
        ]
        for proj in ("g", "o"):
            m[f"{p}.self_attn.{proj}_proj_weight"] = f"{p}.self_attn.{proj}_proj.weight"
        if config.is_moe(i):
            m[f"{p}.mlp.router_weight"] = f"{p}.moe.gate.weight"
            m[f"{p}.mlp.router_bias"] = f"{p}.moe.router_bias"
            m[f"{p}.mlp.gate_up_weight"] = [
                f"{p}.moe.gate_proj.weight",
                f"{p}.moe.up_proj.weight",
            ]
            m[f"{p}.mlp.down_weight"] = f"{p}.moe.down_proj.weight"
            src, dst = f"{p}.share_expert", f"{p}.mlp.shared_experts"
        else:
            src, dst = f"{p}.mlp", f"{p}.mlp"
        for proj in ("gate", "up", "down"):
            m[f"{dst}.{proj}_proj_weight"] = f"{src}.{proj}_proj.weight"
    return m
