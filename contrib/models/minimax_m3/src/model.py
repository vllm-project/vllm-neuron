# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M3 BF16 Implementation (text only)
==========================================

Supported parallelism: TP with SP prefill, on one node. The routed experts
use expert parallelism inside the TP group (see moe.py). The full model runs
at TP 64 on one trn2.48xlarge at LNC 2.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep for another model.
  # <-- MODEL-SPECIFIC: ...    MiniMax-M3-specific. Change for another model.

LOAD-TIME CONVERSIONS:
  - Q, K and V fuse into one TP-sharded QKV weight. The loader permutes the
    Q and K channels of each head for the partial RoPE (see layers.py).
  - The Q/K norm weights load as the gamma (1 + weight), in the same
    permuted channel layout.
  - The local experts fuse into the kernel layout: gate_up_proj_weight
    [E_L, H, 2, I] (w1 = gate, w3 = up) and down_proj_weight [E_L, I, H].
  - The loader splits the fp32 router weight into three exact bf16 parts.
    The correction bias stays in fp32.
  - The checkpoint keeps the vision tower, the projector and the sparse
    attention indexer. The model does not load them. See layers.py for the
    indexer equivalence at a context of 2048 tokens or less.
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

from .config import MiniMaxM3Config
from .layers import MiniMaxM3Attention, MiniMaxM3RMSNorm, MiniMaxM3RotaryEmbedding
from .moe import MiniMaxM3FeedForward

logger = logging.getLogger(__name__)

CKPT_PREFIX = "language_model."


def _is_prefill(attn_metadata: dict) -> bool:
    meta = attn_metadata["layers.0.self_attn"]
    return meta["max_query_len"] > meta["decode_token_threshold"]


class MiniMaxM3DecoderLayer(nn.Module):
    def __init__(self, config: MiniMaxM3Config, layer_idx: int):
        super().__init__()
        eps, dtype = config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = MiniMaxM3RMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = MiniMaxM3RMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = MiniMaxM3Attention(config, layer_idx)
        self.ffn = MiniMaxM3FeedForward(config, layer_idx)

    def forward(
        self,
        hidden_states,
        positions,
        position_embeddings,
        attn_metadata,
        is_prefill,
        rank,
    ):
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            position_embeddings,
            attn_metadata,
            is_prefill,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.ffn(
            self.post_attention_layernorm(hidden_states), is_prefill, rank, positions
        )
        return residual + hidden_states


class MiniMaxM3Model(nn.Module):
    """Backbone. >>> PARALLELISM: SP chunks the prefill tokens. <<<"""

    def __init__(self, config: MiniMaxM3Config):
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
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                pad_shard=True,
            ),
        )
        self.layers = nn.ModuleList(
            MiniMaxM3DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = MiniMaxM3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = MiniMaxM3RotaryEmbedding(config)

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        is_prefill = _is_prefill(attn_metadata)
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        position_embeddings = self.rotary_emb(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                is_prefill,
                rank,
            )
        hidden_states = self.norm(hidden_states)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


def build_checkpoint_mappings(
    config: MiniMaxM3Config, tp_rank: int, tp_size: int
) -> dict[str, str | list[str]]:
    """Map each model parameter name to its checkpoint key or keys.

    The result depends on the rank, because each rank loads only its
    local experts.
    """
    if config.num_local_experts % tp_size != 0:
        raise ValueError(
            f"The TP size {tp_size} does not divide the "
            f"{config.num_local_experts} experts."
        )
    per_rank = config.num_local_experts // tp_size
    experts = range(tp_rank * per_rank, (tp_rank + 1) * per_rank)
    p = CKPT_PREFIX + "model."
    maps: dict[str, str | list[str]] = {
        "model.embed_tokens.weight": p + "embed_tokens.weight",
        "model.norm.weight": p + "norm.weight",
        "lm_head.weight": CKPT_PREFIX + "lm_head.weight",
    }
    for i in range(config.num_hidden_layers):
        src, dst = f"{p}layers.{i}", f"model.layers.{i}"
        att = f"{src}.self_attn"
        maps[f"{dst}.self_attn.qkv_proj_weight"] = [
            f"{att}.q_proj.weight",
            f"{att}.k_proj.weight",
            f"{att}.v_proj.weight",
        ]
        maps[f"{dst}.self_attn.o_proj_weight"] = f"{att}.o_proj.weight"
        maps[f"{dst}.self_attn.q_norm_gamma"] = f"{att}.q_norm.weight"
        maps[f"{dst}.self_attn.k_norm_gamma"] = f"{att}.k_norm.weight"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            maps[f"{dst}.{norm}.weight"] = f"{src}.{norm}.weight"
        if not config.moe_layers[i]:
            for proj in ("gate", "up", "down"):
                maps[f"{dst}.ffn.mlp.{proj}_proj_weight"] = (
                    f"{src}.mlp.{proj}_proj.weight"
                )
            continue
        moe_src, moe_dst = f"{src}.block_sparse_moe", f"{dst}.ffn.block_sparse_moe"
        maps[f"{moe_dst}.gate.weight_split"] = f"{moe_src}.gate.weight"
        maps[f"{moe_dst}.gate.e_score_correction_bias"] = (
            f"{moe_src}.e_score_correction_bias"
        )
        for proj in ("gate", "up", "down"):
            maps[f"{moe_dst}.shared_experts.{proj}_proj_weight"] = (
                f"{moe_src}.shared_experts.{proj}_proj.weight"
            )
        # The fused gate/up weight lists the w1 slices, then the w3 slices.
        maps[f"{moe_dst}.experts.gate_up_proj_weight"] = [
            f"{moe_src}.experts.{e}.w1.weight" for e in experts
        ] + [f"{moe_src}.experts.{e}.w3.weight" for e in experts]
        maps[f"{moe_dst}.experts.down_proj_weight"] = [
            f"{moe_src}.experts.{e}.w2.weight" for e in experts
        ]
    return maps


class MiniMaxM3ForCausalLM(nn.Module):
    """MiniMax-M3 text model with a column-parallel LM head and a sampler."""

    def __init__(self, config: MiniMaxM3Config):
        super().__init__()
        self.config = config
        self.model = MiniMaxM3Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        ncfg = config.neuron_config
        self.on_device_sampling_config = (
            ncfg.on_device_sampling_config if ncfg else None
        )
        self._gather_logits = ncfg is not None and (
            ncfg.max_logprobs != 0 or ncfg.debug_logits_dir is not None
        )
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The TP size {self.world_size} does not divide the vocabulary "
                f"size {config.vocab_size}. Use a TP size that divides it."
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
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "MiniMax-M3 on Neuron takes text token IDs only. Input "
                "embeddings (images, videos or prompt embeddings) are not "
                "supported."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decoding is not supported for MiniMax-M3. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        tokens = input_ids.shape[0]
        if _is_prefill(attn_metadata) and (
            tokens <= self.world_size or tokens % self.world_size != 0
        ):
            raise ValueError(
                f"The prefill token count {tokens} is not a multiple of the TP "
                f"size {self.world_size}, or is too small for SP. Use prefill "
                "buckets that are multiples of the TP size."
            )
        if rank is None:
            # >>> PARALLELISM: the stamped tensor keeps one graph for all ranks <<<
            rank = self.tp_group.rank_in_group_tensor
        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden = torch.index_select(hidden, 0, sampling_positions)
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
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(MiniMaxM3Config.from_configs(hf_config, neuron_config))

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_kv_heads_per_rank,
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
                raise RuntimeError(f"The KV cache for layer {name} is not initialized.")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load this rank's shard of every text weight.

        Each parameter keeps its own dtype. The router weight is three exact
        bf16 parts of the fp32 checkpoint weight.
        """
        mappings = build_checkpoint_mappings(self.config, self.rank, self.world_size)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict
        # The model is built on the meta device. A parameter that the loader
        # does not fill stays on meta, and a later move to the device does
        # not give its values.
        missing = sorted(set(dict(self.named_parameters())) - set(state))
        meta = sorted(name for name, t in state.items() if t.is_meta)
        if missing or meta:
            raise RuntimeError(
                f"The MiniMax-M3 loader did not fill {(missing + meta)[:10]}. "
                "Check build_checkpoint_mappings and the weight loaders."
            )
        self.load_state_dict(state, strict=False, assign=True)
        moe_layers = sum(self.config.moe_layers)
        per_rank = self.config.num_local_experts // self.world_size
        logger.info(
            "MiniMax-M3 rank %d loaded %d tensors: %d layers, %d MoE layers, "
            "experts %d-%d of %d in each MoE layer.",
            self.rank,
            len(state),
            len(self.model.layers),
            moe_layers,
            self.rank * per_rank,
            (self.rank + 1) * per_rank - 1,
            self.config.num_local_experts,
        )
