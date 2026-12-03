# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Step-3.5-Flash BF16 Implementation
==================================

Step-3.5-Flash is a 45-layer MoE decoder (288 experts, top-8, one shared
expert). It mixes full attention (64 heads, 1 of 4 layers) and sliding-window
attention (96 heads, window 512). Each attention layer has a head-wise
sigmoid output gate.

Supported parallelism: TP + EP over one world group, with SP in prefill. The
layout of the integration test is TP 64 on one trn2.48xlarge with ep_degree 16
(tp_sub 4).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Step-3.5-Flash specific code.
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
from vllm_neuron.utils.weight_loader import set_weight_loader

from .attention import Step3p5Attention
from .config import Step3p5Config
from .layers import ParallelLayout, Step3p5RMSNorm, runtime_layout
from .moe import Step3p5DenseBlock, Step3p5MoE
from .weights import build_mappings, vocab_loader

logger = logging.getLogger(__name__)

FIRST_LAYER = "layers.0.self_attn"


def is_decode_step(attn_metadata: dict) -> bool:
    meta = attn_metadata[FIRST_LAYER]
    return meta["max_query_len"] <= meta["decode_token_threshold"]


class Step3p5DecoderLayer(nn.Module):
    """Pre-norm decoder layer: attention, then a dense MLP or the MoE."""

    def __init__(self, config: Step3p5Config, layer_idx: int, layout: ParallelLayout):
        super().__init__()
        eps, dtype = config.rms_norm_eps, config.torch_dtype
        self.input_layernorm = Step3p5RMSNorm(config.hidden_size, eps, dtype)
        self.post_attention_layernorm = Step3p5RMSNorm(config.hidden_size, eps, dtype)
        self.self_attn = Step3p5Attention(config, layer_idx, layout)
        # <-- MODEL-SPECIFIC: the checkpoint names the MoE block "moe".
        self.is_moe = config.is_moe(layer_idx)
        if self.is_moe:
            self.moe = Step3p5MoE(config, layer_idx, layout)
        else:
            self.mlp = Step3p5DenseBlock(config, layout)

    def forward(self, hidden, positions, attn_metadata, is_decode: bool):
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = residual + self.self_attn(hidden, positions, attn_metadata, is_decode)
        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        ffn = self.moe if self.is_moe else self.mlp
        return residual + ffn(hidden, positions, is_decode)


class Step3p5Model(nn.Module):
    """Backbone. In prefill, each rank holds T / world tokens (SP)."""

    def __init__(self, config: Step3p5Config, layout: ParallelLayout):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = layout.world
        if config.vocab_size % self.world_size:
            raise ValueError(
                f"Vocab size {config.vocab_size} is not divisible by the world "
                f"size {self.world_size}. Use a world size that divides the vocab."
            )
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            vocab_loader(self.embed_tokens.vocab_size_per_rank, self.world_size),
        )
        self.layers = nn.ModuleList(
            Step3p5DecoderLayer(config, i, layout)
            for i in range(config.num_hidden_layers)
        )
        self.norm = Step3p5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        is_decode = is_decode_step(attn_metadata)
        hidden = self.embed_tokens(input_ids, scatter_tokens=not is_decode, rank=rank)
        for layer in self.layers:
            hidden = layer(hidden, positions, attn_metadata, is_decode)
        hidden = self.norm(hidden)
        # >>> PARALLELISM: gather the SP chunks for the LM head <<<
        if not is_decode and self.world_size > 1:
            hidden = self.tp_group.all_gather(hidden, dim=0)
        return hidden


class Step3p5ForCausalLM(nn.Module):
    """Step-3.5-Flash with a vocab-parallel LM head and on-device sampling."""

    def __init__(self, config: Step3p5Config, layout: ParallelLayout | None = None):
        super().__init__()
        self.config = config
        self.layout = layout or runtime_layout()
        self.tp_group = get_tp_group()
        self.world_size = self.layout.world
        self.rank = self.tp_group.rank_in_group
        self.model = Step3p5Model(config, self.layout)
        logger.info(
            "Step-3.5-Flash layout: world=%d ep_degree=%d tp_sub=%d layers=%d "
            "moe_layers=%d experts=%d local_experts=%d",
            self.layout.world,
            self.layout.ep_degree,
            self.layout.tp_sub,
            config.num_hidden_layers,
            len(config.moe_layers),
            config.num_experts,
            config.num_experts // self.layout.ep_degree,
        )

        ncfg = config.neuron_config
        self.on_device_sampling_config = (
            ncfg.on_device_sampling_config if ncfg else None
        )
        debug_logits = ncfg is not None and ncfg.debug_logits_dir is not None
        self._gather_logits = (
            ncfg is not None and ncfg.max_logprobs != 0
        ) or debug_logits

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
            vocab_loader(config.vocab_size // self.world_size, self.world_size),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    def _check_prefill_length(self, tokens: int) -> None:
        # >>> PARALLELISM: SP needs at least 2 tokens on each rank <<<
        if tokens <= self.world_size or tokens % self.world_size:
            raise ValueError(
                f"Prefill length {tokens} is not a multiple of the world size "
                f"{self.world_size} larger than it. Use prefill buckets that are "
                f"multiples of {self.world_size}."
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
                "Step-3.5-Flash does not support inputs_embeds. Give input_ids."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Step-3.5-Flash does not support speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        if not is_decode_step(attn_metadata):
            self._check_prefill_length(input_ids.shape[0])

        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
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
        return cls(Step3p5Config.from_configs(hf_config, neuron_config))

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Return one full-length KV spec for each layer.

        The sliding layers also keep a full-length cache. The attention code
        applies the 512-token window in its masks and kernels.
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
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict) -> None:
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {name} is not initialized. "
                    "Allocate the KV cache before the forward pass."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # -- Weights --------------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the sharded checkpoint for this rank.

        Each parameter keeps its own dtype. The router stays in fp32, and all
        other weights are bf16. strict=True makes a missing key an error.
        """
        mappings = build_mappings(self.config.num_hidden_layers, self.config.moe_layers)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        )
        state = result.state_dict
        missing = [n for n, _ in self.named_parameters() if n not in state]
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters have no checkpoint tensor, for "
                f"example {missing[:4]}. Check the checkpoint key mappings."
            )
        self.load_state_dict(state, strict=False, assign=True)
        logger.info(
            "Step-3.5-Flash rank %d loaded %d tensors for %d layers.",
            self.rank,
            len(state),
            self.config.num_hidden_layers,
        )
