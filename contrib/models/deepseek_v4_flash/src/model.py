# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V4-Flash model on Neuron.

Parallel layout (tensor parallel size ``tp``, no data parallelism):

- Attention: ``tp`` ranks split the 64 heads and the grouped output
  projection exactly. See ``AttnLayout``. At ``tp = 64`` each rank holds one
  head and the ``wo_a`` columns of that head.
- MoE: each rank holds ``256 / tp`` complete routed experts (4 at TP 64) and
  a ``2048 / tp`` slice of the shared expert.
- Embedding and LM head: split on the vocabulary dimension.
- The hyper-connection, norm, router and compressor weights are copied
  on every rank.

Every rank holds all tokens. One fp32 all-reduce after the attention and
one after the MoE sum the rank-local partial outputs.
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

from .attention import KV_HEAD_SIZE, DeepseekV4Attention
from .config import DeepseekV4FlashConfig
from .layers import HyperConnection, HyperHead, RMSNorm, hc_merge
from .mappings import checkpoint_mappings
from .moe import DeepseekV4MoE
from .weights import cast_loader

logger = logging.getLogger(__name__)


def _all_reduce(tp_group, x: torch.Tensor) -> torch.Tensor:
    if tp_group.world_size == 1:
        return x
    return tp_group.all_reduce(x)


class DeepseekV4Layer(nn.Module):
    """One decoder layer: attention and MoE, each inside a hyper-connection."""

    def __init__(
        self, cfg: DeepseekV4FlashConfig, layer_idx: int, rank: int, world_size: int
    ):
        super().__init__()
        dt = cfg.torch_dtype
        self.attn = DeepseekV4Attention(cfg, layer_idx, rank, world_size)
        self.ffn = DeepseekV4MoE(cfg, layer_idx, rank, world_size)
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dt)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dt)
        self.hc_attn = HyperConnection(cfg)
        self.hc_ffn = HyperConnection(cfg)
        for p in (self.attn_norm.weight, self.ffn_norm.weight):
            set_weight_loader(p, cast_loader(torch.float32))
        for hc in (self.hc_attn, self.hc_ffn):
            for p in hc.parameters():
                set_weight_loader(p, cast_loader(torch.float32))

    def forward(self, h, positions, input_ids, attn_metadata, tp_group):
        post, comb, x = self.hc_attn(h)
        a = self.attn(self.attn_norm(x), positions, attn_metadata)
        a = _all_reduce(tp_group, a).to(h.dtype)
        h = hc_merge(h, a, post, comb)
        post, comb, x = self.hc_ffn(h)
        m = self.ffn(self.ffn_norm(x), input_ids)
        m = _all_reduce(tp_group, m).to(h.dtype)
        return hc_merge(h, m, post, comb)


class DeepseekV4Model(nn.Module):
    """Embedding, decoder layers, hyper head and final norm."""

    def __init__(self, cfg: DeepseekV4FlashConfig):
        super().__init__()
        self.cfg = cfg
        self.tp_group = get_tp_group()
        ws, rank = self.tp_group.world_size, self.tp_group.rank_in_group
        self.embed = VocabDimShardedEmbedding(
            vocab_size=cfg.vocab_size,
            embed_dim=cfg.hidden_size,
            dtype=cfg.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            DeepseekV4Layer(cfg, i, rank, ws) for i in range(cfg.num_hidden_layers)
        )
        self.hc_head = HyperHead(cfg)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.torch_dtype)
        for p in (*self.hc_head.parameters(), self.norm.weight):
            set_weight_loader(p, cast_loader(torch.float32))

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        e = self.embed(input_ids, scatter_tokens=False, rank=rank)
        h = e.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        for layer in self.layers:
            h = layer(h, positions, input_ids, attn_metadata, self.tp_group)
        return self.norm(self.hc_head(h))


class DeepseekV4ForCausalLM(nn.Module):
    """DeepSeek-V4-Flash with the vocabulary-parallel LM head and sampler.

    Example:
        >>> model = DeepseekV4ForCausalLM.from_configs(hf_config, neuron_config)
        >>> model.load_weights("/path/to/DeepSeek-V4-Flash", device, None)
    """

    def __init__(self, config: DeepseekV4FlashConfig):
        super().__init__()
        self.config = config
        self.model = DeepseekV4Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Vocabulary size {config.vocab_size} is not divisible by tensor "
                f"parallel size {self.world_size}. Use a size that divides it."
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
                self.on_device_sampling_config, process_group=self.tp_group.device_group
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            raise ValueError("DeepSeek-V4-Flash does not accept inputs_embeds.")
        if spec_decode_metadata is not None:
            raise ValueError(
                "DeepSeek-V4-Flash does not support speculative decoding. "
                "Remove the speculative configuration."
            )
        positions = positions.to(torch.int32)
        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
        if sampling_positions is not None:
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
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "DeepseekV4ForCausalLM":
        return cls(DeepseekV4FlashConfig.from_configs(hf_config, neuron_config))

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Return one full-attention KV layer of head size 1536 for each layer."""
        layers = [
            LayerSpec(
                name=f"layers.{i}.self_attn",
                num_kv_heads=1,
                head_size=KV_HEAD_SIZE,
                dtype=self.config.torch_dtype,
                sliding_window_size=None,
                chunk_size=None,
            )
            for i in range(len(self.model.layers))
        ]
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Attach the K and V cache of each layer."""
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {name} is missing. Check the KV spec."
                )
            layer.attn.k_cache = kv_caches[name][0]
            layer.attn.v_cache = kv_caches[name][1]

    # -- Weight loading -------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and dequantize the rank-local weights from the checkpoint.

        The loader casts each tensor to the dtype of its parameter. A missing
        checkpoint key raises an error, so a partial checkpoint cannot load.
        The multi-token prediction weights (``mtp.*``) and the CSA indexer
        weights are not loaded.
        """
        mappings = checkpoint_mappings(self.config, self.rank, self.world_size)
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        params = dict(self.named_parameters())
        absent = [n for n in params if n not in result.state_dict]
        if absent:
            raise RuntimeError(
                f"Rank {self.rank} did not load {len(absent)} parameters, for "
                f"example {absent[:3]}. Check the checkpoint and the mappings."
            )
        experts = self.model.layers[0].ffn.experts
        logger.info(
            "DeepSeek-V4-Flash rank %d of %d loaded %d tensors for %d layers. "
            "Local routed experts: %d to %d of %d in each layer.",
            self.rank,
            self.world_size,
            len(result.state_dict),
            len(self.model.layers),
            experts[0],
            experts[-1],
            self.config.n_routed_experts,
        )
