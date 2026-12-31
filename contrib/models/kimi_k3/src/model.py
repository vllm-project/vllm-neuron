# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 / Kimi-K3.1 text model for vLLM-Neuron (torch implementation).

Layers (Kimi-K3: 93): KDA linear attention (69) or MLA (24, every 4th 1-based
layer and the last); Kimi-K3.1 adds a DSA indexer to every MLA layer. Layer 0
has a dense SiTU MLP, the others a latent MoE (896 experts, top-16, 2 shared).
Residuals are block attention residuals (AttnRes, block size 12).

This pass is the torch reference on the runner interface: compile-friendly
(static shapes per bucket, no data-dependent Python control flow), TP over
heads / intermediate dims, EP or TP for the experts, no sequence parallelism.
NKI kernels come later. See ``README.md`` for the cache design.
"""

import torch
from torch import nn
from transformers import PretrainedConfig

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import KimiK3Config
from .kda import KimiDeltaAttention
from .layers import KimiMLP, KimiRMSNorm, Weight, all_reduce, apply_attn_res, tp_info
from .mla import KimiMLAAttention
from .moe import KimiSparseMoeBlock
from .weight_loaders import expert_keys

CHECKPOINT_PREFIX = "language_model."


def _current_block_size() -> int:
    from vllm.config import get_current_vllm_config

    block_size = get_current_vllm_config().cache_config.block_size
    if not isinstance(block_size, int):
        raise ValueError(
            "Kimi-K3 sizes its KDA state cache from cache_config.block_size; "
            f"got {block_size!r}. Set --block-size."
        )
    return block_size


class KimiDecoderLayer(nn.Module):
    def __init__(self, config: KimiK3Config, layer_idx: int, tp_group, world_size, rank):
        super().__init__()
        self.layer_idx = layer_idx
        self.tp_group, self.world_size = tp_group, world_size
        dt, h, eps = config.torch_dtype, config.hidden_size, config.rms_norm_eps
        self.is_kda = config.is_kda_layer(layer_idx)
        attn_cls = KimiDeltaAttention if self.is_kda else KimiMLAAttention
        self.self_attn = attn_cls(config, layer_idx, tp_group, world_size, rank)
        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.block_sparse_moe = KimiSparseMoeBlock(config, layer_idx, tp_group, world_size, rank)
        else:
            self.mlp = KimiMLP(config, config.intermediate_size, rank, world_size)
        self.input_layernorm = KimiRMSNorm(h, eps, dt)
        self.post_attention_layernorm = KimiRMSNorm(h, eps, dt)
        self.block_size = config.attn_res_block_size
        if self.block_size is not None:
            self.self_attention_res_norm = KimiRMSNorm(h, eps, dt)
            self.mlp_res_norm = KimiRMSNorm(h, eps, dt)
            self.self_attention_res_proj = Weight((1, h), dt)
            self.mlp_res_proj = Weight((1, h), dt)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_moe:
            return self.block_sparse_moe(x)
        return all_reduce(self.mlp(x), self.tp_group, self.world_size)

    def forward(self, prefix_sum, blocks: list, positions, attn_metadata):
        """HF ``KimiDecoderLayer._forward_attn_residual`` (or the plain residual).

        Returns the new ``prefix_sum``; ``blocks`` (the block residuals) grows in place.
        """
        if self.block_size is None:
            h = prefix_sum
            h = h + self.self_attn(self.input_layernorm(h), positions, attn_metadata)
            return h + self._ffn(self.post_attention_layernorm(h))

        h = prefix_sum
        if blocks:
            h = apply_attn_res(prefix_sum, blocks, self.self_attention_res_proj, self.self_attention_res_norm)
        if self.layer_idx % self.block_size == 0:
            blocks.append(prefix_sum)
            prefix_sum = None
        a = self.self_attn(self.input_layernorm(h), positions, attn_metadata)
        prefix_sum = a if prefix_sum is None else prefix_sum + a
        h = apply_attn_res(prefix_sum, blocks, self.mlp_res_proj, self.mlp_res_norm)
        return prefix_sum + self._ffn(self.post_attention_layernorm(h))


class KimiLinearModel(nn.Module):
    def __init__(self, config: KimiK3Config, tp_group, world_size: int, rank: int):
        super().__init__()
        self.config = config
        dt, h = config.torch_dtype, config.hidden_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=h,
            dtype=dt,
            tp_group=tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=world_size,
                pad_shard=True,
            ),
        )
        self.layers = nn.ModuleList(
            [KimiDecoderLayer(config, i, tp_group, world_size, rank) for i in range(config.num_hidden_layers)]
        )
        self.norm = KimiRMSNorm(h, config.rms_norm_eps, dt)
        self.use_attn_res = config.attn_res_block_size is not None
        if self.use_attn_res:
            self.output_attn_res_norm = KimiRMSNorm(h, config.rms_norm_eps, dt)
            self.output_attn_res_proj = Weight((1, h), dt)

    def forward(self, input_ids, positions, attn_metadata, rank=None) -> torch.Tensor:
        h = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        blocks: list = []
        for i, layer in enumerate(self.layers):
            h = layer(h, blocks, positions, attn_metadata)
        if self.use_attn_res:
            h = apply_attn_res(h, blocks, self.output_attn_res_proj, self.output_attn_res_norm)
        return self.norm(h)


class KimiK3ForCausalLM(nn.Module):
    """Kimi-K3 / K3.1 text model with the runner interface of vLLM-Neuron."""

    def __init__(self, config: KimiK3Config):
        super().__init__()
        self.config = config
        self.tp_group, self.world_size, self.rank = tp_info()
        self.block_size = _current_block_size()
        self.model = KimiLinearModel(config, self.tp_group, self.world_size, self.rank)

        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        # Vocab-parallel LM head, padded to a multiple of the TP degree (163840 does
        # not divide by TP 96, for example).
        self.vocab_size = config.vocab_size
        self.vocab_per_rank = -(-config.vocab_size // self.world_size)
        self.lm_head = Weight((self.vocab_per_rank, config.hidden_size), config.torch_dtype)
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0, shard_size=self.vocab_per_rank, num_shards=self.world_size, pad_shard=True
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )
        for layer in self.model.layers:
            if layer.is_kda:
                layer.self_attn.cache_head_size(self.block_size)  # validates block_size

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Per-graph neuronx-cc arguments (docs/design/framework/per_bucket_compiler_args.md).

        Every graph compiles at ``-O1`` (neuronx-cc modular flow), for the many repeated
        decoder layers of Kimi-K3 and the compiler's instruction limit. An explicit
        ``--optimization-level`` from the caller wins (the runner then skips this).
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        return with_optimization_level(list(base or []), 1)

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None):
        return cls(KimiK3Config.from_configs(hf_config, neuron_config))

    # -- forward -----------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata=None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise ValueError("Kimi-K3 on Neuron is text only: send token ids.")
        if spec_decode_metadata is not None:
            raise ValueError("Kimi-K3 on Neuron does not support speculative decoding yet.")
        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
        if sampling_positions is not None:
            hidden = torch.index_select(hidden, 0, sampling_positions)
        logits = self._mask_vocab_padding(self.lm_head(hidden), rank)
        if self.on_device_sampling_config is None:
            return self._gather_vocab(logits)
        sampled = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered = self._gather_vocab(logits) if self._gather_logits else None
        return sampled, gathered

    def _gather_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        if self.world_size > 1:
            logits = self.tp_group.all_gather(logits, dim=1)
        return logits[:, : self.vocab_size]

    def _mask_vocab_padding(self, logits: torch.Tensor, rank: torch.Tensor | None) -> torch.Tensor:
        """Padded vocab rows (last rank) get the dtype minimum, so no sampler picks them.

        The graph is shared by the ranks (SPMD): the offset comes from a rank tensor."""
        if self.vocab_per_rank * self.world_size == self.vocab_size:
            return logits
        if rank is None:
            rank = self.tp_group.rank_in_group_tensor
        start = rank.reshape(1).to(torch.int64) * self.vocab_per_rank
        idx = torch.arange(self.vocab_per_rank, device=logits.device, dtype=torch.int64) + start
        return logits.masked_fill((idx >= self.vocab_size)[None, :], torch.finfo(logits.dtype).min)

    # -- KV cache ----------------------------------------------------------
    def get_kv_spec(self) -> KVSpec:
        """Key-only caches: MLA rows, DSA indexer keys, and KDA per-block state snapshots."""
        dt = self.config.torch_dtype
        layers = []
        for layer in self.model.layers:
            attn = layer.self_attn
            if layer.is_kda:
                size = attn.cache_head_size(self.block_size)
                layers.append(LayerSpec(attn.layer_name, 1, size, dt, key_only=True))
                continue
            layers.append(LayerSpec(attn.layer_name, 1, attn.cache_dim, dt, key_only=True))
            if attn.indexer is not None:
                layers.append(
                    LayerSpec(attn.indexer_name, 1, attn.indexer.head_dim, dt, key_only=True)
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.model.layers:
            attn = layer.self_attn
            names = [attn.layer_name]
            if not layer.is_kda and attn.indexer is not None:
                names.append(attn.indexer_name)
            for name in names:
                if name not in kv_caches:
                    raise KeyError(f"KV cache for layer {name} not initialized")
            attn.k_cache = kv_caches[attn.layer_name][0]
            if not layer.is_kda and attn.indexer is not None:
                attn.indexer.k_cache = kv_caches[attn.indexer_name][0]

    # -- weights -----------------------------------------------------------
    def get_weight_mappings(self) -> dict[str, str | list[str]]:
        """Parameter name -> checkpoint key(s) (``language_model.`` prefix)."""
        mappings = {}
        e = self.config.num_experts
        for name, _ in self.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf.startswith(("experts_w13", "experts_w2")):
                prefix = CHECKPOINT_PREFIX + name.rsplit(".", 1)[0]
                parts = leaf.split("_")  # experts_w13[_packed|_scale]
                kind = parts[2] if len(parts) == 3 else "weight"
                if parts[1] == "w13":
                    mappings[name] = expert_keys(prefix, "w1", e, kind) + expert_keys(prefix, "w3", e, kind)
                else:
                    mappings[name] = expert_keys(prefix, "w2", e, kind)
                continue
            mappings[name] = CHECKPOINT_PREFIX + name
        return mappings

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None):
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.get_weight_mappings(), device
        ).state_dict
        missing = sorted(set(dict(self.named_parameters())) - set(state))
        if missing:
            raise KeyError(f"Kimi-K3: {len(missing)} parameters not loaded, e.g. {missing[:5]}")
        self.load_state_dict(state, strict=False, assign=True)

    def load_weights_lite(self, checkpoint_path: str, device: torch.device, cache_dir: str | None):
        """CPU-compile path: no compile-time constants come from the checkpoint."""
        return None
