# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mistral-Small-3.1 text model (BF16) on Neuron.

``Mistral3ForConditionalGeneration`` here is the text path of the checkpoint:
the Mistral text decoder (``text_model.py``) and the separate LM head. The
Pixtral vision tower and the multimodal projector are not built, and their
weights are not read.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Mistral3-specific.

PARALLELISM SHARDING:
  TP over the attention heads, the MLP intermediate dimension and the
  vocabulary (131072 ids), with SP of the residual stream during prefill.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .checkpoint import hf_shard_dir
from .config import Mistral3TextConfig
from .text_model import (
    Mistral3DecoderLayer,
    Mistral3RMSNorm,
    Mistral3RotaryEmbedding,
    is_prefill_step,
    wait_collective,
)

# <-- MODEL-SPECIFIC: the checkpoint prefixes of the text decoder and its head.
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def build_text_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
    """Map each parameter name of the model to its checkpoint key or keys.

    Args:
        num_layers: The number of text decoder layers.

    Returns:
        A dict from parameter name to checkpoint key (a key list for the fused
        QKV weight).

    Example:
        >>> m = build_text_weight_mappings(1)
        >>> m["lm_head.weight"]
        'language_model.lm_head.weight'
        >>> m["language_model.layers.0.self_attn.qkv_proj_weight"][0]
        'language_model.model.layers.0.self_attn.q_proj.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for i in range(num_layers):
        ours = f"language_model.layers.{i}"
        ckpt = f"{HF_TEXT_PREFIX}.layers.{i}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{ckpt}.self_attn.q_proj.weight",
            f"{ckpt}.self_attn.k_proj.weight",
            f"{ckpt}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{ckpt}.self_attn.o_proj.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{ckpt}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{ckpt}.post_attention_layernorm.weight"
        )
        for name in ("gate", "up", "down"):
            mappings[f"{ours}.mlp.{name}_proj_weight"] = (
                f"{ckpt}.mlp.{name}_proj.weight"
            )
    mappings["language_model.embed_tokens.weight"] = (
        f"{HF_TEXT_PREFIX}.embed_tokens.weight"
    )
    mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
    mappings["lm_head.weight"] = HF_LM_HEAD_KEY
    return mappings


class Mistral3TextModel(nn.Module):
    """Mistral text backbone: embedding, decoder layers, final norm.

    >>> PARALLELISM: SP during prefill <<<
    - After the embedding: each TP rank holds ``T / TP`` tokens.
    - After the final norm: all-gather to rebuild the full sequence.
    During decode every rank processes every token.
    """

    def __init__(self, config: Mistral3TextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocabulary-sharded embedding (it sets its own
        # weight loader) <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                Mistral3DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Mistral3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Mistral3RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the decoder.

        Args:
            input_ids: ``[T]`` token ids.
            positions: ``[T]`` positions.
            attn_metadata: The per-layer attention metadata of the runner.
            rank: The TP rank as a tensor, so that the embedding shard offset
                stays a runtime value and all ranks share one graph.

        Returns:
            ``[T, hidden]`` hidden states after the final norm.
        """
        is_prefill = is_prefill_step(attn_metadata)

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters to SP in prefill <<<
        hidden_states = wait_collective(
            self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank)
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

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )
        return hidden_states


class Mistral3ForConditionalGeneration(nn.Module):
    """The Mistral-Small-3.1 text decoder with the language modeling head.

    Args:
        config: The text config.
    """

    def __init__(self, config: Mistral3TextConfig):
        super().__init__()
        self.config = config
        self.text_config = config
        nc = config.neuron_config

        self.language_model = Mistral3TextModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        # Gather the logits when logprobs are requested, or when the plugin's
        # debug_logits_dir option is set.
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        # >>> PARALLELISM: column-parallel LM head, sharded on the vocabulary <<<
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
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
                is_storage_transposed=False,
            ),
        )
        self.sampler = None
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Mistral3ForConditionalGeneration":
        """Build the model from the checkpoint config and the Neuron config.

        Example:
            >>> model = Mistral3ForConditionalGeneration.from_configs(  # doctest: +SKIP
            ...     hf_config, neuron_config
            ... )
        """
        return cls(Mistral3TextConfig.from_configs(hf_config, neuron_config))

    # ── Forward ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step.

        Returns:
            Without on-device sampling, the ``[num_samples, vocab]`` logits.
            With it, ``(sampled_tokens, gathered_logits)``; ``gathered_logits``
            is None unless logprobs are requested.

        Raises:
            NotImplementedError: For speculative decoding.
            ValueError: For a prefill length that SP cannot split.
        """
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported. Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        is_prefill = is_prefill_step(attn_metadata)

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not valid for SP with world size "
                f"{self.world_size}. Use a prefill bucket that is a multiple of "
                "the world size and larger than it."
            )

        hidden_states = self.language_model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # ── No on-device sampling: the logits have the full vocabulary ───
        if self.on_device_sampling_config is None:
            return logits

        # >>> PARALLELISM: gather the vocabulary-sharded logits for logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank KV head count <<<

    def get_kv_spec(self) -> KVSpec:
        """Return one full-attention KV layer spec for each decoder layer."""
        layers = []
        for i, layer in enumerate(self.language_model.layers):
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
        """Bind the K and V cache tensors of the runner to each layer.

        Raises:
            KeyError: If the runner did not allocate a cache for a layer.
            NotImplementedError: If the runner allocated a packed FP8 K cache.
        """
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache for layer {layer_name} is not initialized. "
                    "Allocate a KV cache for each decoder layer."
                )
            attn = layer.self_attn
            attn.k_cache = kv_caches[layer_name][0]
            attn.v_cache = kv_caches[layer_name][1]
            if attn.k_cache.dim() == attn.v_cache.dim() + 1:
                raise NotImplementedError(
                    f"{layer_name}: the runner allocated a packed FP8 K cache. "
                    "This model keeps the KV cache in BF16. Unset fp8_packed_kv "
                    "and --kv-cache-dtype."
                )

    # ── Weight loading ───────────────────────────────────────────────────

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and LM head weights of this TP rank.

        >>> PARALLELISM: the weight loaders shard each tensor for the rank <<<

        Only the HuggingFace-format shards of the checkpoint are read (see
        ``checkpoint.hf_shard_dir``). The vision tower and projector tensors
        in them have no mapping, so they are not read.

        Raises:
            ValueError: If the checkpoint does not give every parameter.

        Example:
            >>> model.load_weights("/path/to/checkpoint", device, None)  # doctest: +SKIP
        """
        mappings = build_text_weight_mappings(len(self.language_model.layers))
        with hf_shard_dir(checkpoint_path, cache_dir) as shard_dir:
            checkpoint = SafetensorsCheckpoint(shard_dir, cache_dir)
            # strict=False: the vision and projector tensors have no mapping.
            state_dict = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device, strict=False
            ).state_dict
        missing = [
            name for name, _ in self.named_parameters() if name not in state_dict
        ]
        if missing:
            raise ValueError(
                f"The checkpoint did not give {len(missing)} parameters, for "
                f"example {missing[:3]}. Use a Mistral3ForConditionalGeneration "
                "checkpoint in the HuggingFace format."
            )
        dtype = self.config.torch_dtype
        for name, tensor in state_dict.items():
            if tensor.dtype != dtype:
                state_dict[name] = tensor.to(dtype)
        self.load_state_dict(state_dict, strict=True, assign=True)
