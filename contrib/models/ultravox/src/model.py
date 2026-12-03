# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Ultravox text decoder (BF16) on Neuron.

This module implements the text generation path of Ultravox: the Llama text
decoder (``llama_text.py``) and the ``lm_head``. The Whisper audio encoder and
the projector are not implemented, so the model takes text in and gives text
out.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Ultravox-specific.

PARALLELISM SHARDING:
  TP over the Q and KV heads, the MLP intermediate dimension and the
  vocabulary (embedding and LM head), with SP of the prefill residual stream.
  When the vocabulary is not a multiple of the TP size, the embedding and the
  LM head pad the shard of each rank, and the forward masks the pad logits.
"""

from __future__ import annotations

import math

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

from .config import UltravoxConfig
from .llama_text import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    LlamaTextConfig,
    wait_collective,
)


def _check_text_neuron_config(nc: NeuronConfig | None) -> None:
    """Reject the text features that this model does not implement."""
    if nc is None:
        return
    for name in (
        "embedding_dp_size",
        "attention_dp_size",
        "mlp_dp_size",
        "lm_head_dp_size",
    ):
        value = getattr(nc, name, 1) or 1
        if value > 1:
            raise ValueError(
                f"Ultravox does not support {name}={value}. Set {name} to 1."
            )


def build_text_weight_mappings(
    num_layers: int, prefix: str, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each parameter name of the model to its checkpoint key or keys.

    Args:
        num_layers: Number of decoder layers.
        prefix: The prefix of the text decoder keys: ``"language_model."`` in
            an Ultravox checkpoint that holds the text decoder, ``""`` in the
            checkpoint of ``text_model_id``.
        tie_word_embeddings: Load ``lm_head`` from the token embedding.

    Example:
        >>> m = build_text_weight_mappings(1, "language_model.", False)
        >>> m["lm_head.weight"]
        'language_model.lm_head.weight'
        >>> m["language_model.layers.0.self_attn.qkv_proj_weight"][0]
        'language_model.model.layers.0.self_attn.q_proj.weight'
    """
    hf_model = f"{prefix}model"
    mappings: dict[str, str | list[str]] = {}
    for i in range(num_layers):
        hf = f"{hf_model}.layers.{i}"
        ours = f"language_model.layers.{i}"
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{hf}.self_attn.q_proj.weight",
            f"{hf}.self_attn.k_proj.weight",
            f"{hf}.self_attn.v_proj.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"
        mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{hf}.post_attention_layernorm.weight"
        )
        mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
        mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
        mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
    mappings["language_model.embed_tokens.weight"] = f"{hf_model}.embed_tokens.weight"
    mappings["language_model.norm.weight"] = f"{hf_model}.norm.weight"
    mappings["lm_head.weight"] = (
        f"{hf_model}.embed_tokens.weight"
        if tie_word_embeddings
        else f"{prefix}lm_head.weight"
    )
    return mappings


class UltravoxTextModel(nn.Module):
    """Llama 3 text backbone: embedding, decoder layers and the final norm.

    >>> PARALLELISM: SP during prefill <<<
    """

    def __init__(self, config: LlamaTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: vocabulary-sharded embedding (pads the last shard) <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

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


class UltravoxForCausalLM(nn.Module):
    """The Ultravox text decoder with the language modeling head."""

    def __init__(self, config: UltravoxConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        nc = config.text_config.neuron_config
        _check_text_neuron_config(nc)

        self.language_model = UltravoxTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        # Gather the logits when logprobs are requested, or when the plugin's
        # debug_logits_dir option is set.
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        tc = config.text_config
        self.vocab_size = tc.vocab_size
        # >>> PARALLELISM: pad the vocabulary to a multiple of the TP size <<<
        self.padded_vocab_size = math.ceil(tc.vocab_size / self.world_size) * (
            self.world_size
        )
        if (
            self.padded_vocab_size != self.vocab_size
            and nc is not None
            and getattr(nc, "enable_structured_outputs", False)
        ):
            raise ValueError(
                f"The vocabulary ({self.vocab_size}) is not a multiple of the TP "
                f"size ({self.world_size}), and the padded vocabulary does not "
                "match the structured-output mask. Disable structured outputs, "
                "or use a TP size that divides the vocabulary."
            )
        # >>> PARALLELISM: column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            tc.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=tc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        # The last rank can hold fewer real rows. Fill the rest with zeros.
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
                pad_shard=True,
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
    ) -> "UltravoxForCausalLM":
        """Build the model from the Ultravox config and the text NeuronConfig."""
        return cls(UltravoxConfig.from_configs(hf_config, neuron_config))

    # ── Per-graph compiler arguments ─────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        The decode graph uses ``-O3``. The prefill graph keeps the base level.
        An explicit ``--optimization-level`` from the caller wins, because the
        runner then does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "decode":
            return with_optimization_level(base, 3)
        return base

    # ── Forward ──────────────────────────────────────────────────────────

    def _mask_pad_logits(self, logits: torch.Tensor, rank: torch.Tensor | None):
        """Set the logits of the pad vocabulary columns to the dtype minimum."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        per_rank = logits.shape[-1]
        col = torch.arange(per_rank, device=logits.device, dtype=torch.int64)
        if rank is None:
            col = col + self.rank * per_rank
        else:
            col = col + rank.to(torch.int64).reshape(-1)[0] * per_rank
        return torch.where(
            col < self.vocab_size,
            logits,
            torch.full_like(logits, torch.finfo(logits.dtype).min),
        )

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
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Ultravox does not support speculative decoding. Remove the "
                "speculative config."
            )
        if inputs_embeds is not None:
            raise NotImplementedError(
                "Ultravox does not support prompt embeddings. Send token ids."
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
            return logits[:, : self.vocab_size]

        # ── On-device sampling: the logits are vocabulary-sharded ────────
        logits = self._mask_pad_logits(logits, rank)

        # >>> PARALLELISM: gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
            gathered_logits = gathered_logits[:, : self.vocab_size]

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the head counts of one rank <<<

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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the bind."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != v_cache.dim():
                raise NotImplementedError(
                    f"{layer_name}: a packed FP8 K cache is not supported for "
                    "Ultravox. Unset fp8_packed_kv."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ── Weight loading ───────────────────────────────────────────────────

    def weight_mappings(self) -> dict[str, str | list[str]]:
        """Map each parameter of this model to the checkpoint key or keys."""
        return build_text_weight_mappings(
            len(self.language_model.layers),
            self.config.text_weight_prefix,
            self.config.tie_word_embeddings,
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text decoder and the LM head.

        The weights come from ``checkpoint_path`` (the Ultravox checkpoint)
        when the config has no ``text_model_id``, and from the checkpoint of
        ``text_model_id`` otherwise. The audio encoder and the projector
        tensors are not read.

        >>> PARALLELISM: the weight loaders shard for TP <<<
        """
        source = self.config.text_model_id or checkpoint_path
        mappings = self.weight_mappings()
        checkpoint = SafetensorsCheckpoint(source, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict

        missing = [name for name in mappings if name not in rank_sharded]
        if missing:
            raise RuntimeError(
                f"The text checkpoint {source} did not supply {len(missing)} "
                f"parameters, for example {missing[:3]}. Use an Ultravox "
                "checkpoint whose text decoder is in the checkpoint under "
                "language_model.*, or whose text_model_id names a Llama "
                "checkpoint."
            )
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.is_floating_point() and tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        on_meta = [n for n, p in self.named_parameters() if p.is_meta]
        if on_meta:
            raise RuntimeError(
                f"{len(on_meta)} parameters stay on the meta device after the "
                f"weight load, for example {on_meta[:3]}. Check the weight "
                "mappings."
            )
