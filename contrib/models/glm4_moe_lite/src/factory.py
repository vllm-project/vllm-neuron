# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Glm4MoeLite model selection based on configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(config, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class Glm4MoeLiteForCausalLM(nn.Module):
    """Factory that validates the config and selects the Glm4MoeLite implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The factory stores the selected implementation and delegates forward() calls to it.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Delegate forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create model from configs. Returns the selected implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Select and instantiate the implementation based on config."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Glm4MoeLiteForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Stop at construction with a clear error. A configuration that this
        implementation does not cover must not continue to a shape error in a
        kernel.

        Raises:
            ValueError: The checkpoint or the config is not supported.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Glm4MoeLite on Neuron supports only bfloat16, not {torch_dtype!r}. "
                "Use the BF16 checkpoint."
            )

        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Glm4MoeLite on Neuron has no quantized weight path. "
                "Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Glm4MoeLite on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        if _get(hf_config, "q_lora_rank") is None:
            raise ValueError(
                "Glm4MoeLite on Neuron needs q_lora_rank. "
                "The direct q_proj variant is not implemented."
            )

        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "Glm4MoeLite on Neuron has no attention bias, but the config sets "
                "attention_bias=true. Use a config without attention bias."
            )

        rope_scaling = _get(hf_config, "rope_scaling")
        if isinstance(rope_scaling, dict) and rope_scaling.get(
            "rope_type", rope_scaling.get("type", "default")
        ) not in (None, "default"):
            raise ValueError(
                f"Glm4MoeLite on Neuron supports only default RoPE, not {rope_scaling!r}."
            )

        n_group = _get(hf_config, "n_group", 1) or 1
        topk_group = _get(hf_config, "topk_group", 1) or 1
        if n_group != topk_group:
            raise ValueError(
                f"Glm4MoeLite on Neuron needs n_group == topk_group, not "
                f"n_group={n_group} and topk_group={topk_group}. "
                "Grouped expert selection is not implemented."
            )

        topk_method = _get(hf_config, "topk_method") or "noaux_tc"
        if topk_method != "noaux_tc":
            raise ValueError(
                f"Glm4MoeLite on Neuron supports only topk_method 'noaux_tc', "
                f"not {topk_method!r}."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                "Glm4MoeLite on Neuron supports only the silu activation, not "
                f"{hidden_act!r}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a default config without a model config, so the length check is
        skipped there.

        Raises:
            ValueError: vLLM sizes the KV cache for the MLA latent, segmented
                prefill is on, or a prompt could prefill in more than one
                step.
        """
        model_config = getattr(vllm_config, "model_config", None)
        if getattr(model_config, "use_mla", False):
            # The model expands the MLA latent to K and V for each head
            # (get_kv_spec), so the cache must hold K and V per head.
            raise ValueError(
                "Glm4MoeLite on Neuron keeps an expanded K/V cache, but vLLM "
                "sizes the KV cache for the compressed MLA latent. Set "
                "VLLM_MLA_DISABLE=1."
            )
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        max_num_batched_tokens = getattr(
            scheduler_config, "max_num_batched_tokens", None
        )
        max_model_len = getattr(model_config, "max_model_len", None)
        cls._validate_prefill_config(
            neuron_config,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
        )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int | None,
        max_model_len: int | None,
    ) -> None:
        """Refuse a prefill that would not read the cached context.

        A prefill step runs flash attention over its own tokens only. This
        implementation has no segmented prefill path, so a prompt must
        prefill in one step: ``max_num_batched_tokens`` must be at least
        ``max_model_len``, and ``kv_segment_size_buckets`` must stay unset.

        Raises:
            ValueError: ``kv_segment_size_buckets`` is set, or
                ``max_num_batched_tokens`` is smaller than ``max_model_len``.

        Example:
            >>> Glm4MoeLiteForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = getattr(neuron_config, "kv_segment_size_buckets", None)
        if segments:
            raise ValueError(
                f"Glm4MoeLite on Neuron does not support segmented prefill "
                f"(kv_segment_size_buckets={segments}). Remove "
                f"kv_segment_size_buckets from neuron_config, and set "
                f"max_num_batched_tokens to max_model_len."
            )
        if (
            max_num_batched_tokens is not None
            and max_model_len is not None
            and max_num_batched_tokens < max_model_len
        ):
            raise ValueError(
                f"Glm4MoeLite on Neuron prefills each prompt in one step, so "
                f"max_num_batched_tokens ({max_num_batched_tokens}) must be at "
                f"least max_model_len ({max_model_len}). Set "
                f"max_num_batched_tokens to max_model_len."
            )
