# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Kolibri 1: validates the configuration and builds ``model.py``."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SUPPORTED_LAYER_TYPES = ("sliding_attention", "full_attention")

#: The KV cache dtypes that the attention code accepts.
SUPPORTED_KV_CACHE_DTYPES = ("auto", "bfloat16")


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A config without a part skips the
    checks of that part.

    The prefill attention sees only the tokens of the current step. So a
    prompt must prefill in one step, without prefix caching, chunked prefill
    or segmented prefill.

    Raises:
        ValueError: The KV cache dtype is not BF16; prefix caching is on;
            ``max_num_batched_tokens`` is smaller than ``max_model_len``;
            segmented prefill is configured; data parallelism or speculative
            decoding is configured.

    Example:
        >>> check_engine_config(None)  # outside an engine: nothing to check
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in SUPPORTED_KV_CACHE_DTYPES:
        raise ValueError(
            f"Kolibri 1 on Neuron keeps the KV cache in bfloat16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if getattr(cache_config, "enable_prefix_caching", False):
        raise ValueError(
            "Kolibri 1 on Neuron does not support prefix caching: the prefill "
            "attention does not read cached context. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )

    parallel_config = getattr(vllm_config, "parallel_config", None)
    dp_size = getattr(parallel_config, "data_parallel_size", 1) or 1
    if dp_size > 1:
        raise ValueError(
            f"Kolibri 1 on Neuron supports tensor and expert parallelism only, got "
            f"data_parallel_size={dp_size}. Use --data-parallel-size 1."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "Kolibri 1 on Neuron does not support speculative decoding. Remove "
            "--speculative-config."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    max_num_batched_tokens = scheduler_config.max_num_batched_tokens
    if max_num_batched_tokens < model_config.max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({model_config.max_model_len}). Kolibri 1 on Neuron "
            "prefills each prompt in one step. Set --max-num-batched-tokens to "
            "--max-model-len or larger."
        )
    neuron_config_dict = (
        (getattr(vllm_config, "additional_config", None) or {}).get("neuron_config")
    ) or {}
    if neuron_config_dict.get("kv_segment_size_buckets"):
        raise ValueError(
            "Kolibri 1 on Neuron does not support segmented prefill. Remove "
            "kv_segment_size_buckets from neuron_config."
        )


class Kolibri1ForCausalLM(nn.Module):
    """Factory that validates the config and selects the Kolibri 1 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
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
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the implementation."""
        from vllm.config import get_current_vllm_config_or_none

        cls._validate_config(hf_config, neuron_config)
        check_engine_config(get_current_vllm_config_or_none())

        from .model import Kolibri1ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        The model raises the TP divisibility errors when it builds the layers,
        because only the TP group gives the TP degree.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Kolibri 1 dtype {torch_dtype!r} is not supported. Use a bfloat16 "
                "checkpoint (the block FP8 checkpoint declares bfloat16)."
            )

        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Kolibri 1. "
                "The model computes in bfloat16. Leave neuron_config.quantization "
                "unset or set it to 'bf16'."
            )

        # vLLM turns the cleared quantization_config ({}) into
        # {"quant_method": ""}. A remaining method other than block FP8 is not
        # supported.
        quant = _get(hf_config, "quantization_config") or {}
        if not isinstance(quant, dict):
            quant = quant.to_dict()
        method = quant.get("quant_method")
        if method and method != "fp8":
            raise ValueError(
                f"Kolibri 1 supports block FP8 and BF16 checkpoints only, got "
                f"quant_method={method!r}."
            )

        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "Kolibri 1 attention_bias=True is not supported. "
                "Use a checkpoint without attention bias."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Kolibri 1 hidden_act={hidden_act!r} is not supported. "
                "Use a checkpoint with SiLU experts."
            )

        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Kolibri 1 tie_word_embeddings=True is not supported. "
                "Use a checkpoint with a separate lm_head."
            )

        rope_scaling = _get(hf_config, "rope_scaling")
        rope_parameters = _get(hf_config, "rope_parameters")
        for rope in (rope_scaling, rope_parameters):
            if isinstance(rope, dict):
                rope_type = rope.get("rope_type", rope.get("type"))
                if rope_type not in (None, "default"):
                    raise ValueError(
                        f"Kolibri 1 RoPE type {rope_type!r} is not supported. "
                        "Use a checkpoint with the default RoPE."
                    )

        layer_types = _get(hf_config, "layer_types")
        num_hidden_layers = _get(hf_config, "num_hidden_layers")
        if layer_types is not None:
            if num_hidden_layers is not None and len(layer_types) != num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(layer_types)}) is not equal to "
                    f"num_hidden_layers ({num_hidden_layers}). "
                    "Give one layer type for each decoder layer."
                )
            unknown = sorted(set(layer_types) - set(_SUPPORTED_LAYER_TYPES))
            if unknown:
                raise ValueError(
                    f"Kolibri 1 layer types {unknown} are not supported. "
                    f"Use only {list(_SUPPORTED_LAYER_TYPES)}."
                )
