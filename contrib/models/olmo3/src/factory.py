# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for OLMo-3: validates the configuration and builds ``model.py``."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SUPPORTED_LAYER_TYPES = ("sliding_attention", "full_attention")

#: The KV cache dtypes that the attention code accepts.
SUPPORTED_KV_CACHE_DTYPES = ("auto", "bfloat16")


def check_prefill_chunking(
    max_num_batched_tokens: int, max_model_len: int, segmented_prefill: bool
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks (``NF.segmented_attention``). With it off, the prefill
    attention sees only the tokens of the current step, so a prompt must
    prefill in one step.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(8192, 8192, False)  # one-step prefill
        >>> check_prefill_chunking(2048, 8192, True)  # segmented prefill
    """
    if segmented_prefill:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or turn on "
            "segmented prefill (kv_segment_size_buckets in neuron_config)."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A config without a model or a
    scheduler config skips the prefill check.

    Raises:
        ValueError: The KV cache dtype is not BF16, or a prefill in more than
            one step would run without segmented prefill.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in SUPPORTED_KV_CACHE_DTYPES:
        raise ValueError(
            f"OLMo-3 on Neuron keeps the KV cache in bfloat16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    neuron_config_dict = (
        (getattr(vllm_config, "additional_config", None) or {}).get("neuron_config")
    ) or {}
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        segmented_prefill_enabled(
            neuron_config_dict,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            cache_dtype,
        ),
    )


class Olmo3ForCausalLM(nn.Module):
    """Factory that validates the config and selects the OLMo-3 implementation.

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

        from .model import Olmo3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        The model raises the TP divisibility errors when it builds the layers,
        because only the TP group gives the TP degree.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
            hf_config, "dtype", None
        )
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"OLMo-3 dtype {torch_dtype!r} is not supported. "
                f"Use a bfloat16 checkpoint."
            )

        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for OLMo-3. "
                "Use None or 'bf16'."
            )
        if getattr(hf_config, "quantization_config", None) is not None:
            raise ValueError(
                "The checkpoint has a quantization_config. This model loads BF16 "
                "checkpoints only."
            )

        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "OLMo-3 attention_bias=True is not supported. "
                "Use a checkpoint without attention bias."
            )

        hidden_act = getattr(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"OLMo-3 hidden_act={hidden_act!r} is not supported. "
                "Use a checkpoint with the SiLU MLP."
            )

        if getattr(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "OLMo-3 tie_word_embeddings=True is not supported. "
                "Use a checkpoint with a separate lm_head."
            )

        layer_types = getattr(hf_config, "layer_types", None)
        num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
        if layer_types is not None:
            if num_hidden_layers is not None and len(layer_types) != num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(layer_types)}) is not equal to "
                    f"num_hidden_layers ({num_hidden_layers}). "
                    f"Give one layer type for each decoder layer."
                )
            unknown = sorted(set(layer_types) - set(_SUPPORTED_LAYER_TYPES))
            if unknown:
                raise ValueError(
                    f"OLMo-3 layer types {unknown} are not supported. "
                    f"Use only {list(_SUPPORTED_LAYER_TYPES)}."
                )
