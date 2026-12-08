# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Aion Instruct decoder.

The registered class for the checkpoint architecture
``AionInstructForCausalLM``. It validates the configuration and the engine
settings, then builds the BF16 model of ``model.py``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

#: The KV cache dtypes that the attention code accepts.
SUPPORTED_KV_CACHE_DTYPES = ("auto", "bfloat16")


def _get(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an HF config object or a dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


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
        >>> check_prefill_chunking(4096, 4096, False)  # one-step prefill
        >>> check_prefill_chunking(1024, 4096, True)  # segmented prefill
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
            f"Aion Instruct on Neuron keeps the KV cache in bfloat16. The engine "
            f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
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


def validate_config(hf_config: Any, neuron_config: NeuronConfig | None) -> None:
    """Reject a quantization that this model does not implement.

    Without this check, a quantized checkpoint or a typo in the quantization
    string would build the BF16 model. The model config checks (layer types,
    activation, RoPE types, dtype) run in ``AionInstructConfig``, and the TP
    checks run when the model is built.

    Raises:
        ValueError: For a quantization other than BF16, or for a checkpoint
            with a ``quantization_config``.
    """
    quantization = neuron_config.quantization if neuron_config else None
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported for Aion Instruct. "
            "Use None or 'bf16'."
        )
    if _get(hf_config, "quantization_config") is not None:
        raise ValueError(
            "The checkpoint has a quantization_config. This model loads BF16 "
            "checkpoints only."
        )


class AionInstructForCausalLM(nn.Module):
    """Factory that validates the config and builds the Aion Instruct model.

    The class extends ``nn.Module`` and has the methods that vLLM's model
    registry checks, so vLLM treats the architecture as a text generation
    model. The Neuron model runner builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: NeuronConfig | None = None,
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
        """Send the forward pass to the built model."""
        return self._model(input_ids, positions, *args, **kwargs)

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
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
    ) -> nn.Module:
        """Validate the configs and return the model."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config_or_none

        validate_config(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        check_engine_config(get_current_vllm_config_or_none())

        from .model import AionInstructForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)
