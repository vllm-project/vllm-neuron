# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Mistral-Small-3.1 text model (``Mistral3ForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships
its own class for ``Mistral3ForConditionalGeneration``, which also takes
images. Registering this factory replaces it in every process that loads the
plugin. This class does not implement vLLM's multimodal interface, so vLLM
serves the checkpoint as a text model: the Pixtral vision tower and the
projector are not built, and a request with an image is rejected by vLLM's
input processing.

This class has two roles:

* In vLLM's front end and engine core, vLLM inspects the registered class to
  decide that it is a text generation model. It has the methods that vLLM's
  model registry checks.
* In the Neuron worker, the model runner calls ``from_configs``, which checks
  the configuration and builds the model of ``model.py``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

#: The Neuron component data-parallel fields that this model does not implement.
_COMPONENT_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)
#: The Neuron options that need code paths that this model does not implement.
_UNSUPPORTED_FLAGS = ("fp8_packed_kv", "gk_decode", "enable_decode_sequence_parallel")


def check_prefill_in_one_step(
    max_num_batched_tokens: int,
    max_model_len: int,
    kv_segment_size_buckets: list[int] | None,
    enable_prefix_caching: bool,
) -> None:
    """Reject the settings under which a prefill would miss cached context.

    The prefill attention of this model sees only the tokens of the current
    step. A prompt must then prefill in one step: no segmented prefill, a step
    budget that holds ``max_model_len`` tokens, and no prefix-cache hit that
    skips the cached prefix.

    Raises:
        ValueError: If one of the three conditions does not hold.

    Example:
        >>> check_prefill_in_one_step(2048, 2048, None, False)
    """
    if kv_segment_size_buckets:
        raise ValueError(
            "Segmented prefill is not supported. Remove kv_segment_size_buckets "
            "from neuron_config, and set --max-num-batched-tokens to "
            "--max-model-len."
        )
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}). A prefill chunk would not attend "
            "to the earlier chunks of its prompt. Set --max-num-batched-tokens "
            "to --max-model-len or larger."
        )
    if enable_prefix_caching:
        raise ValueError(
            "Prefix caching is not supported: a prefill after a prefix-cache hit "
            "would not attend to the cached prefix. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )


def check_kv_cache_dtype(cache_dtype: str | None) -> None:
    """Reject a KV cache dtype other than BF16.

    The checkpoint ships no K/V scales, and this model implements the BF16 KV
    cache only.

    Raises:
        ValueError: If ``cache_dtype`` is set to a dtype other than BF16.

    Example:
        >>> check_kv_cache_dtype("auto")
    """
    if (cache_dtype or "auto") not in ("auto", "bfloat16"):
        raise ValueError(
            f"kv_cache_dtype {cache_dtype!r} is not supported. This model keeps "
            "the KV cache in bfloat16. Leave --kv-cache-dtype unset."
        )


def check_neuron_config(neuron_config: NeuronConfig | None) -> None:
    """Reject the Neuron options that this model does not implement.

    Raises:
        ValueError: For a quantization other than BF16, a component DP degree
            above 1, or an option of ``_UNSUPPORTED_FLAGS``.

    Example:
        >>> check_neuron_config(NeuronConfig())
    """
    if neuron_config is None:
        return
    quantization = neuron_config.quantization
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported. Use None or 'bf16'; "
            "the checkpoint is BF16."
        )
    for name in _COMPONENT_DP_FIELDS:
        value = getattr(neuron_config, name, 1) or 1
        if value != 1:
            raise ValueError(
                f"{name}={value} is not supported. Set it to 1 in neuron_config."
            )
    for name in _UNSUPPORTED_FLAGS:
        if getattr(neuron_config, name, False):
            raise ValueError(f"{name} is not supported. Remove it from neuron_config.")


def check_engine_config(vllm_config: Any, neuron_config: NeuronConfig | None) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly), where no check applies. The model
    runner resolves ``kv_segment_size_buckets`` on the NeuronConfig before it
    builds the model.

    Raises:
        ValueError: For a KV cache dtype other than BF16, speculative decoding,
            LoRA, decode context parallelism, or a prompt that would not
            prefill in one step.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    check_kv_cache_dtype(getattr(cache_config, "cache_dtype", None))
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("Speculative decoding is not supported.")
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError("LoRA is not supported. Remove --enable-lora.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    if dcp != 1:
        raise ValueError(
            f"Decode context parallelism is not supported "
            f"(decode_context_parallel_size={dcp})."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_prefill_in_one_step(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
        bool(getattr(cache_config, "enable_prefix_caching", False)),
    )


def _current_vllm_config() -> Any:
    """Return the vLLM config of this process, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


class Mistral3ForConditionalGeneration(nn.Module):
    """Factory that checks the configs and builds the Mistral-Small-3.1 text model.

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
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward pass to the built model."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Check the configs and return the text model.

        The Neuron platform adds an ``encoder_neuron_config`` for every
        checkpoint config that has a ``vision_config``, and the model runner
        then passes it with ``text_neuron_config``. This model builds no
        vision tower, so it does not use ``encoder_neuron_config``.

        Example:
            >>> model = Mistral3ForConditionalGeneration.from_configs(  # doctest: +SKIP
            ...     hf_config, neuron_config
            ... )
        """
        del encoder_neuron_config  # No vision tower.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        check_neuron_config(neuron_config)
        check_engine_config(_current_vllm_config(), neuron_config)

        from .model import Mistral3ForConditionalGeneration as Model

        return Model.from_configs(hf_config, neuron_config)
