# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the GLM-4.6V text decoder.

The registered class for the checkpoint architecture
``Glm4vForConditionalGeneration``. It validates the configuration and builds
the BF16 text decoder of ``model.py``. The model serves text generation only:
the vision tower is not implemented, so vLLM serves the checkpoint as a text
model.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import Glm4vTextConfig, split_hf_config


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    kv_segment_size_buckets: list[int] | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on (``kv_segment_size_buckets`` set), a prefill
    chunk attends to the KV cache of the earlier chunks. With it off, the
    prefill attention sees only the tokens of the current step. A prompt must
    then prefill in one step, so the token budget of a step must hold
    ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(512, 2048, [512])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set kv_segment_size_buckets in neuron_config to turn segmented "
            "prefill on, or set max_num_batched_tokens to max_model_len or larger."
        )


def _check_vllm_prefill_config(neuron_config: NeuronConfig | None) -> None:
    """Run ``check_prefill_chunking`` on the vLLM config of this process.

    The model runner resolves ``kv_segment_size_buckets`` in ``neuron_config``
    before it builds the model. Outside of a vLLM engine (for example in a
    unit test that builds the model directly) no vLLM config is set, and the
    check does not apply. ``get_current_vllm_config`` raises
    ``AssertionError`` in that case.
    """
    from vllm.config import get_current_vllm_config

    try:
        vllm_config = get_current_vllm_config()
    except AssertionError:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )


def validate_config(hf_config: Any, neuron_config: NeuronConfig | None) -> None:
    """Make sure that this implementation supports the configuration.

    Stop at construction with a clear error. Without this check, a bad
    configuration shows as a shape mismatch in the kernels or as a wrong
    result.

    Example::

        validate_config(hf_config, neuron_config)  # raises ValueError
    """
    top_level, _ = split_hf_config(hf_config)
    if top_level.get("quantization_config") is not None:
        raise ValueError(
            "GLM-4.6V on Neuron does not support quantized checkpoints "
            "(quantization_config is set). Use the bfloat16 checkpoint."
        )
    quantization = getattr(neuron_config, "quantization", None)
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"GLM-4.6V on Neuron supports only bf16 weights, got neuron_config "
            f"quantization {quantization!r}."
        )

    config = Glm4vTextConfig.from_configs(hf_config)
    if config.torch_dtype != torch.bfloat16:
        raise ValueError(
            f"GLM-4.6V on Neuron supports only bfloat16, got {config.torch_dtype}. "
            "Use a bfloat16 checkpoint."
        )
    if config.hidden_act != "silu":
        raise ValueError(
            f"GLM-4.6V on Neuron supports only the silu activation, got "
            f"{config.hidden_act!r}."
        )
    if config.rope_type != "default":
        raise ValueError(
            f"GLM-4.6V on Neuron supports only the default RoPE, got rope_type "
            f"{config.rope_type!r}. Use a checkpoint without RoPE scaling."
        )
    rotary_dim = config.rotary_dim
    if rotary_dim % 2 != 0 or rotary_dim <= 0 or rotary_dim > config.head_dim:
        raise ValueError(
            f"Rotary dimension {rotary_dim} is not valid for head_dim "
            f"{config.head_dim}. It must be even, positive and not larger than "
            "head_dim."
        )
    if sum(config.mrope_section) != rotary_dim // 2:
        raise ValueError(
            f"mrope_section {config.mrope_section} covers "
            f"{sum(config.mrope_section)} frequencies, but the rotary dimension "
            f"{rotary_dim} has {rotary_dim // 2}."
        )


class Glm4vForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the GLM-4.6V text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not implement vLLM's multimodal interface, so vLLM creates no
    multimodal processor for it. The Neuron model runner builds the model
    through ``from_configs``.

    Example::

        model = Glm4vForConditionalGeneration.from_configs(hf_config, neuron_config)
    """

    def __init__(
        self,
        hf_config: Any,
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
        """Send the forward pass to the built implementation."""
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
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder.

        ``encoder_neuron_config`` is not used. The plugin fills one in for a
        checkpoint config that has a ``vision_config``, and the model runner
        then passes it with ``text_neuron_config``, but this model has no
        vision tower to build.
        """
        del encoder_neuron_config
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        validate_config(hf_config, neuron_config)
        _check_vllm_prefill_config(neuron_config)

        from .model import Glm4vTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)
