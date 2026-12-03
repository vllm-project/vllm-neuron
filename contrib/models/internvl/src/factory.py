# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the InternVL3 text decoder.

The registered class for the checkpoint architecture
``InternVLForConditionalGeneration``. It validates the configuration and
builds the BF16 text decoder of ``model.py``. The model serves text
generation only: the vision tower and the multimodal projector are not
implemented, so vLLM serves the checkpoint as a text model.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import InternVLTextConfig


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
        >>> check_prefill_chunking(1024, 8192, [1024])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or set "
            "kv_segment_size_buckets in neuron_config."
        )


def check_max_model_len(text_config: InternVLTextConfig, max_model_len: int) -> None:
    """Reject a model length beyond the range of the unscaled RoPE.

    vLLM multiplies ``max_position_embeddings`` by the factor of a dynamic
    RoPE scaling, so it accepts a ``max_model_len`` of 65536 for InternVL3-1B
    without ``VLLM_ALLOW_LONG_MAX_MODEL_LEN``. This model computes unscaled
    RoPE, which matches the HF dynamic NTK scaling only up to the original
    maximum length (32768).

    Raises:
        ValueError: If ``max_model_len`` is longer than
            ``text_config.unscaled_rope_max_len``.

    Example:
        >>> check_max_model_len(InternVLTextConfig(), 2048)
    """
    limit = text_config.unscaled_rope_max_len
    if max_model_len > limit:
        raise ValueError(
            f"max_model_len ({max_model_len}) is longer than {limit}, the length "
            f"up to which the {text_config.rope_type!r} RoPE of this checkpoint "
            "has no scaling. This model implements unscaled RoPE only. Set "
            f"max_model_len to {limit} or less."
        )


def _check_vllm_config(text_config: InternVLTextConfig) -> None:
    """Run the vLLM config checks of this model in the current vLLM process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    ``get_current_vllm_config`` raises ``AssertionError`` in that case.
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
    neuron_config = text_config.neuron_config
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )
    check_max_model_len(text_config, model_config.max_model_len)


class InternVLForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not declare vLLM's multimodal interface, so vLLM creates no
    multimodal config for the model. The Neuron model runner builds the model
    through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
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
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder."""
        if encoder_neuron_config is not None:
            raise ValueError(
                "InternVL in this folder has no vision tower. Remove "
                "encoder_neuron_config from additional_config."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        text_config = InternVLTextConfig.from_configs(hf_config, neuron_config)
        _check_vllm_config(text_config)

        from .model import InternVLTextForCausalLM as Model

        return Model(text_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model and give a wrong baseline. The text config checks (model
        type, RoPE type, activation, dtype, sliding window) run in
        ``InternVLTextConfig``, and the TP checks in the model.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for InternVL. "
                "Use None or 'bf16'."
            )
