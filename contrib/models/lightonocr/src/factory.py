# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for LightOnOCR (``LightOnOCRForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it in
every process that loads the plugin. This class keeps the vLLM multimodal
processor of that upstream class (the image placeholder expansion and the
Mistral3 dummy inputs), and it declares the vLLM multimodal interface, so that
the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Qwen3 text decoder and ``encoder_neuron_config``
for the Pixtral vision encoder.
"""

from typing import ClassVar

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.lightonocr import (
    LightOnOCRMultiModalProcessor,
    LightOnOCRProcessingInfo,
)
from vllm.model_executor.models.mistral3 import Mistral3DummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [12288], '
    '"encoder_attention_block_size": 12288, "tp_size": 8}'
)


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
        >>> check_prefill_chunking(8192, 8192, None)  # one-step prefill
        >>> check_prefill_chunking(1024, 8192, [1024])  # segmented prefill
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


def _check_vllm_prefill_config(neuron_config: NeuronConfig | None) -> None:
    """Run ``check_prefill_chunking`` on the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the check does not apply.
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
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )


@MULTIMODAL_REGISTRY.register_processor(
    LightOnOCRMultiModalProcessor,
    info=LightOnOCRProcessingInfo,
    dummy_inputs=Mistral3DummyInputsBuilder,
)
class LightOnOCRForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that validates the configs and builds the LightOnOCR model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
    """

    # The same value as vLLM's own class for this architecture: the image
    # processor normalizes on the host.
    supports_mm_device_do_normalize: ClassVar[bool] = False

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return no placeholder: the chat template inserts ``<|image_pad|>``.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return None
        raise ValueError("Only image modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Validate the configs and return the LightOnOCR model."""
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(text_neuron_config, encoder_neuron_config)
        _check_vllm_prefill_config(text_neuron_config)

        from .model import LightOnOCRForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(
        cls,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        """Reject the settings that this model does not implement.

        Without the quantization check, a typo in the quantization string
        would build the BF16 model and give a wrong baseline. The model needs
        an encoder config, because the runner sizes the encoder cache and
        compiles the vision encoder from it. The text and vision config checks
        (activation, bias, RoPE type, vision block size) run in ``config.py``.
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for LightOnOCR. "
                "Use None or 'bf16'."
            )
        if encoder_neuron_config is None:
            raise ValueError(
                "LightOnOCR needs encoder_neuron_config in additional_config, for "
                f"example {EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.mm_encoder_only or (
            encoder_neuron_config.mm_language_model_only
        ):
            raise ValueError(
                "LightOnOCR runs the vision encoder and the text decoder in one "
                "engine. Remove mm_encoder_only and mm_language_model_only from "
                "encoder_neuron_config."
            )
