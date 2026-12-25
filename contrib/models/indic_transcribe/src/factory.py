# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry for ``IndicCanaryForConditionalGeneration``.

vLLM has no class for this architecture. vLLM inspects the registered class in
the API process (multimodal support, the processor, the generation interface),
so this factory declares those interfaces and registers the audio-prefix
processor of ``processor.py``. The Neuron runner does not make an instance of
this class: it calls ``from_configs``, which builds the BF16 model of
``model.py``.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .processor import (
    IndicCanaryDummyInputsBuilder,
    IndicCanaryMultiModalProcessor,
    IndicCanaryProcessingInfo,
)


@MULTIMODAL_REGISTRY.register_processor(
    IndicCanaryMultiModalProcessor,
    info=IndicCanaryProcessingInfo,
    dummy_inputs=IndicCanaryDummyInputsBuilder,
)
class IndicCanaryForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that validates the config and builds the IndicCanary model."""

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # The processor inserts the placeholders as token IDs.
        return None

    def __init__(self, *, vllm_config=None, prefix: str = "") -> None:
        raise RuntimeError(
            "vLLM Neuron builds IndicCanary with from_configs(). This class is "
            "only the registry entry."
        )

    # The vLLM model interface. The Neuron runner never calls these methods.
    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def embed_multimodal(self, **kwargs):
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor):
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Unknown quantization {quantization!r} for IndicCanary. "
                "Expected one of: None, 'bf16'."
            )
        if encoder_neuron_config is None:
            raise ValueError(
                "IndicCanary needs additional_config['encoder_neuron_config'] with "
                "encoder_graph_shapes, for example [[32, 4], [32, 8]]."
            )
        from .model import IndicCanaryForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
