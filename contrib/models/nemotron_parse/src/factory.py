# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""vLLM ModelRegistry entry for ``NemotronParseForConditionalGeneration``.

vLLM inspects the registered class in the API process, before a Neuron worker
exists, and builds the multimodal processor of the class. The class subclasses
vLLM's own ``NemotronParseForConditionalGeneration``, so the frontend sees the
same model interface, and it registers the decoder-only processor of
``processor.py`` in place of the upstream encoder-decoder processor.

The Neuron runner does not make an instance of this class. It calls
``from_configs``, which builds the BF16 model of ``model.py``.

The model takes one image for each prompt. Each image gives a fixed number of
encoder rows (3201 for the 2048 x 1648 processor size), and one encoder cache
block holds all the rows of one image.
"""

import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.nemotron_parse import (
    NemotronParseDummyInputsBuilder,
    NemotronParseProcessingInfo,
)
from vllm.model_executor.models.nemotron_parse import (
    NemotronParseForConditionalGeneration as _VllmNemotronParse,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .processor import NemotronParseNeuronProcessor


@MULTIMODAL_REGISTRY.register_processor(
    NemotronParseNeuronProcessor,
    info=NemotronParseProcessingInfo,
    dummy_inputs=NemotronParseDummyInputsBuilder,
)
class NemotronParseForConditionalGeneration(_VllmNemotronParse):
    """Factory that validates the config and builds the Nemotron-Parse model."""

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Build the BF16 model from the HF config and the NeuronConfigs.

        Args:
            hf_config: The checkpoint config.
            text_neuron_config: The NeuronConfig of the decoder.
            encoder_neuron_config: The EncoderNeuronConfig of the RADIO encoder.

        Returns:
            The ``model.NemotronParseForConditionalGeneration`` module.

        Raises:
            ValueError: If the config asks for a quantization other than BF16.
        """
        cls._validate_config(text_neuron_config)

        from .model import NemotronParseForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(cls, text_neuron_config: NeuronConfig | None) -> None:
        # Reject an unknown quantization string at config-load time. None and
        # "bf16" both select the BF16 path.
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Unknown quantization {quantization!r} for Nemotron-Parse. "
                "Expected one of: None, 'bf16'."
            )
