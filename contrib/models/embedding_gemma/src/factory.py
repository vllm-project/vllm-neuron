# SPDX-License-Identifier: Apache-2.0
"""Factory registered with vLLM for the ``Gemma3TextModel`` architecture."""

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class Gemma3TextModel(nn.Module):
    """Validate the config and build the EmbeddingGemma implementation."""

    # vLLM reads these class attributes from the registered class.
    is_pooling_model = True
    default_seq_pooling_type = "MEAN"
    attn_type = "encoder_only"

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self.from_configs(hf_config, neuron_config)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        return self._model(input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        if getattr(hf_config, "quantization_config", None):
            raise ValueError("Quantized EmbeddingGemma checkpoints are not supported.")

        from .model import EmbeddingGemmaForEmbedding

        return EmbeddingGemmaForEmbedding.from_configs(hf_config, neuron_config)
