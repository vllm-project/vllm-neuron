# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Ultravox text decoder.

An Ultravox checkpoint (``model_type`` ``ultravox``, architecture
``UltravoxModel``) holds a Whisper audio encoder, a projector and a text
decoder. This folder implements the text decoder and its ``lm_head``, for a
Llama text decoder.

The text decoder weights are in one of two places:

- In the Ultravox checkpoint itself, under ``language_model.*``, when the
  config has no ``text_model_id`` (for example ``fixie-ai/ultravox-v0_4``).
- In the checkpoint that ``text_model_id`` names, under ``model.*`` and
  ``lm_head.weight``, when the config sets it (for example
  ``fixie-ai/ultravox-v0_5-llama-3_2-1b``, whose text decoder is
  ``meta-llama/Llama-3.2-1B-Instruct``).

vLLM parses the checkpoint config with its own ``UltravoxConfig``
(``vllm.transformers_utils.configs.ultravox``), which builds ``text_config``
from the inline ``text_config`` or from the config of ``text_model_id``.
``ultravox_hf_config`` uses the same class, so the engine and the tests read
the same text config.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .llama_text import LlamaTextConfig

#: The dtype of the computation and of the KV cache.
ULTRAVOX_COMPUTE_DTYPE = torch.bfloat16

#: The checkpoint prefix of the text decoder when the Ultravox checkpoint
#: holds it (no ``text_model_id``).
BUNDLED_TEXT_PREFIX = "language_model."

#: The text model types that the decoder implements.
SUPPORTED_TEXT_MODEL_TYPES = ("llama",)


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def ultravox_hf_config(source: PretrainedConfig | dict | str) -> PretrainedConfig:
    """Return the top-level Ultravox config as vLLM parses it.

    Args:
        source: vLLM's ``UltravoxConfig`` (returned unchanged), the
            ``config.json`` dict, a checkpoint directory or a path to a
            ``config.json`` file.

    Example:
        >>> cfg = ultravox_hf_config("/path/to/ultravox-v0_4")  # doctest: +SKIP
        >>> cfg.text_config.num_hidden_layers  # doctest: +SKIP
        32
    """
    if isinstance(source, PretrainedConfig):
        return source
    if isinstance(source, (str, bytes, os.PathLike)):
        path = os.fspath(source)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as f:
            source = json.load(f)
    from vllm.transformers_utils.configs.ultravox import (
        UltravoxConfig as VllmUltravoxConfig,
    )

    return VllmUltravoxConfig(**dict(source))


@dataclass
class UltravoxConfig:
    """The text decoder config and the location of its weights.

    Attributes:
        text_config: The Llama text decoder config, in BF16.
        text_model_id: The checkpoint that holds the text decoder weights, or
            None when the Ultravox checkpoint holds them.
    """

    text_config: LlamaTextConfig
    text_model_id: str | None = None

    @property
    def text_weight_prefix(self) -> str:
        """The prefix of the text decoder keys in the checkpoint that holds them."""
        return "" if self.text_model_id else BUNDLED_TEXT_PREFIX

    @property
    def tie_word_embeddings(self) -> bool:
        return self.text_config.tie_word_embeddings

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "UltravoxConfig":
        """Build the config from the top-level Ultravox config.

        Raises:
            ValueError: For a text model type other than ``llama``, LoRA
                weights on the text decoder, a quantized text decoder, or a
                text feature that ``LlamaTextConfig`` rejects.

        Example:
            >>> cfg = UltravoxConfig.from_configs(vllm_hf_config)  # doctest: +SKIP
            >>> cfg.text_weight_prefix  # doctest: +SKIP
            'language_model.'
        """
        hf = ultravox_hf_config(hf_config)
        text = hf.text_config
        model_type = _get(text, "model_type")
        if model_type not in SUPPORTED_TEXT_MODEL_TYPES:
            raise ValueError(
                f"The Ultravox text model type is {model_type!r}. This model "
                f"implements {SUPPORTED_TEXT_MODEL_TYPES} text decoders only."
            )
        lora = _get(hf, "text_model_lora_config") or {}
        if _get(lora, "r", 0):
            raise ValueError(
                f"The Ultravox config has a text LoRA of rank {_get(lora, 'r')}. "
                "LoRA weights on the text decoder are not supported. Use a "
                "checkpoint whose text_model_lora_config has r=0 or is absent."
            )
        if _get(text, "quantization_config"):
            raise ValueError(
                "A quantized text decoder is not supported for Ultravox. Use a "
                "BF16 text checkpoint."
            )
        if _get(text, "pretraining_tp", 1) not in (None, 1):
            raise ValueError(
                "pretraining_tp other than 1 is not supported for the Ultravox "
                "text decoder."
            )
        text_config = LlamaTextConfig.from_configs(text, neuron_config)
        # The decoder computes in BF16 whatever dtype the checkpoint stores.
        text_config.torch_dtype = ULTRAVOX_COMPUTE_DTYPE
        return cls(text_config=text_config, text_model_id=_get(hf, "text_model_id"))
