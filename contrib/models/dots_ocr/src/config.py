# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""dots.ocr config dataclasses.

The dots.ocr text stack is a Qwen2 decoder: GQA, SiLU, RMSNorm, a bias on
Q, K and V, and an untied LM head. The vision tower is a ViT with RMSNorm,
2D RoPE, a SwiGLU MLP and a LayerNorm + GELU patch merger.

``DotsOCRConfig.from_configs`` reads the HF config that vLLM parses (the
checkpoint's ``configuration_dots.DotsOCRConfig`` with
``--trust-remote-code``), a ``dict``, or a path to ``config.json``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


def _to_dict(config) -> dict:
    if config is None:
        return {}
    if isinstance(config, (str, bytes)):
        with open(config) as f:
            return json.load(f)
    if isinstance(config, PretrainedConfig):
        return config.to_dict()
    return dict(config)


@dataclass
class DotsVisionConfig:
    """Vision tower parameters (dots.ocr defaults)."""

    embed_dim: int = 1536
    hidden_size: int = 1536
    intermediate_size: int = 4224
    num_hidden_layers: int = 42
    num_attention_heads: int = 12
    num_channels: int = 3
    patch_size: int = 14
    temporal_patch_size: int = 1
    spatial_merge_size: int = 2
    rms_norm_eps: float = 1e-5
    post_norm: bool = True
    use_bias: bool = False
    is_causal: bool = False

    # Framework config
    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        return (
            self.num_channels
            * self.temporal_patch_size
            * self.patch_size
            * self.patch_size
        )

    @classmethod
    def from_configs(
        cls, vision_config, neuron_config: EncoderNeuronConfig | None = None
    ) -> "DotsVisionConfig":
        config_dict = _to_dict(vision_config)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        filtered["neuron_config"] = neuron_config
        return cls(**filtered)


@dataclass
class DotsOCRConfig:
    """Text stack parameters (dots.ocr defaults) and the optional vision config."""

    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    attention_bias: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    image_token_id: int = 151665

    # Framework config
    neuron_config: NeuronConfig | None = None
    # The vision tower config. None gives the text stack only.
    vision_config: DotsVisionConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "DotsOCRConfig":
        """Build the config from the HF config and the Neuron configs.

        ``neuron_config`` and ``text_neuron_config`` are the same config. A
        vision config is built only when ``encoder_neuron_config`` is given.
        """
        if isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
            raw_vision = getattr(hf_config, "vision_config", None)
        else:
            config_dict = _to_dict(hf_config)
            raw_vision = config_dict.get("vision_config")

        config_dict = hoist_rope_parameters(config_dict)
        if "torch_dtype" not in config_dict and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]
        # Qwen2 configs have no head_dim field. A None value gives
        # hidden_size // num_attention_heads in __post_init__.
        if config_dict.get("head_dim") is None:
            config_dict.pop("head_dim", None)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        field_names -= {"neuron_config", "vision_config"}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

        text_nc = (
            text_neuron_config if text_neuron_config is not None else neuron_config
        )
        if text_nc is not None:
            filtered["neuron_config"] = text_nc

        if encoder_neuron_config is not None and raw_vision is not None:
            filtered["vision_config"] = DotsVisionConfig.from_configs(
                raw_vision, encoder_neuron_config
            )

        return cls(**filtered)
