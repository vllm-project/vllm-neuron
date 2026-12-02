# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BLIP-2 config.

Nested multimodal config. The top-level ``Blip2Config`` holds 3 sub-configs:

- ``Blip2TextConfig``: the OPT text decoder. It has its own ``NeuronConfig``.
- ``Blip2VisionConfig``: the ViT-g vision tower. It has the
  ``EncoderNeuronConfig``.
- ``Blip2QFormerConfig``: the Q-Former. It runs inside the encoder graph.

The checkpoint ``config.json`` leaves most sub-config fields empty. The
dataclass defaults below are the transformers defaults, which are the values of
``Salesforce/blip2-opt-2.7b``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The served dtype. The checkpoint stores FP32 weights (its text config says
# fp16), and the weight loaders cast each tensor to this dtype. The Q-Former and
# the query tokens are the exception: the transformers model keeps them in FP32
# in every dtype (``_keep_in_fp32_modules``), and so does this implementation.
COMPUTE_DTYPE = torch.bfloat16


def cfg_get(obj, key, default=None):
    """Read a field from an HF config that can be a dict or a ``PretrainedConfig``.

    Example:
        >>> cfg_get({"num_query_tokens": 32}, "num_query_tokens")
        32
    """
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config dataclass from an HF sub-config.

    Keep only the fields of the dataclass, always set the BF16 compute dtype,
    and attach the neuron config.
    """
    if hf_sub_config is None:
        config_dict = {}
    elif isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    field_names = {f.name for f in fields(cls)}
    filtered = {
        k: v
        for k, v in config_dict.items()
        if k in field_names and k not in ("torch_dtype", "neuron_config")
    }
    filtered["torch_dtype"] = COMPUTE_DTYPE
    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class Blip2TextConfig:
    """OPT text decoder config (``text_config``).

    OPT uses pre-LayerNorm, learned absolute positions with an offset of 2,
    biases on each projection, and a ReLU MLP. The LM head shares the weight of
    ``embed_tokens``.
    """

    vocab_size: int = 50272
    hidden_size: int = 768
    num_hidden_layers: int = 12
    ffn_dim: int = 3072
    num_attention_heads: int = 12
    max_position_embeddings: int = 2048
    # None means hidden_size, as in the HF OPT config.
    word_embed_proj_dim: int | None = None
    activation_function: str = "relu"
    do_layer_norm_before: bool = True
    enable_bias: bool = True
    layer_norm_elementwise_affine: bool = True
    tie_word_embeddings: bool = True
    bos_token_id: int = 2
    eos_token_id: int = 2
    pad_token_id: int = 1
    torch_dtype: torch.dtype = COMPUTE_DTYPE

    neuron_config: NeuronConfig | None = None

    # The LayerNorm epsilon of OPT. It is not a field of the HF OPT config, and
    # every OPT LayerNorm uses the torch default.
    layer_norm_eps: float = 1e-5
    # OPTLearnedPositionalEmbedding adds this offset to each position id.
    position_offset: int = 2

    def __post_init__(self):
        if self.word_embed_proj_dim is None:
            self.word_embed_proj_dim = self.hidden_size
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) is not divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.word_embed_proj_dim != self.hidden_size:
            raise ValueError(
                f"word_embed_proj_dim ({self.word_embed_proj_dim}) is not equal "
                f"to hidden_size ({self.hidden_size}). This implementation has no "
                "project_in or project_out layer. Use an OPT text decoder without "
                "them."
            )
        if not self.do_layer_norm_before:
            raise ValueError(
                "do_layer_norm_before is False. This implementation supports "
                "pre-LayerNorm OPT only."
            )
        if self.activation_function != "relu":
            raise ValueError(
                f"activation_function {self.activation_function!r} is not "
                "supported. This implementation supports 'relu' only."
            )
        if not self.enable_bias or not self.layer_norm_elementwise_affine:
            raise ValueError(
                "enable_bias and layer_norm_elementwise_affine must be True. This "
                "implementation loads the projection biases and the LayerNorm "
                "weights and biases of OPT."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    # The decoder has no GQA. Give the attention code the usual field name.
    @property
    def num_key_value_heads(self) -> int:
        return self.num_attention_heads

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF ``text_config``."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class Blip2VisionConfig:
    """ViT-g vision tower config (``vision_config``)."""

    hidden_size: int = 1408
    intermediate_size: int = 6144
    num_hidden_layers: int = 39
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 14
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-6
    qkv_bias: bool = True
    torch_dtype: torch.dtype = COMPUTE_DTYPE

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) is not divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) is not divisible by "
                f"patch_size ({self.patch_size})."
            )
        if not self.qkv_bias:
            raise ValueError(
                "qkv_bias is False. This implementation loads the fused qkv.bias "
                "key. Use a checkpoint with qkv_bias=True."
            )
        if self.hidden_act != "gelu":
            raise ValueError(
                f"Vision hidden_act {self.hidden_act!r} is not supported. This "
                "implementation supports the exact 'gelu' only."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def num_positions(self) -> int:
        # One CLS token and one token for each patch.
        return self.num_patches + 1

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None
    ):
        """Build the vision config from the HF ``vision_config``."""
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class Blip2QFormerConfig:
    """Q-Former config (``qformer_config``)."""

    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-12
    cross_attention_frequency: int = 2
    encoder_hidden_size: int = 1408
    use_qformer_text_input: bool = False
    torch_dtype: torch.dtype = COMPUTE_DTYPE

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) is not divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.use_qformer_text_input:
            raise ValueError(
                "use_qformer_text_input is True. This implementation supports the "
                "query tokens only (BLIP-2, not InstructBLIP)."
            )
        if self.hidden_act != "gelu":
            raise ValueError(
                f"Q-Former hidden_act {self.hidden_act!r} is not supported. This "
                "implementation supports the exact 'gelu' only."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def has_cross_attention(self, layer_idx: int) -> bool:
        """Return True if the layer has cross-attention to the image embeds."""
        return layer_idx % self.cross_attention_frequency == 0

    @classmethod
    def from_hf_config(cls, hf_qformer_config):
        """Build the Q-Former config from the HF ``qformer_config``."""
        return _from_hf_sub_config(cls, hf_qformer_config)


@dataclass
class Blip2Config:
    """Top-level BLIP-2 config.

    The text decoder and the encoder use different neuron config objects,
    because they can use different parallelism and compilation settings.
    """

    text_config: Blip2TextConfig | None = None
    vision_config: Blip2VisionConfig | None = None
    qformer_config: Blip2QFormerConfig | None = None

    num_query_tokens: int = 32
    image_token_index: int = 50265

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ) -> "Blip2Config":
        """Build the nested config from the HF config.

        Args:
            hf_config: HuggingFace ``Blip2Config``, a config dict, a
                ``config.json`` path, or a checkpoint directory.
            text_neuron_config: ``NeuronConfig`` for the OPT text decoder.
            encoder_neuron_config: ``EncoderNeuronConfig`` for the vision tower
                and the Q-Former.

        Example:
            >>> cfg = Blip2Config.from_configs({"num_query_tokens": 32})
            >>> cfg.vision_config.hidden_size
            1408
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        text_config = Blip2TextConfig.from_hf_config(
            cfg_get(hf_config, "text_config"), text_neuron_config
        )
        vision_config = Blip2VisionConfig.from_hf_config(
            cfg_get(hf_config, "vision_config"), encoder_neuron_config
        )
        qformer_config = Blip2QFormerConfig.from_hf_config(
            cfg_get(hf_config, "qformer_config")
        )
        # The HF Blip2Config sets this field from the vision hidden size.
        qformer_config.encoder_hidden_size = vision_config.hidden_size

        image_token_index = cfg_get(hf_config, "image_token_index")
        if image_token_index is None:
            image_token_index = cfg_get(hf_config, "image_token_id", 50265)

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            qformer_config=qformer_config,
            num_query_tokens=cfg_get(hf_config, "num_query_tokens", 32),
            image_token_index=image_token_index,
        )
