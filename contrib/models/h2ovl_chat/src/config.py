# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
H2OVL-Mississippi Config
========================

Nested multimodal config. The top-level H2OVLChatConfig holds a text
sub-config (Mistral-style decoder) and a vision sub-config (InternViT
encoder). Each sub-config holds its own NeuronConfig.

The HuggingFace config.json keeps the text fields in ``llm_config``. vLLM
also exposes them as ``text_config``. This module accepts both names.
"""

import json
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The checkpoint head_dim (80) does not satisfy the fused QKV kernel gate
# (512 % d_head == 0). The model pads each head to this size. See model.py.
PADDED_HEAD_DIM = 128


def _to_dict(sub_config) -> dict:
    """Return a plain dict for a PretrainedConfig or a dict."""
    if isinstance(sub_config, PretrainedConfig):
        config_dict = sub_config.to_dict()
        torch_dtype = getattr(sub_config, "torch_dtype", None)
        if torch_dtype is not None:
            config_dict["torch_dtype"] = torch_dtype
        return config_dict
    if isinstance(sub_config, dict):
        return sub_config
    raise TypeError(
        f"Config type {type(sub_config)} is not supported. "
        "Use a PretrainedConfig or a dict."
    )


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config from an HF config sub-object.

    Keep only the fields of the target dataclass. Convert a torch_dtype
    string to a torch.dtype. Attach the neuron_config.
    """
    config_dict = _to_dict(hf_sub_config)
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}

    if (
        "torch_dtype" in field_names
        and filtered.get("torch_dtype") is None
        and config_dict.get("dtype") is not None
    ):
        filtered["torch_dtype"] = config_dict["dtype"]
    if filtered.get("torch_dtype") is None:
        filtered.pop("torch_dtype", None)
    if "torch_dtype" in filtered and isinstance(filtered["torch_dtype"], str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class H2OVLTextConfig:
    """Text decoder config from ``llm_config`` (Mistral architecture).

    Defaults are from the h2ovl-mississippi-2b checkpoint.
    """

    hidden_size: int = 2560
    intermediate_size: int = 6912
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    vocab_size: int = 32010
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int | None = 0
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"Text hidden_act {self.hidden_act!r} is not supported. "
                "The H2OVL text decoder supports 'silu' only."
            )
        if self.head_dim > PADDED_HEAD_DIM or self.head_dim % 2 != 0:
            raise ValueError(
                f"Text head_dim {self.head_dim} is not supported. Use an even "
                f"head_dim that is not larger than {PADDED_HEAD_DIM}."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from ``llm_config`` or ``text_config``.

        Example:
            >>> cfg = H2OVLTextConfig.from_hf_config({"hidden_size": 2560})
            >>> cfg.head_dim
            80
        """
        config_dict = dict(_to_dict(hf_text_config))
        rope_parameters = config_dict.get("rope_parameters") or {}
        if config_dict.get("rope_theta") is None and "rope_theta" in rope_parameters:
            config_dict["rope_theta"] = rope_parameters["rope_theta"]
        # transformers 5 keeps the RoPE type in rope_parameters, earlier
        # releases in rope_scaling.
        rope = config_dict.get("rope_scaling") or rope_parameters
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE {rope} is not supported. "
                "The H2OVL text decoder supports the default RoPE only."
            )
        if config_dict.get("sliding_window") is not None:
            raise ValueError(
                f"sliding_window {config_dict['sliding_window']} is not supported. "
                "Use a checkpoint with full attention."
            )
        return _from_hf_sub_config(cls, config_dict, neuron_config)


@dataclass
class H2OVLVisionConfig:
    """Vision encoder config from ``vision_config`` (InternViT).

    Defaults are from the h2ovl-mississippi-2b checkpoint.
    """

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    image_size: int = 448
    patch_size: int = 14
    num_channels: int = 3
    hidden_act: str = "gelu"
    norm_type: str = "layer_norm"
    layer_norm_eps: float = 1e-6
    qkv_bias: bool = True
    qk_normalization: bool = False

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.norm_type != "layer_norm":
            raise ValueError(
                f"Vision norm_type {self.norm_type!r} is not supported. "
                "The H2OVL vision encoder supports 'layer_norm' only."
            )
        if self.qk_normalization:
            raise ValueError(
                "Vision qk_normalization=True is not supported. "
                "Use a checkpoint with qk_normalization=False."
            )
        if not self.qkv_bias:
            raise ValueError(
                "Vision qkv_bias=False is not supported. "
                "Use a checkpoint with qkv_bias=True."
            )
        if self.hidden_act != "gelu":
            raise ValueError(
                f"Vision hidden_act {self.hidden_act!r} is not supported. "
                "The H2OVL vision encoder supports 'gelu' only."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.num_patches_per_side**2

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None
    ):
        """Build the vision config from ``vision_config``.

        Example:
            >>> cfg = H2OVLVisionConfig.from_hf_config({"hidden_size": 1024})
            >>> cfg.num_patches
            1024
        """
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class H2OVLChatConfig:
    """Top-level multimodal config with the text and vision sub-configs."""

    text_config: H2OVLTextConfig | None = None
    vision_config: H2OVLVisionConfig | None = None

    downsample_ratio: float = 0.5
    ps_version: str = "v2"
    select_layer: int = -1
    force_image_size: int = 448
    template: str = "h2ogpt2"
    use_msac: bool = True
    image_token_id: int = 32002
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if self.ps_version != "v2":
            raise ValueError(
                f"ps_version {self.ps_version!r} is not supported. "
                "The H2OVL vision path supports 'v2' only."
            )
        if self.select_layer != -1:
            raise ValueError(
                f"select_layer {self.select_layer} is not supported. "
                "The H2OVL vision path supports select_layer=-1 only."
            )
        if self.merge_size * self.downsample_ratio != 1.0:
            raise ValueError(
                f"downsample_ratio {self.downsample_ratio} is not supported. "
                "Use a ratio of 1/n for an integer n."
            )

    @property
    def merge_size(self) -> int:
        """Patches that merge into one token along each spatial axis."""
        return int(round(1.0 / self.downsample_ratio))

    @property
    def merge_factor(self) -> int:
        """Raw vision tokens that merge into one embedding token."""
        return self.merge_size**2

    @property
    def num_image_token(self) -> int:
        """Embedding tokens for one 448x448 tile."""
        return self.vision_config.num_patches // self.merge_factor

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Split the HF config and build the nested vllm-neuron config.

        Args:
            hf_config: HF PretrainedConfig, a dict, or a path to config.json.
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision encoder.

        Example:
            >>> cfg = H2OVLChatConfig.from_configs("/path/to/config.json")
            >>> cfg.num_image_token
            256
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
            hf_text = top_level.get("llm_config") or top_level.get("text_config")
            hf_vision = top_level["vision_config"]
        elif isinstance(hf_config, PretrainedConfig):
            hf_text = getattr(hf_config, "llm_config", None) or getattr(
                hf_config, "text_config", None
            )
            hf_vision = hf_config.vision_config
            top_level = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            top_level = hf_config
            hf_text = top_level.get("llm_config") or top_level.get("text_config")
            hf_vision = top_level["vision_config"]
        else:
            raise TypeError(
                f"hf_config type {type(hf_config)} is not supported. "
                "Use a PretrainedConfig, a dict, or a path."
            )
        if hf_text is None:
            raise ValueError(
                "The HF config has no llm_config and no text_config. "
                "Use an H2OVL checkpoint config."
            )

        text_config = H2OVLTextConfig.from_hf_config(hf_text, text_neuron_config)
        vision_config = H2OVLVisionConfig.from_hf_config(
            hf_vision, encoder_neuron_config
        )

        force_image_size = top_level.get("force_image_size") or 448
        if force_image_size != vision_config.image_size:
            raise ValueError(
                f"force_image_size {force_image_size} is different from the "
                f"vision image_size {vision_config.image_size}. Use the same value."
            )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            downsample_ratio=top_level.get("downsample_ratio", 0.5),
            ps_version=top_level.get("ps_version", "v2"),
            select_layer=top_level.get("select_layer", -1),
            force_image_size=force_image_size,
            template=top_level.get("template", "h2ogpt2"),
            use_msac=top_level.get("use_msac", True),
            image_token_id=top_level.get("image_token_id", 32002) or 32002,
            tie_word_embeddings=text_config.tie_word_embeddings,
        )
