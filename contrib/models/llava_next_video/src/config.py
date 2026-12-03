# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-NeXT-Video config.

The HF ``config.json`` of LLaVA-NeXT-Video nests a Llama ``text_config`` and a
CLIP ``vision_config``. The top level holds the fields of the video path
(feature layer, spatial pool, projector activation, token ids).
``LlavaNextVideoConfig.from_configs`` reads all three parts into dataclasses
and rejects the settings that this folder does not implement.

The 7B ``text_config`` writes only the fields that differ from the HF Llama
defaults, and its ``vision_config`` writes only the fields that differ from the
HF CLIP defaults. A raw ``config.json`` dict therefore falls back to those
defaults here, the same values that ``transformers`` fills in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The RoPE types that ``LlavaNextVideoRotaryEmbedding`` implements.
SUPPORTED_ROPE_TYPES = ("default", "linear")

# The HF ``LlamaConfig`` defaults of the fields that the 7B text_config does
# not write.
_LLAMA_TEXT_DEFAULTS = {
    "vocab_size": 32000,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": None,
    "head_dim": None,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
}

# The HF ``CLIPVisionConfig`` defaults of the fields that the vision_config
# does not write.
_CLIP_VISION_DEFAULTS = {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "num_channels": 3,
    "image_size": 224,
    "patch_size": 32,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-5,
}


def _to_dict(sub_config) -> dict:
    """Return a sub-config (``PretrainedConfig`` or dict) as a dict."""
    if isinstance(sub_config, PretrainedConfig):
        return sub_config.to_dict()
    if isinstance(sub_config, dict):
        return dict(sub_config)
    raise TypeError(f"Unsupported sub-config type: {type(sub_config)}")


def text_rope_parameters(text: dict) -> dict:
    """Return the RoPE settings of a text config as one ``rope_parameters`` dict.

    A ``transformers`` 5 config holds ``rope_parameters``. A raw ``config.json``
    holds the older ``rope_scaling`` dict, which names the type ``type``.
    ``hoist_rope_parameters`` gives both the older layout, and this function
    folds it into ``{"rope_type", "rope_theta", <scaling fields>}``.

    Raises:
        ValueError: If the RoPE type is not ``default`` or ``linear``.

    Example:
        >>> text_rope_parameters({"rope_scaling": {"type": "linear", "factor": 2.5}})
        {'factor': 2.5, 'rope_type': 'linear', 'rope_theta': 10000.0}
    """
    text = hoist_rope_parameters(text, SUPPORTED_ROPE_TYPES)
    rope = dict(text.get("rope_scaling") or {})
    if "type" in rope:
        rope.setdefault("rope_type", rope.pop("type"))
    rope.setdefault("rope_type", "default")
    theta = text.get("rope_theta")
    rope["rope_theta"] = float(
        _LLAMA_TEXT_DEFAULTS["rope_theta"] if theta is None else theta
    )
    if rope["rope_type"] not in SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"rope_type {rope['rope_type']!r} is not supported for "
            f"LLaVA-NeXT-Video. Use one of {SUPPORTED_ROPE_TYPES}."
        )
    if rope["rope_type"] == "linear" and not rope.get("factor"):
        raise ValueError("A linear RoPE scaling needs a nonzero 'factor'.")
    return rope


@dataclass
class LlavaNextVideoTextConfig:
    """Llama text decoder config of LLaVA-NeXT-Video.

    The fields follow ``vllm_neuron/model/llama3/config.py``, without the
    quantization and speculative-decoding fields.
    """

    vocab_size: int = 32064
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 10000.0}
    )
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_hf(
        cls,
        hf_text_config,
        neuron_config: NeuronConfig | None,
        tie_word_embeddings: bool,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "LlavaNextVideoTextConfig":
        """Build the text config from the HF ``text_config``.

        Every field is written explicitly, so that a field that the checkpoint
        does not write takes the HF Llama default, not a default of this class.

        Args:
            hf_text_config: The ``text_config`` (``PretrainedConfig`` or dict).
            neuron_config: The neuron config of the text decoder.
            tie_word_embeddings: The top-level ``tie_word_embeddings``.
            dtype: The serving dtype. The 7B text_config writes float16, but
                the checkpoint tensors and the top-level config are bfloat16.

        Raises:
            ValueError: For an activation other than SiLU, an attention or MLP
                bias, or a RoPE type other than default or linear.

        Example:
            >>> cfg = LlavaNextVideoTextConfig.from_hf({"vocab_size": 32064}, None, False)
            >>> cfg.num_key_value_heads, cfg.head_dim
            (32, 128)
        """
        text = _to_dict(hf_text_config)

        def _get(name):
            value = text.get(name)
            return _LLAMA_TEXT_DEFAULTS[name] if value is None else value

        if _get("hidden_act") != "silu":
            raise ValueError(
                f"The text hidden_act {_get('hidden_act')!r} is not supported. "
                "LLaVA-NeXT-Video on Neuron implements 'silu'."
            )
        if _get("attention_bias") or _get("mlp_bias"):
            raise ValueError(
                "The text config sets attention_bias or mlp_bias. LLaVA-NeXT-Video "
                "on Neuron implements the Llama decoder without biases."
            )
        num_heads = _get("num_attention_heads")
        hidden_size = _get("hidden_size")
        return cls(
            vocab_size=_get("vocab_size"),
            hidden_size=hidden_size,
            intermediate_size=_get("intermediate_size"),
            num_hidden_layers=_get("num_hidden_layers"),
            num_attention_heads=num_heads,
            num_key_value_heads=text.get("num_key_value_heads") or num_heads,
            head_dim=text.get("head_dim") or hidden_size // num_heads,
            max_position_embeddings=_get("max_position_embeddings"),
            rms_norm_eps=_get("rms_norm_eps"),
            rope_parameters=text_rope_parameters(text),
            tie_word_embeddings=tie_word_embeddings,
            torch_dtype=dtype,
            neuron_config=neuron_config,
        )


@dataclass
class LlavaNextVideoVisionConfig:
    """CLIP vision tower config plus the top-level fields of the video path.

    The field names follow the HF ``CLIPVisionConfig``. The pool, projector and
    feature-layer fields come from the top level of the HF config.
    """

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 336
    patch_size: int = 14
    hidden_act: str = "quick_gelu"
    layer_norm_eps: float = 1e-5

    vision_feature_layer: int = -2
    vision_feature_select_strategy: str = "default"
    spatial_pool_mode: str = "average"
    spatial_pool_stride: int = 2
    projector_hidden_act: str = "gelu"
    text_hidden_size: int = 4096
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self) -> None:
        # <-- MODEL-SPECIFIC: the feature path that vision_encoder.py implements.
        if not isinstance(self.vision_feature_layer, int):
            raise ValueError(
                "A list of vision feature layers is not supported. Use one "
                "integer vision_feature_layer."
            )
        if self.vision_feature_select_strategy != "default":
            raise ValueError(
                f"vision_feature_select_strategy "
                f"{self.vision_feature_select_strategy!r} is not supported. "
                "LLaVA-NeXT-Video on Neuron implements 'default' (drop CLS)."
            )
        if self.spatial_pool_mode != "average":
            raise ValueError(
                f"spatial_pool_mode {self.spatial_pool_mode!r} is not supported. "
                "LLaVA-NeXT-Video on Neuron implements 'average'."
            )
        if (self.hidden_act, self.projector_hidden_act) != ("quick_gelu", "gelu"):
            raise ValueError(
                f"The activation pair ({self.hidden_act!r}, "
                f"{self.projector_hidden_act!r}) is not supported. "
                "LLaVA-NeXT-Video on Neuron implements ('quick_gelu', 'gelu')."
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size {self.image_size} does not divide by patch_size "
                f"{self.patch_size}."
            )
        if self.num_patches_per_side % self.spatial_pool_stride != 0:
            raise ValueError(
                f"The patch grid side {self.num_patches_per_side} does not divide "
                f"by spatial_pool_stride {self.spatial_pool_stride}."
            )
        if not 0 < self.num_encoder_layers_used <= self.num_hidden_layers:
            raise ValueError(
                f"vision_feature_layer {self.vision_feature_layer} selects no "
                f"CLIP layer output of the {self.num_hidden_layers} layers."
            )

    @property
    def num_patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        """Patches of one frame. One frame is one encoder attention block."""
        return self.num_patches_per_side**2

    @property
    def patch_dim(self) -> int:
        """Pixel values of one patch, ``C * p * p``."""
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_encoder_layers_used(self) -> int:
        """Return the number of CLIP layers that the feature layer needs.

        ``hidden_states[0]`` is the embedding output, and ``hidden_states[i]``
        is the output of layer ``i - 1``. Feature layer ``-2`` thus needs all
        layers but the last.

        Example:
            >>> LlavaNextVideoVisionConfig().num_encoder_layers_used
            23
        """
        return self.vision_feature_layer % (self.num_hidden_layers + 1)

    @property
    def tokens_per_frame(self) -> int:
        """Embed tokens of one frame after the spatial pool (144 for 336 / 14 / 2)."""
        side = self.num_patches_per_side // self.spatial_pool_stride
        return side * side


@dataclass
class LlavaNextVideoConfig:
    """Top-level LLaVA-NeXT-Video config: a text and a vision sub-config."""

    text_config: LlavaNextVideoTextConfig | None = None
    vision_config: LlavaNextVideoVisionConfig | None = None
    image_token_id: int = 32001
    video_token_id: int = 32000
    tie_word_embeddings: bool = False

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "LlavaNextVideoConfig":
        """Read the HF config into the text and vision configs.

        Args:
            hf_config: The HF config, its dict, or the path of a ``config.json``.
            text_neuron_config: The neuron config of the text decoder.
            encoder_neuron_config: The neuron config of the vision encoder.

        Example:
            >>> cfg = LlavaNextVideoConfig.from_configs("/path/to/config.json")
            >>> cfg.vision_config.tokens_per_frame
            144
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top = json.load(f)
        else:
            top = _to_dict(hf_config)
        if isinstance(hf_config, PretrainedConfig):
            hf_text, hf_vision = hf_config.text_config, hf_config.vision_config
        else:
            hf_text, hf_vision = top["text_config"], top["vision_config"]

        tie = bool(top.get("tie_word_embeddings", False))
        text_config = LlavaNextVideoTextConfig.from_hf(hf_text, text_neuron_config, tie)

        vision = _to_dict(hf_vision)
        vision_kwargs = {}
        for name, default in _CLIP_VISION_DEFAULTS.items():
            value = vision.get(name)
            vision_kwargs[name] = default if value is None else value
        vision_config = LlavaNextVideoVisionConfig(
            **vision_kwargs,
            vision_feature_layer=top.get("vision_feature_layer", -2),
            vision_feature_select_strategy=top.get(
                "vision_feature_select_strategy", "default"
            ),
            spatial_pool_mode=top.get("spatial_pool_mode", "average"),
            spatial_pool_stride=top.get("spatial_pool_stride", 2),
            projector_hidden_act=top.get("projector_hidden_act", "gelu"),
            text_hidden_size=text_config.hidden_size,
            neuron_config=encoder_neuron_config,
        )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=top.get(
                "image_token_index", top.get("image_token_id", 32001)
            ),
            video_token_id=top.get(
                "video_token_index", top.get("video_token_id", 32000)
            ),
            tie_word_embeddings=tie,
        )
