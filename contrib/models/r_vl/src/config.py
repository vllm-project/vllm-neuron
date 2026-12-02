# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
R-4B Config
===========

Nested multimodal config for ``RForConditionalGeneration`` (YannQi/R-4B).
The top-level ``RConfig`` holds an ``RTextConfig`` (the Qwen3 text decoder)
and an ``RVisionConfig`` (the SigLIP vision tower). The text config carries
the text ``NeuronConfig`` and the vision config the ``EncoderNeuronConfig``.

R-4B uses the default 1D RoPE of Qwen3. ``validate`` rejects every config
feature that the model code of this folder does not implement.
"""

import json
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


def _default_pinpoints() -> list[list[int]]:
    return [[384, 768], [768, 384], [768, 768], [1152, 384], [384, 1152]]


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config dataclass from an HF config sub-object or dict.

    Adapted from ``_from_hf_sub_config`` in
    ``vllm_neuron/model/qwen3_vl/config.py``: keep the fields of the dataclass,
    convert a ``torch_dtype`` (or ``dtype``) string, and attach the
    NeuronConfig.

    Raises:
        TypeError: If ``hf_sub_config`` is not a PretrainedConfig or a dict.
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        dtype = getattr(hf_sub_config, "torch_dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in names}
    if "torch_dtype" in names and "torch_dtype" not in filtered:
        if "dtype" in config_dict:
            filtered["torch_dtype"] = config_dict["dtype"]
    if isinstance(filtered.get("torch_dtype"), str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class RTextConfig:
    """Text decoder config from ``hf_config.text_config`` (Qwen3-4B).

    The defaults are those of R-4B.
    """

    attention_bias: bool = False
    head_dim: int | None = 128
    hidden_act: str = "silu"
    hidden_size: int = 2560
    intermediate_size: int = 9728
    max_position_embeddings: int = 40960
    num_attention_heads: int = 32
    num_hidden_layers: int = 36
    num_key_value_heads: int | None = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float | None = None
    rope_parameters: dict | None = None
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 152000

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        # transformers 4 gives rope_theta at the top level of the text config.
        # transformers 5 moves it into rope_parameters. Accept both forms.
        incoming = dict(self.rope_parameters or {})
        rope_type = incoming.get("rope_type", incoming.get("type", "default"))
        if self.rope_scaling or rope_type != "default":
            raise ValueError(
                f"RoPE type {rope_type!r} with rope_scaling {self.rope_scaling} is "
                "not supported. R-4B on Neuron implements the default RoPE."
            )
        theta = self.rope_theta
        if theta is None:
            theta = incoming.get("rope_theta", 1000000.0)
        self.rope_theta = float(theta)
        self.rope_parameters = {"rope_type": "default", "rope_theta": self.rope_theta}
        # The checkpoint config gives float32, but the checkpoint tensors are
        # BF16. The model serves BF16 and casts any other tensor dtype to it.
        self.torch_dtype = torch.bfloat16

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF text_config sub-object."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class RVisionConfig:
    """SigLIP vision tower config from ``hf_config.vision_config``.

    The defaults are those of R-4B (SigLIP so400m, 384 px, patch 14).
    """

    hidden_act: str = "gelu_pytorch_tanh"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_attention_heads: int = 16
    num_hidden_layers: int = 26
    image_size: int = 384
    patch_size: int = 14
    num_channels: int = 3
    layer_norm_eps: float = 1e-6

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side**2

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None
    ):
        """Build the vision config from the HF vision_config sub-object."""
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class RConfig:
    """Top-level R-4B config. It holds the text and vision sub-configs."""

    text_config: RTextConfig | None = None
    vision_config: RVisionConfig | None = None

    image_token_index: int = 151669
    image_grid_pinpoints: list[list[int]] = field(default_factory=_default_pinpoints)
    tie_word_embeddings: bool = True
    vision_feature_layer: int = -1
    vision_feature_select_strategy: str = "full"
    vision_aspect_ratio: str = "anyres"
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = True
    use_image_newline_parameter: bool = True

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ) -> "RConfig":
        """Build the nested config from the HF config.

        Args:
            hf_config: HF PretrainedConfig, a config dict, or a path to
                config.json.
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision tower.

        Returns:
            The RConfig.

        Raises:
            TypeError: If hf_config has an unsupported type.
            ValueError: If the config has a feature that this model code does
                not implement.

        Example:
            >>> cfg = RConfig.from_configs("/path/to/R-4B/config.json")
            >>> cfg.text_config.hidden_size
            2560
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
            hf_text = top_level["text_config"]
            hf_vision = top_level["vision_config"]
        elif isinstance(hf_config, PretrainedConfig):
            hf_text = hf_config.text_config
            hf_vision = hf_config.vision_config
            top_level = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            hf_text = hf_config["text_config"]
            hf_vision = hf_config["vision_config"]
            top_level = hf_config
        else:
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        text_config = RTextConfig.from_hf_config(hf_text, text_neuron_config)
        vision_config = RVisionConfig.from_hf_config(hf_vision, encoder_neuron_config)

        # tie_word_embeddings is a top-level field in config.json. Copy it to
        # the text sub-config, because the weight mapping reads it there.
        tie_word_embeddings = top_level.get("tie_word_embeddings", True)
        text_config.tie_word_embeddings = tie_word_embeddings

        defaults = cls()
        config = cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_index=top_level.get(
                "image_token_index", defaults.image_token_index
            ),
            image_grid_pinpoints=[
                list(p)
                for p in top_level.get("image_grid_pinpoints", _default_pinpoints())
            ],
            tie_word_embeddings=tie_word_embeddings,
            vision_feature_layer=top_level.get("vision_feature_layer", -1),
            vision_feature_select_strategy=top_level.get(
                "vision_feature_select_strategy", "full"
            ),
            vision_aspect_ratio=top_level.get("vision_aspect_ratio", "anyres"),
            projector_hidden_act=top_level.get("projector_hidden_act", "gelu"),
            multimodal_projector_bias=top_level.get("multimodal_projector_bias", True),
            use_image_newline_parameter=top_level.get(
                "use_image_newline_parameter", True
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Reject a config feature that this model code does not implement.

        Raises:
            ValueError: If a field has an unsupported value.
        """
        text, vision = self.text_config, self.vision_config
        if text.hidden_act != "silu":
            raise ValueError(
                f"The text hidden_act {text.hidden_act!r} is not supported. "
                "R-4B on Neuron implements 'silu'."
            )
        if text.attention_bias:
            raise ValueError(
                "The text config sets attention_bias. R-4B on Neuron implements "
                "the text attention without a bias."
            )
        if text.use_sliding_window:
            raise ValueError(
                "The text config sets use_sliding_window. R-4B on Neuron "
                "implements full causal attention only."
            )
        if vision.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(
                f"The vision hidden_act {vision.hidden_act!r} is not supported. "
                "R-4B on Neuron implements 'gelu_pytorch_tanh'."
            )
        if self.projector_hidden_act != "gelu":
            raise ValueError(
                f"projector_hidden_act {self.projector_hidden_act!r} is not "
                "supported. R-4B on Neuron implements 'gelu' (the exact GELU)."
            )
        if not self.multimodal_projector_bias:
            raise ValueError(
                "multimodal_projector_bias is false. R-4B on Neuron implements "
                "the projector with its biases."
            )
        if not self.use_image_newline_parameter:
            raise ValueError(
                "use_image_newline_parameter is false. R-4B on Neuron implements "
                "the packing with the learned image_newline row."
            )
        if self.vision_feature_layer != -1:
            raise ValueError(
                f"vision_feature_layer {self.vision_feature_layer} is not "
                "supported. Use -1 (the last SigLIP encoder layer)."
            )
        if self.vision_feature_select_strategy != "full":
            raise ValueError(
                "vision_feature_select_strategy "
                f"{self.vision_feature_select_strategy!r} is not supported. "
                "Use 'full'."
            )
        if self.vision_aspect_ratio != "anyres":
            raise ValueError(
                f"vision_aspect_ratio {self.vision_aspect_ratio!r} is not "
                "supported. Use 'anyres'. The 'anyres_max_N' modes need an "
                "interpolation step that this model code does not implement."
            )
        tile = vision.image_size
        for h, w in self.image_grid_pinpoints:
            if h % tile or w % tile:
                raise ValueError(
                    f"Grid pinpoint ({h}, {w}) is not a multiple of the tile "
                    f"size {tile}. Use pinpoints that divide into whole tiles."
                )
