# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Bee configuration.

``Open-Bee/Bee-8B-RL`` is a LLaVA-OneVision style model:

- Text decoder: Qwen3-8B (36 layers, hidden size 4096, 32 Q heads and 8 KV
  heads of head_dim 128, per-head QK RMSNorm, default RoPE with theta 1e6).
- Vision tower: SigLIP (26 layers, hidden size 1152, 16 heads, patch 14,
  384 x 384 tiles of 27 x 27 = 729 patches).
- Projector: LayerNorm(1152) -> Linear(1152, 16384) -> GELU (erf) ->
  Linear(16384, 4096), with biases.
- Image layout: anyres tiles (one base tile and a grid of tiles), unpad,
  ``anyres_max_6`` bilinear downscale and one ``image_newline`` row at the end
  of each packed row.

``BeeConfig`` composes the text config and the vision config. Each one carries
its own Neuron config: ``NeuronConfig`` for the text decoder and
``EncoderNeuronConfig`` for the vision tower.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


def config_to_dict(hf_config: Any) -> dict:
    """Return a plain dict of an HF config, a dict, or a ``config.json`` path.

    The dtype of a ``PretrainedConfig`` is kept as ``torch_dtype``. transformers
    5 stores it as ``dtype``.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        out = hf_config.to_dict()
        dtype = getattr(hf_config, "dtype", None)
        if dtype is None:
            dtype = getattr(hf_config, "torch_dtype", None)
        if dtype is not None:
            out["torch_dtype"] = dtype
        return out
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(f"Unsupported config type: {type(hf_config)}")


def _resolve_dtype(config_dict: dict) -> torch.dtype | None:
    dtype = config_dict.get("torch_dtype", config_dict.get("dtype"))
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype


@dataclass
class BeeTextConfig:
    """Qwen3 text decoder config from ``hf_config.text_config``.

    The fields and the defaults are those of the Bee-8B-RL text decoder.
    """

    vocab_size: int = 152000
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    use_sliding_window: bool = False
    sliding_window: int | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    def validate(self) -> None:
        """Reject the text decoder settings that this model does not implement.

        Raises:
            ValueError: For a RoPE type other than the default, a sliding
                window, an activation other than SiLU, or attention bias.
        """
        if self.rope_scaling:
            rope_type = self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type", "default")
            )
            if rope_type != "default":
                raise ValueError(
                    f"Bee on Neuron supports the default RoPE only. The text config "
                    f"has rope_scaling={self.rope_scaling!r}."
                )
        if self.use_sliding_window:
            raise ValueError(
                "Bee on Neuron does not support a sliding window. The text config "
                "sets use_sliding_window=True."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"Bee on Neuron supports hidden_act='silu' only. The text config has "
                f"{self.hidden_act!r}."
            )
        if self.attention_bias:
            raise ValueError(
                "Bee on Neuron does not support attention_bias=True. The Qwen3 text "
                "decoder has no bias on Q, K, V and O."
            )

    @classmethod
    def from_configs(
        cls, hf_text_config: Any, neuron_config: NeuronConfig | None = None
    ) -> "BeeTextConfig":
        """Build the text config from ``hf_config.text_config``.

        Example:
            >>> BeeTextConfig.from_configs({"hidden_size": 64}).hidden_size
            64
        """
        config_dict = hoist_rope_parameters(config_to_dict(hf_text_config))
        names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in names}
        dtype = _resolve_dtype(config_dict)
        if dtype is not None:
            filtered["torch_dtype"] = dtype
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


@dataclass
class BeeVisionConfig:
    """SigLIP vision tower config from ``hf_config.vision_config``.

    The fields and the defaults are those of the Bee-8B-RL vision tower.
    """

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_attention_heads: int = 16
    num_hidden_layers: int = 26
    num_channels: int = 3
    image_size: int = 384
    patch_size: int = 14
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_pytorch_tanh"
    torch_dtype: torch.dtype = torch.bfloat16

    # The projector output width and the projector LayerNorm epsilon. They come
    # from the text config and the HF projector code.
    text_hidden_size: int = 4096
    projector_layer_norm_eps: float = 1e-6

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_length(self) -> int:
        """Return the patches on one side of a tile (27 for Bee)."""
        return self.image_size // self.patch_size

    @property
    def tokens_per_tile(self) -> int:
        """Return the vision tokens of one tile (729 for Bee)."""
        return self.grid_length**2

    @classmethod
    def from_configs(
        cls,
        hf_vision_config: Any,
        neuron_config: EncoderNeuronConfig | None = None,
    ) -> "BeeVisionConfig":
        """Build the vision config from ``hf_config.vision_config``."""
        config_dict = config_to_dict(hf_vision_config)
        names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in names}
        dtype = _resolve_dtype(config_dict)
        if dtype is not None:
            filtered["torch_dtype"] = dtype
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        config = cls(**filtered)
        if config.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(
                f"Bee on Neuron supports the vision hidden_act 'gelu_pytorch_tanh' "
                f"only. The vision config has {config.hidden_act!r}."
            )
        return config


@dataclass
class BeeConfig:
    """Top-level Bee config. It composes the text and the vision configs."""

    text_config: BeeTextConfig | None = None
    vision_config: BeeVisionConfig | None = None

    image_token_index: int = 151669
    image_grid_pinpoints: list = field(default_factory=list)
    vision_aspect_ratio: str = "anyres_max_6"
    vision_feature_layer: int = -1
    vision_feature_select_strategy: str = "full"
    tie_word_embeddings: bool = False

    @property
    def max_num_patches(self) -> int:
        """Return N of ``vision_aspect_ratio == "anyres_max_N"``."""
        return int(self.vision_aspect_ratio.replace("anyres_max_", ""))

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "BeeConfig":
        """Build the Bee config from the HF config of the checkpoint.

        ``hf_config`` is the ``PretrainedConfig`` that vLLM loads, a dict of
        ``config.json``, or the path of a ``config.json``.

        Raises:
            ValueError: For a setting that this model does not implement.
        """
        top = config_to_dict(hf_config)
        hf_text = top["text_config"]
        hf_vision = top["vision_config"]
        if isinstance(hf_config, PretrainedConfig):
            hf_text = hf_config.text_config
            hf_vision = hf_config.vision_config

        text_dict = config_to_dict(hf_text)
        text_dict["tie_word_embeddings"] = top.get("tie_word_embeddings", False)
        text_config = BeeTextConfig.from_configs(text_dict, text_neuron_config)
        text_config.validate()

        vision_config = BeeVisionConfig.from_configs(hf_vision, encoder_neuron_config)
        vision_config.text_hidden_size = text_config.hidden_size

        if top.get("vision_feature_layer", -1) != -1:
            raise ValueError(
                f"vision_feature_layer {top.get('vision_feature_layer')} is not "
                "supported. Bee on Neuron supports only -1 (the last encoder layer)."
            )
        if top.get("vision_feature_select_strategy", "full") != "full":
            raise ValueError(
                "vision_feature_select_strategy "
                f"{top.get('vision_feature_select_strategy')!r} is not supported. "
                "Bee on Neuron supports only 'full'."
            )
        if top.get("projector_hidden_act", "gelu") != "gelu":
            raise ValueError(
                f"projector_hidden_act {top.get('projector_hidden_act')!r} is not "
                "supported. Bee on Neuron supports only 'gelu' (erf)."
            )
        if not top.get("multimodal_projector_bias", True):
            raise ValueError(
                "Bee on Neuron needs multimodal_projector_bias=True: the projector "
                "loads the linear_1 and linear_2 biases."
            )
        if not top.get("use_image_newline_parameter", True):
            raise ValueError(
                "Bee on Neuron needs use_image_newline_parameter=True: the packed "
                "image rows end with the image_newline row."
            )
        aspect = top.get("vision_aspect_ratio", "anyres_max_6")
        if not str(aspect).startswith("anyres_max_"):
            raise ValueError(
                f"vision_aspect_ratio {aspect!r} is not supported. Bee on Neuron "
                "supports 'anyres_max_<N>'."
            )
        pinpoints = top.get("image_grid_pinpoints") or []
        if not pinpoints:
            raise ValueError(
                "image_grid_pinpoints is empty. Use the config of the checkpoint."
            )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_index=top.get("image_token_index", 151669),
            image_grid_pinpoints=[list(p) for p in pinpoints],
            vision_aspect_ratio=aspect,
            vision_feature_layer=top.get("vision_feature_layer", -1),
            vision_feature_select_strategy=top.get(
                "vision_feature_select_strategy", "full"
            ),
            tie_word_embeddings=top.get("tie_word_embeddings", False),
        )
