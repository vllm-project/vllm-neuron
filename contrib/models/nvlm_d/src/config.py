# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
NVLM-D Config
=============

NVLM-D is a decoder-only vision-language model with three parts:

- An InternViT-6B vision tower (``vision_config``).
- An ``mlp1`` projector that maps the pixel-shuffled vision rows to the text
  hidden size.
- A Qwen2 text decoder (``llm_config``). vLLM also exposes it as
  ``text_config``.

The top-level ``NVLMDConfig`` holds an ``NVLMDTextConfig`` and an
``NVLMDVisionConfig``. Each sub-config has its own NeuronConfig.

The text ``llm_config`` of the checkpoint sets dynamic NTK RoPE scaling
(``{"type": "dynamic", "factor": 3.0}``). The HF model changes the RoPE base
only for a sequence that is longer than ``max_position_embeddings`` (32768).
Below that length the result is the default RoPE with ``rope_theta``, which
this implementation computes. The factory refuses a longer ``max_model_len``.
A transformers 5 config keeps the RoPE settings under ``rope_parameters``;
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
``rope_theta`` and ``rope_scaling`` before the dataclass filters the dict.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Any

import torch

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# "dynamic" is exact with the default tables up to default_rope_max_positions.
SUPPORTED_ROPE_TYPES = ("default", "dynamic")

# <-- MODEL-SPECIFIC: The image pad token "<|vision_pad|>" of the Qwen2
# tokenizer. vLLM's NVLM-D processor writes this token for each image row.
NVLM_IMAGE_PAD_TOKEN_ID = 151654


def _as_dict(sub_config: Any) -> dict:
    """Return a plain dict for an HF sub-config, a dict or a namespace."""
    if sub_config is None:
        return {}
    if isinstance(sub_config, dict):
        return dict(sub_config)
    if hasattr(sub_config, "to_dict"):
        config_dict = sub_config.to_dict()
        for key in ("torch_dtype", "dtype"):
            value = getattr(sub_config, key, None)
            if value is not None:
                config_dict["torch_dtype"] = value
                break
        return config_dict
    if hasattr(sub_config, "__dict__"):
        return dict(vars(sub_config))
    raise TypeError(
        f"Config type {type(sub_config)} is not supported. Supply a dict or an "
        "object with to_dict()."
    )


def split_hf_config(hf_config: Any) -> tuple[dict, dict, dict]:
    """Return the ``(top_level, text, vision)`` dicts of an NVLM-D HF config.

    Args:
        hf_config: The HF config object, a dict, or a ``config.json`` path.

    Raises:
        ValueError: The config has no text or no vision sub-config.
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, dict):
        top = dict(hf_config)
        text = hf_config.get("llm_config") or hf_config.get("text_config")
        vision = hf_config.get("vision_config")
    else:
        top = _as_dict(hf_config)
        text = getattr(hf_config, "llm_config", None) or getattr(
            hf_config, "text_config", None
        )
        vision = getattr(hf_config, "vision_config", None)
    text_dict, vision_dict = _as_dict(text), _as_dict(vision)
    if not text_dict or not vision_dict:
        raise ValueError(
            "The NVLM-D config has no llm_config (text_config) or no "
            "vision_config. Use the config.json of an NVLM-D checkpoint."
        )
    return top, text_dict, vision_dict


@dataclass
class NVLMDTextConfig:
    """Qwen2 text decoder config. Defaults are from NVLM-D-72B."""

    vocab_size: int = 152064
    hidden_size: int = 8192
    intermediate_size: int = 29568
    num_hidden_layers: int = 80
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    use_sliding_window: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.rope_theta = float(self.rope_theta)

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of ``rope_scaling``, or ``"default"``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @property
    def default_rope_max_positions(self) -> int | None:
        """Return the number of positions where the default RoPE is exact.

        The default RoPE has no limit (None). Dynamic NTK scaling keeps the
        default frequencies for a sequence of at most
        ``max_position_embeddings`` tokens (``original_max_position_embeddings``
        when the scaling dict sets a smaller one). For a longer sequence it
        changes the RoPE base, which this implementation does not do.

        Example:
            >>> NVLMDTextConfig(
            ...     rope_scaling={"rope_type": "dynamic", "factor": 3.0}
            ... ).default_rope_max_positions
            32768
        """
        if self.rope_type != "dynamic":
            return None
        limit = self.max_position_embeddings
        original = (self.rope_scaling or {}).get("original_max_position_embeddings")
        if original is not None:
            limit = min(limit, int(original))
        return limit

    @classmethod
    def from_hf_config(cls, hf_text_config: Any, neuron_config: Any = None):
        """Build the text config from the ``llm_config`` (or ``text_config``)."""
        config_dict = hoist_rope_parameters(
            _as_dict(hf_text_config), SUPPORTED_ROPE_TYPES
        )
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # Keep only the scaling settings: transformers 5 also copies
        # rope_theta into this dict.
        if filtered.get("rope_scaling"):
            filtered["rope_scaling"] = {
                k: v for k, v in filtered["rope_scaling"].items() if k != "rope_theta"
            }
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        if filtered.get("use_sliding_window") is None:
            filtered.pop("use_sliding_window", None)
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


@dataclass
class NVLMDVisionConfig:
    """InternViT-6B vision tower and ``mlp1`` projector config.

    Defaults are from the NVLM-D-72B checkpoint.
    """

    hidden_size: int = 3200
    intermediate_size: int = 12800
    num_hidden_layers: int = 45
    num_attention_heads: int = 25
    # InternViT pads the heads with zero heads so that the head count divides
    # the tensor-parallel degree. 25 + 7 = 32 heads. The checkpoint stores the
    # padded heads in the QKV, QK norm and output projection tensors.
    num_dummy_heads: int = 7
    head_dim: int = 128
    layer_norm_eps: float = 1e-6
    patch_size: int = 14
    image_size: int = 448
    num_channels: int = 3
    hidden_act: str = "gelu"
    norm_type: str = "rms_norm"
    qkv_bias: bool = False
    qk_normalization: bool = True
    # Projector settings.
    downsample_ratio: float = 0.5
    projector_hidden_size: int = 29568
    projector_ln_eps: float = 1e-5
    out_hidden_size: int = 8192
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def num_padded_heads(self) -> int:
        return self.num_attention_heads + self.num_dummy_heads

    @property
    def padded_dim(self) -> int:
        return self.num_padded_heads * self.head_dim

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size**2

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def merge_factor(self) -> int:
        return int(round(1.0 / (self.downsample_ratio**2)))

    @property
    def tokens_per_tile(self) -> int:
        return self.num_patches // self.merge_factor


@dataclass
class NVLMDConfig:
    """Top-level NVLM-D config. Each sub-config has its own NeuronConfig."""

    text_config: NVLMDTextConfig | None = None
    vision_config: NVLMDVisionConfig | None = None
    image_token_id: int = NVLM_IMAGE_PAD_TOKEN_ID
    select_layer: int = -1
    ps_version: str = "v2"

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> NVLMDConfig:
        """Build the NVLM-D config from the HF config and the Neuron configs.

        Args:
            hf_config: HF config (object, dict or ``config.json`` path).
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision tower.

        Returns:
            The NVLM-D config. ``factory.validate_config`` checks the fields
            against what this implementation supports.

        Example:
            >>> cfg = NVLMDConfig.from_configs("/path/to/NVLM-D-72B/config.json")
            >>> cfg.text_config.head_dim, cfg.vision_config.tokens_per_tile
            (128, 256)
        """
        top, text, vision = split_hf_config(hf_config)
        if text.get("torch_dtype") is None and text.get("dtype") is None:
            text["torch_dtype"] = top.get("torch_dtype") or top.get("dtype")
        text_config = NVLMDTextConfig.from_hf_config(text, text_neuron_config)
        # The top-level flag controls the LM head.
        text_config.tie_word_embeddings = bool(
            top.get("tie_word_embeddings", text_config.tie_word_embeddings)
        )

        hidden = vision.get("hidden_size", 3200)
        heads = vision.get("num_attention_heads", 25)
        vision_config = NVLMDVisionConfig(
            hidden_size=hidden,
            intermediate_size=vision.get("intermediate_size", 12800),
            num_hidden_layers=vision.get("num_hidden_layers", 45),
            num_attention_heads=heads,
            # The checkpoint's InternViT code sets 7 dummy heads as a constant.
            num_dummy_heads=vision.get("num_dummy_heads", 7),
            head_dim=hidden // heads,
            layer_norm_eps=vision.get("layer_norm_eps", 1e-6),
            patch_size=vision.get("patch_size", 14),
            image_size=top.get("force_image_size") or vision.get("image_size", 448),
            num_channels=vision.get("num_channels", 3),
            hidden_act=vision.get("hidden_act", "gelu"),
            norm_type=vision.get("norm_type", "rms_norm"),
            qkv_bias=bool(vision.get("qkv_bias", False)),
            qk_normalization=bool(vision.get("qk_normalization", True)),
            downsample_ratio=top.get("downsample_ratio", 0.5),
            projector_hidden_size=text_config.intermediate_size,
            out_hidden_size=text_config.hidden_size,
            neuron_config=encoder_neuron_config,
        )
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=top.get("image_token_id", NVLM_IMAGE_PAD_TOKEN_ID),
            select_layer=top.get("select_layer", -1),
            ps_version=top.get("ps_version", "v1"),
        )
