# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Phi-3-Vision Config
===================

The HF ``phi3_v`` config is flat. The text decoder fields are at the top level.
The image encoder is described by the ``img_processor`` and ``embd_layer``
dicts, and the CLIP geometry is fixed by the remote code
(``CLIP_VIT_LARGE_PATCH14_336_CONFIG``). There is no ``vision_config``.

``Phi3VConfig`` composes a ``Phi3VTextConfig`` and a ``Phi3VVisionConfig``.
Each sub-config carries its own neuron config.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# vLLM replaces each image placeholder with this token ID
# (vllm/model_executor/models/phi3v.py, _IMAGE_TOKEN_ID).
PHI3V_IMAGE_TOKEN_ID = 32044

# CLIP crop geometry. A crop is 336 x 336 pixels, which gives 24 x 24 patches.
# The 2x2 merge gives 12 x 12 = 144 tokens for each crop.
CROP_SIZE = 336
PATCHES_PER_SIDE = 24
MERGED_PER_SIDE = 12
TOKENS_PER_CROP = MERGED_PER_SIDE * MERGED_PER_SIDE

# The bound on the image-token count for a bucket of ``C`` crops is
# ``156 * C + num_images``, and ``num_images <= C / 2``. 157 * C is a safe bound.
GATHER_ROWS_PER_CROP = 157
GATHER_ROW_ALIGN = 128


def _get(obj, key, default=None):
    """Read a field from an HF config that may be a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(hf_config) -> dict:
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        if getattr(hf_config, "torch_dtype", None) is not None:
            config_dict["torch_dtype"] = hf_config.torch_dtype
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(f"Unsupported config type: {type(hf_config)}")


def _coerce_dtype(config_dict: dict) -> torch.dtype:
    dtype = config_dict.get("torch_dtype") or config_dict.get("dtype") or "bfloat16"
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype


def num_gather_rows(num_crops: int) -> int:
    """Return the static row count of the HD gather plan for a crop bucket.

    Args:
        num_crops: The bucket size, in crops.

    Returns:
        The row count, aligned to 128.

    Example:
        >>> num_gather_rows(20)
        3200
    """
    rows = GATHER_ROWS_PER_CROP * num_crops
    return math.ceil(rows / GATHER_ROW_ALIGN) * GATHER_ROW_ALIGN


def num_image_tokens(h_crop: int, w_crop: int) -> int:
    """Return the embed-token count of one image for its crop grid.

    The reference ``hd_feature_transform`` gives ``h*12*(w*12+1)`` sub rows,
    1 ``glb_GN`` row and ``12*13`` global rows.

    Example:
        >>> num_image_tokens(1, 1)
        313
        >>> num_image_tokens(16, 1)
        2653
    """
    sub_rows = h_crop * MERGED_PER_SIDE * (w_crop * MERGED_PER_SIDE + 1)
    global_rows = MERGED_PER_SIDE * (MERGED_PER_SIDE + 1)
    return sub_rows + 1 + global_rows


@dataclass
class Phi3VTextConfig:
    """Text decoder config. Defaults are from Phi-3-vision-128k-instruct."""

    hidden_size: int = 3072
    intermediate_size: int = 8192
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int | None = None
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    max_position_embeddings: int = 131072
    original_max_position_embeddings: int = 4096
    sliding_window: int | None = None
    vocab_size: int = 32064
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    torch_dtype: torch.dtype = torch.bfloat16

    # Select the LongRoPE factor set. None: the graph selects the long set when
    # a position of the step is at or after original_max_position_embeddings.
    # True or False forces the long set or the short set.
    use_long_rope: bool | None = None

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. "
                "Phi-3-Vision uses 'silu'."
            )
        # The attention has no sliding-window path. A window that covers
        # max_position_embeddings (131072 for this checkpoint) never applies.
        if (
            self.sliding_window is not None
            and self.sliding_window < self.max_position_embeddings
        ):
            raise ValueError(
                f"sliding_window {self.sliding_window} is smaller than "
                f"max_position_embeddings {self.max_position_embeddings}. This "
                "model has no sliding-window attention."
            )
        scaling = self.rope_scaling
        if scaling is not None:
            rope_type = scaling.get("rope_type", scaling.get("type"))
            if rope_type not in ("su", "longrope"):
                raise ValueError(
                    f"rope_scaling type {rope_type!r} is not supported. "
                    "Use 'su' or 'longrope'."
                )
            half = self.head_dim // 2
            for key in ("short_factor", "long_factor"):
                if len(scaling[key]) != half:
                    raise ValueError(
                        f"rope_scaling.{key} has {len(scaling[key])} values. "
                        f"It must have head_dim // 2 = {half} values."
                    )

    def rope_attention_factor(self) -> float:
        """Return the LongRoPE magnitude scale of the cos and sin tables.

        Example:
            >>> Phi3VTextConfig().rope_attention_factor()  # no rope_scaling
            1.0
            >>> cfg = Phi3VTextConfig(rope_scaling={"type": "su",
            ...     "short_factor": [1.0] * 48, "long_factor": [1.0] * 48})
            >>> round(cfg.rope_attention_factor(), 4)
            1.1902
        """
        if self.rope_scaling is None:
            return 1.0
        explicit = self.rope_scaling.get("attention_factor")
        if explicit is not None:
            return float(explicit)
        scale = self.max_position_embeddings / self.original_max_position_embeddings
        if scale <= 1.0:
            return 1.0
        return math.sqrt(
            1 + math.log(scale) / math.log(self.original_max_position_embeddings)
        )

    @classmethod
    def from_hf_config(
        cls, hf_config, neuron_config: NeuronConfig | None = None
    ) -> "Phi3VTextConfig":
        """Build the text config from the flat HF phi3_v config."""
        config_dict = hoist_rope_parameters(
            _to_dict(hf_config), supported_rope_types=("default", "longrope", "su")
        )
        field_names = {f.name for f in fields(cls)}
        filtered = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        filtered["torch_dtype"] = _coerce_dtype(config_dict)
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


@dataclass
class Phi3VVisionConfig:
    """Image encoder config: CLIP ViT-L/14-336 plus the HD projection.

    The CLIP values are fixed by ``CLIP_VIT_LARGE_PATCH14_336_CONFIG`` in the
    remote ``image_embedding_phi3_v.py``. ``layer_idx = -2`` selects the output
    of layer 22, so the encoder runs layers 0 to 22 only.
    """

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    layer_idx: int = -2
    patch_size: int = 14
    image_size: int = CROP_SIZE
    num_channels: int = 3
    layer_norm_eps: float = 1e-5
    hidden_act: str = "quick_gelu"
    image_dim_out: int = 1024
    num_img_tokens: int = TOKENS_PER_CROP
    type_feature: str = "patch"
    hd_transform_order: str = "sub_glb"
    projection_cls: str = "mlp"
    text_hidden_size: int = 3072
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.image_size // self.patch_size != PATCHES_PER_SIDE:
            raise ValueError(
                f"image_size {self.image_size} / patch_size {self.patch_size} "
                f"must equal {PATCHES_PER_SIDE}."
            )
        if self.hd_transform_order != "sub_glb":
            raise ValueError(
                f"hd_transform_order {self.hd_transform_order!r} is not "
                "supported. The reference code implements 'sub_glb' only."
            )
        if self.projection_cls != "mlp":
            raise ValueError(
                f"projection_cls {self.projection_cls!r} is not supported. "
                "Phi-3-Vision uses 'mlp'."
            )
        if self.type_feature != "patch":
            raise ValueError(
                f"type_feature {self.type_feature!r} is not supported. "
                "Phi-3-Vision uses 'patch'."
            )
        if self.num_img_tokens != TOKENS_PER_CROP:
            raise ValueError(
                f"num_img_tokens is {self.num_img_tokens}. It must be "
                f"{TOKENS_PER_CROP}."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def num_layers_to_run(self) -> int:
        """Return the CLIP layer count that the selected hidden state needs."""
        if self.layer_idx < 0:
            return self.num_hidden_layers + self.layer_idx + 1
        return self.layer_idx

    @classmethod
    def from_hf_config(
        cls, hf_config, neuron_config: EncoderNeuronConfig | None = None
    ) -> "Phi3VVisionConfig":
        """Build the vision config from the ``img_processor`` and ``embd_layer`` dicts."""
        config_dict = _to_dict(hf_config)
        img_processor = config_dict.get("img_processor") or {}
        embd_layer = config_dict.get("embd_layer") or {}
        model_name = img_processor.get("model_name")
        if model_name != "openai/clip-vit-large-patch14-336":
            raise ValueError(
                f"img_processor.model_name {model_name!r} is not supported. "
                "Phi-3-Vision uses 'openai/clip-vit-large-patch14-336'."
            )
        if not (
            embd_layer.get("use_hd_transform")
            and embd_layer.get("with_learnable_separator")
        ):
            raise ValueError(
                "embd_layer must set use_hd_transform and with_learnable_separator. "
                "This model implements the HD transform only."
            )
        return cls(
            layer_idx=img_processor.get("layer_idx", -2),
            image_dim_out=img_processor.get("image_dim_out", 1024),
            num_img_tokens=img_processor.get("num_img_tokens", TOKENS_PER_CROP),
            type_feature=img_processor.get("type_feature", "patch"),
            hd_transform_order=embd_layer.get("hd_transform_order", "glb_sub"),
            projection_cls=embd_layer.get("projection_cls", "linear"),
            text_hidden_size=config_dict.get("hidden_size", 3072),
            torch_dtype=_coerce_dtype(config_dict),
            neuron_config=neuron_config,
        )


@dataclass
class Phi3VConfig:
    """Top-level config: text decoder and image encoder."""

    text_config: Phi3VTextConfig | None = None
    vision_config: Phi3VVisionConfig | None = None
    image_token_id: int = PHI3V_IMAGE_TOKEN_ID

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "Phi3VConfig":
        """Build the nested config from a HF config, a dict or a checkpoint path.

        Args:
            hf_config: HF config, a dict, a ``config.json`` path or a checkpoint
                directory.
            text_neuron_config: Neuron config of the text decoder.
            encoder_neuron_config: Neuron config of the image encoder.

        Example:
            >>> cfg = Phi3VConfig.from_configs("/path/to/phi3v")  # doctest: +SKIP
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        model_type = _get(hf_config, "model_type")
        if model_type != "phi3_v":
            raise ValueError(
                f"model_type is {model_type!r}. Phi3VConfig needs 'phi3_v'."
            )
        return cls(
            text_config=Phi3VTextConfig.from_hf_config(hf_config, text_neuron_config),
            vision_config=Phi3VVisionConfig.from_hf_config(
                hf_config, encoder_neuron_config
            ),
        )
