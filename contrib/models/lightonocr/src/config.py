# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LightOnOCR config.

Nested multimodal config. The top-level ``LightOnOCRConfig`` holds a Qwen3 text
config and a Pixtral vision config. Each sub-config has its own NeuronConfig.

The HF config.json has model_type "mistral3". The text decoder is Qwen3 and the
vision tower is Pixtral. The projector does an RMSNorm, a 2x2 patch merge, and a
two-layer GELU MLP.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The vision attention kernel reads the bounds in tiles of this size. The vision
# encoder pads its block sequence up to this alignment.
_ATTN_SEQ_ALIGN = 128


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config dataclass from an HF sub-config.

    Keep only the fields of the dataclass. Convert a dtype string to a
    torch.dtype. Attach the neuron_config.
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        if (
            hasattr(hf_sub_config, "torch_dtype")
            and hf_sub_config.torch_dtype is not None
        ):
            config_dict["torch_dtype"] = hf_sub_config.torch_dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    # A transformers v5 config can hold rope_theta=None at the top level and the
    # real value in rope_parameters. Remove the None so that the hoist applies.
    if config_dict.get("rope_theta", 0) is None:
        config_dict = {k: v for k, v in config_dict.items() if k != "rope_theta"}
    config_dict = hoist_rope_parameters(config_dict)
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}

    # HF config.json uses "dtype". The dataclass uses "torch_dtype". A null
    # dtype keeps the dataclass default.
    if (
        "torch_dtype" not in filtered
        and config_dict.get("dtype") is not None
        and "torch_dtype" in field_names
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
class LightOnOCRTextConfig:
    """Qwen3 text decoder config from text_config.

    The defaults are from the LightOnOCR-1B-1025 checkpoint.
    """

    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = None
    eos_token_id: int = None
    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 1024
    initializer_range: float = 0.02
    intermediate_size: int = 3072
    max_position_embeddings: int = 8192
    model_type: str = "qwen3"
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 8
    pad_token_id: int = None
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = True
    use_cache: bool = True
    use_sliding_window: bool = False
    vocab_size: int = 151936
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
                "The LightOnOCR text decoder supports 'silu' only."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. The LightOnOCR text "
                "decoder has no attention bias."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported. The LightOnOCR text "
                "decoder uses full attention in every layer."
            )
        rope_type = None
        if self.rope_scaling:
            rope_type = self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type")
            )
        if rope_type not in (None, "default"):
            raise ValueError(
                f"rope_type {rope_type!r} is not supported. The LightOnOCR text "
                "decoder implements the default RoPE only."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF text_config."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class LightOnOCRVisionConfig:
    """Pixtral vision tower and projector config from vision_config.

    The defaults are from the LightOnOCR-1B-1025 checkpoint. The projector
    fields come from the top-level HF config.
    """

    attention_dropout: float = 0.0
    head_dim: int | None = 64
    hidden_act: str = "silu"
    hidden_size: int = 1024
    image_size: int = 1540
    initializer_range: float = 0.02
    intermediate_size: int = 4096
    model_type: str = "pixtral"
    num_attention_heads: int = 16
    num_channels: int = 3
    num_hidden_layers: int = 24
    patch_size: int = 14
    rope_theta: float = 10000.0
    torch_dtype: torch.dtype = torch.bfloat16

    # Projector fields. from_configs copies them from the top-level HF config.
    spatial_merge_size: int = 2
    out_hidden_size: int = 1024
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = False
    vision_feature_layer: int = -1
    # The Pixtral RMSNorm eps (ln_pre, attention_norm, ffn_norm) is fixed at 1e-5.
    vision_rms_norm_eps: float = 1e-5
    # The projector RMSNorm takes text_config.rms_norm_eps.
    projector_rms_norm_eps: float = 1e-6

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"head_dim ({self.head_dim}) * num_attention_heads "
                f"({self.num_attention_heads}) must equal hidden_size "
                f"({self.hidden_size}). Pixtral has no separate head_dim projection."
            )
        if self.hidden_act not in ("silu", "gelu"):
            raise ValueError(
                f"Vision hidden_act {self.hidden_act!r} is not supported. "
                "Use 'silu' or 'gelu'."
            )
        if self.projector_hidden_act != "gelu":
            raise ValueError(
                f"projector_hidden_act {self.projector_hidden_act!r} is not "
                "supported. The LightOnOCR projector supports 'gelu' only."
            )
        if self.multimodal_projector_bias:
            raise ValueError(
                "multimodal_projector_bias=True is not supported. The LightOnOCR "
                "projector has no bias."
            )
        if self.vision_feature_layer not in (-1, self.num_hidden_layers - 1):
            raise ValueError(
                f"vision_feature_layer {self.vision_feature_layer} is not "
                "supported. Use the last layer (-1)."
            )

        if self.neuron_config is not None:
            block_size = self.neuron_config.encoder_attention_block_size
            merge_unit = self.spatial_merge_size**2
            if block_size % _ATTN_SEQ_ALIGN != 0:
                raise ValueError(
                    f"encoder_attention_block_size ({block_size}) must be a "
                    f"multiple of {_ATTN_SEQ_ALIGN}. The attention kernel reads "
                    "the bounds in tiles of this size."
                )
            if block_size % merge_unit != 0:
                raise ValueError(
                    f"encoder_attention_block_size ({block_size}) must be a "
                    f"multiple of the merge unit ({merge_unit})."
                )
            for bucket in self.neuron_config.num_encoder_input_buckets or []:
                if bucket > block_size:
                    raise ValueError(
                        f"Encoder bucket {bucket} is larger than "
                        f"encoder_attention_block_size ({block_size}). The "
                        "encoder runs one image in one attention block. Set "
                        "each bucket to a value that is not larger than the "
                        "block size."
                    )

    @property
    def max_patches_per_side(self) -> int:
        """Return the largest patch count on one image side."""
        return self.image_size // self.patch_size

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None
    ):
        """Build the vision config from the HF vision_config."""
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class LightOnOCRConfig:
    """Top-level multimodal config with the text and vision sub-configs.

    Each sub-config has its own NeuronConfig, because the text decoder and the
    vision encoder can use different parallelism and compile settings.
    """

    text_config: LightOnOCRTextConfig | None = None
    vision_config: LightOnOCRVisionConfig | None = None

    image_token_id: int = 151655
    spatial_merge_size: int = 2
    tie_word_embeddings: bool = True

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        vision_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the nested vllm-neuron config from the HF config.

        Args:
            hf_config: HF PretrainedConfig, a config dict, a config.json path,
                or a checkpoint directory.
            text_neuron_config: NeuronConfig for the text decoder.
            vision_neuron_config: EncoderNeuronConfig for the vision encoder.

        Returns:
            The LightOnOCRConfig.

        Example:
            >>> cfg = LightOnOCRConfig.from_configs("/path/to/LightOnOCR-1B-1025")
            >>> cfg.vision_config.patch_size
            14
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        hf_text = _get(hf_config, "text_config")
        hf_vision = _get(hf_config, "vision_config")
        if hf_text is None or hf_vision is None:
            raise ValueError(
                "LightOnOCR config must have text_config and vision_config. "
                "Check the checkpoint config.json."
            )

        text_config = LightOnOCRTextConfig.from_hf_config(hf_text, text_neuron_config)
        tie_word_embeddings = bool(
            _get(hf_text, "tie_word_embeddings", None)
            if _get(hf_text, "tie_word_embeddings", None) is not None
            else _get(hf_config, "tie_word_embeddings", True)
        )
        text_config.tie_word_embeddings = tie_word_embeddings

        spatial_merge_size = int(_get(hf_config, "spatial_merge_size", 2))
        image_token_id = _get(hf_config, "image_token_id", None)
        if image_token_id is None:
            image_token_id = _get(hf_config, "image_token_index", 151655)

        # Copy the projector fields from the top-level config into the vision
        # sub-config. The vision tower and the projector share one encoder graph.
        if isinstance(hf_vision, PretrainedConfig):
            vision_dict = hf_vision.to_dict()
        else:
            vision_dict = dict(hf_vision)
        if vision_dict.get("torch_dtype") is None and vision_dict.get("dtype") is None:
            vision_dict["dtype"] = _get(hf_config, "dtype", None) or _get(
                hf_config, "torch_dtype", None
            )
        if isinstance(vision_dict.get("dtype"), torch.dtype):
            vision_dict["torch_dtype"] = vision_dict.pop("dtype")
        vision_dict.update(
            spatial_merge_size=spatial_merge_size,
            out_hidden_size=text_config.hidden_size,
            projector_hidden_act=_get(hf_config, "projector_hidden_act", "gelu"),
            multimodal_projector_bias=bool(
                _get(hf_config, "multimodal_projector_bias", False)
            ),
            vision_feature_layer=_get(hf_config, "vision_feature_layer", -1),
            projector_rms_norm_eps=text_config.rms_norm_eps,
        )
        vision_config = LightOnOCRVisionConfig.from_hf_config(
            vision_dict, vision_neuron_config
        )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=int(image_token_id),
            spatial_merge_size=spatial_merge_size,
            tie_word_embeddings=tie_word_embeddings,
        )
