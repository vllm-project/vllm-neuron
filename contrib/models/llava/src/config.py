# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-1.5 config.

Nested multimodal config. The top-level LlavaConfig holds a LlavaTextConfig
(Llama decoder) and a LlavaVisionConfig (CLIP vision tower). The text config
holds the NeuronConfig of the decoder, and the vision config holds the
EncoderNeuronConfig of the vision tower.

The defaults are the values of llava-hf/llava-1.5-7b-hf. Its config.json is
sparse, so a field that is not in the file gets the default of the HF config
class. These defaults copy those values.

The config rejects what the implementation does not compute: a text decoder
other than Llama (``model_type`` "llama", SiLU, no bias, default RoPE), a
vision tower other than CLIP (``model_type`` "clip_vision_model",
``quick_gelu``), a feature-select strategy other than "default", a list of
feature layers, and a projector other than linear, GELU, linear with bias.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The sequence-packed attention kernel loads the bounds in tiles of this size.
# The vision encoder pads its sequence up to this alignment.
_ATTN_SEQ_ALIGN = 128

# The runner allocates the encoder cache in bf16, and the native kernels run in
# bf16. The model computes in bf16 and casts the fp16 checkpoint at load.
_COMPUTE_DTYPE = torch.bfloat16


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config from an HF sub-config.

    Keep only the fields of the target dataclass. A missing field gets the
    dataclass default. The compute dtype is always bf16.
    """
    if hf_sub_config is None:
        config_dict = {}
    elif isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    config_dict = hoist_rope_parameters(config_dict)
    field_names = {f.name for f in fields(cls)}
    filtered = {
        k: v for k, v in config_dict.items() if k in field_names and v is not None
    }
    filtered["torch_dtype"] = _COMPUTE_DTYPE

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config

    return cls(**filtered)


@dataclass
class LlavaTextConfig:
    """Llama text decoder config from the ``text_config`` of the HF config.

    The defaults are the LlamaConfig defaults that llava-1.5-7b uses.
    """

    attention_bias: bool = False
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 4096
    intermediate_size: int = 11008
    max_position_embeddings: int = 4096
    mlp_bias: bool = False
    model_type: str = "llama"
    num_attention_heads: int = 32
    num_hidden_layers: int = 32
    num_key_value_heads: int | None = None
    pad_token_id: int | None = None
    rms_norm_eps: float = 1e-05
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    vocab_size: int = 32064
    torch_dtype: torch.dtype = _COMPUTE_DTYPE

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.model_type != "llama":
            raise ValueError(
                f"text_config model_type {self.model_type!r} is not supported. "
                "This implementation has a Llama text decoder only. Use a "
                "checkpoint whose text_config has model_type 'llama'."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the LLaVA "
                "text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "The LLaVA text decoder has no attention bias and no MLP bias. "
                "Use a checkpoint with attention_bias=False and mlp_bias=False."
            )
        rope_type = (self.rope_scaling or {}).get(
            "rope_type", (self.rope_scaling or {}).get("type", "default")
        )
        if rope_type not in (None, "default"):
            raise ValueError(
                f"rope_scaling type {rope_type!r} is not supported for the LLaVA "
                "text decoder. Use a checkpoint with the default RoPE."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the ``text_config`` of the HF config."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class LlavaVisionConfig:
    """CLIP vision tower config from the ``vision_config`` of the HF config.

    The defaults are the CLIP ViT-L/14-336 values that llava-1.5-7b uses.
    ``vision_feature_layer`` and ``vision_feature_select_strategy`` come from
    the top level of the HF config.
    """

    hidden_act: str = "quick_gelu"
    hidden_size: int = 1024
    image_size: int = 336
    intermediate_size: int = 4096
    layer_norm_eps: float = 1e-05
    model_type: str = "clip_vision_model"
    num_attention_heads: int = 16
    num_channels: int = 3
    num_hidden_layers: int = 24
    patch_size: int = 14
    projection_dim: int = 768
    torch_dtype: torch.dtype = _COMPUTE_DTYPE

    # Top-level LLaVA fields. LlavaConfig.from_configs sets them.
    vision_feature_layer: int = -2
    vision_feature_select_strategy: str = "default"
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = True
    text_hidden_size: int = 4096

    neuron_config: EncoderNeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def num_positions(self) -> int:
        # One class token plus one token for each patch.
        return self.num_patches + 1

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def num_layers_used(self) -> int:
        """Return the number of encoder layers that the projector reads.

        ``vision_feature_layer`` indexes the HF ``hidden_states`` tuple, which
        holds the embedding output and then one entry for each layer.
        """
        num_states = self.num_hidden_layers + 1
        layer = self.vision_feature_layer
        index = layer if layer >= 0 else num_states + layer
        if not 0 < index < num_states:
            raise ValueError(
                f"vision_feature_layer {layer} is out of range for "
                f"{self.num_hidden_layers} layers."
            )
        return index

    def __post_init__(self):
        if self.model_type != "clip_vision_model":
            raise ValueError(
                f"vision_config model_type {self.model_type!r} is not supported. "
                "This implementation has a CLIP vision tower only. Use a "
                "checkpoint whose vision_config has model_type "
                "'clip_vision_model'."
            )
        if self.hidden_act != "quick_gelu":
            raise ValueError(
                f"Vision hidden_act {self.hidden_act!r} is not supported. "
                "Use a CLIP vision tower with hidden_act 'quick_gelu'."
            )
        if self.vision_feature_select_strategy != "default":
            raise ValueError(
                "vision_feature_select_strategy "
                f"{self.vision_feature_select_strategy!r} is not supported. "
                "Use 'default', which removes the class token."
            )
        if isinstance(self.vision_feature_layer, (list, tuple)):
            raise ValueError(
                "A list vision_feature_layer is not supported. Use one integer layer."
            )
        # Check that vision_feature_layer names a layer of the tower.
        _ = self.num_layers_used
        if self.projector_hidden_act != "gelu":
            raise ValueError(
                f"projector_hidden_act {self.projector_hidden_act!r} is not "
                "supported. Use 'gelu'."
            )
        if not self.multimodal_projector_bias:
            raise ValueError(
                "multimodal_projector_bias=False is not supported. Use a "
                "checkpoint with a projector bias."
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) is not a multiple of patch_size "
                f"({self.patch_size}). Use a CLIP tower with a whole patch grid."
            )
        if self.neuron_config is not None:
            block_size = self.neuron_config.encoder_attention_block_size
            # One cache block holds the features of one image.
            if block_size != self.num_patches:
                raise ValueError(
                    f"encoder_attention_block_size ({block_size}) is not equal to "
                    f"the image token count ({self.num_patches}). Set "
                    f"encoder_attention_block_size to {self.num_patches}."
                )

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None
    ):
        """Build the vision config from the ``vision_config`` of the HF config."""
        return _from_hf_sub_config(cls, hf_vision_config, neuron_config)


@dataclass
class LlavaConfig:
    """Top-level LLaVA config with the text and vision sub-configs."""

    text_config: LlavaTextConfig | None = None
    vision_config: LlavaVisionConfig | None = None
    image_token_id: int = 32000
    pad_token_id: int | None = 32001

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the nested config from an HF config.

        Args:
            hf_config: HuggingFace PretrainedConfig, a dict, a config.json path,
                or a checkpoint directory.
            text_neuron_config: NeuronConfig for the text decoder.
            encoder_neuron_config: EncoderNeuronConfig for the vision tower.

        Returns:
            The LlavaConfig.

        Example:
            >>> cfg = LlavaConfig.from_configs({"text_config": {}, "vision_config": {}})
            >>> cfg.text_config.hidden_size, cfg.vision_config.num_patches
            (4096, 576)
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

        text_config = LlavaTextConfig.from_hf_config(hf_text, text_neuron_config)

        vision_config = LlavaVisionConfig.from_hf_config(hf_vision, None)
        vision_config.vision_feature_layer = _get(hf_config, "vision_feature_layer", -2)
        vision_config.vision_feature_select_strategy = _get(
            hf_config, "vision_feature_select_strategy", "default"
        )
        vision_config.projector_hidden_act = _get(
            hf_config, "projector_hidden_act", "gelu"
        )
        vision_config.multimodal_projector_bias = _get(
            hf_config, "multimodal_projector_bias", True
        )
        vision_config.text_hidden_size = text_config.hidden_size
        vision_config.neuron_config = encoder_neuron_config
        # Run the checks again with the top-level fields and the neuron config.
        vision_config.__post_init__()

        # HF 4.x names the field image_token_index. HF 5.x names it
        # image_token_id.
        image_token_id = _get(hf_config, "image_token_id")
        if image_token_id is None:
            image_token_id = _get(hf_config, "image_token_index", 32000)

        tie = _get(hf_config, "tie_word_embeddings")
        if tie is not None:
            text_config.tie_word_embeddings = bool(tie)

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=image_token_id,
            pad_token_id=_get(hf_config, "pad_token_id", 32001),
        )
