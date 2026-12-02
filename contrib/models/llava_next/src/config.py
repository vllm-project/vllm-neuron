# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
LLaVA-NeXT Config
=================

Nested multimodal config. The top-level LlavaNextConfig holds a
LlavaNextTextConfig (Mistral decoder) and a LlavaNextVisionConfig (CLIP
vision tower). Each sub-config has its own neuron config.

The checkpoint ``text_config`` is sparse. The dataclass defaults hold the
Mistral-7B values, so a missing field gets the correct value.
"""

import json
import os
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The flash attention kernel reads the bounds with a stride of 128 tokens.
ATTN_SEQ_ALIGN = 128


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config dataclass from an HF sub-config.

    Keep only the fields that the dataclass defines. Ignore the checkpoint
    dtype: the Neuron model runs in bfloat16 (see ``torch_dtype`` below).
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    elif hf_sub_config is None:
        config_dict = {}
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    config_dict = hoist_rope_parameters(config_dict)
    field_names = {f.name for f in fields(cls)}
    filtered = {
        k: v
        for k, v in config_dict.items()
        if k in field_names and k != "torch_dtype" and v is not None
    }
    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class LlavaNextTextConfig:
    """Mistral text decoder config from ``text_config``.

    Defaults are the Mistral-7B-Instruct-v0.2 values of the
    llava-v1.6-mistral-7b checkpoint.
    """

    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-05
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    sliding_window: int | None = None
    tie_word_embeddings: bool = False
    vocab_size: int = 32064
    # The checkpoint stores float16. The Neuron model always runs in bfloat16.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The text MLP "
                "supports silu only."
            )
        if self.sliding_window is not None:
            raise ValueError(
                f"sliding_window={self.sliding_window} is not supported. The "
                "text attention supports full causal attention only."
            )
        if self.rope_scaling is not None:
            raise ValueError(
                f"rope_scaling={self.rope_scaling} is not supported. The text "
                "decoder supports default RoPE only."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF ``text_config``."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class LlavaNextVisionConfig:
    """CLIP vision tower config from ``vision_config``.

    Defaults are the CLIP ViT-L/14-336 values.
    """

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    num_channels: int = 3
    image_size: int = 336
    patch_size: int = 14
    hidden_act: str = "quick_gelu"
    layer_norm_eps: float = 1e-05
    torch_dtype: torch.dtype = torch.bfloat16

    # Filled from the top-level config by LlavaNextConfig.from_configs.
    vision_feature_layer: int = -2
    projector_hidden_act: str = "gelu"
    text_hidden_size: int = 4096
    image_grid_pinpoints: list = field(
        default_factory=lambda: [
            [336, 672],
            [672, 336],
            [672, 672],
            [1008, 336],
            [336, 1008],
        ]
    )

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
    def seq_len(self) -> int:
        # The class token and one token per patch.
        return self.num_patches + 1

    @property
    def num_layers_used(self) -> int:
        """Return the number of encoder layers that the feature layer uses.

        HF takes ``hidden_states[vision_feature_layer]``. Index 0 is the
        embedding output, so index -2 is the output of layer N-2 (0-based).
        The layers after it do not change the features. vLLM also drops them.
        """
        layer = self.vision_feature_layer
        if layer < 0:
            layer = self.num_hidden_layers + 1 + layer
        return layer

    def __post_init__(self):
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be a multiple of "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.hidden_act != "quick_gelu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The vision "
                "MLP supports quick_gelu only."
            )
        if self.projector_hidden_act != "gelu":
            raise ValueError(
                f"projector_hidden_act {self.projector_hidden_act!r} is not "
                "supported. The projector supports gelu only."
            )
        if isinstance(self.vision_feature_layer, (list, tuple)):
            raise ValueError(
                "A list of vision feature layers is not supported. Set one "
                "integer vision_feature_layer."
            )
        if not 1 <= self.num_layers_used <= self.num_hidden_layers:
            raise ValueError(
                f"vision_feature_layer {self.vision_feature_layer} is out of "
                f"range for {self.num_hidden_layers} layers."
            )
        if self.neuron_config is not None:
            block_size = self.neuron_config.encoder_attention_block_size
            expected = crop_block_size(self.seq_len)
            if block_size != expected:
                raise ValueError(
                    f"encoder_attention_block_size ({block_size}) must be "
                    f"{expected}. One attention block holds one image crop of "
                    f"{self.seq_len} tokens, padded to a multiple of "
                    f"{ATTN_SEQ_ALIGN}."
                )

    @classmethod
    def from_hf_config(
        cls, hf_vision_config, neuron_config: EncoderNeuronConfig = None, **extra
    ):
        """Build the vision config from the HF ``vision_config``."""
        config = _from_hf_sub_config(cls, hf_vision_config, None)
        for key, value in extra.items():
            setattr(config, key, value)
        config.neuron_config = neuron_config
        config.__post_init__()
        return config


def crop_block_size(seq_len: int = 577) -> int:
    """Return the attention block size for one crop of ``seq_len`` tokens.

    Example:
        >>> crop_block_size(577)
        640
    """
    return -(-seq_len // ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN


@dataclass
class LlavaNextConfig:
    """Top-level LLaVA-NeXT config with the text and vision sub-configs."""

    text_config: LlavaNextTextConfig | None = None
    vision_config: LlavaNextVisionConfig | None = None
    image_token_index: int = 32000
    vision_feature_select_strategy: str = "default"

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        vision_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the nested config from an HF config.

        Args:
            hf_config: HF LlavaNextConfig, a dict, a config.json path, or a
                checkpoint directory.
            text_neuron_config: Neuron config of the text decoder.
            vision_neuron_config: Neuron config of the vision encoder.
        """
        if isinstance(hf_config, (str, bytes)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        strategy = _get(hf_config, "vision_feature_select_strategy", "default")
        if strategy != "default":
            raise ValueError(
                f"vision_feature_select_strategy {strategy!r} is not supported. "
                "Use 'default', which drops the class token."
            )
        if not _get(hf_config, "use_image_newline_parameter", True):
            raise ValueError(
                "use_image_newline_parameter=False is not supported. The "
                "anyres merge needs the image_newline parameter."
            )

        text_config = LlavaNextTextConfig.from_hf_config(
            _get(hf_config, "text_config"), text_neuron_config
        )
        # The top-level vocab_size can differ from a stale text_config value.
        top_vocab = _get(hf_config, "vocab_size")
        if top_vocab is not None:
            text_config.vocab_size = top_vocab

        pinpoints = _get(hf_config, "image_grid_pinpoints")
        vision_config = LlavaNextVisionConfig.from_hf_config(
            _get(hf_config, "vision_config"),
            vision_neuron_config,
            vision_feature_layer=_get(hf_config, "vision_feature_layer", -2),
            projector_hidden_act=_get(hf_config, "projector_hidden_act", "gelu"),
            text_hidden_size=text_config.hidden_size,
            image_grid_pinpoints=[list(p) for p in pinpoints]
            if pinpoints
            else LlavaNextVisionConfig().image_grid_pinpoints,
        )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_index=_get(hf_config, "image_token_index", 32000),
            vision_feature_select_strategy=strategy,
        )
