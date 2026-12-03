# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Configs of the OpenVLA model (``OpenVLAForActionPrediction``).

OpenVLA is a Prismatic vision-language model: a fused DINOv2 + SigLIP vision
backbone, an MLP projector and a Llama-2 language model. ``config.json`` names
the two vision towers by their timm model ids, and its ``text_config`` keeps
only four fields (``model_type``, ``pad_token_id``, ``torch_dtype`` and
``vocab_size``). Every other text field takes the transformers ``LlamaConfig``
default, which is the Llama-2-7B geometry.

* :class:`OpenVLATextConfig` holds the Llama-2 decoder geometry.
* :class:`OpenVLAVisionConfig` holds the geometry of the two towers and the
  projector. ``from_configs`` maps the timm model ids of the checkpoint to that
  geometry, and refuses every other backbone.
* :class:`OpenVLAConfig` holds both, plus the image token id.

<-- MODEL-SPECIFIC: all values in this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The transformers ``LlamaConfig`` defaults (the Llama-2-7B geometry). The
# OpenVLA ``text_config`` does not store these values.
LLAMA2_DEFAULTS: dict[str, Any] = {
    "vocab_size": 32000,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
}

#: The image placeholder id of the processor (``image_token_index``).
DEFAULT_IMAGE_TOKEN_ID = 32000


def cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    """Read a field from a config object or a dict. ``None`` gives the default.

    Example:
        >>> cfg_get({"a": None}, "a", 3)
        3
    """
    if cfg is None:
        return default
    value = (
        cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default)
    )
    return default if value is None else value


def _rope_theta(text_config: Any) -> float:
    """Return the RoPE theta. Refuse every RoPE type except the default one.

    transformers 5 folds ``rope_theta`` into a ``rope_parameters`` dict, and it
    can also give a ``rope_scaling`` dict with the type ``"default"``.
    """
    rope_parameters = dict(cfg_get(text_config, "rope_parameters", None) or {})
    rope_scaling = dict(cfg_get(text_config, "rope_scaling", None) or {})
    for rope in (rope_parameters, rope_scaling):
        rope_type = rope.get("rope_type", rope.get("type"))
        if rope_type not in (None, "default"):
            raise NotImplementedError(
                f"The OpenVLA text_config has the RoPE type {rope_type!r} "
                f"({rope}). This model supports only the default RoPE. Use the "
                "original config.json."
            )
    theta = rope_parameters.get("rope_theta", rope_scaling.get("rope_theta"))
    if theta is None:
        theta = cfg_get(text_config, "rope_theta", LLAMA2_DEFAULTS["rope_theta"])
    return float(theta)


@dataclass
class OpenVLATextConfig:
    """The Llama-2 language model of OpenVLA.

    The defaults are the ``openvla/openvla-7b`` values. ``vocab_size`` 32064 is
    the Llama-2 vocabulary of 32000 tokens plus the ``<PAD>`` token, padded to
    a multiple of 64.
    """

    vocab_size: int = 32064
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_configs(
        cls, hf_config: Any, neuron_config: NeuronConfig | None = None
    ) -> "OpenVLATextConfig":
        """Build the text config from the OpenVLA config.

        Args:
            hf_config: The OpenVLA config (vLLM's ``OpenVLAConfig`` or the
                ``config.json`` dict). Its ``text_config`` is a transformers
                ``LlamaConfig`` or a dict.
            neuron_config: The text ``NeuronConfig``.

        Raises:
            ValueError: The config has no ``text_config``, or is quantized.
            NotImplementedError: The text model is not a plain Llama-2 decoder
                (another RoPE type, another activation, biases or tied
                embeddings).

        Example:
            >>> cfg = OpenVLATextConfig.from_configs(
            ...     {"text_config": {"vocab_size": 32064}})
            >>> (cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps)
            (32, 128, 1e-06)
        """
        tc = cfg_get(hf_config, "text_config", None)
        if tc is None:
            raise ValueError(
                "The OpenVLA config has no text_config. Use the original "
                "config.json of the checkpoint."
            )
        for cfg in (hf_config, tc):
            if cfg_get(cfg, "quantization_config", None):
                raise ValueError(
                    "OpenVLA on Neuron does not support quantized checkpoints. "
                    "The config has a quantization_config. Use the original "
                    "BF16 checkpoint."
                )
        d = LLAMA2_DEFAULTS
        act = cfg_get(tc, "hidden_act", d["hidden_act"])
        if act != "silu":
            raise NotImplementedError(
                f"The OpenVLA text_config has hidden_act {act!r}. This model "
                "supports only silu."
            )
        for flag in ("attention_bias", "mlp_bias"):
            if cfg_get(tc, flag, False):
                raise NotImplementedError(
                    f"The OpenVLA text_config sets {flag}. This model supports "
                    "a text model without biases."
                )
        if cfg_get(tc, "tie_word_embeddings", d["tie_word_embeddings"]):
            raise NotImplementedError(
                "The OpenVLA text_config ties the word embeddings. This model "
                "loads a separate language_model.lm_head.weight."
            )
        hidden = int(cfg_get(tc, "hidden_size", d["hidden_size"]))
        heads = int(cfg_get(tc, "num_attention_heads", d["num_attention_heads"]))
        head_dim = int(cfg_get(tc, "head_dim", hidden // heads))
        if head_dim * heads != hidden:
            raise NotImplementedError(
                f"The OpenVLA text_config has head_dim {head_dim} and {heads} "
                f"heads for hidden_size {hidden}. This model needs "
                "head_dim * num_attention_heads == hidden_size."
            )
        return cls(
            vocab_size=int(cfg_get(tc, "vocab_size", d["vocab_size"])),
            hidden_size=hidden,
            intermediate_size=int(
                cfg_get(tc, "intermediate_size", d["intermediate_size"])
            ),
            num_hidden_layers=int(
                cfg_get(tc, "num_hidden_layers", d["num_hidden_layers"])
            ),
            num_attention_heads=heads,
            num_key_value_heads=int(cfg_get(tc, "num_key_value_heads", heads)),
            head_dim=head_dim,
            max_position_embeddings=int(
                cfg_get(tc, "max_position_embeddings", d["max_position_embeddings"])
            ),
            rms_norm_eps=float(cfg_get(tc, "rms_norm_eps", d["rms_norm_eps"])),
            rope_theta=_rope_theta(tc),
            # The model serves BF16, the dtype of the checkpoint.
            torch_dtype=torch.bfloat16,
            neuron_config=neuron_config,
        )


@dataclass
class OpenVLAVisionTowerConfig:
    """One timm ViT tower of the fused backbone.

    Args:
        hidden_size: The tower width.
        num_heads: The attention heads.
        intermediate_size: The MLP width.
        depth: The block count of the checkpoint tower. Prismatic reads the
            output of block ``depth - 2``, so the model builds ``depth - 1``
            blocks.
        num_register_tokens: The register tokens. A tower with register tokens
            also has one class token; a tower without them has no prefix token.
        layer_scale: True when the blocks scale each branch (DINOv2).
        checkpoint_prefix: The prefix of the tower in the checkpoint.
    """

    hidden_size: int
    num_heads: int
    intermediate_size: int
    depth: int
    num_register_tokens: int
    layer_scale: bool
    checkpoint_prefix: str

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_used_blocks(self) -> int:
        return self.depth - 1

    @property
    def num_prefix_tokens(self) -> int:
        return 1 + self.num_register_tokens if self.num_register_tokens else 0


#: The DINOv2 ViT-L/14 tower with 4 register tokens and LayerScale.
DINOV2_TOWER = OpenVLAVisionTowerConfig(
    hidden_size=1024,
    num_heads=16,
    intermediate_size=4096,
    depth=24,
    num_register_tokens=4,
    layer_scale=True,
    checkpoint_prefix="vision_backbone.featurizer",
)
#: The SigLIP So400m/14 tower, with no class token.
SIGLIP_TOWER = OpenVLAVisionTowerConfig(
    hidden_size=1152,
    num_heads=16,
    intermediate_size=4304,
    depth=27,
    num_register_tokens=0,
    layer_scale=False,
    checkpoint_prefix="vision_backbone.fused_featurizer",
)
#: The timm model ids of the fused backbone that this model implements.
SUPPORTED_TIMM_MODEL_IDS = (
    "vit_large_patch14_reg4_dinov2.lvd142m",
    "vit_so400m_patch14_siglip_224",
)
SUPPORTED_IMAGE_SIZES = (224, 224)


@dataclass
class OpenVLAVisionConfig:
    """The fused vision backbone and the projector.

    Both towers see the same image. Each tower embeds ``patch_size`` patches,
    so an image gives ``(image_size // patch_size) ** 2`` image tokens (256).
    The projector maps the concatenated features (1024 + 1152 = 2176) through
    ``2176 -> 8704 -> text_hidden_size -> text_hidden_size``.
    """

    text_hidden_size: int = 4096
    image_size: int = 224
    patch_size: int = 14
    featurizer: OpenVLAVisionTowerConfig = field(default_factory=lambda: DINOV2_TOWER)
    fused_featurizer: OpenVLAVisionTowerConfig = field(
        default_factory=lambda: SIGLIP_TOWER
    )
    layer_norm_eps: float = 1e-6
    projector_checkpoint_prefix: str = "projector"
    neuron_config: EncoderNeuronConfig | None = None

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        """The image tokens of one image (256)."""
        return self.grid_size**2

    @property
    def patch_dim(self) -> int:
        """The values of one RGB patch (3 * 14 * 14 = 588)."""
        return 3 * self.patch_size * self.patch_size

    @property
    def fused_patch_dim(self) -> int:
        """The values of one patch of the 6-channel input: both towers."""
        return 2 * self.patch_dim

    @property
    def vision_dim(self) -> int:
        """The width of the concatenated tower features (2176)."""
        return self.featurizer.hidden_size + self.fused_featurizer.hidden_size

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_hidden_size: int,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "OpenVLAVisionConfig":
        """Map the backbone of the OpenVLA config to its geometry.

        Raises:
            NotImplementedError: The config does not use the fused
                ``dinosiglip-vit-so-224px`` backbone at 224 x 224 with the
                default exact GELU.

        Example:
            >>> cfg = OpenVLAVisionConfig.from_configs(
            ...     {"use_fused_vision_backbone": True,
            ...      "timm_model_ids": list(SUPPORTED_TIMM_MODEL_IDS),
            ...      "image_sizes": [224, 224]}, 4096)
            >>> (cfg.num_patches, cfg.vision_dim)
            (256, 2176)
        """
        if not cfg_get(hf_config, "use_fused_vision_backbone", False):
            raise NotImplementedError(
                "The OpenVLA config does not use the fused vision backbone. This "
                "model supports only the fused DINOv2 + SigLIP backbone."
            )
        timm_ids = tuple(cfg_get(hf_config, "timm_model_ids", ()) or ())
        if timm_ids != SUPPORTED_TIMM_MODEL_IDS:
            raise NotImplementedError(
                f"The OpenVLA timm_model_ids are {timm_ids}. This model supports "
                f"only {SUPPORTED_TIMM_MODEL_IDS}."
            )
        image_sizes = tuple(cfg_get(hf_config, "image_sizes", ()) or ())
        if image_sizes != SUPPORTED_IMAGE_SIZES:
            raise NotImplementedError(
                f"The OpenVLA image_sizes are {image_sizes}. This model supports "
                f"only {SUPPORTED_IMAGE_SIZES}."
            )
        act_layers = tuple(cfg_get(hf_config, "timm_override_act_layers", ()) or ())
        if any(a is not None for a in act_layers):
            raise NotImplementedError(
                f"The OpenVLA timm_override_act_layers are {act_layers}. This "
                "model supports only the default exact GELU."
            )
        return cls(
            text_hidden_size=text_hidden_size,
            image_size=image_sizes[0],
            neuron_config=encoder_neuron_config,
        )


@dataclass
class OpenVLAConfig:
    """The text config, the vision config and the image token id."""

    text_config: OpenVLATextConfig
    vision_config: OpenVLAVisionConfig
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "OpenVLAConfig":
        """Build the model config from the OpenVLA config and the Neuron configs."""
        text_config = OpenVLATextConfig.from_configs(hf_config, text_neuron_config)
        vision_config = OpenVLAVisionConfig.from_configs(
            hf_config, text_config.hidden_size, encoder_neuron_config
        )
        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=int(
                cfg_get(hf_config, "image_token_index", DEFAULT_IMAGE_TOKEN_ID)
            ),
        )
