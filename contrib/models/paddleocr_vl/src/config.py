# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PaddleOCR-VL config.

A nested multimodal config. The top-level ``PaddleOCRVLConfig`` holds a
``PaddleOCRVLTextConfig`` (the ERNIE-4.5 style text decoder) and a
``PaddleOCRVLVisionConfig`` (the SigLIP-style NaViT vision encoder). Each
sub-config carries its own Neuron config.

The checkpoint ``config.json`` is flat: the text fields are at the top level,
and only ``vision_config`` is nested. The transformers config class nests the
text fields under ``text_config``. ``PaddleOCRVLConfig.from_configs`` accepts
both forms.
"""

import json
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The M-RoPE sections of the checkpoint: temporal, height and width.
DEFAULT_MROPE_SECTION = [16, 24, 24]


def _config_to_dict(cfg) -> dict:
    """Return a plain dict for a ``PretrainedConfig`` or a dict."""
    if cfg is None:
        return {}
    if isinstance(cfg, PretrainedConfig):
        out = cfg.to_dict()
        dtype = getattr(cfg, "torch_dtype", None)
        if dtype is not None:
            out["torch_dtype"] = dtype
        return out
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError(f"Unsupported config type: {type(cfg)}")


def _from_hf_sub_config(cls, config_dict: dict, neuron_config=None):
    """Build one sub-config dataclass from an HF config dict.

    Adapted from ``_from_hf_sub_config`` in
    ``vllm_neuron/model/qwen3_vl/config.py``. The function keeps the keys that
    are fields of ``cls``, reads ``dtype`` as ``torch_dtype``, turns a dtype
    string into a ``torch.dtype``, and attaches the Neuron config.
    """
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}
    if (
        "torch_dtype" not in filtered
        and "dtype" in config_dict
        and "torch_dtype" in field_names
    ):
        filtered["torch_dtype"] = config_dict["dtype"]
    if "torch_dtype" in filtered and isinstance(filtered["torch_dtype"], str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


def resolve_rope_parameters(text_dict: dict) -> dict:
    """Return one ``rope_parameters`` dict from the two config layouts.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. The
    checkpoint ``config.json`` keeps ``rope_theta`` at the top level and the
    M-RoPE sections in ``rope_scaling``. Keys of ``rope_parameters`` win.

    Example:
        >>> resolve_rope_parameters(
        ...     {"rope_theta": 500000, "rope_scaling": {"mrope_section": [16, 24, 24]}}
        ... )["mrope_section"]
        [16, 24, 24]
    """
    rope = dict(text_dict.get("rope_parameters") or {})
    for key, value in (text_dict.get("rope_scaling") or {}).items():
        rope.setdefault(key, value)
    if "rope_theta" not in rope:
        rope["rope_theta"] = text_dict.get("rope_theta", 500000.0)
    # Older configs name the RoPE type ``type``.
    if "rope_type" not in rope and "type" in rope:
        rope["rope_type"] = rope["type"]
    rope.setdefault("rope_type", "default")
    rope.setdefault("mrope_section", list(DEFAULT_MROPE_SECTION))
    return rope


@dataclass
class PaddleOCRVLTextConfig:
    """Text decoder config. The defaults are the PaddleOCR-VL-1.6 values."""

    head_dim: int = 128
    hidden_act: str = "silu"
    hidden_size: int = 1024
    intermediate_size: int = 3072
    max_position_embeddings: int = 131072
    num_attention_heads: int = 16
    num_hidden_layers: int = 18
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {
            "rope_type": "default",
            "rope_theta": 500000.0,
            "mrope_section": list(DEFAULT_MROPE_SECTION),
        }
    )
    torch_dtype: torch.dtype = torch.bfloat16
    use_bias: bool = False
    vocab_size: int = 103424

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.use_bias:
            raise ValueError(
                "The PaddleOCR-VL text config has use_bias=True. This model "
                "implements projections without bias only. Use a checkpoint "
                "with use_bias=false."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"The PaddleOCR-VL text hidden_act is {self.hidden_act!r}. This "
                "model implements 'silu' only."
            )
        rope_type = self.rope_parameters.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"The PaddleOCR-VL text RoPE type is {rope_type!r}. This model "
                "implements the 'default' M-RoPE only. Remove the RoPE scaling "
                "from the config."
            )
        section = list(self.rope_parameters.get("mrope_section") or [])
        if len(section) != 3 or sum(section) != self.head_dim // 2:
            raise ValueError(
                f"mrope_section {section} must have 3 entries that sum to "
                f"head_dim / 2 ({self.head_dim // 2})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from a text sub-config or a flat config dict."""
        text_dict = _config_to_dict(hf_text_config)
        text_dict["rope_parameters"] = resolve_rope_parameters(text_dict)
        return _from_hf_sub_config(cls, text_dict, neuron_config)


@dataclass
class PaddleOCRVLVisionConfig:
    """Vision encoder config. The defaults are the PaddleOCR-VL-1.6 values."""

    hidden_act: str = "gelu_pytorch_tanh"
    hidden_size: int = 1152
    image_size: int = 384
    intermediate_size: int = 4304
    layer_norm_eps: float = 1e-6
    num_attention_heads: int = 16
    num_channels: int = 3
    num_hidden_layers: int = 27
    patch_size: int = 14
    spatial_merge_size: int = 2
    #: The text hidden size. The projector output has this width.
    out_hidden_size: int = 1024
    rope_theta: float = 10000.0
    #: The epsilon of the projector LayerNorm (``mlp_AR.pre_norm``).
    projector_layer_norm_eps: float = 1e-5

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(
                f"The PaddleOCR-VL vision hidden_act is {self.hidden_act!r}. "
                "This model implements 'gelu_pytorch_tanh' only."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"The vision hidden_size ({self.hidden_size}) must be a multiple "
                f"of num_attention_heads ({self.num_attention_heads})."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_grid_per_side(self) -> int:
        """The side of the learned position grid (27 for 384 / 14)."""
        return self.image_size // self.patch_size

    @property
    def patch_dim(self) -> int:
        """The values of one patch. Images use a temporal patch size of 1."""
        return self.num_channels * self.patch_size * self.patch_size

    @classmethod
    def from_hf_config(
        cls,
        hf_vision_config,
        neuron_config: EncoderNeuronConfig = None,
        out_hidden_size: int | None = None,
    ):
        """Build the vision config from the ``vision_config`` sub-object."""
        vision_dict = _config_to_dict(hf_vision_config)
        if out_hidden_size is not None:
            vision_dict["out_hidden_size"] = out_hidden_size
        rope = vision_dict.get("rope_parameters") or {}
        if "rope_theta" in rope:
            vision_dict["rope_theta"] = rope["rope_theta"]
        return _from_hf_sub_config(cls, vision_dict, neuron_config)


@dataclass
class PaddleOCRVLConfig:
    """Top-level multimodal config with the text and vision sub-configs."""

    text_config: PaddleOCRVLTextConfig | None = None
    vision_config: PaddleOCRVLVisionConfig | None = None

    image_token_id: int = 100295
    video_token_id: int = 101307
    vision_end_token_id: int = 101306
    vision_start_token_id: int = 101305

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the nested config from a HuggingFace config.

        Args:
            hf_config: A nested ``PretrainedConfig`` (transformers), a flat
                ``PretrainedConfig``, a dict, or the path of ``config.json``.
            text_neuron_config: The Neuron config of the text decoder.
            encoder_neuron_config: The Neuron config of the vision encoder.

        Returns:
            The ``PaddleOCRVLConfig``.

        Example:
            >>> cfg = PaddleOCRVLConfig.from_configs("/path/to/config.json")
            >>> cfg.text_config.num_hidden_layers
            18
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
        else:
            top_level = _config_to_dict(hf_config)

        nested_text = getattr(hf_config, "text_config", None)
        if nested_text is None and isinstance(top_level.get("text_config"), dict):
            nested_text = top_level["text_config"]
        if nested_text is not None:
            hf_text = _config_to_dict(nested_text)
        else:
            # Flat checkpoint config: the text fields are at the top level.
            hf_text = {k: v for k, v in top_level.items() if k != "vision_config"}

        hf_vision = getattr(hf_config, "vision_config", None)
        if hf_vision is None:
            hf_vision = top_level.get("vision_config")
        if hf_vision is None:
            raise ValueError(
                "The PaddleOCR-VL config has no vision_config. Use the "
                "config.json of the checkpoint."
            )

        # The LM head is not set here. The checkpoint has a separate
        # lm_head.weight, and the model reads it when it is in the checkpoint
        # (see model.load_weights), whatever tie_word_embeddings says: the
        # transformers config class turns the tie on for this checkpoint.

        text_config = PaddleOCRVLTextConfig.from_hf_config(hf_text, text_neuron_config)
        vision_config = PaddleOCRVLVisionConfig.from_hf_config(
            hf_vision,
            encoder_neuron_config,
            out_hidden_size=text_config.hidden_size,
        )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=top_level.get("image_token_id", 100295),
            video_token_id=top_level.get("video_token_id", 101307),
            vision_end_token_id=top_level.get("vision_end_token_id", 101306),
            vision_start_token_id=top_level.get("vision_start_token_id", 101305),
        )


def check_tensor_parallel_size(text_config: PaddleOCRVLTextConfig, world_size: int):
    """Reject a TP size that the text decoder cannot shard.

    The Q heads, the KV heads (or their replicas), the MLP width and the
    vocabulary must divide over the TP ranks, and the fused decode kernel needs
    an even number of Q heads on each rank. For PaddleOCR-VL-1.6 (16 Q heads,
    2 KV heads) the sizes 1, 2, 4 and 8 pass.

    Raises:
        ValueError: If ``world_size`` does not shard the text decoder.

    Example:
        >>> check_tensor_parallel_size(PaddleOCRVLTextConfig(), 8)
    """
    heads = text_config.num_attention_heads
    kv_heads = text_config.num_key_value_heads
    reasons = []
    if heads % world_size or (heads // world_size) % 2:
        reasons.append(f"the {heads} Q heads give no even head count per rank")
    if kv_heads % world_size and world_size % kv_heads:
        reasons.append(f"the {kv_heads} KV heads neither divide nor replicate")
    if text_config.intermediate_size % world_size:
        reasons.append(f"the MLP width {text_config.intermediate_size} does not divide")
    if text_config.vocab_size % world_size:
        reasons.append(f"the vocabulary of {text_config.vocab_size} does not divide")
    if reasons:
        raise ValueError(
            f"PaddleOCR-VL cannot run at tensor_parallel_size={world_size}: "
            + "; ".join(reasons)
            + "."
        )
