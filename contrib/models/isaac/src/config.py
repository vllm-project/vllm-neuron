# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Isaac text decoder.

The Isaac checkpoint holds a SigLIP2 vision tower, a pixel-shuffle projector
and a dense Qwen3 text decoder. vLLM's ``IsaacConfig`` nests the text decoder
config under ``text_config`` (a ``Qwen3Config``). This folder implements the
text decoder and the ``lm_head`` only.

The checkpoint stores FP32 weights. The model computes in BF16, so the config
always sets ``torch_dtype`` to BF16.

The text decoder uses M-RoPE. A text token has the same position on the
temporal, height and width axes, so for text input M-RoPE is equal to 1D RoPE
with the same ``rope_theta``, and the M-RoPE keys of the config
(``mrope_section``, ``mrope_interleaved``) do not change the result.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The dtype of the computation. The checkpoint weights are FP32.
ISAAC_COMPUTE_DTYPE = torch.bfloat16

#: RoPE keys that only place the image tokens. For a text token they have no
#: effect.
_MROPE_KEYS = ("mrope_section", "mrope_interleaved")


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    if isinstance(obj, PretrainedConfig):
        return obj.to_dict()
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def select_text_config(hf_config):
    """Return the text decoder sub-config of a top-level or a text config."""
    text = _get(hf_config, "text_config")
    if text is not None:
        return text
    # A flat config already holds the text decoder fields.
    return hf_config


def rope_settings(config_dict: dict) -> dict:
    """Return the RoPE settings of a text config dict, without the M-RoPE keys.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. Older
    configs use ``rope_scaling`` (the Isaac checkpoint writes
    ``{"rope_type": "default", "mrope_section": null, ...}`` there) and a
    top-level ``rope_theta``.

    Example:
        >>> rope_settings({"rope_parameters": {"rope_type": "default",
        ...     "rope_theta": 1e6, "mrope_section": [32, 16, 16]}})
        {'rope_type': 'default', 'rope_theta': 1000000.0}
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict) and rope:
            settings = {k: v for k, v in rope.items() if k not in _MROPE_KEYS}
            if "type" in settings and "rope_type" not in settings:
                settings["rope_type"] = settings.pop("type")
            return settings
    return {}


@dataclass
class IsaacTextConfig:
    """Text decoder config.

    Fields match the HuggingFace ``Qwen3Config``. Defaults are those of the
    Isaac-0.2-2B-Preview checkpoint.
    """

    attention_bias: bool = False
    head_dim: int | None = 128
    hidden_act: str = "silu"
    hidden_size: int = 2048
    intermediate_size: int = 6144
    max_position_embeddings: int = 40960
    model_type: str = "qwen3"
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    sliding_window: int | None = None
    vocab_size: int = 151936
    torch_dtype: torch.dtype = ISAAC_COMPUTE_DTYPE

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.model_type != "qwen3":
            raise ValueError(
                f"The Isaac text model type is {self.model_type!r}. Only 'qwen3' "
                "is supported."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the Isaac "
                "text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported for the Isaac text decoder. "
                "This model has no bias on Q, K, V and O."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported for the Isaac text "
                "decoder. This model loads the separate lm_head.weight tensor."
            )
        if self.use_sliding_window or self.sliding_window is not None:
            raise ValueError(
                "A sliding window is not supported for the Isaac text decoder. "
                "This model implements full attention only."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.torch_dtype != ISAAC_COMPUTE_DTYPE:
            raise ValueError(
                f"torch_dtype {self.torch_dtype} is not supported for the Isaac "
                "text decoder. The model computes in torch.bfloat16."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "IsaacTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level Isaac config, its text config, a dict of
                one of them, or a checkpoint path.
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), a RoPE type other than
                ``default``, or no ``rope_theta``.

        Example:
            >>> cfg = IsaacTextConfig.from_configs("/path/to/Isaac-0.2-2B-Preview")  # doctest: +SKIP
            >>> cfg.num_hidden_layers  # doctest: +SKIP
            28
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        text_dict = _to_dict(select_text_config(hf_config))
        rope = rope_settings(text_dict)
        rope_type = rope.get("rope_type", "default")
        unsupported = sorted(set(rope) - {"rope_type", "rope_theta"})
        if rope_type != "default" or unsupported:
            raise ValueError(
                f"RoPE settings {rope} are not supported for the Isaac text "
                "decoder. Use a checkpoint with the default, unscaled RoPE."
            )

        config_dict = hoist_rope_parameters(text_dict)
        if config_dict.get("rope_theta") is None:
            config_dict["rope_theta"] = rope.get("rope_theta")
        if config_dict.get("rope_theta") is None:
            raise ValueError(
                "The Isaac text config has no rope_theta. Add rope_theta to the "
                "text_config of the checkpoint."
            )

        field_names = {f.name for f in fields(cls)}
        filtered = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in ("torch_dtype", "neuron_config")
        }
        for key in (
            "tie_word_embeddings",
            "use_sliding_window",
            "attention_bias",
            "head_dim",
        ):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        filtered["rope_theta"] = float(filtered["rope_theta"])
        # The checkpoint stores FP32 weights. The model computes in BF16.
        filtered["torch_dtype"] = ISAAC_COMPUTE_DTYPE

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
