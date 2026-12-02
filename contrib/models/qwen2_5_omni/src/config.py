# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Qwen2.5-Omni thinker text decoder.

The HF checkpoint nests the text decoder config under
``thinker_config.text_config``. This folder implements the thinker text
decoder and the thinker ``lm_head`` only. The vision encoder, the audio
encoder, the talker and the token2wav stages are not implemented.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        dtype = getattr(obj, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def select_text_config(hf_config):
    """Return the text decoder sub-config of a top, thinker or text config."""
    thinker = _get(hf_config, "thinker_config")
    if thinker is not None:
        hf_config = thinker
    text = _get(hf_config, "text_config")
    if text is not None:
        return text
    # A flat config already holds the text decoder fields.
    return hf_config


def rope_type_of(config_dict: dict) -> str | None:
    """Return the RoPE type of a text config dict, or None when it has none.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. Older
    configs use ``rope_scaling``, with the key ``rope_type`` or ``type``.
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
            if rope_type is not None:
                return rope_type
    return None


@dataclass
class Qwen2_5OmniTextConfig:
    """Thinker text decoder config.

    Fields match the HuggingFace ``Qwen2_5OmniTextConfig``. Defaults are those
    of the Qwen2.5-Omni-7B checkpoint.
    """

    hidden_act: str = "silu"
    hidden_size: int = 3584
    intermediate_size: int = 18944
    max_position_embeddings: int = 32768
    model_type: str = "qwen2_5_omni_text"
    num_attention_heads: int = 28
    num_hidden_layers: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = None
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    vocab_size: int = 152064
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the "
                "Qwen2.5-Omni thinker. Use a checkpoint with hidden_act 'silu'."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported for the Qwen2.5-Omni "
                "thinker. This model loads the separate thinker.lm_head.weight "
                "tensor."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for the Qwen2.5-Omni "
                "thinker. This model implements full attention only."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Qwen2_5OmniTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level Qwen2.5-Omni config, the thinker config,
                the text config, a dict of one of them, or a checkpoint path.
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), or a RoPE type other than
                ``default``.
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        text_dict = _to_dict(select_text_config(hf_config))
        rope_type = rope_type_of(text_dict)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for the Qwen2.5-Omni "
                "thinker. Use a checkpoint with the default RoPE."
            )

        config_dict = hoist_rope_parameters(text_dict)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "dtype". A null dtype keeps the bfloat16 default.
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in ("tie_word_embeddings", "use_sliding_window", "head_dim"):
            if filtered.get(key) is None:
                filtered.pop(key, None)

        # The text config carries M-RoPE sections. For text input the three
        # sections (time, height, width) get the same position, so M-RoPE is
        # equal to 1D RoPE with rope_theta. The sections are not needed.
        filtered["rope_scaling"] = None

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
