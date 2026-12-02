# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.6V text decoder config
============================

<-- MODEL-SPECIFIC: All fields in this config are GLM-4.6V-specific.

``Glm4vForConditionalGeneration`` (for example ``zai-org/GLM-4.6V-Flash``) has a
vision tower and a dense GQA text decoder. This folder implements the text
decoder only. Its fields come from the ``text_config`` object of the
HuggingFace config. ``tie_word_embeddings`` comes from the top level, where
the checkpoint keeps it. The vision config is not read.

The text decoder differs from Llama in these ways:

- Q, K and V projections have a bias. The output projection has no bias.
- Each decoder layer has four RMSNorms ("sandwich" norms): the extra two
  normalize the attention output and the MLP output before each residual add.
- RoPE rotates only the first ``head_dim * partial_rotary_factor`` dimensions
  of each head, in interleaved pairs (2i, 2i+1).
- The RoPE is M-RoPE with three position axes (``mrope_section``). For text
  input the three axes have the same position, so M-RoPE is the 1D RoPE.
- The checkpoint stores the gate and up projections as one fused tensor
  (``mlp.gate_up_proj.weight``, gate rows first).
"""

import json
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _to_dict(config: Any) -> dict:
    """Return a plain dict for a config object or a dict."""
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "to_dict"):
        config_dict = config.to_dict()
        dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    raise TypeError(f"Config type {type(config)} is not supported.")


def split_hf_config(hf_config: Any) -> tuple[dict, dict]:
    """Return ``(top_level, text)`` dicts of an HF config, a dict or a path.

    Example::

        top, text = split_hf_config("/path/to/GLM-4.6V-Flash/config.json")
        text["hidden_size"]  # 4096
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            top_level = json.load(f)
        text = top_level.get("text_config")
    elif isinstance(hf_config, dict):
        top_level = dict(hf_config)
        text = top_level.get("text_config")
    else:
        top_level = _to_dict(hf_config)
        text = getattr(hf_config, "text_config", None)
    if text is None:
        raise ValueError(
            "The GLM-4.6V config has no text_config. Give the config.json of a "
            "Glm4vForConditionalGeneration checkpoint."
        )
    return top_level, _to_dict(text)


@dataclass
class Glm4vTextConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (defaults: GLM-4.6V-Flash)
    vocab_size: int = 151552
    hidden_size: int = 4096
    intermediate_size: int = 13696
    num_hidden_layers: int = 40
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    partial_rotary_factor: float = 0.5
    rope_type: str = "default"
    mrope_section: list[int] = field(default_factory=lambda: [8, 12, 12])
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if isinstance(self.torch_dtype, str):
            self.torch_dtype = getattr(torch, self.torch_dtype)

    @property
    def head_dim(self) -> int:
        """Head dimension. HF Glm4vTextAttention uses hidden_size // num_heads."""
        return self.hidden_size // self.num_attention_heads

    @property
    def rotary_dim(self) -> int:
        """Number of head dimensions that RoPE rotates (HF: int(head_dim * factor))."""
        return int(self.head_dim * self.partial_rotary_factor)

    @classmethod
    def from_configs(cls, hf_config: Any, neuron_config: NeuronConfig = None):
        """Build the text decoder config from the HF config of the checkpoint.

        Args:
            hf_config: The HF ``Glm4vConfig``, the ``config.json`` dict, or a
                path to ``config.json``. It must have a ``text_config``.
            neuron_config: The Neuron config of the text decoder.

        Example::

            config = Glm4vTextConfig.from_configs(hf_config, neuron_config)
            config.rotary_dim  # 64
        """
        top_level, text = split_hf_config(hf_config)

        # transformers >= 5 writes "dtype" in place of "torch_dtype".
        if text.get("torch_dtype") is None and text.get("dtype") is not None:
            text["torch_dtype"] = text["dtype"]

        # transformers >= 5 keeps the RoPE settings in rope_parameters.
        rope_parameters = text.get("rope_parameters")
        if not isinstance(rope_parameters, dict):
            rope_parameters = text.get("rope_scaling")
        if isinstance(rope_parameters, dict):
            for key in ("partial_rotary_factor", "mrope_section"):
                if text.get(key) is None and rope_parameters.get(key) is not None:
                    text[key] = rope_parameters[key]
            rope_type = rope_parameters.get("rope_type", rope_parameters.get("type"))
            if rope_type is not None:
                text["rope_type"] = rope_type
        text = hoist_rope_parameters(text)

        # The checkpoint keeps tie_word_embeddings at the top level.
        if top_level.get("tie_word_embeddings") is not None:
            text["tie_word_embeddings"] = top_level["tie_word_embeddings"]

        field_names = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in text.items() if k in field_names and v is not None}
        if "mrope_section" in filtered:
            filtered["mrope_section"] = list(filtered["mrope_section"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
