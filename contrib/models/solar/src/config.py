# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar Config
============

<-- MODEL-SPECIFIC: All fields in this config are Solar-specific.

Solar Pro (``SolarForCausalLM``, for example solar-pro-preview-instruct) is a
Llama-style dense decoder with one addition: block skip connections
("bskcn"). Before some decoder layers, the model stores the hidden state.
Before other decoder layers, the model blends a stored hidden state into the
current hidden state.

Other differences from the Llama config:

- There is no ``head_dim`` field. The head dimension is
  ``hidden_size // num_attention_heads``, as in the checkpoint's modeling code.
- ``sliding_window`` is 2047. The factory limits ``max_model_len`` to the
  window, so the window never masks a key (see ``factory.py``).
- The model type and the remote-code ``auto_map``, which this config ignores.

A transformers 5 config can keep the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
the ``rope_theta`` and ``rope_scaling`` fields before the dataclass filters the
dict.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default",)


def config_to_dict(hf_config: PretrainedConfig | dict | str) -> dict:
    """Return the HF config as a plain dict, with the torch dtype kept.

    Args:
        hf_config: An HF config object, a dict, or a path to ``config.json``.

    Returns:
        A new dict. ``torch_dtype`` holds the dtype of the config object when it
        has one.

    Example:
        >>> config_to_dict({"hidden_size": 5120})["hidden_size"]
        5120
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        for key in ("torch_dtype", "dtype"):
            value = getattr(hf_config, key, None)
            if value is not None:
                config_dict["torch_dtype"] = value
                break
        return config_dict
    return dict(hf_config)


@dataclass
class SolarConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (solar-pro-preview-instruct
    # defaults)
    vocab_size: int = 32128
    hidden_size: int = 5120
    intermediate_size: int = 17920
    num_hidden_layers: int = 64
    num_attention_heads: int = 40
    num_key_value_heads: int = 10
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    sliding_window: int | None = 2047
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Block skip connections. Before layer i:
    #   i in bskcn_1: store the hidden state as b1
    #   i in bskcn_2: store the hidden state as b2
    #   i in bskcn_3: hidden = b1 * tv + hidden * (1 - tv)
    #   i in bskcn_4: hidden = b2 * tv + hidden * (1 - tv)
    # The checkpoint's modeling code uses bskcn_tv[1] in eval mode, and
    # inference always runs in eval mode.
    bskcn_1: list[int] = field(default_factory=lambda: [12, 20, 32, 44])
    bskcn_2: list[int] = field(default_factory=lambda: [20, 32])
    bskcn_3: list[int] = field(default_factory=lambda: [16, 24, 36, 48])
    bskcn_4: list[int] = field(default_factory=lambda: [28, 40])
    bskcn_tv: list[float] = field(default_factory=lambda: [0.9, 0.8])

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = float(self.rope_theta)

    @property
    def bskcn_eval_tv(self) -> float:
        """Return the blend weight that the checkpoint's model uses in eval mode."""
        return float(self.bskcn_tv[1])

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of ``rope_scaling``, or ``"default"``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "SolarConfig":
        """Build the config from an HF config object, a dict or a ``config.json`` path.

        Example:
            >>> cfg = SolarConfig.from_configs({
            ...     "hidden_size": 5120, "num_attention_heads": 40,
            ...     "num_key_value_heads": 10, "torch_dtype": "bfloat16"})
            >>> cfg.head_dim, cfg.bskcn_eval_tv
            (128, 0.8)
        """
        config_dict = hoist_rope_parameters(
            config_to_dict(hf_config), SUPPORTED_ROPE_TYPES
        )
        # transformers 5 writes "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        # The checkpoint's modeling code derives the head dimension from the
        # hidden size. transformers can add a head_dim attribute of its own, so
        # do not take one from the config.
        filtered_dict.pop("head_dim", None)

        # Keep only the scaling settings. transformers 5 can also copy
        # rope_theta into this dict, and can write the default RoPE as
        # {"rope_type": "default"}, which means no scaling.
        rope_scaling = filtered_dict.get("rope_scaling")
        if isinstance(rope_scaling, dict):
            rope_scaling = {k: v for k, v in rope_scaling.items() if k != "rope_theta"}
            rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
            only_type = set(rope_scaling) <= {"rope_type", "type"}
            if only_type and rope_type in (None, "default"):
                rope_scaling = None
            filtered_dict["rope_scaling"] = rope_scaling

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
