# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Step3 Config
============

<-- MODEL-SPECIFIC: All fields in this config are Step3-specific.

The Step3 checkpoint (``model_type`` ``step3_vl``) keeps the language model
fields in ``text_config``, next to a ``vision_config``. This config flattens
``text_config`` and ignores the vision fields: this folder implements the text
model only.

``from_configs`` accepts the checkpoint ``config.json`` as a dict or a path,
and the ``Step3VLConfig`` that vLLM builds for ``model_type`` ``step3_vl``.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_DEFAULT_MOE_LAYERS = tuple(range(4, 60))


def parse_moe_layers(value, num_hidden_layers: int) -> tuple[int, ...]:
    """Parse the Step3 ``moe_layers_enum`` field into a tuple of layer indices.

    The checkpoint stores the field as a comma string. If the field is
    missing, Step3 uses layers 1 to ``num_hidden_layers - 1``.

    Args:
        value: The ``moe_layers_enum`` value (str, list, tuple or None).
        num_hidden_layers: The number of decoder layers.

    Returns:
        A sorted tuple of the MoE layer indices.

    Example:
        >>> parse_moe_layers("4,5,6", 61)
        (4, 5, 6)
    """
    if value is None:
        return tuple(range(1, num_hidden_layers))
    if isinstance(value, str):
        items = [int(v) for v in value.strip().split(",") if v.strip()]
    else:
        items = [int(v) for v in value]
    return tuple(sorted(set(items)))


def _config_dtype(config: PretrainedConfig):
    """Return the dtype of a PretrainedConfig, or None if it has no dtype."""
    for name in ("dtype", "torch_dtype"):
        value = getattr(config, name, None)
        if value is not None:
            return value
    return None


def _flatten_text_config(config_dict: dict) -> dict:
    """Merge ``text_config`` into the top level. The text values win."""
    text = config_dict.get("text_config")
    if text is None:
        return dict(config_dict)
    if isinstance(text, PretrainedConfig):
        text_dict = text.to_dict()
    else:
        text_dict = dict(text)
    merged = {
        k: v
        for k, v in config_dict.items()
        if k not in ("text_config", "vision_config")
    }
    merged.update(text_dict)
    # The top-level dtype applies when the text config does not set one.
    if merged.get("torch_dtype") is None and config_dict.get("torch_dtype"):
        merged["torch_dtype"] = config_dict["torch_dtype"]
    return merged


@dataclass
class Step3Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 128815
    hidden_size: int = 7168
    intermediate_size: int = 18432
    num_hidden_layers: int = 61
    num_attention_heads: int = 64
    # Step3 calls the KV head count "num_attention_groups".
    num_attention_groups: int = 1
    head_dim: int = 256
    share_q_dim: int = 2048
    max_position_embedding: int = 65536
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: dict | None = None
    moe_num_experts: int = 48
    moe_top_k: int = 3
    moe_intermediate_size: int = 5120
    share_expert_dim: int = 5120
    norm_expert_weight: bool = False
    moe_layers_enum: tuple[int, ...] = _DEFAULT_MOE_LAYERS
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        self.moe_layers_enum = parse_moe_layers(
            self.moe_layers_enum, self.num_hidden_layers
        )
        if isinstance(self.torch_dtype, str):
            self.torch_dtype = getattr(torch, self.torch_dtype)

    @property
    def num_key_value_heads(self) -> int:
        return self.num_attention_groups

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layers_enum

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from a checkpoint config and a NeuronConfig.

        Args:
            hf_config: A ``PretrainedConfig`` (vLLM's ``Step3VLConfig``), a
                ``config.json`` dict, or a path to a ``config.json``.
            neuron_config: The NeuronConfig of the engine, or None.

        Example:
            >>> config = Step3Config.from_configs({"text_config": {"vocab_size": 101}})
            >>> config.vocab_size
            101
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            top_dtype = _config_dtype(hf_config)
            if top_dtype is not None:
                config_dict["torch_dtype"] = top_dtype
            text = getattr(hf_config, "text_config", None)
            if text is not None:
                config_dict["text_config"] = text.to_dict()
                text_dtype = _config_dtype(text)
                if text_dtype is not None:
                    config_dict["text_config"]["torch_dtype"] = text_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = _flatten_text_config(config_dict)
        # Accept the plural spelling from other configs.
        if (
            "max_position_embedding" not in config_dict
            and "max_position_embeddings" in config_dict
        ):
            config_dict["max_position_embedding"] = config_dict[
                "max_position_embeddings"
            ]
        # Accept rope_theta from rope_parameters when the config uses that form.
        rope_parameters = config_dict.get("rope_parameters")
        if (
            config_dict.get("rope_theta") is None
            and isinstance(rope_parameters, dict)
            and "rope_theta" in rope_parameters
        ):
            config_dict["rope_theta"] = rope_parameters["rope_theta"]
        # Keep a non-default rope_parameters as rope_scaling, so that the
        # factory can reject it.
        if (
            config_dict.get("rope_scaling") is None
            and isinstance(rope_parameters, dict)
            and rope_parameters.get("rope_type", rope_parameters.get("type"))
            not in (None, "default")
        ):
            config_dict["rope_scaling"] = dict(rope_parameters)
        # transformers 5 writes the dtype as "dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]
        if isinstance(config_dict.get("torch_dtype"), str):
            config_dict["torch_dtype"] = getattr(torch, config_dict["torch_dtype"])

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }
        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config
        return cls(**filtered_dict)
