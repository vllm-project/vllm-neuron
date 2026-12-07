# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
IQuestCoder Config
==================

IQuestCoder (``model_type`` ``iquestcoder``) has the Llama decoder
architecture: GQA attention with the default RoPE, RMSNorm, a SiLU-gated MLP,
no biases and an untied LM head. The checkpoint uses the Llama weight names.

The fields are the fields of the plugin's Llama3 config
(``vllm_neuron/model/llama3/config.py``) that the BF16 model in ``model.py``
reads. The defaults are the values of IQuest-Coder-V1-40B-Instruct.

The checkpoint ships its own config code (``auto_map``), so the config can
arrive as a remote ``PretrainedConfig`` subclass, as a dictionary or as a path
to ``config.json``. :func:`iquestcoder_config_dict` reads all three, and it
rejects each config option that ``model.py`` does not implement: attention or
MLP biases, ``clip_qkv``, a sliding window, a RoPE type other than
``default``, an activation other than SiLU, ``pretraining_tp`` other than 1, a
quantized checkpoint and a dtype other than bfloat16. The remote modeling code
implements ``clip_qkv`` and the sliding window, so a checkpoint that enables
them would give different outputs here.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Keys that the model reads and that have no safe default.
_REQUIRED_KEYS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "max_position_embeddings",
    "rms_norm_eps",
)


@dataclass
class IQuestCoderConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (IQuest-Coder-V1-40B defaults)
    vocab_size: int = 76800
    hidden_size: int = 5120
    intermediate_size: int = 27648
    num_hidden_layers: int = 80
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    # None => hidden_size // num_attention_heads.
    head_dim: int | None = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 500000.0}
    )
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "IQuestCoderConfig":
        """Build the config from the HF config and the Neuron config.

        Args:
            hf_config: The IQuestCoder HF config (the remote config class), a
                dictionary or a path to ``config.json``.
            neuron_config: The Neuron framework config, or None.

        Raises:
            ValueError: If the config has an option that ``model.py`` does
                not implement.
        """
        config_dict = iquestcoder_config_dict(hf_config)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def _to_dict(hf_config: PretrainedConfig | dict | str) -> dict[str, Any]:
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        for key in ("dtype", "torch_dtype"):
            value = getattr(hf_config, key, None)
            if value is not None:
                config_dict[key] = value
        # The rope fields can be properties that to_dict does not write.
        for key in ("rope_parameters", "rope_scaling", "rope_theta"):
            if key not in config_dict and hasattr(hf_config, key):
                config_dict[key] = getattr(hf_config, key)
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"IQuestCoder config has an unsupported type {type(hf_config).__name__}. "
        "Give a PretrainedConfig, a dict or a path to config.json."
    )


def _resolve_dtype(config_dict: dict[str, Any]) -> torch.dtype:
    value = config_dict.get("dtype")
    if value is None:
        value = config_dict.get("torch_dtype")
    if value is None:
        return torch.bfloat16
    if isinstance(value, str):
        value = getattr(torch, value.replace("torch.", ""), value)
    if value != torch.bfloat16:
        raise ValueError(
            f"IQuestCoder dtype {value!r} is not supported. Use a bfloat16 checkpoint."
        )
    return torch.bfloat16


def _resolve_rope(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Return one rope_parameters dictionary from the three rope fields."""
    rope_theta = config_dict.get("rope_theta")
    candidates = []
    for key in ("rope_parameters", "rope_scaling"):
        value = config_dict.get(key)
        if isinstance(value, dict) and value:
            candidates.append(dict(value))
    rope = candidates[0] if candidates else {}
    for other in candidates[1:]:
        if other != rope:
            raise ValueError(
                f"IQuestCoder rope_parameters {rope} and rope_scaling {other} "
                "are different. Make the two fields equal, or remove one."
            )
    if "type" in rope and "rope_type" not in rope:
        rope["rope_type"] = rope.pop("type")
    rope.setdefault("rope_type", "default")
    if rope_theta is not None:
        if "rope_theta" in rope and float(rope["rope_theta"]) != float(rope_theta):
            raise ValueError(
                f"IQuestCoder rope_theta {rope_theta} is different from "
                f"rope_parameters['rope_theta'] {rope['rope_theta']}. "
                "Make the two values equal."
            )
        rope.setdefault("rope_theta", rope_theta)
    if "rope_theta" not in rope:
        raise ValueError(
            "IQuestCoder config has no rope_theta. Add rope_theta to config.json."
        )
    if rope["rope_type"] != "default":
        raise ValueError(
            f"IQuestCoder rope_type {rope['rope_type']!r} is not supported. "
            "Only the default RoPE is implemented."
        )
    rope["rope_theta"] = float(rope["rope_theta"])
    return rope


def _validate(config_dict: dict[str, Any]) -> None:
    missing = [key for key in _REQUIRED_KEYS if config_dict.get(key) is None]
    if missing:
        raise ValueError(
            f"IQuestCoder config does not have the keys {missing}. "
            "Use the config.json of the checkpoint."
        )
    unsupported = {
        "attention_bias": bool(config_dict.get("attention_bias", False)),
        "mlp_bias": bool(config_dict.get("mlp_bias", False)),
        "use_sliding_window": bool(config_dict.get("use_sliding_window", False)),
        "clip_qkv": config_dict.get("clip_qkv") is not None,
        "quantization_config": config_dict.get("quantization_config") is not None,
    }
    enabled = sorted(key for key, value in unsupported.items() if value)
    if enabled:
        raise ValueError(
            f"IQuestCoder options {enabled} are not supported. "
            "Use a config that disables these options."
        )
    hidden_act = config_dict.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(
            f"IQuestCoder hidden_act {hidden_act!r} is not supported. Use 'silu'."
        )
    pretraining_tp = config_dict.get("pretraining_tp", 1)
    if pretraining_tp not in (None, 1):
        raise ValueError(
            f"IQuestCoder pretraining_tp {pretraining_tp} is not supported. Use 1."
        )
    num_heads = config_dict["num_attention_heads"]
    num_kv_heads = config_dict["num_key_value_heads"]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"IQuestCoder num_attention_heads {num_heads} is not a multiple of "
            f"num_key_value_heads {num_kv_heads}. Use a valid GQA config."
        )


def iquestcoder_config_dict(
    hf_config: PretrainedConfig | dict | str,
) -> dict[str, Any]:
    """Read and check an IQuestCoder config.

    Args:
        hf_config: The IQuestCoder HuggingFace config, a dictionary or a path
            to ``config.json``.

    Returns:
        A dictionary with a bfloat16 ``torch_dtype``, one complete
        ``rope_parameters`` dictionary (no ``rope_scaling`` or ``rope_theta``
        key), an explicit ``head_dim`` and a boolean ``tie_word_embeddings``.
        The other keys of the input stay in the dictionary.

    Raises:
        ValueError: If the config has an option that ``model.py`` does not
            implement.

    Example:
        >>> d = iquestcoder_config_dict("/path/to/model/config.json")
        >>> d["rope_parameters"]
        {'rope_type': 'default', 'rope_theta': 500000.0}
    """
    config_dict = _to_dict(hf_config)
    _validate(config_dict)
    result = dict(config_dict)
    result["torch_dtype"] = _resolve_dtype(config_dict)
    result.pop("dtype", None)
    result["rope_parameters"] = _resolve_rope(config_dict)
    result.pop("rope_scaling", None)
    result.pop("rope_theta", None)
    if result.get("head_dim") is None:
        result["head_dim"] = result["hidden_size"] // result["num_attention_heads"]
    result["tie_word_embeddings"] = bool(result.get("tie_word_embeddings", False))
    return result
