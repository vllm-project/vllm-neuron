# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GritLM Config
=============

<-- MODEL-SPECIFIC: GritLM-7B (architecture string ``GritLM``) is a Mistral-7B
decoder (``model_type`` ``mistral``). In text generation it is a causal decoder
with the Llama layer layout: GQA attention with the default RoPE, RMSNorm, a
SiLU-gated MLP, no biases and an untied LM head. The checkpoint uses the Llama
weight names.

The fields are the fields of the plugin's Llama3 config
(``vllm_neuron/model/llama3/config.py``) that the BF16 model in ``model.py``
reads, plus ``sliding_window``. The defaults are the values of GritLM-7B.

The one difference from the Llama layout is ``sliding_window``: every GritLM-7B
layer attends to the last 4096 tokens only. ``model.py`` runs full causal
attention, which gives the same result while the context is at most
``sliding_window`` tokens; the factory refuses a longer ``max_model_len``.

:func:`gritlm_config_dict` reads a transformers ``MistralConfig``, a dictionary
or a path to ``config.json``, and it rejects each config option that
``model.py`` does not implement: a quantized checkpoint, a dtype other than
bfloat16, an activation other than SiLU, a RoPE type other than ``default``,
attention or MLP biases, and a GQA geometry where the query heads are not a
multiple of the KV heads.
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
class GritLMConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (GritLM-7B defaults)
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    # None => hidden_size // num_attention_heads (128 for GritLM-7B).
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 10000.0}
    )
    # <-- MODEL-SPECIFIC: the attention window of every layer, in tokens. None
    # means full causal attention. The factory refuses a max_model_len above it.
    sliding_window: int | None = 4096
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
    ) -> "GritLMConfig":
        """Build the config from the HF config and the Neuron config.

        Args:
            hf_config: The GritLM HF config (a transformers ``MistralConfig``),
                a dictionary or a path to ``config.json``.
            neuron_config: The Neuron framework config, or None.

        Raises:
            ValueError: If the config has an option that ``model.py`` does
                not implement.
        """
        config_dict = gritlm_config_dict(hf_config)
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
        f"GritLM config has an unsupported type {type(hf_config).__name__}. "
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
            f"GritLM dtype {value!r} is not supported. Use a bfloat16 checkpoint."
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
                f"GritLM rope_parameters {rope} and rope_scaling {other} are "
                "different. Make the two fields equal, or remove one."
            )
    if "type" in rope and "rope_type" not in rope:
        rope["rope_type"] = rope.pop("type")
    rope.setdefault("rope_type", "default")
    if rope_theta is not None:
        if "rope_theta" in rope and float(rope["rope_theta"]) != float(rope_theta):
            raise ValueError(
                f"GritLM rope_theta {rope_theta} is different from "
                f"rope_parameters['rope_theta'] {rope['rope_theta']}. "
                "Make the two values equal."
            )
        rope.setdefault("rope_theta", rope_theta)
    if "rope_theta" not in rope:
        raise ValueError(
            "GritLM config has no rope_theta. Add rope_theta to config.json."
        )
    if rope["rope_type"] != "default":
        raise ValueError(
            f"GritLM rope_type {rope['rope_type']!r} is not supported. "
            "Only the default RoPE is implemented."
        )
    rope["rope_theta"] = float(rope["rope_theta"])
    return rope


def _validate(config_dict: dict[str, Any]) -> None:
    missing = [key for key in _REQUIRED_KEYS if config_dict.get(key) is None]
    if missing:
        raise ValueError(
            f"GritLM config does not have the keys {missing}. "
            "Use the config.json of the checkpoint."
        )
    unsupported = {
        "attention_bias": bool(config_dict.get("attention_bias", False)),
        "mlp_bias": bool(config_dict.get("mlp_bias", False)),
        "quantization_config": bool(config_dict.get("quantization_config")),
    }
    enabled = sorted(key for key, value in unsupported.items() if value)
    if enabled:
        raise ValueError(
            f"GritLM options {enabled} are not supported. Use the bfloat16 "
            "checkpoint without biases."
        )
    hidden_act = config_dict.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(
            f"GritLM hidden_act {hidden_act!r} is not supported. Use 'silu'."
        )
    num_heads = config_dict["num_attention_heads"]
    num_kv_heads = config_dict["num_key_value_heads"]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"GritLM num_attention_heads {num_heads} is not a multiple of "
            f"num_key_value_heads {num_kv_heads}. Use a valid GQA config."
        )
    sliding_window = config_dict.get("sliding_window")
    if sliding_window is not None and (
        isinstance(sliding_window, bool)
        or not isinstance(sliding_window, int)
        or sliding_window <= 0
    ):
        raise ValueError(
            f"GritLM sliding_window must be a positive number of tokens or "
            f"None. The config sets {sliding_window!r}."
        )


def gritlm_config_dict(hf_config: PretrainedConfig | dict | str) -> dict[str, Any]:
    """Read and check a GritLM config.

    Args:
        hf_config: The GritLM HuggingFace config, a dictionary or a path to
            ``config.json``.

    Returns:
        A dictionary with a bfloat16 ``torch_dtype``, one complete
        ``rope_parameters`` dictionary (no ``rope_scaling`` or ``rope_theta``
        key), an explicit ``head_dim``, a boolean ``tie_word_embeddings`` and
        the ``sliding_window`` (None when the config has none). The other keys
        of the input stay in the dictionary.

    Raises:
        ValueError: If the config has an option that ``model.py`` does not
            implement.

    Example:
        >>> d = gritlm_config_dict("/path/to/GritLM-7B-vllm/config.json")
        >>> d["rope_parameters"], d["sliding_window"]
        ({'rope_type': 'default', 'rope_theta': 10000.0}, 4096)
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
    result["sliding_window"] = config_dict.get("sliding_window")
    return result
