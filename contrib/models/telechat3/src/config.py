# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
TeleChat3 Config
================

TeleChat3 (``model_type`` ``telechat3``) has the Llama decoder architecture:
GQA attention without biases, RMSNorm, a SiLU-gated MLP and an untied LM
head, with the Llama weight names. Its RoPE is YaRN with a different
attention factor: the checkpoint's ``rope_scaling`` has the type
``telechat3-yarn``, which is YaRN with ``0.07 * ln(factor) + 1`` in place of
the ``0.1 * ln(factor) + 1`` of standard YaRN.

The fields are the fields of the plugin's Llama3 config
(``vllm_neuron/model/llama3/config.py``) that the BF16 model in ``model.py``
reads. The defaults are the values of TeleChat3-36B-Thinking.

The checkpoint ships its own config code (``auto_map``), so the config can
arrive as a remote ``PretrainedConfig`` subclass, as a dictionary or as a path
to ``config.json``. vLLM also rewrites the rope type ``telechat3-yarn`` to
``yarn`` with a precomputed ``attention_factor`` before the model sees the
config. :func:`telechat3_config_dict` reads all of these forms, gives the same
YaRN parameters for each, and rejects each config option that ``model.py``
does not implement: attention or MLP biases, a quantized checkpoint, an
activation other than SiLU, ``pretraining_tp`` other than 1, a RoPE type
other than YaRN, a partial rotary factor, a ``head_dim`` other than
``hidden_size / num_attention_heads``, and a dtype other than bfloat16.
"""

import json
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The TeleChat3 YaRN attention coefficient (``get_mscale`` of the checkpoint's
# modeling code). Standard YaRN uses 0.1.
TELECHAT3_YARN_COEFF = 0.07

# The rope types that carry TeleChat3 YaRN parameters: the checkpoint form
# and the form that vLLM rewrites it to.
_YARN_ROPE_TYPES = ("telechat3-yarn", "yarn")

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
class TeleChat3Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (TeleChat3-36B defaults)
    vocab_size: int = 131072
    hidden_size: int = 6144
    intermediate_size: int = 24576
    num_hidden_layers: int = 64
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    # None => hidden_size // num_attention_heads.
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 8192,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": TELECHAT3_YARN_COEFF * math.log(4.0) + 1.0,
        }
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
    ) -> "TeleChat3Config":
        """Build the config from the HF config and the Neuron config.

        Args:
            hf_config: The TeleChat3 HF config (the remote config class or the
                config that vLLM builds), a dictionary or a path to
                ``config.json``.
            neuron_config: The Neuron framework config, or None.

        Returns:
            The config, with ``rope_parameters`` in the YaRN form of
            :func:`telechat3_rope_parameters`.

        Raises:
            ValueError: If the config has an option that ``model.py`` does
                not implement.

        Example:
            >>> cfg = TeleChat3Config.from_configs("/path/to/config.json")
            >>> cfg.rope_parameters["rope_type"]
            'yarn'
        """
        config_dict = telechat3_config_dict(hf_config)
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
            if config_dict.get(key) is None and getattr(hf_config, key, None):
                config_dict[key] = getattr(hf_config, key)
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"TeleChat3 config has an unsupported type {type(hf_config).__name__}. "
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
            f"TeleChat3 dtype {value!r} is not supported. Use a bfloat16 checkpoint."
        )
    return torch.bfloat16


def _mscale(scale: float, mscale: float = 1.0) -> float:
    """The TeleChat3 ``get_mscale``: YaRN with the 0.07 coefficient."""
    if scale <= 1:
        return 1.0
    return TELECHAT3_YARN_COEFF * mscale * math.log(scale) + 1.0


def telechat3_rope_parameters(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Return the YaRN rope parameters of a TeleChat3 config.

    The function accepts the checkpoint form (``rope_scaling`` with the type
    ``telechat3-yarn`` and a top-level ``rope_theta``) and the form that vLLM
    passes to the model (``rope_parameters`` with the type ``yarn``,
    ``rope_theta`` and a precomputed ``attention_factor``). It follows the
    ``telechat3-yarn`` rule of the checkpoint's modeling code: the frequency
    factor is ``max_position_embeddings / original_max_position_embeddings``
    when the config gives ``original_max_position_embeddings``, and the
    attention factor is ``0.07 * ln(factor) + 1`` unless the config gives one.

    Args:
        config_dict: The TeleChat3 config as a dictionary.

    Returns:
        A new dictionary with ``rope_type`` ``"yarn"``, ``rope_theta``,
        ``factor``, ``original_max_position_embeddings``, ``beta_fast``,
        ``beta_slow`` and ``attention_factor``.

    Raises:
        ValueError: The rope type is not a YaRN type, a value is missing, or
            the config sets an option that the TeleChat3 rule does not have.

    Example:
        >>> p = telechat3_rope_parameters({
        ...     "max_position_embeddings": 32768,
        ...     "rope_theta": 1e6,
        ...     "rope_scaling": {"rope_type": "telechat3-yarn", "factor": 4.0,
        ...                      "original_max_position_embeddings": 8192},
        ... })
        >>> p["rope_type"], round(p["attention_factor"], 6)
        ('yarn', 1.097041)
    """
    source = None
    found = []
    for key in ("rope_parameters", "rope_scaling"):
        candidate = config_dict.get(key)
        if not isinstance(candidate, dict) or not candidate:
            continue
        rope_type = candidate.get("rope_type", candidate.get("type"))
        found.append(rope_type)
        if rope_type in _YARN_ROPE_TYPES:
            source = candidate
            break
    if source is None:
        raise ValueError(
            f"TeleChat3 rope_type {found or None} is not supported. The "
            "implementation needs the YaRN rope type ('telechat3-yarn' in the "
            "checkpoint config.json)."
        )

    rope_theta = source.get("rope_theta", config_dict.get("rope_theta"))
    if rope_theta is None:
        raise ValueError(
            "TeleChat3 config has no rope_theta. Add rope_theta to config.json."
        )
    partial = source.get(
        "partial_rotary_factor", config_dict.get("partial_rotary_factor", 1.0)
    )
    if partial not in (None, 1, 1.0):
        raise ValueError(
            f"TeleChat3 partial_rotary_factor {partial} is not supported. Use 1.0."
        )
    if source.get("truncate", True) is not True:
        raise ValueError(
            "TeleChat3 rope truncate=False is not supported. The TeleChat3 YaRN "
            "rule always rounds the correction range."
        )

    max_positions = config_dict.get("max_position_embeddings")
    original_max = source.get("original_max_position_embeddings")
    factor = source.get("factor")
    if original_max is not None and max_positions is not None:
        ratio = max_positions / original_max
        if factor is not None and not math.isclose(float(factor), ratio):
            raise ValueError(
                f"TeleChat3 rope factor {factor} is different from "
                f"max_position_embeddings / original_max_position_embeddings "
                f"= {ratio}. The TeleChat3 YaRN rule uses the ratio; make the "
                "two values equal."
            )
        factor = ratio
    if factor is None:
        raise ValueError(
            "TeleChat3 rope parameters have no factor and no "
            "original_max_position_embeddings. Add one of the two values."
        )
    if original_max is None:
        original_max = max_positions
    if original_max is None:
        raise ValueError(
            "TeleChat3 config has no max_position_embeddings. "
            "Use the config.json of the checkpoint."
        )

    attention_factor = source.get("attention_factor")
    if attention_factor is None:
        mscale = source.get("mscale")
        mscale_all_dim = source.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = _mscale(factor, mscale) / _mscale(factor, mscale_all_dim)
        else:
            attention_factor = _mscale(factor)

    return {
        "rope_type": "yarn",
        "rope_theta": float(rope_theta),
        "factor": float(factor),
        "original_max_position_embeddings": int(original_max),
        "beta_fast": float(source.get("beta_fast") or 32),
        "beta_slow": float(source.get("beta_slow") or 1),
        "attention_factor": float(attention_factor),
    }


def _validate(config_dict: dict[str, Any]) -> None:
    missing = [key for key in _REQUIRED_KEYS if config_dict.get(key) is None]
    if missing:
        raise ValueError(
            f"TeleChat3 config does not have the keys {missing}. "
            "Use the config.json of the checkpoint."
        )
    unsupported = {
        "attention_bias": bool(config_dict.get("attention_bias", False)),
        "mlp_bias": bool(config_dict.get("mlp_bias", False)),
        "quantization_config": config_dict.get("quantization_config") is not None,
    }
    enabled = sorted(key for key, value in unsupported.items() if value)
    if enabled:
        raise ValueError(
            f"TeleChat3 options {enabled} are not supported. "
            "Use a config that disables these options."
        )
    hidden_act = config_dict.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(
            f"TeleChat3 hidden_act {hidden_act!r} is not supported. Use 'silu'."
        )
    pretraining_tp = config_dict.get("pretraining_tp", 1)
    if pretraining_tp not in (None, 1):
        raise ValueError(
            f"TeleChat3 pretraining_tp {pretraining_tp} is not supported. Use 1."
        )
    num_heads = config_dict["num_attention_heads"]
    num_kv_heads = config_dict["num_key_value_heads"]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"TeleChat3 num_attention_heads {num_heads} is not a multiple of "
            f"num_key_value_heads {num_kv_heads}. Use a valid GQA config."
        )
    head_dim = config_dict.get("head_dim")
    if head_dim is not None and head_dim * num_heads != config_dict["hidden_size"]:
        # The checkpoint's config code raises the same error.
        raise ValueError(
            f"TeleChat3 head_dim {head_dim} is not hidden_size / "
            f"num_attention_heads ({config_dict['hidden_size']} / {num_heads})."
        )


def telechat3_config_dict(hf_config: PretrainedConfig | dict | str) -> dict[str, Any]:
    """Read and check a TeleChat3 config.

    Args:
        hf_config: The TeleChat3 HuggingFace config, a dictionary or a path
            to ``config.json``.

    Returns:
        A dictionary with a bfloat16 ``torch_dtype``, one complete YaRN
        ``rope_parameters`` dictionary (no ``rope_scaling`` or ``rope_theta``
        key), an explicit ``head_dim`` and a boolean ``tie_word_embeddings``.
        The other keys of the input stay in the dictionary.

    Raises:
        ValueError: If the config has an option that ``model.py`` does not
            implement.

    Example:
        >>> d = telechat3_config_dict("/path/to/model/config.json")
        >>> d["rope_parameters"]["factor"]
        4.0
    """
    config_dict = _to_dict(hf_config)
    _validate(config_dict)
    result = dict(config_dict)
    result["torch_dtype"] = _resolve_dtype(config_dict)
    result.pop("dtype", None)
    result["rope_parameters"] = telechat3_rope_parameters(config_dict)
    result.pop("rope_scaling", None)
    result.pop("rope_theta", None)
    if result.get("head_dim") is None:
        result["head_dim"] = result["hidden_size"] // result["num_attention_heads"]
    result["tie_word_embeddings"] = bool(result.get("tie_word_embeddings", False))
    return result
