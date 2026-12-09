# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the MiniCPM-V 4 text decoder.

The HF ``MiniCPMVConfig`` of MiniCPM-V 4 is a ``LlamaConfig`` subclass: the
fields of the Llama text decoder are at the top level, next to the
``vision_config`` (SigLIP), ``slice_config`` and resampler fields
(``query_num``). This folder implements the text decoder and its ``lm_head``
only, so the config reads the top-level Llama fields and ignores the rest.

The MiniCPM-V checkpoints share the ``MiniCPMV`` architecture string but not
the text decoder: the ``version`` field selects it. Version 4.0 (MiniCPM-V 4)
has a Llama decoder, which this folder implements. Versions 2.6 (Qwen2) and
4.5 (Qwen3) have other decoders, and the config refuses them.

RoPE: the checkpoint sets LongRoPE (``rope_type: longrope``) with ``factor``
1.0 and ``original_max_position_embeddings`` 32786, above the 32768 positions
of the model, and equal short and long factors. The HF model divides the
default frequencies by the short factors for a sequence of at most
``original_max_position_embeddings`` tokens, and by the long factors for a
longer one. ``rope_exact_positions`` gives the length up to which the short
factors are exact.

A transformers 5 config keeps the RoPE settings under ``rope_parameters``.
``hoist_rope_parameters`` of ``vllm_neuron.model.config_utils`` moves them to
``rope_theta`` and ``rope_scaling`` before the dataclass filters the dict.
"""

import json
import math
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

SUPPORTED_ROPE_TYPES = ("default", "longrope")
# The ``version`` of the MiniCPM-V checkpoints whose text decoder is Llama.
SUPPORTED_VERSIONS = (4.0,)


def _to_dict(hf_config) -> dict:
    """Return a plain dict of an HF config object, a dict or a config path."""
    if isinstance(hf_config, (str, bytes, os.PathLike)):
        path = os.fspath(hf_config)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        for key in ("torch_dtype", "dtype"):
            value = getattr(hf_config, key, None)
            if value is not None:
                config_dict["torch_dtype"] = value
                break
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(f"Unsupported config type: {type(hf_config)}")


@dataclass
class MiniCPMVTextConfig:
    """Llama text decoder config. Defaults are those of MiniCPM-V 4."""

    # <-- MODEL-SPECIFIC: architecture parameters (MiniCPM-V 4 defaults)
    vocab_size: int = 73448
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    version: float | None = 4.0
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.rope_theta = float(self.rope_theta)
        if self.version is None or float(self.version) not in SUPPORTED_VERSIONS:
            raise ValueError(
                f"MiniCPM-V version {self.version} is not supported. This model "
                f"implements the Llama text decoder of version 4.0 (MiniCPM-V 4); "
                f"the other versions have other text decoders."
            )
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"RoPE type {self.rope_type!r} is not supported for the MiniCPM-V "
                f"text decoder. Use one of {SUPPORTED_ROPE_TYPES}."
            )
        if self.rope_type == "longrope":
            half = self.head_dim // 2
            for key in ("short_factor", "long_factor"):
                factors = self.rope_scaling.get(key)
                if factors is None or len(factors) != half:
                    raise ValueError(
                        f"LongRoPE {key} has "
                        f"{None if factors is None else len(factors)} entries. "
                        f"It must have head_dim / 2 = {half} entries."
                    )
            if self.rope_scaling.get("original_max_position_embeddings") is None:
                raise ValueError(
                    "LongRoPE needs original_max_position_embeddings in the RoPE "
                    "settings."
                )

    @property
    def rope_type(self) -> str:
        """Return the RoPE type of ``rope_scaling``, or ``"default"``."""
        if not self.rope_scaling:
            return "default"
        return self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        )

    @property
    def rope_short_factor(self) -> list[float] | None:
        """Return the LongRoPE short factors, or None for the default RoPE."""
        if self.rope_type != "longrope":
            return None
        return [float(x) for x in self.rope_scaling["short_factor"]]

    @property
    def rope_attention_factor(self) -> float:
        """Return the cos/sin scale of the RoPE tables, as HF computes it.

        LongRoPE uses ``attention_factor`` when the RoPE settings give it.
        Otherwise it derives it from ``factor`` (or, without ``factor``, from
        ``max_position_embeddings / original_max_position_embeddings``): 1.0
        for a factor of at most 1, else ``sqrt(1 + ln(factor) /
        ln(original_max_position_embeddings))``. The default RoPE has 1.0.

        Example:
            >>> MiniCPMVTextConfig().rope_attention_factor
            1.0
        """
        if self.rope_type != "longrope":
            return 1.0
        given = self.rope_scaling.get("attention_factor")
        if given is not None:
            return float(given)
        original = int(self.rope_scaling["original_max_position_embeddings"])
        factor = self.rope_scaling.get("factor")
        if factor is None:
            factor = self.max_position_embeddings / original
        if factor <= 1.0:
            return 1.0
        return math.sqrt(1 + math.log(factor) / math.log(original))

    @property
    def rope_exact_positions(self) -> int | None:
        """Return the sequence length up to which the RoPE tables are exact.

        The model always uses the LongRoPE short factors. The HF model uses
        the long factors for a sequence longer than
        ``original_max_position_embeddings`` tokens, so the tables are exact
        up to that length when the two factor lists differ. Equal lists, and
        the default RoPE, have no limit (None).

        Example:
            >>> MiniCPMVTextConfig().rope_exact_positions is None
            True
        """
        if self.rope_type != "longrope":
            return None
        if list(self.rope_scaling["long_factor"]) == list(
            self.rope_scaling["short_factor"]
        ):
            return None
        return int(self.rope_scaling["original_max_position_embeddings"])

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "MiniCPMVTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The HF ``MiniCPMVConfig``, its ``config.json`` as a
                dict, a ``config.json`` path, or a checkpoint directory.
            neuron_config: The NeuronConfig of the text decoder.

        Raises:
            ValueError: If the config has a version, a RoPE type or LongRoPE
                settings that this model does not implement.
        """
        config_dict = hoist_rope_parameters(_to_dict(hf_config), SUPPORTED_ROPE_TYPES)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # Keep only the scaling settings; transformers 5 also copies
        # rope_theta into this dict.
        if filtered.get("rope_scaling"):
            filtered["rope_scaling"] = {
                k: v for k, v in filtered["rope_scaling"].items() if k != "rope_theta"
            }

        # config.json can write "dtype" in place of "torch_dtype". A null dtype
        # keeps the bfloat16 default.
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in ("head_dim", "attention_bias", "mlp_bias", "tie_word_embeddings"):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        # A config without a version is an older MiniCPM-V checkpoint, which
        # __post_init__ refuses.
        filtered["version"] = config_dict.get("version")

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
