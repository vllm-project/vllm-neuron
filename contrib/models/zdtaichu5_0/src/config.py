# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ZDTaichu5.0 Config
==================

<-- MODEL-SPECIFIC: All fields in this config are ZDTaichu5.0-specific.

The checkpoint is a vision-language wrapper. The top-level config holds the
text decoder in ``llm_config`` (a Qwen3.5 text config, ``qwen3_5_text``). This
implementation uses the text decoder only.

ZDTaichu5.0-9B text decoder: 32 layers, hidden size 4096. Each fourth layer is
full attention (16 Q heads, 4 KV heads, head_dim 256, sigmoid output gate,
partial RoPE on 64 of the 256 dims). The other 24 layers are gated delta net
(GDN) linear attention (16 key heads, 32 value heads, head width 128,
convolution kernel 4).
"""

import json
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"


@dataclass
class ZDTaichu5_0Config:
    # <-- MODEL-SPECIFIC: ZDTaichu5.0-9B text decoder parameters
    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    rope_scaling: dict | None = None
    partial_rotary_factor: float = 0.25
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if not self.layer_types:
            self.layer_types = [
                FULL_ATTENTION
                if (i + 1) % self.full_attention_interval == 0
                else LINEAR_ATTENTION
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but "
                f"num_hidden_layers is {self.num_hidden_layers}. Give one type "
                "for each layer."
            )
        unknown = set(self.layer_types) - {FULL_ATTENTION, LINEAR_ATTENTION}
        if unknown:
            raise ValueError(
                f"layer_types has unsupported values {sorted(unknown)}. Use "
                f"{FULL_ATTENTION!r} or {LINEAR_ATTENTION!r}."
            )
        if not self.full_attention_layers or not self.linear_attention_layers:
            raise ValueError(
                "layer_types needs at least one full_attention layer and one "
                "linear_attention layer."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={self.hidden_act!r} is not supported. Use 'silu'."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. The checkpoint must "
                "have no attention bias."
            )
        if self.rope_scaling and self.rope_scaling.get("rope_type") != "default":
            raise ValueError(
                f"rope_scaling={self.rope_scaling!r} is not supported. Use the "
                "default RoPE type."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. The checkpoint must "
                "have a separate lm_head weight."
            )
        if self.rotary_dim % 2 or not 0 < self.rotary_dim <= self.head_dim:
            raise ValueError(
                f"partial_rotary_factor={self.partial_rotary_factor} gives "
                f"{self.rotary_dim} rotary dims of the {self.head_dim}-wide head. "
                "Use an even count between 2 and head_dim."
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def full_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == FULL_ATTENTION]

    @property
    def linear_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == LINEAR_ATTENTION]

    @property
    def conv_dim(self) -> int:
        """Channels of the GDN convolution: ``[q | k | v]``."""
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @staticmethod
    def text_config_dict(hf_config: Any) -> dict:
        """Return the text decoder config of a top-level or a text config.

        ``hf_config`` is a ``config.json`` path, a dict, or a config object.
        The dtype of the top-level config applies when the text config has
        none.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                hf_config = json.load(f)

        if isinstance(hf_config, dict):
            top = dict(hf_config)
            text = top.get("llm_config", top)
            text = text.to_dict() if hasattr(text, "to_dict") else dict(text)
        else:
            top = hf_config.to_dict()
            text_obj = getattr(hf_config, "llm_config", None)
            if text_obj is None and hasattr(hf_config, "get_text_config"):
                text_obj = hf_config.get_text_config()
            text = text_obj.to_dict() if text_obj is not None else dict(top)
            for source in (text_obj, hf_config):
                dtype = getattr(source, "torch_dtype", None) or getattr(
                    source, "dtype", None
                )
                if isinstance(dtype, torch.dtype):
                    text.setdefault("torch_dtype", dtype)
                    break

        dtype = text.get("torch_dtype") or text.get("dtype")
        if dtype is None:
            dtype = top.get("torch_dtype") or top.get("dtype")
        if dtype is not None:
            text["torch_dtype"] = dtype

        rope = text.get("rope_parameters")
        if isinstance(rope, dict) and "partial_rotary_factor" in rope:
            text.setdefault("partial_rotary_factor", rope["partial_rotary_factor"])
        return text

    @classmethod
    def from_configs(cls, hf_config: Any, neuron_config: NeuronConfig = None):
        config_dict = hoist_rope_parameters(cls.text_config_dict(hf_config))
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)


def check_tp_size(config: ZDTaichu5_0Config, tp: int) -> None:
    """Refuse a tensor-parallel size that does not divide the sharded dims.

    The Q heads, the GDN key and value heads, the MLP intermediate size and
    the vocabulary are split across the ranks. The KV heads are split, or each
    rank keeps a copy of one KV head when ``tp`` is a multiple of their count.
    """
    checks = {
        "num_attention_heads": config.num_attention_heads,
        "linear_num_key_heads": config.linear_num_key_heads,
        "linear_num_value_heads": config.linear_num_value_heads,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
    }
    bad = [name for name, value in checks.items() if value % tp != 0]
    nkv = config.num_key_value_heads
    if nkv % tp != 0 and tp % nkv != 0:
        bad.append("num_key_value_heads")
    if bad:
        raise ValueError(
            f"Tensor parallel size {tp} does not divide {', '.join(bad)}. "
            "Use a tensor parallel size that divides each value, for example 8."
        )
    if config.linear_num_value_heads % config.linear_num_key_heads:
        raise ValueError(
            f"linear_num_value_heads={config.linear_num_value_heads} does not "
            f"divide by linear_num_key_heads={config.linear_num_key_heads}."
        )


def gdn_state_layout(
    config: ZDTaichu5_0Config, tp: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank state shapes and dtypes of one GDN layer.

    - ``conv``: ``[conv_dim / tp, kernel - 1]``, the last ``kernel - 1``
      inputs of the convolution, channels first, in the model dtype.
    - ``ssm``: ``[value_heads / tp, key_head_dim, value_head_dim]``, the
      recurrent state, in FP32.

    The model and the factory both read the state page from this function.

    Example:
        >>> shapes, dtypes = gdn_state_layout(ZDTaichu5_0Config(), 8)
        >>> shapes
        ((1024, 3), (4, 128, 128))
    """
    conv = (config.conv_dim // tp, config.linear_conv_kernel_dim - 1)
    ssm = (
        config.linear_num_value_heads // tp,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
    )
    return (conv, ssm), (config.torch_dtype, torch.float32)
