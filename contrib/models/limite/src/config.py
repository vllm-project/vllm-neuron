# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Limite Config
=============

<-- MODEL-SPECIFIC: All fields in this config are Limite-specific.

Limite is a dense decoder with these additions to a GQA transformer:

- Gain-free RMS norms with the PyTorch default epsilon.
- Local layers with a sliding window and interleaved partial RoPE. Global
  layers have no position encoding (NoPE).
- Value embeddings (VE) on some layers, with a sigmoid gate.
- Exclusive self attention (XSA) on all layers.
- A per-head attention output gate.
- Learned residual scales in each decoder layer.
- MUDD dense connections that mix earlier hidden states at some layers.
- A sigmoid soft cap on the final logits.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class LimiteConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 151680
    hidden_size: int = 1280
    intermediate_size: int = 3328
    num_hidden_layers: int = 48
    num_attention_heads: int = 10
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 131072
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Attention
    attention_softmax_scale: float = 0.1
    # A local layer attends to keys with k >= q - sliding_window. The window
    # includes the query token, so it holds sliding_window + 1 keys.
    sliding_window: int = 1024
    global_layers: list[int] = field(default_factory=list)
    global_nope: bool = True
    rope_base_local: float = 1024.0
    rope_n_pairs: int = 32

    # <-- MODEL-SPECIFIC: Value embeddings
    ve_layers: list[int] = field(default_factory=list)
    ve_dim: int = 128
    ve_gate_channels: int = 12
    ve_stored_heads: int = 2
    ve_gate_scale: float = 2.0

    # <-- MODEL-SPECIFIC: Exclusive self attention
    xsa: bool = True
    xsa_layers: list[int] = field(default_factory=list)
    xsa_normalize_eps: float = 1e-4

    # <-- MODEL-SPECIFIC: Attention output gate
    attn_gate_channels: int = 128
    attn_gate_scale: float = 2.0

    # <-- MODEL-SPECIFIC: MUDD dense connections
    mudd: bool = True
    mudd_layers: list[int] = field(default_factory=list)
    mudd_tap_idx: dict[str, list[int]] = field(default_factory=dict)
    mudd_taps: int = 3
    mudd_inter: int = 32
    mudd_mlp: bool = True

    # <-- MODEL-SPECIFIC: Logit soft cap a * sigmoid((x + b) / c)
    softcap_logits: dict = field(
        default_factory=lambda: {"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"}
    )
    lm_head_precision_mode: str = "oracle_exact"

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.mudd_tap_idx = {
            str(k): [int(t) for t in v] for k, v in (self.mudd_tap_idx or {}).items()
        }

    def is_global_layer(self, layer_idx: int) -> bool:
        return layer_idx in set(self.global_layers)

    def tap_indices(self, layer_idx: int) -> list[int] | None:
        return self.mudd_tap_idx.get(str(layer_idx))

    def retained_taps(self) -> list[int]:
        """Return the history indices that a later MUDD layer reads."""
        return sorted(
            {
                tap
                for layer, taps in self.mudd_tap_idx.items()
                for tap in taps
                if tap != int(layer)
            }
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a dict or a ``config.json`` path.

        Example:
            >>> config = LimiteConfig.from_configs("/path/to/config.json")
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            # The HF Limite config keeps sliding_window + 1 as an attribute.
            # Its to_dict() gives the serialized value, which this config uses.
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
        elif isinstance(filtered_dict["torch_dtype"], str):
            filtered_dict["torch_dtype"] = getattr(
                torch, filtered_dict["torch_dtype"].split(".")[-1]
            )

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
