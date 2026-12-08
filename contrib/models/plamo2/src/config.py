# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
PLaMo-2 Config
==============

<-- MODEL-SPECIFIC: All fields in this config are PLaMo-2-specific.

PLaMo-2 is a hybrid decoder. With ``mamba_step`` 2, the even layers have a
Mamba-2 mixer and the odd layers have an attention mixer. ``is_mamba`` gives
the layer kind with the rule of the HF ``modeling_plamo.is_mamba`` function.

PLaMo-2 1B: 16 layers (8 Mamba, 8 attention), hidden 2048, 16 Q heads and 1 KV
head of size 128, 32 Mamba heads of size 128, a 64-wide SSM state, a 4-tap
conv and tied embeddings.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def is_mamba(layer_idx: int, num_hidden_layers: int, mamba_step: int) -> bool:
    """Return True when layer ``layer_idx`` has a Mamba-2 mixer.

    Example:
        >>> [is_mamba(i, 4, 2) for i in range(4)]
        [True, False, True, False]
    """
    if num_hidden_layers <= mamba_step // 2:
        # The last layer is an attention layer.
        return layer_idx != num_hidden_layers - 1
    return (layer_idx % mamba_step) != (mamba_step // 2)


def _to_torch_dtype(value: Any) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))


@dataclass
class Plamo2Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 100000
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 128
    attention_window_size: int = 2048
    rms_norm_eps: float = 1e-6
    rope_local_theta: float = 10000.0
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Mamba-2 mixer parameters
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_num_heads: int = 32
    mamba_step: int = 2

    # Framework config
    neuron_config: NeuronConfig | None = None
    full_attention_idx: list[int] = field(default_factory=list)

    @property
    def mamba_channels(self) -> int:
        """Width of the Mamba x and z inputs: ``mamba_num_heads * head_dim``."""
        return self.mamba_num_heads * self.head_dim

    @property
    def mamba_dt_dim(self) -> int:
        """Width of the time-step projection: ``max(64, hidden_size // 16)``."""
        return max(64, self.hidden_size // 16)

    def is_mamba(self, layer_idx: int) -> bool:
        return is_mamba(layer_idx, self.num_hidden_layers, self.mamba_step)

    @property
    def mamba_layer_indices(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if self.is_mamba(i)]

    @property
    def attention_layer_indices(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_mamba(i)]

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig = None,
    ):
        """Build the config from the HF config (an object, a dict or a path).

        The checkpoint stores float32 weights. The model serves bfloat16, so a
        float32 (or missing) ``torch_dtype`` becomes bfloat16.

        Example:
            >>> cfg = Plamo2Config.from_configs({"hidden_size_per_head": 64})
            >>> cfg.head_dim, cfg.torch_dtype
            (64, torch.bfloat16)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        # <-- MODEL-SPECIFIC: HF names the head size hidden_size_per_head.
        if "hidden_size_per_head" in config_dict:
            config_dict["head_dim"] = config_dict["hidden_size_per_head"]
        if config_dict.get("full_attention_idx") is None:
            config_dict["full_attention_idx"] = []

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        values = {k: v for k, v in config_dict.items() if k in field_names}

        dtype = _to_torch_dtype(values.get("torch_dtype"))
        if dtype is None or dtype == torch.float32:
            dtype = torch.bfloat16
        values["torch_dtype"] = dtype

        if neuron_config is not None:
            values["neuron_config"] = neuron_config
        return cls(**values)
