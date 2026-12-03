# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Mamba Config
============

<-- MODEL-SPECIFIC: All fields in this config are Mamba-1 specific.

Mamba-1 has no attention layers. Each layer has an RMSNorm and a selective
state space mixer. The mixer keeps two recurrent states across forward passes:
the depthwise convolution window and the SSM state.
"""

import json
import math
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class MambaConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 50280
    hidden_size: int = 768
    intermediate_size: int = 1536
    num_hidden_layers: int = 24
    state_size: int = 16
    conv_kernel: int = 4
    time_step_rank: int = 48
    layer_norm_epsilon: float = 1e-5
    residual_in_fp32: bool = True
    use_bias: bool = False
    use_conv_bias: bool = True
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self) -> None:
        if self.time_step_rank in (None, "auto"):
            self.time_step_rank = math.ceil(self.hidden_size / 16)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
        torch_dtype: torch.dtype | None = None,
    ) -> "MambaConfig":
        """Build the config from an HF config, a config dict or a JSON path.

        Args:
            hf_config: The HF ``MambaConfig``, its dict, or a ``config.json``
                path.
            neuron_config: The Neuron config of the engine, or None.
            torch_dtype: The serving dtype. It replaces the checkpoint dtype.

        Returns:
            The model config.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            hf_dtype = getattr(hf_config, "torch_dtype", None)
            if hf_dtype is not None:
                config_dict["torch_dtype"] = hf_dtype
        else:
            config_dict = dict(hf_config)

        # Some checkpoints write "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
        # The serving dtype comes from the engine config, not from the
        # checkpoint. The float32 weights of the checkpoint are cast at load time.
        if torch_dtype is not None:
            filtered_dict["torch_dtype"] = torch_dtype

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
