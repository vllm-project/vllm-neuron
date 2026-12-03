# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
FalconMamba Config
==================

<-- MODEL-SPECIFIC: All fields in this config are FalconMamba specific.

FalconMamba is a Mamba-1 model without attention. Each layer has an RMSNorm
and a selective state space mixer with a residual add. The mixer applies a
weightless RMSNorm to its time step, B and C projections. The mixer keeps two
recurrent states across forward passes: the depthwise convolution window and
the SSM state.
"""

import json
import math
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class FalconMambaConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (tiiuae/falcon-mamba-7b)
    vocab_size: int = 65024
    hidden_size: int = 4096
    intermediate_size: int | None = None
    expand: int = 2
    num_hidden_layers: int = 64
    state_size: int = 16
    conv_kernel: int = 4
    time_step_rank: int | str = "auto"
    layer_norm_epsilon: float = 1e-5
    mixer_rms_eps: float = 1e-6
    residual_in_fp32: bool = True
    use_bias: bool = False
    use_conv_bias: bool = True
    hidden_act: str = "silu"
    # The HF config class ties the embeddings by default. The config.json of
    # falcon-mamba-7b sets tie_word_embeddings to false.
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = int(self.expand * self.hidden_size)
        if self.time_step_rank in (None, "auto"):
            self.time_step_rank = math.ceil(self.hidden_size / 16)
        self.time_step_rank = int(self.time_step_rank)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
        torch_dtype: torch.dtype | None = None,
    ) -> "FalconMambaConfig":
        """Build the config from an HF config, a config dict or a JSON path.

        Args:
            hf_config: The HF ``FalconMambaConfig``, its dict, or a
                ``config.json`` path.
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
            hf_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if hf_dtype is not None:
                config_dict["torch_dtype"] = hf_dtype
        else:
            config_dict = dict(hf_config)

        # transformers 5 writes "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }

        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        # The serving dtype comes from the engine config, not from the
        # checkpoint.
        if torch_dtype is not None:
            filtered_dict["torch_dtype"] = torch_dtype

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
