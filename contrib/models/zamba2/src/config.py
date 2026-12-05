# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Zamba2 Config
=============

<-- MODEL-SPECIFIC: All fields in this config are Zamba2-specific.

Zamba2 is a hybrid model. Each layer has a Mamba2 mixer. Some layers (the
hybrid layers) also run a shared transformer block before the mixer. The
shared blocks alternate between ``num_mem_blocks`` weight sets, and each
hybrid layer has its own LoRA adapter on the shared gate and up projection.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Zamba2Config:
    # <-- MODEL-SPECIFIC: Architecture parameters (Zamba2-7B defaults)
    vocab_size: int = 32000
    hidden_size: int = 3584
    intermediate_size: int = 14336
    num_hidden_layers: int = 81
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    attention_head_dim: int = 224
    attention_hidden_size: int = 7168
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    use_mem_rope: bool = True
    use_long_context: bool = False
    hidden_act: str = "gelu"
    tie_word_embeddings: bool = True
    add_bias_linear: bool = False
    hybrid_layer_ids: list[int] = field(default_factory=list)
    num_mem_blocks: int = 2
    use_shared_attention_adapter: bool = False
    use_shared_mlp_adapter: bool = True
    adapter_rank: int = 128

    # <-- MODEL-SPECIFIC: Mamba2 mixer
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_headdim: int = 64
    mamba_ngroups: int = 2
    n_mamba_heads: int = 112
    use_conv_bias: bool = True
    time_step_min: float = 0.001
    chunk_size: int = 256

    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def mamba_intermediate_size(self) -> int:
        return self.mamba_expand * self.hidden_size

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ) -> "Zamba2Config":
        """Build the config from an HF config, a ``config.json`` path or a dict.

        Example:
            >>> cfg = Zamba2Config.from_configs({"hidden_size": 64})
            >>> cfg.hidden_size, cfg.torch_dtype
            (64, torch.bfloat16)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "dtype", None)
            if dtype is None:
                dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # The Zamba2 config file has no dtype key. Use the BF16 default then.
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
            if config_dict.get("dtype") is not None:
                filtered_dict["torch_dtype"] = config_dict["dtype"]
        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
