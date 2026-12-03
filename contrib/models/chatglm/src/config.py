# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
ChatGLM Config
==============

<-- MODEL-SPECIFIC: All fields in this config are ChatGLM-specific.

ChatGLM2 and ChatGLM3 use the Megatron field names (``num_layers``,
``ffn_hidden_size``, ``multi_query_group_num``, ``kv_channels``). This config
keeps those names, so the loader and the model use one term for each value.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class ChatGLMConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (ChatGLM3-6B defaults)
    padded_vocab_size: int = 65024
    hidden_size: int = 4096
    ffn_hidden_size: int = 13696
    num_layers: int = 28
    num_attention_heads: int = 32
    multi_query_attention: bool = True
    multi_query_group_num: int = 2
    kv_channels: int = 128
    seq_length: int = 8192
    layernorm_epsilon: float = 1e-5
    rmsnorm: bool = True
    post_layer_norm: bool = True
    add_bias_linear: bool = False
    add_qkv_bias: bool = True
    apply_residual_connection_post_layernorm: bool = False
    original_rope: bool = True
    rope_ratio: float = 1.0

    # The checkpoint is FP16. The Neuron kernels use BF16, so the model casts
    # the weights to BF16 at load time. This is a dtype choice, not quantization.
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def vocab_size(self) -> int:
        return self.padded_vocab_size

    @property
    def head_dim(self) -> int:
        return self.kv_channels

    @property
    def num_key_value_heads(self) -> int:
        if self.multi_query_attention:
            return self.multi_query_group_num
        return self.num_attention_heads

    @property
    def rotary_dim(self) -> int:
        # ChatGLM rotates the first half of each head only.
        return self.kv_channels // 2

    @property
    def rope_theta(self) -> float:
        return 10000.0 * self.rope_ratio

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a ``config.json`` path or a dict.

        vLLM passes its own ``ChatGLMConfig`` (a ``PretrainedConfig``). The
        function keeps the fields of this dataclass and ignores the others.

        Example:
            >>> cfg = ChatGLMConfig.from_configs({"num_layers": 2})
            >>> cfg.num_layers, cfg.torch_dtype
            (2, torch.bfloat16)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        # Always compute in BF16. The FP16 value in the checkpoint config only
        # describes the storage dtype.
        filtered_dict["torch_dtype"] = torch.bfloat16

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
