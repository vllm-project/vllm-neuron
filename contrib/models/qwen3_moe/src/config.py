# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Qwen3-MoE Config
================

<-- MODEL-SPECIFIC: Qwen3-30B-A3B defaults.
48 layers, 32 Q heads / 4 KV heads, head_dim=128, hidden=2048.
Each layer has a sparse MoE block: 128 experts, top-8, expert intermediate 768.
The attention has per-head Q/K RMSNorm before the RoPE (theta 1e6), no bias
and no sliding window.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Qwen3MoeConfig:
    # <-- MODEL-SPECIFIC: Qwen3-30B-A3B architecture parameters
    vocab_size: int = 151936
    hidden_size: int = 2048
    # The dense MLP size. Qwen3-30B-A3B has no dense MLP layer, so the model
    # does not use this value.
    intermediate_size: int = 6144
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MoE parameters
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 768
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = field(default_factory=list)

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Qwen3MoeConfig":
        """Build the config from an HF config object, a dict or a config.json path.

        Three keys need care with transformers 5:

        - ``num_experts``: transformers 5 stores it as ``num_local_experts``
          (``attribute_map``), so ``to_dict()`` lacks it. Without the copy,
          every checkpoint would silently get the 128-expert default.
        - ``rope_theta``: transformers 5 keeps it in ``rope_parameters``.
          ``hoist_rope_parameters`` moves it to the top level.
        - ``torch_dtype``: the implementation computes in BF16. The factory
          has already refused a checkpoint stored in another dtype.

        Args:
            hf_config: The HF config, its ``to_dict()``, or a config.json path.
            neuron_config: The Neuron config of the engine, or None.

        Returns:
            The config of the model.

        Example:
            >>> cfg = Qwen3MoeConfig.from_configs(
            ...     {"num_experts": 8, "rope_parameters": {"rope_theta": 5e5}}
            ... )
            >>> cfg.num_experts, cfg.rope_theta, cfg.torch_dtype
            (8, 500000.0, torch.bfloat16)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # transformers 5 stores some fields under another name and maps the
            # old name with ``attribute_map``, so ``to_dict()`` lacks the field.
            # Read each missing field through the attribute instead.
            for name in cls.__dataclass_fields__:
                if name in ("neuron_config", "torch_dtype"):
                    continue
                if config_dict.get(name) is None:
                    value = getattr(hf_config, name, None)
                    if value is not None:
                        config_dict[name] = value
        else:
            config_dict = dict(hf_config)

        if config_dict.get("num_experts") is None and config_dict.get(
            "num_local_experts"
        ):
            config_dict["num_experts"] = config_dict["num_local_experts"]

        # A key that is present with the value None (transformers 5 writes
        # ``rope_theta: None``, for example) keeps the default. A None head_dim
        # stays: ``__post_init__`` derives it from the hidden size.
        config_dict = {
            k: v for k, v in config_dict.items() if v is not None or k == "head_dim"
        }
        config_dict = hoist_rope_parameters(config_dict)

        field_names = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        filtered["torch_dtype"] = torch.bfloat16
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
