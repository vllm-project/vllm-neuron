# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoeShared model config.

Reference checkpoint: ``ibm-research/moe-7b-1b-active-shared-experts``.
40 layers, 12 Q heads and 4 KV heads, head_dim 128, hidden size 1536.
62 routed experts (top-6, intermediate size 512) and one shared expert
(intermediate size 1024) in each layer.

Differences from Llama:
  - The embedding output is multiplied by ``embedding_multiplier``.
  - The softmax scale is ``attention_multiplier``, not ``head_dim ** -0.5``.
  - Each residual branch is multiplied by ``residual_multiplier``.
  - The logits are divided by ``logits_scaling``.
  - The router does top-k on the logits, then a softmax over the top-k values.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _resolve_dtype(config_dict: dict) -> torch.dtype:
    """Return the serving dtype.

    The checkpoint stores float32 weights and its config has no torch_dtype.
    Use the dtype of the current vLLM model config first (``--dtype``), then
    the torch_dtype of the HF config, then bfloat16.

    Example:
        >>> _resolve_dtype({})  # no vLLM config, no HF dtype
        torch.bfloat16
    """
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config else None
        dtype = getattr(model_config, "dtype", None) if model_config else None
        if isinstance(dtype, torch.dtype):
            return dtype
    except Exception:  # noqa: BLE001 - no vLLM config outside an engine
        pass

    dtype = config_dict.get("torch_dtype") or config_dict.get("dtype")
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    if isinstance(dtype, torch.dtype):
        return dtype
    return torch.bfloat16


@dataclass
class GraniteMoeSharedConfig:
    # Architecture parameters. The defaults are the values of
    # ibm-research/moe-7b-1b-active-shared-experts.
    vocab_size: int = 50257
    hidden_size: int = 1536
    intermediate_size: int = 512
    shared_intermediate_size: int = 1024
    num_hidden_layers: int = 40
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int | None = None
    num_local_experts: int = 62
    num_experts_per_tok: int = 6
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    embedding_multiplier: float = 12.0
    attention_multiplier: float = 0.0078125
    residual_multiplier: float = 0.22
    logits_scaling: float = 6.0
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config (object, dict or JSON path)."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # transformers 5 keeps rope_theta in rope_parameters.
        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        filtered_dict["torch_dtype"] = _resolve_dtype(config_dict)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
