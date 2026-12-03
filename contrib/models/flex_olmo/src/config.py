# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
FlexOlmo Config
===============

The fields of the FlexOlmo HF config that the implementation reads.
Reference checkpoint: allenai/FlexOlmo-7x7B-1T.
32 layers, 32 Q heads / 32 KV heads, head_dim=128, hidden=4096.
7 routed experts, top-k 7, no renormalization of the top-k weights.

Differences from the plugin's Qwen3 decoder (``vllm_neuron/model/qwen3``):
  - Post-norm decoder layer. There is no input RMSNorm.
  - Q-norm and K-norm apply to the full projected width (heads * head_dim).
  - Mixture of experts in each layer. There is no dense MLP.
"""

import json
from dataclasses import dataclass

import torch

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _resolve_runtime_dtype() -> torch.dtype | None:
    """Return the dtype that vLLM selected for the model, or None.

    The checkpoint stores float32 weights. vLLM keeps the checkpoint dtype in
    the HF config and puts the requested dtype (``--dtype``) in
    ``model_config.dtype``.
    """
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        return None
    model_config = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_config, "dtype", None) if model_config else None
    return dtype if isinstance(dtype, torch.dtype) else None


@dataclass
class FlexOlmoConfig:
    # allenai/FlexOlmo-7x7B-1T architecture parameters
    vocab_size: int = 100352
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 500000.0
    rope_scaling: dict | None = None
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    num_experts: int = 7
    num_experts_per_tok: int = 7
    norm_topk_prob: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        """Build a FlexOlmoConfig from an HF config object, a dict, or a path.

        The runtime dtype from vLLM has priority over the checkpoint dtype.
        A transformers 5 config keeps ``rope_theta`` under
        ``rope_parameters``; ``hoist_rope_parameters`` moves it to the top
        level.

        Example::

            >>> cfg = FlexOlmoConfig.from_configs({"num_hidden_layers": 2})
            >>> cfg.head_dim
            128
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif hasattr(hf_config, "to_dict"):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        # transformers 5 writes the checkpoint dtype as ``dtype``, and earlier
        # versions as ``torch_dtype``.
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        runtime_dtype = _resolve_runtime_dtype()
        if runtime_dtype is not None:
            filtered_dict["torch_dtype"] = runtime_dtype

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
