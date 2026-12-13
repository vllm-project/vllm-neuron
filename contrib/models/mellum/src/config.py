# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mellum config: the fields of the HF config that the Neuron model reads.

Mellum is a sparse MoE decoder. Each layer has GQA attention with per-head
QK-norm and a top-k softmax router over the experts. The layers alternate
between sliding-window attention and full attention (``layer_types``). Each
attention type has its own RoPE parameters (``rope_parameters`` is keyed by the
layer type): the full-attention layers use YaRN, and the sliding layers use
the default RoPE.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"


def _split_rope_parameters(config_dict: dict) -> tuple[dict, dict]:
    """Return the RoPE parameters for the full and the sliding layers.

    Mellum keys ``rope_parameters`` by the layer type. A flat
    ``rope_parameters`` dict (or a legacy ``rope_theta`` field) applies to both
    layer types.

    Example:
        >>> full, sliding = _split_rope_parameters(
        ...     {"rope_parameters": {"full_attention": {"rope_type": "yarn"},
        ...                          "sliding_attention": {"rope_type": "default"}}}
        ... )
        >>> full["rope_type"], sliding["rope_type"]
        ('yarn', 'default')
    """
    rope_parameters = config_dict.get("rope_parameters") or {}
    if FULL_ATTENTION in rope_parameters or SLIDING_ATTENTION in rope_parameters:
        full = dict(rope_parameters.get(FULL_ATTENTION) or {})
        sliding = dict(rope_parameters.get(SLIDING_ATTENTION) or {})
    else:
        full = dict(rope_parameters)
        sliding = dict(rope_parameters)
    for params in (full, sliding):
        params.setdefault("rope_type", "default")
        if "rope_theta" not in params and "rope_theta" in config_dict:
            params["rope_theta"] = config_dict["rope_theta"]
    return full, sliding


@dataclass
class MellumConfig:
    # Architecture parameters. The defaults are the values of
    # JetBrains/Mellum2.1-12B-A2.5B-Thinking.
    vocab_size: int = 98304
    hidden_size: int = 2304
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # MoE parameters
    num_experts: int = 64
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 896
    norm_topk_prob: bool = True

    # Per-layer attention type and sliding window
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    sliding_window: int | None = 1024
    use_sliding_window: bool = True

    # Per-layer-type RoPE parameters
    full_rope_parameters: dict = field(default_factory=dict)
    sliding_rope_parameters: dict = field(default_factory=dict)

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [FULL_ATTENTION] * self.num_hidden_layers
        if not self.use_sliding_window:
            self.sliding_window = None

    def layer_sliding_window(self, layer_idx: int) -> int | None:
        """Return the sliding window of a layer, or None for a full layer.

        Example:
            >>> MellumConfig(layer_types=["sliding_attention"]).layer_sliding_window(0)
            1024
        """
        if self.layer_types[layer_idx] == SLIDING_ATTENTION:
            return self.sliding_window
        return None

    def first_layer_of_type(self, layer_type: str) -> int | None:
        """Return the index of the first layer of ``layer_type``, or None.

        Example:
            >>> MellumConfig(
            ...     num_hidden_layers=2,
            ...     layer_types=["sliding_attention", "full_attention"],
            ... ).first_layer_of_type("full_attention")
            1
        """
        for idx, lt in enumerate(self.layer_types):
            if lt == layer_type:
                return idx
        return None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | str | dict,
        neuron_config: NeuronConfig | None = None,
    ) -> "MellumConfig":
        """Build a MellumConfig from a HF config (object, JSON path, or dict).

        Example:
            >>> cfg = MellumConfig.from_configs("/path/to/mellum/config.json")
            >>> cfg.full_rope_parameters["rope_type"]
            'yarn'
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # The transformers MellumConfig keeps num_experts as num_local_experts
        # (its attribute_map), so to_dict() has only the second name.
        if "num_experts" not in config_dict and "num_local_experts" in config_dict:
            config_dict["num_experts"] = config_dict["num_local_experts"]

        if "torch_dtype" not in config_dict and "dtype" in config_dict:
            config_dict["torch_dtype"] = config_dict["dtype"]

        full_rope, sliding_rope = _split_rope_parameters(config_dict)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        filtered_dict["full_rope_parameters"] = full_rope
        filtered_dict["sliding_rope_parameters"] = sliding_rope

        torch_dtype = filtered_dict.get("torch_dtype")
        if isinstance(torch_dtype, str):
            filtered_dict["torch_dtype"] = getattr(torch, torch_dtype)
        elif torch_dtype is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
