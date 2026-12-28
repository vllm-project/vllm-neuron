# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Text config of ERNIE 4.5 VL MoE.

The text stack has these properties:

- Layer 0 is a dense SwiGLU MLP. Layers 1 to 27 are MoE layers.
- Each MoE layer has a text expert set and a vision expert set. Each set has
  its own router. The layer sends an image patch token (``im_patch_id``) to
  the vision set and each other token to the text set.
- Each MoE layer also has shared experts that apply to all tokens.
- RoPE rotates interleaved pairs (GPT-J style).
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _as_pair(value, name: str) -> list:
    """Return a two-item [text, vision] list for a scalar or list config value."""
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return [value[0], value[0]]
        if len(value) != 2:
            raise ValueError(
                f"{name} has {len(value)} items. Set one item, or two items "
                f"for the text and vision expert sets."
            )
        return list(value)
    return [value, value]


@dataclass
class Ernie4_5_VLMoeConfig:
    # Architecture parameters
    vocab_size: int = 103424
    hidden_size: int = 2560
    intermediate_size: int = 12288
    num_hidden_layers: int = 28
    num_attention_heads: int = 20
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    tie_word_embeddings: bool = True
    use_bias: bool = False
    hidden_act: str = "silu"
    torch_dtype: torch.dtype = torch.bfloat16

    # MoE parameters. Item 0 is the text expert set and item 1 is the vision
    # expert set.
    moe_num_experts: list | int = 64
    moe_intermediate_size: list | int = 1536
    moe_k: int = 6
    moe_num_shared_experts: int = 2
    moe_layer_start_index: list | int = 1
    moe_layer_end_index: list | int = 29
    moe_layer_interval: int = 1
    moe_use_aux_free: bool = True
    moe_norm_min: float = 1e-12

    # Token id of an image or video patch placeholder.
    im_patch_id: int = 100295

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.moe_num_experts = _as_pair(self.moe_num_experts, "moe_num_experts")
        self.moe_intermediate_size = _as_pair(
            self.moe_intermediate_size, "moe_intermediate_size"
        )

    @property
    def moe_start(self) -> int:
        """First MoE layer index (HF uses the minimum of the list)."""
        s = self.moe_layer_start_index
        return min(s) if isinstance(s, (list, tuple)) else s

    @property
    def moe_end(self) -> int:
        """Last MoE layer index (HF uses the maximum of the list)."""
        e = self.moe_layer_end_index
        return max(e) if isinstance(e, (list, tuple)) else e

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True if layer ``layer_idx`` is a MoE layer.

        This is the same condition as the HF decoder layer.

        Example:
            >>> Ernie4_5_VLMoeConfig().is_moe_layer(0)
            False
        """
        return (
            layer_idx + 1
        ) % self.moe_layer_interval == 0 and self.moe_start <= layer_idx <= self.moe_end

    @property
    def shared_intermediate_size(self) -> int:
        """Intermediate size of the fused shared experts."""
        return self.moe_intermediate_size[0] * self.moe_num_shared_experts

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # A nested text_config (transformers-native layout) holds the text
        # stack fields. Top-level keys win.
        text_config = config_dict.get("text_config")
        if isinstance(text_config, PretrainedConfig):
            text_config = text_config.to_dict()
        if isinstance(text_config, dict):
            config_dict = {**text_config, **config_dict}

        # transformers 5 writes the dtype under "dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
