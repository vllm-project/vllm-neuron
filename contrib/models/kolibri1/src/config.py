# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kolibri 1 Config
================

The dataclass that the model reads. ``hf_config.py`` has the Hugging Face
config class.

<-- MODEL-SPECIFIC: Kolibri 1 has 50 layers, 48 Q heads and 4 KV heads with
head_dim 128, hidden size 2560, and 384 routed experts (top 6) plus one shared
expert in each layer. Differences from Qwen3-MoE:
  - layer_types: the sliding-window layers use RoPE. The full-attention
    layers use no positional encoding (NoPE).
  - Sigmoid router. The selection bias changes only the top-k selection.
  - Sandwich norms after the attention and after the MoE.
  - Block FP8 checkpoint weights ([128, 128] blocks). The checkpoint stores
    the LM head in BF16. The model computes the LM head in float32.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

from .hf_config import quantization_dict

_SLIDING = "sliding_attention"
_FULL = "full_attention"


def _to_dtype(value) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))


@dataclass
class Kolibri1Config:
    # <-- MODEL-SPECIFIC: Kolibri 1 architecture parameters
    vocab_size: int = 128000
    hidden_size: int = 2560
    num_hidden_layers: int = 50
    num_attention_heads: int = 48
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    sliding_window: int = 513
    layer_types: list[str] = field(default_factory=list)
    num_experts: int = 384
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = False
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    head_dtype: torch.dtype = torch.float32
    # Block shape of the FP8 weight scales. None means a BF16 checkpoint.
    fp8_block_size: tuple[int, int] | None = None

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if not self.layer_types:
            self.layer_types = [
                _FULL if (i + 1) % 5 == 0 else _SLIDING
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model has "
                f"{self.num_hidden_layers} layers. Give one entry for each layer."
            )
        unknown = set(self.layer_types) - {_SLIDING, _FULL}
        if unknown:
            raise ValueError(
                f"layer_types contains unsupported values {sorted(unknown)}. "
                f"Use only '{_SLIDING}' and '{_FULL}'."
            )
        if _SLIDING in self.layer_types and (
            self.sliding_window is None or self.sliding_window <= 0
        ):
            raise ValueError(
                f"Sliding-attention layers need a positive sliding_window, got "
                f"{self.sliding_window}. Set sliding_window in the model config."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={self.hidden_act!r} is not supported for Kolibri 1. "
                "Use 'silu'."
            )
        if self.fp8_block_size is not None:
            block = tuple(int(b) for b in self.fp8_block_size)
            if len(block) != 2 or min(block) <= 0:
                raise ValueError(
                    f"Kolibri 1 needs a 2-D block size for the FP8 weight scales, "
                    f"got {self.fp8_block_size!r}. Use a checkpoint with "
                    "weight_block_size [128, 128]."
                )
            self.fp8_block_size = block
        self.torch_dtype = _to_dtype(self.torch_dtype) or torch.bfloat16
        self.head_dtype = _to_dtype(self.head_dtype) or self.torch_dtype

    def is_sliding(self, layer_idx: int) -> bool:
        """Return True when the layer uses sliding-window attention with RoPE."""
        return self.layer_types[layer_idx] == _SLIDING

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # transformers >= 5 writes "dtype", older versions write "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        # A cleared quantization_config ({} or {"quant_method": ""}) leaves the
        # block size in fp8_weight_block_size. An uncleared one gives it here.
        block = config_dict.get("fp8_weight_block_size")
        quant = quantization_dict(config_dict.get("quantization_config"))
        method = quant.get("quant_method")
        if method:
            if method != "fp8" or not quant.get("weight_block_size"):
                raise ValueError(
                    f"Kolibri 1 supports block FP8 and BF16 checkpoints only, got "
                    f"quant_method={method!r} and weight_block_size="
                    f"{quant.get('weight_block_size')!r}. Use a checkpoint with "
                    "quant_method 'fp8' and 2-D blocks, or a BF16 checkpoint."
                )
            block = quant["weight_block_size"]
        config_dict["fp8_block_size"] = None if block is None else tuple(block)

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
