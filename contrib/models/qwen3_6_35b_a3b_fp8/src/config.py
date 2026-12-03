# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config for the Qwen3.6-35B-A3B text model.

The checkpoint is a ``Qwen3_5MoeForConditionalGeneration``. This model reads
the ``text_config`` only; the vision tower is not implemented.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: The FP8 block size that the weight loaders read (``weights.BLOCK``).
FP8_BLOCK_SIZE = (128, 128)


@dataclass
class Qwen36MoeConfig:
    # <-- MODEL-SPECIFIC: Text model parameters.
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    # The checkpoint declares interleaved M-RoPE. For text input every M-RoPE
    # axis has the same position, which is the 1-D RoPE that this model uses.
    rope_type: str = "default"
    attn_output_gate: bool = True
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # <-- MODEL-SPECIFIC: Gated DeltaNet (linear attention) parameters.
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128

    # <-- MODEL-SPECIFIC: MoE parameters.
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # The FP8 block size that the config declares, or None. The loader reads
    # the checkpoint tensors to find the FP8 weights (see model.load_weights),
    # so a config whose quantization_config is hidden still loads.
    fp8_block_size: tuple[int, int] | None = None

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = [
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the "
                f"model has {self.num_hidden_layers} layers. Fix the config."
            )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def full_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig | dict | str, neuron_config=None
    ) -> "Qwen36MoeConfig":
        """Build the config from the HF config (or its dict or JSON path).

        Example:
            >>> cfg = Qwen36MoeConfig.from_configs(hf_config, neuron_config)
            >>> cfg.layer_types[3]
            'full_attention'
        """
        top, text = split_config(hf_config)
        text = hoist_rope_parameters(text)
        rope = text.get("rope_parameters") or {}
        if "partial_rotary_factor" in rope:
            text.setdefault("partial_rotary_factor", rope["partial_rotary_factor"])
        names = {f.name for f in cls.__dataclass_fields__.values()}
        values = {k: v for k, v in text.items() if k in names}
        dtype = text.get("torch_dtype") or text.get("dtype") or torch.bfloat16
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        values["torch_dtype"] = dtype
        values["rope_type"] = rope.get("rope_type", "default")
        values["fp8_block_size"] = fp8_block_size(top)
        if neuron_config is not None:
            values["neuron_config"] = neuron_config
        return cls(**values)


def split_config(hf_config) -> tuple[dict, dict]:
    """Return the top-level dict and the text-model dict.

    Example:
        >>> top, text = split_config({"text_config": {"hidden_size": 8}})
        >>> text["hidden_size"]
        8
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            top = json.load(f)
    elif isinstance(hf_config, PretrainedConfig):
        top = hf_config.to_dict()
    else:
        top = dict(hf_config)
    text = top.get("text_config")
    if isinstance(text, PretrainedConfig):
        text = text.to_dict()
    if text is None:
        text = top
    return top, dict(text)


def fp8_block_size(top: dict) -> tuple[int, int] | None:
    """Return the FP8 block size of the quantization config, or None.

    A missing ``quantization_config``, an empty one, or one without a method
    gives None. vLLM turns the override ``{"quantization_config": {}}`` into
    ``{"quant_method": ""}``. Any method other than the 128 x 128 block-scale
    ``fp8`` raises.

    Example:
        >>> fp8_block_size({"quantization_config": {"quant_method": ""}}) is None
        True
    """
    quant = top.get("quantization_config")
    if not quant or not quant.get("quant_method"):
        return None
    if quant.get("quant_method") != "fp8":
        raise ValueError(
            f"Quantization method {quant.get('quant_method')!r} is not "
            "supported. Use the BF16 weights or the FP8 block-scale checkpoint."
        )
    block = quant.get("weight_block_size")
    if block is None or tuple(int(b) for b in block) != FP8_BLOCK_SIZE:
        raise ValueError(
            f"weight_block_size {block!r} is not supported. The loader reads "
            f"FP8 weights with a {FP8_BLOCK_SIZE[0]} x {FP8_BLOCK_SIZE[1]} "
            "block scale."
        )
    return FP8_BLOCK_SIZE
