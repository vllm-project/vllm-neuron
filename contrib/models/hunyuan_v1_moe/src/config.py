# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
HunYuan-MoE-V1 Config
=====================

<-- MODEL-SPECIFIC: All fields in this config are HunYuan-MoE-V1-specific.
Hunyuan-A13B-Instruct: 32 layers, 32 Q heads / 8 KV heads, head_dim=128,
hidden=4096. Each layer has 64 routed experts (top-8, softmax, renormalized)
and one shared MLP. The routed experts and the shared MLP both have an
intermediate size of 3072.

Key differences from Qwen3-MoE:
  - QK-norm applied per head AFTER RoPE (query_layernorm / key_layernorm)
  - Dynamic NTK-alpha RoPE: base = rope_theta * alpha ** (Dh / (Dh - 2))
  - One shared MLP in each MoE layer, added to the routed expert output
  - FP32 router weight (mlp.gate.wg)
  - tie_word_embeddings = True
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _uniform(value, name: str, num_layers: int):
    """Return the one value of a per-layer list, or the value itself.

    The checkpoint config gives ``moe_topk``, ``moe_intermediate_size`` and
    ``num_shared_expert`` as one entry per layer.

    Raises:
        ValueError: The list does not have one entry for each layer.
        NotImplementedError: The list has different values for different
            layers.

    Example::

        >>> _uniform([8, 8], "moe_topk", 2)
        8
        >>> _uniform(8, "moe_topk", 2)
        8
    """
    if isinstance(value, (list, tuple)):
        if len(value) != num_layers:
            raise ValueError(
                f"{name} has {len(value)} entries, but the model has "
                f"{num_layers} layers. Give one entry for each layer."
            )
        if len(set(value)) != 1:
            raise NotImplementedError(
                f"{name} has different values for different layers ({value}). "
                "This implementation supports one value for all layers."
            )
        return value[0]
    return value


def compute_rope_base(
    rope_theta: float, rope_alpha: float | None, head_dim: int
) -> float:
    """Return the RoPE base for the dynamic NTK-alpha scaling.

    HunYuan sets ``base = rope_theta * alpha ** (head_dim / (head_dim - 2))``.
    Without an alpha value, the base is ``rope_theta``.

    Example::

        >>> round(compute_rope_base(10000.0, 1000.0, 128) / 1e7, 3)
        1.115
    """
    if not rope_alpha:
        return float(rope_theta)
    return float(rope_theta) * float(rope_alpha) ** (head_dim / (head_dim - 2))


@dataclass
class HunYuanMoEV1Config:
    # <-- MODEL-SPECIFIC: Hunyuan-A13B-Instruct architecture parameters
    vocab_size: int = 128167
    hidden_size: int = 4096
    intermediate_size: int = 3072  # shared MLP
    moe_intermediate_size: int = 3072  # each routed expert
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_alpha: float | None = 1000.0
    num_experts: int = 64
    num_experts_per_tok: int = 8
    num_shared_expert: int = 1
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def rope_base(self) -> float:
        return compute_rope_base(self.rope_theta, self.rope_alpha, self.head_dim)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                hf_config, "dtype", None
            )
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)
        # transformers >= 5 writes the dtype of a checkpoint as "dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        cls._validate(config_dict)
        num_layers = config_dict.get("num_hidden_layers", cls.num_hidden_layers)

        # <-- MODEL-SPECIFIC: transformers >= 5 keeps the RoPE settings in
        # rope_parameters; the checkpoint config keeps them in rope_scaling and
        # rope_theta. hoist_rope_parameters gives the second layout for both.
        config_dict = hoist_rope_parameters(config_dict, ("default", "dynamic"))
        rope_scaling = config_dict.get("rope_scaling") or {}
        rope_theta = config_dict.get("rope_theta")
        if rope_theta is None:
            rope_theta = cls.rope_theta
        rope_alpha = rope_scaling.get("alpha")
        rope_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        rope_type = rope_type or "default"
        if rope_type not in ("default", "dynamic") or (
            rope_type == "dynamic" and not rope_alpha
        ):
            raise NotImplementedError(
                f"RoPE type {rope_type!r} with alpha={rope_alpha!r} is not "
                "supported. Use the dynamic NTK-alpha RoPE or the default RoPE."
            )

        values = {
            "rope_theta": float(rope_theta),
            "rope_alpha": float(rope_alpha) if rope_type == "dynamic" else None,
            "num_experts": _uniform(
                config_dict.get("num_experts", cls.num_experts),
                "num_experts",
                num_layers,
            ),
            "num_experts_per_tok": _uniform(
                config_dict.get(
                    "moe_topk",
                    config_dict.get("num_experts_per_tok", cls.num_experts_per_tok),
                ),
                "moe_topk",
                num_layers,
            ),
            "num_shared_expert": _uniform(
                config_dict.get("num_shared_expert", cls.num_shared_expert),
                "num_shared_expert",
                num_layers,
            ),
        }
        moe_intermediate = config_dict.get("moe_intermediate_size")
        if moe_intermediate is None:
            moe_intermediate = config_dict.get(
                "intermediate_size", cls.moe_intermediate_size
            )
        values["moe_intermediate_size"] = _uniform(
            moe_intermediate, "moe_intermediate_size", num_layers
        )
        head_dim = config_dict.get("head_dim") or config_dict.get("attention_head_dim")
        if head_dim is not None:
            values["head_dim"] = head_dim

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in values and k != "head_dim"
        }
        filtered_dict.update(values)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)

    @staticmethod
    def _validate(config_dict: dict) -> None:
        """Raise if the checkpoint uses a feature that this model does not implement."""
        unsupported = {
            "use_cla": False,
            "use_mla": False,
            "attention_bias": False,
            "mlp_bias": False,
        }
        for key, expected in unsupported.items():
            if bool(config_dict.get(key, expected)) != expected:
                raise NotImplementedError(
                    f"{key}={config_dict[key]!r} is not supported. "
                    f"This implementation needs {key}={expected!r}."
                )
        if config_dict.get("use_qk_norm", True) is not True:
            raise NotImplementedError(
                "use_qk_norm=False is not supported. This implementation "
                "always applies the post-RoPE QK-norm."
            )
        if config_dict.get("use_mixed_mlp_moe", True) is not True:
            raise NotImplementedError(
                "use_mixed_mlp_moe=False is not supported. This implementation "
                "always adds the shared MLP to the routed expert output."
            )
        if config_dict.get("quantization_config") is not None:
            raise NotImplementedError(
                "Quantized HunYuan-MoE-V1 checkpoints are not supported. "
                "Use the BF16 checkpoint."
            )
