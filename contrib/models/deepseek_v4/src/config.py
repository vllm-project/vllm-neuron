# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
DeepSeek-V4 Config
==================

<-- MODEL-SPECIFIC: All fields in this config are DeepSeek-V4-specific.

The config accepts two forms of the same checkpoint config:

- The raw ``config.json`` form (and the vLLM ``DeepseekV4Config``). This form
  has ``compress_ratios``, ``num_hash_layers``, ``qk_rope_head_dim`` and a flat
  ``rope_scaling`` dict.
- The HuggingFace transformers form. This form has ``layer_types``,
  ``compress_rates``, ``mlp_layer_types``, ``partial_rotary_factor`` and a
  nested ``rope_parameters`` dict with ``main`` and ``compress`` entries.

Both forms give the same per-layer compress ratios and the same RoPE values.
"""

import json
import math
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_LAYER_TYPE_TO_RATIO_KEY = {
    "sliding_attention": None,
    "compressed_sparse_attention": "compressed_sparse_attention",
    "heavily_compressed_attention": "heavily_compressed_attention",
}
_DEFAULT_COMPRESS_RATES = {
    "compressed_sparse_attention": 4,
    "heavily_compressed_attention": 128,
}


@dataclass
class DeepseekV4Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 129280
    hidden_size: int = 4096
    num_hidden_layers: int = 43
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1024
    o_groups: int = 8
    o_lora_rank: int = 1024
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Mixture of experts
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 256
    num_experts_per_tok: int = 6
    n_shared_experts: int = 1
    scoring_func: str = "sqrtsoftplus"
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    num_hash_layers: int = 3
    expert_dtype: str | None = "fp4"

    # <-- MODEL-SPECIFIC: Hybrid attention (sliding, CSA, HCA)
    sliding_window: int = 128
    compress_ratios: list[int] = field(default_factory=list)
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512

    # <-- MODEL-SPECIFIC: Manifold-constrained hyper-connections
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # <-- MODEL-SPECIFIC: RoPE. Sliding layers use the main RoPE (plain
    # rope_theta). CSA and HCA layers use the compress RoPE (YaRN at
    # compress_rope_theta).
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    yarn_factor: float | None = 16.0
    yarn_original_max_position_embeddings: int = 65536
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if not self.compress_ratios:
            raise ValueError(
                "DeepSeek-V4 config has no per-layer compress ratio. Supply "
                "compress_ratios or layer_types in the model config."
            )
        if len(self.compress_ratios) < self.num_hidden_layers:
            raise ValueError(
                f"DeepSeek-V4 config has {len(self.compress_ratios)} compress "
                f"ratios for {self.num_hidden_layers} layers. Supply one ratio "
                "for each decoder layer."
            )
        self.compress_ratios = [int(r) for r in self.compress_ratios]

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            # The HF config keeps qk_rope_head_dim as a runtime attribute that
            # to_dict() does not export.
            if getattr(hf_config, "qk_rope_head_dim", None) is not None:
                config_dict["qk_rope_head_dim"] = hf_config.qk_rope_head_dim
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = normalize_config_dict(config_dict)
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


def normalize_config_dict(config_dict: dict) -> dict:
    """Convert a raw or an HF DeepSeek-V4 config dict to the flat form of this model.

    The function derives ``compress_ratios``, ``num_hash_layers``,
    ``qk_rope_head_dim`` and the flat YaRN fields. It does not change the
    input dict.

    Args:
        config_dict: The config dict in the raw form or in the HF form.

    Returns:
        A new dict with the flat fields of ``DeepseekV4Config``.

    Example:
        >>> d = normalize_config_dict({"compress_ratios": [0, 4, 128],
        ...     "num_hidden_layers": 3, "rope_scaling": {"type": "yarn",
        ...     "factor": 16, "original_max_position_embeddings": 65536,
        ...     "beta_fast": 32, "beta_slow": 1}})
        >>> d["compress_ratios"], d["yarn_factor"]
        ([0, 4, 128], 16.0)
    """
    d = dict(config_dict)
    if isinstance(d.get("text_config"), dict):
        d.update(d["text_config"])
    num_layers = d.get("num_hidden_layers")

    # Per-layer compress ratios.
    if not d.get("compress_ratios") and d.get("layer_types"):
        rates = dict(_DEFAULT_COMPRESS_RATES)
        rates.update(d.get("compress_rates") or {})
        ratios = []
        for layer_type in d["layer_types"]:
            if layer_type not in _LAYER_TYPE_TO_RATIO_KEY:
                raise ValueError(
                    f"Layer type {layer_type!r} is not a DeepSeek-V4 layer type. "
                    f"Use one of {sorted(_LAYER_TYPE_TO_RATIO_KEY)}."
                )
            key = _LAYER_TYPE_TO_RATIO_KEY[layer_type]
            ratios.append(0 if key is None else int(rates[key]))
        d["compress_ratios"] = ratios
    if d.get("compress_ratios") and num_layers is not None:
        # The raw config also lists the ratio of the next-token prediction
        # layer. Keep the decoder layers only.
        d["compress_ratios"] = list(d["compress_ratios"][:num_layers])

    # Hash-routed layers.
    if d.get("num_hash_layers") is None and d.get("mlp_layer_types"):
        d["num_hash_layers"] = sum(1 for t in d["mlp_layer_types"] if t == "hash_moe")

    # Partial rotary dimension.
    if d.get("qk_rope_head_dim") is None and d.get("partial_rotary_factor"):
        d["qk_rope_head_dim"] = int(d["head_dim"] * d["partial_rotary_factor"])

    # RoPE parameters.
    rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
    if isinstance(rope.get("main"), dict) and isinstance(rope.get("compress"), dict):
        main, compress = rope["main"], rope["compress"]
        if main.get("rope_theta") is not None:
            d["rope_theta"] = main["rope_theta"]
        if compress.get("rope_theta") is not None:
            d["compress_rope_theta"] = compress["rope_theta"]
        yarn = compress
    else:
        yarn = rope
    rope_type = yarn.get("rope_type", yarn.get("type"))
    if rope_type == "yarn" or (rope_type is None and yarn.get("factor") is not None):
        d["yarn_factor"] = float(yarn["factor"])
        d["yarn_original_max_position_embeddings"] = int(
            yarn["original_max_position_embeddings"]
        )
        d["yarn_beta_fast"] = float(yarn.get("beta_fast", 32.0))
        d["yarn_beta_slow"] = float(yarn.get("beta_slow", 1.0))
    elif rope_type in ("default", None):
        d["yarn_factor"] = None
    else:
        raise ValueError(
            f"RoPE type {rope_type!r} is not supported for the DeepSeek-V4 "
            "compress RoPE. Use 'yarn' or 'default'."
        )
    return d


def compute_inv_freq(
    dim: int,
    base: float,
    yarn_factor: float | None = None,
    original_max_position_embeddings: int = 65536,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute the RoPE inverse frequencies, with optional YaRN scaling.

    YaRN follows the DeepSeek-V4 reference: no attention mscale is applied.

    Args:
        dim: The rotary dimension (an even number).
        base: The RoPE base (theta).
        yarn_factor: The YaRN scaling factor. ``None`` gives plain RoPE.
        original_max_position_embeddings: The YaRN original context length.
        beta_fast: The YaRN fast correction value.
        beta_slow: The YaRN slow correction value.
        device: The device of the result. ``None`` gives a CPU tensor.

    Returns:
        A float32 tensor with ``dim // 2`` inverse frequencies.

    Example:
        >>> compute_inv_freq(64, 10000.0).shape
        torch.Size([32])
    """
    exponent = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
    freqs = 1.0 / (base**exponent)
    if yarn_factor is None or yarn_factor <= 1.0:
        return freqs

    def correction_dim(num_rotations: float) -> float:
        return (
            dim
            * math.log(original_max_position_embeddings / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    index = torch.arange(dim // 2, dtype=torch.float32, device=device)
    ramp = (index - low) / (high - low)
    smooth = 1.0 - torch.clamp(ramp, 0.0, 1.0)
    return freqs / yarn_factor * (1.0 - smooth) + freqs * smooth
