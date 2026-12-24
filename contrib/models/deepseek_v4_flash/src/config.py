# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V4-Flash configuration.

The configuration accepts two forms of the model configuration:

- The raw checkpoint ``config.json``. This form has ``compress_ratios``,
  ``rope_scaling``, ``num_hash_layers`` and ``qk_rope_head_dim``.
- The HuggingFace ``DeepseekV4Config``. This form has ``layer_types``,
  ``mlp_layer_types`` and a nested ``rope_parameters`` dictionary.

Both forms give the same ``DeepseekV4FlashConfig``.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SLIDING = "sliding_attention"
CSA = "compressed_sparse_attention"
HCA = "heavily_compressed_attention"
_RATIO_TO_TYPE = {0: SLIDING, 4: CSA, 128: HCA}


@dataclass
class YarnParams:
    """YaRN parameters of the ``compress`` rotary embedding."""

    theta: float = 160000.0
    factor: float = 16.0
    original_max_position_embeddings: int = 65536
    beta_fast: float = 32.0
    beta_slow: float = 1.0


@dataclass
class DeepseekV4FlashConfig:
    """Architecture parameters of DeepSeek-V4-Flash.

    Example:
        >>> cfg = DeepseekV4FlashConfig.from_configs("/path/to/config.json")
        >>> cfg.compress_ratios[2]  # doctest: +SKIP
        4
    """

    vocab_size: int = 129280
    hidden_size: int = 4096
    num_hidden_layers: int = 43
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1024
    o_groups: int = 8
    o_lora_rank: int = 1024
    sliding_window: int = 128
    compress_ratios: list[int] = field(default_factory=list)
    mlp_is_hash: list[bool] = field(default_factory=list)
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    n_routed_experts: int = 256
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2048
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 1.5
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    yarn: YarnParams = field(default_factory=YarnParams)
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    @property
    def window_width(self) -> list[int]:
        """Return the compressor projection width of each layer (0 if none)."""
        width = {0: 0, 4: 2 * self.head_dim, 128: self.head_dim}
        return [width[r] for r in self.compress_ratios]

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "DeepseekV4FlashConfig":
        """Build the configuration from a HF config, a dictionary or a path.

        Example:
            >>> cfg = DeepseekV4FlashConfig.from_configs(hf_config, NeuronConfig())
        """
        raw = _to_dict(hf_config)
        n_layers = int(raw["num_hidden_layers"])
        kwargs = {
            name: raw[name]
            for name in cls.__dataclass_fields__
            if name in raw and name not in _DERIVED_FIELDS
        }
        kwargs["compress_ratios"] = _compress_ratios(raw, n_layers)
        kwargs["mlp_is_hash"] = _mlp_is_hash(raw, n_layers)
        kwargs["qk_rope_head_dim"] = _rope_dim(raw)
        kwargs["rope_theta"], kwargs["yarn"] = _rope_params(raw)
        kwargs["torch_dtype"] = _dtype(raw.get("torch_dtype", raw.get("dtype")))
        kwargs["neuron_config"] = neuron_config
        return cls(**kwargs)


_DERIVED_FIELDS = {
    "compress_ratios",
    "mlp_is_hash",
    "qk_rope_head_dim",
    "rope_theta",
    "yarn",
    "torch_dtype",
    "neuron_config",
}


def _to_dict(hf_config) -> dict:
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        raw = hf_config.to_dict()
        for name in ("layer_types", "mlp_layer_types", "rope_parameters"):
            if getattr(hf_config, name, None) is not None:
                raw[name] = getattr(hf_config, name)
        raw["qk_rope_head_dim"] = getattr(hf_config, "qk_rope_head_dim", None)
        raw["torch_dtype"] = getattr(hf_config, "dtype", None) or raw.get("torch_dtype")
        return raw
    return dict(hf_config)


def _compress_ratios(raw: dict, n_layers: int) -> list[int]:
    if raw.get("layer_types"):
        rates = raw.get("compress_rates") or {CSA: 4, HCA: 128}
        rates = {SLIDING: 0, **rates}
        ratios = [int(rates[t]) for t in raw["layer_types"]]
    elif raw.get("compress_ratios"):
        ratios = [int(r) for r in raw["compress_ratios"]]
    else:
        raise ValueError(
            "The model config has no layer_types and no compress_ratios. "
            "Use the config.json of a DeepSeek-V4 checkpoint."
        )
    ratios = ratios[:n_layers]
    bad = [r for r in ratios if r not in _RATIO_TO_TYPE]
    if len(ratios) != n_layers or bad:
        raise ValueError(
            f"The layer compression ratios {ratios} are not valid. Each of the "
            f"{n_layers} layers must have a ratio of 0, 4 or 128."
        )
    return ratios


def _mlp_is_hash(raw: dict, n_layers: int) -> list[bool]:
    if raw.get("mlp_layer_types"):
        return [t == "hash_moe" for t in raw["mlp_layer_types"][:n_layers]]
    n_hash = int(raw.get("num_hash_layers", 3))
    return [i < n_hash for i in range(n_layers)]


def _rope_dim(raw: dict) -> int:
    if raw.get("qk_rope_head_dim"):
        return int(raw["qk_rope_head_dim"])
    factor = raw.get("partial_rotary_factor") or 0.125
    return int(raw["head_dim"] * factor)


def _rope_params(raw: dict) -> tuple[float, YarnParams]:
    nested = raw.get("rope_parameters") or {}
    if isinstance(nested.get("compress"), dict):
        main, comp = nested["main"], nested["compress"]
        theta = float(main["rope_theta"])
        comp_theta = float(comp["rope_theta"])
    else:
        # The vLLM config keeps one flat yarn dictionary in rope_parameters.
        # Its rope_theta is the main theta. The compress theta is in
        # compress_rope_theta.
        comp = raw.get("rope_scaling") or nested
        theta = float(raw.get("rope_theta") or comp.get("rope_theta") or 10000.0)
        comp_theta = float(raw.get("compress_rope_theta", 160000.0))
    rope_type = comp.get("rope_type", comp.get("type"))
    if rope_type != "yarn":
        raise ValueError(
            f"The compress rotary embedding type is {rope_type!r}. Only 'yarn' "
            f"is supported."
        )
    attention_factor = comp.get("attention_factor", 1.0)
    if attention_factor not in (None, 1.0):
        raise ValueError(
            f"The yarn attention_factor is {attention_factor}. Only 1.0 is "
            f"supported, because the model does not scale cos and sin."
        )
    yarn = YarnParams(
        theta=comp_theta,
        factor=float(comp["factor"]),
        original_max_position_embeddings=int(comp["original_max_position_embeddings"]),
        beta_fast=float(comp.get("beta_fast") or 32),
        beta_slow=float(comp.get("beta_slow") or 1),
    )
    return theta, yarn


def _dtype(value) -> torch.dtype:
    if value is None:
        return torch.bfloat16
    if isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))
