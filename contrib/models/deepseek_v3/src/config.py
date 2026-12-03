# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
DeepSeek-V3 Config
==================

<-- MODEL-SPECIFIC: The fields of the DeepSeek-V3 decoder
(``DeepseekV3ForCausalLM``, ``model_type`` ``deepseek_v3``).

The decoder uses multi-head latent attention (MLA) with a query LoRA
(``q_lora_rank``) or a direct query projection (``q_lora_rank`` None), YaRN
RoPE, and a mixture of experts (MoE) with shared experts and a group-limited
``noaux_tc`` router. The first ``first_k_dense_replace`` layers use a dense
MLP. The defaults are the values of ``ByteDance-Seed/academic-ds-9B``.

The HF config sets ``head_dim`` to ``qk_rope_head_dim``. This config does not
read ``head_dim``. It derives each attention width from the MLA fields.
"""

import json
import math
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

_DEFAULT_ROPE_KEYS = {"rope_type", "type", "rope_theta"}


def normalize_rope_scaling(rope_scaling: dict | None) -> dict | None:
    """Return the RoPE scaling dict with a ``rope_type`` key, or None.

    transformers >= 5 puts a dict such as
    ``{"rope_theta": 10000.0, "rope_type": "default"}`` in ``rope_scaling``
    when the checkpoint has no RoPE scaling. This dict applies no scaling, so
    the function returns None for it. Otherwise it returns a copy with the
    old ``type`` key renamed to ``rope_type`` and without ``rope_theta``.

    Example::

        >>> normalize_rope_scaling({"rope_theta": 1e4, "rope_type": "default"})
        >>> normalize_rope_scaling({"type": "yarn", "factor": 40})
        {'factor': 40, 'rope_type': 'yarn'}
    """
    if not rope_scaling:
        return None
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
    if rope_type == "default" and set(rope_scaling) <= _DEFAULT_ROPE_KEYS:
        return None
    scaling = {k: v for k, v in rope_scaling.items() if k not in ("type", "rope_theta")}
    scaling["rope_type"] = rope_type
    return scaling


def config_dtype(config) -> torch.dtype | str | None:
    """Return the dtype that a config declares, or None.

    transformers >= 5 names the field ``dtype``. An older config, a plain dict
    or a namespace can use ``torch_dtype``.
    """
    if isinstance(config, dict):
        return config.get("dtype") or config.get("torch_dtype")
    return getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)


def yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    """Return the YaRN magnitude scale ``0.1 * mscale * ln(scale) + 1``."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


@dataclass
class DeepseekV3Config:
    # <-- MODEL-SPECIFIC: Decoder geometry (academic-ds-9B values)
    vocab_size: int = 129280
    hidden_size: int = 2048
    intermediate_size: int = 10944
    moe_intermediate_size: int = 1408
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"
    attention_bias: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MLA geometry
    q_lora_rank: int | None = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128

    # <-- MODEL-SPECIFIC: MoE geometry and router
    n_routed_experts: int = 64
    num_experts_per_tok: int = 8
    n_shared_experts: int = 2
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    topk_method: str = "noaux_tc"
    scoring_func: str = "sigmoid"
    n_group: int = 8
    topk_group: int = 4
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        self.rope_scaling = normalize_rope_scaling(self.rope_scaling)
        if self.n_group is None:
            self.n_group = 1
        if self.topk_group is None:
            self.topk_group = 1

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_cache_dim(self) -> int:
        # The latent cache holds [normed compressed KV | roped k_pe].
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def rope_type(self) -> str:
        if self.rope_scaling is None:
            return "default"
        return self.rope_scaling["rope_type"]

    @property
    def softmax_scale(self) -> float:
        """Score scale of the HF ``DeepseekV3Attention`` (``yarn_apply_mscale``).

        ``qk_head_dim ** -0.5``, times ``yarn_get_mscale(factor,
        mscale_all_dim) ** 2`` when the YaRN config sets ``mscale_all_dim``.
        """
        scale = self.qk_head_dim**-0.5
        if self.rope_type == "yarn":
            mscale_all_dim = self.rope_scaling.get("mscale_all_dim", 0)
            if mscale_all_dim:
                mscale = yarn_get_mscale(self.rope_scaling["factor"], mscale_all_dim)
                scale = scale * mscale * mscale
        return scale

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.n_routed_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from the HF config (or a config.json path or dict).

        Example:
            >>> cfg = DeepseekV3Config.from_configs(hf_config)  # doctest: +SKIP
            >>> cfg.kv_cache_dim  # doctest: +SKIP
            576
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
            dtype = config_dtype(config_dict)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = config_dtype(hf_config)
        else:
            config_dict = dict(hf_config)
            dtype = config_dtype(config_dict)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype

        # A None rope_theta or rope_scaling would stop hoist_rope_parameters
        # from filling them in from rope_parameters.
        for key in ("rope_theta", "rope_scaling"):
            if key in config_dict and config_dict[key] is None:
                config_dict.pop(key)
        config_dict = hoist_rope_parameters(config_dict, ("default", "yarn"))
        rope_scaling = config_dict.get("rope_scaling")
        if isinstance(rope_scaling, dict) and "rope_theta" in rope_scaling:
            if config_dict.get("rope_theta") is None:
                config_dict["rope_theta"] = rope_scaling["rope_theta"]
        if config_dict.get("rope_theta") is None:
            config_dict.pop("rope_theta", None)
        # transformers >= 5 can name the routed experts num_local_experts.
        if config_dict.get("n_routed_experts") is None:
            for alias in ("num_local_experts", "num_experts"):
                if config_dict.get(alias) is not None:
                    config_dict["n_routed_experts"] = config_dict[alias]
                    break

        # A None value takes the field default, except for the two fields where
        # None has a meaning: q_lora_rank (a direct q_proj) and rope_scaling
        # (default RoPE).
        keep_none = ("q_lora_rank", "rope_scaling")
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and (v is not None or k in keep_none)
        }

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
