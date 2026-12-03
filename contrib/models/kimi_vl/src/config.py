# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kimi-VL Text Config
===================

<-- MODEL-SPECIFIC: The fields in this config describe the DeepSeek-V3 style
text decoder of Kimi-VL (``text_config`` in the HF checkpoint).

The decoder uses multi-head latent attention (MLA) and a mixture of experts
(MoE) with shared experts. The first ``first_k_dense_replace`` layers use a
dense MLP.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

_DEFAULT_ROPE_KEYS = {"rope_type", "type", "rope_theta"}


def normalize_rope_scaling(rope_scaling: dict | None) -> dict | None:
    """Return ``None`` when ``rope_scaling`` describes default RoPE.

    transformers >= 5 puts a dict such as
    ``{"rope_theta": 800000.0, "rope_type": "default"}`` in ``rope_scaling``
    when the checkpoint has no RoPE scaling. This dict applies no scaling.
    The function returns a copy of each other dict without a change.

    Example::

        >>> normalize_rope_scaling({"rope_theta": 8e5, "rope_type": "default"})
        >>> normalize_rope_scaling({"type": "yarn", "factor": 4.0})
        {'type': 'yarn', 'factor': 4.0}
    """
    if not rope_scaling:
        return None
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
    if rope_type == "default" and set(rope_scaling) <= _DEFAULT_ROPE_KEYS:
        return None
    return dict(rope_scaling)


def config_dtype(config) -> torch.dtype | str | None:
    """Return the dtype that a config declares, or None.

    transformers >= 5 names the field ``dtype``. An older config, a plain dict
    or a namespace can use ``torch_dtype``.
    """
    if isinstance(config, dict):
        return config.get("dtype") or config.get("torch_dtype")
    return getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)


@dataclass
class KimiVLTextConfig:
    # <-- MODEL-SPECIFIC: Decoder geometry (Kimi-VL-A3B text_config values)
    vocab_size: int = 163840
    hidden_size: int = 2048
    intermediate_size: int = 11264
    moe_intermediate_size: int = 1408
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 800000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"
    attention_bias: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: MLA geometry
    q_lora_rank: int | None = None
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128

    # <-- MODEL-SPECIFIC: MoE geometry and router
    n_routed_experts: int = 64
    num_experts_per_tok: int = 6
    n_shared_experts: int = 2
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    topk_method: str = "noaux_tc"
    scoring_func: str = "sigmoid"
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.446

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_cache_dim(self) -> int:
        # The latent cache holds [normed compressed KV | roped k_pe].
        return self.kv_lora_rank + self.qk_rope_head_dim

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

        A Kimi-VL top-level config holds the decoder in ``text_config``. The
        function also accepts the decoder config itself.

        Example:
            >>> cfg = KimiVLTextConfig.from_configs(hf_config)  # doctest: +SKIP
            >>> cfg.kv_cache_dim  # doctest: +SKIP
            576
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
            top_dtype = config_dtype(config_dict)
            config_dict = dict(config_dict.get("text_config", config_dict))
            dtype = config_dtype(config_dict) or top_dtype
        elif isinstance(hf_config, PretrainedConfig):
            text_config = getattr(hf_config, "text_config", None) or hf_config
            config_dict = text_config.to_dict()
            dtype = config_dtype(text_config) or config_dtype(hf_config)
        else:
            top = dict(hf_config)
            config_dict = dict(top.get("text_config", top))
            dtype = config_dtype(config_dict) or config_dtype(top)
        if dtype is not None:
            config_dict["torch_dtype"] = dtype

        config_dict = hoist_rope_parameters(config_dict)
        rope_scaling = config_dict.get("rope_scaling")
        if isinstance(rope_scaling, dict):
            if "rope_theta" in rope_scaling:
                config_dict.setdefault("rope_theta", rope_scaling["rope_theta"])
            config_dict["rope_scaling"] = normalize_rope_scaling(rope_scaling)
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
