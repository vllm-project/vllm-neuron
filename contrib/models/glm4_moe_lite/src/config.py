# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-4.7-Flash (Glm4MoeLite) Config
==================================

<-- MODEL-SPECIFIC: All fields in this config are Glm4MoeLite-specific.

Glm4MoeLite uses DeepSeek-V3 style multi-latent attention (MLA) and a
sigmoid-routed MoE with one shared expert. The first
``first_k_dense_replace`` layers use a dense MLP.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Glm4MoeLiteConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 154880
    hidden_size: int = 2048
    intermediate_size: int = 10240
    moe_intermediate_size: int = 1536
    num_hidden_layers: int = 47
    num_attention_heads: int = 20
    num_key_value_heads: int = 20
    max_position_embeddings: int = 202752
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    # The transformers Glm4MoeLiteConfig defaults rope_interleave to True. The
    # checkpoint config does not set the key, so the default applies.
    rope_interleave: bool = True
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"
    attention_bias: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Multi-latent attention geometry
    q_lora_rank: int | None = 768
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256

    # <-- MODEL-SPECIFIC: MoE geometry and routing
    n_routed_experts: int = 64
    n_shared_experts: int = 1
    num_experts_per_tok: int = 4
    routed_scaling_factor: float = 1.8
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    topk_method: str = "noaux_tc"
    first_k_dense_replace: int = 1

    # The checkpoint holds one multi-token prediction (MTP) layer as layer
    # ``num_hidden_layers``. This implementation does not load it, because it
    # does not run speculative decoding.
    num_nextn_predict_layers: int = 0

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        """Build the config from an HF config, a config.json path or a dict.

        Example:
            >>> cfg = Glm4MoeLiteConfig.from_configs({"num_hidden_layers": 2})
            >>> cfg.num_hidden_layers, cfg.qk_head_dim
            (2, 256)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        # transformers >= 5 writes "dtype" in place of "torch_dtype".
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        config_dict = hoist_rope_parameters(config_dict)

        # transformers selects the MLP of each layer from mlp_layer_types. This
        # implementation supports only a dense prefix followed by MoE layers.
        mlp_layer_types = config_dict.get("mlp_layer_types")
        if mlp_layer_types:
            num_dense = 0
            while (
                num_dense < len(mlp_layer_types)
                and mlp_layer_types[num_dense] == "dense"
            ):
                num_dense += 1
            if any(t != "sparse" for t in mlp_layer_types[num_dense:]):
                raise ValueError(
                    f"mlp_layer_types {mlp_layer_types!r} is not supported. "
                    "Use dense layers first, then sparse layers only."
                )
            config_dict["first_k_dense_replace"] = num_dense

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
