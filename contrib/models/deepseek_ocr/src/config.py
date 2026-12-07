# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Text decoder config of DeepSeek-OCR.

The checkpoint's ``config.json`` holds the text decoder in
``language_config``; vLLM exposes it as ``text_config``. The decoder is a
DeepseekV2 decoder without multi-head latent attention (``use_mla`` false):
multi-head attention with full Q, K and V projections, a dense SiLU MLP in
the first layer and a mixture of experts with shared experts in the others.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, PretrainedConfig):
        return obj.to_dict()
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"Unsupported config type: {type(obj)}")


@dataclass
class DeepseekOCRTextConfig:
    """Text decoder config. The defaults are those of the DeepSeek-OCR checkpoint.

    The fields that ``language_config`` of the checkpoint leaves out
    (``rms_norm_eps``, ``rope_theta``, ``routed_scaling_factor``,
    ``norm_topk_prob``, ``scoring_func`` and ``moe_layer_freq``) take the
    defaults of the DeepseekV2 config.
    """

    attention_bias: bool = False
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    first_k_dense_replace: int = 1
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 1280
    intermediate_size: int = 6848
    kv_lora_rank: int | None = None
    max_position_embeddings: int = 8192
    moe_intermediate_size: int = 896
    moe_layer_freq: int = 1
    n_group: int | None = 1
    n_routed_experts: int | None = 64
    n_shared_experts: int | None = 2
    norm_topk_prob: bool = False
    num_attention_heads: int = 10
    num_experts_per_tok: int = 6
    num_hidden_layers: int = 12
    num_key_value_heads: int | None = 10
    q_lora_rank: int | None = None
    rms_norm_eps: float = 1e-6
    rope_scaling: dict | None = None
    rope_theta: float = 10000.0
    routed_scaling_factor: float = 1.0
    scoring_func: str = "softmax"
    tie_word_embeddings: bool = False
    topk_group: int | None = 1
    topk_method: str = "greedy"
    use_mla: bool = False
    vocab_size: int = 129280
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        # A DeepseekV2 config without MLA holds head_dim 0.
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if isinstance(self.torch_dtype, str):
            self.torch_dtype = getattr(torch, self.torch_dtype)
        self._validate()

    def _validate(self):
        if self.use_mla:
            raise ValueError(
                "The DeepSeek-OCR text config sets use_mla=True. This model "
                "implements only the multi-head attention variant (use_mla=False)."
            )
        if self.kv_lora_rank is not None or self.q_lora_rank is not None:
            raise ValueError(
                "The DeepSeek-OCR text config sets a LoRA rank for Q or KV. This "
                "model implements only full Q, K and V projections."
            )
        if self.topk_method != "greedy" or self.scoring_func != "softmax":
            raise ValueError(
                f"Router mode topk_method={self.topk_method!r}, "
                f"scoring_func={self.scoring_func!r} is not supported. This model "
                "implements greedy top-k over softmax scores only."
            )
        if self.n_group not in (None, 1) or self.topk_group not in (None, 1):
            raise ValueError(
                f"Group-limited routing (n_group={self.n_group}, "
                f"topk_group={self.topk_group}) is not supported. Use n_group=1."
            )
        if self.norm_topk_prob:
            raise ValueError(
                "norm_topk_prob=True is not supported. The DeepSeek-OCR router "
                "does not normalize the top-k weights."
            )
        if self.routed_scaling_factor != 1.0:
            raise ValueError(
                f"routed_scaling_factor={self.routed_scaling_factor} is not "
                "supported. The MoE path applies a scale of 1.0 only."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. The DeepSeek-OCR "
                "attention projections have no bias."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported. The DeepSeek-OCR "
                "checkpoint has a separate lm_head.weight."
            )
        if isinstance(self.rope_scaling, dict):
            rope_type = self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type", "default")
            )
            if rope_type == "default":
                self.rope_scaling = None
        if self.rope_scaling is not None:
            raise ValueError(
                f"rope_scaling={self.rope_scaling} is not supported. This model "
                "uses the default rotary embedding only."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={self.hidden_act!r} is not supported. Use 'silu'."
            )
        if self.moe_layer_freq != 1:
            raise ValueError(
                f"moe_layer_freq={self.moe_layer_freq} is not supported. Use 1."
            )
        if not self.n_routed_experts:
            raise ValueError(
                "The DeepSeek-OCR text config has no routed experts. This model "
                "implements the mixture-of-experts decoder only."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"dtype {self.torch_dtype} is not supported. This model serves "
                "the BF16 checkpoint in bfloat16."
            )

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.n_routed_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    @property
    def shared_intermediate_size(self) -> int:
        """Intermediate size of the shared experts, computed as one SiLU MLP."""
        return self.moe_intermediate_size * (self.n_shared_experts or 0)

    @classmethod
    def from_hf_text_config(
        cls, hf_text_config, neuron_config: NeuronConfig | None = None
    ) -> DeepseekOCRTextConfig:
        """Build the config from the text sub-config of the HF config."""
        config_dict = hoist_rope_parameters(_to_dict(hf_text_config))
        names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in names}
        filtered.pop("neuron_config", None)
        # A DeepseekV2 config without MLA can hold head_dim as 0 or as a
        # derived RoPE dim. Always use hidden_size // num_attention_heads.
        filtered.pop("head_dim", None)
        if filtered.get("torch_dtype") is None:
            dtype = config_dict.get("dtype")
            filtered["torch_dtype"] = dtype if dtype is not None else torch.bfloat16
        return cls(**filtered, neuron_config=neuron_config)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> DeepseekOCRTextConfig:
        """Build the text config from an HF config, a dict or a path.

        Args:
            hf_config: The DeepSeek-OCR config that vLLM builds, a
                ``config.json`` dict, a ``config.json`` path, or a checkpoint
                directory.
            neuron_config: The NeuronConfig of the text decoder.

        Example::

            >>> cfg = DeepseekOCRTextConfig.from_configs("/path/to/DeepSeek-OCR")
            >>> cfg.n_routed_experts
            64
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        # vLLM exposes the language config as text_config. The raw
        # config.json holds it as language_config.
        hf_text = _get(hf_config, "text_config") or _get(hf_config, "language_config")
        if hf_text is None:
            raise ValueError(
                "The DeepSeek-OCR config has no text_config or language_config. "
                "Use the config.json of the DeepSeek-OCR checkpoint."
            )
        return cls.from_hf_text_config(hf_text, neuron_config)
