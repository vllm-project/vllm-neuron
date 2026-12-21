# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the BAGEL text model.

The BAGEL checkpoint config (``model_type`` ``bagel``) holds the language model
config in ``llm_config``, a Qwen2 config with one more field, ``qk_norm``. This
folder serves the language model only, so ``BagelTextConfig`` reads
``llm_config`` and ignores the vision tower (``vit_config``), the VAE
(``vae_config``) and the image generation fields.
"""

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


def _to_dict(hf_sub_config) -> dict:
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        # to_dict drops a plain attribute that is not a known field in some
        # transformers versions. Read qk_norm from the object directly.
        if hasattr(hf_sub_config, "qk_norm"):
            config_dict["qk_norm"] = hf_sub_config.qk_norm
        return config_dict
    if isinstance(hf_sub_config, dict):
        return dict(hf_sub_config)
    raise TypeError(
        f"Unsupported llm_config type {type(hf_sub_config).__name__}. Give a "
        "dict or a PretrainedConfig."
    )


def _dtype(value) -> torch.dtype | None:
    """Convert a dtype name or a torch dtype to a torch dtype."""
    if value is None or isinstance(value, torch.dtype):
        return value
    name = str(value).removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown dtype {value!r} in the BAGEL config.")
    return dtype


@dataclass
class BagelTextConfig:
    """The Qwen2 language model of BAGEL, from ``llm_config``.

    The defaults are the values of the BAGEL-7B-MoT checkpoint. BAGEL adds a
    per-head RMSNorm on Q and K (``qk_norm``) before RoPE. Qwen2 keeps a bias
    on the Q, K and V projections, and has no bias on the output projection.
    """

    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    vocab_size: int = 152064
    tie_word_embeddings: bool = False
    qk_norm: bool = False
    use_sliding_window: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if isinstance(self.rope_scaling, dict) and self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type")
        ) in (None, "default"):
            self.rope_scaling = None
        if self.rope_scaling is not None:
            raise ValueError(
                f"rope_scaling={self.rope_scaling!r} is not supported for BAGEL. "
                "Use a checkpoint with the default RoPE."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={self.hidden_act!r} is not supported for BAGEL. "
                "The text MLP supports silu only."
            )
        if not self.qk_norm:
            raise ValueError(
                "llm_config does not set qk_norm. This model implements the "
                "BAGEL language model with the per-head QK RMSNorm. Use a BAGEL "
                "checkpoint whose llm_config sets qk_norm to true."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings is true. This model loads a separate "
                "language_model.lm_head.weight. Use a checkpoint with an untied "
                "LM head."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window is true. This model implements full causal "
                "attention only."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The checkpoint dtype is {self.torch_dtype}. This model serves the "
                "BF16 checkpoint only."
            )
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"head_dim ({self.head_dim}) x num_attention_heads "
                f"({self.num_attention_heads}) is not hidden_size "
                f"({self.hidden_size}). The output projection expects them equal."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "BagelTextConfig":
        """Build the text config from a BAGEL config and a NeuronConfig.

        Args:
            hf_config: The BAGEL config: a ``PretrainedConfig``, a dict, a
                ``config.json`` path, or a checkpoint directory.
            neuron_config: The neuron config of the language model.

        Example:
            >>> cfg = BagelTextConfig.from_configs("/path/to/BAGEL-7B-MoT")  # doctest: +SKIP
            >>> cfg.num_hidden_layers, cfg.qk_norm  # doctest: +SKIP
            (28, True)
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(
                f"Unsupported hf_config type {type(hf_config).__name__}. Give a "
                "dict, a PretrainedConfig, a config.json path or a directory."
            )
        model_type = _get(hf_config, "model_type")
        if model_type != "bagel":
            raise ValueError(
                f"model_type is {model_type!r}. This model reads a BAGEL config "
                "(model_type 'bagel')."
            )
        hf_text = _get(hf_config, "llm_config")
        if hf_text is None:
            raise ValueError("The BAGEL config has no llm_config.")

        config_dict = hoist_rope_parameters(_to_dict(hf_text))
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        # The checkpoint dtype: llm_config first, then the top-level config.
        dtype = _dtype(
            config_dict.get("torch_dtype")
            or config_dict.get("dtype")
            or _get(hf_config, "torch_dtype")
            or _get(hf_config, "dtype")
        )
        filtered.pop("torch_dtype", None)
        if dtype is not None:
            filtered["torch_dtype"] = dtype
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
