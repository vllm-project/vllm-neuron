# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Text decoder config of Granite Speech Plus.

The checkpoint config (``GraniteSpeechPlusConfig``) holds a text config (a
Granite decoder), an encoder config (the Conformer audio encoder) and a
projector config (the QFormer window projector). This folder implements the
text decoder only, so it reads ``text_config`` and the top-level dtype.

The text decoder is a Granite decoder with four scalar multipliers that a
Llama decoder does not have: ``embedding_multiplier``,
``attention_multiplier`` (the softmax scale), ``residual_multiplier`` and
``logits_scaling``. ``model.py`` describes where each one applies.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that may be a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(hf_sub_config) -> dict:
    if isinstance(hf_sub_config, PretrainedConfig):
        return hf_sub_config.to_dict()
    if isinstance(hf_sub_config, dict):
        return dict(hf_sub_config)
    raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")


def _top_level_dtype(hf_config) -> torch.dtype | None:
    """Return the checkpoint dtype of the top-level config, or None."""
    dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype


@dataclass
class GraniteSpeechPlusTextConfig:
    """Granite text decoder config, from ``hf_config.text_config``.

    The defaults are those of the granite-speech-4.1-2b-plus checkpoint.
    ``torch_dtype`` comes from the top-level checkpoint dtype (bfloat16): the
    text sub-config states float32, but the checkpoint stores bfloat16.
    """

    attention_bias: bool = False
    attention_multiplier: float = 0.0078125
    bos_token_id: int | None = None
    embedding_multiplier: float = 12.0
    eos_token_id: int | None = None
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 2048
    intermediate_size: int = 4096
    logits_scaling: float = 8.0
    max_position_embeddings: int = 4096
    mlp_bias: bool = False
    num_attention_heads: int = 16
    num_hidden_layers: int = 40
    num_key_value_heads: int = 4
    pad_token_id: int | None = None
    residual_multiplier: float = 0.22
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = True
    vocab_size: int = 100353
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.rope_scaling is not None:
            raise ValueError(
                f"rope_scaling {self.rope_scaling} is not supported. This "
                "implementation applies the default RoPE "
                "(text_config.rope_parameters.rope_type 'default')."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "attention_bias and mlp_bias must be False. The Granite Speech "
                "Plus text decoder has no projection bias."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The MLP "
                "applies SiLU."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) does not "
                f"divide by num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Checkpoint dtype {self.torch_dtype} is not supported. Use a "
                "bfloat16 checkpoint."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "GraniteSpeechPlusTextConfig":
        """Build the text decoder config from an HF config and the Neuron config.

        Args:
            hf_config: An HF ``GraniteSpeechPlusConfig``, a config dict, a
                ``config.json`` path, or a checkpoint directory.
            neuron_config: Neuron config of the text decoder.

        Returns:
            The text decoder config.

        Example:
            >>> cfg = GraniteSpeechPlusTextConfig.from_configs("/path/to/ckpt")  # doctest: +SKIP
            >>> cfg.num_hidden_layers  # doctest: +SKIP
            40
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        hf_text = _get(hf_config, "text_config")
        if hf_text is None:
            raise ValueError("The Granite Speech Plus config must have text_config.")

        # The checkpoint stores bfloat16. Use the top-level dtype for the text
        # decoder, because the text sub-config states float32.
        dtype = _top_level_dtype(hf_config)
        config_dict = hoist_rope_parameters(_to_dict(hf_text))
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        filtered["torch_dtype"] = dtype if dtype is not None else torch.bfloat16
        filtered["neuron_config"] = neuron_config
        return cls(**filtered)
