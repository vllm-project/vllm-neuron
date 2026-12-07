# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Text decoder configuration of Mistral-Small-3.1 (``Mistral3ForConditionalGeneration``).

The checkpoint config has a Mistral ``text_config``, a Pixtral
``vision_config`` and the projector fields. This folder serves the text path,
so the config reads ``text_config`` only. The Mistral text decoder has the
layer structure of Llama (GQA, RoPE with ``rotate_half``, RMSNorm, SwiGLU, no
bias). The fields follow ``LlamaConfig`` of ``vllm_neuron/model/llama3/config.py``
at vLLM Neuron 0.32.0.1.3.0, cut down to the fields that the decoder reads.

<-- MODEL-SPECIFIC: Mistral-Small-3.1-24B has an explicit ``head_dim`` of 128
that is not ``hidden_size / num_attention_heads`` (5120 / 32 = 160).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

#: The RoPE types that the decoder implements.
SUPPORTED_ROPE_TYPES = ("default",)


def _as_dict(config: Any) -> dict:
    """Return a config (a ``PretrainedConfig``, a dict or a JSON path) as a dict."""
    if isinstance(config, (str, bytes)):
        with open(config) as f:
            return json.load(f)
    if isinstance(config, PretrainedConfig):
        out = config.to_dict()
        dtype = getattr(config, "torch_dtype", None)
        if dtype is not None:
            out["torch_dtype"] = dtype
        return out
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(
        f"The config has the unsupported type {type(config)}. Supply a "
        "PretrainedConfig, a dict or a path to config.json."
    )


def _rope_parameters(text: dict) -> dict:
    """Return the RoPE parameters of a text config.

    transformers 5 folds ``rope_theta`` and ``rope_scaling`` into
    ``rope_parameters``. A raw ``config.json`` keeps them at the top level.

    Example:
        >>> _rope_parameters({"rope_theta": 1e9})
        {'rope_theta': 1000000000.0, 'rope_type': 'default'}
    """
    params = text.get("rope_parameters")
    if isinstance(params, dict):
        params = dict(params)
    else:
        scaling = text.get("rope_scaling")
        params = dict(scaling) if scaling else {}
        if text.get("rope_theta") is not None:
            params.setdefault("rope_theta", text["rope_theta"])
    if "type" in params and "rope_type" not in params:
        params["rope_type"] = params.pop("type")
    params.setdefault("rope_type", "default")
    return params


@dataclass
class Mistral3TextConfig:
    """The fields of the Mistral text config that the decoder reads.

    ``from_configs`` takes the top-level checkpoint config and rejects the
    features that the decoder does not implement.
    """

    # <-- MODEL-SPECIFIC: the defaults are the values of Mistral-Small-3.1-24B.
    vocab_size: int = 131072
    hidden_size: int = 5120
    intermediate_size: int = 32768
    num_hidden_layers: int = 40
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 1e9}
    )
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    # The serving dtype of the engine. The checkpoint stores BF16 weights.
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Mistral3TextConfig":
        """Build the text config from the checkpoint config.

        Args:
            hf_config: The top-level ``Mistral3Config`` (a ``PretrainedConfig``,
                a dict or a path to ``config.json``). It must have a
                ``text_config``.
            neuron_config: The Neuron config of the text decoder.

        Returns:
            The text config.

        Raises:
            ValueError: If the config has a feature that the decoder does not
                implement.

        Example:
            >>> cfg = Mistral3TextConfig.from_configs("config.json")  # doctest: +SKIP
            >>> cfg.num_hidden_layers, cfg.head_dim  # doctest: +SKIP
            (40, 128)
        """
        top = _as_dict(hf_config)
        if "text_config" not in top:
            raise ValueError(
                "The config has no text_config. Supply the config of a "
                "Mistral3ForConditionalGeneration checkpoint."
            )
        text = _as_dict(top["text_config"])

        if top.get("quantization_config") or text.get("quantization_config"):
            raise ValueError(
                "Quantized checkpoints are not supported. The config has a "
                "quantization_config. Use the BF16 checkpoint."
            )
        if text.get("sliding_window") is not None:
            raise ValueError(
                f"The text config has sliding_window={text['sliding_window']}. "
                "The decoder implements full causal attention only."
            )
        for name in ("attention_bias", "mlp_bias"):
            if text.get(name):
                raise ValueError(
                    f"The text config has {name}=true. The decoder implements "
                    "projections without bias only."
                )

        names = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {
            k: v
            for k, v in text.items()
            if k in names and k not in ("rope_parameters", "torch_dtype")
        }
        if kwargs.get("head_dim") is None:
            kwargs["head_dim"] = text["hidden_size"] // text["num_attention_heads"]
        kwargs["rope_parameters"] = _rope_parameters(text)
        kwargs["tie_word_embeddings"] = bool(
            text.get("tie_word_embeddings", top.get("tie_word_embeddings", False))
        )
        if neuron_config is not None:
            kwargs["neuron_config"] = neuron_config
        config = cls(**kwargs)
        config.validate()
        return config

    def validate(self) -> None:
        """Reject the text features that the decoder does not implement.

        Raises:
            ValueError: For a RoPE type other than the default, a missing
                ``rope_theta``, an activation other than SiLU, tied embeddings,
                or a Q head count that the KV head count does not divide.
        """
        rope_type = self.rope_parameters.get("rope_type", "default")
        if rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"rope_type {rope_type!r} is not supported. The decoder "
                f"implements {SUPPORTED_ROPE_TYPES} only."
            )
        if "rope_theta" not in self.rope_parameters:
            raise ValueError(
                "The text config has no rope_theta. Supply a Mistral text config "
                "with rope_theta."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The MLP "
                "implements SiLU only."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "Tied word embeddings are not supported. The checkpoint must "
                "have a separate language_model.lm_head.weight."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
