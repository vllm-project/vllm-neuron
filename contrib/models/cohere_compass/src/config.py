# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Cohere Compass text decoder config
==================================

``config.json`` of a Cohere Compass checkpoint
(``CohereCompassForConditionalGeneration``) nests the text decoder in
``text_config`` and the vision tower in ``vision_config``. This folder serves
the text decoder only, so the config reads ``text_config`` and the top-level
``tie_word_embeddings``, and it ignores ``vision_config``.

The fields match the HuggingFace ``CohereCompassTextConfig``. The defaults are
the values of ``CohereLabs/North-Micro-Vision-Instruct``.
"""

import json
import os
from dataclasses import dataclass, field, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"

#: The M-RoPE sections that HF uses when a RoPE entry gives none.
DEFAULT_MROPE_SECTION = (22, 22, 20)


def _config_dict(hf_config) -> dict:
    """Return a config object or dict as a plain dict."""
    if isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        dtype = getattr(hf_config, "dtype", None) or getattr(
            hf_config, "torch_dtype", None
        )
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"Unsupported config type {type(hf_config).__name__}. Give a "
        "PretrainedConfig, a dict or the path of config.json."
    )


def _from_dict(cls, config_dict: dict, neuron_config: NeuronConfig | None):
    """Build ``cls`` from the keys of ``config_dict`` that are dataclass fields.

    Adapted from ``_from_hf_sub_config`` in
    ``vllm_neuron/model/qwen3_vl/config.py``: keep the dataclass fields, map
    the HF ``dtype`` key to ``torch_dtype``, turn a dtype string into a
    ``torch.dtype`` and attach the NeuronConfig.
    """
    names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in names}
    if filtered.get("torch_dtype") is None and config_dict.get("dtype") is not None:
        filtered["torch_dtype"] = config_dict["dtype"]
    if filtered.get("torch_dtype") is None:
        filtered.pop("torch_dtype", None)
    if isinstance(filtered.get("torch_dtype"), str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
    filtered["neuron_config"] = neuron_config
    return cls(**filtered)


def _default_rope_parameters() -> dict:
    return {
        SLIDING_ATTENTION: {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
            "rope_theta": 50000.0,
        },
        FULL_ATTENTION: None,
    }


@dataclass
class CohereCompassTextConfig:
    """Config of the Cohere Compass text decoder.

    The layers follow ``layer_types``. ``rope_parameters`` has one entry for
    each layer type: a dict gives the M-RoPE of that type, and None gives no
    position embedding (NoPE). A ``sliding_attention`` layer also uses the
    sliding window. The North-Micro checkpoint repeats three sliding layers
    with RoPE and one full layer without RoPE.
    """

    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 255001
    pad_token_id: int | None = 0
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 2048
    intermediate_size: int = 6144
    layer_norm_eps: float = 1e-5
    layer_types: list[str] | None = None
    logit_scale: float | None = 0.25
    max_position_embeddings: int = 500000
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int | None = 8
    rope_parameters: dict | None = field(default_factory=_default_rope_parameters)
    sliding_window: int | None = 4096
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 262144

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        # HF derives head_dim from the hidden size and the heads, and it builds
        # the projections with that value.
        derived_head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim is not None and self.head_dim != derived_head_dim:
            raise ValueError(
                f"head_dim is {self.head_dim}, but hidden_size // "
                f"num_attention_heads is {derived_head_dim}. HF Cohere Compass "
                "uses the second value. Use a config where the two agree."
            )
        self.head_dim = derived_head_dim
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            # The HF default: every layer is a full-attention layer.
            self.layer_types = [FULL_ATTENTION] * self.num_hidden_layers
        self.layer_types = list(self.layer_types)
        self._validate()

    def _validate(self) -> None:
        """Reject the settings that the text decoder does not implement."""
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model "
                f"has {self.num_hidden_layers} layers. Give one entry for each layer."
            )
        unknown = sorted(set(self.layer_types) - {SLIDING_ATTENTION, FULL_ATTENTION})
        if unknown:
            raise ValueError(
                f"Layer types {unknown} are not supported. Use "
                f"{SLIDING_ATTENTION!r} or {FULL_ATTENTION!r}."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported. The Cohere Compass "
                "attention projections have no bias."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The Cohere "
                "Compass MLP is a SiLU gated MLP."
            )
        if self.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The checkpoint dtype is {self.torch_dtype}. This model runs in "
                "bfloat16 only."
            )
        params = self.rope_parameters or {}
        missing = sorted(set(self.layer_types) - set(params))
        if missing:
            raise ValueError(
                f"rope_parameters has no entry for the layer types {missing}. "
                "Give one entry (a dict or None) for each layer type."
            )
        rope_entries = [params[t] for t in dict.fromkeys(self.layer_types) if params[t]]
        for entry in rope_entries:
            rope_type = entry.get("rope_type", "default")
            if rope_type != "default":
                raise ValueError(
                    f"rope_type {rope_type!r} is not supported. Use 'default'."
                )
            section = list(entry.get("mrope_section", DEFAULT_MROPE_SECTION))
            if len(section) != 3 or sum(section) != self.head_dim // 2:
                raise ValueError(
                    f"mrope_section {section} must have 3 entries that add up to "
                    f"head_dim // 2 ({self.head_dim // 2})."
                )
        if any(entry != rope_entries[0] for entry in rope_entries[1:]):
            raise ValueError(
                "The layer types have different RoPE parameters. Use one set of "
                "RoPE parameters for every layer type with RoPE."
            )

    def is_sliding_layer(self, layer_idx: int) -> bool:
        """Return True if the layer uses sliding-window attention."""
        return (
            self.sliding_window is not None
            and self.layer_types[layer_idx] == SLIDING_ATTENTION
        )

    def layer_rope_parameters(self, layer_idx: int) -> dict | None:
        """Return the RoPE parameters of a layer. None means no RoPE (NoPE)."""
        return self.rope_parameters[self.layer_types[layer_idx]]

    def uses_rope(self, layer_idx: int) -> bool:
        """Return True if the layer applies RoPE."""
        return bool(self.layer_rope_parameters(layer_idx))

    @property
    def shared_rope_parameters(self) -> dict | None:
        """The RoPE parameters of the layers with RoPE, or None if no layer has RoPE."""
        for layer_type in dict.fromkeys(self.layer_types):
            if self.rope_parameters[layer_type]:
                return self.rope_parameters[layer_type]
        return None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "CohereCompassTextConfig":
        """Build the text decoder config.

        Args:
            hf_config: The checkpoint config: a ``PretrainedConfig``, a dict or
                the path of ``config.json``. A config with a ``text_config``
                gives that sub-config; any other config is read as the text
                config itself.
            neuron_config: The NeuronConfig of the text decoder.

        Example:
            >>> cfg = CohereCompassTextConfig.from_configs("/path/to/config.json")
            >>> cfg.is_sliding_layer(0), cfg.uses_rope(3)
            (True, False)
        """
        if isinstance(hf_config, (str, os.PathLike)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        top_level = _config_dict(hf_config)
        text = top_level.get("text_config")
        if text is None:
            text_dict = top_level
        else:
            text_dict = _config_dict(text)
            # HF ties the LM head through the top-level tie_word_embeddings of
            # the multimodal config, which defaults to False.
            text_dict["tie_word_embeddings"] = bool(
                top_level.get("tie_word_embeddings", False)
            )
        return _from_dict(cls, text_dict, neuron_config)
